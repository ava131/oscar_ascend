"""Archive #175/#176: CPU-only inspection of paired saved pipeline runs.

Classify every saved writer mismatch and compare both builds' recorded output
hashes and sampled tensors. No NPU import, rebuild, rerun, tolerance change or
replacement of any saved input/golden. Transfer this single file to shared
storage; the existing --repo supplies the frozen codec reference.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

PT_PAIR = ["9aaebb27f754160c56531538e21a4be52944db45edc058000d3f50926dc3b511",
           "dcc7720d726b1e3802ee016181c83b23e92eb06cb13b8d43cb8ebdc317ef530a"]
BUILD_PAIR = ["dbb823ca3347bbc964110543ee72813a0bc0a570ec39912ff0ff4fee75951750",
              "6a4ab92e120b9faba80d0ee2415c52c0eec87d2bcb384b495b4070ee14ecbde1"]
ANCHORS = ((23, 0), (35, 2), (55, 1), (63, 3))
FIELDS = ("k_scale", "k_zero", "v_scale", "v_zero")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(torch, tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def decode_codes(torch, rows, side):
    raw = rows[:, side * 64:(side + 1) * 64].long()
    words = raw[:, 0::2] | raw[:, 1::2] << 8
    return torch.stack([(words >> (2 * i)) & 3 for i in range(8)], 1).flatten(1)


def float_summary(torch, a, b):
    ab, bb = a.contiguous().view(torch.int32).long(), b.contiguous().view(torch.int32).long()
    changed = ab != bb
    finite = torch.isfinite(a) & torch.isfinite(b)
    # Monotone float32 ordering; +0/-0 are numerically zero ULP apart but
    # remain distinct in the exact-bit count above.
    def ordered(bits):
        unsigned = bits & 0xffffffff
        return torch.where(unsigned & 0x80000000 != 0,
                           0x80000000 - (unsigned & 0x7fffffff), 0x80000000 + unsigned)
    ulp = (ordered(ab) - ordered(bb)).abs()
    return dict(elements=a.numel(), different_bits=int(changed.sum()),
                nonfinite=int((~finite).sum()),
                max_abs=float((a[finite].double() - b[finite].double()).abs().max()) if finite.any() else None,
                max_ulp=int(ulp[finite].max()) if finite.any() else None)


def analyze_writer(torch, payload, record):
    from tools.official_reference import pack_kv
    match = re.fullmatch(r"L(\d+)H(\d+)_(q1|q4|c4|c16)_clip_off_control_(old|new)", record["case"])
    if match is None or set(payload) != {"actual", "expected", "kr", "vr"}:
        raise ValueError("not an authenticated clip-off writer-byte payload")
    block, context = record["block"], record["context"]
    retained = context + (3 if record["family"] == "q1" else 0)
    if block not in (2304, 2688) or retained > 4 * block:
        raise ValueError("unexpected saved page geometry")
    actual, expected = payload["actual"], payload["expected"]
    if actual.dtype != torch.uint8 or actual.shape != expected.shape or actual.shape != (64 + 4 * block * 144,):
        raise ValueError("unexpected packed allocation")
    kr, vr = payload["kr"][:retained], payload["vr"][:retained]
    if kr.shape != (retained, 1, 256) or vr.shape != kr.shape or kr.dtype != torch.bfloat16 or vr.dtype != kr.dtype:
        raise ValueError("unexpected saved BF16 inputs")
    golden = pack_kv(kr, vr, 0., 0.).squeeze(1)
    p = torch.arange(retained)
    pages = torch.tensor([2, 0, 3, 1])[p // block]
    physical = pages * block + p % block
    ar = actual[64:].view(4 * block, 144)
    er = expected[64:].view(4 * block, 144)
    if not torch.equal(er[physical], golden):
        raise ValueError("saved golden differs from independent codec recomputation")
    untouched = torch.ones(4 * block, dtype=torch.bool); untouched[physical] = False
    if torch.any(expected[:64] != 0xA5) or torch.any(er[untouched] != 0xA5):
        raise ValueError("saved golden contains unexpected prefix/unwritten bytes")
    a = ar[physical]
    am, em = a[:, 128:].contiguous().view(torch.float32), golden[:, 128:].contiguous().view(torch.float32)
    result = dict(case=record["case"], golden_recomputed=True,
        changed_prefix_bytes=int((actual[:64] != expected[:64]).sum()),
        changed_unwritten_bytes=int((ar[untouched] != er[untouched]).sum()),
        byte_regions={name: int((a[:, lo:hi] != golden[:, lo:hi]).sum()) for name, lo, hi in
                      (("k_codes", 0, 64), ("v_codes", 64, 128), ("metadata", 128, 144))},
        metadata={name: float_summary(torch, am[:, i], em[:, i]) for i, name in enumerate(FIELDS)},
        input_sha256={name: tensor_sha(torch, payload[name]) for name in ("kr", "vr")},
        actual_sha256=tensor_sha(torch, actual), expected_sha256=tensor_sha(torch, expected), sides={})
    for side, name, x in ((0, "k", kr[:, 0].float()), (1, "v", vr[:, 0].float())):
        ac, ec = decode_codes(torch, a, side), decode_codes(torch, golden, side)
        changed = ac != ec
        s, z = am[:, 2 * side], am[:, 2 * side + 1]
        low, high = x.amin(-1), x.amax(-1)
        span = (high - low).clamp_min(1e-8)
        # Diagnostic hypotheses only. A match does not prove which device
        # instruction executed and never turns the original failure into PASS.
        scales = {"fp64_then_fp32": (span.double() / 3.).float(),
                  "fp32_reciprocal_multiply": span * torch.tensor(1 / 3, dtype=torch.float32)}
        item = dict(different_codes=int(changed.sum()),
                    affected_rows=int(changed.any(-1).sum()),
                    scale_hypothesis_differences={key: int((s.view(torch.int32) != value.view(torch.int32)).sum())
                                                 for key, value in scales.items()})
        if not bool((torch.isfinite(s) & (s > 0) & torch.isfinite(z)).all()):
            item["arithmetic"] = "invalid stored metadata"; result["sides"][name] = item; continue
        zero_hypotheses = {"fp64_then_fp32": (-low.double() / s.double()).float(),
                           "fp32_divide": -low / s, "fp32_reciprocal_multiply": -low * s.reciprocal()}
        item["zero_hypothesis_differences"] = {key: int((z.view(torch.int32) != value.view(torch.int32)).sum())
                                                for key, value in zero_hypotheses.items()}
        pre = x / s[:, None] + z[:, None] + .5
        reciprocal_pre = x * s.reciprocal()[:, None] + z[:, None] + .5
        item["code_hypothesis_differences"] = {
            "cpu_divide_stored_metadata": int((pre.clamp(0, 3).long() != ac).sum()),
            "cpu_reciprocal_stored_metadata": int((reciprocal_pre.clamp(0, 3).long() != ac).sum())}
        # Use the frozen CPU golden's actual FP32 operation sequence to
        # locate decision-boundary changes, plus a separate real-arithmetic view.
        gs, gz = em[:, 2 * side], em[:, 2 * side + 1]
        gp = x / gs[:, None] + gz[:, None] + .5
        distances = (gp - gp.round()).abs()[changed]
        item["changed_codes_within_1e_5_of_integer"] = int((distances <= 1e-5).sum())
        item["max_changed_code_integer_distance"] = float(distances.max()) if distances.numel() else None
        deq_a = ((ac.float() - z[:, None]) * s[:, None]).bfloat16()
        deq_e = ((ec.float() - gz[:, None]) * gs[:, None]).bfloat16()
        delta = deq_a.float() - deq_e.float()
        item["dequant_new_vs_golden"] = dict(different=int((deq_a != deq_e).sum()),
            max_abs=float(delta.abs().max()), relative_l2=float(delta.norm() / deq_e.float().norm().clamp_min(1e-30)))
        examples = []
        for row, dim in changed.nonzero()[:6].tolist():
            examples.append(dict(token=row, dim=dim, x=float(x[row, dim]), actual_code=int(ac[row, dim]),
                expected_code=int(ec[row, dim]), actual_scale=float(s[row]), expected_scale=float(gs[row]),
                actual_zero=float(z[row]), expected_zero=float(gz[row]),
                cpu_pre=float(gp[row, dim]), stored_metadata_pre=float(pre[row, dim])))
        item["first_code_differences"] = examples
        result["sides"][name] = item
    for i, name in enumerate(FIELDS):
        rows = (am[:, i].contiguous().view(torch.int32) != em[:, i].contiguous().view(torch.int32)).nonzero().flatten()[:3]
        result["metadata"][name]["examples"] = [dict(token=int(row), actual=float(am[row, i]),
            expected=float(em[row, i]), actual_bits=f"{int(am[row, i].view(torch.int32)) & 0xffffffff:08x}",
            expected_bits=f"{int(em[row, i].view(torch.int32)) & 0xffffffff:08x}") for row in rows]
    return result


def expected_cases():
    return {f"L{layer}H{head}_{family}_{clip}_{side}" for layer, head in ANCHORS
            for family in ("q1", "q4", "c4", "c16") for clip in ("production_clip", "clip_off_control")
            for side in ("old", "new")}


def select_reports(shared, explicit=None):
    candidates = list(explicit) if explicit else sorted(shared.glob("oscar-pipeline-*/report.json"))
    groups, rejected = {}, []
    for path in candidates:
        try:
            report = json.loads(path.read_text())
            cases = report["cases"]
            if (report["artifact_signature"] not in BUILD_PAIR or report["pt_matrix_sha256"] != PT_PAIR
                    or not report.get("inputs_unchanged") or len(cases) != 64
                    or {c["case"] for c in cases} != expected_cases()
                    or any(c["status"] not in ("passed", "failed") for c in cases)):
                raise ValueError("incomplete or different diagnostic identity")
            key = report["script_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError("invalid script identity")
            groups.setdefault(key, {})[report["artifact_signature"]] = (path, report)
        except (OSError, ValueError, KeyError, TypeError) as error:
            rejected.append(dict(path=str(path), error=str(error)))
    pairs = [g for g in groups.values() if set(g) == set(BUILD_PAIR)]
    if not pairs:
        raise ValueError("no complete old/new build pair with matching PT and diagnostic-script identities: " + json.dumps(rejected))
    chosen = max(pairs, key=lambda g: max(str(v[0]) for v in g.values()))
    return [chosen[build] for build in BUILD_PAIR], rejected


def inspect(torch, shared, repo, explicit=None):
    selected, rejected = select_reports(shared, explicit)
    report = dict(scope=__doc__, runs=[], cross_build={}, rejected=rejected,
                  original_failures_remain_failures=True, npu_execution=False)
    original = {}
    def load(path):
        original[str(path)] = sha(path)
        return torch.load(path, map_location="cpu", weights_only=True)
    details, samples = [], []
    for path, saved in selected:
        original[str(path)] = sha(path)
        for source in ("tools/official_reference.py", "configs/acceptance_official_bf16.json"):
            if sha(repo / source) != saved["source_sha256"][source]:
                raise ValueError("local oracle/contract differs from saved run: " + source)
        run = dict(path=str(path), physical_device=saved["physical_device"],
                   artifact_signature=saved["artifact_signature"], writer_failures=[], production_passed=0)
        by_id, successful = {}, {}
        for case in saved["cases"]:
            name = case["case"]
            if case["status"] == "passed":
                if "_production_clip_" not in name:
                    raise ValueError("this inspection expects the returned production-pass/clip-off-fail batch")
                sample = path.parent / (name + "_sample.pt")
                if Path(case["sample_output"]).name != sample.name:
                    raise ValueError("sample filename differs from case")
                successful[name] = load(sample)
                if successful[name].dtype != torch.bfloat16 or not torch.isfinite(successful[name]).all():
                    raise ValueError("invalid saved successful sample")
                run["production_passed"] += 1
            else:
                if case.get("error") != "history writer differs from independent bytes: raw":
                    raise ValueError("different failure stage: " + name + " " + str(case.get("error")))
                failure = path.parent / (name + "_writer_raw.pt")
                if Path(case["failure_tensors"]).name != failure.name:
                    raise ValueError("failure filename differs from case")
                result = analyze_writer(torch, load(failure), case)
                run["writer_failures"].append(result); by_id[name] = result
        if len(by_id) != 32 or len(successful) != 32:
            raise ValueError("expected all 32 production passes and all 32 clip-off failures")
        report["runs"].append(run); details.append(by_id); samples.append(successful)
    left, right = (s[1] for s in selected)
    left_cases, right_cases = ({c["case"]: c for c in s[1]["cases"]} for s in selected)
    cross = report["cross_build"]
    for field in ("pt_file_sha256", "script_sha256"):
        if left[field] != right[field]:
            raise ValueError("cross-build inputs differ: " + field)
    for source in ("tools/official_reference.py", "tools/official_runtime_oracle.py", "configs/acceptance_official_bf16.json"):
        if left["source_sha256"][source] != right["source_sha256"][source]:
            raise ValueError("cross-build reference differs: " + source)
    if any(any(left_cases[name][field] != right_cases[name][field] for field in
               ("input_sha256", "family", "block", "context", "cached_quant_end", "status")) for name in left_cases):
        raise ValueError("cross-build case inputs or status differ")
    cross["inputs_match_cases"] = 64
    cross["full_output_hash_equal"] = sum(left_cases[n]["output_sha256"] == right_cases[n]["output_sha256"] for n in samples[0])
    cross["sample_bitwise_equal"] = sum(torch.equal(samples[0][n].view(torch.uint8), samples[1][n].view(torch.uint8)) for n in samples[0])
    if any(samples[0][n].shape != samples[1][n].shape for n in samples[0]):
        raise ValueError("cross-build sample shapes differ")
    cross["sample_max_abs"] = max(float((samples[0][n].float() - samples[1][n].float()).abs().max()) for n in samples[0])
    cross["writer_input_equal"] = sum(details[0][n]["input_sha256"] == details[1][n]["input_sha256"] for n in details[0])
    cross["writer_actual_equal"] = sum(details[0][n]["actual_sha256"] == details[1][n]["actual_sha256"] for n in details[0])
    cross["writer_expected_equal"] = sum(details[0][n]["expected_sha256"] == details[1][n]["expected_sha256"] for n in details[0])
    if any(sha(p) != digest for p, digest in original.items()):
        raise RuntimeError("a saved input changed during inspection")
    report.update(status="inspected", inputs_unchanged=True, input_file_sha256=original)
    return report


def summary(report):
    runs = []
    for run in report["runs"]:
        failures = run["writer_failures"]
        runs.append(dict(physical_device=run["physical_device"], production_passed=run["production_passed"],
            writer_failures=len(failures),
            changed_prefix_bytes=sum(f["changed_prefix_bytes"] for f in failures),
            changed_unwritten_bytes=sum(f["changed_unwritten_bytes"] for f in failures),
            byte_regions={k: sum(f["byte_regions"][k] for f in failures) for k in failures[0]["byte_regions"]},
            metadata={k: dict(different_bits=sum(f["metadata"][k]["different_bits"] for f in failures),
                nonfinite=sum(f["metadata"][k]["nonfinite"] for f in failures),
                max_ulp=max((f["metadata"][k]["max_ulp"] or 0) for f in failures)) for k in FIELDS},
            sides={k: dict(different_codes=sum(f["sides"][k]["different_codes"] for f in failures),
                affected_rows=sum(f["sides"][k]["affected_rows"] for f in failures),
                dequant_max_abs=max((f["sides"][k].get("dequant_new_vs_golden", {}).get("max_abs", 0)) for f in failures),
                near_boundary=sum(f["sides"][k].get("changed_codes_within_1e_5_of_integer", 0) for f in failures)) for k in ("k", "v")},
            first_failure={key: failures[0][key] for key in ("case", "metadata", "sides")}))
    return dict(status=report["status"], cross_build=report["cross_build"], runs=runs,
                original_failures_remain_failures=True, inputs_unchanged=report["inputs_unchanged"], npu_execution=False)


def json_finite(value):
    if isinstance(value, dict):
        return {k: json_finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--shared-dir", type=Path, required=True)
    parser.add_argument("--reports", type=Path, nargs=2)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve(strict=True)))
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch
    torch.set_num_threads(2)
    report = inspect(torch, args.shared_dir, args.repo, args.reports)
    target = args.shared_dir / ("oscar-pipeline-inspection-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + ".json")
    target.write_text(json.dumps(json_finite(report), indent=2, allow_nan=False) + "\n")
    compact = summary(report)
    compact["report"] = str(target)
    print("PIPELINE_INSPECTION", json.dumps(json_finite(compact), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
