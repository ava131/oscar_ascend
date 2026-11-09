"""Archive #37-49/#126/#145/#155/#164/#175: isolated paired NPU diagnostic.

One batch: two authenticated PTs; q1/q4/C4/C16; clipping control; exact-window
INT2-mirror poisoning; page/ring boundaries; repeated eager and changed-input
graph replay. Synthetic activations, four declared layer/head anchors, one
configured NPU: NOT a model benchmark, TP collective test or historical-binary
replay. No production config, PT, native code or kernel is modified/rebuilt.
Copy this single file to shared storage and pass --repo and --shared-dir.
"""
from __future__ import annotations

import argparse
import gc
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

OLD = "9aaebb27f754160c56531538e21a4be52944db45edc058000d3f50926dc3b511"
NEW = "dcc7720d726b1e3802ee016181c83b23e92eb06cb13b8d43cb8ebdc317ef530a"
# Include reported PT-proxy sensitivity at L23/H0, L35/H2 and L55/H1,
# plus the last FULL layer/H3; together exercise all four global KV heads.
ANCHORS = ((23, 0), (35, 2), (55, 1), (63, 3))
FAMILIES = {"q1": (1, "attention_cv_official_decode_q1_out", 1146880),
            "q4": (4, "attention_cv_official_decode_out", 1146880),
            "c4": (85, "attention_cv_official_cluster4_out", 2494464),
            "c16": (337, "attention_cv_official_cluster16_out", 7487488)}
SINK, RECENT, RING, DIM, HEADS = 1024, 2048, 2051, 256, 6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bits(torch, tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8)


def tensor_sha(torch, *tensors):
    result = hashlib.sha256()
    for value in tensors:
        result.update(bits(torch, value).numpy().tobytes())
    return result.hexdigest()


def geometry(torch, family, head):
    active = FAMILIES[family][0]
    block = 2688 if head % 2 == 0 else 2304
    context = 2 * block - 2 if head % 2 == 0 else block + RING - 2
    # q1 simulates retained rejected writes; prefill stores occur after reads.
    retained = context + (3 if family == "q1" else 0)
    pages = torch.tensor([2, 0, 3, 1])
    table = (pages[:, None] * (block // 128) + torch.arange(block // 128)).flatten()[None].int()
    positions = torch.arange(context, context + active)
    slots = pages[positions // block] * block + positions % block
    return dict(active=active, n=active + 1, block=block, context=context,
                retained=retained, blocks=4, prefix=64, stride=block * 144,
                pages=pages, table=table, positions=torch.cat((positions, torch.tensor([-1]))),
                slots=torch.cat((slots, torch.tensor([-1]))),
                cut=max(min(SINK, context), context + 1 - RECENT))


def natural_inputs(torch, g, common_mean):
    rng = torch.Generator().manual_seed(175)
    total = max(g["retained"], g["context"] + g["active"])
    q = (torch.randn(g["n"], HEADS, DIM, generator=rng) * .2).bfloat16()
    k = (torch.randn(total, 1, DIM, generator=rng) * .2 + common_mean.float()).bfloat16()
    v = (torch.randn(total, 1, DIM, generator=rng) * .2).bfloat16()
    k[:, 0, 0] += 2
    v[:, 0, 0] = 3
    q[-1] = 0
    return q, k, v


def cache_reference(torch, g, kr, vr, clips):
    from tools.official_reference import pack_kv
    raw = torch.full((g["prefix"] + g["blocks"] * g["stride"],), 0xA5, dtype=torch.uint8)
    wk = torch.full((g["blocks"], SINK + RING, 1, DIM), float("nan"), dtype=torch.bfloat16)
    wv = wk.clone()
    tags = torch.full((g["blocks"], SINK + RING), -1, dtype=torch.int64)
    count = len(kr)
    positions = torch.arange(count)
    pages, offsets = g["pages"][positions // g["block"]], positions % g["block"]
    raw[g["prefix"]:].view(g["blocks"], g["block"], 1, 144)[pages, offsets] = pack_kv(kr, vr, *clips)
    for p in range(count):
        row = p if p < SINK else SINK + int(offsets[p]) % RING
        wk[pages[p], row] = kr[p]; wv[pages[p], row] = vr[p]; tags[pages[p], row] = offsets[p]
    return dict(raw=raw, wk=wk, wv=wv, tags=tags)


def poison_mirrors(torch, g, raw, component):
    if component not in ("k", "v"):
        raise ValueError("mirror component must be k or v")
    raw = raw.clone()
    p = torch.arange(g["retained"])
    p = p[(p < SINK) | (p >= g["cut"])]
    packed = raw[g["prefix"]:].view(g["blocks"], g["block"], 1, 144)
    offset = 128 if component == "k" else 136
    packed[g["pages"][p // g["block"]], p % g["block"], 0, offset:offset + 8] = torch.tensor(
        [1024., -1.], dtype=torch.float32).view(torch.uint8)
    return raw


def after_current_store(torch, g, cache, current_k, current_v, clips):
    from tools.official_reference import pack_kv
    result = {name: value.clone() for name, value in cache.items()}
    packed = result["raw"][g["prefix"]:].view(g["blocks"], g["block"], 1, 144)
    encoded = pack_kv(current_k[:g["active"]], current_v[:g["active"]], *clips)
    for i in range(g["active"]):
        p = g["context"] + i
        page, within = int(g["pages"][p // g["block"]]), p % g["block"]
        row = p if p < SINK else SINK + within % RING
        packed[page, within] = encoded[i]
        result["wk"][page, row] = current_k[i]
        result["wv"][page, row] = current_v[i]
        result["tags"][page, row] = within
    return result


def fixture(torch, g, qr, kr, vr, rv, cache):
    pad = torch.zeros(1, 1, DIM, dtype=torch.bfloat16)
    current_k = torch.cat((kr[g["context"]:g["context"] + g["active"]], pad))
    current_v = torch.cat((vr[g["context"]:g["context"] + g["active"]], pad))
    indices = sorted({0, min(20, g["active"] - 1), min(21, g["active"] - 1), g["active"] - 1})
    return dict(cpu=dict(q=qr, qr=qr.clone(), ck=current_k, cv=current_v, rv=rv, **cache,
                         starts=torch.tensor([0, g["active"]], dtype=torch.int32),
                         lens=torch.tensor([g["retained"] if g["active"] == 1 else g["context"] + g["active"]], dtype=torch.int32),
                         slots=g["slots"], table=g["table"]),
                spec=SimpleNamespace(dim=DIM, heads=HEADS, kv_heads=1, splits=1,
                                     qlens=(g["active"],), contexts=(g["context"],), recent_tokens=RECENT),
                blocks=g["blocks"], stride=g["stride"], scale=1/16,
                cache_format="striped_rotated_fp32_v3", cached_quant_ends=[g["cut"]],
                sink_tokens=SINK, window_ring_tokens=RING,
                page_assignments=[g["pages"].tolist()], expected={i: None for i in indices})


def validate_tasks(torch, g, tasks, positions):
    if not torch.equal(positions, g["positions"]):
        raise RuntimeError("prepare positions differ, including physical-slot q1 context")
    written = torch.zeros(g["n"], 3, dtype=torch.int32)
    bounds = ((SINK, g["context"]), (0, SINK + g["context"] - g["cut"]))
    for row in tasks.tolist():
        qb, count, head, lo, hi, request, segment, kind, context, start, error = row[:11]
        if error:
            raise RuntimeError("prepare emitted an error task")
        if count <= 0:
            continue
        if not (head == request == start == 0 and context == g["context"] and
                kind == segment and 0 <= kind < 3 and 0 <= qb < qb + count <= g["active"]):
            raise RuntimeError("prepare task owner differs")
        expected = bounds[kind] if kind < 2 else (context, context + qb + count)
        if (lo, hi) != expected:
            raise RuntimeError("prepare source interval differs")
        written[qb:qb + count, kind] += 1
    if not torch.all(written[:g["active"]] == 1) or torch.any(written[g["active"]:]):
        raise RuntimeError("prepare has a gap, overlap or live padding task")


class Arena:
    def __init__(self, torch, device):
        self.torch, self.device, self.guards = torch, device, []

    def empty(self, shape, dtype, *, offset=0):
        torch = self.torch
        size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        start = 64 + offset
        owner = torch.full((start + size + 64,), 0xD7, dtype=torch.uint8, device=self.device)
        self.guards.append((owner, start, size))
        return owner[start:start + size].view(dtype).reshape(shape)

    def copy(self, value, *, offset=0):
        out = self.empty(tuple(value.shape), value.dtype, offset=offset)
        out.copy_(value)
        return out

    def check(self):
        for owner, start, size in self.guards:
            if not self.torch.all(owner[:start] == 0xD7) or not self.torch.all(owner[start + size:] == 0xD7):
                raise RuntimeError("device allocation guard changed")


def paired_metrics(torch, a, b):
    delta = a.float() - b.float()
    return dict(max_abs=float(delta.abs().max()), relative_l2=float(delta.norm() / b.float().norm().clamp_min(1e-30)))


def terminal_summary(report, output):
    families = {}
    for family in FAMILIES:
        cases = [c for c in report["cases"] if c["family"] == family]
        passed = [c for c in cases if c["status"] == "passed"]
        checks = [check for case in passed for check in case["checks"]]
        families[family] = dict(passed=len(passed), attempted=len(cases),
            max_output_error=max((c["output"]["max_abs"] for c in checks), default=None),
            max_lse_error=max((c["lse"]["max_abs"] for c in checks), default=None))
    pair_summary = {}
    for clip in ("production_clip", "clip_off_control"):
        pairs = [p for p in report["pairs"] if p["clip"] == clip and p["status"] == "passed"]
        worst = max(pairs, key=lambda p: p["new_vs_old"]["relative_l2"], default=None)
        pair_summary[clip] = dict(compared=len(pairs), worst=worst)
    failed = [{"case": c["case"], "error": c.get("error")} for c in report["cases"] if c["status"] != "passed"]
    return dict(status=report["status"], physical_device=report["physical_device"],
        artifact_signature=report["artifact_signature"], cases=len(report["cases"]),
        families=families, sampled_pt_pairs=pair_summary, failure_count=len(failed),
        first_failures=failed[:4], fatal_error=report.get("error"), report=str(output / "report.json"))


def run_case(torch, ops, device, cores, g, family, natural, entry, head, clips, save_failure):
    from tools.official_reference import rotate_bf16, error_metrics
    from tools.official_runtime_oracle import sampled_fixture_expected
    arena = Arena(torch, device)
    q, k, v = natural
    rk, rv, mean = (entry[name][head].bfloat16().contiguous() for name in ("Rk", "Rv", "k_mean"))
    dq, dk, dv, drk, drv, dm = [arena.copy(x) for x in (q, k, v, rk, rv, mean)]
    dqr = arena.empty(q.shape, torch.bfloat16)
    centered = arena.empty(k.shape, torch.bfloat16)
    dkr, dvr = arena.empty(k.shape, torch.bfloat16), arena.empty(v.shape, torch.bfloat16)
    torch.matmul(dq, drk, out=dqr); torch.sub(dk, dm, out=centered)
    torch.matmul(centered, drk, out=dkr); torch.matmul(dv, drv, out=dvr)
    torch.npu.synchronize()
    qr, kr, vr = dqr.cpu(), dkr.cpu(), dvr.cpu()
    rotation_checks = {name: error_metrics(actual, wanted) for name, actual, wanted in (
        ("q", qr, rotate_bf16(q, rk)), ("k", kr, rotate_bf16((k - mean).bfloat16(), rk)),
        ("v", vr, rotate_bf16(v, rv)))}
    if not all(c["passed"] for c in rotation_checks.values()):
        save_failure("rotation", dict(actual=(qr, kr, vr), natural=natural, rotations=(rk, rv, mean)))
        raise RuntimeError("BF16 rotation exceeds frozen per-element tolerance")
    cache = cache_reference(torch, g, kr[:g["retained"]], vr[:g["retained"]], clips)
    # The kernel golden consumes actual independently checked rotated inputs,
    # never candidate output or packed bytes; isolates rotation vs codec faults.
    f = fixture(torch, g, qr, kr, vr, rv, cache)
    tensors = {name: arena.copy(x, offset=16 if name == "raw" and head % 2 else 0)
               for name, x in f["cpu"].items()}
    n = g["n"]
    status = arena.empty((g["retained"], 1), torch.int32)
    positions = torch.arange(g["retained"], dtype=torch.int64)
    slots = g["pages"][positions // g["block"]] * g["block"] + positions % g["block"]
    ds, dp = arena.copy(slots), arena.copy(positions)
    def writer(kk, vv, ss, pp, st):
        ops.store_aligned_int2_out(kk, vv, kk, vv, ss, pp, tensors["raw"], tensors["wk"],
            tensors["wv"], tensors["tags"], st, g["block"], g["blocks"], g["prefix"],
            g["stride"], SINK, RING, *clips)
    tensors["raw"].fill_(0xA5); tensors["wk"].fill_(float("nan")); tensors["wv"].fill_(float("nan")); tensors["tags"].fill_(-1)
    writer(dkr[:g["retained"]], dvr[:g["retained"]], ds, dp, status)
    torch.npu.synchronize()
    if torch.any(status):
        save_failure("writer_status", dict(status=status.cpu(), kr=kr, vr=vr))
        raise RuntimeError("history writer status nonzero")
    for name in cache:
        if not torch.equal(bits(torch, tensors[name]), bits(torch, cache[name])):
            save_failure("writer_" + name, dict(actual=tensors[name].cpu(), expected=cache[name], kr=kr, vr=vr))
            raise RuntimeError("history writer differs from independent bytes: " + name)
    seeds = {name: arena.copy(value) for name, value in cache.items()}
    tasks, pos = arena.empty((n * 3, 16), torch.int64), arena.empty((n,), torch.int64)
    part, lse = arena.empty((n, HEADS, 3, DIM), torch.float32), arena.empty((n, HEADS, 3), torch.float32)
    attention_status = arena.empty((n * 3, 2), torch.int32)
    work = arena.empty((cores * FAMILIES[family][2],), torch.uint8)
    stats = arena.empty((cores, 8), torch.int64) if family in ("c4", "c16") else None
    merged, mlse = arena.empty((n, HEADS, DIM), torch.float32), arena.empty((n, HEADS), torch.float32)
    mstatus = arena.empty((n, HEADS), torch.int32)
    rounded, answer = arena.empty((n, HEADS, DIM), torch.bfloat16), arena.empty((n, HEADS, DIM), torch.bfloat16)
    current_status = arena.empty((n, 1), torch.int32)
    current_positions = arena.copy(g["positions"])
    def prepare():
        ops.prepare_official_attention_tasks_out(tensors["starts"], tensors["lens"], tensors["slots"], tasks, pos,
            HEADS, 1, SINK, RECENT, 1, tensors["table"] if family == "q1" else None, family == "q1")
    def execute():
        for name in cache:
            tensors[name].copy_(seeds[name])
        part.fill_(float("nan")); lse.fill_(float("nan")); merged.fill_(float("nan")); answer.fill_(float("nan"))
        attention_status.fill_(-99); mstatus.fill_(-99); current_status.fill_(-99)
        prepare()
        args = [tensors[x] for x in ("q", "qr", "ck", "cv", "rv", "raw", "table", "wk", "wv", "tags")]
        args += [tasks, part, lse, attention_status, work]
        if stats is not None:
            args.append(stats)
        args += [g["block"], g["blocks"], g["prefix"], g["stride"], SINK, RECENT, 3, 1, 1/16, 0, cores]
        getattr(ops, FAMILIES[family][1])(*args)
        ops.merge_lse_out(part.view(n * HEADS, 3, DIM), lse.view(n * HEADS, 3),
                          merged.view(n * HEADS, DIM), mlse.view(-1), mstatus.view(-1))
        rounded.copy_(merged); torch.matmul(rounded, tensors["rv"].T, out=answer)
        # Match production's read-before-write ordering, including long C16.
        writer(tensors["ck"], tensors["cv"], tensors["slots"], current_positions, current_status)
    samples = list(f["expected"])
    golden = sampled_fixture_expected(f, native_current=False, dequant_mode=0)
    expected_answer = torch.stack([golden[i][0] for i in samples])
    expected_lse = torch.stack([golden[i][1] for i in samples])
    original_readonly = {name: value.clone() for name, value in tensors.items() if name not in cache}
    checks = []
    expected_seed = cache
    def check(label, want=expected_answer, want_lse=expected_lse):
        torch.npu.synchronize()
        validate_tasks(torch, g, tasks.cpu(), pos.cpu())
        if any(bool(torch.any(x)) for x in (status, attention_status, mstatus, current_status)):
            save_failure(label + "_status", dict(history_store=status.cpu(), attention=attention_status.cpu(),
                merge=mstatus.cpu(), current_store=current_status.cpu(), tasks=tasks.cpu()))
            raise RuntimeError(label + ": nonzero kernel status")
        if stats is not None and int(stats[:, 0].sum().cpu()) <= 0:
            raise RuntimeError(label + ": mature cluster was not exercised")
        a, l = answer.cpu(), mlse.cpu()
        if not torch.isfinite(a).all() or torch.any(a[-1] != 0) or not torch.isneginf(l[-1]).all():
            raise RuntimeError(label + ": invalid finite/padding domain")
        out_check, lse_check = error_metrics(a[samples].float(), want), error_metrics(l[samples], want_lse)
        if not out_check["passed"] or not lse_check["passed"]:
            save_failure(label, dict(actual=a, lse=l, expected=want, expected_lse=want_lse,
                                     fixture=f, tasks=tasks.cpu(), partial=part.cpu()))
            raise RuntimeError(label + ": independent attention oracle failed")
        for name, before in original_readonly.items():
            if not torch.equal(bits(torch, tensors[name]), bits(torch, before)):
                raise RuntimeError(label + ": reader/writer modified input " + name)
        expected_cache = after_current_store(torch, g, expected_seed, f["cpu"]["ck"], f["cpu"]["cv"], clips)
        for name, wanted in expected_cache.items():
            if not torch.equal(bits(torch, tensors[name]), bits(torch, wanted)):
                save_failure(label + "_current_" + name, dict(actual=tensors[name].cpu(), expected=wanted))
                raise RuntimeError(label + ": current writer changed cache bytes/ownership: " + name)
        arena.check()
        checks.append(dict(label=label, output=out_check, lse=lse_check))
        return a
    outputs = []
    for repeat in range(3):
        part.fill_(float("nan")); lse.fill_(float("nan")); attention_status.fill_(-99)
        execute(); outputs.append(check("eager_" + str(repeat)))
    if not all(torch.equal(bits(torch, outputs[0]), bits(torch, x)) for x in outputs[1:]):
        save_failure("eager_repeat", outputs)
        raise RuntimeError("identical eager inputs produced different outputs")
    for component in ("k", "v"):
        expected_seed = {**cache, "raw": poison_mirrors(torch, g, cache["raw"], component)}
        seeds["raw"].copy_(expected_seed["raw"])
        execute(); poisoned = check("unused_int2_" + component + "_mirror_poison")
        if not torch.equal(bits(torch, outputs[0]), bits(torch, poisoned)):
            save_failure("mirror_poison_" + component, dict(clean=outputs[0], poisoned=poisoned))
            raise RuntimeError("unused sink/recent packed " + component + " mirrors influenced output")
    seeds["raw"].copy_(cache["raw"])
    expected_seed = cache
    addresses = [x.data_ptr() for x in (*tensors.values(), *seeds.values(), tasks, pos, part, lse, answer)]
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        execute()
    for repeat in range(2):
        graph.replay(); a = check("graph_original_" + str(repeat))
        if not torch.equal(bits(torch, a), bits(torch, outputs[0])):
            save_failure("graph_original", dict(eager=outputs[0], graph=a))
            raise RuntimeError("graph replay differs from identical eager execution")
    f["cpu"]["cv"][:g["active"]] += .125
    f["cpu"]["q"][:g["active"]].neg_(); f["cpu"]["qr"].copy_(f["cpu"]["q"])
    for name in ("q", "qr", "cv"):
        tensors[name].copy_(f["cpu"][name]); original_readonly[name].copy_(f["cpu"][name])
    new_golden = sampled_fixture_expected(f, native_current=False, dequant_mode=0)
    want = torch.stack([new_golden[i][0] for i in samples]); want_lse = torch.stack([new_golden[i][1] for i in samples])
    execute(); changed = check("eager_changed", want, want_lse)
    for repeat in range(2):
        graph.replay(); a = check("graph_changed_" + str(repeat), want, want_lse)
        if not torch.equal(bits(torch, changed), bits(torch, a)):
            save_failure("graph_changed", dict(eager=changed, graph=a))
            raise RuntimeError("graph did not consume changed inputs consistently")
    if addresses != [x.data_ptr() for x in (*tensors.values(), *seeds.values(), tasks, pos, part, lse, answer)]:
        raise RuntimeError("graph storage addresses changed")
    return dict(rotation=rotation_checks, checks=checks, writer_bytes_exact=True,
                repeat_exact=True, unused_mirror_independent=True, graph_changed_inputs_exact=True,
                sample_indices=samples, output_sha256=tensor_sha(torch, outputs[0]),
                clusters=int(stats[:, 0].sum().cpu()) if stats is not None else 0), outputs[0][samples]


def worker(args):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    config = json.loads((args.repo / "configs/target.json").read_text())
    ids = config.get("devices")
    if (not isinstance(ids, list) or len(ids) != 4 or len(set(ids)) != 4 or
            any(type(x) is not int or x < 0 for x in ids) or config.get("soc_version") != "ascend910b4"):
        raise ValueError("target.json must select four physical devices and ascend910b4")
    selection = ",".join(map(str, ids))
    inherited = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if inherited is not None and inherited != selection:
        raise ValueError(f"ASCEND_RT_VISIBLE_DEVICES={inherited!r} conflicts with target.json={selection!r}")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = selection
    import torch
    torch.set_num_threads(2)
    from oscar_ascend.rotations import rotation_matrix_digest
    paths = [args.shared_dir / ("oscar-" + digest + ".pt") for digest in (OLD, NEW)]
    before = [sha(p) for p in paths]
    pts = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    if [rotation_matrix_digest(p) for p in pts] != [OLD, NEW]:
        raise ValueError("PT snapshots do not match both benchmark identities")
    for field in ("model_fingerprint", "head_dim", "global_kv_heads", "calibration_profile", "rotation_variant"):
        if pts[0][field] != pts[1][field]:
            raise ValueError("PT pair metadata differs: " + field)
    if pts[0]["head_dim"] != DIM or pts[0]["global_kv_heads"] != 4:
        raise ValueError("requires D256/globalHkv4 PTs")
    from tools.probe_bf16_attention import require_real_npu
    require_real_npu(); torch.npu.set_device(0)
    from tools.build_ops import normalize_soc
    if normalize_soc(torch.npu.get_device_name(0)) != config["soc_version"]:
        raise RuntimeError("selected NPU does not match target SoC")
    from tools.probe_cv_hotshape import _actual_cores
    cores = _actual_cores(torch, config)
    from oscar_ascend.ops.loader import validate_build_artifacts, require_capabilities
    manifest = validate_build_artifacts()
    require_capabilities({v[1] for v in FAMILIES.values()} | {"store_aligned_int2_out", "prepare_official_attention_tasks_out", "merge_lse_out"})
    from tools.official_reference import load_acceptance
    load_acceptance()
    report = dict(scope=__doc__, status="running", physical_device=ids[0], configured_devices=ids,
                  pt_matrix_sha256=[OLD, NEW], pt_file_sha256=before, script_sha256=sha(__file__),
                  artifact_signature=manifest["signature"], artifact_sha256=manifest["sha256"],
                  cases=[], pairs=[], model_quality="not_measured", performance="not_measured")
    source_files = ["csrc/kernels/store_aligned_int2.cpp", "csrc/kernels/attention_official_tasks.cpp",
                    "csrc/kernels/attention_cv_official_decode.cpp", "csrc/kernels/attention_cv_official_cluster4.cpp",
                    "csrc/kernels/attention_cv_official_cluster16.cpp", "tools/official_reference.py",
                    "tools/official_runtime_oracle.py", "configs/target.json", "configs/acceptance_official_bf16.json"]
    report["source_sha256"] = {p: sha(args.repo / p) for p in source_files}
    def save():
        target = args.output / "report.json"
        temp = target.with_suffix(".tmp"); temp.write_text(json.dumps(report, indent=2) + "\n"); temp.replace(target)
    save()
    try:
        for layer, head in ANCHORS:
            name = f"model.layers.{layer}.self_attn.attn"
            for family in FAMILIES:
                g = geometry(torch, family, head)
                natural = natural_inputs(torch, g, pts[0]["layers"][name]["k_mean"][head])
                input_sha = tensor_sha(torch, *natural)
                for label, clips in (("production_clip", (.96, .92)), ("clip_off_control", (0., 0.))):
                    outputs = []
                    for side, pt in zip(("old", "new"), pts):
                        case_id = f"L{layer}H{head}_{family}_{label}_{side}"
                        record = dict(case=case_id, input_sha256=input_sha, family=family, block=g["block"],
                                      context=g["context"], cached_quant_end=g["cut"], status="running")
                        report["cases"].append(record); save()
                        def failure(stage, payload):
                            path = args.output / (case_id + "_" + stage + ".pt")
                            torch.save(payload, path); record["failure_tensors"] = str(path)
                        try:
                            result, out = run_case(torch, torch.ops.oscar_ascend_ops, torch.device("npu:0"), cores,
                                                   g, family, natural, pt["layers"][name], head, clips, failure)
                            sample_path = args.output / (case_id + "_sample.pt")
                            torch.save(out, sample_path)
                            result["sample_output"] = str(sample_path)
                            record.update(result, status="passed"); outputs.append(out)
                        except Exception as error:
                            record.update(status="failed", error=str(error)); outputs.append(None)
                            if "failure_tensors" not in record:
                                failure("reproduce", dict(natural=natural, geometry=g,
                                    rotation_entry=pt["layers"][name], head=head, clips=clips))
                            print("PIPELINE_CASE_FAILED", json.dumps(dict(case=case_id, error=str(error))), flush=True)
                            save()
                            # Numeric mismatches should not waste the other
                            # independent checks. A failed device sync cannot
                            # safely reuse this context; retain partial evidence.
                            torch.npu.synchronize()
                        save(); gc.collect()
                    pair = dict(layer=layer, head=head, family=family, clip=label,
                                status="passed" if all(x is not None for x in outputs) else "failed")
                    if pair["status"] == "passed":
                        pair["new_vs_old"] = paired_metrics(torch, outputs[1], outputs[0])
                    report["pairs"].append(pair)
                    print("PIPELINE_PAIR", json.dumps(pair), flush=True)
                    save()
        if before != [sha(p) for p in paths] or report["source_sha256"] != {p: sha(args.repo / p) for p in source_files}:
            raise RuntimeError("input PT/source/config changed during diagnostic")
        report.update(status="passed" if all(c["status"] == "passed" for c in report["cases"]) else "failed", inputs_unchanged=True)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        save()
        print("PIPELINE_DONE", json.dumps(terminal_summary(report, args.output)), flush=True)
    return 0 if report["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--shared-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.repo = args.repo.resolve(strict=True); args.shared_dir = args.shared_dir.resolve(strict=True)
    sys.path.insert(0, str(args.repo))
    if args.worker:
        raise SystemExit(worker(args))
    if args.timeout <= 0:
        raise ValueError("timeout must be positive")
    args.output = (args.output or args.shared_dir / ("oscar-pipeline-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))).resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    from tools.phase import run_phase
    command = [sys.executable, str(Path(__file__).resolve()), "--repo", str(args.repo),
               "--shared-dir", str(args.shared_dir), "--output", str(args.output), "--worker"]
    result = run_phase("accuracy_pipeline", command, cwd=args.repo, log_dir=args.output, timeout=args.timeout)
    if result.timed_out and (args.output / "report.json").is_file():
        path = args.output / "report.json"
        partial = json.loads(path.read_text()); partial.update(status="timed_out", completed=False)
        path.write_text(json.dumps(partial, indent=2) + "\n")
    print("PIPELINE_RUN", json.dumps(dict(returncode=result.returncode, timed_out=result.timed_out,
                                         output=str(args.output), log=result.log)), flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
