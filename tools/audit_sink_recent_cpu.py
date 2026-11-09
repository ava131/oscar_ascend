"""Archive #37-49/#126/#145/#155/#164/#175: sink/recent integration diagnostic.

Executes the existing, separately built AscendC CPU-debug writer/prepare/q4/q1
and merge harness. Uses real sink1024/recent2048 geometry, an independent byte
oracle, permuted physical pages, and poisoned *unused INT2 mirrors*. This is
not an NPU, asynchronous-race, graph-replay or model-quality qualification.
No serving files, kernels, calibration artifacts or acceptance limits change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

from tools.official_reference import CACHE_FORMAT, pack_kv, fixture_tasks_reference
from tools.phase import run_phase

ROOT = Path(__file__).resolve().parents[1]


def dump(path, tensor):
    path.write_bytes(tensor.contiguous().view(torch.uint8).numpy().tobytes())


def make(folder, family, block, context, poison):
    folder.mkdir(parents=True, exist_ok=False)
    sink, recent, speculative, dim, heads = 1024, 2048, 3, 256, 6
    ring, rows = recent + speculative, sink + recent + speculative
    active = 4 if family == "q4" else 1
    n, blocks, prefix = active + 1, 4, 64
    # Extra retained writes model a prior MTP high-water mark, with at most
    # three uncommitted positions. They must not replace a committed window.
    retained = context + max(active, 3)
    assert retained <= blocks * block
    pages = torch.tensor([2, 0, 3, 1])
    position = torch.arange(retained)
    physical, within = pages[position // block], position % block
    row = torch.where(position < sink, position, sink + within % ring)
    generator = torch.Generator().manual_seed(175)
    # These are already BF16-rotated inputs, just as the production ABI takes.
    key = torch.randn(retained, 1, dim, generator=generator).bfloat16()
    value = torch.randn(retained, 1, dim, generator=generator).bfloat16()
    # Large outliers ensure the raw copy cannot accidentally equal clipped KV.
    value[:, 0, 0] = 32
    key[:, 0, 0] = -32
    stride = block * 144
    raw = torch.full((prefix + blocks * stride,), 0x85, dtype=torch.uint8)
    packed = raw[prefix:].view(blocks, block, 1, 144)
    packed[physical, within] = pack_kv(key, value)
    wk = torch.full((blocks, rows, 1, dim), float("nan"), dtype=torch.bfloat16)
    wv = wk.clone()
    tags = torch.full((blocks, rows), -1, dtype=torch.int64)
    # Sequential reference publication resolves ring ownership independently
    # of the kernel's token+ring suppression optimisation.
    for p in range(retained):
        wk[physical[p], row[p]] = key[p]
        wv[physical[p], row[p]] = value[p]
        tags[physical[p], row[p]] = within[p]
    cut = max(sink, context + 1 - recent)
    if poison:
        exact = position[(position < sink) | (position >= cut)]
        # Valid finite, deliberately very wrong packed V; the exact mirror
        # stays intact. Readers must ignore it for sink/recent/current tokens.
        metadata = torch.tensor([1024., -1.], dtype=torch.float32).view(torch.uint8)
        packed[physical[exact], within[exact], 0, 136:144] = metadata
    expected_raw, expected_wk, expected_wv, expected_tags = raw.clone(), wk.clone(), wv.clone(), tags.clone()
    # Touch sink boundary, odd 2051 ring wrap, physical-page boundary and
    # current MTP writes in a single writer launch. Only retained raw owners
    # are chosen, so an older write cannot intentionally invalidate the case.
    candidates = {1022, 1023, 1024, 1025, 2049, 2050, 2051, 2052,
                  block - 2, block - 1, block, block + 1,
                  *range(context, context + active)}
    selected = [p for p in sorted(candidates) if p < retained and
                int(tags[physical[p], row[p]]) == int(within[p])]
    selected = torch.tensor(selected, dtype=torch.int64)
    encoded = pack_kv(key[selected], value[selected])
    expected_raw[prefix:].view_as(packed)[physical[selected], within[selected]] = encoded
    # Break all three output components before the actual writer restores
    # them, including legal 16-byte-offset packed rows.
    packed[physical[selected], within[selected]] = 0x85
    wk[physical[selected], row[selected]] = float("nan")
    wv[physical[selected], row[selected]] = float("nan")
    tags[physical[selected], row[selected]] = -1
    slots = pages[torch.arange(context, context + active) // block] * block + torch.arange(context, context + active) % block
    slots = torch.cat((slots, torch.tensor([-1])))
    store_slots = torch.cat((physical[selected] * block + within[selected], torch.tensor([-1])))
    store_positions = torch.cat((selected, torch.tensor([-1])))
    padding = torch.full((1, 1, dim), float("nan"), dtype=torch.bfloat16)
    store_k, store_v = torch.cat((key[selected], padding)), torch.cat((value[selected], padding))
    q = torch.zeros(n, heads, dim, dtype=torch.bfloat16)
    q[-1] = float("nan")
    qr = q.clone(); qr[-1] = 0
    table = (pages[:, None] * (block // 128) + torch.arange(block // 128)).flatten()[None].int()
    data = dict(q=q, qr=qr, ck=torch.cat((key[context:context + active], padding)),
                cv=torch.cat((value[context:context + active], padding)), rv=torch.eye(dim).bfloat16(),
                raw=expected_raw, wk=expected_wk, wv=expected_wv, tags=expected_tags,
                table=table, starts=torch.tensor([0, active], dtype=torch.int32),
                lens=torch.tensor([context + active], dtype=torch.int32), slots=slots)
    fixture = dict(cpu=data, spec=SimpleNamespace(kv_heads=1, splits=3, recent_tokens=recent),
                   stride=stride, blocks=blocks, scale=1/16, sink_tokens=sink,
                   window_ring_tokens=ring, cache_format=CACHE_FORMAT, cached_quant_ends=[cut])
    files = {**data, "raw_striped": raw, "wk": wk, "wv": wv, "tags": tags, "qr_bf16": q,
             "store_rk": store_k, "store_rv": store_v, "store_k": store_k, "store_v": store_v,
             "store_slots": store_slots, "store_positions": store_positions,
             "store_expected_raw": expected_raw, "store_expected_wk": expected_wk,
             "store_expected_wv": expected_wv, "store_expected_tags": expected_tags,
             "expected_positions": torch.cat((torch.arange(context, context + active), torch.tensor([-1]))),
             "required_status_checks": torch.empty(0, 3, dtype=torch.int64)}
    for name, tensor in files.items():
        dump(folder / (name + ".bin"), tensor)
    dims = (n, heads, 1, dim, context, sink, recent, speculative, block, blocks, prefix, stride, 2, 1, 3, table.shape[1])
    (folder / "shape.txt").write_text(" ".join(map(str, dims)) + "\n")
    (folder / "case_flags.txt").write_text("0\n")
    (folder / "store_tokens.txt").write_text(str(len(store_slots)) + "\n")
    return fixture, selected.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    binary, output = args.binary.resolve(strict=True), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(scope="actual AscendC CPU-debug; no NPU/graph/model result", cases=[],
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
                      "csrc/kernels/store_aligned_int2.cpp", "csrc/kernels/attention_official_tasks.cpp",
                      "csrc/kernels/attention_cv_official_decode.cpp", "tools/official_reference.py",
                      "tools/audit_sink_recent_cpu.py")})
    def save():
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    # none-layout physical block2688 and align-layout2304, separate snapshot
    # storage, real scalar clips/mode0; poisoned and clean runs are paired.
    for family, block, context in (("q4", 2688, 5374), ("q1", 2304, 4354)):
        paired = []
        for poison in (False, True):
            name = f"{family}_b{block}_" + ("poison" if poison else "clean")
            folder, golden = output / name, output / (name + "_golden")
            golden.mkdir()
            fixture, selected = make(folder, family, block, context, poison)
            command = [str(binary), family, str(folder), str(golden), "0"]
            record = dict(name=name, writer_positions=selected, phases=[])
            report["cases"].append(record); save()
            for phase in ("prepare", "execute"):
                if phase == "execute":
                    tasks = torch.frombuffer(bytearray((golden / "tasks.bin").read_bytes()), dtype=torch.int64).reshape(-1, 16).clone()
                    result = fixture_tasks_reference(fixture, tasks, 0)
                    for label, field in (("partial", "partial"), ("lse", "lse"), ("output", "merged_rotated"), ("output_lse", "output_lse")):
                        dump(golden / ("official_expected_" + label + ".bin"), result[field])
                    dump(golden / "rv_bf16.bin", fixture["cpu"]["rv"])
                with tempfile.TemporaryDirectory(prefix="oscar-window-audit-") as work:
                    result = run_phase(name + "_" + phase, command + (["prepare-only"] if phase == "prepare" else []),
                                       cwd=Path(work), log_dir=output / "logs", timeout=180)
                record["phases"].append(dict(name=phase, returncode=result.returncode,
                                             timed_out=result.timed_out, log=result.log))
                save()
                if result.returncode:
                    raise RuntimeError(f"{name}/{phase} failed; saved {output / 'summary.json'}")
                log = Path(result.log).read_text()
                if "[ERROR]" in log:
                    raise RuntimeError(f"{name}/{phase}: SDK reported an error despite exit0")
                if phase == "execute":
                    checks = [json.loads(line) for line in log.splitlines()
                              if line.startswith('{"backend":"ascendc_cpu_debug"')]
                    if len(checks) != 1 or any(checks[0].get(flag) is not True for flag in (
                            "oracle", "writer_bytes_exact", "query_copy_exact", "gm_guards", "inputs_immutable")):
                        raise RuntimeError(f"{name}: complete CPU harness checks missing")
                    record["kernel_checks"] = checks[0]
            paired.append((golden / "output.bin").read_bytes())
            record["status"] = "passed"; save()
        if paired[0] != paired[1]:
            raise RuntimeError("unused sink/recent INT2 mirrors changed the output")
    report["unused_mirror_poison_outputs_bitwise_equal"] = True
    report["status"] = "passed"; save()
    print("SINK_RECENT_CPU", json.dumps(dict(status="passed", cases=len(report["cases"]), report=str(output / "summary.json"))))


if __name__ == "__main__":
    main()
