"""Archive #37-49/#173-175: synthetic window/quantization interaction only.

Uses the current sink1024/recent2048/scalar-clip/mode0 contract. Compares
identical input tensors partitioned into one or two prefill chunks. Does not
execute the scheduler, model, GDN, or NPU and does not attribute benchmark
scores or request-rate differences to this mechanism.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from tools.official_reference import pack_kv, unpack_kv, attention_tiles, merge_and_inverse


def main():
    torch.set_num_threads(1)
    dim, query_position, context, sink, recent = 256, 6000, 4096, 1024, 2048
    cut = max(sink, context + 1 - recent)
    rotation = torch.eye(dim, dtype=torch.bfloat16)
    query = torch.zeros(1, 6, dim, dtype=torch.bfloat16)
    query[:, :, :13] = 4
    results = []
    for name, selected in (("sink", 512), ("history", 1500), ("recent", 4095)):
        key = torch.zeros(query_position + 1, 1, dim, dtype=torch.bfloat16)
        value = torch.zeros_like(key)
        key[selected, 0, :13] = 4
        value[selected, 0, :128] = .2
        value[selected, 0, 128:192] = -1
        value[selected, 0, 192:] = 1
        exact = merge_and_inverse([attention_tiles(query, key, value)], rotation).output
        cached_k, cached_v = unpack_kv(pack_kv(key[:context], value[:context], .96, .92), dim, 0)
        def split(kh, vh):
            return merge_and_inverse([
                attention_tiles(query, kh[sink:cut], vh[sink:cut]),
                attention_tiles(query, torch.cat((key[:sink], key[cut:context])),
                                torch.cat((value[:sink], value[cut:context]))),
                attention_tiles(query, key[context:], value[context:]),
            ], rotation).output
        control, quantized = split(key, value), split(cached_k, cached_v)
        assert torch.equal(exact, control), "source splitting alone changed this control"
        delta = float((quantized.float() - exact.float()).abs().max())
        assert (delta > .1) if name == "history" else (delta == 0)
        results.append(dict(selected_tier=name, selected_position=selected,
                            one_chunk_output=float(exact[0, 0, 0]),
                            two_chunks_bf16_control=float(control[0, 0, 0]),
                            two_chunks_int2_history=float(quantized[0, 0, 0]),
                            max_abs=delta))
    report = dict(scope=__doc__, geometry=dict(sink=sink, recent=recent, context=context,
                                              query_position=query_position, history_end=cut),
                  chunks=[[6001], [4096, 1905]], results=results,
                  source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
                      "tools/official_reference.py", "csrc/kernels/attention_official_tasks.cpp",
                      "reports/accuracy_regression_20261031/window_partition_witness.py")})
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(results=results, report=str(path))))


if __name__ == "__main__":
    main()
