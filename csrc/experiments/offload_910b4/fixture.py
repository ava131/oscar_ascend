"""Archive #37-49/#126-128/#145/#148/#164: independent offload fixtures.

D.4: store and fused history/window/current readers are exercised unchanged;
the old full-history restore (6499.8-6655.1ms) is never a production route.
Only this bounded offline oracle materializes rows. No performance claim is
made: the fixture checks exact transferred bytes and frozen v4 numerics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from oscar_ascend.integration.offload_payload import describe_runtime_caches
from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout
from tools.official_reference import (CACHE_FORMAT, fixture_tasks_reference,
                                      load_acceptance, pack_kv, rotate_bf16)


FAMILIES = {"q1": 1, "q4": 4, "c4": 85, "c16": 337}


def tensor_bytes(value):
    return value.contiguous().view(torch.uint8).numpy().tobytes()


def expected_tasks(active, *, context, heads, splits, sink, recent):
    """Single-request ownership oracle, including every inactive/padding slot."""
    tile = 128 // heads
    rows = []
    for token in range(active + 1):
        live = token < active
        count = min(tile, active - token) if live and token % tile == 0 else (0 if live else -1)
        ctx = context if live else 0
        cut = max(min(sink, ctx), ctx + 1 - recent)
        intervals = ((min(sink, ctx), ctx), (0, min(sink, ctx) + ctx - cut),
                     (ctx, ctx + token + max(count, 0)))
        for kind, (begin, end) in enumerate(intervals):
            if count <= 0:
                begin = end = 0
            width = (end - begin + splits - 1) // splits
            for split in range(splits):
                first = min(end, begin + split * width)
                last = min(end, first + width)
                rows.append([token, count, 0, first, last, 0, kind * splits + split,
                             kind, ctx, 0, 0, 0, 0, 0, 0, 0])
    return torch.tensor(rows, dtype=torch.int64)


def make_fixture(folder: Path, family: str, *, cold: bool = False, cores: int = 2):
    if family not in FAMILIES:
        raise ValueError("unknown official reader family")
    if type(cores) is not int or not 1 <= cores <= 20:
        raise ValueError("kernel cores must be an integer in [1, 20]")
    load_acceptance()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261109)
    torch.set_num_threads(1)
    active, dim, hk, hq = FAMILIES[family], 256, 1, 6
    context, sink, recent, speculative, blocks, splits = 512, 64, 16, 3, 8, 1
    # A bounded synthetic native-style pool: two metadata128 blocks/page,
    # unused SSM/padding tails and conv bytes all remain observable canaries.
    slot = SlotLayout(dim, dim, hk, 4)
    ssm_bytes, conv_bytes = 256 * slot.token_bytes + 128, 64
    rows = sink + recent + speculative
    padding = ((rows * (dim * 4 + 8) + 64 + 31) // 32) * 32
    layout = HybridPageLayout(slot, conv_bytes, ssm_bytes, 128,
                              native_page_size_bytes=conv_bytes + ssm_bytes + padding)
    snapshots = SnapshotLayout(layout, sink, recent, speculative)
    block = layout.block_size
    source_pages, target_pages = [1, 3, 5, 7], [2 if cold else 1, 4, 5, 7]
    transfer_source = [1, 3] if cold else [3]
    transfer_target = [2, 4] if cold else [4]
    raw = torch.full((blocks * layout.page_size_bytes,), 0x85, dtype=torch.uint8)
    wk, wv, tags = snapshots.views(raw, blocks)
    tags.fill_(-1)
    packed = raw.as_strided((blocks, block, hk, slot.slot_bytes),
                            (ssm_bytes, slot.token_bytes, slot.slot_bytes, 1),
                            blocks * conv_bytes)
    state = SimpleNamespace(raw=raw, packed=packed, window_key=wk, window_value=wv,
                            window_tags=tags, num_blocks=blocks, snapshots=snapshots,
                            cache_format=CACHE_FORMAT,
                            spec=SimpleNamespace(block_size=block, layout=layout))
    provider = SimpleNamespace(layers={"full": state})
    # The public descriptor path validates all physical aliases used by service.
    descriptors = describe_runtime_caches(provider, {"full": packed})
    descriptor = descriptors[0]
    descriptor.validate_block_mapping(descriptor, transfer_source, transfer_target)
    initial_pool = raw.clone()

    h = torch.ones(1, 1)
    while h.shape[0] < dim:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    rotation = (h / dim**.5).bfloat16()
    value_rotation = rotation.flip(0).contiguous()
    total = context + active
    key = rotate_bf16(torch.randn(total, hk, dim).bfloat16(), rotation)
    value = rotate_bf16(torch.randn(total, hk, dim).bfloat16(), value_rotation)
    q = rotate_bf16(torch.randn(active + 1, hq, dim).bfloat16(), rotation)
    q[-1] = float("nan")
    qr = q.clone(); qr[-1] = 0
    poison_row = torch.full((1, hk, dim), float("nan"), dtype=torch.bfloat16)

    def physical(position, pages):
        page, within = divmod(position, block)
        return pages[page] * block + within

    codes = pack_kv(key[:context], value[:context])
    for position in range(context):
        page, within = divmod(physical(position, source_pages), block)
        packed[page, within] = codes[position]
        row = snapshots.row_for_position(position)
        wk[page, row] = key[position]
        wv[page, row] = value[position]
        tags[page, row] = within

    # Preserve complete reader history, while bounding repeated simulator
    # fixture setup. The real writer creates every sink/ring snapshot and
    # quantizes 121 rows, including the physical-page crossing. Only the other
    # 391 packed rows come from the independent oracle. Sequential launches
    # are essential: sparse intervals on the same page cannot share a launch
    # because the native latest-ring-owner check assumes contiguous slots.
    intervals = ((0, 64), (237, 275), (493, 512))
    initial_packed = initial_pool.as_strided(packed.shape, packed.stride(), blocks * conv_bytes)
    initial_packed.copy_(packed)
    key_chunks, value_chunks, slot_chunks, position_chunks, writer_chunks = [], [], [], [], []
    offset = 0
    for begin, end in intervals:
        key_chunks.extend((key[begin:end], poison_row))
        value_chunks.extend((value[begin:end], poison_row))
        slot_chunks.extend([physical(i, source_pages) for i in range(begin, end)] + [-1])
        position_chunks.extend(list(range(begin, end)) + [end])
        writer_chunks.append({"begin": begin, "end": end, "offset_rows": offset,
                              "tokens": end - begin + 1})
        offset += end - begin + 1
        for position in range(begin, end):
            page, within = divmod(physical(position, source_pages), block)
            initial_packed[page, within].fill_(0x85)
    store_key, store_value = torch.cat(key_chunks), torch.cat(value_chunks)
    store_slots = torch.tensor(slot_chunks, dtype=torch.int64)
    store_positions = torch.tensor(position_chunks, dtype=torch.int64)

    columns = (total + 127) // 128
    table = torch.tensor([[source_pages[(i * 128) // block] * (block // 128)
                           + i % (block // 128) for i in range(columns)]], dtype=torch.int32)
    target_table = torch.tensor([[target_pages[(i * 128) // block] * (block // 128)
                                  + i % (block // 128) for i in range(columns)]], dtype=torch.int32)
    slots = torch.tensor([physical(context + i, source_pages) for i in range(active)] + [-1], dtype=torch.int64)
    target_slots = torch.tensor([physical(context + i, target_pages) for i in range(active)] + [-1], dtype=torch.int64)
    current_k = torch.cat((key[context:], store_key[-1:]))
    current_v = torch.cat((value[context:], store_value[-1:]))
    task_table = expected_tasks(active, context=context, heads=hq, splits=splits,
                                sink=sink, recent=recent)
    oracle = {"cpu": {"q": q, "qr": qr, "ck": current_k, "cv": current_v,
                      "rv": value_rotation, "raw": packed.contiguous().view(torch.uint8).flatten(),
                      "wk": wk.clone(), "wv": wv.clone(), "tags": tags.clone(),
                      "table": table, "slots": slots},
              "spec": SimpleNamespace(kv_heads=hk, splits=splits, recent_tokens=recent),
              "stride": block * slot.token_bytes, "blocks": blocks, "scale": dim**-.5,
              "cache_format": CACHE_FORMAT, "cached_quant_ends": [context + 1 - recent]}
    goldens = fixture_tasks_reference(oracle, task_table, 0)
    positions = torch.tensor(list(range(context, total)) + [-1], dtype=torch.int64)
    data = {"pool": initial_pool, "expected_pool": raw, "q": q, "expected_qr": qr,
            "ck": current_k, "cv": current_v, "rv": value_rotation, "table": table,
            "target_table": target_table, "slots": slots, "target_slots": target_slots,
            "starts": torch.tensor([0, active], dtype=torch.int32),
            "lens": torch.tensor([total], dtype=torch.int32), "expected_positions": positions,
            "expected_tasks": task_table, "store_k": store_key, "store_v": store_value,
            "store_slots": store_slots, "store_positions": store_positions,
            "expected_partial": goldens["partial"], "expected_lse": goldens["lse"],
            "expected_output": goldens["merged_rotated"], "expected_output_lse": goldens["output_lse"]}
    files = {}
    for name, tensor in data.items():
        payload = tensor_bytes(tensor)
        if name == "pool":
            # Host fixture preparation only: feed the simulator file-restored
            # packed bytes without changing the oracle or production kernels.
            from oscar_ascend.integration.offload_files import FileCache
            cache = FileCache(folder / "file-roundtrip", max(len(payload) * 2, 1 << 20), 0)
            with cache.engine_session():
                cache.put("fixture/pool", [memoryview(payload)], len(payload))
                restored = b"".join(bytes(chunk) for chunk in cache.read("fixture/pool", bytearray(1 << 20)))
                if restored != payload:
                    raise ValueError("file-restored simulator payload differs")
                payload = restored
        (folder / (name + ".bin")).write_bytes(payload)
        files[name] = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    manifest = {"schema": 1, "family": family, "soc": "ascend910b4", "dequant_mode": 0,
                "geometry": {"n": active + 1, "active": active, "hq": hq, "hk": hk,
                    "dim": dim, "context": context, "sink": sink, "recent": recent,
                    "speculative": speculative, "blocks": blocks, "block": block,
                    "splits": splits, "columns": columns, "cores": cores,
                    "packed_offset": blocks * conv_bytes, "packed_stride": ssm_bytes,
                    "snapshot_offset": snapshots.base(blocks), "snapshot_stride": padding,
                    "key_bytes": snapshots.key_bytes, "value_bytes": snapshots.value_bytes},
                "descriptor_identity": descriptor.identity,
                "components": [{"name": c.name, "base_offset_bytes": c.base_offset_bytes,
                    "block_stride_bytes": c.block_stride_bytes, "block_bytes": c.block_bytes}
                    for c in descriptor.components],
                "transfer_source_ids": transfer_source, "transfer_target_ids": transfer_target,
                "local_prefix_ids": [] if cold else [1], "cold": cold,
                "writer": {"intervals": [list(item) for item in intervals],
                    "chunks": writer_chunks, "live_rows": 121, "padding_rows": 3,
                    "independently_preseeded_packed_rows": 391,
                    "all_snapshots_produced_by_real_writer": True},
                "files": files, "acceptance": "configs/acceptance_official_bf16.json",
                "atol": .005, "rtol": .005,
                "scope": "synthetic physical256 SoA, unchanged production kernels; no GDN arithmetic, graph, model or service qualification"}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=tuple(FAMILIES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cold", action="store_true", help="Restore both complete prefix pages into different physical IDs")
    parser.add_argument("--cores", type=int, default=2, help="Kernel launch grid only; tensor inputs and independent goldens are unchanged")
    args = parser.parse_args()
    result = make_fixture(args.output, args.family, cold=args.cold, cores=args.cores)
    print(json.dumps({"status": "fixture_ready", "family": args.family,
                      "files": len(result["files"])}), flush=True)
