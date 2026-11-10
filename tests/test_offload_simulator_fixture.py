"""Archive #37-49/#127/#128/#164: HOST checks of simulator input contracts.

These tests generate independent CPU fixtures in pytest temporary directories.
They do not execute a production writer, CAModel, Memcache or a NPU and cannot
establish simulator/kernel acceptance. Actual execution belongs to replay.py.
"""
import hashlib
import copy
import struct

import pytest
import torch

from csrc.experiments.offload_910b4 import fixture
from tools import official_reference


@pytest.fixture(scope="module", params=[False, True], ids=["mixed", "cold"])
def case(tmp_path_factory, request):
    folder = tmp_path_factory.mktemp("host-offload-fixtures") / "q1"
    manifest = fixture.make_fixture(folder, "q1", cold=request.param)
    blobs = {name: (folder / (name + ".bin")).read_bytes() for name in manifest["files"]}
    return manifest, blobs


def numbers(data, dtype):
    return torch.frombuffer(bytearray(data), dtype=dtype)


def live_inputs(manifest, blobs):
    g = manifest["geometry"]
    slots = numbers(blobs["store_slots"], torch.int64)
    positions = numbers(blobs["store_positions"], torch.int64)
    shape = (-1, g["hk"], g["dim"])
    keys = numbers(blobs["store_k"], torch.bfloat16).reshape(shape)
    values = numbers(blobs["store_v"], torch.bfloat16).reshape(shape)
    live = slots >= 0
    return slots[live], positions[live], keys[live], values[live]


def test_input_receipts_match_actual_bytes_and_writer_accounting(case):
    manifest, blobs = case
    for name, identity in manifest["files"].items():
        assert identity == {"size": len(blobs[name]), "sha256": hashlib.sha256(blobs[name]).hexdigest()}
    g, writer = manifest["geometry"], manifest["writer"]
    slots = numbers(blobs["store_slots"], torch.int64)
    assert g["context"] == 512 and g["block"] == 256 and g["blocks"] == 8
    assert g["context"] % g["block"] == 0
    assert slots.numel() == 124
    assert int((slots >= 0).sum()) == writer["live_rows"] == 121
    assert int((slots < 0).sum()) == writer["padding_rows"] == 3
    assert writer["independently_preseeded_packed_rows"] == 391
    assert writer["live_rows"] + writer["independently_preseeded_packed_rows"] == g["context"]
    assert writer["all_snapshots_produced_by_real_writer"] is True


def test_separate_writer_launches_preserve_contiguous_page_ownership_and_padding(case):
    manifest, blobs = case
    slots = numbers(blobs["store_slots"], torch.int64).tolist()
    positions = numbers(blobs["store_positions"], torch.int64).tolist()
    keys = numbers(blobs["store_k"], torch.bfloat16).reshape(124, 1, 256)
    values = numbers(blobs["store_v"], torch.bfloat16).reshape(124, 1, 256)
    assert manifest["writer"]["intervals"] == [[0, 64], [237, 275], [493, 512]]
    next_offset = 0
    for chunk in manifest["writer"]["chunks"]:
        begin, end, offset, count = (chunk[k] for k in ("begin", "end", "offset_rows", "tokens"))
        assert offset == next_offset and count == end - begin + 1
        assert positions[offset:offset + count] == list(range(begin, end)) + [end]
        expected_slots = [(1 if p < 256 else 3) * 256 + p % 256 for p in range(begin, end)]
        assert slots[offset:offset + count] == expected_slots + [-1]
        for first, second in zip(expected_slots, expected_slots[1:]):
            if first // 256 == second // 256:
                assert second == first + 1
        assert torch.isfinite(keys[offset:offset + count - 1]).all()
        assert torch.isfinite(values[offset:offset + count - 1]).all()
        assert torch.isnan(keys[offset + count - 1]).all()
        assert torch.isnan(values[offset + count - 1]).all()
        next_offset += count
    assert next_offset == 124
    # The second real writer launch crosses the virtual128 and physical256
    # boundaries; this is not merely several independent single-page writes.
    assert slots[65 + 18:65 + 21] == [511, 768, 769]


def test_only_391_complete_history_rows_are_preseeded_and_all_snapshots_start_empty(case):
    manifest, blobs = case
    g = manifest["geometry"]
    initial, expected = blobs["pool"], blobs["expected_pool"]
    live_slots = set(live_inputs(manifest, blobs)[0].tolist())
    preseeded = 0
    for block in range(g["blocks"]):
        start = g["snapshot_offset"] + block * g["snapshot_stride"]
        assert initial[start:start + g["key_bytes"] + g["value_bytes"]] == (
            b"\x85" * (g["key_bytes"] + g["value_bytes"]))
        tag_start = start + g["key_bytes"] + g["value_bytes"]
        rows = g["sink"] + g["recent"] + g["speculative"]
        assert initial[tag_start:tag_start + rows * 8] == struct.pack("<q", -1) * rows
        for within in range(g["block"]):
            slot = block * g["block"] + within
            offset = g["packed_offset"] + block * g["packed_stride"] + within * 144
            row = initial[offset:offset + 144]
            if block in (1, 3) and slot not in live_slots:
                assert row == expected[offset:offset + 144] and row != b"\x85" * 144
                preseeded += 1
            else:
                assert row == b"\x85" * 144
    assert preseeded == 391


def test_expected_pool_is_fully_explained_by_real_writer_inputs_and_independent_codec(case):
    manifest, blobs = case
    g = manifest["geometry"]
    slots, positions, keys, values = live_inputs(manifest, blobs)
    packed = official_reference.pack_kv(keys, values).reshape(len(slots), -1)
    reconstructed = bytearray(blobs["pool"])
    ring = g["recent"] + g["speculative"]
    for index, (slot, position) in enumerate(zip(slots.tolist(), positions.tolist())):
        block, within = divmod(slot, g["block"])
        offset = g["packed_offset"] + block * g["packed_stride"] + within * 144
        reconstructed[offset:offset + 144] = fixture.tensor_bytes(packed[index])
        # Independent serial last-write-wins algebra; it does not reuse the
        # production writer's look-ahead suppression or SnapshotLayout helper.
        row = position if position < g["sink"] else g["sink"] + within % ring
        base = g["snapshot_offset"] + block * g["snapshot_stride"]
        row_bytes = g["hk"] * g["dim"] * 2
        key_start = base + row * row_bytes
        value_start = base + g["key_bytes"] + row * row_bytes
        tag_start = base + g["key_bytes"] + g["value_bytes"] + row * 8
        reconstructed[key_start:key_start + row_bytes] = fixture.tensor_bytes(keys[index])
        reconstructed[value_start:value_start + row_bytes] = fixture.tensor_bytes(values[index])
        reconstructed[tag_start:tag_start + 8] = struct.pack("<q", within)
    # This also checks every conv byte, SSM tail, padding tail and unused page.
    assert bytes(reconstructed) == blobs["expected_pool"]


def test_mixed_and_cold_transfers_move_complete_physical_prefix_pages(case):
    manifest, blobs = case
    g = manifest["geometry"]
    source = manifest["transfer_source_ids"]
    target = manifest["transfer_target_ids"]
    local = manifest["local_prefix_ids"]
    assert (source, target, local) == (([1, 3], [2, 4], []) if manifest["cold"] else ([3], [4], [1]))
    assert not (set(source) & set(target)) and not (set(target) & set(local))
    assert numbers(blobs["table"], torch.int32).tolist() == [2, 3, 6, 7, 10]
    expected = [4, 5, 8, 9, 10] if manifest["cold"] else [2, 3, 8, 9, 10]
    assert numbers(blobs["target_table"], torch.int32).tolist() == expected
    # The exact next-token position stays in a separate unchanged physical
    # page, while both complete context pages precede it.
    assert numbers(blobs["slots"], torch.int64).tolist() == [1280, -1]
    assert blobs["slots"] == blobs["target_slots"]
    assert g["snapshot_stride"] % 32 == 0
    components = {item["name"]: item for item in manifest["components"]}
    assert components["packed"]["block_bytes"] == 256 * 144
    assert components["snapshot"]["block_bytes"] == 83 * (256 * 4 + 8)


@pytest.mark.parametrize("family,active", [("q1", 1), ("q4", 4), ("c4", 85), ("c16", 337)])
def test_reader_fixture_keeps_full_context_and_cluster_plus_tail_ownership(family, active):
    assert fixture.FAMILIES[family] == active
    tasks = fixture.expected_tasks(active, context=512, heads=6, splits=1, sink=64, recent=16)
    rows = tasks.reshape(active + 1, 3, 16)
    assert torch.equal(rows[:-1, :, 8], torch.full((active, 3), 512))
    leaders = rows[:-1, 0, 1]
    assert int((leaders > 0).sum()) == (active + 20) // 21
    assert int(leaders.clamp_min(0).sum()) == active
    assert rows[-1, :, 1].tolist() == [-1, -1, -1]
    assert rows[0, :, 3:5].tolist() == [[64, 512], [0, 79], [512, 512 + min(active, 21)]]
    if family in ("c4", "c16"):
        assert leaders[active - 1] == 1


def test_numeric_goldens_are_computed_by_independent_oracle_over_full_prefix(tmp_path, monkeypatch):
    observed = {}
    assert fixture.pack_kv is official_reference.pack_kv
    assert fixture.fixture_tasks_reference is official_reference.fixture_tasks_reference

    def capture(oracle, tasks, mode):
        assert mode == 0
        assert oracle["cached_quant_ends"] == [497]
        assert oracle["cpu"]["raw"].numel() == 8 * 256 * 144
        assert tasks[0, 3:5].tolist() == [64, 512]
        result = official_reference.fixture_tasks_reference(oracle, tasks, mode)
        observed.update(result)
        return result

    monkeypatch.setattr(fixture, "fixture_tasks_reference", capture)
    folder = tmp_path / "host-oracle-contract"
    manifest = fixture.make_fixture(folder, "q1")
    assert manifest["acceptance"] == "configs/acceptance_official_bf16.json"
    assert (manifest["atol"], manifest["rtol"]) == (.005, .005)
    for output, oracle_name in (("partial", "partial"), ("lse", "lse"),
                               ("output", "merged_rotated"), ("output_lse", "output_lse")):
        assert (folder / ("expected_" + output + ".bin")).read_bytes() == fixture.tensor_bytes(observed[oracle_name])


@pytest.mark.parametrize("cores", [0, 21, True, 1.5, "2", None])
def test_invalid_launch_grid_fails_before_fixture_directory_creation(tmp_path, cores):
    folder = tmp_path / "not-created"
    with pytest.raises(ValueError, match="cores"):
        fixture.make_fixture(folder, "q1", cores=cores)
    assert not folder.exists()


@pytest.mark.parametrize("family,cold", [("q1", False), ("q1", True), ("q4", False),
                                        ("c4", False), ("c16", False)])
def test_larger_launch_grid_changes_only_manifest_core_count_not_inputs_or_goldens(tmp_path, family, cold):
    baseline, larger = tmp_path / "grid2", tmp_path / "grid20"
    original = fixture.make_fixture(baseline, family, cold=cold)
    selected = fixture.make_fixture(larger, family, cold=cold, cores=20)
    expected = copy.deepcopy(original)
    assert expected["geometry"]["cores"] == 2
    expected["geometry"]["cores"] = 20
    assert selected == expected
    assert set(path.name for path in baseline.iterdir()) == set(path.name for path in larger.iterdir())
    for name in original["files"]:
        assert (baseline / (name + ".bin")).read_bytes() == (larger / (name + ".bin")).read_bytes()


def test_single_core_launch_is_explicitly_supported_without_changing_cache_geometry(tmp_path):
    manifest = fixture.make_fixture(tmp_path / "grid1", "q1", cores=1)
    assert manifest["geometry"]["cores"] == 1
    assert manifest["geometry"]["context"] == 512 and manifest["geometry"]["block"] == 256
