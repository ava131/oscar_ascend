"""Archive #37-49/#127/#128/#157/#163/#174: joint checkpoint control protocol.

Receipts stand for completed rank transfers, never host enqueue success.
Native hash endpoints and model/PT identity must remain distinct from physical
page IDs, request IDs and runtime service settings. No NPU runtime is imported.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import os
from types import SimpleNamespace as NS

import pytest

from oscar_ascend.integration.offload_protocol import (
    Page, Receipt, ReceiptBarrier, cache_identity, digest, prefix_hash)


def receipt(event="store-1", rank=0, **changes):
    return Receipt(event, rank, changes.get("success", True),
                   changes.get("byte_count", 1234), changes.get("error", ""))


def test_receipt_barrier_waits_for_all_distinct_ranks_across_steps():
    barrier = ReceiptBarrier(4)
    assert barrier.add(receipt(rank=3)) is None
    assert barrier.add(receipt(rank=1)) is None
    # A repeated worker output must not count as another rank.
    assert barrier.add(receipt(rank=1)) is None
    assert barrier.add(receipt(rank=0)) is None
    completed = barrier.add(receipt(rank=2))
    assert tuple(r.rank for r in completed) == (0, 1, 2, 3)
    assert all(r.event_id == "store-1" for r in completed)
    assert "store-1" not in barrier.receipts


def test_interleaved_store_and_load_receipts_never_cross_complete():
    barrier = ReceiptBarrier(2)
    assert barrier.add(receipt("save", 0)) is None
    assert barrier.add(receipt("load", 1)) is None
    assert tuple(r.event_id for r in barrier.add(receipt("save", 1))) == ("save", "save")
    assert tuple(r.event_id for r in barrier.add(receipt("load", 0))) == ("load", "load")


def test_failed_rank_is_preserved_for_joint_publication_rejection():
    barrier = ReceiptBarrier(2)
    assert barrier.add(receipt(rank=0)) is None
    completed = barrier.add(receipt(rank=1, success=False, byte_count=0, error="incomplete transfer"))
    assert not all(r.success for r in completed)
    assert completed[1].error == "incomplete transfer"
    assert completed[1].byte_count == 0


@pytest.mark.parametrize("changed", [dict(success=False), dict(byte_count=1235), dict(error="changed")])
def test_rank_receipt_cannot_change_after_first_publication(changed):
    barrier = ReceiptBarrier(4)
    original = receipt(rank=2)
    barrier.add(original)
    with pytest.raises(ValueError, match="changed"):
        barrier.add(replace(original, **changed))
    assert barrier.receipts[original.event_id][2] == original


@pytest.mark.parametrize("rank", [-1, 4])
def test_invalid_rank_cannot_create_pending_transfer(rank):
    barrier = ReceiptBarrier(4)
    with pytest.raises(ValueError):
        barrier.add(receipt(rank=rank))
    assert not barrier.receipts


@pytest.mark.parametrize("world", [0, -1, True, 1.5])
def test_receipt_barrier_requires_explicit_positive_tp_size(world):
    with pytest.raises(ValueError):
        ReceiptBarrier(world)


def native_hashes(count):
    return [hashlib.sha256(f"native-chain-{index}".encode()).digest() for index in range(count)]


def test_prefix_hash_uses_native_chain_endpoint_and_preserves_shared_prefix():
    hashes = native_hashes(36)
    request = NS(block_hashes=hashes, request_id="first")
    fork = NS(block_hashes=hashes[:18] + native_hashes(18), request_id="second")
    assert prefix_hash(request, 2304, 128) == hashes[17].hex()
    assert prefix_hash(request, 4608, 128) == hashes[35].hex()
    assert prefix_hash(request, 2304, 128) == prefix_hash(fork, 2304, 128)
    assert prefix_hash(request, 4608, 128) != prefix_hash(fork, 4608, 128)


@pytest.mark.parametrize("endpoint, granularity", [
    (0, 128), (-128, 128), (2305, 128), (128, 0), (128, -128), (True, 1), (128, True)])
def test_invalid_hash_endpoint_never_selects_an_unrelated_native_hash(endpoint, granularity):
    with pytest.raises(ValueError):
        prefix_hash(NS(block_hashes=native_hashes(36)), endpoint, granularity)


def test_non_byte_native_hash_is_rejected():
    with pytest.raises(TypeError, match="byte"):
        prefix_hash(NS(block_hashes=["already-rendered-hash"]), 128, 128)


def test_rank_keys_retain_checkpoint_identity_and_separate_shards():
    page = Page(2, 7, 100, "model-scope/native-prefix/group2/page7")
    assert page.rank_key(0) != page.rank_key(1)
    # Source physical allocation identity never enters a persistent key.
    assert replace(page, block_id=200).rank_key(0) == page.rank_key(0)
    assert page.rank_key(0).startswith(page.key)


@pytest.fixture
def identity_inputs(tmp_path, monkeypatch):
    from oscar_ascend import rotations

    artifact = tmp_path / "rotations.pt"
    artifact.write_bytes(b"A" * (2 * 1024 * 1024 + 17))
    config = {
        "model": "model-a", "dtype": "bfloat16", "quantization": None,
        "hf_overrides": {}, "sink_tokens": 64, "recent_tokens": 256,
        "k_clip_ratio": .96, "v_clip_ratio": .92, "tensor_parallel_size": 4,
        "speculative_config": {"method": "qwen3_5_mtp", "num_speculative_tokens": 3},
        "rotation_variant": "perhead_center", "experimental_official_math": True,
        "oscar_dequant_policy": "fp32_metadata", "host": "0.0.0.0", "port": 8989}
    monkeypatch.setattr(rotations, "checkpoint_identity", lambda model: (["full"], 256, model))
    monkeypatch.setattr(rotations, "rotation_artifact_path", lambda cfg, model: artifact)
    return config, artifact


def test_cache_identity_hashes_all_rotation_bytes_even_with_preserved_file_metadata(identity_inputs):
    config, artifact = identity_inputs
    before = cache_identity(config)
    stat = artifact.stat()
    with artifact.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b"B")
    os.utime(artifact, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert artifact.stat().st_size == stat.st_size
    assert artifact.stat().st_mtime_ns == stat.st_mtime_ns
    assert cache_identity(config) != before


@pytest.mark.parametrize("key, replacement", [
    ("model", "model-b"), ("dtype", "float16"), ("quantization", "ascend"),
    ("hf_overrides", {"rope_scaling": {"factor": 4}}),
    ("sink_tokens", 32), ("recent_tokens", 128), ("k_clip_ratio", .95),
    ("v_clip_ratio", .91), ("tensor_parallel_size", 2),
    ("speculative_config", {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}),
    ("rotation_variant", "shared_v1"), ("experimental_official_math", False),
    ("oscar_dequant_policy", "bf16_metadata")])
def test_math_model_or_shard_identity_changes_invalidate_cached_prefix(identity_inputs, key, replacement):
    config, _ = identity_inputs
    assert cache_identity({**config, key: replacement}) != cache_identity(config)


def test_service_address_and_cache_pool_capacity_do_not_change_payload_identity(identity_inputs):
    config, _ = identity_inputs
    snapshot = deepcopy(config)
    reordered = dict(reversed(tuple(config.items())))
    reordered.update(host="127.0.0.1", port=7878, devices=[4, 5, 6, 7],
                     max_num_seqs=64, gpu_memory_utilization=.8)
    assert cache_identity(config) == cache_identity(reordered)
    assert config == snapshot
    assert digest({"a": {"b": 1, "c": 2}}) == digest({"a": {"c": 2, "b": 1}})


def test_missing_rotation_file_does_not_produce_a_default_namespace(identity_inputs):
    config, artifact = identity_inputs
    artifact.unlink()
    with pytest.raises(FileNotFoundError):
        cache_identity(config)
