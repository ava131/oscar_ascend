from itertools import product

import pytest

from oscar_ascend.sparsepc import CheckpointStore, Placement
from oscar_ascend.sparsepc.strategies import fixed_interval_positions
from oscar_ascend.sparsepc_config import SPARSEPC_DEFAULTS


def test_positions_match_reference_including_partial_intervals_and_page_clipping():
    for interval, block in product((1, 4, 11, 16, 30), (1, 4, 16)):
        placement = Placement({
            **SPARSEPC_DEFAULTS, "kernel_block_size": block, "checkpoint_interval": interval,
        }, 128)
        for end in range(129):
            upstream = fixed_interval_positions(end, interval, block)
            assert placement.positions(end) == upstream
            assert placement.between(end // 2, end) == [p for p in upstream if p > end // 2]


def test_histogram_observes_positive_overlaps_then_solves_once_and_freezes():
    cfg = {**SPARSEPC_DEFAULTS, "strategy": "hist_exp_decay", "warmup_requests": 4,
           "num_checkpoints": 3, "kernel_block_size": 16, "checkpoint_interval": 32,
           "bin_size": 8, "recompute_attn_weight": 0.3}
    placement = Placement(cfg, 256)
    for observation in (0, 0, 44, 70, 130):
        placement.observe(observation)
    assert placement.tracker.n_obs == 3
    assert placement.positions(96) == [32, 64, 96]
    placement.observe(179)
    upstream = placement.tracker._fixed_positions
    expected = sorted({p // 16 * 16 for p in upstream} - {0})
    assert expected and placement.positions(256) == expected
    for observation in (212, 33, 14):
        placement.observe(observation)
    assert placement.tracker.n_obs == 4
    assert placement.tracker._n_solves == 1
    assert placement.between(48, 130) == [p for p in expected if 48 < p <= 130]


def test_empty_dp_retains_fixed_interval_placement():
    cfg = {**SPARSEPC_DEFAULTS, "strategy": "hist_exp_decay", "warmup_requests": 1,
           "kernel_block_size": 32}
    placement = Placement(cfg, 1024)
    placement.observe(1)
    assert placement.solved and placement.frozen is None
    assert placement.positions(1024) == [256, 512, 768, 1024]


def test_all_rank_generation_barrier_and_capacity_before_during_after_eviction():
    store = CheckpointStore(100, 2)
    g = store.reserve("k", 32, "prompt", 75)
    assert store.used_bytes == (75, 75)
    assert store.contains("k") and store.ready("k") is None
    assert store.reserve("k", 32, "other-producer", 5) is None
    assert not store.prepared(g, 1, 60)
    assert not store.prepared(g, 1, 60)
    assert store.used_bytes == (75, 60)
    assert store.acquire("k", "consumer") is None
    assert store.prepared(g, 0, 65) and store.ready("k") == g
    assert store.acquire("k", "consumer") == store.acquire("k", "consumer") == g
    assert store.acquire("k", "second") == g
    assert store.reserve("next", 64, "other", 95) is None
    assert store.reserve("later", 96, "other", 95) is None
    assert store.ready("k") is None and not store.drain_drops()
    store.release(g, "consumer")
    store.release(g, "consumer")
    assert not store.drain_drops()
    store.release(g, "second")
    assert store.drain_drops() == (g,)
    assert not store.dropped(g, 0) and store.used_bytes == (0, 60)
    assert not store.dropped(g, 0)
    assert store.reserve("next", 64, "other", 95) is None
    assert store.dropped(g, 1) and not store.dropped(g, 1)
    assert store.used_bytes == (0, 0)
    new = store.reserve("k", 32, "other", 95)
    assert new != g and not store.prepared(g, 0, 65) and store.present(new)


def test_cancel_partial_capture_and_reuse_key_while_old_generation_drains():
    store = CheckpointStore(100, 2)
    old = store.reserve("prefix", 16, "prompt-A", 40)
    store.prepared(old, 1, 30)
    store.discard(old)
    new = store.reserve("prefix", 16, "prompt-B", 40)
    assert new != old
    assert not store.prepared(old, 0, 30)
    assert not store.dropped(old, 0)  # no drop command issued yet
    assert store.drain_drops() == (old,)
    assert store.dropped(old, 0) is False
    assert store.dropped(old, 1)
    store.prepared(new, 0, 40)
    store.prepared(new, 1, 40)
    assert store.ready("prefix") == new
    assert store.used_bytes == (40, 40)
    assert not store.prepared(new, 0, 41)
    assert store.ready("prefix") is None


def test_fifo_evicts_whole_oldest_prefix_and_trims_smallest_cut_of_oversized_prefix():
    store = CheckpointStore(60, 1)
    a = store.reserve("a16", 16, "A", 10)
    b = store.reserve("a32", 32, "A", 10)
    c = store.reserve("b16", 16, "B", 40)
    for g, n in ((a, 10), (b, 10), (c, 40)):
        store.prepared(g, 0, n)
    assert store.acquire("a32", "reader") == b
    store.release(b, "reader")
    assert store.reserve("b32", 32, "B", 20) is None
    assert store.drain_drops() == (a, b)
    assert store.ready("b16") == c
    for g in (a, b):
        store.dropped(g, 0)
    d = store.reserve("b32", 32, "B", 20)
    store.prepared(d, 0, 20)
    assert store.reserve("b8", 8, "B", 15) is None
    assert not store.drain_drops()
    assert store.reserve("b48", 48, "B", 15) is None
    assert store.drain_drops() == (c,)
    assert store.ready("b32") == d


def test_oversize_one_capture_does_not_evict_existing_entries():
    store = CheckpointStore(32, 1)
    g = store.reserve("one", 16, "p", 32)
    assert store.reserve("two", 32, "other", 48) is None
    assert store.contains("one")
    assert not store.drain_drops()
    assert not store.prepared(g, 0, 0)
    assert store.drain_drops() == (g,)
    with pytest.raises(ValueError):
        store.dropped(g, 1)


def test_incoming_fixed_interval_batch_trims_shallow_cuts_before_allocating():
    store = CheckpointStore(110, 4)
    sizes = [(p, 25) for p in range(256, 16385, 256)]
    selected = store.select_cuts(sizes)
    assert selected == [15616, 15872, 16128, 16384]
    for p in reversed(selected):
        assert store.reserve(("A", p), p, "A", 25) is not None
    assert not store.drain_drops() and store.used_bytes == (100,) * 4


def test_ordered_replacement_funds_each_rank_once_and_only_after_its_delete():
    store = CheckpointStore(100, 2)
    old = store.reserve("old", 8, "A", 90)
    store.prepared(old, 0, 70)
    store.prepared(old, 1, 90)
    deep = store.reserve_ordered("new32", 32, "B", 65)
    deeper = store.reserve_ordered("new48", 48, "B", 35)
    assert deep and deeper
    assert store.reserve_ordered("new16", 16, "B", 1) is None
    assert store.drain_drops() == (old,) and store.used_bytes == (100, 100)
    with pytest.raises(RuntimeError, match="ordered drop"):
        store.prepared(deep, 1, 64)
    assert not store.dropped(old, 1)
    assert not store.prepared(deep, 1, 60)
    assert not store.prepared(deeper, 1, 25)
    assert store.used_bytes == (100, 85) and store.ready("new48") is None
    assert store.dropped(old, 0)
    assert store.prepared(deep, 0, 55)
    assert store.prepared(deeper, 0, 30)
    assert store.used_bytes == (85, 85)


def test_ordered_replacement_never_borrows_a_leased_reader_or_retired_capture_twice():
    store = CheckpointStore(10, 1)
    old = store.reserve("old", 8, "A", 10)
    store.prepared(old, 0, 10)
    assert store.acquire("old", "reader") == old
    assert store.reserve_ordered("x", 16, "B", 10) is None
    assert not store.drain_drops()
    store.release(old, "reader")
    x = store.reserve_ordered("x", 16, "B", 10)
    # x is superseded before worker dispatch. Only the final capture may
    # execute; drop acknowledgements still retire both old generation IDs.
    y = store.reserve_ordered("y", 32, "C", 10)
    assert x and y and not store.contains("x")
    assert store.drain_drops() == (old, x)
    assert store.used_bytes == (10,)
    assert store.dropped(old, 0)
    assert store.dropped(x, 0)
    assert store.prepared(y, 0, 9)
    assert store.used_bytes == (9,) and store.ready("y") == y
