"""Host-only sparsePC placement and native page ownership contracts."""

import itertools
import sys
import time
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

from oscar_ascend.integration.sparsepc import (
    PlacementPlanner, SparseCheckpointRetention, SparseGeometry, install_sparsepc,
    _geometry,
)
from oscar_ascend.integration.sparsepc_placement import laplace_smoothing, solve_positions


class Pool:
    def __init__(self, blocks):
        self.blocks = blocks
        self.touches = []
        self.frees = []

    def touch(self, blocks):
        self.touches.extend(b.block_id for b in blocks)
        for block in blocks:
            block.ref_cnt += 1

    def free_blocks(self, blocks):
        self.frees.extend(b.block_id for b in blocks)
        for block in blocks:
            assert block.ref_cnt > 0
            block.ref_cnt -= 1

    def get_num_free_blocks(self):
        return sum(b.ref_cnt == 0 for b in self.blocks)


@pytest.fixture
def setup(monkeypatch):
    utils = ModuleType("vllm.v1.core.kv_cache_utils")
    utils.make_block_hash_with_group_id = lambda value, gid: (value, gid)
    utils.BlockHashListWithBlockSize = lambda values, base, target: values[target // base - 1::target // base]
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    def create(*, page_bytes=100, budget=1000, planner=None, groups=1):
        full_block = NS(block_id=0, block_hash=("h1", 0), is_null=False, ref_cnt=1)
        full = NS(block_size=16, kv_cache_group_id=0, use_eagle=True,
                  req_to_blocks={"a": [full_block]})
        blocks = [full_block]
        managers = []
        for group in range(1, groups + 1):
            block = NS(block_id=group, block_hash=("h1", group), is_null=False, ref_cnt=1)
            blocks.append(block)
            managers.append(NS(block_size=16, kv_cache_group_id=group,
                               req_to_blocks={"a": [block]}))
        pool = Pool(blocks)
        coordinator = NS(block_pool=pool, hash_block_size=16)
        geometry = SparseGeometry(16, page_bytes, tuple(managers), (full,))
        planner = planner or PlacementPlanner(1024, 16, strategy="fixed_interval", interval=16)
        retention = SparseCheckpointRetention(coordinator, geometry, planner, budget)
        request = NS(request_id="a", num_prompt_tokens=32, block_hashes=["h1", "h2"])
        return retention, request, pool, managers, full
    return create


def test_reference_constrained_objective_matches_exhaustive_subsets():
    counts = [0., 1., 4., 1., 2., 8., 3., 1.]
    candidates = [16, 48, 80, 112]
    hist = laplace_smoothing(np.asarray(counts), 1.)
    def objective(positions):
        checkpoints = [0] + [p // 16 for p in positions]
        return sum((depth - max(p for p in checkpoints if p <= depth)) * weight
                   for depth, weight in enumerate(hist))
    for budget in (1, 2, 3, 8):
        actual = solve_positions(counts, 16, budget, candidates)
        expected_cost = min(objective(subset)
                            for size in range(min(budget, len(candidates)) + 1)
                            for subset in itertools.combinations(candidates, size))
        assert objective(actual) == pytest.approx(expected_cost)
        assert set(actual) <= set(candidates)
        assert len(actual) <= budget
    assert solve_positions(counts, 16, 16, []) == []


def test_warmup_preserves_native_retention(setup):
    planner = PlacementPlanner(1024, 16, strategy="hist_exp_decay")
    retention, request, pool, _, _ = setup(planner=planner)
    retention.observe(request, 16)
    assert planner.candidates == {16}
    assert not pool.touches and not retention.pages
    for _ in range(99):
        retention.observe_hit(32)
    assert not planner.started
    assert not planner.allows(16)


def test_background_dp_obeys_observed_candidates():
    planner = PlacementPlanner(1024, 16, strategy="hist_exp_decay")
    planner.observe_endpoint(16)
    planner.observe_endpoint(128)
    try:
        for _ in range(100):
            planner.observe(128)
        deadline = time.monotonic() + 15
        while planner.positions is None and time.monotonic() < deadline:
            planner.poll()
            time.sleep(.01)
        assert planner.positions is not None
        assert planner.positions <= {16, 128}
        assert planner.observations == 100
        planner.observe(512)
        assert planner.observations == 100
    finally:
        planner.close()


def test_fixed_interval_rounds_to_physical_joint_geometry():
    planner = PlacementPlanner(65536, 2304, strategy="fixed_interval", interval=256)
    assert planner.allows(2304)
    assert not planner.allows(256)
    assert not planner.started


def test_real_state_reference_and_release_preserve_native_owners(setup):
    retention, request, pool, _, _ = setup()
    retention.observe(request, 16)
    assert pool.touches == [1]
    assert pool.blocks[0].ref_cnt == 1
    assert pool.blocks[1].ref_cnt == 2
    retention.observe(request, 16)
    assert pool.touches == [1]
    retention.release("a")
    assert pool.blocks[1].ref_cnt == 1
    assert retention.retained_bytes == 0
    retention.release("a")
    assert pool.frees == [1]


def test_shared_checkpoint_charged_once_and_freed_after_last_owner(setup):
    retention, request, pool, managers, full = setup(budget=100)
    for manager in [full] + managers:
        manager.req_to_blocks["b"] = manager.req_to_blocks["a"]
    retention.observe(request, 16)
    other = NS(request_id="b", num_prompt_tokens=32, block_hashes=request.block_hashes)
    retention.observe(other, 16)
    assert retention.retained_bytes == 100
    assert pool.touches == [1]
    retention.release("a")
    assert pool.frees == []
    retention.release("b")
    assert pool.frees == [1]


@pytest.mark.parametrize("kind", ["hash", "missing", "null", "unowned", "full_hash"])
def test_missing_or_unpublished_group_never_retained(setup, kind):
    retention, request, pool, managers, full = setup(groups=2)
    block = managers[-1].req_to_blocks["a"][0]
    if kind == "hash":
        block.block_hash = None
    elif kind == "missing":
        managers[-1].req_to_blocks["a"] = []
    elif kind == "null":
        block.is_null = True
    elif kind == "unowned":
        block.ref_cnt = 0
    else:
        full.req_to_blocks["a"][0].block_hash = ("wrong", 0)
    retention.observe(request, 16)
    assert not pool.touches and not retention.pages


def test_partial_decode_and_speculative_positions_not_retained(setup):
    retention, request, pool, _, _ = setup()
    for position in (-1, 0, 4, 15, 33, 48):
        retention.observe(request, position)
    assert not pool.touches


def test_budget_is_atomic_across_gdn_groups(setup):
    retention, request, pool, _, _ = setup(groups=2, budget=100)
    retention.observe(request, 16)
    assert not pool.touches
    assert retention.retained_bytes == 0


def test_pressure_releases_only_optional_owner_and_reports_changed(setup):
    retention, request, pool, _, _ = setup()
    retention.observe(request, 16)
    assert not retention.release_for_pressure(0)
    assert retention.release_for_pressure(1)
    assert pool.blocks[1].ref_cnt == 1
    assert not retention.release_for_pressure(1)
    assert not retention.requests


def test_disabled_install_does_not_inspect_scheduler(monkeypatch):
    monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", "0")
    assert install_sparsepc(object()) is None


def test_close_stops_planner_and_is_idempotent(setup):
    retention, request, pool, _, _ = setup()
    retention.observe(request, 16)
    retention.close()
    retention.close()
    assert retention.closed and retention.planner.closed
    assert pool.frees == [1]


def test_per_request_checkpoint_limit(setup):
    retention, request, pool, managers, full = setup(budget=100000)
    request.num_prompt_tokens = 320
    request.block_hashes = [f"h{i}" for i in range(1, 21)]
    for manager in [full] + managers:
        manager.req_to_blocks["a"] = [
            NS(block_id=manager.kv_cache_group_id * 100 + i,
               block_hash=(value, manager.kv_cache_group_id), is_null=False, ref_cnt=1)
            for i, value in enumerate(request.block_hashes)]
    pool.blocks = full.req_to_blocks["a"] + managers[0].req_to_blocks["a"]
    for position in range(16, 321, 16):
        retention.observe(request, position)
    assert len(retention.requests["a"]) == 16
    assert len(pool.touches) == 16


@pytest.mark.parametrize("oscar", [False, True])
def test_native_and_oscar_physical_geometry(monkeypatch, oscar):
    interface = ModuleType("vllm.v1.kv_cache_interface")
    class FullAttentionSpec:
        block_size = 32 if oscar else 16
    class MambaSpec:
        block_size = 16
        mamba_cache_mode = "align"
    class OscarSpec(FullAttentionSpec):
        storage_block_size = 32
        metadata_block_view = False
    interface.FullAttentionSpec = FullAttentionSpec
    interface.MambaSpec = MambaSpec
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    full = OscarSpec() if oscar else FullAttentionSpec()
    coordinator = NS(single_type_managers=[NS(kv_cache_spec=full), NS(kv_cache_spec=MambaSpec())],
                     lcm_block_size=full.block_size,
                     kv_cache_config=NS(num_blocks=10, kv_cache_tensors=[NS(size=1280), NS(size=1280)]))
    scheduler = NS(cache_config=NS(enable_prefix_caching=True, mamba_cache_mode="align"),
                   block_size=full.block_size, kv_cache_manager=NS(coordinator=coordinator))
    geometry = _geometry(scheduler)
    assert geometry.page_bytes == 256
    assert geometry.alignment == full.block_size
    scheduler.cache_config.mamba_cache_mode = "all"
    with pytest.raises(ValueError, match="align"):
        _geometry(scheduler)


def test_install_after_cleanup_recreates_live_retention(monkeypatch, setup):
    from oscar_ascend.integration import sparsepc
    template, _, _, _, _ = setup()
    coordinator = template.coordinator
    coordinator.max_model_len = 1024
    scheduler = NS(kv_cache_manager=NS(coordinator=coordinator))
    monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", "1")
    monkeypatch.setenv("OSCAR_ENABLED", "0")
    monkeypatch.setattr(sparsepc, "_geometry", lambda value: template.geometry)
    first = install_sparsepc(scheduler)
    assert install_sparsepc(scheduler) is first
    sparsepc.close_sparsepc_all()
    assert first.closed and first.planner.closed
    second = install_sparsepc(scheduler)
    assert second is not first and not second.closed
    sparsepc.close_sparsepc_all()
    assert second.closed


def test_combined_install_never_constructs_retention_or_planner(monkeypatch):
    monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", "1")
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    assert install_sparsepc(object()) is None


def test_actual_native_accounting_query_does_not_release_retention(monkeypatch):
    from test_prefix_checkpoint_retention import _setup
    from test_runtime_native import definitions
    from oscar_ascend import plugin
    cache, scheduler, _, interface, _ = _setup(monkeypatch, 100, "control")
    states = tuple(m for m in cache.single_type_managers
                   if isinstance(m.kv_cache_spec, interface.MambaSpec))
    full = tuple(m for m in cache.single_type_managers if m not in states)
    geometry = SparseGeometry(cache.lcm_block_size, 1, states, full)
    retention = SparseCheckpointRetention(
        cache, geometry, PlacementPlanner(262144, geometry.alignment,
                                         strategy="fixed_interval", interval=256))
    request = NS(request_id="accounting", num_prompt_tokens=6912, num_tokens=6912,
                 num_computed_tokens=0, has_encoder_inputs=False,
                 block_hashes=[i.to_bytes(8, "big") for i in range(6912 // cache.hash_block_size)])
    try:
        for endpoint in (2304, 4608, 6912):
            cache.new_step_starts()
            cache.remove_skipped_blocks(request.request_id, request.num_computed_tokens)
            cache.allocate_new_blocks(request.request_id, endpoint + 3, endpoint, 0)
            cache.cache_blocks(request, endpoint)
            retention.observe(request, endpoint)
            request.num_computed_tokens = endpoint
        predictor = definitions("references/vllm/vllm/v1/core/kv_cache_coordinator.py",
            "sparsepc_native_predictor", set(),
            {"CrossAttentionManager": type("NoCross", (), {})}, monkeypatch,
            methods=[("KVCacheCoordinator", "get_num_blocks_to_allocate")]).get_num_blocks_to_allocate
        monkeypatch.setattr(type(cache), "get_num_blocks_to_allocate", predictor, raising=False)
        query = definitions("references/vllm/vllm/v1/core/sched/scheduler.py",
            "sparsepc_native_accounting_query", set(), {}, monkeypatch,
            methods=[("Scheduler", "_request_remaining_blocks")])._request_remaining_blocks
        cache._oscar_sparsepc_retention = retention
        scheduler.max_model_len = 262144
        scheduler.kv_cache_manager.empty_kv_cache_blocks = NS(
            blocks=tuple([] for _ in cache.single_type_managers))
        request.num_tokens = 200000
        before = (len(retention.pages), cache.block_pool.get_num_free_blocks(),
                  tuple(block.ref_cnt for block in cache.block_pool.blocks))
        predicted = query(scheduler, request)
        # Exercise real memory pressure below the native capacity+1 sentinel;
        # passing only because a native admission barrier was preserved is
        # insufficient to prove that accounting queries are side-effect free.
        assert before[1] < predicted <= cache.block_pool.num_gpu_blocks
        plugin._patch_sparsepc_coordinator(type(cache))
        assert plugin._sparsepc_reservation.get() == (None, 0)
        assert query(scheduler, request) == predicted
        after = (len(retention.pages), cache.block_pool.get_num_free_blocks(),
                 tuple(block.ref_cnt for block in cache.block_pool.blocks))
        assert before[:2] == (9, 77)
        assert after == before
    finally:
        retention.close()
        plugin.unregister()


def test_actual_native_hash_pool_turnover_and_optional_release(monkeypatch, capsys):
    from test_prefix_checkpoint_retention import _setup
    from oscar_ascend import plugin

    cache, scheduler, _, interface, _ = _setup(monkeypatch, 100, "control")
    states = tuple(m for m in cache.single_type_managers
                   if isinstance(m.kv_cache_spec, interface.MambaSpec))
    full = tuple(m for m in cache.single_type_managers if m not in states)
    geometry = SparseGeometry(cache.lcm_block_size, 1, states, full)
    planner = PlacementPlanner(262144, geometry.alignment, strategy="fixed_interval", interval=256)
    retention = SparseCheckpointRetention(cache, geometry, planner)
    request = NS(request_id="real-state", num_prompt_tokens=6912, num_tokens=6912,
                 num_computed_tokens=0, has_encoder_inputs=False,
                 block_hashes=[i.to_bytes(8, "big") for i in range(6912 // cache.hash_block_size)])
    try:
        for endpoint in (2304, 4608, 6912):
            cache.new_step_starts()
            cache.remove_skipped_blocks(request.request_id, request.num_computed_tokens)
            cache.allocate_new_blocks(request.request_id, endpoint + 3, endpoint, 0)
            cache.cache_blocks(request, endpoint)
            request.num_computed_tokens = endpoint
            retention.observe(request, endpoint)
        assert len(retention.requests[request.request_id]) == 3
        assert len(retention.pages) == 9  # Three real GDN groups, three endpoints.
        hit_blocks, hit_before = cache.find_longest_cache_hit(request.block_hashes, 6911)
        assert hit_before == 2304  # Native per-group EAGLE trimming remains authoritative.
        retention.observe_hit(hit_before, hit_blocks)
        assert retention.retained_hit_count == 1
        assert "SPARSEPC_HIT checkpoint_tokens=2304" in capsys.readouterr().out
        cache.free(request.request_id)
        retention.release(request.request_id)
        assert cache.block_pool.get_num_free_blocks() == 99
        assert all(block.ref_cnt == 0 for block in cache.block_pool.blocks if not block.is_null)
    finally:
        retention.close()
        plugin.unregister()


def test_hit_logging_requires_all_retained_groups_and_is_rate_limited(setup, capsys):
    retention, request, pool, managers, full = setup(groups=2)
    hits = [full.req_to_blocks["a"]] + [m.req_to_blocks["a"] for m in managers]
    retention.observe_hit(16, hits)  # Native hit without sparse ownership.
    assert retention.retained_hit_count == 0
    retention.observe(request, 16)
    retention.observe_hit(0, hits)
    retention.observe_hit(16, hits[:-1])  # Incomplete recurrent group coverage.
    replacement = NS(**vars(hits[-1][0]))  # Same id is insufficient.
    retention.observe_hit(16, hits[:-1] + [[replacement]])
    assert retention.retained_hit_count == 0
    assert capsys.readouterr().out == ""
    for _ in range(101):
        retention.observe_hit(16, hits)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 11  # First ten, then the hundredth.
    assert "retained_hits=100 " in lines[-1]
    assert retention.retained_hit_count == 101
    retention.release("a")
    retention.observe_hit(16, hits)
    assert retention.retained_hit_count == 101
    assert capsys.readouterr().out == ""
