"""SparsePC and OSCAR hook ownership; host tests, not NPU acceptance."""

import json
import ast
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration import prefix_checkpoint, runtime_api
from test_plugin import platform_module, runner_module


@pytest.fixture(autouse=True)
def restore_plugin(monkeypatch):
    plugin.unregister()
    runtime_api.clear_runtime()
    for key in ("OSCAR_PROFILE_CONTROL", "OSCAR_PASSIVE_TIMING_CONTROL",
                "OSCAR_TIMER_CONTROL", "OSCAR_SERVING_STATS"):
        monkeypatch.delenv(key, raising=False)
    yield
    plugin.unregister()
    runtime_api.clear_runtime()


def sparsepc_stub(monkeypatch, events):
    module = ModuleType("oscar_ascend.integration.sparsepc")

    class Retention:
        def observe(self, request, count):
            events.append(("sparse_cache", request, count))

        def release(self, request_id):
            events.append(("sparse_free", request_id))

        def observe_hit(self, length, blocks=None):
            events.append(("sparse_hit", length))

        def release_for_pressure(self, required):
            events.append(("pressure", required))
            return False

    def install(scheduler):
        events.append("install_sparse")
        scheduler.kv_cache_manager.coordinator._oscar_sparsepc_retention = Retention()

    module.install_sparsepc = install
    module.close_sparsepc_all = lambda: events.append("close_sparse")
    monkeypatch.setitem(sys.modules, module.__name__, module)


def scheduler_module(events):
    class Coordinator:
        def cache_blocks(self, request, count):
            events.append(("native_cache", request, count))
            return "cached"

        def free(self, request_id):
            events.append(("native_free", request_id))
            return "freed"

        def find_longest_cache_hit(self, hashes, maximum):
            return hashes, maximum

        def get_num_blocks_to_allocate(self, request_id, count):
            return count

    class Scheduler:
        def __init__(self):
            self.kv_cache_manager = NS(coordinator=Coordinator())

        def _mamba_block_aligned_split(self, request, num_new_tokens,
                                     num_new_local_computed_tokens=0,
                                     num_external_computed_tokens=0):
            return num_new_tokens

    module = ModuleType("vllm.v1.core.sched.scheduler")
    module.Scheduler = Scheduler
    return module, Coordinator


@pytest.mark.parametrize("oscar,sparse", [(False, False), (True, False),
                                        (False, True), (True, True)])
def test_four_modes_have_one_owner_and_restore_exact_descriptors(monkeypatch, oscar, sparse):
    effective_sparse = sparse and not oscar
    events = []
    sparsepc_stub(monkeypatch, events)
    platform, runner = platform_module(), runner_module()
    scheduler, coordinator_cls = scheduler_module(events)
    modules = [platform, runner, scheduler]
    classes = [platform.NPUPlatform, runner.NPUModelRunner,
               scheduler.Scheduler, coordinator_cls]
    originals = {cls: dict(cls.__dict__) for cls in classes}
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(prefix_checkpoint, "policy_for_scheduler", lambda scheduler: None)
    monkeypatch.setattr(plugin, "_patch_stats_scheduler", lambda module: None)
    monkeypatch.setattr(plugin, "_request_windows_configured", lambda: False)
    monkeypatch.setattr(runtime_api, "ensure_default_runtime_factory",
                        lambda: events.append("runtime_factory"))
    monkeypatch.setenv("OSCAR_ENABLED", str(int(oscar)))
    monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", str(int(sparse)))
    plugin.register()
    installed = tuple(plugin._patches)
    plugin.register()
    assert tuple(plugin._patches) == installed
    assert events.count("runtime_factory") == int(oscar)
    assert (platform.NPUPlatform.__dict__["get_attn_backend_cls"]
            is originals[platform.NPUPlatform]["get_attn_backend_cls"]) is not oscar
    assert (runner.NPUModelRunner.__dict__["get_kv_cache_spec"]
            is originals[runner.NPUModelRunner]["get_kv_cache_spec"]) is not oscar
    if not oscar:
        assert runner.NPUModelRunner().get_kv_cache_spec() == {"native": "spec"}
    instance = scheduler.Scheduler()
    coordinator = instance.kv_cache_manager.coordinator
    assert events.count("install_sparse") == int(effective_sparse)
    assert instance._mamba_block_aligned_split(None, 17) == 17
    assert coordinator.cache_blocks("r", 2304) == "cached"
    hits = ([object()],)
    assert coordinator.find_longest_cache_hit(hits, 2304) == (hits, 2304)
    assert coordinator.get_num_blocks_to_allocate("r", 7) == 7
    assert coordinator.free("r") == "freed"
    assert (("sparse_cache", "r", 2304) in events) is effective_sparse
    assert (("sparse_hit", 2304) in events) is effective_sparse
    if effective_sparse:
        assert events.index(("native_cache", "r", 2304)) < events.index(("sparse_cache", "r", 2304))
        assert events.index(("native_free", "r")) < events.index(("sparse_free", "r"))
    plugin.unregister()
    assert events.count("close_sparse") == int(effective_sparse)
    for cls, descriptors in originals.items():
        assert dict(cls.__dict__) == descriptors


def test_sparse_and_existing_terminal_leases_share_callbacks(monkeypatch):
    events = []
    sparsepc_stub(monkeypatch, events)
    scheduler, cls = scheduler_module(events)
    instance = scheduler.Scheduler()
    coordinator = instance.kv_cache_manager.coordinator
    sys.modules["oscar_ascend.integration.sparsepc"].install_sparsepc(instance)
    coordinator._oscar_prefix_checkpoint_leases = NS(
        observe=lambda request, count: events.append(("terminal_cache", request, count)),
        release=lambda request_id: events.append(("terminal_free", request_id)))
    monkeypatch.setattr(plugin, "_sparsepc_enabled", True)
    plugin._patch_prefix_checkpoint_coordinator(cls)
    plugin._patch_sparsepc_coordinator(cls)
    coordinator.cache_blocks("r", 2304)
    coordinator.free("r")
    assert events[1:] == [("native_cache", "r", 2304), ("terminal_cache", "r", 2304),
                         ("sparse_cache", "r", 2304), ("native_free", "r"),
                         ("terminal_free", "r"), ("sparse_free", "r")]


def test_pressure_recomputes_native_admission_after_reference_release(monkeypatch):
    events = []
    _, cls = scheduler_module(events)
    calls = []
    required = [3]

    def predict(self, request_id, count):
        calls.append((request_id, count))
        return required[0]

    def release(count):
        assert count == 3
        required[0] = 5
        return True

    cls.get_num_blocks_to_allocate = predict
    coordinator = cls()
    coordinator._oscar_sparsepc_retention = NS(release_for_pressure=release)
    plugin._patch_sparsepc_coordinator(cls)
    assert coordinator.get_num_blocks_to_allocate("r", 9) == 3
    assert calls == [("r", 9)]  # Read-only accounting cannot release pages.
    token = plugin._sparsepc_reservation.set((coordinator, 0))
    try:
        assert coordinator.get_num_blocks_to_allocate("r", 9) == 5
    finally:
        plugin._sparsepc_reservation.reset(token)
    assert calls == [("r", 9), ("r", 9), ("r", 9)]


def test_zero_reservation_allocation_has_scope_but_accounting_does_not(monkeypatch):
    _, cls = scheduler_module([])
    coordinator = cls()
    releases = []
    coordinator._oscar_sparsepc_retention = NS(
        release_for_pressure=lambda count: releases.append(count) or False)
    class Manager:
        def allocate_slots(self, request, count, reserved_blocks=0):
            return self.coordinator.get_num_blocks_to_allocate(request, count)
    monkeypatch.setattr(plugin, "_sparsepc_enabled", True)
    plugin._patch_sparsepc_cache_manager(NS(KVCacheManager=Manager))
    plugin._patch_sparsepc_coordinator(cls)
    manager = Manager()
    manager.coordinator = coordinator
    assert coordinator.get_num_blocks_to_allocate("r", 7) == 7
    assert releases == []
    assert manager.allocate_slots("r", 7) == 7
    assert releases == [7]
    assert plugin._sparsepc_reservation.get() == (None, 0)


def test_native_same_step_admission_barrier_never_reclaims(monkeypatch):
    _, cls = scheduler_module([])
    coordinator = cls()
    coordinator.block_pool = NS(num_gpu_blocks=10)
    coordinator._oscar_sparsepc_retention = NS(
        release_for_pressure=lambda count: pytest.fail("native barrier must be preserved"))
    plugin._patch_sparsepc_coordinator(cls)
    token = plugin._sparsepc_reservation.set((coordinator, 0))
    try:
        assert coordinator.get_num_blocks_to_allocate("r", 11) == 11
    finally:
        plugin._sparsepc_reservation.reset(token)


def test_combined_checkpoint_behavior_matches_performance_milestone(monkeypatch):
    """Execute milestone checkpoint wrappers as the independent comparator."""
    source = subprocess.check_output(
        ["git", "show", "fb1a507882009f884ea81ae79e213b49d5ded971:oscar_ascend/plugin.py"],
        text=True)
    names = {"_patch_prefix_checkpoint_scheduler", "_patch_prefix_checkpoint_coordinator"}
    tree = ast.Module(body=[node for node in ast.parse(source).body
                            if isinstance(node, ast.FunctionDef) and node.name in names],
                      type_ignores=[])
    results = []
    for baseline in (True, False):
        events = []
        module, coordinator_cls = scheduler_module(events)
        originals = {name: getattr(coordinator_cls, name)
                     for name in ("find_longest_cache_hit", "get_num_blocks_to_allocate")}
        class Leases:
            def __init__(self, coordinator, policy):
                events.append("terminal_init")
            def observe(self, request, count):
                events.append(("terminal_cache", request, count))
            def release(self, request):
                events.append(("terminal_free", request))
            def release_all(self):
                pass
        monkeypatch.setattr(prefix_checkpoint, "PrefixCheckpointLeases", Leases)
        monkeypatch.setattr(prefix_checkpoint, "policy_for_scheduler",
                            lambda scheduler: NS(alignment_tokens=2304, state_block_tokens=768))
        monkeypatch.setattr(prefix_checkpoint, "split_prefix_checkpoint", lambda *args: 2304)
        if baseline:
            namespace = {"__package__": "oscar_ascend", "_prefix_checkpoint_leases": set(),
                         "_patch": lambda cls, name, wrap: setattr(cls, name, wrap(getattr(cls, name)))}
            exec(compile(tree, "milestone_checkpoint_wrappers", "exec"), namespace)
            namespace["_patch_prefix_checkpoint_scheduler"](module)
        else:
            monkeypatch.setenv("OSCAR_ENABLED", "1")
            monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", "1")
            monkeypatch.setattr(runtime_api, "ensure_default_runtime_factory", lambda: None)
            monkeypatch.setattr(plugin, "_callbacks", {})
            plugin.register()
            assert not plugin._sparsepc_enabled
            plugin._patch_prefix_checkpoint_scheduler(module)
        scheduler = module.Scheduler()
        coordinator = scheduler.kv_cache_manager.coordinator
        assert scheduler._mamba_block_aligned_split("r", 5000) == 2304
        coordinator.cache_blocks("r", 2304)
        coordinator.free("r")
        for name, original in originals.items():
            assert getattr(coordinator_cls, name) is original
        assert not hasattr(coordinator, "_oscar_sparsepc_retention")
        results.append(events)
        plugin.unregister()
    assert results[0] == results[1]


@pytest.mark.parametrize("positional", [False, True])
def test_sparse_pressure_respects_reserved_blocks_and_restores_scope(monkeypatch, positional):
    events = []
    _, coordinator_cls = scheduler_module(events)
    free_count = [4]
    calls = []

    def predictor(self, request_id, count, apply_admission_cap=False):
        return 3

    def release(required):
        calls.append(required)
        if required > free_count[0]:
            free_count[0] += 2
            return True
        return False

    coordinator_cls.get_num_blocks_to_allocate = predictor
    coordinator = coordinator_cls()
    coordinator._oscar_sparsepc_retention = NS(release_for_pressure=release)

    class Manager:
        def allocate_slots(self, request, tokens, reserved_blocks=0, fail=False):
            # The native full-sequence admission gate ignores reservations.
            full = self.coordinator.get_num_blocks_to_allocate(request, tokens, True)
            assert full <= free_count[0]
            required = self.coordinator.get_num_blocks_to_allocate(request, tokens)
            if fail:
                raise RuntimeError("native allocation failure")
            return required <= free_count[0] - reserved_blocks

    module = NS(KVCacheManager=Manager)
    monkeypatch.setattr(plugin, "_sparsepc_enabled", True)
    plugin._patch_sparsepc_cache_manager(module)
    plugin._patch_sparsepc_coordinator(coordinator_cls)
    manager = Manager()
    manager.coordinator = coordinator
    assert manager.allocate_slots("r", 1, 2) if positional else manager.allocate_slots("r", 1, reserved_blocks=2)
    assert calls == [3, 5]
    assert plugin._sparsepc_reservation.get() == (None, 0)
    with pytest.raises(RuntimeError, match="native allocation failure"):
        manager.allocate_slots("r", 1, reserved_blocks=2, fail=True)
    assert plugin._sparsepc_reservation.get() == (None, 0)


@pytest.mark.parametrize("control", ["OSCAR_PROFILE_CONTROL", "OSCAR_PASSIVE_TIMING_CONTROL"])
def test_sparse_only_keeps_retention_with_native_observation(monkeypatch, control):
    events = []
    sparsepc_stub(monkeypatch, events)
    scheduler, _ = scheduler_module(events)
    runner = runner_module()
    for module in (scheduler, runner):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("OSCAR_ENABLED", "0")
    monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", "1")
    monkeypatch.setenv(control, "/tmp/host-test-observer.json")
    monkeypatch.setattr(plugin, "_patch_passive_runner", lambda module: events.append("observe_runner"))
    monkeypatch.setattr(plugin, "_patch_stats_scheduler", lambda module: events.append("observe_scheduler"))
    monkeypatch.setattr(runtime_api, "ensure_default_runtime_factory",
                        lambda: pytest.fail("sparse-only observer requires no OSCAR provider"))
    plugin.register()
    scheduler.Scheduler()
    assert "install_sparse" in events and "observe_runner" in events and "observe_scheduler" in events
    assert runner.NPUModelRunner().get_kv_cache_spec() == {"native": "spec"}


@pytest.mark.parametrize("oscar", [False, True])
def test_enabled_registration_stays_lightweight_in_fresh_process(oscar):
    source = """
import json, sys
baseline = set(sys.modules)
from oscar_ascend.plugin import register, unregister
register()
added = set(sys.modules) - baseline
print(json.dumps(sorted(m for m in added if m.split('.')[0] in
                       {'torch', 'torch_npu', 'vllm', 'vllm_ascend', 'numpy'})))
unregister()
"""
    env = dict(os.environ, OSCAR_ENABLED=str(int(oscar)), OSCAR_SPARSEPC_ENABLED="1")
    assert json.loads(subprocess.check_output([sys.executable, "-c", source],
                                             text=True, env=env)) == []


def test_sparse_only_preserves_real_mtp_prefill_without_oscar_runtime(monkeypatch):
    import torch
    from test_prefill_state_contract_hooks import _native_modules, _runner, _invoke, Mode
    runner_mod, builder_mod = _native_modules(monkeypatch)
    runner, _ = _runner(runner_mod.NPUModelRunner, prefix=True, mode="align")
    monkeypatch.setenv("OSCAR_ENABLED", "0")
    monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", "1")
    monkeypatch.setattr(runtime_api, "ensure_default_runtime_factory",
                        lambda: pytest.fail("sparse-only must not install OSCAR runtime"))
    plugin.register()
    assert _invoke(runner)[0] is Mode.NONE
    assert runner._dummy_run(probe=lambda value: _invoke(value))[0] is Mode.FULL
    builder = builder_mod.AscendGDNAttentionMetadataBuilder()
    builder.vllm_config, builder.num_spec = runner.vllm_config, 3
    common = NS(is_prefilling=torch.tensor([True, False]),
                seq_lens_cpu_upper_bound=torch.tensor([32768, 32772]),
                query_start_loc_cpu=torch.tensor([0, 4, 8], dtype=torch.int32))
    masks = torch.tensor([False, True])
    counts = torch.tensor([1, 2], dtype=torch.int32)
    observed = builder._fold_spec_sized_prefill_chunks_into_spec(common, masks, counts)
    assert observed[0] is masks and observed[1] is counts
    runner.input_batch.num_computed_tokens_cpu[0] = 32768
    assert _invoke(runner)[0] is Mode.FULL


def test_sparse_install_failure_restores_already_patched_seams(monkeypatch):
    runner = runner_module()
    original = runner.NPUModelRunner._dummy_run
    del runner.NPUModelRunner._dummy_run
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    monkeypatch.setenv("OSCAR_ENABLED", "0")
    monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", "1")
    with pytest.raises(plugin.OscarHookConflictError, match="required native seam missing"):
        plugin.register()
    assert not plugin.hook_status()["enabled"]
    assert plugin._finder is None
    assert not plugin._patches
    runner.NPUModelRunner._dummy_run = original
