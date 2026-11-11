"""Archive #37-49/#127/#128/#157/#163/#171: real external plugin hook ordering.

The callback and connector adapter methods are production code; native
initialization/hash publication are host fixtures. Real PrefixCheckpointLeases
execute against explicit block/refcount records, without a device runtime.
"""
from types import SimpleNamespace as NS

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration import prefix_checkpoint
from oscar_ascend.integration.offload_protocol import Receipt
from test_offload_scheduler import harness
from test_store_connector import connector_module


@pytest.fixture(autouse=True)
def restore_plugin_hooks():
    plugin.unregister()
    yield
    plugin.unregister()


def hook_fixture(module, h, monkeypatch, *, with_connector=True):
    trace = []
    native_result = object()
    original = h.native.kv_cache_manager.coordinator
    # The existing lease must prove native publication precedes observation.
    h.gdn[-1].block_hash = None

    class Coordinator:
        def __init__(self):
            self.single_type_managers = original.single_type_managers
            self.hash_block_size = original.hash_block_size
            self.block_pool = original.block_pool

        def cache_blocks(self, request, computed):
            trace.append(("native_cache", request.request_id, computed))
            h.gdn[-1].block_hash = (request.block_hashes[5], 1)
            return native_result

        def free(self, request_id):
            trace.append(("native_free", request_id))
            for manager in self.single_type_managers:
                blocks = manager.req_to_blocks.pop(request_id, ())
                self.block_pool.free_blocks([block for block in blocks if not block.is_null])
            return native_result

    coordinator = Coordinator()

    class Connector(module.OscarAscendStoreConnector):
        def bind_oscar_scheduler(self, scheduler):
            trace.append(("connector_bind", scheduler))
            assert hasattr(scheduler.kv_cache_manager.coordinator, "_oscar_prefix_checkpoint_leases")
            return super().bind_oscar_scheduler(scheduler)

        def observe_oscar_checkpoint(self, request, computed):
            trace.append(("connector_observe", request.request_id, computed))
            leases = coordinator._oscar_prefix_checkpoint_leases
            assert request.request_id in leases.blocks_by_request
            assert h.gdn[-1].ref_cnt == 2  # Native owner plus already acquired lease.
            return super().observe_oscar_checkpoint(request, computed)

        def release_oscar_request(self, request_id):
            trace.append(("connector_release", request_id))
            assert request_id not in coordinator._oscar_prefix_checkpoint_leases.blocks_by_request
            return super().release_oscar_request(request_id)

    connector = object.__new__(Connector)
    connector.scheduler = h.connector

    class Scheduler:
        def __init__(self):
            trace.append(("native_init", self))
            self.kv_cache_manager = NS(coordinator=coordinator)
            self.connector = connector if with_connector else None
            self.requests = {h.request.request_id: h.request}

        def _mamba_block_aligned_split(self, request, count, local=0, external=0):
            return count

        # Native scheduler lifecycle seams; these checkpoint-only tests do not
        # execute them. Real observer behavior is exercised in serving_statistics.
        def add_request(self, request):
            self.requests[request.request_id] = request

        def _update_after_schedule(self, output):
            pass

        def update_from_output(self, output, model_output):
            return {}

        def _free_request(self, request):
            self.requests.pop(request.request_id, None)

        def shutdown(self):
            pass

        def make_spec_decoding_stats(self, *args, **kwargs):
            return None

    monkeypatch.setattr(prefix_checkpoint, "policy_for_scheduler", lambda scheduler: h.native._oscar_prefix_checkpoint_policy)
    monkeypatch.setattr(plugin, "_request_windows_configured", lambda: False)
    native_methods = (Scheduler.__init__, Scheduler._mamba_block_aligned_split,
                      Coordinator.cache_blocks, Coordinator.free)
    callback = plugin._callbacks["vllm.v1.core.sched.scheduler"]
    callback(NS(Scheduler=Scheduler))
    installed_init = Scheduler.__init__
    callback(NS(Scheduler=Scheduler))
    assert Scheduler.__init__ is installed_init
    scheduler = Scheduler()
    return NS(scheduler=scheduler, coordinator=coordinator, connector=connector,
              Scheduler=Scheduler, Coordinator=Coordinator, native_methods=native_methods,
              trace=trace, native_result=native_result)


def test_plugin_callback_binds_after_leases_observes_after_publication_and_releases_after_native(
        connector_module, harness, monkeypatch):
    h = harness
    setup = hook_fixture(connector_module, h, monkeypatch)
    assert setup.trace == [("native_init", setup.scheduler), ("connector_bind", setup.scheduler)]
    assert h.connector.native is setup.scheduler
    assert setup.coordinator._oscar_store_connector is setup.connector
    assert setup.coordinator.cache_blocks(h.request, 4608) is setup.native_result
    assert setup.trace[-2:] == [("native_cache", "source", 4608), ("connector_observe", "source", 4608)]
    job, = h.connector.metadata()
    assert job.operation == "save"
    assert [block.ref_cnt for block in (*h.full, h.gdn[-1])] == [2, 2, 3]
    assert setup.coordinator.free("source") is setup.native_result
    assert setup.trace[-2:] == [("native_free", "source"), ("connector_release", "source")]
    # Source ownership is gone; the asynchronous connector still owns pins.
    assert [block.ref_cnt for block in (*h.full, h.gdn[-1])] == [1, 1, 1]
    assert "source" not in h.connector.attempted
    h.connector.completed((Receipt(job.event_id, 0, True, 100),))
    assert [block.ref_cnt for block in (*h.full, h.gdn[-1])] == [1, 1, 1]
    h.connector.completed((Receipt(job.event_id, 1, True, 100),))
    assert [block.ref_cnt for block in (*h.full, h.gdn[-1])] == [0, 0, 0]
    assert len(h.connector.checkpoints) == 1
    plugin.unregister()
    assert (setup.Scheduler.__init__, setup.Scheduler._mamba_block_aligned_split,
            setup.Coordinator.cache_blocks, setup.Coordinator.free) == setup.native_methods


def test_ordinary_coordinator_instance_sharing_patched_class_has_no_offload_callbacks(
        connector_module, harness, monkeypatch):
    h = harness
    setup = hook_fixture(connector_module, h, monkeypatch)
    ordinary = setup.Coordinator()
    assert ordinary.cache_blocks(h.request, 4608) is setup.native_result
    assert setup.trace[-1] == ("native_cache", "source", 4608)
    assert not h.connector.jobs and not h.connector.pinned
    assert not hasattr(ordinary, "_oscar_store_connector")
    assert ordinary.free("source") is setup.native_result
    assert setup.trace[-1] == ("native_free", "source")
    assert not any(event[0] in {"connector_observe", "connector_release"} for event in setup.trace)


def test_apc_without_offload_keeps_existing_native_lease_behavior(
        connector_module, harness, monkeypatch):
    h = harness
    setup = hook_fixture(connector_module, h, monkeypatch, with_connector=False)
    assert setup.trace == [("native_init", setup.scheduler)]
    assert setup.coordinator.cache_blocks(h.request, 4608) is setup.native_result
    assert [block.ref_cnt for block in (*h.full, h.gdn[-1])] == [1, 1, 2]
    assert not h.connector.jobs and not hasattr(setup.coordinator, "_oscar_store_connector")
    setup.coordinator.free("source")
    assert [block.ref_cnt for block in (*h.full, h.gdn[-1])] == [0, 0, 0]
    assert not any(event[0].startswith("connector_") for event in setup.trace)
