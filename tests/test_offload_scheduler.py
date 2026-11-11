"""Archive #37-49/#127/#128/#157/#163/#171: external checkpoint ownership.

Fake native objects expose hash/refcount contracts and explicitly completed
rank receipts. These are protocol tests, not native device execution evidence.
"""
from collections import Counter
import ast
from enum import Enum
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace as NS
import sys

import pytest

from oscar_ascend.integration.offload_protocol import Receipt
from oscar_ascend.integration.offload_scheduler import CheckpointScheduler
from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy, PrefixCheckpointLeases


class Status:
    def __init__(self):
        self.counters = Counter()
        self.events = []

    def record_counter(self, name, amount=1):
        self.counters[name] += amount

    def emit(self, state, **fields):
        self.events.append((state, fields))

    def maybe_summary(self):
        pass


class Pool:
    def __init__(self):
        self.freed = []

    def touch(self, blocks):
        for block in blocks:
            block.ref_cnt += 1

    def free_blocks(self, blocks):
        for block in blocks:
            assert block.ref_cnt > 0
            block.ref_cnt -= 1
            self.freed.append(block.block_id)


class Transport:
    def __init__(self):
        self.missing = set()
        self.lookups = []

    def exists(self, keys):
        self.lookups.append(tuple(keys))
        return tuple(key not in self.missing for key in keys)


@pytest.fixture
def harness(monkeypatch):
    interface = ModuleType("vllm.v1.kv_cache_interface")
    interface.MambaSpec = type("MambaSpec", (), {})
    utils = ModuleType("vllm.v1.core.kv_cache_utils")
    utils.make_block_hash_with_group_id = lambda value, group: (value, group)
    # Native larger-block chain identity is the final constituent block hash.
    utils.BlockHashListWithBlockSize = lambda hashes, old, new: hashes[new // old - 1::new // old]
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    hashes = [index.to_bytes(16, "big") for index in range(16)]
    request = NS(request_id="source", num_prompt_tokens=8000, block_hashes=hashes,
                 num_preemptions=0, num_computed_tokens=4608,
                 status=NS(name="RUNNING"))
    block = lambda block_id, group, index: NS(block_id=block_id, is_null=False,
        block_hash=(hashes[index], group), ref_cnt=1)
    full = [block(11, 0, 2), block(12, 0, 5)]
    gdn = [NS(block_id=0, is_null=True, ref_cnt=0) for _ in range(5)] + [block(26, 1, 5)]
    managers = [NS(block_size=2304, kv_cache_spec=object(), kv_cache_group_id=0,
                   req_to_blocks={"source": full}),
                NS(block_size=768, kv_cache_spec=interface.MambaSpec(), kv_cache_group_id=1,
                   req_to_blocks={"source": gdn})]
    pool, transport, status = Pool(), Transport(), Status()
    coordinator = NS(single_type_managers=managers, hash_block_size=768, block_pool=pool,
                     _oscar_prefix_checkpoint_leases=NS(blocks_by_request={"source": (gdn[-1],)}))
    native = NS(_oscar_prefix_checkpoint_policy=PrefixCheckpointPolicy(2304, 768, ((2304, True),)),
                kv_cache_manager=NS(coordinator=coordinator), requests={"source": request},
                max_num_running_reqs=128)
    leases = PrefixCheckpointLeases(coordinator, native._oscar_prefix_checkpoint_policy)
    leases.blocks_by_request["source"] = (gdn[-1],)
    coordinator._oscar_prefix_checkpoint_leases = leases
    connector = CheckpointScheduler([], 2, "math-identity", transport, status)
    connector.bind(native)
    connector.ready = True
    return NS(connector=connector, request=request, pool=pool, transport=transport,
              status=status, full=full, gdn=gdn, managers=managers, native=native)


def save(h):
    h.connector.observe(h.request, 4608)
    jobs = h.connector.metadata()
    assert len(jobs) == 1 and jobs[0].operation == "save"
    return jobs[0]


def test_dram_eviction_retains_file_checkpoint_and_load_lease(harness, tmp_path):
    from oscar_ascend.integration.offload_files import FileCache
    h = harness
    h.connector.files = FileCache(tmp_path, 1024, 0)
    job = save(h)
    keys = [p.rank_key(r) for p in job.pages for r in range(2)]
    for key in keys:
        h.connector.files.put(key, [b"data"], 4)
    ack(h, job, 0)
    ack(h, job, 1)
    h.transport.missing.update(keys)
    request, load = repeat(h)
    with h.connector.files.transaction() as db:
        assert db.execute("SELECT SUM(count) FROM leases").fetchone()[0] == 1
    ack(h, load, 0)
    with h.connector.files.transaction() as db:
        assert db.execute("SELECT SUM(count) FROM leases").fetchone()[0] == 1
    ack(h, load, 1)
    with h.connector.files.transaction() as db:
        assert db.execute("SELECT SUM(count) FROM leases").fetchone()[0] == 0


def test_unpublished_full_hash_can_be_observed_again_once_ready(harness):
    h = harness
    original = h.full[-1].block_hash
    h.full[-1].block_hash = None
    h.connector.observe(h.request, 4608)
    assert h.connector.metadata() == ()
    assert h.request.request_id not in h.connector.attempted
    h.full[-1].block_hash = original
    assert save(h).endpoint == 4608


def test_retained_checkpoint_accessor_survives_live_table_cleanup(harness):
    h = harness
    leases = h.native.kv_cache_manager.coordinator._oscar_prefix_checkpoint_leases
    original = h.gdn[-1]
    refs = original.ref_cnt
    h.managers[1].req_to_blocks["source"] = []
    assert leases.block_for_request("source", h.managers[1]) is original
    assert original.ref_cnt == refs
    assert leases.block_for_request("missing", h.managers[1]) is None


def test_save_uses_retained_prompt_state_after_live_table_cleanup(harness):
    h = harness
    h.managers[1].req_to_blocks["source"] = []
    job = save(h)
    assert job.pages[-1].block_id == h.gdn[-1].block_id
    assert h.gdn[-1].ref_cnt == 2


def test_busy_save_queues_without_pinning_and_drains_retained_state(harness):
    h = harness
    h.connector.jobs["busy"] = NS(operation="save")
    h.connector.observe(h.request, 4608)
    h.connector.observe(h.request, 4608)
    assert len(h.connector.pending_saves) == 1
    assert h.gdn[-1].ref_cnt == 1
    assert "source" not in h.connector.attempted
    h.managers[1].req_to_blocks["source"] = []
    h.connector.jobs.clear()
    h.connector.drain_pending_saves()
    assert len(h.connector.metadata()) == 1
    assert not h.connector.pending_saves
    assert h.gdn[-1].ref_cnt == 2


def test_pending_save_drops_preempted_generation(harness):
    h = harness
    h.connector.jobs["busy"] = NS(operation="save")
    h.connector.observe(h.request, 4608)
    h.request.num_preemptions += 1
    h.connector.jobs.clear()
    h.connector.drain_pending_saves()
    assert not h.connector.metadata()
    assert not h.connector.pending_saves
    assert h.gdn[-1].ref_cnt == 1


def test_pending_save_finish_never_delays_free(harness):
    h = harness
    h.connector.jobs["busy"] = NS(operation="save", request_id="other")
    h.connector.observe(h.request, 4608)
    assert not h.connector.finished(h.request)
    assert not h.connector.pending_saves
    assert h.gdn[-1].ref_cnt == 1


def test_pending_save_bound(harness):
    h = harness
    h.native.max_num_running_reqs = 0
    h.connector.jobs["busy"] = NS(operation="save")
    h.connector.observe(h.request, 4608)
    assert not h.connector.pending_saves
    assert h.status.counters["save_queue_full"] == 1


def test_pending_duplicate_is_coalesced_after_publication(harness):
    h = harness
    job = save(h)
    h.connector.pending_saves["source"] = (
        job.endpoint, h.connector.save_keys[job.event_id][1], 0)
    ack(h, job, 0)
    h.connector.drain_pending_saves()
    assert h.connector.pending_saves
    ack(h, job, 1)
    h.connector.drain_pending_saves()
    assert not h.connector.pending_saves
    assert not h.connector.metadata()


def test_saturated_loads_do_not_defer_catalog_miss(harness):
    h = harness
    h.connector.jobs = {str(i): NS(operation="load") for i in range(4)}
    assert h.connector.lookup(h.request, 0) == (0, False)
    assert h.transport.lookups == []


def test_saturated_loads_do_not_defer_full_local_hit(harness):
    h = harness
    saved(h)
    h.connector.jobs = {str(i): NS(operation="load") for i in range(4)}
    assert h.connector.lookup(h.request, 4608) == (0, False)
    assert h.transport.lookups == []


def test_saturated_loads_defer_external_candidate(harness):
    h = harness
    saved(h)
    h.connector.jobs = {str(i): NS(operation="load") for i in range(4)}
    assert h.connector.lookup(h.request, 0) == (None, False)
    assert h.status.counters["load_slots_full"] == 1


def ack(h, job, rank, success=True):
    h.connector.completed((Receipt(job.event_id, rank, success,
                                  100 if success else 0, "" if success else "storage failure"),))


def saved(h):
    job = save(h)
    ack(h, job, 1)
    ack(h, job, 0)
    return job


def repeat(h, *, local=0):
    request = NS(**{**vars(h.request), "request_id": "repeat", "num_computed_tokens": local})
    h.native.requests[request.request_id] = request
    external, asynchronous = h.connector.lookup(request, local)
    assert external == 4608 - local and asynchronous
    blocks = NS(blocks=([NS(block_id=101 + i, is_null=False) for i in range(2)],
                        [NS(block_id=201 + i, is_null=False) for i in range(6)]))
    h.connector.allocated(request, blocks, external)
    job, = h.connector.metadata()
    return request, job


def test_save_pins_native_full_and_joint_state_until_all_rank_completion(harness):
    h = harness
    job = save(h)
    assert [(p.group, p.logical_index, p.block_id) for p in job.pages] == [
        (0, 0, 11), (0, 1, 12), (1, 5, 26)]
    assert [b.ref_cnt for b in [*h.full, h.gdn[-1]]] == [2, 2, 2]
    assert not h.connector.checkpoints
    ack(h, job, 0)
    ack(h, job, 0)
    assert not h.connector.checkpoints and not h.pool.freed
    ack(h, job, 1)
    assert len(h.connector.checkpoints) == 1
    assert [b.ref_cnt for b in [*h.full, h.gdn[-1]]] == [1, 1, 1]
    assert h.pool.freed == [11, 12, 26]
    # Exactly-once publication belongs to scheduler job ownership. The barrier
    # need not retain an unbounded completed-event tombstone set.
    ack(h, job, 0)
    ack(h, job, 1)
    assert h.pool.freed == [11, 12, 26]
    assert not h.connector.barrier.receipts
    assert h.status.counters["saved_checkpoints"] == 1


@pytest.mark.parametrize("corruption", ["missing_state", "null_state", "wrong_hash"])
def test_save_requires_actual_joint_native_checkpoint(harness, corruption):
    h = harness
    if corruption == "missing_state":
        h.native.kv_cache_manager.coordinator._oscar_prefix_checkpoint_leases.blocks_by_request.clear()
    elif corruption == "null_state":
        h.gdn[-1].is_null = True
    else:
        h.gdn[-1].block_hash = (b"wrong", 1)
    h.connector.observe(h.request, 4608)
    assert not h.connector.jobs and not h.connector.metadata() and not h.connector.pinned
    assert all(b.ref_cnt == 1 for b in h.full)


def test_failed_save_releases_refs_without_advertising_checkpoint(harness):
    h = harness
    job = save(h)
    ack(h, job, 0, success=False)
    assert not h.pool.freed
    ack(h, job, 1)
    assert h.pool.freed == [11, 12, 26]
    assert not h.connector.checkpoints and not h.connector.save_keys
    assert h.status.counters["transfer_failures"] == 1
    assert h.status.events[-1][0] == "DEGRADED"


def test_request_finish_defers_native_release_until_idle_save_drains(harness):
    h = harness
    job = save(h)
    h.request.status = NS(name="FINISHED_LENGTH_CAPPED")
    assert h.connector.finished(h.request) is True
    # Completion no longer needs the original request object/hash table.
    del h.native.requests[h.request.request_id]
    ack(h, job, 0)
    assert not h.connector.releases
    ack(h, job, 1)
    assert h.connector.releases == ["source"]
    assert not h.connector.deferred
    assert len(h.connector.checkpoints) == 1


def test_external_lookup_checks_every_rank_and_invalidates_evicted_object(harness):
    h = harness
    job = saved(h)
    h.transport.missing.add(job.pages[-1].rank_key(1))
    assert h.connector.lookup(h.request, 0) == (0, False)
    assert not h.connector.checkpoints and not h.connector.selected
    assert len(h.transport.lookups[-1]) == len(job.pages) * 2
    assert h.status.counters["evicted_checkpoints"] == 1


def test_explicit_native_prefix_read_bypass_never_queries_external_cache(harness):
    # Pinned native scheduler calls the connector even after KVCacheManager's
    # local skip_reading_prefix_cache guard; external lookup must honor it too.
    h = harness
    saved(h)
    h.request.skip_reading_prefix_cache = True
    assert h.connector.lookup(h.request, 0) == (0, False)
    assert not h.transport.lookups and not h.connector.selected
    assert h.status.counters["external_read_bypasses"] == 1


def test_partial_local_hit_is_not_overwritten_by_external_restore(harness):
    h = harness
    saved(h)
    request, job = repeat(h, local=2304)
    assert [(p.group, p.logical_index, p.block_id) for p in job.pages] == [
        (0, 1, 102), (1, 5, 206)]
    assert job.local_tokens == 2304 and job.endpoint == 4608
    ack(h, job, 1)
    assert request.request_id not in h.connector.loaded
    ack(h, job, 0)
    assert request.request_id in h.connector.loaded
    assert not any(state == "WORKING" for state, _ in h.status.events)


def test_missing_external_copy_of_local_page_does_not_reject_hit(harness):
    h = harness
    job = saved(h)
    h.transport.missing.add(job.pages[0].rank_key(0))
    request, load = repeat(h, local=2304)
    assert load.endpoint == 4608
    assert len(h.connector.checkpoints) == 1
    assert job.pages[0].rank_key(0) not in h.transport.lookups[-1]


def test_failed_load_never_marks_partial_hybrid_state_as_ready(harness):
    h = harness
    saved(h)
    request, job = repeat(h)
    ack(h, job, 0)
    with pytest.raises(RuntimeError, match="partial hybrid"):
        ack(h, job, 1, success=False)
    assert request.request_id not in h.connector.loaded
    assert h.status.events[-1][0] == "ERROR"
    assert not any(state == "WORKING" for state, _ in h.status.events)


@pytest.mark.parametrize("status, computed, preemptions, works", [
    ("FINISHED_STOPPED", 8001, 0, True), ("FINISHED_LENGTH_CAPPED", 8001, 0, True),
    ("FINISHED_ABORTED", 8001, 0, False), ("RUNNING", 8001, 0, False),
    ("FINISHED_STOPPED", 4608, 0, False), ("FINISHED_STOPPED", 8001, 1, False)])
def test_working_requires_successful_continuation_that_consumed_restored_state(
        harness, status, computed, preemptions, works):
    h = harness
    saved(h)
    request, job = repeat(h, local=2304)
    ack(h, job, 0)
    ack(h, job, 1)
    request.status, request.num_computed_tokens, request.num_preemptions = NS(name=status), computed, preemptions
    assert h.connector.finished(request) is False
    working = [fields for state, fields in h.status.events if state == "WORKING"]
    assert bool(working) == works
    if works:
        assert working[0]["external_tokens"] == 2304
        assert working[0]["remaining_prefill"] == 3392
        assert h.status.counters["external_tokens_reused"] == 2304


def test_native_cancelled_inflight_load_retains_destination_until_finished_recv(harness):
    # Execute pinned native lifecycle methods unchanged. In-flight receive
    # ownership belongs to native WAITING_FOR_REMOTE_KVS, and must not also be
    # announced as finished_sending (native would free the request twice).
    class RequestStatus(Enum):
        RUNNING = 1
        WAITING_FOR_REMOTE_KVS = 2
        WAITING_FOR_STREAMING_REQ = 3
        FINISHED_ABORTED = 4

        @classmethod
        def is_finished(cls, value):
            return value == cls.FINISHED_ABORTED

    path = Path(__file__).resolve().parents[1] / "references/vllm/vllm/v1/core/sched/scheduler.py"
    scheduler_ast = next(node for node in ast.parse(path.read_text()).body
                         if isinstance(node, ast.ClassDef) and node.name == "Scheduler")
    names = {"finish_requests", "_free_request", "_free_blocks", "_update_from_kv_xfer_finished"}
    definitions = [node for node in scheduler_ast.body if isinstance(node, ast.FunctionDef) and node.name in names]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                             *definitions], type_ignores=[])
    namespace = {"RequestStatus": RequestStatus, "remove_all": lambda values, removed: [x for x in values if x not in removed],
                 "logger": NS(debug=lambda *args: None)}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    h = harness
    saved(h)
    request, job = repeat(h)
    # Real native Request is hashable; the ordinary NS transport fixtures are
    # deliberately replaced for methods that touch the inflight request set.
    native_request = type("NativeRequestFixture", (), {})()
    native_request.__dict__.update(vars(request))
    native_request.client_index = 0
    native_request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    native_request.is_finished = lambda: RequestStatus.is_finished(native_request.status)
    freed = []

    def free(req):
        freed.append(req.request_id)
        h.connector.freed(req.request_id)

    native = NS(requests={request.request_id: native_request}, running=[],
                waiting=NS(remove_requests=lambda requests: None),
                skipped_waiting=NS(remove_requests=lambda requests: None),
                finished_recving_kv_req_ids=set(), failed_recving_kv_req_ids=set(),
                _inflight_prefills=set(), finished_req_ids=set(), finished_req_ids_dict=None,
                encoder_cache_manager=NS(free=lambda req: None), kv_cache_manager=NS(free=free),
                connector=NS(update_connector_output=lambda output: None),
                _connector_finished=lambda req: (h.connector.finished(req), None))
    for name in names:
        setattr(native, name, MethodType(namespace[name], native))
    assert native.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED) == [("repeat", 0)]
    assert not freed and "repeat" in native.requests
    ack(h, job, 0)
    assert not freed and request.request_id not in h.connector.loaded
    ack(h, job, 1)
    assert request.request_id not in h.connector.releases
    native._update_from_kv_xfer_finished(NS(finished_recving={"repeat"}, finished_sending=None))
    assert freed == ["repeat"] and "repeat" not in native.requests
    assert request.request_id not in h.connector.loaded
    assert not any(state == "WORKING" for state, _ in h.status.events)


def test_reset_rejects_pending_dma_then_drops_directory_after_completion(harness):
    h = harness
    job = save(h)
    assert h.connector.reset() is False
    assert job.event_id in h.connector.jobs
    ack(h, job, 0)
    ack(h, job, 1)
    assert h.connector.reset() is True
    assert not h.connector.checkpoints and not h.connector.attempted


def test_async_resume_preserves_partial_local_accounting(harness):
    h = harness
    saved(h)
    request, load = repeat(h, local=2304)
    ack(h, load, 0)
    ack(h, load, 1)
    h.connector.allocated(request, None, 0)
    h.connector.allocated(request, None, 0)
    request.num_computed_tokens = 8001
    request.status.name = "FINISHED_LENGTH_CAPPED"
    h.connector.finished(request)
    h.connector.finished(request)
    assert h.status.counters["completed_prefill_tokens"] == 3392
    assert h.status.counters["completed_local_prefix_tokens"] == 2304
    assert h.status.counters["external_tokens_reused"] == 2304
    assert h.status.counters["completed_requests"] == 1


def test_diagnostics_use_existing_lookups_and_rank_barrier(harness):
    from oscar_ascend.integration.serving_stats import ServingStats
    h = harness
    rows=[]
    stats=ServingStats(sink=rows.append)
    h.native._oscar_serving_stats=stats
    stats.registered(h.request)
    job=save(h)
    assert h.connector.lookup(h.request,0)==(0,False)
    assert rows[-1]["outcome"]=="matching_save_inflight"
    ack(h,job,0)
    assert not any(r["event"]=="CHECKPOINT_PUBLISHED" for r in rows)
    ack(h,job,1)
    assert sum(r["event"]=="CHECKPOINT_PUBLISHED" for r in rows)==1
    request,load=repeat(h)
    assert len(h.transport.lookups)==1
    ack(h,load,0); ack(h,load,1)
    assert any(r["event"]=="LOAD_COMPLETE" for r in rows)
