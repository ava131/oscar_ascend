"""Archive #37-49/#127/#128/#157/#163/#171: integrated host byte roundtrip.

Real OSCAR descriptors and connector/scheduler code transfer CPU byte pointers
through an injected store. Native base classes, rank events and completion are
explicit fixtures; this is not NPU, graph, Memcache-service or model acceptance.
"""
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.offload_protocol import ReceiptBarrier
from oscar_ascend.integration import runtime_api
from test_offload_backend import ByteStore, transport
from test_offload_payload import runtime_fixture
from test_offload_scheduler import harness
from test_store_connector import connector_module, worker


@pytest.mark.parametrize("local_tokens", [0, 2304])
def test_four_rank_joint_checkpoint_survives_source_reuse_and_restores_exact_bytes(
        connector_module, harness, monkeypatch, local_tokens):
    module, h = connector_module, harness
    store = ByteStore()
    h.connector.world_size = 4
    h.connector.barrier = ReceiptBarrier(4)
    h.connector.ready = False
    h.connector.transport = transport(store, metadata_only=True)[0]
    h.full[0].block_id, h.full[1].block_id, h.gdn[-1].block_id = 1, 2, 3
    h.request.num_computed_tokens = h.request.num_prompt_tokens
    groups = (NS(layer_names=("mtp", "full")), NS(layer_names=("gdn",)))
    events = []

    class Event:
        def __init__(self):
            self.recorded = self.completed = False
            events.append(self)

        def record(self, stream):
            assert stream == "fake-native-stream"
            self.recorded = True

        def synchronize(self):
            assert self.recorded
            self.completed = True

    monkeypatch.setattr(torch, "npu", NS(Event=Event, current_stream=lambda: "fake-native-stream"), raising=False)
    workers, saved_images = [], {}
    for rank in range(4):
        provider, caches, _, _ = runtime_fixture(count=8, fill=31 + rank, alignment=2 * 1024 * 1024)
        draft_provider, draft_caches, _, _ = runtime_fixture(count=8, fill=81 + rank, alignment=2 * 1024 * 1024)
        provider.layers["mtp"] = draft_provider.layers["full"]
        caches["mtp"] = draft_caches["full"]
        item = worker(module)
        item.rank, item.identity, item.groups = rank, h.connector.identity, groups
        item.transport = transport(store, local_rank=rank)[0]
        item.provider = provider  # Hold all raw owners for the simulated worker.
        monkeypatch.setattr(runtime_api, "require_runtime", lambda provider=provider: provider)
        item.register_kv_caches(caches)
        for layer_name, descriptor in item.descriptors.items():
            source_ids = (3,) if layer_name == "gdn" else (1, 2)
            for source_id in source_ids:
                for component_index, block_range in enumerate(descriptor.ranges((source_id,))):
                    # Arbitrary raw bits exercise preservation of metadata,
                    # BF16 exact snapshots and tags without float conversion.
                    pattern = (torch.arange(block_range.size_bytes) + rank * 41
                               + component_index * 19 + source_id * 7 + len(layer_name)) % 251
                    block_range.byte_view().copy_(pattern.to(torch.uint8))
                    saved_images[rank, layer_name, block_range.component_name, source_id] = block_range.byte_view().clone()
        workers.append(item)

    bridge = object.__new__(module.OscarAscendStoreConnector)
    bridge.world_size, bridge.identity = 4, h.connector.identity
    bridge.scheduler, bridge.status = h.connector, h.status
    bridge.set_xfer_handshake_metadata_pp_aware({(0, item.rank): item.get_handshake_metadata() for item in workers})
    assert h.connector.ready
    h.connector.observe(h.request, h.request.num_computed_tokens)
    save_job, = h.connector.metadata()
    assert len(save_job.pages) == 3 and not h.connector.checkpoints
    for item in workers:
        item.bind_connector_metadata(module.OscarStoreMetadata((save_job,)))
        item.start_load_kv(NS(attn_metadata={}))
        assert not item._save_executor.pending
        # Model/draft producer work is represented by the completion event.
        item.wait_for_save()
    assert len(events) == 4 and all(event.recorded and not event.completed for event in events)
    for rank in (2, 0, 3, 1):
        item = workers[rank]
        item._save_executor.complete()
        assert item.get_finished(set()) == (set(), set())
        receipts = item.build_connector_worker_meta().receipts
        assert len(receipts) == 1 and receipts[0].success
        h.connector.completed(receipts)
        if rank != 1:
            assert not h.connector.checkpoints
    assert all(event.completed for event in events)
    assert len(h.connector.checkpoints) == 1 and len(store.objects) == 3 * 4
    assert all(block.ref_cnt == 1 for block in (*h.full, h.gdn[-1]))

    # Native ownership may now end; physical source addresses are overwritten.
    # The only surviving source payload is the external store's copied bytes.
    h.pool.free_blocks((*h.full, h.gdn[-1]))
    h.connector.freed(h.request.request_id)
    assert all(block.ref_cnt == 0 for block in (*h.full, h.gdn[-1]))
    del h.native.requests[h.request.request_id]
    expected, addresses, local_snapshots = {}, {}, {}
    for item in workers:
        for name, state in item.provider.layers.items():
            addresses[item.rank, name] = (state.raw.data_ptr(), state.packed.data_ptr(), state.window_tags.data_ptr())
            state.raw.fill_(229)
            if local_tokens:
                # Preexisting native local FULL hit occupies destination ID 4.
                for block_range in item.descriptors[name].ranges((4,)):
                    block_range.byte_view().copy_(saved_images[item.rank, name, block_range.component_name, 1])
                local_snapshots[item.rank, name] = tuple(r.byte_view().clone()
                    for r in item.descriptors[name].ranges((4,)))
            expected[item.rank, name] = state.raw.clone()

    request = NS(**{**vars(h.request), "request_id": "repeat", "num_computed_tokens": local_tokens})
    matched, asynchronous = h.connector.lookup(request, local_tokens)
    assert matched == 4608 - local_tokens and asynchronous
    blocks = NS(blocks=([NS(block_id=4, is_null=False), NS(block_id=5, is_null=False)],
                        [NS(block_id=0, is_null=True) for _ in range(5)] + [NS(block_id=6, is_null=False)]))
    h.connector.allocated(request, blocks, matched)
    load_job, = h.connector.metadata()
    assert [p.block_id for p in load_job.pages] == ([5, 6] if local_tokens else [4, 5, 6])

    # Independent physical-layout oracle also checks every unselected byte.
    for item in workers:
        for name in ("full", "mtp"):
            raw = expected[item.rank, name]
            for source_id, destination_id in ((1, 4), (2, 5)):
                if source_id == 1 and local_tokens:
                    continue
                packed_start = 8 * 30720 + destination_id * 393216
                snapshot_start = 8 * (30720 + 393216) + destination_id * 393216
                raw[packed_start:packed_start + 2304 * 144] = saved_images[item.rank, name, "packed", source_id]
                raw[snapshot_start:snapshot_start + 323 * 1032] = saved_images[item.rank, name, "snapshot", source_id]
        raw = expected[item.rank, "full"]
        raw[6 * 30720:7 * 30720] = saved_images[item.rank, "gdn", "conv", 3]
        raw[8 * 30720 + 6 * 393216:8 * 30720 + 7 * 393216] = saved_images[item.rank, "gdn", "ssm", 3]
        item.bind_connector_metadata(module.OscarStoreMetadata((load_job,)))
        item.start_load_kv(NS(attn_metadata={}))
        assert item.get_finished(set()) == (set(), set())

    for rank in (3, 1, 0, 2):
        item = workers[rank]
        item._load_executor.complete()
        assert item.get_finished(set()) == (set(), {"repeat"})
        receipts = item.build_connector_worker_meta().receipts
        h.connector.completed(receipts)
        if rank != 2:
            assert "repeat" not in h.connector.loaded
        for name, state in item.provider.layers.items():
            assert torch.equal(state.raw, expected[item.rank, name])
            assert addresses[item.rank, name] == (state.raw.data_ptr(), state.packed.data_ptr(), state.window_tags.data_ptr())
            if local_tokens:
                for block_range, before in zip(item.descriptors[name].ranges((4,)), local_snapshots[item.rank, name]):
                    assert torch.equal(block_range.byte_view(), before)
    assert "repeat" in h.connector.loaded
    request.status, request.num_computed_tokens = NS(name="FINISHED_STOPPED"), 8001
    h.connector.finished(request)
    assert h.status.counters["external_tokens_reused"] == matched
    assert h.status.events[-1][0] == "WORKING"
