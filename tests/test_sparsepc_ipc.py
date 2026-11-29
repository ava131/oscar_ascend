import multiprocessing as mp
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

import pytest

from oscar_ascend.integration.sparsepc_memory import install_memory_reservation
from oscar_ascend.sparsepc import CheckpointStore
from oscar_ascend.sparsepc.ack import AckQueue
from oscar_ascend.sparsepc_config import PREFIX


def _rank_worker(path, rank):
    queue = AckQueue.open(path)
    try:
        queue.put_many([("prepared", 1, rank, 10)])
        queue.put_many([("dropped", 1, rank, 0), ("prepared", 2, rank, 20)])
    finally:
        queue.close()


def test_multirank_batch_order_atomic_drain_and_engine_isolation():
    queue = AckQueue.create()
    other = AckQueue.create()
    ctx = mp.get_context("spawn")
    workers = [ctx.Process(target=_rank_worker, args=(queue.path, rank)) for rank in range(4)]
    try:
        for proc in workers:
            proc.start()
        rows = []
        deadline = time.monotonic() + 30
        while any(proc.is_alive() for proc in workers) and time.monotonic() < deadline:
            rows.extend(queue.take())
            time.sleep(0.001)
        for proc in workers:
            proc.join(1)
            assert proc.exitcode == 0
        rows.extend(queue.take())
        assert queue.take() == [] and other.take() == []
        assert len(rows) == 12
        for rank in range(4):
            assert [row for row in rows if row[2] == rank] == [
                ("prepared", 1, rank, 10), ("dropped", 1, rank, 0), ("prepared", 2, rank, 20),
            ]
    finally:
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
                proc.join()
        queue.close()
        other.close()
    assert not Path(queue.path).exists()
    with pytest.raises(sqlite3.OperationalError):
        AckQueue.open(queue.path)


def test_worker_rank_acks_release_fifo_pins_only_after_all_deletions():
    queue = AckQueue.create()
    worker = AckQueue.open(queue.path)
    store = CheckpointStore(100, 2)
    try:
        gen = store.reserve("p", 16, "producer", 80)
        worker.put_many([("prepared", gen, 1, 70)])
        for _, g, rank, nbytes in queue.take():
            store.prepared(g, rank, nbytes)
        assert store.acquire("p", "reader") is None
        store.discard(gen)
        assert store.drain_drops() == (gen,)
        worker.put_many([("dropped", gen, 1, 0), ("prepared", gen, 0, 80),
                         ("dropped", gen, 0, 0)])
        final = []
        for kind, g, rank, nbytes in queue.take():
            if kind == "prepared":
                assert not store.prepared(g, rank, nbytes)
            elif store.dropped(g, rank):
                final.append(g)
        assert final == [gen]
        assert store.used_bytes == (0, 0)
    finally:
        worker.close()
        queue.close()


def test_worker_kv_allowance_subtracts_per_rank_budget_once(monkeypatch):
    class Worker:
        rank = 0
        calls = 0

        def determine_available_memory(self):
            self.calls += 1
            return 5 << 30

    monkeypatch.setenv(PREFIX + "ENABLED", "1")
    monkeypatch.setenv(PREFIX + "BUDGET_GB", "0.5")
    install_memory_reservation(Worker)
    install_memory_reservation(Worker)
    worker = Worker()
    assert worker.determine_available_memory() == worker.available_kv_cache_memory_bytes
    assert worker.available_kv_cache_memory_bytes == (5 << 30) - (1 << 29)
    assert worker.calls == 1


def test_worker_reservation_off_and_oversized_allowance(monkeypatch):
    class Worker:
        rank = 0

        def determine_available_memory(self):
            return 128

    original = Worker.determine_available_memory
    monkeypatch.setenv(PREFIX + "ENABLED", "0")
    install_memory_reservation(Worker)
    assert Worker.determine_available_memory is original
    monkeypatch.setenv(PREFIX + "ENABLED", "1")
    monkeypatch.setenv(PREFIX + "BUDGET_GB", "0")
    install_memory_reservation(Worker)
    assert Worker.determine_available_memory is original
    monkeypatch.setenv(PREFIX + "BUDGET_GB", "1")
    install_memory_reservation(Worker)
    with pytest.raises(ValueError, match="exhausts"):
        Worker().determine_available_memory()


def test_memory_hook_uses_registry_and_apc_off_preserves_full_allowance(monkeypatch):
    from oscar_ascend import plugin
    class Worker:
        cache_config = SimpleNamespace(enable_prefix_caching=False)
        rank = 1

        def determine_available_memory(self):
            return 800

    monkeypatch.setenv(PREFIX + "ENABLED", "1")
    monkeypatch.setenv(PREFIX + "BUDGET_GB", "1")
    monkeypatch.setattr(plugin, "_patches", [])
    original = Worker.determine_available_memory
    install_memory_reservation(Worker, plugin._patch)
    assert len(plugin._patches) == 1 and plugin._patches[0].original is original
    assert Worker().determine_available_memory() == 800


def test_rank_retires_old_payload_after_stream_event_before_ack(monkeypatch):
    import sys
    from oscar_ascend.integration.sparsepc_runner import SparseRunner

    calls = []
    class Event:
        def record(self): calls.append("record")
        def synchronize(self): calls.append("complete")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=SimpleNamespace(Event=Event)))
    worker = SparseRunner.__new__(SparseRunner)
    worker.rank = 1
    worker.payloads = {10: object()}
    def put(records):
        assert 10 not in worker.payloads
        calls.extend(records)
    worker.queue = SimpleNamespace(put_many=put)
    worker.retire([10])
    assert calls == ["record", "complete", ("drop", 10, 1, 0)]
