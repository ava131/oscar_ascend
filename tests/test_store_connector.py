"""Archive #37-49/#127/#128/#163: host connector lifecycle contracts.

Native base classes are import stubs, not an engine/device simulation. Ordering
follows pinned vLLM KVConnectorModelRunnerMixin: target exits with deferred
finalize, draft runs, then wait_for_save; no-forward skips wait_for_save.
These tests establish protocol behavior only, not NPU/graph/model acceptance.
"""
from concurrent.futures import Future
import ast
from enum import Enum
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from oscar_ascend.integration.offload_protocol import Page, Transfer


@pytest.fixture
def connector_module(monkeypatch):
    path = "vllm.distributed.kv_transfer.kv_connector.v1.base"
    for count in range(1, len(path.split(".")) + 1):
        name = ".".join(path.split(".")[:count])
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    base = sys.modules[path]

    class Role(Enum):
        WORKER = 1
        SCHEDULER = 2

    class Base:
        def __init__(self, config, role, kv_cache_config):
            self.base_constructor_arguments = (config, role, kv_cache_config)

        def bind_connector_metadata(self, metadata):
            self.metadata = metadata

        def _get_connector_metadata(self):
            return self.metadata

    base.KVConnectorBase_V1 = Base
    base.KVConnectorRole = Role
    for name in ("KVConnectorHandshakeMetadata", "KVConnectorMetadata",
                 "KVConnectorWorkerMetadata", "SupportsHMA"):
        setattr(base, name, type(name, (), {}))
    name = "oscar_ascend.integration._test_store_connector"
    source = Path(__file__).parents[1] / "oscar_ascend/integration/store_connector.py"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def constructor_config(tmp_path, monkeypatch):
    """Use the production normalizer and stock-format Memcache properties."""
    from oscar_ascend.offload_config import normalize_offload_config
    local = tmp_path / "mmc-local.conf"
    local.write_text("\n".join([
        "ock.mmc.meta_service_url=tcp://127.0.0.1:5000",
        "ock.mmc.local_service.config_store_url=tcp://127.0.0.1:6000",
        "ock.mmc.local_service.protocol=device_rdma",
        "ock.mmc.local_service.dram.size=4GiB",
        "ock.mmc.local_service.max.dram.size=4294967296",
        "ock.mmc.local_service.storage.enabled=false",
    ]))
    meta = tmp_path / "mmc-meta.conf"
    meta.write_text("ock.mmc.meta_service_url=tcp://127.0.0.1:5000\n"
                    "ock.mmc.meta_service.config_store_url=tcp://127.0.0.1:6000\n")
    target = json.loads((Path(__file__).parents[1] / "configs/target.json").read_text())
    target["experimental_official_math"] = True
    target["experimental_request_windows"] = False
    target["oscar_kv_offload"] = {
        "enabled": True, "host_pool_gib": 16, "namespace": "constructor-test",
        "memcache_config_path": str(local), "memcache_meta_config_path": str(meta)}
    effective = normalize_offload_config(target)
    path = tmp_path / "effective.json"
    path.write_text(json.dumps(effective))
    monkeypatch.setenv("OSCAR_TARGET_CONFIG", str(path))
    monkeypatch.setenv("OSCAR_OFFLOAD_LOG_DIR", str(tmp_path / "logs"))
    # Constructor sets these itself; register originals for fixture rollback.
    monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", str(local))
    monkeypatch.setenv("MMC_META_CONFIG_PATH", str(meta))
    parallel = NS(rank=2, tensor_parallel_size=4, data_parallel_size=1,
                  pipeline_parallel_size=1, decode_context_parallel_size=1,
                  prefill_context_parallel_size=1)
    config = NS(parallel_config=parallel,
                kv_transfer_config=NS(**effective["kv_transfer_config"]))
    caches = NS(kv_cache_groups=(NS(layer_names=("full",)), NS(layer_names=("gdn",))))
    return config, caches, effective, path


@pytest.mark.parametrize("worker_role", [False, True])
def test_real_constructor_uses_normalized_receipt_and_role_specific_backend(
        connector_module, constructor_config, monkeypatch, capsys, worker_role):
    module = connector_module
    config, caches, effective, _ = constructor_config
    monkeypatch.setattr(module, "cache_identity", lambda value: {"model": "prepared", "config": value})
    initialized = []

    class Client:
        closed = False

        def __init__(self, parallel, *, metadata_only):
            initialized.append((parallel, metadata_only, os.environ["MMC_LOCAL_CONFIG_PATH"],
                                os.environ["MMC_META_CONFIG_PATH"]))

        def close(self):
            self.closed = True

    monkeypatch.setattr(module, "MemcacheTransport", Client)
    role = module.KVConnectorRole.WORKER if worker_role else module.KVConnectorRole.SCHEDULER
    item = module.OscarAscendStoreConnector(config, role, caches)
    try:
        assert item.base_constructor_arguments == (config, role, caches)
        assert item.config == effective
        assert item.rank == (2 if worker_role else None)
        assert initialized == [(config.parallel_config, not worker_role,
                                effective["oscar_kv_offload"]["memcache_config_path"],
                                effective["oscar_kv_offload"]["memcache_meta_config_path"])]
        assert item.groups == tuple(caches.kv_cache_groups)
        if worker_role:
            assert item.scheduler is None
            assert item._save_executor._max_workers == item._load_executor._max_workers == 1
            with pytest.raises(RuntimeError, match="not registered"):
                item.get_handshake_metadata()
        else:
            assert item.scheduler.transport is item.transport
            assert item.scheduler.world_size == 4
            assert item.scheduler.ready is False
            assert item.build_connector_meta(NS()).jobs == ()
        record = json.loads(capsys.readouterr().out.strip().split(" ", 1)[1])
        assert record["event"] == "INITIALIZING"
        assert record["scope"] == ("worker" if worker_role else "scheduler")
        assert record["reuse_verified"] is False
    finally:
        item.shutdown()
    assert item.transport.closed


@pytest.mark.parametrize("mismatch", ["policy", "module", "extras", "parallel", "math"])
def test_real_constructor_reports_configuration_mismatch_before_backend_init(
        connector_module, constructor_config, monkeypatch, capsys, mismatch):
    module = connector_module
    config, caches, effective, path = constructor_config
    if mismatch == "policy":
        config.kv_transfer_config.kv_load_failure_policy = "recompute"
    elif mismatch == "module":
        config.kv_transfer_config.kv_connector_module_path = "other.plugin"
    elif mismatch == "extras":
        config.kv_transfer_config.kv_connector_extra_config = {
            **config.kv_transfer_config.kv_connector_extra_config, "load_async": True}
    elif mismatch == "parallel":
        config.parallel_config.tensor_parallel_size = 2
    else:
        effective["experimental_official_math"] = False
        path.write_text(json.dumps(effective))
    initialized = []
    monkeypatch.setattr(module, "MemcacheTransport", lambda *args, **kwargs: initialized.append(True))
    with pytest.raises(ValueError):
        module.OscarAscendStoreConnector(config, module.KVConnectorRole.WORKER, caches)
    assert initialized == []
    record = json.loads(capsys.readouterr().err.strip().split(" ", 1)[1])
    assert record["event"] == "ERROR" and record["phase"] == "initialization"
    assert record["reuse_verified"] is False
    assert record["reason"].startswith("ValueError: OSCAR")
    persisted = json.loads(next((path.parent / "logs").glob("*-status.json")).read_text())
    assert persisted == record


class Status:
    def __init__(self):
        self.events = []

    def emit(self, state, **fields):
        self.events.append((state, fields))


class ManualExecutor:
    """Explicit completion avoids timing-based thread tests."""
    def __init__(self):
        self.pending = []

    def submit(self, function, *args):
        future = Future()
        self.pending.append((future, function, args))
        return future

    def complete(self):
        future, function, args = self.pending.pop(0)
        try:
            future.set_result(function(*args))
        except Exception as error:
            future.set_exception(error)


class Transport:
    def __init__(self, trace):
        self.trace = trace
        self.calls = []

    def set_device(self):
        self.trace.append("device")

    def put(self, keys, ptrs, sizes):
        self.trace.append("put")
        self.calls.append(("put", keys, ptrs, sizes))

    def get(self, keys, ptrs, sizes):
        self.trace.append("get")
        self.calls.append(("get", keys, ptrs, sizes))


def worker(module):
    connector = object.__new__(module.OscarAscendStoreConnector)
    connector.load_async = True
    connector.rank = 2
    connector.identity = "prepared-model-pt"
    connector.status = Status()
    connector.groups = (NS(layer_names=("full_b", "full_a")), NS(layer_names=("gdn",)))
    connector._receipts = []
    connector._receiving = set()
    connector._futures = {}
    connector._step_saves = ()
    connector._releases = set()
    connector._save_executor = ManualExecutor()
    connector._load_executor = ManualExecutor()
    connector.trace = []
    connector.transport = Transport(connector.trace)
    connector.files = None
    connector.descriptors = {}
    for index, name in enumerate(("full_a", "full_b", "gdn")):
        connector.descriptors[name] = NS(ranges=lambda blocks, base=1000 * (index + 1):
            [NS(address=base + block * 16, size_bytes=8) for block in blocks])
    return connector


def test_file_restore_on_confirmed_dram_miss(connector_module):
    item = worker(connector_module)
    item.transport.exists = lambda keys: (False,) * len(keys)
    copies = []
    item.files = NS(transfer=lambda key, ranges, operation:
                    copies.append((key, operation)) or sum(r.size_bytes for r in ranges))
    assert item._transfer(transfer()) == (24, 24)
    assert copies == [("full/r2", "load"), ("gdn/r2", "load")]
    assert item.transport.calls == []


def test_dram_error_does_not_silently_fall_back_to_file(connector_module):
    item = worker(connector_module)
    item.transport.exists = lambda keys: (True,) * len(keys)
    def fail(*args):
        raise RuntimeError("ambiguous transfer failure")
    item.transport.get = fail
    item.files = NS(transfer=lambda *args: pytest.fail("unexpected file fallback"))
    with pytest.raises(RuntimeError, match="ambiguous"):
        item._transfer(transfer())


def transfer(operation="load", event="event-1", **changes):
    fields = dict(event_id=event, request_id="request-1", operation=operation,
                  endpoint=128, local_tokens=0,
                  pages=(Page(0, 0, 7, "full"), Page(1, 0, 11, "gdn")),
                  identity="prepared-model-pt")
    fields.update(changes)
    return Transfer(**fields)


def test_receive_reports_once_only_after_transfer_finishes(connector_module, monkeypatch):
    module = connector_module
    item = worker(module)
    install_events(monkeypatch, item)
    item.bind_connector_metadata(module.OscarStoreMetadata((transfer(),)))
    item.start_load_kv(NS(attn_metadata={}))
    assert item.get_finished(set()) == (set(), set())
    assert item.build_connector_worker_meta().receipts == ()
    item._load_executor.complete()
    assert item.get_finished(set()) == (set(), {"request-1"})
    receipts = item.build_connector_worker_meta().receipts
    assert len(receipts) == 1 and receipts[0].success and receipts[0].rank == 2
    assert item.get_finished(set()) == (set(), set())
    assert item.build_connector_worker_meta().receipts == ()
    assert item.transport.calls == [("get", ["full/r2", "gdn/r2"],
                                     [[1112, 2112], [3176]], [[8, 8], [8]])]


def test_failed_load_never_returns_finished_receiving(connector_module, monkeypatch):
    module = connector_module
    item = worker(module)
    install_events(monkeypatch, item)

    def failed(*args):
        raise RuntimeError("GDN object was evicted")

    item.transport.get = failed
    item.bind_connector_metadata(module.OscarStoreMetadata((transfer(),)))
    item.start_load_kv(NS(attn_metadata={}))
    item._load_executor.complete()
    with pytest.raises(RuntimeError, match="incomplete hybrid state"):
        item.get_finished(set())
    assert item._receiving == set()
    receipts = item.build_connector_worker_meta().receipts
    assert len(receipts) == 1 and not receipts[0].success
    assert not item._futures


def test_transfer_namespace_mismatch_fails_before_memcache(connector_module):
    item = worker(connector_module)
    with pytest.raises(ValueError, match="identity changed"):
        item._transfer(transfer(identity="different-pt"))
    assert item.transport.calls == []


def test_inflight_duplicate_receive_is_rejected(connector_module, monkeypatch):
    module = connector_module
    item = worker(module)
    install_events(monkeypatch, item)
    item.bind_connector_metadata(module.OscarStoreMetadata((transfer(),)))
    item.start_load_kv(NS(attn_metadata={}))
    with pytest.raises(RuntimeError, match="duplicate OSCAR load"):
        item.start_load_kv(NS(attn_metadata={}))


def install_events(monkeypatch, item):
    class Event:
        def record(self, stream):
            assert stream == "native-stream"
            item.trace.append("record")

        def synchronize(self):
            assert "record" in item.trace
            item.trace.append("synchronize")

    torch = ModuleType("torch")
    torch.npu = NS(Event=Event, current_stream=lambda: "native-stream")
    monkeypatch.setitem(sys.modules, "torch", torch)


def test_save_event_is_recorded_at_after_draft_finalize(connector_module, monkeypatch):
    module = connector_module
    item = worker(module)
    install_events(monkeypatch, item)
    item.bind_connector_metadata(module.OscarStoreMetadata((transfer("save"),)))
    item.start_load_kv(NS(attn_metadata={}))
    item.trace.append("target")
    # Native deferred-finalize target context reads worker metadata here.
    assert item.get_finished(set()) == (set(), set())
    assert item.build_connector_worker_meta().receipts == ()
    assert not item._save_executor.pending
    item.trace.append("draft")
    item.wait_for_save()
    assert item.trace == ["target", "draft", "record"]
    item._save_executor.complete()
    assert item.trace == ["target", "draft", "record", "device", "synchronize", "put"]
    item.get_finished(set())
    assert item.build_connector_worker_meta().receipts[0].success


def test_no_forward_step_submits_pending_save_without_native_finalize(connector_module, monkeypatch):
    module = connector_module
    item = worker(module)
    install_events(monkeypatch, item)
    item.bind_connector_metadata(module.OscarStoreMetadata((transfer("save"),)))
    item.start_load_kv(NS(attn_metadata=None))
    # Native no-forward context skips wait_for_save entirely.
    item.get_finished(set())
    assert len(item._save_executor.pending) == 1
    item._save_executor.complete()
    item.get_finished(set())
    assert item.build_connector_worker_meta().receipts[0].success
    assert not item._step_saves


def test_idle_release_notifications_are_one_shot(connector_module):
    module = connector_module
    item = worker(module)
    item.bind_connector_metadata(module.OscarStoreMetadata((), ("request-1",)))
    item.start_load_kv(NS(attn_metadata=None))
    assert item.get_finished(set()) == ({"request-1"}, set())
    assert item.get_finished(set()) == (set(), set())


@pytest.mark.parametrize("invalid", ["missing_rank", "identity", "rank", "layout", "bytes"])
def test_handshake_requires_matching_four_rank_registration(connector_module, invalid):
    module = connector_module
    item = object.__new__(module.OscarAscendStoreConnector)
    item.world_size = 4
    item.identity = "identity"
    item.scheduler = NS(ready=False)
    item.status = Status()
    metadata = {(0, rank): module.OscarStoreHandshake(rank, "identity", "layout", (32, 64))
                for rank in range(4)}
    if invalid == "missing_rank":
        metadata.pop((0, 3))
    else:
        field = {"identity": "identity", "rank": "rank", "layout": "layout", "bytes": "group_bytes"}[invalid]
        setattr(metadata[(0, 3)], field, {"identity": "wrong", "rank": 2, "layout": "wrong", "bytes": (32, 80)}[invalid])
    with pytest.raises(ValueError):
        item.set_xfer_handshake_metadata_pp_aware(metadata)
    assert not item.scheduler.ready
    assert item.status.events[-1][0] == "ERROR"


def test_successful_handshake_means_ready_not_verified_reuse(connector_module):
    module = connector_module
    item = object.__new__(module.OscarAscendStoreConnector)
    item.world_size = 4
    item.identity = "identity"
    item.scheduler = NS(ready=False)
    item.status = Status()
    item.set_xfer_handshake_metadata_pp_aware({(0, rank): module.OscarStoreHandshake(
        rank, "identity", "layout", (32, 64)) for rank in range(4)})
    assert item.scheduler.ready
    assert item.status.events[-1][0] == "READY"
    assert item.status.events[-1][1]["reuse"] == "NOT_YET_VERIFIED"


def test_registration_uses_aligned_component_regions_and_requires_all_layers(connector_module, monkeypatch):
    module = connector_module
    item = worker(module)
    descriptors = [NS(layer_name=name, identity={"name": name}, bytes_per_block=8)
                   for name in ("full_a", "full_b", "gdn")]
    monkeypatch.setattr(module, "describe_runtime_caches", lambda provider, caches: descriptors)
    described = []

    def regions(values):
        described.append(values)
        return ((2 * 1024 * 1024, 16384),)

    monkeypatch.setattr(module, "registered_regions", regions)
    from oscar_ascend.integration import runtime_api
    monkeypatch.setattr(runtime_api, "require_runtime", lambda: object())
    registrations = []
    item.transport.register_buffers = registrations.append
    item.register_kv_caches({})
    assert registrations == [((2 * 1024 * 1024, 16384),)]
    assert described == [tuple(descriptors)]
    assert item.get_handshake_metadata().group_bytes == (16, 8)
    descriptors.pop()
    with pytest.raises(ValueError, match="differs from native layer groups"):
        item.register_kv_caches({})


@pytest.mark.parametrize("name,module,enabled,allowed", [
    ("OscarAscendStoreConnector", "oscar_ascend.integration.store_connector", True, True),
    ("AscendStoreConnector", "oscar_ascend.integration.store_connector", True, False),
    ("OscarAscendStoreConnector", "other.plugin", True, False),
    ("OscarAscendStoreConnector", "oscar_ascend.integration.store_connector", False, False),
])
def test_runtime_allocation_allows_only_enabled_custom_connector(
        connector_module, monkeypatch, name, module, enabled, allowed):
    # Execute the production method's admission branch with zero allocations;
    # the fake device is only for exercising this host configuration decision.
    source = Path(__file__).parents[1] / "oscar_ascend/runtime.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendRuntimeProvider")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "allocate_kv_cache_tensors")
    fake_torch = ModuleType("torch")
    fake_torch.device = lambda _: NS(type="npu")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    native_types = ModuleType("vllm.v1.kv_cache_interface")
    native_types.MambaSpec = type("MambaSpec", (), {})
    monkeypatch.setitem(sys.modules, native_types.__name__, native_types)
    specs = ModuleType("oscar_ascend.integration.specs")
    specs.OscarFullAttentionSpec = type("OscarFullAttentionSpec", (), {})
    monkeypatch.setitem(sys.modules, specs.__name__, specs)
    from oscar_ascend.integration.runtime_api import OscarReadinessError
    namespace = {"__package__": "oscar_ascend", "OscarReadinessError": OscarReadinessError}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    provider = NS(config={"oscar_kv_offload": {"enabled": enabled}})
    runner = NS(device="npu:0", vllm_config=NS(kv_transfer_config=NS(
        kv_connector=name, kv_connector_module_path=module)), _get_layer_kv_cache_specs=lambda _: {})
    invoke = lambda: namespace[method.name](provider, runner, NS(kv_cache_tensors=[]), None)
    if allowed:
        assert invoke() == {}
        assert runner.hybrid_with_attn_and_mamba
    else:
        with pytest.raises(OscarReadinessError, match="enabled OSCAR KV transfer connector"):
            invoke()


@pytest.mark.parametrize("offload", [False, True])
def test_runtime_shared_pool_uses_native_alignment_only_when_offloading(
        connector_module, monkeypatch, offload):
    source = Path(__file__).parents[1] / "oscar_ascend/runtime.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendRuntimeProvider")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "allocate_kv_cache_tensors")
    allocation = object()
    native_calls, ordinary_calls = [], []
    fake_torch = ModuleType("torch")
    fake_torch.device = lambda _: NS(type="npu")
    fake_torch.int8 = object()

    def zeros(size, **kwargs):
        ordinary_calls.append((size, kwargs))
        return allocation

    fake_torch.zeros = zeros
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    native_types = ModuleType("vllm.v1.kv_cache_interface")
    native_types.MambaSpec = type("MambaSpec", (), {})
    monkeypatch.setitem(sys.modules, native_types.__name__, native_types)
    specs = ModuleType("oscar_ascend.integration.specs")
    specs.OscarFullAttentionSpec = type("OscarFullAttentionSpec", (), {})
    monkeypatch.setitem(sys.modules, specs.__name__, specs)
    from oscar_ascend.integration.runtime_api import OscarReadinessError
    namespace = {"__package__": "oscar_ascend", "OscarReadinessError": OscarReadinessError}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)

    def native_allocate(size, alignment):
        native_calls.append((size, alignment))
        return allocation

    transfer = NS(kv_connector="OscarAscendStoreConnector",
                  kv_connector_module_path="oscar_ascend.integration.store_connector") if offload else None
    runner = NS(device="npu:0", vllm_config=NS(kv_transfer_config=transfer),
                _allocate_int8_cache_tensor=native_allocate,
                _get_layer_kv_cache_specs=lambda _: {
                    "a": specs.OscarFullAttentionSpec(), "b": native_types.MambaSpec()})
    provider = NS(config={"oscar_kv_offload": {"enabled": offload}})
    result = namespace[method.name](provider, runner, NS(kv_cache_tensors=[
        NS(size=8192, shared_by=("a", "b"))]), None)
    assert result == {"a": allocation, "b": allocation}
    assert runner.hybrid_with_attn_and_mamba
    if offload:
        assert native_calls == [(8192, 2 * 1024 * 1024)]
        assert ordinary_calls == []
        assert provider._offload_alignment_bytes == 2 * 1024 * 1024
    else:
        assert native_calls == []
        assert ordinary_calls == [(8192, {"dtype": fake_torch.int8, "device": "npu:0"})]
        assert provider._offload_alignment_bytes == 0


@pytest.mark.parametrize("file_restore", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_load_destination_dependency_before_any_restore(connector_module, monkeypatch, file_restore, fail):
    item = worker(connector_module)
    from oscar_ascend.integration import flight_recorder
    records = []
    monkeypatch.setattr(flight_recorder, "record", lambda event, **kw: records.append((event, kw)))
    class Event:
        def record(self, stream):
            item.trace.append("record")
        def synchronize(self):
            item.trace.append("wait")
            if fail:
                raise RuntimeError("dependency failed")
    monkeypatch.setitem(sys.modules, "torch", NS(npu=NS(Event=Event, current_stream=lambda: "compute")))
    if file_restore:
        item.transport.exists = lambda keys: [False] * len(keys)
        item.files = NS(transfer=lambda *args: item.trace.append("file") or 8)
    item.bind_connector_metadata(connector_module.OscarStoreMetadata((transfer(),)))
    item.start_load_kv(NS(attn_metadata={}))
    assert item.trace == ["record"]  # submission never synchronizes
    assert item.get_finished(set()) == (set(), set())
    item._load_executor.complete()
    if fail:
        with pytest.raises(RuntimeError, match="incomplete hybrid state"):
            item.get_finished(set())
        assert item.trace == ["record", "device", "wait"]
        assert not item.build_connector_worker_meta().receipts[0].success
        assert records[-1][0] == "transfer_dependency_failed"
    else:
        assert item.trace == ["record", "device", "wait"] + (["file", "file"] if file_restore else ["get"])
        assert item.get_finished(set()) == (set(), {"request-1"})
        assert any(event == "transfer_dependency_ready" for event, _ in records)


def test_load_submission_remains_nonblocking_with_real_worker(connector_module, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    item = worker(connector_module)
    entered, release = threading.Event(), threading.Event()
    caller = threading.get_ident()
    class Event:
        def record(self, stream):
            assert threading.get_ident() == caller
            item.trace.append("record")
        def synchronize(self):
            assert threading.get_ident() != caller
            entered.set()
            assert release.wait(5)
            item.trace.append("ready")
    monkeypatch.setitem(sys.modules, "torch", NS(npu=NS(Event=Event, current_stream=lambda: "compute")))
    with ThreadPoolExecutor(max_workers=1) as executor:
        item._load_executor = executor
        item.bind_connector_metadata(connector_module.OscarStoreMetadata((transfer(),)))
        try:
            item.start_load_kv(NS(attn_metadata={}))
            assert entered.wait(5)
            assert not item.transport.calls
            assert item.get_finished(set()) == (set(), set())
        finally:
            release.set()
        item._futures["event-1"][1].result(timeout=5)
    assert item.trace == ["record", "device", "ready", "get"]
    assert item.get_finished(set()) == (set(), {"request-1"})


@pytest.mark.parametrize("fail", [False, True])
def test_synchronous_load_retains_notifications(connector_module, monkeypatch, fail):
    from concurrent.futures import ThreadPoolExecutor
    item = worker(connector_module)
    item.load_async = False
    install_events(monkeypatch, item)
    if fail:
        def broken(*args):
            raise RuntimeError("load error")
        item.transport.get = broken
    item.bind_connector_metadata(connector_module.OscarStoreMetadata((transfer(),), ("released",)))
    with ThreadPoolExecutor(max_workers=1) as executor:
        item._load_executor = executor
        if fail:
            with pytest.raises(RuntimeError, match="incomplete hybrid state"):
                item.start_load_kv(NS(attn_metadata={}))
        else:
            item.start_load_kv(NS(attn_metadata={}))
            assert item.trace[-1] == "get"
    assert not item._futures
    assert item.get_finished(set()) == ({"released"}, set() if fail else {"request-1"})
    receipts = item.build_connector_worker_meta().receipts
    assert len(receipts) == 1 and receipts[0].success is not fail
    assert item.get_finished(set()) == (set(), set())
