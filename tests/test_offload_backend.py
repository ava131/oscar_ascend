"""Archive #44/#69/#77: strict transfer status and lazy-import host tests.

The injected byte store exercises pointer contracts and failures only; it
does not establish Memcache, NPU completion, graph, or model quality evidence.
"""
import ctypes
import subprocess
import sys
from types import SimpleNamespace

import pytest

from oscar_ascend.integration.offload_backend import MemcacheTransport, OffloadTransportError


class ByteStore:
    def __init__(self):
        self.objects = {}
        self.regions = []
        self.closed = False

    def register_buffer(self, pointer, size):
        self.regions.append((pointer, size))
        return 0

    def batch_is_exist(self, keys):
        return [int(key in self.objects) for key in keys]

    def batch_put_from_layers(self, keys, addresses, sizes, direct):
        assert direct == 0
        for key, ptrs, lens in zip(keys, addresses, sizes):
            self.objects[key] = b"".join(ctypes.string_at(p, n) for p, n in zip(ptrs, lens))
        return [0] * len(keys)

    def batch_get_into_layers(self, keys, addresses, sizes, direct):
        assert direct == 1
        statuses = []
        for key, ptrs, lens in zip(keys, addresses, sizes):
            data = self.objects.get(key)
            if data is None or len(data) != sum(lens):
                statuses.append(-3000)
                continue
            offset = 0
            for ptr, size in zip(ptrs, lens):
                ctypes.memmove(ptr, data[offset:offset + size], size)
                offset += size
            statuses.append(0)
        return statuses

    def close(self):
        self.closed = True


def transport(store=None, **kwargs):
    store = store or ByteStore()
    calls = []

    def factory(config, **settings):
        calls.append(settings)
        return SimpleNamespace(store=store, set_device=lambda: calls.append("device"))

    return MemcacheTransport(object(), backend_factory=factory, **kwargs), store, calls


def test_pointer_segments_survive_roundtrip_and_remapping():
    client, store, calls = transport(local_rank=3)
    source = ctypes.create_string_buffer(bytes(range(32)), 32)
    target = ctypes.create_string_buffer(32)
    a, b = ctypes.addressof(source), ctypes.addressof(target)
    client.register_buffers([(a, 32), (b, 32), (a, 32)])
    client.set_device()
    client.put(["int2-window-gdn"], [[a, a + 12]], [[12, 20]])
    assert client.exists(["int2-window-gdn", "missing"]) == (True, False)
    client.get(["int2-window-gdn"], [[b, b + 8]], [[8, 24]])
    assert target.raw == source.raw
    assert store.regions == [(a, 32), (b, 32)]
    assert calls == [{"local_rank": 3, "init_bm": True, "lazy_init": False}, "device"]
    client.close()
    client.close()
    assert store.closed
    with pytest.raises(OffloadTransportError, match="closed"):
        client.exists(["int2-window-gdn"])


def test_eviction_between_lookup_and_restore_is_fatal():
    client, store, _ = transport()
    store.objects["old"] = b"1234"
    assert client.exists(["old"]) == (True,)
    del store.objects["old"]
    dest = ctypes.create_string_buffer(4)
    with pytest.raises(OffloadTransportError, match="get failed.*codes=\\[-3000\\]"):
        client.get(["old"], [[ctypes.addressof(dest)]], [[4]])


@pytest.mark.parametrize("statuses", [None, [], [0, 0], [False], ["0"], [-1]])
@pytest.mark.parametrize("operation", ["get", "put"])
def test_incomplete_and_failed_statuses_never_succeed(statuses, operation):
    client, store, _ = transport()
    method = "batch_get_into_layers" if operation == "get" else "batch_put_from_layers"
    setattr(store, method, lambda *args: statuses)
    with pytest.raises(OffloadTransportError):
        getattr(client, operation)(["opaque-key"], [[16]], [[4]])


def test_backend_exception_chain_and_lookup_error_are_preserved():
    client, store, _ = transport()
    store.batch_is_exist = lambda keys: [-7]
    with pytest.raises(OffloadTransportError, match="exists failed"):
        client.exists(["opaque-key"])

    def broken(*args):
        raise ConnectionError("backend unavailable")

    store.batch_put_from_layers = broken
    with pytest.raises(OffloadTransportError, match="put raised ConnectionError") as caught:
        client.put(["opaque-key"], [[16]], [[4]])
    assert isinstance(caught.value.__cause__, ConnectionError)

    assert "opaque-key" not in str(caught.value)


def test_partial_hybrid_batch_does_not_publish_success():
    client, store, _ = transport()
    store.batch_get_into_layers = lambda *args: [0, -3000]
    with pytest.raises(OffloadTransportError, match="objects=2 failed=1"):
        client.get(["full", "gdn"], [[16], [32]], [[4], [4]])


def test_store_initialization_must_complete():
    with pytest.raises(OffloadTransportError, match="did not create"):
        MemcacheTransport(None, backend_factory=lambda *a, **k: SimpleNamespace(store=None))

    def fail_init(*args, **kwargs):
        raise ConnectionError("metadata service unavailable")

    with pytest.raises(OffloadTransportError, match="initialization failed") as caught:
        MemcacheTransport(None, backend_factory=fail_init)
    assert isinstance(caught.value.__cause__, ConnectionError)
    assert "ConnectionError: metadata service unavailable" in str(caught.value)


def test_metadata_client_never_initializes_local_pool_or_transfers():
    client, _, calls = transport(metadata_only=True)
    assert calls == [{"local_rank": 0, "init_bm": False, "lazy_init": False}]
    assert client.exists([]) == ()
    for action in [lambda: client.register_buffers([(16, 4)]), client.set_device,
                   lambda: client.put([], [], []), lambda: client.get([], [], [])]:
        with pytest.raises(OffloadTransportError, match="metadata client"):
            action()


def test_registration_failure_is_not_ignored():
    client, store, _ = transport()
    store.register_buffer = lambda *args: -9
    with pytest.raises(OffloadTransportError, match="register failed"):
        client.register_buffers([(16, 4)])


@pytest.mark.parametrize("ptrs,lens", [([], []), ([0], [4]), ([16], [0]), ([True], [4]), ([16, 32], [4])])
def test_invalid_descriptors_are_rejected_before_memcache(ptrs, lens):
    client, store, _ = transport()
    with pytest.raises(ValueError):
        client.put(["test"], [ptrs], [lens])
    assert not store.objects


def test_module_import_does_not_import_device_or_native_runtime():
    command = "import sys; before=set(sys.modules); import oscar_ascend.integration.offload_backend; " \
              "added=set(sys.modules)-before; " \
              "assert not any(n.split('.')[0] in {'torch','torch_npu','vllm','vllm_ascend','memcache_hybrid'} for n in added)"
    subprocess.run([sys.executable, "-c", command], check=True)
