"""Strict Memcache transport; archive #28/#44/#69/#77/#78/#125.

Imports stay lazy, transfer failures remain fatal, and byte addresses are
passed to Memcache without CPU tensor conversion or a replacement KV path.
Native reference: vllm-ascend 5cb98caa, ascend_store/backend/memcache_backend.py.
Status contracts: Ascend/memcache doc/memcache_python_api.md. The native
Backend.put catches errors and discards statuses, so this adapter calls its
initialized DistributedObjectStore directly and checks every result instead.
The connector owns buffer lifetimes and synchronizes the producer NPU event.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any
from .offload_diagnostics import observed


class OffloadTransportError(RuntimeError):
    """A storage operation failed; no external hit may be committed."""


def _native_backend_factory():
    # #28/#77/#78: no heavyweight imports at plugin registration time.
    import vllm_ascend.ops  # noqa: F401
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
        MemcacheBackend,
    )
    class CheckedMemcacheBackend(MemcacheBackend):
        # Archive #125: preserve the return code lost by the native assertion.
        def _setup_store(self):
            import time
            from memcache_hybrid import DistributedObjectStore
            store = DistributedObjectStore()
            result = store.init(self.local_rank, init_bm=self._init_bm)
            if isinstance(result, bool) or not isinstance(result, Integral) or result != 0:
                raise OffloadTransportError(
                    f"Memcache store.init returned {result!r}; "
                    f"local_rank={self.local_rank} init_bm={self._init_bm}"
                )
            time.sleep(0.1)  # Preserve the native startup settling interval.
            return store
    return CheckedMemcacheBackend


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _keys(keys: Sequence[str]) -> list[str]:
    if isinstance(keys, (str, bytes)):
        raise ValueError("keys must be a sequence of strings")
    result = list(keys)
    if any(not isinstance(key, str) or not key for key in result):
        raise ValueError("keys must be nonempty strings")
    return result


def _codes(result: Any, count: int, operation: str, allowed: tuple[int, ...] = (0,)) -> tuple[int, ...]:
    if not isinstance(result, (list, tuple)) or len(result) != count:
        raise OffloadTransportError(f"Memcache {operation} returned invalid status count; expected={count}")
    if any(isinstance(code, bool) or not isinstance(code, Integral) for code in result):
        raise OffloadTransportError(f"Memcache {operation} returned noninteger status; objects={count}")
    codes = tuple(int(code) for code in result)
    failed = [code for code in codes if code not in allowed]
    if failed:
        values = sorted(set(failed))[:8]
        raise OffloadTransportError(
            f"Memcache {operation} failed; objects={count} failed={len(failed)} codes={values}"
        )
    return codes


class MemcacheTransport:
    """Pointer-only bulk transport using the installed Ascend Store backend.

    ``backend_factory`` is dependency injection for host protocol tests. The
    production path always requires the native backend and Memcache service.
    A metadata-only scheduler client never registers memory or selects a NPU.
    """

    def __init__(
        self,
        parallel_config: Any,
        *,
        local_rank: int | None = None,
        metadata_only: bool = False,
        backend_factory: Callable[..., Any] | None = None,
    ) -> None:
        if local_rank is not None and (type(local_rank) is not int or local_rank < 0):
            raise ValueError("local_rank must be a nonnegative integer")
        self.metadata_only = metadata_only
        self._closed = False
        self._regions: dict[tuple[int, int], None] = {}
        factory = backend_factory if backend_factory is not None else _native_backend_factory()
        try:
            self.backend = factory(
                parallel_config,
                local_rank=0 if metadata_only else local_rank,
                init_bm=not metadata_only,
                lazy_init=False,
            )
        except Exception as error:
            raise OffloadTransportError(
                f"Memcache initialization failed: {type(error).__name__}: {error}"
            ) from error
        self.store = self.backend.store
        if self.store is None:
            raise OffloadTransportError("Memcache initialization did not create a store")

    def _require_open(self, *, data: bool = False) -> None:
        if self._closed:
            raise OffloadTransportError("Memcache transport is closed")
        if data and self.metadata_only:
            raise OffloadTransportError("scheduler metadata client cannot transfer device payloads")

    def _call(self, operation: str, count: int, method: Callable[..., Any], *args: Any) -> Any:
        try:
            return method(*args)
        except Exception as error:
            raise OffloadTransportError(
                f"Memcache {operation} raised {type(error).__name__}; objects={count}"
            ) from error

    def set_device(self) -> None:
        """Set the worker thread's NPU, using the native backend local rank."""
        self._require_open(data=True)
        self._call("set_device", 0, self.backend.set_device)

    def register_buffers(self, regions: Sequence[tuple[int, int]]) -> None:
        self._require_open(data=True)
        normalized = [(_positive_int(ptr, "buffer pointer"), _positive_int(size, "buffer size"))
                      for ptr, size in regions]
        for ptr, size in normalized:
            if (ptr, size) in self._regions:
                continue
            result = self._call("register", 1, self.store.register_buffer, ptr, size)
            _codes([result], 1, "register")
            self._regions[(ptr, size)] = None

    @observed("memcache_exists")
    def exists(self, keys: Sequence[str]) -> tuple[bool, ...]:
        self._require_open()
        names = _keys(keys)
        if not names:
            return ()
        result = self._call("exists", len(names), self.store.batch_is_exist, names)
        return tuple(bool(code) for code in _codes(result, len(names), "exists", (0, 1)))

    def _transfer(self, operation: str, keys: Sequence[str], pointers: Sequence[Sequence[int]],
                  lengths: Sequence[Sequence[int]]) -> None:
        self._require_open(data=True)
        names = _keys(keys)
        if len(names) != len(pointers) or len(names) != len(lengths):
            raise ValueError("one pointer/length list is required per key")
        addresses, sizes = [], []
        for ptrs, lens in zip(pointers, lengths):
            if len(ptrs) != len(lens) or not ptrs:
                raise ValueError("each object needs matching nonempty pointer/length lists")
            addresses.append([_positive_int(ptr, "transfer pointer") for ptr in ptrs])
            sizes.append([_positive_int(size, "transfer size") for size in lens])
        if not names:
            return
        # Native MmcDirect: COPY_L2G=0, COPY_G2L=1. These copy packed bytes.
        method = self.store.batch_put_from_layers if operation == "put" else self.store.batch_get_into_layers
        direction = 0 if operation == "put" else 1
        result = self._call(operation, len(names), method, names, addresses, sizes, direction)
        _codes(result, len(names), operation)

    @observed("memcache_put")
    def put(self, keys: Sequence[str], pointers: Sequence[Sequence[int]],
            lengths: Sequence[Sequence[int]]) -> None:
        """Publish bytes after the connector has synchronized the producer."""
        self._transfer("put", keys, pointers, lengths)

    @observed("memcache_get")
    def get(self, keys: Sequence[str], pointers: Sequence[Sequence[int]],
            lengths: Sequence[Sequence[int]]) -> None:
        """Restore bytes; any missing/evicted/failed object raises."""
        self._transfer("get", keys, pointers, lengths)

    def close(self) -> None:
        """Close after the connector drains transfers and before buffers die."""
        if self._closed:
            return
        self._closed = True
        close = getattr(self.store, "close", None)
        if close is not None:
            self._call("close", 0, close)
        self._regions.clear()
