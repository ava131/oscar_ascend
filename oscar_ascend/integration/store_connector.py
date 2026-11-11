"""External Ascend Store/Memcache adapter for physical OSCAR checkpoints.

Archive #37-49/#127/#128/#171: native SoA pages, exact snapshots and GDN
states form one retained transaction. #157/#163: no speculative state or
graph pointer replacement. #94/#95/#125/#174: visible failures, no false
device/quality/performance acceptance. Native files and CANN remain untouched.

Pinned API: vLLM 0fc695f KVConnectorBase_V1/SupportsHMA; vllm-ascend
5cb98caa Ascend Store MemcacheBackend. Non-layerwise, single-server TP4 only.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorHandshakeMetadata, KVConnectorMetadata,
    KVConnectorRole, KVConnectorWorkerMetadata, SupportsHMA,
)

from ..offload_config import normalize_offload_config
from ..offload_status import OffloadStatus
from .offload_backend import MemcacheTransport
from .offload_payload import describe_runtime_caches, registered_regions
from .offload_protocol import Receipt, Transfer, cache_identity, digest
from .offload_scheduler import CheckpointScheduler


@dataclass
class OscarStoreMetadata(KVConnectorMetadata):
    jobs: tuple[Transfer, ...] = ()
    release_requests: tuple[str, ...] = ()
    batch_id: str | None = None
    profile: dict | None = None


@dataclass
class OscarStoreWorkerMetadata(KVConnectorWorkerMetadata):
    receipts: tuple[Receipt, ...] = ()

    def aggregate(self, other):
        if not isinstance(other, OscarStoreWorkerMetadata):
            raise TypeError("incompatible OSCAR offload worker metadata")
        return OscarStoreWorkerMetadata(self.receipts + other.receipts)


@dataclass
class OscarStoreHandshake(KVConnectorHandshakeMetadata):
    rank: int
    identity: str
    layout: str
    group_bytes: tuple[int, ...]
    allocation_padding_bytes: int = 0


class OscarAscendStoreConnector(KVConnectorBase_V1, SupportsHMA):
    """Use native connector scheduling, explicit OSCAR byte descriptors, and
    Ascend Store's Memcache backend. No stock packed-tensor serializer is used.
    """
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        worker = role == KVConnectorRole.WORKER
        parallel = vllm_config.parallel_config
        self.rank = int(parallel.rank) if worker else None
        self.status = OffloadStatus(scope="worker" if worker else "scheduler", rank=self.rank)
        self.transport = None
        self.scheduler = None
        self.descriptors = None
        self._receipts = []
        self._receiving = set()
        self._futures = {}
        self._step_saves = ()
        self._releases = set()
        try:
            path = os.environ.get("OSCAR_TARGET_CONFIG")
            if not path:
                raise ValueError("OSCAR offload requires the effective OSCAR_TARGET_CONFIG")
            self.config = normalize_offload_config(json.loads(Path(path).read_text()))
            transfer = self.config.get("kv_transfer_config")
            if transfer is None:
                raise ValueError("OSCAR offload was not enabled in the effective configuration")
            actual = vllm_config.kv_transfer_config
            if (actual.kv_connector != transfer["kv_connector"]
                    or actual.kv_connector_module_path != transfer["kv_connector_module_path"]
                    or actual.kv_role != "kv_both"
                    or actual.kv_connector_extra_config != transfer["kv_connector_extra_config"]
                    or actual.kv_load_failure_policy != "fail"):
                raise ValueError("OSCAR connector configuration differs from the launch receipt")
            if (parallel.tensor_parallel_size != 4 or parallel.data_parallel_size != 1
                    or parallel.pipeline_parallel_size != 1
                    or getattr(parallel, "decode_context_parallel_size", 1) != 1
                    or getattr(parallel, "prefill_context_parallel_size", 1) != 1):
                raise ValueError("OSCAR Memcache integration requires single-server TP4/DP1/PP1")
            if (not self.config.get("experimental_official_math")
                    or self.config.get("experimental_request_windows")):
                raise ValueError("OSCAR offload requires the physical-page official candidate")
            self.identity = digest({"cache": cache_identity(self.config),
                                    "namespace": self.config["oscar_kv_offload"].get("namespace", "")})
            self.groups = tuple(kv_cache_config.kv_cache_groups)
            self.world_size = parallel.tensor_parallel_size
            extra = transfer["kv_connector_extra_config"]
            self.load_async = extra["load_async"]
            os.environ["MMC_LOCAL_CONFIG_PATH"] = extra["memcache_config_path"]
            if extra.get("memcache_meta_config_path"):
                os.environ["MMC_META_CONFIG_PATH"] = extra["memcache_meta_config_path"]
            self.status.emit("INITIALIZING", backend="memcache", identity=self.identity,
                             host_pool_gib_total=extra["host_pool_gib_total"])
            self.transport = MemcacheTransport(parallel, metadata_only=not worker)
            self.files = None
            if extra.get("file_cache"):
                from .offload_files import FileCache
                settings = extra["file_cache"]
                self.files = FileCache(settings["directory"], settings["capacity_bytes"], settings["headroom_bytes"])
            if worker:
                self._save_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oscar-save")
                self._load_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oscar-load")
            else:
                self.scheduler = CheckpointScheduler(self.groups, self.world_size,
                                                      self.identity, self.transport, self.status)
                self.scheduler.files = self.files
        except Exception as error:
            import traceback
            self.status.emit("ERROR", phase="initialization", traceback=traceback.format_exc(),
                             reason=f"{type(error).__name__}: {error}")
            raise

    def bind_gpu_block_pool(self, gpu_block_pool):
        if self.scheduler is not None:
            self.scheduler.pool = gpu_block_pool

    def bind_oscar_scheduler(self, scheduler):
        self.scheduler.bind(scheduler)

    def observe_oscar_checkpoint(self, request, computed):
        self.scheduler.observe(request, computed)

    def release_oscar_request(self, request_id):
        self.scheduler.freed(request_id)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        try:
            return self.scheduler.lookup(request, num_computed_tokens)
        except Exception as error:
            self.status.emit("ERROR", phase="lookup", reason=f"{type(error).__name__}: {error}")
            raise

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.scheduler.allocated(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        from uuid import uuid4
        from .flight_recorder import record
        self.scheduler.drain_pending_saves()
        releases, self.scheduler.releases = tuple(self.scheduler.releases), []
        self.status.maybe_summary(
            in_flight_loads=sum(j.operation == "load" for j in self.scheduler.jobs.values()),
            in_flight_saves=sum(j.operation == "save" for j in self.scheduler.jobs.values()),
            pending_saves=len(self.scheduler.pending_saves),
            retained_checkpoints=len(self.scheduler.checkpoints))
        jobs = self.scheduler.metadata()
        batch_id = uuid4().hex
        record("batch_begin", batch_id=batch_id,
               tokens=getattr(scheduler_output, "total_num_scheduled_tokens", None),
               transfers=[job.event_id for job in jobs])
        profile = None
        if os.environ.get("OSCAR_PROFILE_CONTROL"):
            from oscar_ascend.serving_profile import select_batch
            profile = select_batch(scheduler_output, jobs)
            from oscar_ascend.serving_profile import scheduler_state
            scheduler_state(self.scheduler)
        return OscarStoreMetadata(jobs, releases, batch_id, profile)

    def request_finished_all_groups(self, request, block_ids):
        return self.scheduler.finished(request), None

    def update_connector_output(self, connector_output):
        metadata = connector_output.kv_connector_worker_meta
        if metadata is not None:
            if not isinstance(metadata, OscarStoreWorkerMetadata):
                raise TypeError("OSCAR connector received incompatible worker receipts")
            self.scheduler.completed(metadata.receipts)
            if os.environ.get("OSCAR_PROFILE_CONTROL"):
                from oscar_ascend.serving_profile import scheduler_state
                scheduler_state(self.scheduler)

    def register_kv_caches(self, kv_caches):
        try:
            from .runtime_api import require_runtime
            provider = require_runtime()
            self.allocation_padding_bytes = getattr(provider, "_offload_alignment_bytes", 0)
            self.descriptors = {d.layer_name: d for d in describe_runtime_caches(provider, kv_caches)}
            expected = {name for group in self.groups for name in group.layer_names}
            if set(self.descriptors) != expected:
                raise ValueError("OSCAR offload registration differs from native layer groups")
            # Native registration aligns the accessible range, not the
            # allocator's possibly unaligned backing-storage address.
            self.transport.register_buffers(registered_regions(tuple(self.descriptors.values())))
            self.layout = digest([d.identity for d in self.descriptors.values()])
            self.group_bytes = tuple(sum(self.descriptors[name].bytes_per_block for name in group.layer_names)
                                     for group in self.groups)
        except Exception as error:
            self.status.emit("ERROR", phase="registration", reason=f"{type(error).__name__}: {error}")
            raise

    def get_handshake_metadata(self):
        if self.descriptors is None:
            raise RuntimeError("OSCAR offload caches were not registered")
        return OscarStoreHandshake(self.rank, self.identity, self.layout, self.group_bytes,
                                   getattr(self, "allocation_padding_bytes", 0))

    def set_xfer_handshake_metadata_pp_aware(self, metadata):
        expected = {(0, rank) for rank in range(self.world_size)}
        try:
            if set(metadata) != expected:
                raise ValueError("OSCAR offload requires cache registration from every TP rank")
            for (_, rank), item in metadata.items():
                if (not isinstance(item, OscarStoreHandshake) or item.rank != rank
                        or item.identity != self.identity):
                    raise ValueError("OSCAR offload worker model/PT identity differs")
            first = metadata[(0, 0)]
            if any((item.layout, item.group_bytes) != (first.layout, first.group_bytes)
                   for item in metadata.values()):
                raise ValueError("OSCAR offload cache geometry differs between TP ranks")
            self.scheduler.ready = True
            self.status.emit("READY", backend="memcache", ranks=f"{self.world_size}/{self.world_size}",
                             reuse="NOT_YET_VERIFIED", layout=first.layout,
                             cache_alignment_bytes_per_rank={rank: item.allocation_padding_bytes
                                                             for (_, rank), item in metadata.items()},
                             checkpoint_policy="final_reusable_prompt", active_request_paging=False)
        except Exception as error:
            self.status.emit("ERROR", phase="handshake", reason=str(error))
            raise

    def _transfer(self, job, event=None):
        from .offload_diagnostics import context
        token = context.set(dict(event_id=job.event_id, request_id=job.request_id,
                                 operation=job.operation, rank=self.rank))
        try:
            return self._transfer_impl(job, event)
        finally:
            context.reset(token)

    def _transfer_impl(self, job, event=None):
        from .flight_recorder import record
        started = time.monotonic()
        record("transfer_begin", event_id=job.event_id, operation=job.operation, rank=self.rank)
        self.transport.set_device()
        if event is not None:
            # Save producer / load destination dependency; worker-only wait.
            from .offload_diagnostics import phase
            dependency = "destination" if job.operation == "load" else "producer"
            fields = dict(event_id=job.event_id, operation=job.operation,
                          rank=self.rank, dependency=dependency)
            record("transfer_dependency_wait", **fields)
            try:
                with phase(dependency + "_wait"):
                    event.synchronize()
            except Exception as error:
                record("transfer_dependency_failed", **fields, reason=str(error)[:512])
                raise
            record("transfer_dependency_ready", **fields)
        if job.identity != self.identity:
            raise ValueError("OSCAR transfer identity changed")
        keys, pointers, lengths = [], [], []
        object_ranges = []
        for page in job.pages:
            group = self.groups[page.group]
            ranges = [r for name in sorted(group.layer_names)
                      for r in self.descriptors[name].ranges((page.block_id,))]
            keys.append(page.rank_key(self.rank))
            pointers.append([r.address for r in ranges])
            lengths.append([r.size_bytes for r in ranges])
            object_ranges.append(ranges)
        disk_bytes = 0
        start = 0
        while start < len(keys):
            stop, size = start, 0
            while stop < len(keys) and stop - start < 64:
                n = sum(lengths[stop])
                if stop > start and size + n > 64 << 20:
                    break
                size, stop = size + n, stop + 1
            indices = list(range(start, stop))
            present = ([True] * len(indices) if self.files is None or job.operation == "save"
                       else self.transport.exists(keys[start:stop]))
            dram = [i for i, found in zip(indices, present) if found]
            if dram:
                operation = self.transport.put if job.operation == "save" else self.transport.get
                operation([keys[i] for i in dram], [pointers[i] for i in dram], [lengths[i] for i in dram])
            if self.files is not None:
                for i, found in zip(indices, present):
                    if job.operation == "save":
                        self.files.transfer(keys[i], object_ranges[i], "save")
                    elif not found:
                        disk_bytes += self.files.transfer(keys[i], object_ranges[i], "load")
            start = stop
        record("transfer_return", event_id=job.event_id, operation=job.operation,
               rank=self.rank, host_elapsed_s=time.monotonic()-started, file_restore_bytes=disk_bytes)
        total = sum(sum(sizes) for sizes in lengths)
        return (total, disk_bytes) if self.files is not None else total

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, OscarStoreMetadata):
            raise TypeError("OSCAR offload received incompatible scheduler metadata")
        if self._step_saves:
            raise RuntimeError("OSCAR checkpoint producer was not finalized after MTP")
        self._step_saves = tuple(job for job in metadata.jobs if job.operation == "save")
        self._releases.update(metadata.release_requests)
        # Archive #177: recycled destinations may still have queued compute.
        # Record before submission; never wait on the scheduling thread.
        event = None
        if any(job.operation == "load" for job in metadata.jobs):
            import torch
            from .flight_recorder import record
            event = torch.npu.Event()
            event.record(torch.npu.current_stream())
            record("load_dependency_recorded", rank=self.rank, batch_id=metadata.batch_id,
                   transfers=[job.event_id for job in metadata.jobs if job.operation == "load"])
        load_ids = []
        for job in metadata.jobs:
            if job.operation == "load":
                if job.event_id in self._futures:
                    raise RuntimeError("duplicate OSCAR load transaction")
                self._futures[job.event_id] = (job, self._load_executor.submit(self._transfer, job, event))
                load_ids.append(job.event_id)
            elif job.operation != "save":
                raise ValueError("unknown OSCAR transfer operation")
        if load_ids and not self.load_async:
            wait([self._futures[key][1] for key in load_ids])
            self._collect_finished(set(load_ids))
        if forward_context is None or getattr(forward_context, "attn_metadata", None) is None:
            # Native no-forward polling skips wait_for_save. These pages were
            # produced by a previous forward; record its stream dependency now.
            self.wait_for_save()

    def wait_for_layer_load(self, layer_name):
        # Requests remain WAITING_FOR_REMOTE_KVS until all-rank completion.
        return None

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        # Bulk save occurs after target + draft execution, never layerwise.
        return None

    def wait_for_save(self):
        jobs, self._step_saves = self._step_saves, ()
        if not jobs:
            return
        import torch
        event = torch.npu.Event()
        event.record(torch.npu.current_stream())
        for job in jobs:
            if job.event_id in self._futures:
                raise RuntimeError("duplicate OSCAR save transaction")
            self._futures[job.event_id] = (job, self._save_executor.submit(self._transfer, job, event))

    def _collect_finished(self, event_ids=None):
        failure = None
        for event_id, (job, future) in tuple(self._futures.items()):
            if (event_ids is not None and event_id not in event_ids) or not future.done():
                continue
            del self._futures[event_id]
            try:
                count = future.result()
                disk_bytes = 0
                if isinstance(count, tuple):
                    count, disk_bytes = count
                self._receipts.append(Receipt(event_id, self.rank, True, count, file_bytes=disk_bytes))
                self.status.emit("TRANSFER_COMPLETE", terminal=False,
                                 event_id=event_id, request_id=job.request_id,
                                 operation=job.operation, endpoint=job.endpoint,
                                 objects=len(job.pages), bytes=count,
                                 file_restore_bytes=disk_bytes)
                if job.operation == "load":
                    self._receiving.add(job.request_id)
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
                if error.__cause__ is not None:
                    cause = error.__cause__
                    reason += f"; caused by {type(cause).__name__}: {cause}"
                self._receipts.append(Receipt(event_id, self.rank, False, 0, reason))
                self.status.emit("ERROR" if job.operation == "load" else "DEGRADED",
                                 operation=job.operation, reason=reason,
                                 event_id=event_id, request_id=job.request_id,
                                 endpoint=job.endpoint, objects=len(job.pages))
                if job.operation == "load":
                    failure = failure or error
        if failure is not None:
            raise RuntimeError("OSCAR load failed; incomplete hybrid state cannot run") from failure

    def get_finished(self, finished_req_ids):
        self._collect_finished()
        sending, self._releases = self._releases, set()
        receiving, self._receiving = self._receiving, set()
        return sending, receiving

    def build_connector_worker_meta(self):
        receipts, self._receipts = tuple(self._receipts), []
        return OscarStoreWorkerMetadata(receipts)

    def reset_cache(self):
        return self.scheduler.reset()

    def shutdown(self):
        if self.scheduler is None:
            self._save_executor.shutdown(wait=True)
            self._load_executor.shutdown(wait=True)
        # Do not release uncertain in-flight native refs on an engine failure;
        # native allocation teardown owns them. Never reuse those bytes early.
        if self.transport is not None:
            self.transport.close()
        self.status.maybe_summary(force=True)
        self.status.emit("STOPPED")
