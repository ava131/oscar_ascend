"""Scheduler half of the external joint-checkpoint connector.

Archive #37-49/#127/#128/#171: retain real native pages until every TP DMA
finishes. #163: external hits resume through native warm-prefill semantics.
No device work, native hash replacement, or synthetic GDN checkpoint.
"""
from collections import OrderedDict
import hashlib
from uuid import uuid4

from .offload_protocol import Checkpoint, Page, ReceiptBarrier, Transfer, prefix_hash


class CheckpointScheduler:
    MAX_CHECKPOINTS = 4096
    MAX_LOADS = 4

    def __init__(self, groups, world_size, identity, transport, status):
        self.groups = groups
        self.world_size = world_size
        self.identity = identity
        self.transport = transport
        self.status = status
        self.session = uuid4().hex
        self.native = None
        self.pool = None
        self.ready = False
        self.checkpoints = OrderedDict()
        self.jobs = {}
        self.pinned = {}
        self.outgoing = []
        self.attempted = set()
        # IDs and immutable checkpoint identity only: no extra page ownership.
        self.pending_saves = OrderedDict()
        self.selected = {}
        self.loaded = {}
        self.barrier = ReceiptBarrier(world_size)
        self.save_keys = {}
        self.deferred = set()
        self.releases = []
        self.lookup_local = {}
        self.admissions = {}
        self._save_reported = False
        self._reuse_reported = False
        self._file_reuse_reported = False
        self.files = None
        self.file_leases = {}
        self.file_reads = {}
        self._trace_reasons = {}

    def trace(self, event, request=None, **fields):
        telemetry = getattr(self.native, "_oscar_serving_stats", None)
        if telemetry is None:
            return
        if request is not None:
            fields.update(request_id=request.request_id, generation=request.num_preemptions)
            if event == "SAVE_STATE":
                state = (request.num_preemptions, fields.get("reason"))
                if self._trace_reasons.get(request.request_id) == state:
                    return
                self._trace_reasons[request.request_id] = state
        telemetry.diagnostic(event, **fields)

    def lookup_result(self, request, outcome, endpoint=None, **fields):
        self.trace("LOOKUP", request, outcome=outcome, endpoint=endpoint,
                   local_tokens=self.lookup_local.get(request.request_id, 0),
                   active_loads=sum(j.operation == "load" for j in self.jobs.values()),
                   pending_saves=len(self.pending_saves), **fields)

    def _lease_files(self, token, keys):
        if self.files is not None:
            self.files.lease(keys, 1)
            self.file_leases[token] = keys

    def _release_files(self, token):
        keys = self.file_leases.pop(token, None)
        if keys is not None:
            self.files.lease(keys, -1)

    def bind(self, scheduler):
        policy = scheduler._oscar_prefix_checkpoint_policy
        if policy is None:
            raise ValueError("OSCAR offload requires native prefix caching in align mode")
        self.native = scheduler
        self.policy = policy
        self.coordinator = scheduler.kv_cache_manager.coordinator
        self.pool = self.coordinator.block_pool

    def observe(self, request, computed, *, draining=False):
        if not self.ready or request.request_id in self.attempted:
            return
        endpoint = self.policy.terminal_position(request.num_prompt_tokens)
        if not endpoint or computed < endpoint:
            self.trace("SAVE_STATE", request, reason="before_terminal", endpoint=endpoint)
            return
        # Only the real terminal state retained by the existing native lease
        # is eligible, never a later mutable decode state.
        leases = self.coordinator._oscar_prefix_checkpoint_leases
        if request.request_id not in leases.blocks_by_request:
            self.trace("SAVE_STATE", request, reason="no_joint_gdn_lease", endpoint=endpoint)
            return
        key_hash = prefix_hash(request, endpoint, self.coordinator.hash_block_size)
        if (endpoint, key_hash) in self.checkpoints:
            self.trace("SAVE_STATE", request, reason="already_published", endpoint=endpoint)
            self.attempted.add(request.request_id)
            self.pending_saves.pop(request.request_id, None)
            return
        if (any(job.operation == "save" for job in self.jobs.values())
                or (self.pending_saves and not draining)):
            if request.request_id not in self.pending_saves:
                if len(self.pending_saves) >= self.native.max_num_running_reqs:
                    self.status.record_counter("save_queue_full")
                    self.trace("SAVE_STATE", request, reason="queue_full", endpoint=endpoint)
                    return
                self.pending_saves[request.request_id] = (endpoint, key_hash, request.num_preemptions)
                self.status.record_counter("queued_saves")
                self.trace("SAVE_STATE", request, reason="queued", endpoint=endpoint)
                self.status.emit("SAVE_QUEUED", terminal=False, request_id=request.request_id,
                                 endpoint=endpoint, pending=len(self.pending_saves))
            return
        event_id = uuid4().hex
        pages, owners = [], {}
        from vllm.v1.kv_cache_interface import MambaSpec
        from vllm.v1.core.kv_cache_utils import BlockHashListWithBlockSize, make_block_hash_with_group_id
        for group_id, manager in enumerate(self.coordinator.single_type_managers):
            block_size = manager.block_size
            stop = endpoint // block_size
            indices = (stop - 1,) if isinstance(manager.kv_cache_spec, MambaSpec) else range(stop)
            blocks = manager.req_to_blocks.get(request.request_id, ())
            hashes = request.block_hashes
            if block_size != self.coordinator.hash_block_size:
                hashes = BlockHashListWithBlockSize(hashes, self.coordinator.hash_block_size, block_size)
            for index in indices:
                if isinstance(manager.kv_cache_spec, MambaSpec):
                    block = leases.block_for_request(request.request_id, manager)
                else:
                    block = blocks[index] if index < len(blocks) else None
                if block is None or block.is_null:
                    self.trace("SAVE_STATE", request, reason="page_unavailable", endpoint=endpoint)
                    return
                if index >= len(hashes) or block.block_hash != make_block_hash_with_group_id(hashes[index], manager.kv_cache_group_id):
                    self.trace("SAVE_STATE", request, reason="hash_not_published", endpoint=endpoint)
                    return
                key = f"oscar/{self.identity}/{self.session}/{event_id}/g{group_id}/b{index}"
                pages.append(Page(group_id, index, block.block_id, key))
                owners[block.block_id] = block
        job = Transfer(event_id, request.request_id, "save", endpoint, 0,
                       tuple(pages), self.identity, request.num_preemptions)
        self.attempted.add(request.request_id)
        self.pending_saves.pop(request.request_id, None)
        self.pool.touch(list(owners.values()))
        self.pinned[event_id] = tuple(owners.values())
        self.jobs[event_id] = job
        self.save_keys[event_id] = (endpoint, key_hash)
        self.trace("SAVE_STATE", request, reason="admitted", endpoint=endpoint, event_id=event_id,
                   cache_identity=self.identity, endpoint_hash=hashlib.sha256(str(key_hash).encode()).hexdigest())
        self.outgoing.append(job)
        self._lease_files(event_id, [p.rank_key(r) for p in pages for r in range(self.world_size)])

    def drain_pending_saves(self):
        if any(job.operation == "save" for job in self.jobs.values()):
            return
        for request_id, identity in tuple(self.pending_saves.items()):
            self.pending_saves.pop(request_id)
            request = self.native.requests.get(request_id)
            endpoint, key_hash, generation = identity
            if (request is None or request.num_preemptions != generation
                    or prefix_hash(request, endpoint, self.coordinator.hash_block_size) != key_hash):
                self.trace("SAVE_DROPPED", request_id=request_id, generation=generation,
                           reason="request_gone_or_generation_changed", endpoint=endpoint)
                self.status.record_counter("pending_save_invalidated")
                continue
            self.observe(request, request.num_computed_tokens, draining=True)
            if any(job.operation == "save" for job in self.jobs.values()):
                return
            self.status.record_counter("pending_save_not_admitted")
            self.trace("SAVE_DROPPED", request, reason="pending_not_admitted", endpoint=endpoint)

    def required_pages(self, checkpoint, local_tokens):
        from vllm.v1.kv_cache_interface import MambaSpec
        return tuple(page for page in checkpoint.pages
                     if isinstance(self.coordinator.single_type_managers[page.group].kv_cache_spec, MambaSpec)
                     or (page.logical_index + 1) * self.coordinator.single_type_managers[page.group].block_size > local_tokens)

    def lookup(self, request, local_tokens):
        if not self.ready:
            raise RuntimeError("OSCAR offload worker handshake incomplete")
        self._release_files("select:" + request.request_id)
        self.selected.pop(request.request_id, None)
        self.lookup_local[request.request_id] = local_tokens
        if getattr(request, "skip_reading_prefix_cache", False):
            # Prompt-logprob and explicit bypass requests must compute tokens
            # even when the external store has a compatible checkpoint.
            self.status.record_counter("external_read_bypasses")
            self.lookup_result(request, "bypass")
            return 0, False
        terminal = self.policy.terminal_position(request.num_prompt_tokens)
        miss_reason = ("no_reusable_endpoint" if not terminal else
                       "local_covers_reusable_endpoint" if local_tokens >= terminal else
                       "catalog_miss_no_known_producer")
        if local_tokens:
            self.status.record_counter("local_lookup_hits")
        for endpoint in range(terminal, local_tokens, -self.policy.alignment_tokens):
            key = (endpoint, prefix_hash(request, endpoint, self.coordinator.hash_block_size))
            checkpoint = self.checkpoints.get(key)
            if checkpoint is None:
                if key in self.save_keys.values():
                    miss_reason = "matching_save_inflight"
                elif any(value[:2] == key for value in self.pending_saves.values()):
                    miss_reason = "matching_save_pending"
                continue
            # Only external candidates need a receive slot. Local hits and
            # catalog misses can proceed through native scheduling normally.
            if sum(job.operation == "load" for job in self.jobs.values()) >= self.MAX_LOADS:
                self.status.record_counter("load_slots_full")
                self.lookup_result(request, "load_slots_full", endpoint)
                return None, False
            keys = [page.rank_key(rank) for page in self.required_pages(checkpoint, local_tokens)
                    for rank in range(self.world_size)]
            self._lease_files("select:" + request.request_id, keys)
            present = self.transport.exists(keys)
            dram_missing = sum(not value for value in present)
            if self.files is not None:
                missing = [i for i, found in enumerate(present) if not found]
                if missing:
                    present = list(present)
                    for i, found in zip(missing, self.files.exists([keys[i] for i in missing])):
                        present[i] = found
            if not all(present):
                missing_keys = [key for key, found in zip(keys, present) if not found]
                self.trace("REQUIRED_OBJECTS_MISSING", request, endpoint=endpoint,
                           missing_count=len(missing_keys), missing_keys=missing_keys[:8],
                           dram_missing_count=dram_missing)
                miss_reason = "required_objects_missing"
                self._release_files("select:" + request.request_id)
                del self.checkpoints[key]
                self.status.record_counter("evicted_checkpoints")
                continue
            self.checkpoints.move_to_end(key)
            self.selected[request.request_id] = (checkpoint, local_tokens)
            self.lookup_result(request, "external_selected", endpoint,
                               endpoint_hash=hashlib.sha256(str(key[1]).encode()).hexdigest(), cache_identity=self.identity)
            return endpoint - local_tokens, True
        self.status.record_counter("external_lookup_misses")
        self.lookup_result(request, miss_reason, terminal)
        return 0, False

    def allocated(self, request, blocks, external_tokens):
        # Archive #177: async resume has no new lookup; retain admitted coverage.
        had_lookup = request.request_id in self.lookup_local
        local = self.lookup_local.pop(request.request_id, 0)
        previous = self.admissions.get(request.request_id)
        if had_lookup and (previous is None or previous[2] != request.num_preemptions):
            self.admissions[request.request_id] = (local, external_tokens, request.num_preemptions)
            telemetry = getattr(self.native, "_oscar_serving_stats", None)
            if telemetry is not None:
                telemetry.coverage(request, local, external_tokens, self.policy.terminal_position(request.num_prompt_tokens))
            self.trace("ALLOCATION", request, local_tokens=local, external_tokens=external_tokens)
        if not external_tokens:
            return
        checkpoint, local = self.selected.pop(request.request_id)
        if checkpoint.endpoint - local != external_tokens:
            raise ValueError("offload allocation changed the selected checkpoint")
        from vllm.v1.kv_cache_interface import MambaSpec
        pages = []
        for page in self.required_pages(checkpoint, local):
            manager = self.coordinator.single_type_managers[page.group]
            if not isinstance(manager.kv_cache_spec, MambaSpec) and (page.logical_index + 1) * manager.block_size <= local:
                continue  # Never write to shared local-prefix blocks.
            destination = blocks.blocks[page.group][page.logical_index]
            if destination.is_null:
                raise ValueError("offload destination is a null native block")
            pages.append(Page(page.group, page.logical_index, destination.block_id, page.key))
        job = Transfer(uuid4().hex, request.request_id, "load", checkpoint.endpoint,
                       local, tuple(pages), self.identity, request.num_preemptions)
        self.jobs[job.event_id] = job
        self.outgoing.append(job)
        keys = self.file_leases.pop("select:" + request.request_id, None)
        if keys is not None:
            self.file_leases[job.event_id] = keys

    def metadata(self):
        result, self.outgoing = tuple(self.outgoing), []
        return result

    def completed(self, receipts):
        for receipt in receipts:
            if receipt.event_id not in self.jobs:
                continue  # Late/duplicate completion cannot publish or free again.
            complete = self.barrier.add(receipt)
            self.trace("RANK_RECEIPT", event_id=receipt.event_id, rank=receipt.rank, success=receipt.success)
            if complete is None:
                continue
            job = self.jobs.pop(receipt.event_id)
            self._release_files(job.event_id)
            saved_key = self.save_keys.pop(job.event_id, None)
            if job.operation == "save" and job.request_id in self.deferred:
                self.deferred.remove(job.request_id)
                self.releases.append(job.request_id)
            refs = self.pinned.pop(job.event_id, ())
            if refs:
                self.pool.free_blocks(refs)
            failed = [r for r in complete if not r.success]
            if failed:
                self.status.record_counter("transfer_failures")
                self.status.emit("ERROR" if job.operation == "load" else "DEGRADED",
                                 operation=job.operation, reason=failed[0].error)
                if job.operation == "load":
                    raise RuntimeError("OSCAR external checkpoint load failed; refusing partial hybrid state")
                continue
            byte_count = sum(r.byte_count for r in complete)
            self.status.record_counter(job.operation + "_bytes", byte_count)
            if job.operation == "save":
                # Source request may already be finished. Resolve the token hash
                # captured with the transaction, not a new request with reused ID.
                key = saved_key
                self.checkpoints[key] = Checkpoint(job.endpoint, key[1], job.pages)
                while len(self.checkpoints) > self.MAX_CHECKPOINTS:
                    self.checkpoints.popitem(last=False)
                self.status.record_counter("saved_checkpoints")
                self.trace("CHECKPOINT_PUBLISHED", event_id=job.event_id, request_id=job.request_id,
                           endpoint=job.endpoint, endpoint_hash=hashlib.sha256(str(key[1]).encode()).hexdigest(), cache_identity=self.identity)
                self.status.emit("SAVE_COMPLETE", checkpoint_tokens=job.endpoint,
                                 ranks=f"{self.world_size}/{self.world_size}", bytes=byte_count,
                                 terminal=not self._save_reported)
                self._save_reported = True
            else:
                self.loaded[job.request_id] = job
                self.trace("LOAD_COMPLETE", event_id=job.event_id, request_id=job.request_id, endpoint=job.endpoint)
                self.file_reads[job.request_id] = sum(r.file_bytes for r in complete)

    def finished(self, request):
        if self.pending_saves.pop(request.request_id, None) is not None:
            self.status.record_counter("pending_save_finished")
            self.trace("SAVE_STATE", request, reason="finished_before_save")
        self._release_files("select:" + request.request_id)
        delayed = any(j.operation == "save" and j.request_id == request.request_id
                      for j in self.jobs.values())
        if delayed:
            self.deferred.add(request.request_id)
        # Native WAITING_FOR_REMOTE_KVS also retains canceled loads. Returning
        # True here preserves the same ownership if called directly; release
        # comes ONLY through finished_recving, never a duplicate send release.
        delayed = delayed or any(j.operation == "load" and j.request_id == request.request_id
                                 for j in self.jobs.values())
        job = self.loaded.pop(request.request_id, None)
        self.selected.pop(request.request_id, None)
        admission = self.admissions.pop(request.request_id, None)
        status_name = getattr(request.status, "name", "")
        successful = status_name in {"FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"}
        if (admission is not None and successful and request.num_preemptions == admission[2]
                and request.num_computed_tokens >= request.num_prompt_tokens):
            local, external, _ = admission
            self.status.record_counter("completed_requests")
            self.status.record_counter("completed_prompt_tokens", request.num_prompt_tokens)
            if local + external:
                self.status.record_counter("completed_reuse_requests")
            if request.num_prompt_tokens - local - external <= 1:
                self.status.record_counter("completed_logits_only_requests")
            if 0 < self.policy.terminal_position(request.num_prompt_tokens) <= local + external:
                self.status.record_counter("completed_full_checkpoint_requests")
            self.status.record_counter("completed_prefill_tokens", request.num_prompt_tokens - local - external)
            self.status.record_counter("completed_local_prefix_tokens", local)
            if local:
                self.status.record_counter("completed_local_hit_requests")
        if job is None:
            return delayed
        # A normal successful completion, not receipt/allocation/HTTP headers,
        # establishes that a continuation actually consumed the restored state.
        if (not successful
                or request.num_preemptions != job.preemptions
                or request.num_computed_tokens <= job.endpoint):
            return delayed
        reused = job.endpoint - job.local_tokens
        self.status.record_counter("external_hits")
        self.status.record_counter("external_tokens_reused", reused)
        file_bytes = self.file_reads.pop(request.request_id, 0)
        self.status.record_counter("file_restore_bytes", file_bytes)
        self.status.emit("WORKING", verified=True, source="file" if file_bytes else "memcache", file_bytes=file_bytes,
                         external_tokens=reused, local_tokens=job.local_tokens,
                         remaining_prefill=request.num_prompt_tokens - job.endpoint,
                         ranks=f"{self.world_size}/{self.world_size}",
                         terminal=not (self._file_reuse_reported if file_bytes else self._reuse_reported))
        if file_bytes:
            self._file_reuse_reported = True
        self._reuse_reported = True
        return delayed

    def freed(self, request_id):
        self._trace_reasons.pop(request_id, None)
        self.pending_saves.pop(request_id, None)
        self._release_files("select:" + request_id)
        self.file_reads.pop(request_id, None)
        self.attempted.discard(request_id)
        self.selected.pop(request_id, None)
        self.loaded.pop(request_id, None)
        self.lookup_local.pop(request_id, None)
        self.admissions.pop(request_id, None)

    def reset(self):
        if self.jobs:
            return False
        for token in tuple(self.file_leases):
            self._release_files(token)
        self.file_reads.clear()
        self.checkpoints.clear()
        self.selected.clear()
        self.loaded.clear()
        self.attempted.clear()
        self.pending_saves.clear()
        self.lookup_local.clear()
        self.admissions.clear()
        return True
