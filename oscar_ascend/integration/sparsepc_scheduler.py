"""Scheduler-side selection and rank-coherent admission of SparsePC snapshots."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path

from ..sparsepc import CheckpointStore, Placement
from ..sparsepc.ack import AckQueue
from ..sparsepc_config import feature_config
from .sparsepc_pages import NativePages


@dataclass
class StepPlan:
    ack_path: str
    captures: list = field(default_factory=list)
    restores: list = field(default_factory=list)
    replays: list = field(default_factory=list)
    drops: tuple = ()
    expected_tokens: dict = field(default_factory=dict)


@dataclass
class ProducerSpan:
    """Committed text in this capture's forward, shared by its retained cuts."""
    start: int
    tokens: tuple

    def overlap(self, request, cut, limit):
        stop = min(limit, self.start + len(self.tokens))
        pos = cut
        while pos < stop and request.all_token_ids[pos] == self.tokens[pos - self.start]:
            pos += 1
        return pos


def plain_text(request):
    return (not getattr(request, "mm_features", None) and getattr(request, "prompt_embeds", None) is None
            and getattr(request, "lora_request", None) is None)


def prefix_identity(req, end, block_size):
    """A chained native hash plus the unaligned suffix and its native namespace."""
    n, tail = divmod(end, block_size)
    parent = req.block_hashes[n - 1] if n else None
    if not tail:
        return end, parent
    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys
    start = end - tail
    extras, _ = generate_block_hash_extra_keys(req, start, end, 0)
    return end, parent, tuple(req.all_token_ids[start:end]), extras


def intercept(instance, name, wrapper):
    original = getattr(instance, name)
    @wraps(original)
    def bound(*args, **kwargs):
        return wrapper(original, *args, **kwargs)
    setattr(instance, name, bound)


class SparseScheduler:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.manager = scheduler.kv_cache_manager
        if (scheduler.connector is not None or scheduler.parallel_config.pipeline_parallel_size != 1
                or scheduler.cache_config.mamba_cache_mode not in ("align", "all")):
            raise ValueError("SparsePC requires local GDN align/all caching with PP=1")
        self.native = NativePages(scheduler)
        if (scheduler.cache_config.mamba_cache_mode == "all"
                and any(self.native.groups[i].kv_cache_spec.block_size < scheduler.max_model_len
                        for i in self.native.states)):
            # Ascend's all-mode GDN metadata selects column zero throughout.
            # The pinned platform gives it one logical row per full sequence.
            raise ValueError("SparsePC requires a full-sequence GDN row in Ascend all mode")
        self.hash_block = self.manager.coordinator.hash_block_size
        self.hist_alignment = getattr(self.manager.coordinator, "lcm_block_size", scheduler.block_size)
        flags = feature_config({})
        settings = flags["sparsepc"]
        self.mtp = int(bool(scheduler.use_eagle))
        self.oscar = os.getenv("OSCAR_ENABLED") == "1"
        self.place = Placement(settings, scheduler.max_model_len)
        self.store = CheckpointStore(int(settings["budget_gb"] * 1024**3),
                                     scheduler.parallel_config.tensor_parallel_size)
        self.queue = AckQueue.create()
        self.resident = {}
        self.producer_spans = {}
        self.pending = {}
        self.retry_native = set()
        self.admitted = {}
        self.transfers = {}
        self.waiting = set()
        self.replaying = {}
        self.seen = set()
        self.serial = 0
        self.recent = self.sink = 0
        if self.oscar:
            path = os.environ.get("OSCAR_TARGET_CONFIG") or Path(__file__).resolve().parents[2] / "configs/target.json"
            target = json.loads(Path(path).read_text())
            self.sink, self.recent = target["sink_tokens"], target["recent_tokens"]
        groups = self.native.groups
        self.states_bytes = sum(len(groups[i].layer_names) * groups[i].kv_cache_spec.page_size_bytes
                                for i in self.native.states)
        self.kv_bytes = 0
        if self.recent:
            for i in self.native.full:
                spec = groups[i].kv_cache_spec
                self.kv_bytes += len(groups[i].layer_names) * spec.num_kv_heads * (spec.head_size + spec.head_size_v) * 2
        intercept(self.manager, "get_computed_blocks", self.lookup)
        intercept(self.manager, "allocate_slots", self.allocate)
        intercept(self.manager, "reset_prefix_cache", self.reset)
        intercept(scheduler, "_update_after_schedule", self.plan)
        intercept(scheduler, "schedule", self.schedule)
        print(f"[sparsepc] strategy={settings['strategy']} budget_bytes_per_rank={self.store.budget_bytes}", flush=True)

    def poll(self):
        for kind, gen, rank, size in self.queue.take():
            if kind == "ready":
                self.waiting.discard(("capture", gen, rank))
                self.store.prepared(gen, rank, size)
            elif kind == "miss":
                self.waiting.discard(("capture", gen, rank))
                self.store.discard(gen)
            elif kind == "drop":
                self.waiting.discard(("drop", gen, rank))
                if self.store.dropped(gen, rank):
                    self.resident.pop(gen, None)
                    self.producer_spans.pop(gen, None)
            elif kind == "used":
                pages, ranks, generation = self.transfers[size]
                ranks.add(rank)
                if len(ranks) == self.store.tp_size:
                    self.native.pool.free_blocks(pages)
                    self.store.release(generation)
                    del self.transfers[size]

    def schedule(self, original, *args, **kwargs):
        self.pending.clear()
        if self.waiting or self.transfers:
            self.poll()
        return original(*args, **kwargs)

    def reset(self, original):
        ok = original()
        if ok:
            for generation in self.resident:
                self.store.discard(generation)
        return ok

    def lookup(self, original, req):
        native = original(req)
        if req.request_id in self.retry_native:
            self.retry_native.remove(req.request_id)
            return native
        if req.skip_reading_prefix_cache or req.num_prompt_tokens < 2:
            return native
        if not self.resident and (self.place.tracker is None or self.place.solved):
            return native
        rid = req.request_id
        limit = min(req.num_prompt_tokens - self.mtp, req.num_tokens - 1)
        owners = {} if self.mtp and not self.oscar else None
        depth = (self.native.dense_overlap(req, limit, owners) if owners is not None
                 else self.native.dense_overlap(req, limit))
        if rid not in self.seen:
            self.place.observe(depth - depth % self.hist_alignment)
            self.seen.add(rid)
        if self.mtp and not self.oscar:
            # Native FULL has no pre-quant writer observer. Its verified
            # EAGLE lookup (including the dropped lookahead page) supplies
            # the proof that all native draft KV was written.
            limit = min(limit, depth)
        for c in reversed(self.place.between(max(0, native[1] - 1), limit)):
            key = prefix_identity(req, c + self.mtp, self.hash_block)
            gen = self.store.ready(key)
            if gen is None:
                continue
            pages, epochs = self.resident[gen]
            if not self.native.valid(epochs):
                self.store.discard(gen)
                continue
            if owners is not None and not self.native.matches_native_owners(c, pages, owners):
                continue
            span = self.producer_spans.get(gen)
            overlap = span.overlap(req, c, limit) if span is not None and plain_text(req) else c
            self.pending[rid] = key, gen, max(depth, overlap)
            return self.native.proposal(c, pages), c
        return native

    def allocate(self, original, request, num_new_tokens, *args, **kwargs):
        rid = request.request_id
        pending = self.pending.pop(rid, None)
        if pending is None:
            return original(request, num_new_tokens, *args, **kwargs)
        key, gen, depth = pending
        c = self.store.position(gen)
        if kwargs.get("num_new_computed_tokens") != c or self.store.acquire(key) != gen:
            return None
        pages, epochs = self.resident[gen]
        result, refs = self.native.allocate(original, request, num_new_tokens, args, kwargs, c, pages, epochs)
        if result is None:
            self.store.release(gen)
            self.retry_native.add(rid)
            return None
        self.serial += 1
        self.admitted[rid] = gen, depth, self.serial
        self.transfers[self.serial] = refs, set(), gen
        return result

    def plan(self, original, output):
        plan = StepPlan(self.queue.path)
        for rid in set(output.finished_req_ids) | set(getattr(output, "preempted_req_ids", ()) or ()):
            self.replaying.pop(rid, None)
            self.seen.discard(rid)
            self.retry_native.discard(rid)
        for rid, count in output.num_scheduled_tokens.items():
            req = self.scheduler.requests[rid]
            start = req.num_computed_tokens
            restore = self.admitted.pop(rid, None)
            if restore:
                gen, depth, transfer = restore
                pages, _ = self.resident[gen]
                plan.restores.append((rid, gen, start, depth, transfer, pages))
                self.replaying[rid] = start, depth
            if rid in self.replaying:
                c, depth = self.replaying[rid]
                if start < depth:
                    plan.replays.append((rid, c, depth, start, min(start+count, depth)))
                if start + count >= depth:
                    del self.replaying[rid]
            end = min(start + count, req.num_prompt_tokens)
            if req.skip_reading_prefix_cache or start >= end:
                continue
            # MTP input at C-1 depends on token C. The worker verifies that
            # dependency, including the native backup ID for a chunk boundary.
            candidates = {}
            # Fixed placement floors the raw multiple to kernel_block_size.
            # Consult the known prompt extent so a raw multiple in the next
            # chunk still selects its floor inside the current one.
            bound = min(end, req.num_prompt_tokens - self.mtp)
            horizon = min(req.num_prompt_tokens, bound + self.place.block - 1)
            for c in self.place.between(start, horizon):
                if c > bound:
                    break
                key = prefix_identity(req, c + self.mtp, self.hash_block)
                if self.store.contains(key):
                    continue
                size = self.states_bytes + self.kv_bytes * min(self.recent, max(0,c-self.sink))
                candidates[c] = key, size
            cuts = self.store.select_cuts((c, size) for c, (_, size) in candidates.items())
            span = None
            cohort = prefix_identity(req, req.num_prompt_tokens, self.hash_block) if cuts else None
            for c in reversed(cuts):
                captured = self.native.capture(rid, c)
                if captured is None:
                    continue
                key, size = candidates[c]
                gen = self.store.reserve_ordered(key, c, cohort, size)
                if gen is not None:
                    self.resident[gen] = captured
                    if plain_text(req):
                        if span is None:
                            span = ProducerSpan(cuts[0], tuple(req.all_token_ids[cuts[0]:end]))
                        self.producer_spans[gen] = span
                    if self.mtp:
                        plan.expected_tokens[gen] = req.all_token_ids[c]
                    plan.captures.append((rid, gen, c, start, start+count))
        plan.drops = self.store.drain_drops()
        if plan.drops and plan.captures:
            retired = set(plan.drops)
            plan.captures = [cap for cap in plan.captures if cap[1] not in retired]
            for gen in retired:
                plan.expected_tokens.pop(gen, None)
        if plan.captures or plan.restores or plan.drops or plan.replays:
            output.sparsepc_step = plan
            for rank in range(self.store.tp_size):
                self.waiting.update(("capture", cap[1], rank) for cap in plan.captures)
                self.waiting.update(("drop", gen, rank) for gen in plan.drops)
        return original(output)
