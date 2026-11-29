"""Handoff from an immutable SparsePC checkpoint to private native cache rows."""

from array import array
from functools import wraps
from inspect import signature


def _allocation_epochs(pool):
    """Track physical reuse even for unhashed, partially populated FULL pages."""
    if hasattr(pool, "_sparsepc_epochs"):
        return pool._sparsepc_epochs
    epochs = array("Q", [0]) * len(pool.blocks)
    allocate = pool.get_new_blocks

    @wraps(allocate)
    def new_blocks(*args, **kwargs):
        blocks = allocate(*args, **kwargs)
        for block in blocks:
            epochs[block.block_id] += 1
        return blocks

    evict = getattr(pool, "evict_blocks", None)
    if evict is not None:
        @wraps(evict)
        def evict_blocks(block_ids):
            result = evict(block_ids)
            for block_id in block_ids:
                epochs[block_id] += 1
            return result
        pool.evict_blocks = evict_blocks

    reset = pool.reset_prefix_cache

    @wraps(reset)
    def reset_prefix_cache(*args, **kwargs):
        result = reset(*args, **kwargs)
        if result:
            for i in range(len(epochs)):
                epochs[i] += 1
        return result

    pool.get_new_blocks = new_blocks
    pool.reset_prefix_cache = reset_prefix_cache
    pool._sparsepc_epochs = epochs
    return epochs


def _track_partial_states(manager):
    """A GDN row written at an interior cut cannot be hashed as a later boundary."""
    partial = {}
    native_cache = manager.cache_blocks
    native_free = manager.free

    @wraps(native_cache)
    def cache(request, num_tokens, *args, **kwargs):
        rid = request.request_id
        old = partial.get(rid)
        if old is not None and num_tokens > old:
            block = manager.block_size
            row = old // block
            if num_tokens > (row + 1) * block:
                # This forward writes its final state on a later row. The
                # old row still contains state(old), even when both endpoints
                # lie many native steps beyond the original SparsePC import.
                manager.num_cached_block[rid] = max(manager.num_cached_block[rid], row + 1)
            if num_tokens % block:
                partial[rid] = num_tokens
            else:
                del partial[rid]
        return native_cache(request, num_tokens, *args, **kwargs)

    @wraps(native_free)
    def free(request_id):
        partial.pop(request_id, None)
        return native_free(request_id)

    manager.cache_blocks = cache
    manager.free = free
    return partial


class NativePages:
    def __init__(self, scheduler):
        from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

        self.manager = scheduler.kv_cache_manager
        self.coordinator = self.manager.coordinator
        self.pool = self.manager.block_pool
        self.groups = self.manager.kv_cache_config.kv_cache_groups
        self.managers = self.coordinator.single_type_managers
        self.full = tuple(i for i, g in enumerate(self.groups) if isinstance(g.kv_cache_spec, FullAttentionSpec))
        self.states = tuple(i for i, g in enumerate(self.groups) if isinstance(g.kv_cache_spec, MambaSpec))
        if not self.states or not self.full or len(self.states) + len(self.full) != len(self.groups):
            raise ValueError("SparsePC requires FULL attention and GDN cache groups")
        if any(getattr(self.groups[i].kv_cache_spec, "request_window_storage", False) for i in self.full):
            raise ValueError("SparsePC checkpoint windows require experimental_request_windows=false")
        if self.coordinator.pcp_world_size != 1 or self.coordinator.dcp_world_size != 1:
            raise ValueError("SparsePC page handoff requires unsharded token pages (PCP=DCP=1)")
        self._epochs = _allocation_epochs(self.pool)
        self._partial = {i: _track_partial_states(self.managers[i]) for i in self.states}

    def capture(self, rid, c):
        """Remember the producer page identities. Idle checkpoints hold no native pin."""
        if c <= 0:
            return None
        pages = {}
        stamps = []
        for gid in self.full:
            manager = self.managers[gid]
            n = (c - 1) // manager.block_size + 1
            blocks = manager.req_to_blocks.get(rid, ())[:n]
            if len(blocks) < n or any(b.is_null for b in blocks):
                return None
            ids = tuple(b.block_id for b in blocks)
            pages[gid] = ids
            stamps.extend((i, self._epochs[i]) for i in ids)
        return pages, tuple(stamps)

    def valid(self, epochs):
        return all(self._epochs[i] == epoch for i, epoch in epochs)

    def dense_overlap(self, request, limit, owners=None):
        from vllm.v1.core.kv_cache_utils import BlockHashListWithBlockSize

        overlap = limit
        for index, group in enumerate(self.coordinator.attention_groups):
            spec, gids, manager_cls = group[:3]
            if gids[0] not in self.full:
                continue
            block_size = spec.block_size
            hashes = request.block_hashes
            if block_size != self.coordinator.hash_block_size:
                hashes = BlockHashListWithBlockSize(hashes, self.coordinator.hash_block_size, block_size)
            hit = manager_cls.find_longest_cache_hit(
                block_hashes=hashes, max_length=limit, kv_cache_group_ids=gids,
                block_pool=self.pool, kv_cache_spec=spec, alignment_tokens=block_size,
                drop_eagle_block=(group[3] if len(group) == 4 else
                                  index in self.coordinator.eagle_attn_group_indices),
                dcp_world_size=1, pcp_world_size=1,
            )
            overlap = min(overlap, len(hit[0]) * block_size)
            if owners is not None:
                # Reuse the finder's results. A duplicate hash in the pool can
                # resolve to a different physical producer of the same prefix.
                owners.update(zip(gids, hit))
        return max(0, overlap)

    def matches_native_owners(self, c, pages, owners):
        """Check the source of every native FULL/MTP row through exclusive cut C."""
        for gid in self.full:
            count = (c - 1) // self.managers[gid].block_size + 1
            actual = owners.get(gid, ())
            if len(pages[gid]) != count or len(actual) < count:
                return False
            if any(actual[i].block_id != source for i, source in enumerate(pages[gid])):
                return False
        return True

    def proposal(self, c, pages):
        blocks = tuple([] for _ in self.groups)
        for gid in self.full:
            whole = c // self.managers[gid].block_size
            blocks[gid].extend(self.pool.blocks[i] for i in pages[gid][:whole])
        return self.manager.create_kv_cache_blocks(blocks)

    def allocate(self, original, request, count, args, kwargs, c, pages, epochs):
        """Pin valid sources, then let vLLM admit shared and private pages together."""
        if not self.valid(epochs):
            return None, ()
        bound = signature(original).bind(request, count, *args, **kwargs)
        options = bound.arguments
        if request.num_computed_tokens or options.get("num_external_computed_tokens", 0):
            raise ValueError("SparsePC handoff expects a new local prefill")
        # A source must remain stable until every TP worker acknowledges its
        # copy, including when the producer already finished or was preempted.
        source = tuple(self.pool.blocks[i] for i in dict.fromkeys(i for i, _ in epochs))
        edges = [gid for gid in self.full if c % self.managers[gid].block_size]
        needed = len(self.states) + len(edges)
        if needed + sum(b.ref_cnt == 0 for b in source) > self.pool.get_num_free_blocks():
            return None, ()

        private = []
        success = False
        rid = request.request_id
        self.pool.touch(source)
        try:
            private = self.pool.get_new_blocks(needed)
            blocks = tuple(list(group) for group in self.proposal(c, pages).blocks)
            for gid, edge in zip(edges, private):
                blocks[gid].append(edge)
            for gid, prev in zip(self.states, private[len(edges):]):
                # Native GDN consumes only the last row of the hit block list.
                prev_index = (c - 1) // self.managers[gid].block_size
                blocks[gid].extend([self.pool.null_block] * prev_index)
                blocks[gid].append(prev)
            options["num_new_computed_tokens"] = c
            options["new_computed_blocks"] = self.manager.create_kv_cache_blocks(blocks)
            delayed = options.get("delay_cache_blocks", False)
            options["delay_cache_blocks"] = True
            result = original(*bound.args, **bound.kwargs)
            if result is None:
                return None, ()

            for gid in edges:
                # allocate_new_computed_blocks() counted the private edge as
                # already cached. Publish its hash only after a full token page.
                self.managers[gid].num_cached_block[rid] = c // self.managers[gid].block_size
            for gid in self.states:
                manager = self.managers[gid]
                if manager.mamba_cache_mode == "align":
                    # With zero speculative slots and no block crossing, the
                    # native early return allocated no new GDN row. Our private
                    # previous row became the live row for this request.
                    manager._allocated_block_reqs.add(rid)
                if c % manager.block_size:
                    # If the next forward finishes exactly at the end of
                    # this row, that is a legitimate native checkpoint. If
                    # the forward crosses the row, skip its uncommitted end.
                    manager.num_cached_block[rid] = c // manager.block_size
                    self._partial[gid][rid] = c
            if not delayed and self.manager.enable_caching:
                self.coordinator.cache_blocks(request, min(c + count, request.num_tokens))
            success = True
            return result, source
        finally:
            self.pool.free_blocks(private)
            if not success:
                self.pool.free_blocks(source)
