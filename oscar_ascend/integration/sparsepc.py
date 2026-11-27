"""Bounded retention of real native sparse recurrent checkpoints.

Archive #26/#37-49/#127/#128/#157/#163/#171: native hash publication,
physical FULL/GDN geometry, accepted-state ownership and native lookup remain
authoritative. No tensor snapshot, state restore, scheduler split or lookup
override is performed. This adapter uses the reference sparsePC placement
algorithm, not its incompatible all-mode snapshot/runtime patch.
"""

from collections import OrderedDict
from dataclasses import dataclass
import atexit
import json
import logging
from math import ceil, lcm
import os
import subprocess
import sys
import tempfile
from weakref import WeakSet

logger = logging.getLogger(__name__)
_retentions = WeakSet()
_cleanup_registered = False
CHECKPOINT_LIMIT = 16
WARMUP_HITS = 100
RETENTION_BUDGET_BYTES = 1024 ** 3


class PlacementPlanner:
    """A one-time CPU subprocess; service never imports NumPy for planning."""

    def __init__(self, max_model_len, alignment, limit=CHECKPOINT_LIMIT,
                 strategy=None, interval=None):
        self.alignment = alignment
        self.limit = limit
        self.counts = [0.0] * (max_model_len // alignment + 1)
        self.observations = 0
        self.positions = None
        self.process = None
        self.started = False
        self.closed = False
        self.candidates = set()
        self.strategy = strategy or os.environ.get(
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_STRATEGY", "hist_exp_decay")
        if self.strategy not in ("hist_exp_decay", "fixed_interval"):
            raise ValueError("sparsePC strategy must be hist_exp_decay or fixed_interval")
        interval = interval if interval is not None else int(os.environ.get(
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_CHECKPOINT_INTERVAL", "256"))
        if interval <= 0:
            raise ValueError("sparsePC fixed interval must be positive")
        self.interval = ceil(interval / alignment) * alignment

    def observe_endpoint(self, position):
        if not self.started and 0 < position < len(self.counts) * self.alignment:
            self.candidates.add(position)

    def observe(self, hit_length):
        if self.closed or self.started or hit_length <= 0 or self.strategy == "fixed_interval":
            return
        self.counts[min(hit_length // self.alignment, len(self.counts) - 1)] += 1
        self.observations += 1
        if self.observations < WARMUP_HITS:
            return
        self.started = True
        env = os.environ.copy()
        env.update(OSCAR_ENABLED="0", OSCAR_SPARSEPC_ENABLED="0",
                   VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED="0")
        payload = json.dumps(dict(counts=self.counts, alignment=self.alignment,
                                  limit=self.limit, candidates=sorted(self.candidates))).encode()
        try:
            # File-backed input avoids a pipe-capacity wait on the scheduler
            # while the fresh CPU interpreter imports NumPy.
            with tempfile.TemporaryFile() as input_file:
                input_file.write(payload)
                input_file.seek(0)
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "oscar_ascend.integration.sparsepc_placement"],
                    stdin=input_file, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, env=env)
        except OSError as exc:
            self.close()
            raise RuntimeError("sparsePC CPU placement process could not start") from exc

    def poll(self):
        if self.process is None or self.process.poll() is None:
            return
        process, self.process = self.process, None
        output, errors = process.communicate()
        if process.returncode:
            raise RuntimeError("sparsePC CPU placement failed: " + errors.decode(errors="replace")[-2000:])
        positions = json.loads(output)
        if (not isinstance(positions, list) or len(positions) > self.limit
                or positions != sorted(set(positions))
                or any(type(p) is not int or p <= 0 or p % self.alignment
                       or p >= len(self.counts) * self.alignment for p in positions)):
            raise RuntimeError("invalid sparsePC placement result")
        if any(position not in self.candidates for position in positions):
            raise RuntimeError("sparsePC placement selected an unobserved endpoint")
        self.positions = frozenset(positions)
        logger.info("SparsePC placement ready: %s (native checkpoints only)", positions)

    def allows(self, position):
        if self.strategy == "fixed_interval":
            return position % self.interval == 0
        self.poll()
        # Warmup preserves native/OSCAR retention exactly. Future publications
        # can acquire extra references only after the constrained solve finishes.
        return self.positions is not None and position in self.positions

    def close(self):
        self.closed = True
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                process.terminate()
            try:
                process.communicate(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()


@dataclass(frozen=True)
class SparseGeometry:
    alignment: int
    page_bytes: int
    mamba_managers: tuple
    full_managers: tuple


def _geometry(scheduler):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    config = scheduler.cache_config
    if not config.enable_prefix_caching or config.mamba_cache_mode != "align":
        raise ValueError("sparsePC requires prefix caching and native mamba_cache_mode=align")
    coordinator = scheduler.kv_cache_manager.coordinator
    full, states, sizes = [], [], []
    for manager in coordinator.single_type_managers:
        spec = manager.kv_cache_spec
        if isinstance(spec, MambaSpec):
            if spec.mamba_cache_mode != "align":
                raise ValueError("sparsePC requires align-mode recurrent groups")
            states.append(manager)
        elif isinstance(spec, FullAttentionSpec):
            if (getattr(spec, "metadata_block_view", False)
                    or spec.block_size != getattr(spec, "storage_block_size", spec.block_size)):
                raise ValueError("sparsePC requires physical FULL cache groups")
            full.append(manager)
        else:
            raise ValueError("sparsePC supports only hybrid FULL/GDN cache groups")
        if type(spec.block_size) is not int or spec.block_size <= 0:
            raise ValueError("sparsePC requires positive native block sizes")
        sizes.append(spec.block_size)
    if not full or not states:
        raise ValueError("sparsePC requires both FULL and GDN cache groups")
    alignment = lcm(*sizes)
    if scheduler.block_size != alignment or coordinator.lcm_block_size != alignment:
        raise ValueError("sparsePC native scheduler/cache geometry mismatch")
    cache = coordinator.kv_cache_config
    # A native pool id addresses a slice of every allocated tensor. Charging
    # that whole slice is conservative even when groups share allocations.
    total_bytes = sum(tensor.size for tensor in cache.kv_cache_tensors)
    if cache.num_blocks <= 0 or total_bytes <= 0:
        raise ValueError("sparsePC cannot establish physical native-page budget")
    return SparseGeometry(alignment, ceil(total_bytes / cache.num_blocks),
                          tuple(states), tuple(full))


class SparseCheckpointRetention:
    """One optional reference per unique physical page, shared by owners."""

    def __init__(self, coordinator, geometry, planner, budget_bytes=RETENTION_BUDGET_BYTES):
        self.coordinator = coordinator
        self.geometry = geometry
        self.planner = planner
        self.max_pages = budget_bytes // geometry.page_bytes
        self.pages = OrderedDict()  # block id -> (block, request owners)
        self.requests = {}  # request id -> {position: tuple(block ids)}
        self.closed = False
        self.retained_hit_count = 0
        self.positive_lookup_count = 0

    @property
    def retained_bytes(self):
        return len(self.pages) * self.geometry.page_bytes

    def observe_hit(self, hit_length, hit_blocks=None):
        """Report lookup evidence, not admission or incremental benefit.

        Inspect one returned endpoint per GDN group, never request histories.
        """
        if self.closed:
            return
        self.planner.observe(hit_length)
        if hit_length <= 0:
            return
        self.positive_lookup_count += 1
        if hit_blocks is None or hit_length % self.geometry.alignment:
            return
        for manager in self.geometry.mamba_managers:
            gid = manager.kv_cache_group_id
            index = hit_length // manager.block_size - 1
            if gid >= len(hit_blocks) or index < 0 or index >= len(hit_blocks[gid]):
                return
            block = hit_blocks[gid][index]
            retained = self.pages.get(block.block_id)
            if (block.is_null or block.block_hash is None or block.ref_cnt <= 0
                    or retained is None or retained[0] is not block):
                return
        if not self.geometry.mamba_managers:
            return
        self.retained_hit_count += 1
        count = self.retained_hit_count
        if count <= 10 or count % 100 == 0:
            print(f"[sparsepc] SPARSEPC_HIT checkpoint_tokens={hit_length} "
                  f"retained_gdn_groups={len(self.geometry.mamba_managers)} "
                  f"retained_hits={count} positive_native_lookups={self.positive_lookup_count} "
                  f"retained_pages={len(self.pages)} retained_bytes={self.retained_bytes} "
                  "evidence=native_lookup_with_sparse_retention", flush=True)

    def _published_block(self, manager, request, position):
        from vllm.v1.core.kv_cache_utils import (
            BlockHashListWithBlockSize, make_block_hash_with_group_id)

        index = position // manager.block_size - 1
        blocks = manager.req_to_blocks.get(request.request_id, ())
        if index < 0 or index >= len(blocks):
            return None
        block = blocks[index]
        if block.is_null or block.ref_cnt <= 0:
            return None
        hashes = request.block_hashes
        if manager.block_size != self.coordinator.hash_block_size:
            hashes = BlockHashListWithBlockSize(hashes, self.coordinator.hash_block_size,
                                              manager.block_size)
        if index >= len(hashes):
            return None
        expected = make_block_hash_with_group_id(hashes[index], manager.kv_cache_group_id)
        return block if block.block_hash == expected else None

    def observe(self, request, num_computed_tokens):
        # Inspect a hash-published prefill endpoint. Native cache_blocks can
        # publish before forward executes; native same-step admission and
        # execution ordering, not this reference, establish state readiness.
        if (self.closed or num_computed_tokens <= 0
                or num_computed_tokens > request.num_prompt_tokens
                or num_computed_tokens % self.geometry.alignment
                or getattr(request, "has_encoder_inputs", False)):
            return
        owned = self.requests.get(request.request_id, {})
        if num_computed_tokens in owned or len(owned) >= CHECKPOINT_LIMIT:
            return
        # Full pages remain owned by native requests. Validate the matching
        # endpoint; native lookup alone applies EAGLE lookahead later. Requiring
        # a not-yet-computed lookahead page here would suppress every capture.
        for manager in self.geometry.full_managers:
            if self._published_block(manager, request, num_computed_tokens) is None:
                return
        blocks = []
        for manager in self.geometry.mamba_managers:
            block = self._published_block(manager, request, num_computed_tokens)
            if block is None:
                return
            blocks.append(block)
        self.planner.observe_endpoint(num_computed_tokens)
        if not self.planner.allows(num_computed_tokens):
            return
        unique = {block.block_id: block for block in blocks}
        new = [block for key, block in unique.items() if key not in self.pages]
        if len(self.pages) + len(new) > self.max_pages:
            return  # Optional retention never allocates or exceeds its budget.
        self.coordinator.block_pool.touch(new)
        for key, block in unique.items():
            if key not in self.pages:
                self.pages[key] = (block, set())
            self.pages[key][1].add(request.request_id)
        self.requests.setdefault(request.request_id, {})[num_computed_tokens] = tuple(unique)

    def release(self, request_id):
        owned = self.requests.pop(request_id, {})
        to_free = []
        for key in {key for group in owned.values() for key in group}:
            page = self.pages.get(key)
            if page is None:
                continue
            block, owners = page
            owners.discard(request_id)
            if not owners:
                del self.pages[key]
                to_free.append(block)
        if to_free:
            self.coordinator.block_pool.free_blocks(to_free)

    def release_for_pressure(self, required):
        pool = self.coordinator.block_pool
        if required <= pool.get_num_free_blocks() or not self.pages:
            return False
        # Drop all optional owners before native admission/preemption. Native
        # and legacy OSCAR references remain owned and are not decremented.
        self.release_all()
        return True

    def release_all(self):
        blocks = [block for block, owners in self.pages.values()]
        self.pages.clear()
        self.requests.clear()
        if blocks:
            self.coordinator.block_pool.free_blocks(blocks)

    def close(self):
        self.closed = True
        self.release_all()
        self.planner.close()


def install_sparsepc(scheduler):
    global _cleanup_registered
    if (os.environ.get("OSCAR_SPARSEPC_ENABLED") != "1"
            or os.environ.get("OSCAR_ENABLED") == "1"):
        return None
    coordinator = scheduler.kv_cache_manager.coordinator
    existing = getattr(coordinator, "_oscar_sparsepc_retention", None)
    if existing is not None and not existing.closed:
        return existing
    geometry = _geometry(scheduler)
    planner = PlacementPlanner(coordinator.max_model_len, geometry.alignment)
    retention = SparseCheckpointRetention(coordinator, geometry, planner)
    coordinator._oscar_sparsepc_retention = retention
    _retentions.add(retention)
    if not _cleanup_registered:
        atexit.register(close_sparsepc_all)
        _cleanup_registered = True
    logger.info("SparsePC enabled: native align retention, joint=%d, limit=%d, budget=%d bytes/rank",
                geometry.alignment, CHECKPOINT_LIMIT, RETENTION_BUDGET_BYTES)
    return retention


def close_sparsepc_all():
    for retention in tuple(_retentions):
        retention.close()
    _retentions.clear()
