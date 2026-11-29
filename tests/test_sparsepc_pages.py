"""Exercise the reference vLLM allocator and Mamba/attention manager methods on CPU."""
import ast
from collections import defaultdict
from pathlib import Path
import sys
from types import SimpleNamespace as S

import pytest

from oscar_ascend.integration.sparsepc_pages import NativePages


CORE = Path(__file__).resolve().parents[1] / "references/vllm/vllm/v1/core"


def native_class(path, name, methods, ns, base="object"):
    source = ast.parse((CORE / path).read_text())
    cls = next(c for c in source.body if isinstance(c, ast.ClassDef) and c.name == name)
    cls.body = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in methods]
    cls.bases = [ast.Name(base, ast.Load())]
    future = ast.parse("from __future__ import annotations").body[0]
    tree = ast.fix_missing_locations(ast.Module([future, cls], []))
    exec(compile(tree, str(CORE / path), "exec"), ns)
    return ns[name]


class Pool:
    def __init__(self):
        self.blocks = [S(block_id=i, is_null=(i == 0), ref_cnt=0, block_hash=None) for i in range(12)]
        self.null_block = self.blocks[0]
        self.num_gpu_blocks = len(self.blocks)

    def get_num_free_blocks(self):
        return sum(b.ref_cnt == 0 for b in self.blocks[1:])

    def get_new_blocks(self, n):
        selected = [b for b in self.blocks[1:] if b.ref_cnt == 0][:n]
        assert len(selected) == n
        for b in selected:
            b.block_hash = None
        self.touch(selected)
        return selected

    def touch(self, blocks):
        for b in blocks:
            b.ref_cnt += 1

    def free_blocks(self, blocks, prepend=False):
        for b in blocks:
            b.ref_cnt -= 1
            assert b.is_null or b.ref_cnt >= 0

    def evict_blocks(self, block_ids):
        for i in block_ids:
            self.blocks[i].block_hash = None

    def reset_prefix_cache(self):
        return not any(b.ref_cnt for b in self.blocks[1:])

    def cache_full_blocks(self, *, blocks, num_cached_blocks, num_full_blocks, **kwargs):
        for b in blocks[num_cached_blocks:num_full_blocks]:
            if not b.is_null:
                assert b.block_hash is None
                b.block_hash = b.block_id


@pytest.fixture
def native(monkeypatch):
    class Full: block_size = 8
    class Mamba: block_size = 16
    ns = dict(cdiv=lambda a, b: -(-a // b), FullAttentionSpec=Full, MambaSpec=Mamba,
              TQFullAttentionSpec=type(None), MLAAttentionSpec=type(None), CrossAttentionManager=type(None))
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", S(FullAttentionSpec=Full, MambaSpec=Mamba))
    fp = "single_type_kv_cache_manager.py"
    methods = ("get_num_blocks_to_allocate", "allocate_new_computed_blocks", "allocate_new_blocks",
               "_get_num_evictable_blocks", "cache_blocks", "reachable_block_mask", "remove_skipped_blocks",
               "get_num_skipped_tokens", "free")
    full = native_class(fp, "SingleTypeKVCacheManager", methods, ns)()
    mamba = native_class(fp, "MambaManager", methods, ns, "SingleTypeKVCacheManager")()
    coord = native_class("kv_cache_coordinator.py", "KVCacheCoordinator",
                         ("get_num_blocks_to_allocate", "allocate_new_computed_blocks", "allocate_new_blocks",
                          "remove_skipped_blocks", "cache_blocks"), ns)()
    kv = native_class("kv_cache_manager.py", "KVCacheManager", ("allocate_slots",), ns)()
    pool = Pool()
    kv.coordinator = coord
    kv.block_pool = pool
    kv.enable_caching = True
    kv.max_model_len = 512
    kv.empty_kv_cache_blocks = S(blocks=([], []))
    kv.create_kv_cache_blocks = lambda blocks: S(blocks=blocks)
    kv.kv_cache_config = S(kv_cache_groups=[S(kv_cache_spec=Full()), S(kv_cache_spec=Mamba())])
    coord.pcp_world_size = coord.dcp_world_size = 1
    coord.single_type_managers = full, mamba
    coord.retention_interval = None
    for gid, mgr in enumerate(coord.single_type_managers):
        mgr.block_pool = pool
        mgr.req_to_blocks = defaultdict(list)
        mgr.num_cached_block = {}
        mgr._null_block = pool.null_block
        mgr.enable_caching = True
        mgr.kv_cache_group_id = gid
        mgr.kv_cache_spec = kv.kv_cache_config.kv_cache_groups[gid].kv_cache_spec
        mgr.block_size = mgr.kv_cache_spec.block_size
        mgr.new_block_ids = []
        mgr._max_admission_blocks_per_request = None
        mgr.scheduler_block_size = 16
        mgr.use_eagle = False
    mamba.mamba_cache_mode = "align"
    mamba.num_speculative_blocks = 0
    mamba._allocated_block_reqs = set()
    mamba.last_state_block_idx = {}
    mamba.cached_blocks_this_step = set()
    pages = NativePages(S(kv_cache_manager=kv))
    full.req_to_blocks["producer"] = pool.get_new_blocks(3)
    return pages


@pytest.mark.parametrize(("c", "count"), [(8, 1), (11, 5), (11, 22), (16, 1)])
def test_sparse_native_allocate_same_block_cross_block_and_completed_edge(native, c, count):
    kv = native.manager
    pages, stamps = native.capture("producer", c)
    shared = native.proposal(c, pages)
    assert len(shared.blocks[0]) == c // 8 and not shared.blocks[1]
    req = S(request_id="consumer", num_computed_tokens=0, num_prompt_tokens=128, num_tokens=128)
    result, held = native.allocate(kv.allocate_slots, req, count, (),
                                   {"num_new_computed_tokens": c, "new_computed_blocks": shared},
                                   c, pages, stamps)
    assert result is not None
    full, mamba = native.managers
    dest = full.req_to_blocks["consumer"]
    assert dest[:c // 8] == full.req_to_blocks["producer"][:c // 8]
    if c % 8:
        assert dest[c // 8].block_id not in pages[0]
        assert (dest[c // 8].block_hash is not None) == ((c + count) // 8 > c // 8)
    assert "consumer" in mamba._allocated_block_reqs
    # The source GDN state represents C. It cannot be advertised at the end
    # of its native page when that end lies beyond C.
    row_complete = c % 16 and c + count == (c // 16 + 1) * 16
    assert (mamba.req_to_blocks["consumer"][(c - 1)//16].block_hash is not None) == bool(row_complete)
    assert [b.block_id for b in held] == list(pages[0])
    native.pool.free_blocks(held)
    assert all(b.ref_cnt >= 1 for b in full.req_to_blocks["producer"])


def test_failed_admission_does_not_leak_pins_and_recycled_source_invalidates(native):
    pool, kv = native.pool, native.manager
    req = S(request_id="consumer", num_computed_tokens=0, num_prompt_tokens=128, num_tokens=128)
    pages, stamps = native.capture("producer", 9)
    initial = [b.ref_cnt for b in pool.blocks]
    result = native.allocate(kv.allocate_slots, req, 100, (), {}, 9, pages, stamps)
    assert result == (None, ())
    assert [b.ref_cnt for b in pool.blocks] == initial
    pool.free_blocks(native.managers[0].req_to_blocks["producer"])
    assert native.valid(stamps)
    pool.get_new_blocks(1)
    assert not native.valid(stamps)
    assert native.allocate(kv.allocate_slots, req, 1, (), {}, 9, pages, stamps) == (None, ())


def test_explicit_evict_or_successful_cache_reset_invalidates_even_without_reallocation(native):
    pages, stamps = native.capture("producer", 16)
    assert not native.pool.reset_prefix_cache() and native.valid(stamps)
    native.pool.evict_blocks({pages[0][-1]})
    assert not native.valid(stamps)
    _, stamps = native.capture("producer", 16)
    native.pool.free_blocks(native.managers[0].req_to_blocks["producer"])
    assert native.pool.reset_prefix_cache() and not native.valid(stamps)


def test_continuing_replay_never_hashes_state_19_as_32_and_publishes_exact_48(native):
    req = S(request_id="r", num_computed_tokens=0, num_prompt_tokens=64, num_tokens=64)
    kv = native.manager
    pages, stamps = native.capture("producer", 3)
    result, held = native.allocate(kv.allocate_slots, req, 16, (), {}, 3, pages, stamps)
    assert result is not None
    native.pool.free_blocks(held)
    # Release the producer's pages so that the test can continue into chunk 3.
    native.managers[0].free("producer")
    gdn = native.managers[1]
    state19 = gdn.req_to_blocks["r"][1]
    assert not state19.is_null and state19.block_hash is None
    req.num_computed_tokens = 19
    assert kv.allocate_slots(req, 16) is not None
    assert state19.block_hash is None and native._partial[1]["r"] == 35
    req.num_computed_tokens = 35
    assert kv.allocate_slots(req, 13) is not None
    state48 = gdn.req_to_blocks["r"][2]
    assert state48.block_hash is not None and state19.block_hash is None
    assert "r" not in native._partial[1]


def test_abort_or_preemption_clears_partial_state_on_native_free(native):
    req = S(request_id="r", num_computed_tokens=0, num_prompt_tokens=64, num_tokens=64)
    kv = native.manager
    pages, stamps = native.capture("producer", 3)
    result, held = native.allocate(kv.allocate_slots, req, 16, (), {}, 3, pages, stamps)
    assert result is not None and native._partial[1]["r"] == 19
    for mgr in native.managers:
        mgr.free("r")
    assert not native._partial[1]
    native.pool.free_blocks(held)


@pytest.mark.parametrize("quad", [True, False])
def test_dense_overlap_uses_native_full_group_hash_and_eagle(quad, native, monkeypatch):
    class Finder:
        @classmethod
        def find_longest_cache_hit(cls, **kwargs):
            assert kwargs["block_hashes"] == [1, 3, 5, 7]
            assert kwargs["kv_cache_group_ids"] == [0]
            assert kwargs["alignment_tokens"] == 8
            assert kwargs["drop_eagle_block"]
            return (list(range(3)),)

    coord = native.coordinator
    coord.hash_block_size = 4
    group = (native.groups[0].kv_cache_spec, [0], Finder)
    coord.attention_groups = [(*group, True) if quad else group]
    if not quad:
        coord.eagle_attn_group_indices = {0}
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_utils",
                        S(BlockHashListWithBlockSize=lambda hashes, old, new: hashes[new//old-1::new//old]))
    assert native.dense_overlap(S(block_hashes=list(range(8))), 32) == 24


def test_native_mtp_ownership_includes_the_partial_physical_page(native):
    pages, _ = native.capture("producer", 11)
    pool = native.pool
    hit = {0: [pool.blocks[i] for i in pages[0]]}
    assert native.matches_native_owners(11, pages, hit)
    # Identical token hashes can resolve to another physical producer; the
    # partial edge copied for MTP must be the validated finder owner as well.
    assert not native.matches_native_owners(11, pages, {0: [hit[0][0], pool.blocks[5]]})
    assert not native.matches_native_owners(11, pages, {0: hit[0][:1]})
    exact, _ = native.capture("producer", 8)
    assert native.matches_native_owners(8, exact, hit)
