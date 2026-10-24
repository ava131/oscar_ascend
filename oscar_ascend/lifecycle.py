"""Physical-page precise snapshots; archive #26/#37-49/#69.

Native block_pool.py/cache_full_blocks and FullAttentionManager cache only
complete immutable prefix pages. Native page IDs, rather than transient batch
rows, therefore own both INT2 data and the exact page-boundary snapshot.
No request lifecycle is inferred from a guessed materialized-length counter.
Archive #34/#36/#127-129: separate storage uses contiguous component slabs;
initializing tags must not traverse a sparse view over the entire KV arena.
"""
from dataclasses import dataclass

from .layout import HybridPageLayout


@dataclass(frozen=True)
class SnapshotLayout:
    page: HybridPageLayout
    sink_tokens: int
    recent_tokens: int
    speculative_tokens: int

    def __post_init__(self):
        for name in ("sink_tokens", "recent_tokens", "speculative_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.recent_tokens <= 0:
            raise ValueError("precise recent ring must contain at least one token")
        if self.sink_tokens > self.page.block_size:
            raise ValueError("sink must fit the first logical FULL page")
        if self.ring_tokens > self.page.block_size:
            raise ValueError("recent plus speculative retention must fit a FULL page")
        if self.rows > 2**31 - 1 or self.required_bytes > 2**63 - 1:
            raise ValueError("snapshot geometry exceeds the device integer ABI")
        if self.key_bytes % 32 or self.value_bytes % 32:
            raise ValueError("snapshot K/V regions must preserve 32-byte DMA alignment")

    @property
    def storage_mode(self):
        return ("padding" if self.required_bytes <= self.page.native_padding_bytes
                and self.page.native_padding_bytes % 32 == 0 else "separate")

    @property
    def page_stride_bytes(self):
        # Existing readers use aligned DataCopy for single K/V rows. Odd
        # token counts leave tags at an 8-byte boundary; round only storage,
        # never sink/recent geometry, to preserve the next page's DMA alignment.
        return (self.page.native_padding_bytes if self.storage_mode == "padding"
                else (self.required_bytes + 31) // 32 * 32)

    @property
    def extra_bytes_per_page(self):
        return self.page_stride_bytes if self.storage_mode == "separate" else 0

    def allocate_views(self, raw, num_blocks):
        """Select storage before allocation; errors never change the selection.

        The returned views retain their storage for the entire cache lifetime.
        Native physical IDs remain unchanged; readers/writers receive each
        component stride through their existing ABI.
        """
        import torch
        self.base(num_blocks)  # validate integer/overflow bounds before allocation
        if (raw.ndim != 1 or raw.stride() != (1,) or raw.element_size() != 1
                or raw.numel() != num_blocks * self.page.page_size_bytes):
            raise ValueError("snapshot owner must match the native byte allocation")
        if self.storage_mode == "separate":
            raw = torch.empty(num_blocks * self.page_stride_bytes,
                              dtype=torch.uint8, device=raw.device)
        return self.views(raw, num_blocks)

    @property
    def ring_tokens(self):
        # At most speculative_tokens rejected writes may advance the physical
        # high-water mark beyond the next committed context. Retain them in
        # addition to R so that rollback never destroys the committed window.
        return self.recent_tokens + self.speculative_tokens

    @property
    def rows(self):
        return self.sink_tokens + self.ring_tokens

    @property
    def key_bytes(self):
        slot = self.page.slot_layout
        return self.rows * slot.num_kv_heads * slot.head_size * 2

    @property
    def value_bytes(self):
        slot = self.page.slot_layout
        return self.rows * slot.num_kv_heads * slot.head_size_v * 2

    @property
    def required_bytes(self):
        return self.key_bytes + self.value_bytes + self.rows * 8

    def base(self, num_blocks):
        if type(num_blocks) is not int or num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if num_blocks * max(self.page.page_size_bytes, self.page_stride_bytes) > 2**63 - 1:
            raise ValueError("snapshot allocation exceeds int64 byte addressing")
        # Native GDN views are SoA: all conv pages, then all SSM pages,
        # then the unused native padding. Never use physical_page * P.
        return (num_blocks * (self.page.conv_bytes + self.page.ssm_bytes)
                if self.storage_mode == "padding" else 0)

    def interval(self, num_blocks, physical_page):
        self.page._check_page(num_blocks, physical_page)
        if self.storage_mode != "padding":
            raise ValueError("separate snapshots have three component intervals; use intervals()")
        start = self.base(num_blocks) + physical_page * self.page_stride_bytes
        return start, start + self.required_bytes

    def intervals(self, num_blocks, physical_page):
        """Exact K/V/tag byte ranges, excluding storage alignment padding."""
        self.page._check_page(num_blocks, physical_page)
        self.base(num_blocks)
        if self.storage_mode == "padding":
            first, _ = self.interval(num_blocks, physical_page)
            key = first
            value = key + self.key_bytes
            tag = value + self.value_bytes
        else:
            key = physical_page * self.key_bytes
            value = num_blocks * self.key_bytes + physical_page * self.value_bytes
            tag = num_blocks * (self.key_bytes + self.value_bytes) + physical_page * self.rows * 8
        return ((key, key + self.key_bytes), (value, value + self.value_bytes),
                (tag, tag + self.rows * 8))

    def row_for_position(self, position):
        """Debug/address algebra; production mapping is performed on device."""
        if position < 0:
            raise ValueError("negative logical token position")
        if position < self.sink_tokens:
            return position
        return self.sink_tokens + (position % self.page.block_size) % self.ring_tokens

    def views(self, raw, num_blocks):
        """Make zero-copy typed views of the deterministically selected storage."""
        import torch
        if raw.ndim != 1 or raw.stride() != (1,) or raw.element_size() != 1:
            raise ValueError("snapshot storage must be contiguous flat bytes")
        size = self.page.page_size_bytes if self.storage_mode == "padding" else self.page_stride_bytes
        if raw.numel() != num_blocks * size:
            raise ValueError("snapshot allocation does not match the native pool")
        slot = self.page.slot_layout
        if self.storage_mode == "separate":
            # One allocation, three contiguous slabs. The old per-page AoS
            # left tags separated by megabytes of K/V. NPU fill/copy on that
            # sparse view can require strided machinery over a large arena.
            # K/V page starts are aligned by the validated component sizes;
            # retain the budgeted end padding without exposing it as rows.
            k_end = num_blocks * self.key_bytes
            v_end = k_end + num_blocks * self.value_bytes
            t_end = v_end + num_blocks * self.rows * 8
            keys = raw[:k_end].view(torch.bfloat16).view(
                num_blocks, self.rows, slot.num_kv_heads, slot.head_size
            )
            values = raw[k_end:v_end].view(torch.bfloat16).view(
                num_blocks, self.rows, slot.num_kv_heads, slot.head_size_v
            )
            tags = raw[v_end:t_end].view(torch.int64).view(num_blocks, self.rows)
            return keys, values, tags
        padding = self.page_stride_bytes
        base = raw.storage_offset() + self.base(num_blocks)
        half = raw.view(torch.bfloat16)
        keys = half.as_strided(
            (num_blocks, self.rows, slot.num_kv_heads, slot.head_size),
            (padding // 2, slot.num_kv_heads * slot.head_size, slot.head_size, 1),
            base // 2)
        values = half.as_strided(
            (num_blocks, self.rows, slot.num_kv_heads, slot.head_size_v),
            (padding // 2, slot.num_kv_heads * slot.head_size_v, slot.head_size_v, 1),
            (base + self.key_bytes) // 2)
        tags = raw.view(torch.int64).as_strided(
            (num_blocks, self.rows), (padding // 8, 1),
            (base + self.key_bytes + self.value_bytes) // 8)
        return keys, values, tags


def causal_segments(context: int, query_position: int, sink: int, recent: int):
    """Host algebra for independent tests/diagnostics, never a serving route.

    The current chunk is exact BF16 as in PR _prefill_attention. Cached
    context alone splits into global sink/history/recent at each query.
    """
    if min(context, query_position, sink, recent) < 0 or context > query_position:
        raise ValueError("invalid causal context/query geometry")
    sink_end = min(sink, context)
    cut = min(context, max(sink, query_position + 1 - recent))
    return ((0, sink_end), (sink_end, cut), (cut, context),
            (context, query_position + 1))
