"""Physical OSCAR/GDN byte descriptors for external cache transport.

Archive #37-49: exact snapshots travel with compressed pages; describing bytes
does not publish a committed prefix or transfer native page ownership.
Archive #127/#128: native physical pages differ from metadata128 blocks, and
native GDN state is SoA. Never copy ``physical_id * page_size`` blindly.
Archive #157/#163/#174: no numerical, MTP, guard or prefill dispatch changes.
This module neither schedules transfers nor waits for device completion. The
connector must retain page leases and order copies against native execution.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .runtime_api import OscarReadinessError
from ..lifecycle import SnapshotLayout


def _integer(value, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise OscarReadinessError(f"{name} must be an integer >= {minimum}")
    return value


def _storage_bytes_after_pointer(owner) -> int:
    return owner.untyped_storage().nbytes() - owner.storage_offset() * owner.element_size()


@dataclass(frozen=True)
class TransferRange:
    """One contiguous range; offsets are relative to ``owner.data_ptr()``."""

    owner: Any = field(repr=False, compare=False)
    offset_bytes: int
    size_bytes: int
    component_name: str = ""
    physical_block: int = 0
    _owner_address: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _integer(self.offset_bytes, "range offset")
        _integer(self.size_bytes, "range size", minimum=1)
        _integer(self.physical_block, "physical block")
        if self.offset_bytes + self.size_bytes > _storage_bytes_after_pointer(self.owner):
            raise OscarReadinessError("offload byte range exceeds its storage owner")
        object.__setattr__(self, "_owner_address", self.owner.data_ptr())

    @property
    def address(self) -> int:
        if self.owner.data_ptr() != self._owner_address:
            raise OscarReadinessError("offload storage address changed after registration")
        return self._owner_address + self.offset_bytes

    def byte_view(self):
        """Zero-copy typed view, useful for CPU transport contract tests.

        Production transports may use ``address`` and ``size_bytes`` directly;
        this helper does not gather, clone, dequantize or synchronize data.
        """
        import torch

        self.address  # Verify the fixed allocation before exposing a view.
        raw = self.owner.view(torch.uint8)
        offset = self.owner.storage_offset() * self.owner.element_size() + self.offset_bytes
        return raw.as_strided((self.size_bytes,), (1,), offset)


@dataclass(frozen=True)
class CacheComponent:
    name: str
    owner: Any = field(repr=False, compare=False)
    base_offset_bytes: int
    block_stride_bytes: int
    block_bytes: int
    num_blocks: int
    _owner_address: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.name:
            raise OscarReadinessError("offload component must have a name")
        _integer(self.base_offset_bytes, "component offset")
        _integer(self.block_stride_bytes, "component stride", minimum=1)
        _integer(self.block_bytes, "component size", minimum=1)
        _integer(self.num_blocks, "physical block count", minimum=1)
        if self.block_bytes > self.block_stride_bytes:
            raise OscarReadinessError("offload component blocks overlap")
        end = self.base_offset_bytes + (self.num_blocks - 1) * self.block_stride_bytes + self.block_bytes
        if end > _storage_bytes_after_pointer(self.owner):
            raise OscarReadinessError("offload component exceeds its storage owner")
        object.__setattr__(self, "_owner_address", self.owner.data_ptr())

    def range(self, physical_block: int) -> TransferRange:
        _integer(physical_block, "physical block")
        if physical_block >= self.num_blocks:
            raise OscarReadinessError("offload physical block is outside its cache pool")
        if self.owner.data_ptr() != self._owner_address:
            raise OscarReadinessError("offload storage address changed after registration")
        return TransferRange(self.owner,
                             self.base_offset_bytes + physical_block * self.block_stride_bytes,
                             self.block_bytes, self.name, physical_block)


@dataclass(frozen=True)
class CacheLayerDescriptor:
    layer_name: str
    kind: str
    num_blocks: int
    components: tuple[CacheComponent, ...]
    _identity_fields: tuple = field(repr=False)

    def __post_init__(self):
        _integer(self.num_blocks, "physical block count", minimum=1)
        if not self.layer_name or self.kind not in ("oscar_full", "gdn") or not self.components:
            raise OscarReadinessError("invalid offload layer descriptor")
        if any(c.num_blocks != self.num_blocks for c in self.components):
            raise OscarReadinessError("offload components disagree on physical block count")
        if len({c.name for c in self.components}) != len(self.components):
            raise OscarReadinessError("offload component names must be unique")

    @property
    def identity(self) -> dict:
        """JSON-compatible payload ABI; excludes addresses and pool capacity.

        Model/weights, rotation artifact, TP rank and native hash identities
        are supplied by the connector's outer namespace, not inferred here.
        """
        return {"payload_version": 1, "layer_name": self.layer_name, "kind": self.kind,
                **dict(self._identity_fields),
                "components": [{"name": c.name, "block_bytes": c.block_bytes}
                               for c in self.components]}

    @property
    def bytes_per_block(self) -> int:
        return sum(c.block_bytes for c in self.components)

    def ranges(self, block_ids: Sequence[int]) -> tuple[TransferRange, ...]:
        """Block-major order, then component order; no tensor data is read."""
        if not isinstance(block_ids, Sequence) or isinstance(block_ids, (str, bytes)):
            raise OscarReadinessError("offload block ids must be a host sequence")
        return tuple(component.range(block) for block in block_ids for component in self.components)

    def validate_block_mapping(self, destination: CacheLayerDescriptor,
                               source_ids: Sequence[int], destination_ids: Sequence[int]) -> None:
        if self.identity != destination.identity:
            raise OscarReadinessError("offload source and destination payload identities differ")
        source = self.ranges(source_ids)
        target = destination.ranges(destination_ids)
        if len(source) != len(target):
            raise OscarReadinessError("offload source and destination block counts differ")
        if len(set(destination_ids)) != len(destination_ids):
            raise OscarReadinessError("offload destination blocks must be unique")


def _describe_full(name, state, exposed) -> CacheLayerDescriptor:
    import torch

    if not isinstance(state.snapshots, SnapshotLayout):
        raise OscarReadinessError("offload requires physical-page snapshots; request windows are unsupported")
    formats = {"canonical_v1": 2, "striped_v1": 2,
               "striped_fp32_v2": 4, "striped_rotated_fp32_v3": 4}
    if state.cache_format not in formats:
        raise OscarReadinessError("unknown OSCAR offload cache format")
    spec, layout = state.spec, state.snapshots.page
    if (getattr(spec, "metadata_block_view", False) or getattr(spec, "request_window_storage", False)
            or spec.block_size != layout.block_size or spec.layout != layout):
        raise OscarReadinessError("offload requires the physical OSCAR cache spec")
    if layout.slot_layout.metadata_bytes != formats[state.cache_format]:
        raise OscarReadinessError("offload codec format and metadata width disagree")
    raw, count = state.raw, state.num_blocks
    _integer(count, "physical block count", minimum=1)
    if (not torch.is_tensor(raw) or raw.dtype not in (torch.uint8, torch.int8)
            or raw.ndim != 1 or raw.stride() != (1,)
            or raw.numel() != count * layout.page_size_bytes):
        raise OscarReadinessError("offload FULL raw owner does not match its physical pool")
    if (not torch.is_tensor(exposed) or exposed.data_ptr() != state.packed.data_ptr()
            or exposed.shape != state.packed.shape or exposed.stride() != state.packed.stride()
            or exposed.dtype != state.packed.dtype):
        raise OscarReadinessError("offload FULL cache differs from its runtime binding")
    slot = layout.slot_layout
    if (exposed.dtype != torch.uint8
            or exposed.data_ptr() != raw.data_ptr() + count * layout.conv_bytes
            or tuple(exposed.shape) != (count, layout.block_size, slot.num_kv_heads, slot.slot_bytes)
            or exposed.stride() != (layout.ssm_bytes, slot.token_bytes, slot.slot_bytes, 1)):
        raise OscarReadinessError("offload FULL packed view does not address its physical owner")
    expected = state.snapshots.views(raw, count)
    for actual, view in zip((state.window_key, state.window_value, state.window_tags), expected):
        if (not torch.is_tensor(actual) or actual.data_ptr() != view.data_ptr()
                or actual.shape != view.shape or actual.stride() != view.stride()
                or actual.dtype != view.dtype):
            raise OscarReadinessError("offload exact snapshot differs from its runtime binding")
    components = (
        CacheComponent("packed", raw, count * layout.conv_bytes, layout.ssm_bytes,
                       layout.payload_bytes, count),
        CacheComponent("snapshot", raw, state.snapshots.base(count), layout.native_padding_bytes,
                       state.snapshots.required_bytes, count))
    identity = (("cache_format", state.cache_format), ("block_tokens", layout.block_size),
                ("head_size", slot.head_size), ("head_size_v", slot.head_size_v),
                ("num_kv_heads", slot.num_kv_heads), ("metadata_bytes", slot.metadata_bytes),
                ("sink_tokens", state.snapshots.sink_tokens),
                ("recent_tokens", state.snapshots.recent_tokens),
                ("speculative_tokens", state.snapshots.speculative_tokens))
    return CacheLayerDescriptor(name, "oscar_full", count, components, identity)


def _describe_gdn(name, values) -> CacheLayerDescriptor:
    import torch

    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise OscarReadinessError(f"offload layer {name} is neither OSCAR FULL nor native conv/SSM")
    components, identity = [], []
    count = None
    for component_name, tensor in zip(("conv", "ssm"), values):
        if not torch.is_tensor(tensor) or tensor.ndim < 2 or any(dim <= 0 for dim in tensor.shape):
            raise OscarReadinessError("offload GDN requires nonempty native block tensors")
        # A block is contiguous internally. Its outer stride may include native
        # padding, which is omitted from the transferred payload.
        inner = 1
        for size, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:])):
            if size != 1 and stride != inner:
                raise OscarReadinessError("offload GDN state is not contiguous within each block")
            inner *= size
        if count is not None and tensor.shape[0] != count:
            raise OscarReadinessError("offload GDN conv and SSM block counts differ")
        count = tensor.shape[0]
        item_bytes = tensor.element_size()
        components.append(CacheComponent(component_name, tensor, 0,
                                         tensor.stride(0) * item_bytes, inner * item_bytes, count))
        identity.append((component_name, {"shape": list(tensor.shape[1:]), "dtype": str(tensor.dtype)}))
    if values[0].device != values[1].device:
        raise OscarReadinessError("offload GDN conv and SSM must share a device")
    return CacheLayerDescriptor(name, "gdn", count, tuple(components), tuple(identity))


def describe_runtime_caches(provider, kv_caches: Mapping) -> tuple[CacheLayerDescriptor, ...]:
    """Describe all registered caches without allocating or copying payloads.

    Layer order is deterministic. Group membership, native committed lengths,
    source/destination page leases and event completion belong to the caller.
    """
    if getattr(provider, "request_windows_enabled", False):
        raise OscarReadinessError("offload does not support request-window sidecars")
    if not isinstance(kv_caches, Mapping) or not kv_caches:
        raise OscarReadinessError("offload requires the native layer cache mapping")
    if any(not isinstance(name, str) or not name for name in kv_caches):
        raise OscarReadinessError("offload layer names must be nonempty strings")
    if not provider.layers or not set(provider.layers).issubset(kv_caches):
        raise OscarReadinessError("offload registration omits OSCAR FULL layers")
    return tuple(_describe_full(name, provider.layers[name], kv_caches[name])
                 if name in provider.layers else _describe_gdn(name, kv_caches[name])
                 for name in sorted(kv_caches))


def registered_regions(descriptors, alignment: int = 2 * 1024 * 1024) -> tuple[tuple[int, int], ...]:
    """Return aligned registration spans covering only used storage owners.

    Native aligned allocation returns an interior view of a larger allocation.
    Registering the backing allocation's unaligned base is invalid for Memcache;
    aligning an address below that allocation is an out-of-bounds registration.
    Registration can cover gaps between components, but transfer ranges still
    copy only packed, snapshot and native GDN bytes, never those gaps.
    """
    _integer(alignment, "registration alignment", minimum=1)
    if alignment & (alignment - 1):
        raise OscarReadinessError("registration alignment must be a power of two")
    values = descriptors.values() if isinstance(descriptors, Mapping) else descriptors
    regions = {}
    devices = set()
    for descriptor in values:
        for component in descriptor.components:
            first, last = component.range(0), component.range(component.num_blocks - 1)
            start, end = first.address, last.address + last.size_bytes
            storage = component.owner.untyped_storage()
            base, storage_end = storage.data_ptr(), storage.data_ptr() + storage.nbytes()
            device = str(component.owner.device)
            devices.add(device)
            if start < base or end > storage_end:
                raise OscarReadinessError("offload registration exceeds its backing allocation")
            key = (device, base)
            if key in regions:
                old_start, old_end, old_storage_end = regions[key]
                if old_storage_end != storage_end:
                    raise OscarReadinessError("offload aliases disagree on backing allocation size")
                start, end = min(start, old_start), max(end, old_end)
            regions[key] = (start, end, storage_end)
    if len(devices) > 1:
        raise OscarReadinessError("offload registration must belong to one worker device")
    result = []
    for (_, base), (start, end, storage_end) in sorted(regions.items()):
        aligned_start = start // alignment * alignment
        if aligned_start < base or end > storage_end:
            raise OscarReadinessError("offload cache needs an aligned native allocation before registration")
        result.append((aligned_start, end - aligned_start))
    return tuple(result)
