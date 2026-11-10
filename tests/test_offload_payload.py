"""Archive #37-49/#127/#128/#157/#163/#174: byte-preserving offload contracts.

The fixtures use real physical-page and exact-window views. Transfers copy
opaque bytes on CPU, without pretending to establish NPU event/graph readiness.
"""
from dataclasses import replace
import json
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.offload_payload import (
    CacheComponent, TransferRange, describe_runtime_caches, registered_regions)
from oscar_ascend.integration.runtime_api import OscarReadinessError
from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout


def runtime_fixture(count=4, fill=13, offset=0, alignment=0):
    # Native TP4/MTP3 page geometry documented by the pinned native contracts.
    layout = HybridPageLayout(SlotLayout(256, 256, 1, 4), 30720, 393216, 768,
                              native_page_size_bytes=817152)
    snapshots = SnapshotLayout(layout, 64, 256, 3)
    backing = torch.full((count * layout.page_size_bytes + offset + alignment,), fill, dtype=torch.uint8)
    if alignment:
        offset += (-backing.data_ptr()) % alignment
    raw = backing[offset:offset + count * layout.page_size_bytes]
    packed = raw.as_strided((count, 2304, 1, 144), (393216, 144, 144, 1),
                            offset + count * 30720)
    wk, wv, tags = snapshots.views(raw, count)
    spec = NS(block_size=2304, layout=layout, metadata_block_view=False,
              request_window_storage=False)
    state = NS(raw=raw, packed=packed, snapshots=snapshots, spec=spec, num_blocks=count,
               window_key=wk, window_value=wv, window_tags=tags,
               cache_format="striped_rotated_fp32_v3")
    half = raw.view(torch.bfloat16)
    # Native GDN reshape is SoA: all conv pages followed by all SSM pages.
    conv = half.as_strided((count, 6, 2560), (15360, 2560, 1), offset // 2)
    ssm = half.as_strided((count, 12, 128, 128), (196608, 16384, 128, 1),
                          offset // 2 + count * 15360)
    provider = NS(layers={"full": state}, request_windows_enabled=False)
    caches = {"gdn": (conv, ssm), "full": packed}
    descriptors = {d.layer_name: d for d in describe_runtime_caches(provider, caches)}
    return provider, caches, descriptors, backing


def test_full_roundtrip_remaps_pool_capacity_and_keeps_unrelated_bytes():
    source, _, src, _ = runtime_fixture(4, offset=16)
    target, _, dst, backing = runtime_fixture(6, fill=211, offset=32)
    source_raw = source.layers["full"].raw
    target_raw = target.layers["full"].raw
    # Distinct raw bit patterns exercise all INT2 metadata and BF16/tag bytes,
    # including bit patterns that must never go through a float conversion.
    source_raw.copy_((torch.arange(source_raw.numel()) % 251).to(torch.uint8))
    src["full"].validate_block_mapping(dst["full"], [1, 3], [4, 2])
    assert src["full"].identity == dst["full"].identity
    json.dumps(src["full"].identity)
    before = backing.clone()
    original_addresses = [x.data_ptr() for x in (
        target_raw, target.layers["full"].packed, target.layers["full"].window_key,
        target.layers["full"].window_value, target.layers["full"].window_tags)]
    expected = before.clone()
    # Independent slice oracle: no page*padded_page shortcut; only the two
    # native regions belonging to FULL IDs 4 and 2 may change.
    for source_id, target_id in ((1, 4), (3, 2)):
        for source_start, destination_start, size in (
            (4 * 30720 + source_id * 393216, 6 * 30720 + target_id * 393216, 2304 * 144),
            (4 * (30720 + 393216) + source_id * 393216,
             6 * (30720 + 393216) + target_id * 393216, 323 * (1024 + 8))):
            expected[32 + destination_start:32 + destination_start + size].copy_(
                source_raw[source_start:source_start + size])
    for source_range, target_range in zip(src["full"].ranges([1, 3]), dst["full"].ranges([4, 2])):
        assert source_range.byte_view().data_ptr() == source_range.address
        target_range.byte_view().copy_(source_range.byte_view())
    assert torch.equal(backing, expected)
    assert original_addresses == [x.data_ptr() for x in (
        target_raw, target.layers["full"].packed, target.layers["full"].window_key,
        target.layers["full"].window_value, target.layers["full"].window_tags)]
    assert [r.component_name for r in src["full"].ranges([1, 3])] == [
        "packed", "snapshot", "packed", "snapshot"]
    assert src["full"].bytes_per_block == 2304 * 144 + 323 * 1032


def test_native_gdn_roundtrip_preserves_conv_ssm_and_skips_full_snapshot():
    source, _, src, _ = runtime_fixture(4, offset=16)
    target, _, dst, _ = runtime_fixture(5, fill=197, offset=32)
    source.layers["full"].raw.copy_(
        (torch.arange(source.layers["full"].raw.numel()) % 253).to(torch.uint8))
    target_raw = target.layers["full"].raw
    expected = target_raw.clone()
    expected[2 * 30720:3 * 30720] = source.layers["full"].raw[30720:2 * 30720]
    expected[5 * 30720 + 2 * 393216:5 * 30720 + 3 * 393216] = (
        source.layers["full"].raw[4 * 30720 + 393216:4 * 30720 + 2 * 393216])
    src["gdn"].validate_block_mapping(dst["gdn"], [1], [2])
    for read, write in zip(src["gdn"].ranges([1]), dst["gdn"].ranges([2])):
        write.byte_view().copy_(read.byte_view())
    assert torch.equal(target_raw, expected)
    assert src["gdn"].bytes_per_block == 30720 + 393216


def test_shared_allocation_uses_separate_full_and_gdn_native_ids():
    provider, _, desc, _ = runtime_fixture()
    # Native groups assign disjoint IDs in the shared owner. FULL ID 1 and
    # GDN ID 2 must remain disjoint despite aliasing the same raw allocation.
    full_ranges, gdn_ranges = desc["full"].ranges([1]), desc["gdn"].ranges([2])
    for full in full_ranges:
        for gdn in gdn_ranges:
            assert max(full.address, gdn.address) >= min(
                full.address + full.size_bytes, gdn.address + gdn.size_bytes)
    assert all(r.owner is provider.layers["full"].raw for r in full_ranges)


@pytest.mark.parametrize("ids", [[-1], [4], [True], [1.0], "1"])
def test_invalid_or_virtual_ids_fail_before_transfer(ids):
    _, _, desc, _ = runtime_fixture()
    with pytest.raises(OscarReadinessError):
        desc["full"].ranges(ids)


def test_mapping_rejects_mismatch_duplicate_destinations_and_wrong_count():
    _, _, src, _ = runtime_fixture()
    _, _, dst, _ = runtime_fixture(6)
    for read, write in (([1, 2], [3]), ([1, 2], [3, 3])):
        with pytest.raises(OscarReadinessError):
            src["full"].validate_block_mapping(dst["full"], read, write)
    incompatible = replace(dst["full"], _identity_fields=(("cache_format", "other"),))
    with pytest.raises(OscarReadinessError, match="identities differ"):
        src["full"].validate_block_mapping(incompatible, [1], [2])


@pytest.mark.parametrize("change", ["request", "virtual", "snapshot", "packed", "metadata"])
def test_runtime_binding_validation(change):
    provider, caches, _, _ = runtime_fixture()
    state = provider.layers["full"]
    if change == "request":
        provider.request_windows_enabled = True
    elif change == "virtual":
        state.spec.metadata_block_view = True
    elif change == "snapshot":
        state.window_tags = state.window_tags.clone()
    elif change == "packed":
        caches["full"] = caches["full"].clone()
    else:
        state.cache_format = "striped_v1"
    with pytest.raises(OscarReadinessError):
        describe_runtime_caches(provider, caches)


def test_unknown_cache_or_missing_full_layer_is_rejected():
    provider, caches, _, _ = runtime_fixture()
    with pytest.raises(OscarReadinessError, match="omits"):
        describe_runtime_caches(provider, {"gdn": caches["gdn"]})
    with pytest.raises(OscarReadinessError, match="neither"):
        describe_runtime_caches(provider, {**caches, "unknown": torch.zeros(4, 8)})


def test_packed_view_cannot_be_detached_from_runtime_raw_owner():
    provider, caches, _, _ = runtime_fixture()
    state = provider.layers["full"]
    state.packed = state.packed.clone()
    caches["full"] = state.packed
    with pytest.raises(OscarReadinessError, match="physical owner"):
        describe_runtime_caches(provider, caches)


def test_native_gdn_with_padded_block_stride_omits_padding():
    provider, caches, _, _ = runtime_fixture()
    padded = torch.arange(4 * 32, dtype=torch.float32).view(4, 32)
    conv = padded[:, :12].view(4, 3, 4)
    ssm = torch.arange(4 * 16, dtype=torch.float32).view(4, 2, 8)
    descriptors = {d.layer_name: d for d in describe_runtime_caches(
        provider, {**caches, "gdn": (conv, ssm)})}
    ranges = descriptors["gdn"].ranges([2])
    assert [r.size_bytes for r in ranges] == [48, 64]
    assert torch.equal(ranges[0].byte_view(), conv[2].view(torch.uint8).flatten())
    assert ranges[0].address == padded[2].data_ptr()


def test_noncontiguous_gdn_inner_dimensions_are_rejected():
    provider, caches, _, _ = runtime_fixture()
    conv, ssm = caches["gdn"]
    with pytest.raises(OscarReadinessError, match="contiguous"):
        describe_runtime_caches(provider, {**caches, "gdn": (conv.transpose(1, 2), ssm)})


def test_components_reject_overlap_and_storage_overrun():
    raw = torch.zeros(100, dtype=torch.uint8)
    for kwargs in ({"block_stride_bytes": 4, "block_bytes": 5, "num_blocks": 2},
                   {"block_stride_bytes": 10, "block_bytes": 10, "num_blocks": 11}):
        with pytest.raises(OscarReadinessError):
            CacheComponent("invalid", raw, 0, **kwargs)
    with pytest.raises(OscarReadinessError, match="exceeds"):
        TransferRange(raw, 99, 2)


def test_registration_uses_aligned_interior_view_and_deduplicates_shared_owner():
    alignment = 2 * 1024 * 1024
    provider, _, descriptors, backing = runtime_fixture(count=4, offset=16, alignment=alignment)
    raw = provider.layers["full"].raw
    regions = registered_regions(descriptors)
    assert len(regions) == 1
    address, size = regions[0]
    assert address % alignment == 0
    assert backing.data_ptr() <= address < raw.data_ptr()
    # The upper unused native-padding tail is not required for registration.
    last = descriptors["full"].components[1].range(3)
    assert address + size == last.address + last.size_bytes
    assert address + size <= backing.data_ptr() + backing.numel()
    for descriptor in descriptors.values():
        for block_range in descriptor.ranges(tuple(range(4))):
            assert address <= block_range.address
            assert block_range.address + block_range.size_bytes <= address + size


def test_registration_rejects_alignment_before_backing_storage():
    # Deliberately metadata-only fake owner: an unaligned backing allocation
    # cannot acquire permission to register bytes preceding that allocation.
    owner = NS(data_ptr=lambda: 1025, storage_offset=lambda: 0,
               element_size=lambda: 1, device="cpu",
               untyped_storage=lambda: NS(data_ptr=lambda: 1025, nbytes=lambda: 100))
    component = CacheComponent("conv", owner, 0, 16, 16, 4)
    with pytest.raises(OscarReadinessError, match="aligned native allocation"):
        registered_regions([NS(components=(component,))], alignment=1024)


@pytest.mark.parametrize("alignment", [0, -1, True, 3])
def test_registration_alignment_must_be_positive_power_of_two(alignment):
    with pytest.raises(OscarReadinessError):
        registered_regions([], alignment)
