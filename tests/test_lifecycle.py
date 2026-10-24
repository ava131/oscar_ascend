"""Archive #26/#37-49: native full-page prefix and bounded MTP rollback.

These tests establish byte/lifetime algebra on CPU, not device operator
completion. Native FullAttentionManager.cache_blocks caches floor(L/B) pages;
MTP reuses physical slots past the accepted boundary on its next forward.
"""
import pytest
import torch

from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout, causal_segments


@pytest.fixture
def snapshot():
    return SnapshotLayout(HybridPageLayout(SlotLayout(256), 15360, 393216, 768,
                                          native_page_size_bytes=801792), 64, 256, 3)


def test_target_snapshots_use_only_native_padding(snapshot):
    blocks = 7
    assert snapshot.required_bytes == 333336
    assert snapshot.page.block_size == 2304
    assert snapshot.required_bytes < 393216
    for page in range(blocks):
        begin, end = snapshot.interval(blocks, page)
        assert begin >= blocks * (15360 + 393216)
        assert end <= blocks * 801792
        for gdn_page in range(blocks):
            for left, right in (snapshot.page.conv_interval(blocks, gdn_page),
                                snapshot.page.ssm_interval(blocks, gdn_page)):
                assert end <= left or begin >= right


def test_views_alias_original_storage_and_preserve_every_gdn_byte(snapshot):
    blocks = 3
    raw = torch.full((blocks * 801792,), 91, dtype=torch.uint8)
    keys, values, tags = snapshot.views(raw, blocks)
    before = raw[:blocks * (15360 + 393216)].clone()
    keys.fill_(1)
    values.fill_(2)
    tags.fill_(-1)
    assert keys.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    assert values.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    assert tags.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    torch.testing.assert_close(raw[:before.numel()], before, rtol=0, atol=0)
    assert keys.stride(0) * keys.element_size() == 393216
    assert tags.stride(0) * tags.element_size() == 393216
    assert torch.all(keys == 1) and torch.all(values == 2) and torch.all(tags == -1)


def _publish_raw(page_values, tags, positions, *, block_size, sink, ring):
    # Independent scalar simulation of the physical ABI. CPU only; there is
    # no production import of this test. Epoch/value is included in test data.
    for logical, value in positions:
        page, offset = divmod(logical, block_size)
        if logical < sink:
            page_values[page, logical] = value
            tags[page, logical] = offset
        row = sink + offset % ring
        page_values[page, row] = value
        tags[page, row] = offset


@pytest.mark.parametrize("context", [64, 255, 256, 319, 320, 321, 2302, 2304, 2305, 4608, 10000])
@pytest.mark.parametrize("accepted", [0, 1, 2, 3])
def test_all_mtp_acceptance_lengths_preserve_committed_exact_window(snapshot, context, accepted):
    # Verify writes one known token plus three proposals; even if none of
    # the proposals is accepted, rejected writes can be at most three ahead.
    block_size = snapshot.page.block_size
    pages = (context + 7 + block_size - 1) // block_size
    values = torch.full((pages, snapshot.rows), -1, dtype=torch.int64)
    tags = torch.full_like(values, -1)
    _publish_raw(values, tags, ((p, p + 100000) for p in range(context + 4)),
                 block_size=block_size, sink=64, ring=259)
    next_context = context + 1 + accepted
    for p in list(range(min(64, next_context))) + list(range(max(64, next_context - 256), next_context)):
        page, offset = divmod(p, block_size)
        row = snapshot.row_for_position(p)
        assert tags[page, row] == offset
        assert values[page, row] == p + 100000


def test_every_cached_prefix_boundary_retains_exact_tail_after_long_prefill(snapshot):
    # Native prefix caching retains any complete block boundary, including
    # boundaries far behind the request's current recent window.
    count = 2304 * 6 + 333
    values = torch.full((7, snapshot.rows), -1, dtype=torch.int64)
    tags = torch.full_like(values, -1)
    _publish_raw(values, tags, ((p, p) for p in range(count)),
                 block_size=2304, sink=64, ring=259)
    for boundary in range(2304, count, 2304):
        for p in list(range(64)) + list(range(boundary - 256, boundary)):
            page, offset = divmod(p, 2304)
            row = snapshot.row_for_position(p)
            assert tags[page, row] == offset and values[page, row] == p


def test_recycled_page_does_not_need_a_batch_row_owner(snapshot):
    values = torch.full((1, snapshot.rows), -1, dtype=torch.int64)
    tags = torch.full_like(values, -1)
    _publish_raw(values, tags, ((p, p) for p in range(2304)),
                 block_size=2304, sink=64, ring=259)
    # Allocator frees the whole page; a new request first recomputes its own
    # context before it can read it. Old extra rows are outside its seq_len.
    _publish_raw(values, tags, ((p, p + 90000) for p in range(400)),
                 block_size=2304, sink=64, ring=259)
    for p in list(range(64)) + list(range(144, 400)):
        assert values[0, snapshot.row_for_position(p)] == p + 90000


@pytest.mark.parametrize("length", [1, 63, 64, 65, 319, 320, 321, 16384, 32768, 50000, 262144])
def test_causal_partition_has_no_duplicates_or_missing_positions(length):
    context = length - 1
    segments = causal_segments(context, length - 1, 64, 256)
    assert segments[0][0] == 0 and segments[-1][1] == length
    assert all(left <= right for left, right in segments)
    assert all(segments[i][1] == segments[i + 1][0] for i in range(3))
    assert segments[2][1] - segments[2][0] <= 256
    assert sum(right - left for left, right in segments) == length


def test_snapshot_capacity_mismatch_is_not_an_int2_window_substitution():
    page = HybridPageLayout(SlotLayout(256), 15360, 393216, 768)
    snapshot = SnapshotLayout(page, 64, 256, 3)
    assert snapshot.storage_mode == "separate"
    assert snapshot.extra_bytes_per_page == (snapshot.required_bytes+31)//32*32


def test_current_chunk_is_uncompressed_without_recovering_history():
    assert causal_segments(50000, 50003, 64, 256) == (
        (0, 64), (64, 49748), (49748, 50000), (50000, 50004))


@pytest.mark.parametrize("sink,recent", [(1024,2048),(63,257),(0,1),(0,2049),(2304,2301)])
def test_flexible_snapshot_storage_isolation_and_stable_addresses(sink, recent):
    page = HybridPageLayout(SlotLayout(256, metadata_bytes=4), 15360, 393216, 768,
                            native_page_size_bytes=801792)
    layout = SnapshotLayout(page, sink, recent, 3)
    raw = torch.full((page.page_size_bytes*2,), 91, dtype=torch.uint8)
    before = raw.clone()
    k,v,t = layout.allocate_views(raw,2)
    addresses = [x.data_ptr() for x in (k,v,t)]
    for value in (1,2,3):
        k.fill_(value);v.fill_(value+1);t.fill_(value)
        assert [x.data_ptr() for x in (k,v,t)] == addresses
    assert t.stride(0)*8 == (layout.rows*8 if layout.storage_mode == "separate" else layout.page_stride_bytes)
    assert all(tensor[page].data_ptr()%32==0 for tensor in (k,v) for page in range(2))
    if layout.storage_mode == "separate":
        assert torch.equal(raw,before)
        assert k.untyped_storage().data_ptr() != raw.data_ptr()
    else:
        assert torch.equal(raw[:2*(15360+393216)],before[:2*(15360+393216)])


@pytest.mark.parametrize("sink,recent", [(1,16), (64,256), (512,512)])
def test_snapshot_components_keep_legacy_row_major_multihead_abi(sink,recent):
    page = HybridPageLayout(SlotLayout(256, num_kv_heads=2, metadata_bytes=4),
                            15360, 393216, 768, native_page_size_bytes=801792)
    layout = SnapshotLayout(page, sink, recent, 3)
    raw = torch.empty(page.page_size_bytes * 2, dtype=torch.uint8)
    keys, values, _ = layout.allocate_views(raw, 2)
    for tensor in (keys, values):
        assert tensor.shape == (2, layout.rows, 2, 256)
        assert tensor.stride(1) == 2 * 256
        assert tensor.stride(2) == 256
        expected_page_stride = (2 * layout.rows * 256 if layout.storage_mode == "separate"
                                else layout.page_stride_bytes // 2)
        assert tensor.stride(0) == expected_page_stride
        tensor[1,0,1,0] = 7
        offset = tensor.storage_offset() + expected_page_stride + 256
        assert tensor.as_strided((1,), (1,), offset).item() == 7


@pytest.mark.parametrize("sink,recent,spec", [(True,1,3),(1,False,3),(1,0,3),
    (-1,1,3),(1,-1,3),(1,1,True),(1.0,1,3),(1,1.0,3),(2305,1,3),(1,2302,3),
    (2**64,1,3),(1,2**64,3),(1,1,2**64)])
def test_flexible_snapshot_rejects_invalid_inputs(snapshot,sink,recent,spec):
    with pytest.raises(ValueError):SnapshotLayout(snapshot.page,sink,recent,spec)


def test_padding_fit_boundary_and_no_allocation_failure_fallback(monkeypatch,snapshot):
    page = snapshot.page
    # D256/H1 is 1032 bytes per row; 381 rows fit, 382 do not.
    assert SnapshotLayout(page,64,314,3).storage_mode == "padding"
    big = SnapshotLayout(page,64,315,3)
    assert big.storage_mode == "separate"
    raw = torch.empty(page.page_size_bytes,dtype=torch.uint8)
    def fail(*args,**kwargs):raise RuntimeError("out of memory")
    monkeypatch.setattr(torch,"empty",fail)
    with pytest.raises(RuntimeError,match="out of memory"):big.allocate_views(raw,1)


@pytest.mark.parametrize("sink,recent", [(1024,2048),(63,257),(0,2049),(2304,2301)])
@pytest.mark.parametrize("accepted", range(4))
def test_large_odd_zero_max_windows_prefix_chunking_reuse_and_mtp(snapshot,sink,recent,accepted):
    layout=SnapshotLayout(snapshot.page,sink,recent,3)
    block=layout.page.block_size
    values=torch.full((5,layout.rows),-1,dtype=torch.int64)
    tags=torch.full_like(values,-1)
    # Chunked prefill spanning complete pages, then a prefix hit at page 3.
    for start,end in ((0,777),(777,block+1),(block+1,4*block+9)):
        _publish_raw(values,tags,((p,p+100000) for p in range(start,end)),
                     block_size=block,sink=sink,ring=layout.ring_tokens)
    for context in (block,3*block,4*block):
        for p in list(range(min(sink,context)))+list(range(max(sink,context-recent),context)):
            page,off=divmod(p,block);row=layout.row_for_position(p)
            assert tags[page,row]==off and values[page,row]==p+100000
    # A fork shares only complete prefix pages and writes a fresh private page.
    prefix=values[:3].clone()
    context=3*block
    _publish_raw(values,tags,((p,p+200000) for p in range(context,context+4)),
                 block_size=block,sink=sink,ring=layout.ring_tokens)
    assert torch.equal(values[:3],prefix)
    end=context+1+accepted
    for p in range(max(sink,end-recent),end):
        page,off=divmod(p,block);row=layout.row_for_position(p)
        assert tags[page,row]==off
        assert values[page,row]==p+(100000 if p<context else 200000)
    # Recycle first page for a new request, including zero-sink geometry.
    _publish_raw(values,tags,((p,p+300000) for p in range(400)),
                 block_size=block,sink=sink,ring=layout.ring_tokens)
    for p in set(range(min(sink,400))) | set(range(max(sink,400-recent),400)):
        assert values[0,layout.row_for_position(p)]==p+300000


def test_snapshot_allocation_overflow_is_rejected_before_torch_allocation(snapshot):
    with pytest.raises(ValueError,match="int64 byte addressing"):
        snapshot.allocate_views(torch.empty(1,dtype=torch.uint8),2**63)


@pytest.mark.parametrize("mode", ["none","align"])
def test_window_bounds_come_from_runtime_page_geometry(mode):
    page=HybridPageLayout(SlotLayout(256,metadata_bytes=4),30720,393216,
                          262144 if mode=="none" else 768,
                          native_page_size_bytes=817152,native_mamba_cache_mode=mode)
    maximum=SnapshotLayout(page,page.block_size,page.block_size-3,3)
    assert maximum.ring_tokens==page.block_size
    assert maximum.sink_tokens==(2688 if mode=="none" else 2304)
    with pytest.raises(ValueError,match="sink must fit"):
        SnapshotLayout(page,page.block_size+1,1,3)
    with pytest.raises(ValueError,match="retention must fit"):
        SnapshotLayout(page,0,page.block_size-2,3)


def test_startup_snapshot_evidence_is_durable_without_device_claim(tmp_path,monkeypatch,capsys):
    import json
    from oscar_ascend.integration.snapshot_budget import report
    target=tmp_path/'effective-target.json'
    target.write_text('{}')
    monkeypatch.setenv('OSCAR_TARGET_CONFIG',str(target))
    report('snapshot_allocation',allocation_completed=True,device_validation=False,
           physical_blocks=7,total_allocated_bytes=123)
    records=list(tmp_path.glob('snapshot-storage-*.jsonl'))
    assert len(records)==1
    record=json.loads(records[0].read_text())
    assert record['allocation_completed'] and not record['device_validation']
    assert record['physical_blocks']==7 and record['total_allocated_bytes']==123
    assert 'snapshot_allocation' in capsys.readouterr().out


@pytest.mark.parametrize("sink,recent", [(1024,2048),(0,2049),(2304,2301)])
def test_separate_component_slabs_initialize_only_tags_and_isolate_pages(sink, recent):
    page = HybridPageLayout(SlotLayout(256, metadata_bytes=4), 30720, 393216, 768,
                            native_page_size_bytes=817152)
    layout = SnapshotLayout(page, sink, recent, 3)
    blocks = 3
    raw = torch.full((blocks*layout.page_stride_bytes,), 91, dtype=torch.uint8)
    k,v,t = layout.views(raw,blocks)
    assert all(x.is_contiguous() for x in (k,v,t))
    before = raw.clone()
    t.fill_(-1)
    tag_begin = blocks*(layout.key_bytes+layout.value_bytes)
    tag_end = tag_begin+blocks*layout.rows*8
    assert torch.equal(raw[:tag_begin], before[:tag_begin])
    assert torch.equal(raw[tag_end:], before[tag_end:])
    assert torch.all(raw[tag_begin:tag_end]==255)
    intervals = []
    for physical in range(blocks):
        for tensor, (begin,end) in zip((k,v,t),layout.intervals(blocks,physical)):
            assert tensor[physical].data_ptr()==raw.data_ptr()+begin
            assert end-begin==tensor[physical].numel()*tensor.element_size()
            intervals.append((begin,end))
        k[physical].fill_(physical+1)
        v[physical].fill_(physical+7)
    ordered=sorted(intervals)
    assert all(left[1]<=right[0] for left,right in zip(ordered,ordered[1:]))
    for physical in range(blocks):
        assert torch.all(k[physical]==physical+1)
        assert torch.all(v[physical]==physical+7)
    assert raw.numel()==blocks*layout.extra_bytes_per_page
