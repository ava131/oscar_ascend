from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from oscar_ascend.integration.sparsepc_gdn import active_state_pages, capture_gdn
from oscar_ascend.integration.oscar_evidence import install_oscar_evidence
from oscar_ascend.integration.sparsepc_worker import (
    CaptureSpec, RestoreSpec, WorkerPayload, WorkerStep, estimate_capture_bytes,
    precision_counts, restore_checkpoint,
)
from oscar_ascend.lifecycle import SnapshotLayout
from oscar_ascend.layout import HybridPageLayout, SlotLayout


def full():
    layout = SnapshotLayout(HybridPageLayout(SlotLayout(8), 128, 2048, 16, 1,
                                              native_page_size_bytes=4096), 2, 4, 1)
    # In production block_size is SSM-capacity derived. Use a small page to
    # exercise both a physical page boundary and ring wrap in the same test.
    geometry = NS(sink_tokens=2, recent_tokens=4, ring_tokens=5,
                  row_for_position=lambda p: p if p < 2 else 2 + (p % 8) % 5)
    assert layout.ring_tokens == geometry.ring_tokens
    def arena():
        return torch.zeros(7, 7, 1, 1, dtype=torch.bfloat16)
    return NS(window_key=arena(), window_value=arena(), window_tags=torch.full((7,7), -1),
              packed=torch.zeros(7, 8, 1, 2, dtype=torch.uint8),
              snapshots=geometry, spec=NS(block_size=8), num_blocks=7,
              cache_format="striped_rotated_fp32_v3")


def gdn():
    return NS(prefix="gdn", conv_kernel_size=4, kv_cache=(torch.zeros(7, 5, 1),
                                                          torch.zeros(7, 1, dtype=torch.bfloat16)))


def write_source(s, pages, start, end):
    for pos in range(start,end):
        local = pos % 8
        page = pages[pos//8]
        row = s.snapshots.row_for_position(pos)
        s.window_key[page, row] = pos
        s.window_value[page, row] = -pos
        s.window_tags[page, row] = local
        s.packed[page, local] = pos + 20


@pytest.mark.parametrize("position,start,end", [(1,0,4), (3,0,12), (5,4,14), (8,5,12),
                                                    (9,7,14), (10,8,15), (14,11,16)])
def test_capture_restore_partial_private_pages(position, start, end):
    s, layer = full(), gdn()
    src = (1,2)
    c = CaptureSpec("key", position, start, end, 2, {"attn":src})
    write_source(s, src, 0, start)
    step = WorkerStep([c], [], {"attn":s}, {"gdn":layer})
    with step.activate():
        write_source(s, src, start, end)  # old ring no longer describes C
        pos = torch.tensor([-1,-1,*range(start,end)])
        slots = torch.tensor([-1,-1,*[src[p//8]*8 + p%8 for p in range(start,end)]])
        kv = pos.to(torch.bfloat16).reshape(-1,1,1)
        for a,b in [(0,3), (3,len(pos))]:
            step.record_rotated(s, kv[a:b], -kv[a:b], slots[a:b], pos[a:b])
        p = step.payloads["key"]
        p.conv["gdn"] = torch.full_like(layer.kv_cache[0][1], 41)
        p.recurrent["gdn"] = torch.full_like(layer.kv_cache[1][1], 47)
    assert step.finish()["key"] is p
    assert p.nbytes == estimate_capture_bytes(position, {"attn":s}, {"gdn":layer})
    first = min(position,max(2,position-4))
    assert p.windows["attn"].key.flatten().tolist() == list(range(first, position))
    dest = list(src)
    if position % 8:
        dest[position//8] = 3
    rec = RestoreSpec(p, {"attn":src}, {"attn":tuple(dest)}, {"gdn":4})
    producer = s.window_key[:3].clone()
    restore_checkpoint(rec, {"attn":s}, {"gdn":layer})
    assert torch.equal(producer, s.window_key[:3])
    assert torch.all(layer.kv_cache[0][4] == 41) and torch.all(layer.kv_cache[1][4] == 47)
    for pos in range(position):
        page = dest[pos//8]
        assert torch.all(s.packed[page,pos%8] == pos+20)
        if pos < 2 or pos >= first:
            row = s.snapshots.row_for_position(pos)
            assert s.window_tags[page,row] == pos%8
            assert s.window_key[page,row,0,0] == pos
            assert s.window_value[page,row,0,0] == -pos


def test_wrong_slots_or_incomplete_layers_withhold_publication():
    s, layer = full(), gdn()
    c = CaptureSpec(17,4,0,8,0,{"attn":(1,)})
    step = WorkerStep([c],[],{"attn":s},{"gdn":layer})
    pos = torch.arange(8)
    kv = pos.to(torch.bfloat16).reshape(-1,1,1)
    with step.activate():
        step.record_rotated(s,kv,kv,pos+8*2,pos)  # foreign physical page
    assert step.finish() == {}
    step.payloads[17].conv["gdn"] = layer.kv_cache[0][1].clone()
    step.payloads[17].recurrent["gdn"] = layer.kv_cache[1][1].clone()
    assert step.finish() == {}


def test_native_copy_only_committed_prefix_of_partial_page():
    cache = torch.arange(32, dtype=torch.bfloat16).reshape(8,4,1,1)
    value = -cache
    src = cache[2:4].clone()
    suffix = cache[5,2:].clone()
    rec = RestoreSpec(WorkerPayload(6), {"attn":(1,)}, {"attn":(2,)}, {})
    restore_checkpoint(rec, {"attn":(cache,value,4,8)}, {})
    assert torch.equal(cache[4], src[0]) and torch.equal(cache[5,:2],src[1,:2])
    assert torch.equal(cache[5,2:],suffix) and torch.equal(cache[2:4], src)
    assert torch.equal(value[5,:2],-src[1,:2])


def test_precision_counts_forward_cut_and_recompute_clipping():
    assert precision_counts(10,4,12,2,4,oscar=True) == {"int2_kv_pairs":10,"native_kv_pairs":13}
    assert precision_counts(1,8,5,2,4,oscar=True) == {"int2_kv_pairs":0,"native_kv_pairs":14}
    assert precision_counts(10,4,12,2,4,oscar=False) == {"int2_kv_pairs":0,"native_kv_pairs":23}


def test_oscar_real_evidence_excludes_capture_and_failed_submissions(capsys):
    class Impl:
        def forward(self, layer, q, k, v, cache, m):
            if layer.fail:
                raise ValueError("device guard failed")
            return "finished"
    def patch(cls, name, build):
        setattr(cls, name, build(getattr(cls,name)))
    install_oscar_evidence(NS(OscarAttentionImpl=Impl), patch)
    meta = NS(is_draft=False,capture_origin=True,dummy_origin=False,num_actual_tokens=3)
    layer = NS(layer_name="layers.2",fail=False)
    q = torch.zeros((3,1))
    impl = Impl()
    def run():
        return impl.forward(layer,q,q,q,None,meta)
    assert run() == "finished"
    meta.capture_origin = False
    layer.fail = True
    with pytest.raises(ValueError):
        run()
    assert capsys.readouterr().out == ""
    layer.fail = False
    assert run() == run() == "finished"
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and "[oscar] attention rank=0" in out[0] and "kv_store=int2" in out[0]


def test_native_chunk_interception_interior_endpoint_and_short_warm_conv():
    library = torch.library.Library("sparsepc_worker_test", "FRAGMENT")
    library.define("chunk(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor initial, Tensor lengths, "
                   "Tensor gate, float scale) -> (Tensor, Tensor)")
    def chunk(q,k,v,beta,initial,lengths,gate,scale):
        seqs = torch.split(q, lengths.tolist())
        finals = torch.stack([initial[i] + seq.sum(0) for i,seq in enumerate(seqs)])
        return q.clone(), finals
    library.impl("chunk", chunk, "CPU")
    op = torch.ops.sparsepc_worker_test.chunk
    layer = gdn()
    layer.kv_cache[0][2,:3,0] = torch.tensor([17.,18.,19.])
    c1 = CaptureSpec(1,11,10,16,2,{})
    c2 = CaptureSpec(2,16,10,16,2,{})
    step = WorkerStep([c1,c2],[],{},{"gdn":layer})
    # First two flattened tokens belong to spec requests removed by GDN.
    metadata = NS(num_decodes=0,num_prefills=1,non_spec_query_start_loc=torch.tensor([0,6]),
       non_spec_token_indx=torch.arange(2,8), non_spec_state_indices_tensor=torch.tensor([2]),
       non_spec_prefill_metadata=NS(causal_conv1d=NS(cache_indices=torch.tensor([[2,5]]))))
    x = torch.arange(1,9,dtype=torch.float32).reshape(-1,1)
    with step.activate(), capture_gdn(step,layer,metadata,x,op=op):
        out, final = op(x[2:],x[2:],x[2:],x[2:],torch.tensor([[5.]]),torch.tensor([6]),x[2:],1.)
        layer.kv_cache[0][2].fill_(99)
    result = step.finish()
    assert result[1].conv["gdn"][:,0].tolist() == [18.,19.,3.,0.,0.]
    assert result[2].conv["gdn"][:3,0].tolist() == [6.,7.,8.]
    assert result[1].recurrent["gdn"].item() == 8 and result[2].recurrent["gdn"].item() == final.item()
    assert torch.equal(out,x[2:]) and torch.equal(layer.kv_cache[0][2],torch.full((5,1),99.))


def test_active_pages_from_actual_mixed_rows_without_align_cursor():
    # Original batch: spec(4), ordinary decode(1), warm prefill(6).
    # Mixed masks cause GDN to move the ordinary decode into chunk prefill.
    # all-mode native logical pages can include null placeholders.
    cm = NS(cache_indices=torch.tensor([7,9]), initial_state_mode=torch.tensor([True,True]))
    meta = NS(num_decodes=0, num_prefills=2, non_spec_query_start_loc=torch.tensor([0,1,7]),
              non_spec_token_indx=torch.arange(4,11), non_spec_state_indices_tensor=torch.tensor([7,9]),
              prefill_state_indices=torch.tensor([7,9]), non_spec_prefill_metadata=NS(causal_conv1d=cm),
              spec_query_start_loc=torch.tensor([0,4]), spec_token_indx=torch.arange(4),
              spec_state_indices_tensor=torch.tensor([[12,13,14,15]]),
              spec_decode_metadata=NS(spec_causal_conv1d=NS(cache_indices=torch.tensor([[12,13,14,15]]),
                                                             num_accepted_tokens=torch.tensor([1]))))
    runner = NS(requests={"r":NS(block_ids=[[0,0,9,7,12]])})
    layers = {"l1":None,"l2":None}
    indices = {"l1":0,"l2":0}
    metadata = {"l1":meta,"l2":meta}
    def resolve(offset):
        return active_state_pages(runner,"r",layers,indices,offset=offset,metadata=metadata)
    assert resolve(5) == {"l1":9,"l2":9}
    assert resolve(4) == {"l1":7,"l2":7}
    assert resolve(0) == {"l1":12,"l2":12}
    meta.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens[0] = 4
    with pytest.raises(ValueError,match="speculative GDN column"):
        resolve(0)
    cm.initial_state_mode[1] = False
    with pytest.raises(ValueError,match="cold native prefill"):
        resolve(5)
    runner.requests["r"].block_ids = [[0,0,4]]
    with pytest.raises(ValueError,match="not owned"):
        resolve(4)
