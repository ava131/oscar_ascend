"""CPU integration of the native Ascend GDN method, real worker seams and IPC."""
import pickle
import sys
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from oscar_ascend.integration import official_math, runtime_api
from oscar_ascend.integration.sparsepc_runner import SparseRunner
from oscar_ascend.integration.sparsepc_scheduler import StepPlan
from oscar_ascend.integration.sparsepc_worker import (
    CaptureSpec, WorkerStep, install_gdn_capture, install_mtp_proof,
)
from oscar_ascend.sparsepc import CheckpointStore
from oscar_ascend.sparsepc.ack import AckQueue
from test_runtime_native import definitions
from test_sparsepc_worker import full


class HostEvent:
    def record(self):
        self.recorded = True

    def synchronize(self):
        assert self.recorded


def native_gdn(monkeypatch, metadata, library):
    # Replace only device kernels. The loaded _forward_core still performs
    # native input selection, state gathering/clearing and final assignment.
    library.define("chunk(Tensor q, Tensor k, Tensor v, Tensor b, Tensor initial, "
                   "Tensor lengths, Tensor gate, float scale) -> (Tensor, Tensor)")
    def chunk(q,k,v,b,initial,lengths,gate,scale):
        seqs = torch.split(v, lengths.tolist())
        final = torch.stack([initial[i] + seq.sum() for i,seq in enumerate(seqs)])
        return v.clone(), final
    library.impl("chunk", chunk, "CPU")
    monkeypatch.setattr(torch.ops._C_ascend, "npu_chunk_gated_delta_rule",
                        torch.ops.sparsepc_runner_test.chunk, raising=False)

    def conv(out, x, weights, *, conv_state, query_start_loc_opt, cache_indices_opt, **kwargs):
        starts = query_start_loc_opt.tolist()
        for i, (a,b) in enumerate(zip(starts, starts[1:])):
            p = cache_indices_opt[i,0].item()
            history = torch.cat([conv_state[p,:3], x[a:b]])
            conv_state[p,:3].copy_(history[-3:])
        out.copy_(x)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_causal_conv1d_custom", conv, raising=False)
    get_context = lambda: NS(attn_metadata=metadata)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", NS(get_forward_context=get_context))
    pinned = definitions("references/vllm-ascend/vllm_ascend/ops/gdn.py", "runner_native_gdn",
        set(), {"torch":torch, "GDNAttentionMetadata":NS, "get_forward_context":get_context,
                "PAD_SLOT_ID":-1, "get_pcp_group":lambda:NS(world_size=1),
                "l2norm_fwd":lambda x:x, "clear_ssm_states":lambda x, warm:x.masked_fill_(~warm[:,None,None,None],0),
                "DeviceOperator":NS(fused_gdn_gating=lambda al,a,b,db:(a.unsqueeze(0), b.unsqueeze(0)))},
        monkeypatch, methods=[("AscendGatedDeltaNetAttention","_forward_core")])
    class Layer:
        prefix = "gdn"
        conv_kernel_size = 4
        conv1d = NS(weight=torch.zeros(1,1,4), bias=None)
        activation = True
        A_log = dt_bias = None
        _forward_core = pinned._forward_core

        def rearrange_mixed_qkv(self, mixed):
            t = None if mixed is None else mixed.reshape(1,-1,1,1)
            return t,t,t
    def patch(owner, name, build):
        monkeypatch.setattr(owner, name, build(getattr(owner,name)))
    install_gdn_capture(Layer, patch)
    layer = Layer()
    layer.kv_cache = (torch.zeros(7,5,1,dtype=torch.bfloat16), torch.zeros(7,1,1,1,dtype=torch.bfloat16))
    return layer


def write_kv(state, pages, lengths, values, starts):
    """Call the real v4 writer. Its AS-C store ABI is emulated on CPU."""
    positions = torch.cat([torch.arange(a,a+n) for a,n in zip(starts,lengths)])
    slots = torch.tensor([ids[p//8]*8 + p%8 for ids,a,n in zip(pages,starts,lengths)
                          for p in range(a,a+n)])
    def cpu_store(k,v,original_k,original_v,slot,pos,*args):
        for i, (physical,logical) in enumerate(zip(slot.tolist(),pos.tolist())):
            page, local = divmod(physical,8)
            row = state.snapshots.row_for_position(logical)
            state.window_key[page,row].copy_(original_k[i])
            state.window_value[page,row].copy_(original_v[i])
            state.window_tags[page,row] = local
            state.packed[page,local].fill_(int(k[i].item()))
    kv = values.reshape(-1,1,1)
    official_math.store_rotated(NS(store_aligned_int2_out=cpu_store),state,kv,-kv,slots,positions,{},
                                rotated_kv=(kv,-kv))


def native_proposer(monkeypatch, runner):
    pinned = definitions("references/vllm-ascend/vllm_ascend/spec_decode/llm_base_proposer.py",
        "runner_native_proposer", set(), {"torch":torch}, monkeypatch,
        methods=[("AscendSpecDecodeBaseProposer","set_inputs_first_pass")])
    class Proposer:
        method = "mtp"
        needs_extra_input_slots = False
        uses_xdrope_dim = 0
        set_inputs_first_pass = pinned.set_inputs_first_pass

        def _set_positions(self, n, pos):
            self.pos = pos.clone()

        def _get_positions(self, n):
            return self.pos[:n]
    def patch(owner, name, build):
        monkeypatch.setattr(owner,name,build(getattr(owner,name)))
    install_mtp_proof(Proposer,patch)
    obj = Proposer()
    obj.runner = runner
    obj.input_ids = torch.empty(32,dtype=torch.int32)
    obj.hidden_states = torch.empty(32,1)
    return obj


def prepare_proposal(proposer, x, starts, lengths, next_ids):
    pos = torch.cat([torch.arange(a,a+n) for a,n in zip(starts,lengths)])
    qs = torch.tensor([0,*lengths]).cumsum(0)
    cad = NS(query_start_loc=qs, query_start_loc_cpu=qs)
    proposer.set_inputs_first_pass(target_token_ids=x.int(), next_token_ids=torch.tensor(next_ids,dtype=torch.int32),
        target_positions=pos, target_hidden_states=x.reshape(-1,1), token_indices_to_sample=None, cad=cad,
        num_rejected_tokens_gpu=None)


@pytest.mark.parametrize("draft_written, producer_len, last_id", [(True,12,13),(False,12,13),
                                                                (True,6,7),(True,6,99)])
def test_real_runner_capture_publish_and_private_resume(monkeypatch, capsys, draft_written, producer_len, last_id):
    # Import only vLLM's output schema, independent of its model/device deps.
    monkeypatch.setitem(sys.modules, "vllm.config.ec_manager_config", NS(EncoderCacheManagerMetadata=object))
    schema = pytest.importorskip("vllm.v1.core.sched.output")
    monkeypatch.setenv("OSCAR_ENABLED","1")
    monkeypatch.setattr(torch,"npu",NS(Event=HostEvent), raising=False)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda:0))
    class MambaSpec:
        pass
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", NS(MambaSpec=MambaSpec))
    metadata = {}
    library = torch.library.Library("sparsepc_runner_test", "FRAGMENT")
    layer = native_gdn(monkeypatch,metadata,library)
    full_layers = {"target":full(), "mtp":full()}
    for s in full_layers.values():
        s.spec.ssm_bytes = 16
        s.spec.conv_bytes = 0
        s.raw = s.packed
        s.workspace = NS(store_status=torch.zeros(16,dtype=torch.int32))
    monkeypatch.setattr(runtime_api, "require_runtime", lambda:NS(layers=full_layers))
    class Runner:
        compilation_config = NS(static_forward_context={"gdn":layer})
        kv_cache_config = NS(kv_cache_groups=[NS(layer_names=["target","mtp"],kv_cache_spec=NS()),
                                               NS(layer_names=["gdn"],kv_cache_spec=MambaSpec())])
        requests = {rid:NS(block_ids=pages,prompt_token_ids=list(range(1+shift,25+shift)))
                    for rid,pages,shift in [("other",[[5],[5]],40),("producer",[[1,2],[1]],0),
                                            ("consumer",[[3,4],[4]],0)]}

        def _determine_batch_execution_and_padding(self, *, force_eager=False):
            return force_eager

        def execute_model(self, output):
            assert self._determine_batch_execution_and_padding()
            self.rids = list(output.num_scheduled_tokens)
            self.input_batch = NS(req_ids=self.rids, num_reqs=len(self.rids))
            self.lengths = list(output.num_scheduled_tokens.values())
            self.pages = [self.requests[rid].block_ids[0] for rid in self.rids]
            self.starts = [6 if rid=="consumer" else 0 for rid in self.rids]
            self.input_batch.num_computed_tokens_cpu = torch.tensor(self.starts)
            self.input_batch.num_prompt_tokens = torch.full((len(self.rids),),24)
            self.x = torch.cat([torch.arange(a+1,a+n+1) + (40 if rid=="other" else 0)
                                for rid,a,n in zip(self.rids,self.starts,self.lengths)]).to(torch.bfloat16)
            qs = torch.tensor([0,*self.lengths]).cumsum(0)
            pages = torch.tensor([self.requests[rid].block_ids[1][0] for rid in self.rids])
            warm = torch.tensor([a>0 for a in self.starts])
            cm = NS(query_start_loc=qs,cache_indices=pages[:,None],initial_state_mode=warm)
            metadata["gdn"] = NS(num_prefills=len(self.rids),num_decodes=0,num_decode_tokens=0,
                num_actual_tokens=self.x.numel(),spec_sequence_masks=None,spec_token_indx=None,
                non_spec_token_indx=None,spec_state_indices_tensor=None,non_spec_state_indices_tensor=pages,
                prefill_query_start_loc=qs,non_spec_query_start_loc=qs,prefill_state_indices=pages,
                prefill_has_initial_state=warm, non_spec_prefill_metadata=NS(causal_conv1d=cm))
            self._model_forward()
            self.execute_model_state = object()

        def _model_forward(self):
            if "consumer" in self.rids:
                assert layer.kv_cache[1][4].item() == 21
                assert layer.kv_cache[0][4,:3,0].tolist() == [4,5,6]
                for name, s in full_layers.items():
                    shift = 50 if name=="mtp" else 0
                    for p in range(6):
                        row = s.snapshots.row_for_position(p)
                        assert s.window_key[3,row].item() == p+1+shift
                        assert torch.all(s.packed[3,p] == p+1+shift)
            q = self.x.reshape(-1,1)
            layer._forward_core(q,q,q,torch.empty(len(q),1,1,dtype=q.dtype))
            write_kv(full_layers["target"],self.pages,self.lengths,self.x,self.starts)

        def sample_tokens(self):
            if draft_written:
                next_ids = [last_id if rid=="producer" else self.requests[rid].prompt_token_ids[a+n]
                            for rid,a,n in zip(self.rids,self.starts,self.lengths)]
                prepare_proposal(proposer,self.x,self.starts,self.lengths,next_ids)
                shifted = proposer.input_ids[:len(self.x)].to(torch.bfloat16)
                write_kv(full_layers["mtp"],self.pages,self.lengths,shifted+49,self.starts)
            self.execute_model_state = None

    runner = Runner()
    runner._sparsepc = bridge = SparseRunner(runner)
    proposer = native_proposer(monkeypatch,runner)
    fifo = CheckpointStore(1024,1)
    mailbox = AckQueue.create()
    def execute(plan, counts):
        output = schema.SchedulerOutput.make_empty()
        output.num_scheduled_tokens = counts
        output.total_num_scheduled_tokens = sum(counts.values())
        output.sparsepc_step = plan
        runner.execute_model(pickle.loads(pickle.dumps(output)))
        assert mailbox.take() == []
        runner.sample_tokens()
        return mailbox.take()
    try:
        key = tuple(range(1,8))  # six committed tokens + MTP's shifted lookahead
        gen = fifo.reserve(key,6,"producer",256)
        plan = StepPlan(mailbox.path,captures=[("producer",gen,6,0,producer_len)])
        plan.expected_tokens = {gen:7}
        rows = execute(plan, {"other":2,"producer":producer_len})
        if not draft_written or (producer_len == 6 and last_id != 7):
            assert rows == [("miss",gen,0,0)] and fifo.ready(key) is None
            return
        kind, seen, rank, size = rows[0]
        assert kind == "ready" and seen == gen and size == bridge.payloads[gen].nbytes
        assert fifo.prepared(gen,rank,size) and fifo.acquire(key) == gen
        producer_end = layer.kv_cache[1][1].clone()
        source_k = {name:s.window_key[1].clone() for name,s in full_layers.items()}
        transfer = 7
        records = execute(StepPlan(mailbox.path,restores=[("consumer",gen,6,8,transfer,{0:(1,)})],
            replays=[("consumer",6,8,6,8)]),{"consumer":2,"other":2})
        assert records == [("used",gen,0,transfer)] and layer.kv_cache[1][4].item() == 36
        assert torch.equal(producer_end,layer.kv_cache[1][1])
        assert all(torch.equal(s.window_key[1],source_k[name]) for name,s in full_layers.items())
        out = capsys.readouterr().out
        assert "[sparsepc] restore request=consumer checkpoint=6 overlap=8" in out
        assert "span=[6,8) int2_kv_pairs=2 native_kv_pairs=13" in out
    finally:
        if bridge.queue:
            bridge.queue.close()
        mailbox.close()


@pytest.mark.parametrize("earlier_backup, expected", [(4,True),(99,False),(None,False)])
@pytest.mark.parametrize("oscar", [True,False])
def test_prior_chunk_backup_proof_survives_reorder(monkeypatch, earlier_backup, expected, oscar):
    # An interior cut at 5 has the correct lookahead 6. That does not repair
    # a wrong backup for token 3, written as shifted MTP KV in the prior chunk.
    bridge = NS(mtp_prefix={}, oscar=oscar, plan=None)
    runner = NS(requests={"r":NS(prompt_token_ids=list(range(1,11))),
                          "other":NS(prompt_token_ids=[11,12,13,14,15])}, _sparsepc=bridge)
    proposer = native_proposer(monkeypatch,runner)
    runner.input_batch = NS(num_reqs=2,req_ids=["other","r"],num_computed_tokens_cpu=torch.tensor([0,0]),
                            num_prompt_tokens=torch.tensor([5,10]))
    if earlier_backup is not None:
        prepare_proposal(proposer,torch.tensor([11,12,1,2,3]),[0,0],[2,3],[13,earlier_backup])
    runner.input_batch = NS(num_reqs=1,req_ids=["r"],num_computed_tokens_cpu=torch.tensor([3]),
                            num_prompt_tokens=torch.tensor([10]))
    capture = CaptureSpec(1,5,3,7,0,{},next_token=6)
    step = WorkerStep([capture],[],{},{"gdn":object()})
    with step.activate():
        p = step.payloads[1]
        p.recurrent["gdn"] = p.conv["gdn"] = torch.ones(1)
        prepare_proposal(proposer,torch.tensor([4,5,6,7]),[3],[4],[8])
    assert (1 in step.finish()) is expected


def test_mtp_endpoint_rejects_wrong_effective_position(monkeypatch):
    bridge = NS(mtp_prefix={}, plan=None, oscar=True)
    batch = NS(req_ids=["r"], num_reqs=1, num_computed_tokens_cpu=torch.tensor([0]),
               num_prompt_tokens=torch.tensor([8]))
    runner = NS(input_batch=batch, requests={"r":NS(prompt_token_ids=list(range(1,9)))}, _sparsepc=bridge)
    proposer = native_proposer(monkeypatch,runner)
    monkeypatch.setattr(proposer,"_get_positions",lambda n:proposer.pos[:n]+1)
    step = WorkerStep([CaptureSpec("c",3,0,3,0,{},next_token=4)],[],{},{"gdn":None})
    with step.activate():
        payload = step.payloads["c"]
        payload.recurrent["gdn"] = payload.conv["gdn"] = torch.ones(1)
        prepare_proposal(proposer,torch.tensor([1,2,3]),[0],[3],[4])
    assert step.finish() == {}


def test_decode_calls_proposer_without_any_device_proof_work(monkeypatch):
    batch = NS(req_ids=["r"], num_reqs=1, num_computed_tokens_cpu=torch.tensor([8]),
               num_prompt_tokens=torch.tensor([8]))
    bridge = NS(mtp_prefix={}, plan=None, oscar=False)
    proposer = native_proposer(monkeypatch,NS(input_batch=batch,requests={},_sparsepc=bridge))
    def unexpected(*args):
        pytest.fail("SparsePC attempted to inspect device positions for an ordinary decode")
    monkeypatch.setattr(proposer,"_get_positions",unexpected)
    prepare_proposal(proposer,torch.tensor([9]),[8],[1],[10])
    assert bridge.mtp_prefix == {}
