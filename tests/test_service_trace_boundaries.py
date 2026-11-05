"""CPU address/stamp witnesses for isolated GDN diagnostic hooks, not NPU proof."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from tools.service_trace_boundaries import (BOUNDARIES, GDNObserver, OscarObserver,
                                           _install_oscar, install_boundaries)


class GDN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.prefix = "model.layers.1.linear_attn"
        self.conv_kernel_size = 4
        self.kv_cache = (torch.arange(8 * 6 * 4, dtype=torch.float32).view(8, 6, 4),
                         torch.arange(8 * 2 * 2, dtype=torch.float32).view(8, 2, 2))
        self.mutation = lambda: None

    def forward(self, x=None):
        self._forward_core(x)

    def _forward_core(self, x=None):
        self.mutation()
        # The production native module writes an output argument, returns None.


def collector(mode="force", limit=6, pcp=1):
    return NS(plan=dict(mode=mode, layer_ids=[1], max_tensor_elements=limit),
              runner=NS(parallel_config=NS(prefill_context_parallel_size=pcp)),
              boundary_observers=[], boundary_coverage={})


def prefill(*, page=3, initial=True, conv_page=4, conv_initial=True):
    return NS(num_prefills=1, num_decodes=0, spec_sequence_masks=None,
              prefill_state_indices=torch.tensor([page]),
              prefill_has_initial_state=torch.tensor([initial]),
              non_spec_prefill_metadata=NS(causal_conv1d=NS(
                  cache_indices=torch.tensor([[conv_page, 7]]),
                  initial_state_mode=torch.tensor([conv_initial]))))


def spec(*, accepted=3, page=2, qlen=4):
    return NS(num_prefills=0, num_decodes=0, spec_sequence_masks=torch.tensor([True]),
              spec_state_indices_tensor=torch.tensor([[3, 5, page, 7]]),
              spec_decode_metadata=NS(spec_causal_conv1d=NS(
                  cache_indices=torch.tensor([[4, 6, 6, 6]]),
                  num_accepted_tokens=torch.tensor([accepted]),
                  query_start_loc=torch.tensor([0, qlen]))))


def setup(meta, *, mode="force", limit=6, pcp=1):
    module = GDN()
    context = NS(attn_metadata={module.prefix: meta})
    owner = collector(mode=mode, limit=limit, pcp=pcp)
    observer = GDNObserver(owner, module, 1, torch.device("cpu"), context_getter=lambda: context)
    return module, observer, context


def records(observer):
    return {item["boundary"]: item for item in observer.drain()}


def test_prefill_uses_native_ssm_and_conv_indices_without_touching_cache():
    module, observer, _ = setup(prefill())
    before = [value.clone() for value in module.kv_cache]
    module()
    result = records(observer)
    torch.testing.assert_close(result["gdn.ssm.in"]["tensor"], before[1][3].flatten())
    torch.testing.assert_close(result["gdn.conv.in"]["tensor"], before[0][4, :3, :2].flatten())
    assert all(item["reason"] is None for item in result.values())
    for current, original in zip(module.kv_cache, before):
        assert torch.equal(current, original)
    assert result["gdn.conv.in"]["extra"]["sampled_elements"] == 6
    assert result["gdn.conv.in"]["extra"]["state_elements"] == 12
    assert result["gdn.ssm.in"]["extra"]["physical_page"] == 3


def test_cold_prefill_captures_effective_zero_not_uninitialized_cache():
    module, observer, _ = setup(prefill(initial=False, conv_initial=False))
    module.kv_cache[1][3].fill_(float("nan"))
    module.kv_cache[0][4].fill_(float("nan"))
    def store():
        module.kv_cache[1][3].fill_(2.5)
        module.kv_cache[0][4, :3].fill_(1.25)
    module.mutation = store
    module()
    result = records(observer)
    assert torch.equal(result["gdn.ssm.in"]["tensor"], torch.zeros(4))
    assert torch.equal(result["gdn.conv.in"]["tensor"], torch.zeros(6))
    assert torch.equal(result["gdn.ssm.out"]["tensor"], torch.full((4,), 2.5))
    assert torch.equal(result["gdn.conv.out"]["tensor"], torch.full((6,), 1.25))
    assert result["gdn.ssm.in"]["extra"]["initial_state_used"] is False


def test_spec_reads_accepted_column_and_conv_offset_then_first_target_destination():
    module, observer, _ = setup(spec())
    conv, ssm = [value.clone() for value in module.kv_cache]
    def store():
        module.kv_cache[1][3].fill_(99)
        module.kv_cache[0][4, :3].fill_(77)
    module.mutation = store
    module()
    result = records(observer)
    torch.testing.assert_close(result["gdn.ssm.in"]["tensor"], ssm[2].flatten())
    torch.testing.assert_close(result["gdn.conv.in"]["tensor"], conv[4, 2:5, :2].flatten())
    torch.testing.assert_close(result["gdn.ssm.out"]["tensor"], torch.full((4,), 99.))
    torch.testing.assert_close(result["gdn.conv.out"]["tensor"], torch.full((6,), 77.))
    assert result["gdn.ssm.in"]["extra"]["accepted_tokens"] == 3
    assert result["gdn.ssm.in"]["extra"]["physical_page"] == 2
    assert result["gdn.ssm.out"]["extra"]["physical_page"] == 3
    assert result["gdn.conv.in"]["extra"]["history_offset"] == 2
    assert result["gdn.conv.out"]["extra"]["history_offset"] == 0


def test_non_spec_decode_uses_real_request_index_despite_padding():
    meta = NS(num_prefills=0, num_decodes=4, spec_sequence_masks=None,
              non_spec_state_indices_tensor=torch.tensor([5, -1, -1, -1]),
              non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=torch.tensor([6, -1, -1, -1]))))
    module, observer, _ = setup(meta)
    module()
    result = records(observer)
    torch.testing.assert_close(result["gdn.ssm.in"]["tensor"], module.kv_cache[1][5].flatten())
    torch.testing.assert_close(result["gdn.conv.in"]["tensor"], module.kv_cache[0][6, :3, :2].flatten())
    assert result["gdn.ssm.in"]["extra"]["mode"] == "decode"


@pytest.mark.parametrize("meta", [prefill(page=-1), prefill(page=999), spec(accepted=0), spec(accepted=5), spec(page=-1)])
def test_invalid_device_indices_are_skipped_without_out_of_bounds_gather(meta):
    module, observer, _ = setup(meta)
    module()
    incoming = records(observer)["gdn.ssm.in"]
    assert incoming["tensor"] is None
    assert "invalid" in incoming["reason"]


@pytest.mark.parametrize("kind", ["missing", "mixed", "no_initial", "pcp", "bad_cache"])
def test_unsupported_mapping_is_explicit(kind):
    meta = prefill()
    if kind == "mixed":
        meta.num_decodes = 1
    if kind == "no_initial":
        meta.prefill_has_initial_state = None
    module, observer, context = setup(meta, pcp=2 if kind == "pcp" else 1)
    if kind == "missing":
        context.attn_metadata = None
    if kind == "bad_cache":
        module.kv_cache = None
    module()
    assert all(item["tensor"] is None and item["reason"] for item in observer.drain())


def test_spec_conv_fallback_is_not_labeled_first_target_history():
    module, observer, _ = setup(spec(qlen=5))
    module()
    assert records(observer)["gdn.conv.out"]["tensor"] is None


def test_natural_spec_output_is_disclosed_as_candidate_not_committed():
    module, observer, _ = setup(spec(), mode="observe")
    module()
    extra = records(observer)["gdn.ssm.out"]["extra"]
    assert "candidate" in extra["commitment"]
    assert extra["forced_one_token"] is False


def test_device_stamps_prevent_missing_or_duplicate_hooks_from_being_evidence():
    module, observer, _ = setup(prefill())
    assert all("count is 0" in item["reason"] for item in observer.drain())
    module()
    module()
    assert all("count is 2" in item["reason"] for item in observer.drain())
    observer.reset()
    module()
    assert all(item["reason"] is None for item in observer.drain())
    observer.reset()
    assert all(item["tensor"] is None for item in observer.drain())


def test_hook_body_never_reads_a_device_value_on_the_host(monkeypatch):
    module, observer, _ = setup(spec())
    def forbidden(*args, **kwargs):
        raise AssertionError("host tensor read inside capture")
    with monkeypatch.context() as patch:
        for name in ("cpu", "item", "tolist", "numpy", "__bool__"):
            patch.setattr(torch.Tensor, name, forbidden)
        module()
    assert all(item["reason"] is None for item in observer.drain())


def test_capture_is_inside_opaque_op_with_hidden_cache_mutation_order_preserved():
    module, observer, _ = setup(prefill())
    prior = module.kv_cache[1][3].clone().flatten()
    module.mutation = lambda: module.kv_cache[1][3].add_(17)

    @torch.library.custom_op("oscar_trace_test::gdn_hidden_cache", mutates_args=("output",))
    def opaque(value: torch.Tensor, output: torch.Tensor) -> None:
        module._forward_core(value)
        output.copy_(value + 1)

    @opaque.register_fake
    def fake(value, output):
        return None

    def run(value):
        output = torch.empty_like(value)
        opaque(value, output)
        return output

    compiled = torch.compile(run, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(torch.ones(2)), torch.full((2,), 2.))
    result = records(observer)
    torch.testing.assert_close(result["gdn.ssm.in"]["tensor"], prior)
    torch.testing.assert_close(result["gdn.ssm.out"]["tensor"], prior + 17)
    assert all(item["reason"] is None for item in result.values())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_supported_native_dtype_is_losslessly_copied_to_fp32(dtype):
    module, observer, _ = setup(prefill())
    module.kv_cache = tuple(value.to(dtype) for value in module.kv_cache)
    module()
    result = records(observer)["gdn.ssm.in"]
    assert result["tensor"].dtype == torch.float32
    assert result["extra"]["source_dtype"] == str(dtype).split(".")[-1]
    torch.testing.assert_close(result["tensor"], module.kv_cache[1][3].float().flatten())


def test_install_selects_only_requested_gdn_layers_and_exposes_limits():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module(), torch.nn.Module()])
    model.layers[0].linear_attn = GDN()
    model.layers[1].linear_attn = GDN()
    model.layers[2].self_attn = torch.nn.Identity()
    owner = collector()
    coverage = install_boundaries(owner, model, context_getter=lambda: NS(attn_metadata=None))
    assert len(owner.boundary_observers) == 1
    assert coverage["gdn"]["registered_layers"] == [1]
    assert coverage["gdn"]["boundaries"] == list(BOUNDARIES)
    assert coverage["oscar"]["status"] == "not_active"


def test_committed_index_algebra_remains_bound_to_native_reference():
    root = Path(__file__).resolve().parents[1]
    recurrent = (root / "references/vllm-ascend/csrc/attention/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h").read_text()
    conv = (root / "references/vllm-ascend/csrc/moe/causal_conv1d/op_kernel/causal_conv1d.h").read_text()
    gdn = (root / "references/vllm-ascend/vllm_ascend/ops/gdn.py").read_text()
    assert "stateTokenIdx = seq0 + acceptedTokenNum - 1" in recurrent
    assert "ssmStateIndicesGm_.GetValue(seq_i)" in recurrent
    assert "stateTokenOffset = accepted - 1" in conv
    assert "const int32_t srcPos0 = stateTokenOffset + 1" in conv
    assert "const int32_t srcPos1 = stateTokenOffset + 2" in conv
    assert "initial_state = ssm_state[prefill_state_indices].contiguous()" in gdn
    assert "clear_ssm_states(initial_state, prefill_has_initial_state)" in gdn


def oscar_fixture():
    owner = collector(limit=128)
    owner.context = dict(n=2, positions=[9, 10])
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    model.layers[1].self_attn = torch.nn.Linear(64, 64, bias=False)
    dim, blocks, block, conv_bytes, ssm_bytes = 64, 3, 8, 64, 8 * 48
    workspace = NS(positions=torch.tensor([9, 10]), centered_key_bf16=torch.zeros((2, 1, dim)),
                   key_rot_bf16=torch.zeros((2, 1, dim)), value_rot_bf16=torch.zeros((2, 1, dim)),
                   store_status=torch.zeros((2, 1), dtype=torch.int32))
    # Deliberately use strided per-page windows, as the real slab allocator does.
    wk = torch.zeros(3 * 640).as_strided((blocks, 4, 1, dim), (640, 64, 64, 1))
    wv = torch.zeros(3 * 640).as_strided((blocks, 4, 1, dim), (640, 64, 64, 1))
    state = NS(workspace=workspace, key_mean_bf16=torch.full((dim,), 2.),
               spec=NS(block_size=block, num_kv_heads=1, head_size=dim,
                       conv_bytes=conv_bytes, ssm_bytes=ssm_bytes),
               snapshots=NS(sink_tokens=1, ring_tokens=3), num_blocks=blocks,
               cache_format="striped_rotated_fp32_v3", window_map=None,
               raw=torch.zeros(blocks * (conv_bytes + ssm_bytes), dtype=torch.uint8),
               window_tags=torch.full((blocks, 4), -1, dtype=torch.int64),
               window_key=wk, window_value=wv)
    calls = []
    def rotate(ops, state, query, key, value, slots, **kwargs):
        calls.append(("rotate", kwargs))
        state.workspace.centered_key_bf16.copy_(key - 2)
        state.workspace.key_rot_bf16.copy_((key - 2) * 2)
        state.workspace.value_rot_bf16.copy_(value * 3)
        return query + 1, state.workspace.key_rot_bf16, state.workspace.value_rot_bf16
    def store(ops, state, key, value, slots, positions, config, **kwargs):
        calls.append(("store", kwargs))
        kr, vr = kwargs["rotated_kv"]
        for row, (page, in_page, window_row) in enumerate(((1, 2, 3), (1, 3, 1))):
            state.window_tags[page, window_row] = in_page
            state.window_key[page, window_row].copy_(kr[row])
            state.window_value[page, window_row].copy_(vr[row])
            offset = blocks * conv_bytes + page * ssm_bytes + in_page * 48
            state.raw[offset:offset + 48].fill_(100 + row)
        return "stored"
    def finalize(ops, state, rotated_output, lse, output):
        calls.append(("finalize", {}))
        output.copy_(rotated_output + 4)
        return "finalized"
    math = NS(rotate_inputs=rotate, store_rotated=store, finalize_output=finalize)
    provider = NS(config={"experimental_official_math": True},
                  layers={"model.layers.1.self_attn.attn": state})
    coverage = _install_oscar(owner, model, provider=provider, math_module=math)
    return owner, state, math, calls, coverage


def run_oscar(state, math):
    query, key, value = (torch.full((2, 1, 64), value) for value in (3., 5., 7.))
    slots = torch.tensor([10, 11])
    result = math.rotate_inputs(None, state, query, key, value, slots, current_only=True)
    output = torch.empty_like(query)
    assert math.finalize_output(None, state, result[0], torch.ones((2, 1)), output) == "finalized"
    assert math.store_rotated(None, state, key, value, slots, state.workspace.positions, {},
                              rotated_kv=result[1:]) == "stored"
    return query, key, value, result, output


def test_oscar_wrappers_capture_ordered_math_and_actual_page_owned_storage():
    owner, state, math, calls, coverage = oscar_fixture()
    query, key, value, rotated, output = run_oscar(state, math)
    result = records(owner.boundary_observers[0])
    assert coverage["status"] == "installed"
    assert [name for name, _ in calls] == ["rotate", "finalize", "store"]
    expected = {"query.in": 3., "key.in": 5., "value.in": 7., "query.rotated": 4.,
                "key.centered": 3., "key.rotated": 6., "value.rotated": 21.,
                "attention.rotated": 4., "attention.lse": 1., "attention.output": 8.,
                "store.key.rotated": 6., "store.value.rotated": 21.,
                "store.window.key": 6., "store.window.value": 21.}
    for point, expected_value in expected.items():
        for side in ("first", "last"):
            row = result[f"oscar.{point}.{side}"]
            assert row["reason"] is None
            assert (row["tensor"] == expected_value).all()
    assert torch.equal(result["oscar.store.packed.first"]["tensor"], torch.full((48,), 100.))
    assert torch.equal(result["oscar.store.packed.last"]["tensor"], torch.full((48,), 101.))
    assert result["oscar.key.rotated.first"]["extra"]["selected_physical_row"] == 0
    assert result["oscar.key.rotated.last"]["extra"]["selected_physical_row"] == 1
    assert calls[0][1] == {"current_only": True}
    torch.testing.assert_close(output, query + 5)


def test_oscar_snapshot_reuse_tag_rejects_overwritten_window_but_keeps_packed_bytes():
    owner, state, math, _, _ = oscar_fixture()
    run_oscar(state, math)
    observer = owner.boundary_observers[0]
    observer.reset()
    state.window_tags[1, 3] = 7  # row formerly owned by in-page token 2 was reused
    observer.observe_store(state, torch.tensor([10, 11]), state.workspace.positions, 2)
    result = records(observer)
    assert result["oscar.store.window.key.first"]["tensor"] is None
    assert result["oscar.store.window.key.last"]["tensor"] is not None
    assert result["oscar.store.packed.first"]["tensor"] is not None


@pytest.mark.parametrize("invalid", ["slot", "status", "position", "lease"])
def test_oscar_invalid_mapping_and_other_storage_formats_are_not_guessed(invalid):
    owner, state, math, _, _ = oscar_fixture()
    run_oscar(state, math)
    observer = owner.boundary_observers[0]
    observer.reset()
    slots, positions = torch.tensor([10, 11]), state.workspace.positions
    if invalid == "slot":
        slots.fill_(9999)
    elif invalid == "status":
        state.workspace.store_status.fill_(2)
    elif invalid == "position":
        positions.fill_(-1)
    elif invalid == "lease":
        state.window_map = torch.ones(1)
    observer.observe_store(state, slots, positions, 2)
    result = records(observer)
    for name in ("packed", "window.key", "window.value"):
        assert result[f"oscar.store.{name}.first"]["tensor"] is None


def test_oscar_position_identity_handles_current_only_suffix_without_assuming_row_zero():
    owner, state, _, _, _ = oscar_fixture()
    owner.context = dict(n=4, positions=[7, 8, 9, 10])
    observer = owner.boundary_observers[0]
    observer.observe("query.in", torch.ones((2, 1, 64)), state.workspace.positions)
    result = records(observer)
    assert result["oscar.query.in.first"]["extra"]["selected_physical_row"] == 2
    assert result["oscar.query.in.last"]["extra"]["selected_physical_row"] == 3
    owner.context["positions"] = [9, 9, 10, 10]
    assert records(observer)["oscar.query.in.first"]["tensor"] is None


def test_oscar_observation_has_no_host_tensor_reads_and_stale_records_fail(monkeypatch):
    owner, state, _, _, _ = oscar_fixture()
    observer = owner.boundary_observers[0]
    def forbidden(*args, **kwargs):
        raise AssertionError("host read")
    with monkeypatch.context() as patch:
        for name in ("cpu", "item", "tolist", "numpy", "__bool__"):
            patch.setattr(torch.Tensor, name, forbidden)
        observer.observe("query.in", torch.ones((2, 1, 64)), state.workspace.positions)
        observer.observe_store(state, torch.tensor([10, 11]), state.workspace.positions, 2)
    assert records(observer)["oscar.query.in.first"]["tensor"] is not None
    observer.reset()
    assert all(item["tensor"] is None for item in observer.drain())


def test_oscar_store_address_and_tag_contract_is_bound_to_native_kernel_source():
    root = Path(__file__).resolve().parents[1]
    text = (root / "csrc/kernels/store_aligned_int2.cpp").read_text()
    assert "headBytes=dim/2+16" in text
    assert "destination=offset+page*pageStride+inPage*heads*headBytes+head*headBytes" in text
    assert "const int64_t index=sink+inPage%recent" in text
    assert "WriteTag(page*tagStride+index,inPage)" in text


def test_oscar_capture_runs_inside_compiled_opaque_attention_in_queue_order():
    owner, state, math, _, _ = oscar_fixture()
    slots = torch.tensor([10, 11])

    @torch.library.custom_op("oscar_trace_test::attention_boundaries", mutates_args=("output",))
    def opaque(value: torch.Tensor, output: torch.Tensor) -> None:
        rotated = math.rotate_inputs(None, state, value, value, value, slots)
        math.finalize_output(None, state, rotated[0], torch.ones((2, 1)), output)
        math.store_rotated(None, state, value, value, slots, state.workspace.positions,
                           {}, rotated_kv=rotated[1:])

    @opaque.register_fake
    def fake(value, output):
        return None

    def run(value):
        output = torch.empty_like(value)
        opaque(value, output)
        return output

    compiled = torch.compile(run, backend="eager", fullgraph=True)
    output = compiled(torch.full((2, 1, 64), 5.))
    torch.testing.assert_close(output, torch.full((2, 1, 64), 10.))
    result = records(owner.boundary_observers[0])
    assert (result["oscar.query.in.first"]["tensor"] == 5).all()
    assert (result["oscar.attention.output.first"]["tensor"] == 10).all()
    assert (result["oscar.store.window.key.first"]["tensor"] == 6).all()
    assert all(item["reason"] is None for item in result.values())


def test_logical_boundary_metadata_never_contains_physical_allocations():
    module, observer, _ = setup(spec())
    module()
    record = records(observer)["gdn.ssm.in"]
    logical = record["extra"]["logical_boundary_metadata"]
    assert logical["accepted_tokens"] == 3
    assert "physical_page" not in logical
    assert "physical_page" in record["extra"]
    owner, state, math, _, _ = oscar_fixture()
    run_oscar(state, math)
    logical = records(owner.boundary_observers[0])["oscar.store.packed.first"]["extra"]["logical_boundary_metadata"]
    assert logical["logical_position"] == 9
    assert not {"slot", "page", "pt", "physical_page"} & set(logical)
