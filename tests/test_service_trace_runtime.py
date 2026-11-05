"""CPU counterexamples for diagnostic ownership, prefix forcing and capture claims."""
import json
import ast
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from tools import service_trace_runtime as trace


def plan(**updates):
    return dict(mode="force", cases=[dict(case="one", prompt_token_ids=[1, 2, 3],
                                         forced_token_ids=[8, 9])], max_steps=2,
                selected_steps=[0, 1], layer_ids=[0, 3], max_tensor_elements=4, **updates)


def sampler(ids):
    return NS(sampled_token_ids=torch.tensor([ids], dtype=torch.int32), logprobs_tensors="old-token-scores")


def test_force_rejects_speculative_extras_and_preserves_native_count_contract():
    output = sampler([4, 5, 6, 7])
    assert trace.force_one_token(output, 9, discard=False, vocab_size=16)
    assert output.sampled_token_ids.tolist() == [[9, -1, -1, -1]]
    assert (output.sampled_token_ids != -1).sum(dim=1).tolist() == [1]
    assert output.logprobs_tensors is None


def test_discarded_prefill_keeps_output_and_logprobs_unchanged():
    output = sampler([4, 5, -1, -1])
    assert not trace.force_one_token(output, 9, discard=True, vocab_size=16)
    assert output.sampled_token_ids.tolist() == [[4, 5, -1, -1]]
    assert output.logprobs_tensors == "old-token-scores"


@pytest.mark.parametrize("token", [-1, 16, True])
def test_invalid_forced_id_is_rejected_before_mutation(token):
    output = sampler([4, 5])
    with pytest.raises(ValueError, match="vocabulary"):
        trace.force_one_token(output, token, discard=False, vocab_size=16)
    assert output.sampled_token_ids.tolist() == [[4, 5]]


def test_plan_rejects_duplicate_identity_and_unbounded_steps():
    value = plan()
    value["cases"].append(dict(case="two", prompt_token_ids=[1, 2, 3], forced_token_ids=[8]))
    with pytest.raises(ValueError, match="duplicate prompt"):
        trace.validate_plan(value)
    value = plan()
    value["max_steps"] = 1025
    with pytest.raises(ValueError, match="max_steps"):
        trace.validate_plan(value)


def test_runtime_identity_records_imported_sources_and_explicit_enable_flag(monkeypatch, tmp_path):
    source = tmp_path / "loaded.py"
    source.write_text("source = 'actual loaded file'\n")
    monkeypatch.setitem(sys.modules, "oscar_ascend.plugin", NS(__file__=str(source), _enabled=True))
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    value = trace.runtime_identity()
    assert value["oscar_enabled"] is True and value["oscar_plugin_enabled"] is True
    assert value["module_origins"]["oscar_ascend.plugin"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setenv("OSCAR_ENABLED", "0")
    assert trace.runtime_identity()["oscar_enabled"] is False


@pytest.mark.parametrize("flag", [1, "true", None])
def test_natural_repeat_flag_requires_explicit_boolean(flag):
    value = plan(allow_natural_repeat=flag)
    with pytest.raises(ValueError, match="must be a boolean"):
        trace.validate_plan(value)


def test_natural_repeat_is_not_allowed_in_observation_mode():
    value = plan(allow_natural_repeat=True)
    value["mode"] = "observe"
    with pytest.raises(ValueError, match="verified forced-prefix"):
        trace.validate_plan(value)


@pytest.fixture
def collector(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: 0))
    context = NS(num_actual_tokens=3, cudagraph_runtime_mode="FULL")
    monkeypatch.setitem(sys.modules, "vllm.forward_context", NS(get_forward_context=lambda: context))
    runner = NS(input_batch=NS(req_ids=["request"], num_computed_tokens_cpu=[0]),
                requests={"request": NS(prompt_token_ids=[1, 2, 3])},
                discard_request_indices=NS(np=[]), num_discarded_requests=0,
                logits_indices=torch.tensor([2]))
    value = trace.Collector(runner, plan(), tmp_path)
    value.begin(runner, 3, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]))
    yield value, runner, context
    # Bound atexit callback retains no dependency on pytest's removed tmpdir.
    import atexit
    atexit.unregister(value.flush)


def test_forcing_discard_and_prefix_exit_keep_bookkeeping_honest(collector):
    value, runner, _ = collector
    value.context["trace"] = False
    runner.num_discarded_requests = 1
    runner.discard_request_indices.np = [0]
    value.after_sample(sampler([5, 6, 7]), torch.zeros(3, 16))
    assert value.outputs["one"] == []
    runner.num_discarded_requests = 0
    first = sampler([5, 6, 7])
    value.after_sample(first, torch.zeros(3, 16))
    second = sampler([5, 6, 7])
    value.after_sample(second, torch.zeros(3, 16))
    third = sampler([11, 12, -1])
    value.after_sample(third, torch.zeros(3, 16))
    assert value.outputs["one"] == [8, 9]
    assert value.forced_counts["one"] == 2
    assert third.logprobs_tensors == "old-token-scores"


def test_original_sampler_ids_are_saved_before_forced_substitution(collector):
    value, _, _ = collector
    value.after_sample(sampler([5, 6, 7]), torch.zeros(3, 16))
    original = next(r for r in value.records if r["boundary"] == "sampler.original_ids")
    committed = next(r for r in value.records if r["boundary"] == "sampler.committed_ids")
    assert torch.load(value.root / original["tensor"]["path"], weights_only=True).tolist() == [5, 6, 7]
    assert torch.load(value.root / committed["tensor"]["path"], weights_only=True).tolist() == [8, -1, -1]


def test_raw_logits_saved_before_sampler_mutates_them(collector):
    value, _, _ = collector
    logits = torch.arange(16.).reshape(1, 16)
    value.pending_state = NS(sample_hidden_states=torch.ones(1, 6))
    value.before_sample(logits, None)
    logits.fill_(1000)
    row = value.records[0]
    assert row["layer"] == 4 and row["boundary"] == "logits.first"
    saved = torch.load(value.root / row["tensor"]["path"], weights_only=True)
    assert saved.tolist() == list(range(16))
    assert value.records[1]["tensor"]["shape"] == [4]
    assert row["selected_physical_row"] == 2
    assert row["input_token_ids_sha256"] == trace.digest([1, 2, 3])


def test_corrupted_actual_model_input_cannot_claim_matching_prefix(collector):
    value, _, _ = collector
    value.context["ids"][1] = 99
    value.record(0, "decoder_output.last", torch.ones(4),
                 extra=dict(selected_physical_row=2))
    value.before_sample(torch.ones(1, 16), None)
    assert all(row["status"] == "skipped" for row in value.records)
    assert "actual forward IDs" in value.records[0]["reason"]


def test_first_target_prefix_does_not_claim_speculative_suffix_equivalence(collector):
    value, _, _ = collector
    value.context.update(ids=[3, 8, 9], positions=[2, 3, 4])
    value.record(0, "decoder_output.first", torch.ones(4), extra=dict(selected_physical_row=0))
    value.record(0, "decoder_output.last", torch.ones(4), extra=dict(selected_physical_row=2))
    value.record(0, "state.unmapped", torch.ones(4))
    assert value.records[0]["input_token_ids_sha256"] == trace.digest([1, 2, 3])
    assert value.records[1]["input_token_ids_sha256"] == trace.digest([1, 2, 3, 8, 9])
    assert value.records[2]["input_token_ids_sha256"] != value.records[0]["input_token_ids_sha256"]


def test_missing_native_logits_row_mapping_is_explicitly_skipped(collector):
    value, runner, _ = collector
    del runner.logits_indices
    value.before_sample(torch.ones(1, 16), None)
    assert len(value.records) == 2
    assert all(row["status"] == "skipped" for row in value.records)


def test_actual_scheduled_extent_cannot_be_silently_clipped(collector):
    value, runner, _ = collector
    value.active_scheduler = NS(total_num_scheduled_tokens=4)
    with pytest.raises(ValueError, match="exceeds model input storage"):
        value.begin(runner, 4, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]))


def test_warmup_values_without_replay_stamp_are_explicitly_skipped(collector):
    value, _, _ = collector
    buf = trace.LayerBuffer(torch, "cpu", torch.float32, 4)
    buf.observe(torch.arange(12.).reshape(3, 4))
    value.buffers[(0, "decoder_output")] = buf
    buf.stamp.zero_()
    value.end_forward()
    assert value.records[0]["status"] == "skipped"
    assert "execution count 0" in value.records[0]["reason"]


def test_device_extent_not_last_python_shape_labels_replay_rows(collector):
    value, _, _ = collector
    buf = trace.LayerBuffer(torch, "cpu", torch.float32, 4)
    buf.observed_shape = (999, 4)  # stale shape from another warm-up capture
    buf.values.copy_(torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]]))
    buf.stamp.fill_(1)
    buf.extent.fill_(3)
    value.buffers[(0, "decoder_output")] = buf
    value.end_forward()
    rows = value.records[:2]
    assert all(r["status"] == "captured" for r in rows)
    assert rows[0]["input_token_ids_sha256"] == trace.digest([1])
    assert rows[1]["input_token_ids_sha256"] == trace.digest([1, 2, 3])


def test_padding_does_not_get_mislabeled_as_last_valid_row(collector):
    value, _, _ = collector
    buf = trace.LayerBuffer(torch, "cpu", torch.float32, 4)
    buf.observe(torch.zeros(8, 4))
    value.context["padded"] = 8
    value.buffers[(0, "decoder_output")] = buf
    value.end_forward()
    assert value.records[0]["status"] == "captured"
    assert value.records[1]["status"] == "skipped"


def test_unknown_prompt_and_concurrent_cases_fail_before_capture(collector):
    value, runner, _ = collector
    runner.requests["request"].prompt_token_ids = [4, 5]
    with pytest.raises(ValueError, match="do not match"):
        value.begin(runner, 2, torch.tensor([4, 5]), torch.tensor([0, 1]))
    runner.input_batch.req_ids.append("other")
    runner.requests["other"] = NS(prompt_token_ids=[1, 2, 3])
    with pytest.raises(ValueError, match="one real request"):
        value.begin(runner, 2, torch.tensor([4, 5]), torch.tensor([0, 1]))


def _submit_repeat(value, runner, request_id="natural"):
    runner.input_batch.req_ids = [request_id]
    runner.requests = {request_id: NS(prompt_token_ids=[1, 2, 3])}
    value.begin(runner, 3, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]))


def test_natural_repeat_bypasses_force_records_and_output_accumulation(collector):
    value, runner, _ = collector
    value.plan["allow_natural_repeat"] = True
    value.outputs["one"], value.forced_counts["one"] = [8, 9], 2
    _submit_repeat(value, runner)
    assert value.context["natural_repeat"] is True
    for _ in range(2):
        output = sampler([4, 5, 6, 7])
        value.before_sample(torch.zeros(4, 16), None)
        value.after_sample(output, torch.zeros(4, 16))
        assert output.sampled_token_ids.tolist() == [[4, 5, 6, 7]]
        assert output.logprobs_tensors == "old-token-scores"
        _submit_repeat(value, runner)
    assert value.outputs["one"] == [8, 9] and value.forced_counts["one"] == 2
    assert value.records == []
    report = json.loads((value.root / "trace.json").read_text())
    assert report["metadata"]["natural_repeat_cases"] == {"one": "natural"}
    with pytest.raises(ValueError, match="beyond its one natural repeat"):
        _submit_repeat(value, runner, "third")
    runner.requests["third"].prompt_token_ids = [90, 91]
    with pytest.raises(ValueError, match="do not match"):
        value.begin(runner, 2, torch.tensor([90, 91]), torch.tensor([0, 1]))


@pytest.mark.parametrize("outputs,count", [([8], 1), ([8, 10], 2), ([8, 9], 1)])
def test_natural_repeat_requires_verified_complete_forced_prefix(collector, outputs, count):
    value, runner, _ = collector
    value.plan["allow_natural_repeat"] = True
    value.outputs["one"], value.forced_counts["one"] = outputs, count
    with pytest.raises(ValueError, match="complete committed forced prefix"):
        _submit_repeat(value, runner)
    assert value.natural_request_cases == {}


def test_repeat_without_opt_in_still_fails(collector):
    value, runner, _ = collector
    value.outputs["one"], value.forced_counts["one"] = [8, 9], 2
    with pytest.raises(ValueError, match="more than once"):
        _submit_repeat(value, runner)


def test_multiple_prefill_chunks_have_distinct_trace_keys(collector):
    value, runner, _ = collector
    value.record(0, "output", torch.ones(4))
    value.begin(runner, 3, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]))
    value.record(0, "output", torch.ones(4))
    assert [r["boundary"] for r in value.records] == ["output", "output.chunk1"]
    value.flush()
    report = json.loads((value.root / "trace.json").read_text())
    assert report["status"] == "partial"
    assert len(report["expected_keys"]) == 2


def test_complete_trace_requires_forced_ids_selected_logits_and_no_missing_boundaries(collector):
    value, _, _ = collector
    value.outputs["one"] = [8, 9]
    value.forced_counts["one"] = 2
    for step in (0, 1):
        value.context["step"] = step
        value.record(4, "logits.first", torch.ones(16))
    value.flush()
    assert json.loads((value.root / "trace.json").read_text())["status"] == "completed"
    value.outputs["one"][1] = 10
    value.flush()
    assert json.loads((value.root / "trace.json").read_text())["status"] == "partial"
    value.outputs["one"][1] = 9
    value.record(0, "unavailable", reason="missing graph capture")
    value.flush()
    assert json.loads((value.root / "trace.json").read_text())["status"] == "partial"


def test_actual_forward_tokens_are_stored_once_with_hash_reference(collector):
    value, _, _ = collector
    for layer in (0, 3):
        value.record(layer, "decoder_output.first", torch.ones(4), extra=dict(selected_physical_row=0))
    evidence = value.records[0]["forward_evidence"]
    assert value.records[1]["forward_evidence"] == evidence
    assert "actual_forward_token_ids" not in value.records[0]
    saved = json.loads((value.root / evidence["path"]).read_text())
    assert saved["actual_input_token_ids"] == [1, 2, 3]


def test_native_boundary_contract_changes_identity_but_physical_page_does_not(collector):
    value, _, _ = collector
    for label, accepted, page in (("a", 1, 19), ("b", 1, 99), ("c", 4, 19)):
        value.record(0, label, torch.ones(4), extra=dict(selected_physical_row=0,
            physical_page=page, logical_boundary_metadata=dict(accepted_tokens=accepted)))
    a, b, c = value.records
    assert a["logical_metadata_sha256"] == b["logical_metadata_sha256"]
    assert a["logical_metadata_sha256"] != c["logical_metadata_sha256"]


def test_registered_copy_hook_compiles_fullgraph_and_replays_device_stamp():
    class Block(torch.nn.Module):
        def forward(self, x):
            return x * 2

    block = Block()
    buffer = trace.LayerBuffer(torch, "cpu", torch.float32, 4)
    handle = block.register_forward_hook(lambda owner, args, output: buffer.observe(output))
    try:
        compiled = torch.compile(block, backend="eager", fullgraph=True, dynamic=True)
        for n in (3, 8, 3):
            buffer.stamp.zero_()
            value = torch.arange(n*4.).reshape(n, 4)
            result = compiled(value)
            assert torch.equal(result, value*2)
            assert int(buffer.stamp) == 1
            assert int(buffer.extent) == n
            assert torch.equal(buffer.values[0], result[0])
            assert torch.equal(buffer.values[1], result[-1])
    finally:
        handle.remove()


def test_gdn_style_explicit_output_hook_compiles_with_keyword_arguments():
    class InplaceBlock(torch.nn.Module):
        def forward(self, hidden_states, output):
            output.copy_(hidden_states * 3)

    block = InplaceBlock()
    buffer = trace.LayerBuffer(torch, "cpu", torch.float32, 4)
    handle = block.register_forward_hook(lambda owner, args, kwargs, result:
        trace.observe_module_output(buffer, args, kwargs, result, output_argument=True), with_kwargs=True)
    try:
        compiled = torch.compile(block, backend="eager", fullgraph=True)
        inputs, output = torch.arange(12.).reshape(3, 4), torch.empty(3, 4)
        compiled(hidden_states=inputs, output=output)
        assert int(buffer.stamp) == 1
        assert torch.equal(buffer.values[0], inputs[0] * 3)
        assert torch.equal(buffer.values[1], inputs[-1] * 3)
    finally:
        handle.remove()


@pytest.mark.parametrize("keywords", [True, False])
def test_attached_full_attention_captures_explicit_output_on_compiled_calls(monkeypatch, keywords):
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4))

        def forward(self, positions, output, hidden_states):
            output.copy_(hidden_states * self.weight + positions[:, None])

    block = Attention()
    model = NS(named_modules=lambda: [("model.layers.3.self_attn", block)])
    collector = trace.Collector.__new__(trace.Collector)
    collector.runner = NS(get_model=lambda: model,
        model_config=NS(get_hidden_size=lambda: 4, dtype=torch.float32))
    collector.plan = plan()
    collector.buffers, collector.layer_coverage, collector.hooks = {}, {}, []
    collector.flush = lambda: None
    exists = Path.exists
    # Exercise real layer hook selection, isolating unrelated GDN internals.
    monkeypatch.setattr(Path, "exists", lambda p: False if p.name == "service_trace_boundaries.py" else exists(p))
    collector.attach_layers()
    buffer = collector.buffers[(3, "self_attn_output")]
    try:
        compiled = torch.compile(block, backend="eager", fullgraph=True, dynamic=True)
        for n in (1, 8, 1):
            buffer.stamp.zero_()
            inputs = torch.arange(n * 4.).reshape(n, 4)
            original = inputs.clone()
            positions = torch.arange(n)
            output = torch.empty_like(inputs)
            result = (compiled(positions=positions, output=output, hidden_states=inputs)
                      if keywords else compiled(positions, output, inputs))
            expected = original + positions[:, None]
            assert result is None
            assert torch.equal(inputs, original)
            assert torch.equal(output, expected)
            assert int(buffer.stamp) == 1
            assert int(buffer.extent) == n
            assert torch.equal(buffer.values[0], expected[0])
            assert torch.equal(buffer.values[1], expected[-1])
    finally:
        for handle in collector.hooks:
            handle.remove()


def test_pinned_native_async_bookkeeping_derives_one_accepted_token():
    path = Path(__file__).resolve().parents[1] / "references/vllm-ascend/vllm_ascend/worker/model_runner_v1.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NPUModelRunner")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_update_states_after_model_execute")
    # Execute the actual pinned bookkeeping method on CPU tensors, not a copy
    # of its accepted-count formula. No device/kernel execution is claimed.
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    namespace = {"torch": torch}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    copied, events = [], []
    counts = NS(gpu=torch.zeros(1, dtype=torch.int32),
                copy_to_cpu=lambda n: copied.append(n))
    runner = NS(use_async_scheduling=True, speculative_config=NS(), model_config=NS(is_hybrid=True),
                num_accepted_tokens=counts, cache_config=NS(mamba_cache_mode="none"),
                num_accepted_tokens_event=NS(record=lambda: events.append("recorded")))
    output = sampler([4, 5, 6, 7])
    trace.force_one_token(output, 8, discard=False, vocab_size=16)
    namespace["_update_states_after_model_execute"](runner, output.sampled_token_ids, NS())
    assert counts.gpu.tolist() == [1]
    assert copied == [1] and events == ["recorded"]


def test_runner_wrappers_keep_scheduler_and_sample_state_until_native_bookkeeping(collector, monkeypatch):
    value, original, _ = collector
    events = []

    class Runner:
        def load_model(self):
            events.append("model_loaded")

        def _model_forward(self, num_tokens_padded, input_ids=None, positions=None):
            assert self._oscar_service_trace.active_scheduler.total_num_scheduled_tokens == 3
            events.append("target_forward")
            return torch.ones(3, 4)

        def execute_model(self, scheduler_output):
            hidden = self._model_forward(num_tokens_padded=3, input_ids=torch.tensor([1, 2, 3]),
                                         positions=torch.tensor([0, 1, 2]))
            self.execute_model_state = NS(sample_hidden_states=hidden[-1:], logits=torch.arange(16.).reshape(1, 16))

        def _sample(self, logits, spec_decode_metadata):
            events.append("native_sampler")
            logits.fill_(1000)
            return sampler([4, 5, 6, 7])

        def sample_tokens(self, grammar_output=None):
            state, self.execute_model_state = self.execute_model_state, None
            output = self._sample(state.logits, None)
            # Mirrors only the integration ordering. Exact pinned native
            # accepted-count logic has its separate CPU test above.
            self.accepted = int((output.sampled_token_ids != -1).sum())
            events.append("bookkeeping")
            return output

    runner = Runner()
    runner.__dict__.update(original.__dict__)
    value.runner = runner
    monkeypatch.setattr(trace, "Collector", lambda *args: value)
    monkeypatch.setattr(value, "attach_layers", lambda: events.append("hooks_installed"))
    trace.patch_runner(NS(NPUModelRunner=Runner), plan(), value.root)
    runner.load_model()
    runner.execute_model(NS(total_num_scheduled_tokens=3))
    assert value.active_scheduler is None
    output = runner.sample_tokens()
    assert output.sampled_token_ids.tolist() == [[8, -1, -1, -1]]
    assert runner.accepted == 1 and value.pending_state is None
    assert events == ["model_loaded", "hooks_installed", "target_forward", "native_sampler", "bookkeeping"]
    logits = next(row for row in value.records if row["boundary"].startswith("logits.first"))
    assert torch.load(value.root / logits["tensor"]["path"], weights_only=True).tolist() == list(range(16))
    # A second target pass completes this test's two-token forced prefix.
    value.plan["allow_natural_repeat"] = True
    runner.execute_model(NS(total_num_scheduled_tokens=3))
    assert runner.sample_tokens().sampled_token_ids.tolist() == [[9, -1, -1, -1]]
    records_before = len(value.records)
    runner.input_batch.req_ids = ["natural"]
    runner.requests = {"natural": NS(prompt_token_ids=[1, 2, 3])}
    runner.execute_model(NS(total_num_scheduled_tokens=3))
    natural = runner.sample_tokens()
    assert natural.sampled_token_ids.tolist() == [[4, 5, 6, 7]]
    assert natural.logprobs_tensors == "old-token-scores"
    assert runner.accepted == 4 and value.outputs["one"] == [8, 9]
    assert len(value.records) == records_before


def test_completed_prefix_bypasses_all_later_sampler_access(collector):
    value, runner, _ = collector
    value.context["trace"] = False
    for _ in range(2):
        value.after_sample(sampler([5, 6, 7, 8]), torch.zeros(4, 16))
    snapshot = (value.root / "raw-output-token-ids.json").read_bytes()
    for _ in range(1100):
        # No sampled tensor exists: accessing/copying it would fail this test.
        value.after_sample(NS(), None)
    assert value.outputs["one"] == [8, 9]
    assert value.forced_counts["one"] == 2
    assert (value.root / "raw-output-token-ids.json").read_bytes() == snapshot
    value.flush()
    meta = json.loads((value.root / "trace.json").read_text())["metadata"]
    assert meta["completion"]["one"]["captured_prefix_tokens"] == 2
    assert meta["http_completion_tokens"] is None


def test_observe_prefix_caps_storage_without_modifying_sampler(collector):
    value, _, _ = collector
    value.plan["mode"] = "observe"
    value.context["trace"] = False
    output = sampler([5, 6, 7, 8])
    value.after_sample(output, torch.zeros(4, 16))
    assert value.outputs["one"] == [5, 6]
    assert output.sampled_token_ids.tolist() == [[5, 6, 7, 8]]
    assert output.logprobs_tensors == "old-token-scores"
