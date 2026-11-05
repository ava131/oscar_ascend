"""Archive #163/#174/#180/#181/#182: native text embeddings and phase isolation.

Execute the pinned native preprocessing AST on CPU tensors. These are source
contract and observer tests, not NPU graph or model quality acceptance.
"""
import ast
import atexit
from contextlib import nullcontext
import functools
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from tools import service_trace_runtime as trace


ROOT = Path(__file__).resolve().parents[1]


def load_native_class(relative, name, methods, namespace, base=None):
    """Compile the actual methods in their class so zero-arg super stays real."""
    path = ROOT / relative
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    cls.decorator_list, cls.keywords = [], []
    cls.bases = [ast.Name(id=base, ctx=ast.Load())] if base else []
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


@pytest.fixture
def native_runner(monkeypatch, tmp_path):
    namespace = {"torch": torch, "get_pp_group": lambda: NS(is_first_rank=True)}
    load_native_class("references/vllm/vllm/v1/worker/gpu_model_runner.py", "GPUModelRunner",
                      {"_preprocess", "_prepare_mm_inputs"}, namespace)
    cls = load_native_class("references/vllm-ascend/vllm_ascend/worker/model_runner_v1.py", "NPUModelRunner",
                             {"_preprocess"}, namespace, "GPUModelRunner")
    forward_context = NS(num_actual_tokens=0, cudagraph_runtime_mode="FULL")
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: 0))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", NS(get_forward_context=lambda: forward_context))
    prompt = list(range(20570))
    plan = dict(mode="force", cases=[dict(case="long", prompt_token_ids=prompt, forced_token_ids=[8, 9])],
                max_steps=2, selected_steps=[0, 1], layer_ids=[0], max_tensor_elements=4)
    calls = []

    def model_forward(self, num_tokens_padded, input_ids=None, positions=None,
                      intermediate_tensors=None, inputs_embeds=None, **model_kwargs):
        return inputs_embeds if inputs_embeds is not None else torch.zeros(num_tokens_padded, 4)

    @functools.wraps(model_forward)
    def spy_forward(self, *args, **kwargs):
        calls.append((args, kwargs))
        return model_forward(self, *args, **kwargs)

    def execute_model(self, scheduler_output, *, padded=None, keyword_forward=False):
        padded = scheduler_output.total_num_scheduled_tokens if padded is None else padded
        ids, embeds, positions, intermediate, kwargs, _ = self._preprocess(scheduler_output, padded)
        self.last_preprocess = (ids, embeds, positions, intermediate, kwargs)
        if keyword_forward:
            return self._model_forward(num_tokens_padded=padded, input_ids=ids, positions=positions,
                intermediate_tensors=intermediate, inputs_embeds=embeds, **kwargs)
        return self._model_forward(padded, ids, positions, intermediate, embeds, **kwargs)

    cls.load_model = lambda self: None
    cls._model_forward, cls.execute_model = spy_forward, execute_model
    cls._sample = lambda self, logits, spec_decode_metadata: NS(
        sampled_token_ids=torch.tensor([[4, 5, -1, -1]]), logprobs_tensors="original")
    cls.sample_tokens = lambda self: None
    runner = cls()
    runner.input_batch = NS(req_ids=["numeric"], num_computed_tokens_cpu=[0])
    runner.requests = {"numeric": NS(prompt_token_ids=prompt, mm_features=[], prompt_embeds=None)}
    runner.input_ids = NS(gpu=torch.empty(16384, dtype=torch.int64), cpu=torch.full((16384,), 99))
    runner.inputs_embeds = NS(gpu=torch.empty(16384, 4))
    runner.positions = torch.arange(16384)
    runner.pcp_size = runner.dcp_size = 1
    runner.vllm_config = NS(parallel_config=NS(pipeline_parallel_size=1))
    runner.model_config = NS(is_encoder_decoder=False)
    runner.supports_mm_inputs, runner.enable_prompt_embeds = True, False
    runner.uses_mrope, runner.uses_xdrope_dim = False, 0
    runner.encoder_cache = {}
    runner.maybe_get_ec_connector_output = lambda *args, **kwargs: nullcontext(None)
    runner._execute_mm_encoder = lambda scheduler: None
    runner._gather_mm_embeddings = lambda scheduler: ([], None)
    runner._init_model_kwargs = lambda: {}
    runner._extract_mm_kwargs = lambda scheduler: {}
    runner.embedding_reads = []

    def embed(ids, **kwargs):
        assert kwargs == {"multimodal_embeddings": [], "is_multimodal": None}
        runner.embedding_reads.append(ids.clone())
        return ids.to(torch.float32).reshape(-1, 1).expand(-1, 4)

    runner.model = NS(requires_raw_input_tokens=False, embed_input_ids=embed)
    runner.discard_request_indices, runner.num_discarded_requests = NS(np=[]), 0
    runner.logits_indices = torch.tensor([0])
    collector = trace.Collector(runner, plan, tmp_path)
    monkeypatch.setattr(trace, "Collector", lambda *args: collector)
    monkeypatch.setattr(collector, "attach_layers", collector.flush)
    trace.patch_runner(NS(NPUModelRunner=cls), plan, tmp_path)
    runner.load_model()
    yield runner, collector, forward_context, calls
    atexit.unregister(collector.flush)


def schedule(n, *req_ids):
    return NS(total_num_scheduled_tokens=n, num_scheduled_tokens={name: n for name in req_ids or ("numeric",)},
              scheduled_encoder_inputs={})


def set_staging(runner, ids, start):
    runner.input_ids.gpu.fill_(999)
    runner.input_ids.gpu[:len(ids)].copy_(torch.tensor(ids))
    runner.positions.copy_(torch.arange(start, start + len(runner.positions)))
    runner.input_batch.num_computed_tokens_cpu[0] = start


def test_native_text_embedding_source_contract_is_verified(native_runner):
    runner, collector, _, _ = native_runner
    proof = collector.input_adapter
    assert proof["text_embedding_source_contract"] == "verified"
    assert "inputs_embeds" in proof["forward"]["signature"]
    for name in trace._TEXT_EMBEDDING_BODIES:
        assert proof["preprocess_methods"][name]["source_sha256"]
        assert proof["preprocess_methods"][name]["body_sha256"] == trace._TEXT_EMBEDDING_BODIES[name]


@pytest.mark.parametrize("keywords", [False, True])
def test_forward_wrapper_preserves_argument_identity_and_call_form(native_runner, keywords):
    runner, collector, _, calls = native_runner
    set_staging(runner, [0, 1, 2], 0)
    result = runner.execute_model(schedule(3), keyword_forward=keywords)
    ids, embeds, positions, intermediate, _ = runner.last_preprocess
    args, kwargs = calls[-1]
    assert ids is None and result is embeds
    if keywords:
        assert args == ()
        assert kwargs["input_ids"] is ids and kwargs["inputs_embeds"] is embeds
        assert kwargs["positions"] is positions and kwargs["intermediate_tensors"] is intermediate
    else:
        assert kwargs == {} and args[0] == 3
        assert args[1] is ids and args[2] is positions and args[3] is intermediate and args[4] is embeds
    assert collector.context["ids"] == [0, 1, 2]
    assert runner.input_ids.cpu[:3].tolist() == [99, 99, 99]


def test_20570_text_prompt_two_native_chunks_then_mtp_decode(native_runner):
    runner, collector, _, _ = native_runner
    prompt = collector.plan["cases"][0]["prompt_token_ids"]
    set_staging(runner, prompt[:16384], 0)
    runner.num_discarded_requests, runner.discard_request_indices.np = 1, [0]
    runner.execute_model(schedule(16384))
    first_context = collector.context
    assert first_context["ids"] == prompt[:16384]
    assert first_context["positions"] == list(range(16384))
    assert first_context["logical"]["actual_tokens"] == 16384
    assert first_context["phase"] == "prefill"
    assert runner._sample(torch.ones(1, 16), None).sampled_token_ids.tolist() == [[4, 5, -1, -1]]
    assert collector.outputs["long"] == []

    set_staging(runner, prompt[16384:], 16384)
    runner.num_discarded_requests = 0
    runner.execute_model(schedule(4186), padded=4188, keyword_forward=True)
    assert collector.context["ids"] == prompt[16384:]
    assert collector.context["positions"] == list(range(16384, 20570))
    assert collector.context["phase_occurrence"] == 1
    assert collector.context["logical"]["padded_tokens"] == 4188
    assert runner._sample(torch.ones(1, 16), None).sampled_token_ids.tolist() == [[8, -1, -1, -1]]
    assert collector.outputs["long"] == [8]

    set_staging(runner, [8, 12, 13, 14], 20570)
    runner.execute_model(schedule(4))
    assert collector.context["phase"] == "decode"
    assert collector.context["ids"] == [8, 12, 13, 14]
    assert collector.context["positions"] == [20570, 20571, 20572, 20573]
    collector.record(0, "exact_target", torch.ones(4), extra=dict(selected_physical_row=0))
    assert collector.records[-1]["input_token_ids_sha256"] == trace.digest(prompt + [8])
    assert runner._sample(torch.ones(1, 16), None).sampled_token_ids.tolist() == [[9, -1, -1, -1]]
    assert collector.outputs["long"] == [8, 9]
    assert [x.tolist() for x in runner.embedding_reads] == [prompt[:16384], prompt[16384:], [8, 12, 13, 14]]
    evidence = json.loads((collector.root / collector.context["forward_evidence"]["path"]).read_text())
    assert evidence["token_source"] == "native_preprocess.runner.input_ids.gpu"


def test_bad_extent_reports_all_shapes_without_clamping(native_runner):
    runner, collector, _, _ = native_runner
    set_staging(runner, list(range(16384)), 0)
    with pytest.raises(ValueError, match="exceeds model input storage"):
        runner.execute_model(schedule(16385), padded=16384)
    report = json.loads((collector.root / "trace.json").read_text())
    observed = report["metadata"]["last_input_diagnostic"]
    assert observed["scheduled_tokens"] == 16385 and observed["padded_tokens"] == 16384
    assert observed["input_ids"] is None
    assert observed["inputs_embeds"]["shape"] == [16384, 4]
    assert observed["staging_ids"]["shape"] == [16384]
    assert observed["positions"]["shape"] == [16384]
    assert json.loads((collector.root / observed["path"]).read_text())["scheduled_tokens"] == 16385
    assert report["status"] == "failed" and collector.context is None


@pytest.mark.parametrize("reason", ["source", "clone", "pcp", "dcp", "pp", "mm", "prompt_embeds", "unknown_mm", "wrong_step"])
def test_ambiguous_embedding_provenance_is_rejected(native_runner, reason):
    runner, collector, _, _ = native_runner
    set_staging(runner, [0, 1, 2], 0)
    scheduler = schedule(3)
    collector.start_execute(scheduler)
    ids, embeds, positions, intermediate, _, _ = runner._preprocess(scheduler, 3)
    if reason == "source":
        collector.input_adapter["text_embedding_source_contract"] = "unsupported"
    elif reason == "clone":
        embeds = embeds.clone()
    elif reason in {"pcp", "dcp"}:
        setattr(runner, reason + "_size", 2)
    elif reason == "pp":
        runner.vllm_config.parallel_config.pipeline_parallel_size = 2
    elif reason == "mm":
        runner.requests["numeric"].mm_features = [object()]
    elif reason == "prompt_embeds":
        runner.requests["numeric"].prompt_embeds = torch.ones(3, 4)
    elif reason == "unknown_mm":
        del runner.requests["numeric"].mm_features
    elif reason == "wrong_step":
        collector.active_scheduler = schedule(3)
    with pytest.raises(ValueError):
        runner._model_forward(3, ids, positions, intermediate, embeds)
    assert collector.last_input_diagnostic is not None
    assert collector.context is None
    assert json.loads((collector.root / "trace.json").read_text())["status"] == "failed"


def write_phase(path, phase, epoch):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(phase=phase, epoch=epoch)))
    temporary.replace(path)


def test_ordinary_unknown_concurrent_requests_bypass_capture_and_force_before_numerical(native_runner, tmp_path):
    runner, collector, _, calls = native_runner
    phase_file = tmp_path / "controller.json"
    collector.plan["phase_file"] = str(phase_file)
    write_phase(phase_file, "ordinary", 0)
    runner.input_batch.req_ids = ["ordinary-a", "ordinary-b"]
    runner.requests = {name: NS(prompt_token_ids=None) for name in runner.input_batch.req_ids}
    set_staging(runner, [99, 98, 97], 0)
    runner.execute_model(schedule(3, "ordinary-a", "ordinary-b"))
    ordinary_output = runner._sample(torch.ones(2, 16), None)
    assert ordinary_output.sampled_token_ids.tolist() == [[4, 5, -1, -1]]
    assert ordinary_output.logprobs_tensors == "original"
    assert collector.context is None and collector.records == [] and collector.request_cases == {}
    assert collector.forced_counts == {} and collector.outputs == {} and collector.input_observation_count == 0
    assert len(calls) == 1 and collector.preprocessed_inputs is None
    report = json.loads((collector.root / "trace.json").read_text())
    assert report["metadata"]["ordinary_request_ids"] == ["ordinary-a", "ordinary-b"]
    assert report["metadata"]["phase_observations"] == [dict(phase="ordinary", epoch=0)]

    # Start a distinct numerical request; ordinary IDs never enter case maps.
    write_phase(phase_file, "numerical", 1)
    runner.input_batch.req_ids = ["numeric"]
    runner.requests = {"numeric": NS(prompt_token_ids=collector.plan["cases"][0]["prompt_token_ids"],
                                     mm_features=[], prompt_embeds=None)}
    set_staging(runner, [0, 1, 2], 0)
    runner.execute_model(schedule(3))
    assert runner._sample(torch.ones(1, 16), None).sampled_token_ids.tolist() == [[8, -1, -1, -1]]
    assert collector.request_cases == {"long": "numeric"}
    assert collector.outputs == {"long": [8]}
    # Failure must preserve the completed ordinary stage's rank-bound receipt.
    set_staging(runner, list(range(16384)), 0)
    with pytest.raises(ValueError):
        runner.execute_model(schedule(16385), padded=16384)
    report = json.loads((collector.root / "trace.json").read_text())
    assert report["metadata"]["ordinary_request_ids"] == ["ordinary-a", "ordinary-b"]
    assert report["metadata"]["phase_observations"][-1] == dict(phase="numerical", epoch=1)


@pytest.mark.parametrize("control", [{"phase": "wrong", "epoch": 0}, {"phase": "ordinary", "epoch": True},
                                    {"phase": "ordinary", "epoch": -1}, {"phase": "ordinary"}])
def test_invalid_phase_never_enters_native_execute(native_runner, tmp_path, control):
    runner, collector, _, calls = native_runner
    path = tmp_path / "phase.json"
    path.write_text(json.dumps(control))
    collector.plan["phase_file"] = str(path)
    with pytest.raises(ValueError, match="phase/epoch"):
        runner.execute_model(schedule(3))
    assert calls == [] and collector.context is None


def test_phase_change_requires_epoch_and_request_completion(native_runner, tmp_path):
    runner, collector, _, calls = native_runner
    path = tmp_path / "phase.json"
    collector.plan["phase_file"] = str(path)
    write_phase(path, "ordinary", 2)
    collector.start_execute(schedule(3, "still-running"))
    write_phase(path, "numerical", 2)
    with pytest.raises(ValueError, match="epoch"):
        runner.execute_model(schedule(3))
    write_phase(path, "numerical", 1)
    with pytest.raises(ValueError, match="epoch"):
        runner.execute_model(schedule(3))
    write_phase(path, "numerical", 3)
    with pytest.raises(ValueError, match="ordinary request still scheduled"):
        runner.execute_model(schedule(3, "still-running"))
    assert calls == []


def test_phase_file_missing_is_not_an_ordinary_fallback(native_runner, tmp_path):
    runner, collector, _, calls = native_runner
    collector.plan["phase_file"] = str(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        runner.execute_model(schedule(3))
    assert calls == []
