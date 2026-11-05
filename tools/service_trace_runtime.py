"""Archive #163/#174/#180/#181/#182: opt-in, bounded service numerical observation.

Imported by an isolated diagnostic bootstrap, never the production entry point.
Runner seams stay outside target graph execution. Module copies must actually
replay (device stamps are checked); an absent hook is reported, not guessed.
Forced mode changes sampled IDs after sampling and before native bookkeeping.
It is an interventional prefix test, not a natural generation/quality run.
"""
from __future__ import annotations

import atexit
import ast
import functools
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import re
import sys
import textwrap


TARGET = "vllm_ascend.worker.model_runner_v1"

# Reviewed native method bodies, not whole-file/version guesses. In this
# contract NPU preprocessing delegates to GPU preprocessing when PCP == 1.
# GPU preprocessing embeds its current device ID staging buffer even for a
# text-only request on a multimodal-capable model. Unknown bodies remain
# unsupported for numerical embedding provenance; ordinary HTTP is unaffected.
_TEXT_EMBEDDING_BODIES = {
    "NPUModelRunner._preprocess": "9a1e6979bf7431b3c4614470a043158a040ac5e9d621607b575eb06e00f0c86b",
    "GPUModelRunner._preprocess": "27db1f4501e11dd24079d9a87d3da72567dd896e84962122b994cbb8038845c9",
    "GPUModelRunner._prepare_mm_inputs": "d0112e86811c658645dc18e87acfc88e49b4c86ce2853651b7d475a371430c7e",
}


def _semantic_ast(value):
    # Archive #180: ast.dump changes empty optional fields across Python
    # versions. Only nonempty semantic fields contribute to source contracts.
    if isinstance(value, ast.AST):
        return {"kind": type(value).__name__, **{
            key: _semantic_ast(item) for key, item in ast.iter_fields(value)
            if item is not None and item != []}}
    if isinstance(value, list):
        return [_semantic_ast(item) for item in value]
    return value


def _method_source(method):
    record = dict(signature=str(inspect.signature(method)))
    try:
        source = textwrap.dedent(inspect.getsource(method))
        node = ast.parse(source).body[0]
        record.update(source_path=inspect.getsourcefile(method),
                      source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                      body_sha256=digest(_semantic_ast(node.body)))
    except (OSError, TypeError, SyntaxError, AttributeError) as error:
        record["source_error"] = f"{type(error).__name__}: {error}"
    return record


def forward_input_adapter(cls, original_forward):
    """Attest supported seams without importing another model/backend."""
    methods = {}
    for owner in cls.__mro__:
        for name in ("_preprocess", "_prepare_mm_inputs"):
            if name in owner.__dict__:
                methods[f"{owner.__name__}.{name}"] = _method_source(owner.__dict__[name])
    verified = all(methods.get(name, {}).get("body_sha256") == expected
                   for name, expected in _TEXT_EMBEDDING_BODIES.items())
    return dict(schema_version=1, forward=_method_source(original_forward),
                preprocess_methods=methods,
                text_embedding_source_contract="verified" if verified else "unsupported",
                source_contract="native_text_embedding_staging_v1",
                scope="argument binding and native preprocessing source; device execution is separately observed")


def tensor_description(value):
    if value is None:
        return None
    return dict(type=type(value).__name__,
                shape=list(value.shape) if hasattr(value, "shape") else None,
                dtype=str(getattr(value, "dtype", "unknown")),
                device=str(getattr(value, "device", "unknown")))


def _same_staging_view(value, staging, count):
    return (value is not None and staging is not None and value.ndim == staging.ndim
            and tuple(value.shape) == (count, *staging.shape[1:])
            and value.device == staging.device and value.dtype == staging.dtype
            and value.data_ptr() == staging.data_ptr() and value.stride() == staging.stride())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def runtime_identity():
    """Hash already imported module sources once; never import a backend here."""
    origins = {}
    for name in ("oscar_ascend", "oscar_ascend.plugin", "oscar_ascend.runtime",
                 "oscar_ascend.integration.official_math", "vllm", "vllm_ascend", TARGET,
                 "vllm_ascend.ops.gdn"):
        module = sys.modules.get(name)
        if module is None:
            origins[name] = dict(status="not_loaded")
            continue
        path = getattr(module, "__file__", None)
        record = dict(status="loaded", version=str(getattr(module, "__version__", "unknown")))
        if path:
            source = Path(path).resolve()
            record["path"] = str(source)
            try:
                with source.open("rb") as stream:
                    record["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError as error:
                record["source_error"] = f"{type(error).__name__}: {error}"
        origins[name] = record
    plugin = sys.modules.get("oscar_ascend.plugin")
    return dict(oscar_enabled=os.environ.get("OSCAR_ENABLED") == "1",
                oscar_enabled_environment=os.environ.get("OSCAR_ENABLED"),
                oscar_plugin_enabled=getattr(plugin, "_enabled", None),
                module_origins=origins,
                identity_scope="imported Python source and enable flag; not loaded rotation tensor attestation")


def validate_plan(value):
    if value.get("mode") not in {"observe", "force"}:
        raise ValueError("trace mode must be observe or force")
    if type(value.get("allow_natural_repeat", False)) is not bool:
        raise ValueError("allow_natural_repeat must be a boolean")
    if value.get("allow_natural_repeat", False) and value["mode"] != "force":
        raise ValueError("natural repeat requires a verified forced-prefix pass")
    if "phase_file" in value and (not isinstance(value["phase_file"], str)
                                   or not value["phase_file"] or not Path(value["phase_file"]).is_absolute()):
        raise ValueError("phase_file must be an explicit absolute path")
    cases = value.get("cases", [])
    if not 1 <= len(cases) <= 8:
        raise ValueError("trace requires one to eight cases")
    names, prompts = set(), set()
    for case in cases:
        name, ids = case.get("case"), case.get("prompt_token_ids")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("unique case names required")
        if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("actual prompt token IDs required")
        key = digest(ids)
        if key in prompts:
            raise ValueError("duplicate prompt token IDs")
        names.add(name)
        prompts.add(key)
        forced = case.get("forced_token_ids", [])
        if value["mode"] == "force" and (not forced or any(type(x) is not int or x < 0 for x in forced)):
            raise ValueError("forced mode requires an explicit nonempty token prefix per case")
    if type(value.get("max_steps", 128)) is not int or not 1 <= value.get("max_steps", 128) <= 1024:
        raise ValueError("max_steps must be in 1..1024")
    steps = value.get("selected_steps", [])
    if not steps or len(set(steps)) != len(steps) or any(type(x) is not int or not 0 <= x < value.get("max_steps", 128)
           for x in steps):
        raise ValueError("selected steps outside trace budget")
    if type(value.get("max_tensor_elements", 4096)) is not int or not 1 <= value.get("max_tensor_elements", 4096) <= 16384:
        raise ValueError("invalid bounded tensor extent")
    layers = value.get("layer_ids", [])
    if not layers or len(set(layers)) != len(layers) or any(type(x) is not int or x < 0 for x in layers):
        raise ValueError("unique nonnegative layer IDs required")
    return value


def force_one_token(output, token, *, discard, vocab_size):
    """Keep one target token, rejecting all speculative extras before bookkeeping.

    Native code derives accepted counts from nonnegative sampled IDs. Original
    logprob tensors cannot describe substituted IDs and must not be published.
    """
    if discard:
        return False
    ids = output.sampled_token_ids
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
        raise ValueError("forced diagnostic supports exactly one sampler row")
    if type(token) is not int or not 0 <= token < vocab_size:
        raise ValueError("forced token outside vocabulary")
    output.logprobs_tensors = None
    ids.fill_(-1)
    ids[0, 0] = token
    return True


def first_tensor(value):
    if hasattr(value, "detach") and hasattr(value, "shape"):
        return value
    if isinstance(value, (tuple, list)):
        return next((x for x in (first_tensor(v) for v in value) if x is not None), None)
    return None


class LayerBuffer:
    """Fixed storage used by hooks during both capture and replay."""
    def __init__(self, torch, device, dtype, width):
        self.values = torch.empty((2, width), dtype=dtype, device=device)
        self.stamp = torch.zeros((), dtype=torch.int64, device=device)
        self.extent = torch.zeros((), dtype=torch.int64, device=device)
        self.width = width
        self.observed_shape = None

    def observe(self, output):
        tensor = first_tensor(output)
        if tensor is None or tensor.ndim != 2 or tensor.shape[0] < 1 or tensor.shape[1] < self.width:
            return
        # Two physical rows; the host only labels a last-valid row if the
        # captured extent has no padding/sequence-parallel mismatch.
        self.values[0].copy_(tensor[0, :self.width])
        self.values[1].copy_(tensor[-1, :self.width])
        self.stamp.add_(1)
        self.extent.fill_(tensor.shape[0])
        self.observed_shape = tuple(tensor.shape)


def observe_module_output(buffer, args, kwargs, result, *, output_argument=False):
    # Native GDN(hidden_states, output) and Ascend full attention
    # (positions, output, hidden_states) write explicit output and return None.
    # In both pinned signatures output is the second positional argument.
    if result is None and output_argument:
        result = kwargs.get("output") if "output" in kwargs else args[1] if len(args) > 1 else None
    buffer.observe(result)


class Collector:
    def __init__(self, runner, plan, root):
        from vllm.distributed import get_tensor_model_parallel_rank
        self.runner, self.plan = runner, validate_plan(plan)
        self.rank = int(get_tensor_model_parallel_rank())
        self.root = Path(root) / f"rank-{self.rank}-pid-{os.getpid()}"
        self.root.mkdir(parents=True, exist_ok=False)
        self.cases = {digest(c["prompt_token_ids"]): c for c in plan["cases"]}
        self.outputs, self.request_cases = {}, {}
        self.natural_request_cases = {}
        self.records, self.expected, self.errors, self.buffers, self.hooks = [], [], [], {}, []
        self.context = None
        self.index = 0
        self.forward_index = 0
        self.layer_coverage = {}
        self.forced_counts = {}
        self.phase_counts = {}
        self.boundary_observers = []
        self.boundary_coverage = {}
        self.pending_state = None
        self.active_scheduler = None
        self.control_phase = "numerical" if "phase_file" not in plan else None
        self.control_epoch = None
        self.phase_observations = []
        self.ordinary_request_ids = set()
        self.preprocessed_inputs = None
        self.input_adapter = {}
        self.input_observation_count = 0
        self.last_input_diagnostic = None
        self.identity = runtime_identity()
        atexit.register(self.flush)
        self.flush()

    def forced_prefix_verified(self, case):
        budget, name = self.plan.get("max_steps", 128), case["case"]
        forced, outputs = case.get("forced_token_ids", []), self.outputs.get(name, [])
        return (len(forced) >= budget and len(outputs) >= budget
                and self.forced_counts.get(name, 0) == budget and outputs[:budget] == forced[:budget])

    def flush(self):
        budget = self.plan.get("max_steps", 128)
        completion = {}
        for case in self.plan["cases"]:
            name = case["case"]
            outputs = self.outputs.get(name, [])
            sampled = sorted({r["step"] for r in self.records if r["case"] == name
                and r["status"] == "captured" and r["boundary"].split(".chunk")[0] == "logits.first"})
            prefix_ok = self.plan["mode"] != "force" or self.forced_prefix_verified(case)
            completion[name] = dict(captured_prefix_tokens=len(outputs), forced_prefix_verified=prefix_ok,
                logits_steps=sampled, missing_logits_steps=sorted(set(self.plan.get("selected_steps", []))-set(sampled)),
                status="completed" if len(outputs) >= budget and prefix_ok
                    and set(self.plan.get("selected_steps", [])).issubset(sampled) else "partial")
        skipped = sum(r["status"] == "skipped" for r in self.records)
        complete = bool(self.records) and not skipped and all(c["status"] == "completed" for c in completion.values())
        report = dict(schema_version=1, status="failed" if self.errors else "completed" if complete else "partial",
            metadata=dict(**self.identity, rank=self.rank, pid=os.getpid(), mode=self.plan["mode"],
                scope="bounded diagnostic; forced IDs reject speculative extras; not quality acceptance",
                layer_capture="device copies installed before warmup; stamps verified at execution",
                selected_rows="first physical row; last physical row only when extent equals actual tokens",
                layer_coverage=self.layer_coverage, errors=self.errors,
                boundary_coverage=self.boundary_coverage,
                completion=completion, skipped_records=skipped,
                allow_natural_repeat=self.plan.get("allow_natural_repeat", False),
                natural_repeat_cases=self.natural_request_cases,
                ordinary_request_ids=sorted(self.ordinary_request_ids),
                ordinary_request_scope="scheduled worker request IDs observed while capture and forcing are bypassed",
                phase_observations=self.phase_observations,
                forward_input_adapter=self.input_adapter,
                input_observation_count=self.input_observation_count,
                last_input_diagnostic=self.last_input_diagnostic,
                natural_repeat_scope="one later request per case bypasses forcing and numerical recording; HTTP completion verified by caller",
                raw_output_token_ids=self.outputs, forced_counts=self.forced_counts,
                raw_output_snapshot_scope="bounded worker sampled prefix only; not emitted HTTP output; legacy raw_output_token_ids key retained",
                capture_limit=budget, http_completion_tokens=None,
                planned_forced_prefix_lengths={c["case"]: min(len(c.get("forced_token_ids", [])),
                                                              self.plan.get("max_steps", 128))
                                               for c in self.plan["cases"]},
                final_layer_coverage="sample_hidden_states at target-logit rows",
                gdn_state_coverage=self.boundary_coverage.get("gdn", "not_captured"),
                oscar_internal_coverage=self.boundary_coverage.get("oscar", "not_captured")),
            expected_keys=self.expected, records=self.records)
        temporary = self.root / "trace.json.tmp"
        temporary.write_text(json.dumps(report, sort_keys=True, allow_nan=False))
        temporary.replace(self.root / "trace.json")

    def fail(self, error):
        self.errors.append(f"{type(error).__name__}: {error}")
        self.flush()

    def start_execute(self, scheduler_output):
        """Read the controller gate once, before any model or sampler work.

        The controller atomically changes this file only after its preceding
        HTTP stage completed. A missing/invalid file is never treated as an
        ordinary request. The selected phase persists through sample_tokens.
        """
        self.context = None
        self.preprocessed_inputs = None
        path = self.plan.get("phase_file")
        if path is not None:
            control = json.loads(Path(path).read_bytes())
            if (not isinstance(control, dict) or set(control) != {"phase", "epoch"}
                    or control["phase"] not in {"ordinary", "numerical"}
                    or type(control["epoch"]) is not int or control["epoch"] < 0):
                raise ValueError("invalid controller phase/epoch")
            phase, epoch = control["phase"], control["epoch"]
            if self.control_epoch is not None and (epoch < self.control_epoch
                    or (epoch == self.control_epoch and phase != self.control_phase)):
                raise ValueError("controller phase epoch regressed or changed without an epoch advance")
            if self.control_epoch != epoch:
                self.phase_observations.append(dict(phase=phase, epoch=epoch))
            self.control_phase, self.control_epoch = phase, epoch
            scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
            if not isinstance(scheduled, dict):
                raise ValueError("phase isolation requires actual scheduled request IDs")
            req_ids = set(scheduled)
            if any(not isinstance(req_id, str) or not req_id for req_id in req_ids):
                raise ValueError("invalid scheduled worker request ID")
            if phase == "ordinary":
                # No prompt matching, single-request assumption, forced output,
                # or numerical capture applies to the ordinary AIS stage.
                self.ordinary_request_ids.update(req_ids)
            elif req_ids & self.ordinary_request_ids:
                raise ValueError("ordinary request still scheduled after numerical phase transition")
            self.flush()
        self.active_scheduler = scheduler_output

    def observe_preprocess(self, scheduler, padded, result):
        if self.control_phase != "numerical":
            return
        # Native _preprocess returns exactly these six values. Keep references
        # to the returned tensors and device staging, never reconstructed IDs.
        self.preprocessed_inputs = dict(scheduler=scheduler, padded=padded,
            result=result, ids=getattr(getattr(self.runner, "input_ids", None), "gpu", None),
            embeds=getattr(getattr(self.runner, "inputs_embeds", None), "gpu", None))

    def observe_input_form(self, runner, padded, input_ids, positions, inputs_embeds, intermediate_tensors, real):
        parallel = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
        config = getattr(runner, "model_config", None)
        diagnostic = dict(index=self.input_observation_count, request_ids=real,
            control_phase=self.control_phase, epoch=self.control_epoch,
            padded_tokens=padded,
            scheduled_tokens=getattr(self.active_scheduler, "total_num_scheduled_tokens", None),
            per_request_scheduled_tokens=getattr(self.active_scheduler, "num_scheduled_tokens", None),
            input_ids=tensor_description(input_ids), positions=tensor_description(positions),
            inputs_embeds=tensor_description(inputs_embeds), intermediate_tensors_present=intermediate_tensors is not None,
            staging_ids=tensor_description(getattr(getattr(runner, "input_ids", None), "gpu", None)),
            staging_embeds=tensor_description(getattr(getattr(runner, "inputs_embeds", None), "gpu", None)),
            pcp_size=getattr(runner, "pcp_size", None), dcp_size=getattr(runner, "dcp_size", None),
            pipeline_parallel_size=getattr(parallel, "pipeline_parallel_size", None),
            supports_mm_inputs=getattr(runner, "supports_mm_inputs", None),
            enable_prompt_embeds=getattr(runner, "enable_prompt_embeds", None),
            is_encoder_decoder=getattr(config, "is_encoder_decoder", None))
        evidence = self.root / f"input-form-{self.input_observation_count:06d}.json"
        self.input_observation_count += 1
        evidence.write_text(json.dumps(diagnostic, separators=(",", ":"), allow_nan=False))
        self.last_input_diagnostic = dict(diagnostic, path=evidence.name)

    def resolve_input_ids(self, runner, input_ids, positions, inputs_embeds, intermediate_tensors, request, n, padded):
        if input_ids is not None:
            return input_ids, "forward.input_ids"
        # This is a supported input form, not a fallback for invalid/short IDs.
        # It is intentionally unavailable for arbitrary soft/multimodal inputs.
        if self.input_adapter.get("text_embedding_source_contract") != "verified":
            raise ValueError("text-derived embeddings require verified native preprocessing source")
        parallel = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
        if (getattr(runner, "pcp_size", None) != 1 or getattr(runner, "dcp_size", None) != 1
                or getattr(parallel, "pipeline_parallel_size", None) != 1
                or intermediate_tensors is not None):
            raise ValueError("embedding token provenance does not support context/pipeline parallel handoff")
        if (getattr(runner, "supports_mm_inputs", None) is not True
                or getattr(runner, "enable_prompt_embeds", None) is not False
                or getattr(getattr(runner, "model_config", None), "is_encoder_decoder", None) is not False
                or getattr(request, "prompt_embeds", None) is not None
                or getattr(request, "mm_features", None) != []
                or getattr(self.active_scheduler, "scheduled_encoder_inputs", None) != {}):
            raise ValueError("embedding token provenance requires a verified text-only request")
        prepared = self.preprocessed_inputs
        if (prepared is None or prepared["scheduler"] is not self.active_scheduler
                or prepared["padded"] != padded or not isinstance(prepared["result"], tuple)
                or len(prepared["result"]) != 6 or prepared["result"][0] is not None
                or prepared["result"][1] is not inputs_embeds
                or prepared["result"][2] is not positions or prepared["result"][3] is not None):
            raise ValueError("embeddings do not bind to this execute call's native preprocessing result")
        staging_ids = getattr(getattr(runner, "input_ids", None), "gpu", None)
        staging_embeds = getattr(getattr(runner, "inputs_embeds", None), "gpu", None)
        if (staging_ids is not prepared["ids"] or staging_embeds is not prepared["embeds"]
                or not _same_staging_view(inputs_embeds, staging_embeds, padded)):
            raise ValueError("embeddings do not match current native device staging storage")
        if (staging_ids is None or staging_ids.ndim != 1 or inputs_embeds.ndim != 2
                or positions is None or staging_ids.device != inputs_embeds.device
                or positions.device != inputs_embeds.device or n > staging_ids.shape[0]
                or n > inputs_embeds.shape[0]):
            raise ValueError("actual scheduled token extent exceeds model input storage or devices differ")
        return staging_ids, "native_preprocess.runner.input_ids.gpu"

    def attach_layers(self):
        import torch
        model = self.runner.get_model()
        wanted = set(self.plan["layer_ids"])
        width = min(self.plan.get("max_tensor_elements", 4096),
                    int(self.runner.model_config.get_hidden_size()))
        for name, module in model.named_modules():
            match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.(self_attn|linear_attn))?$", name)
            if match is None or int(match[1]) not in wanted:
                continue
            layer = int(match[1])
            boundary = (match[2] or "decoder") + "_output"
            key = (layer, boundary)
            if key in self.buffers:
                raise ValueError("duplicate target layer boundary")
            parameter = next(module.parameters(), None)
            if parameter is None:
                self.layer_coverage[f"{layer}:{boundary}"] = "no_parameter_device"
                continue
            buffer = LayerBuffer(torch, parameter.device, self.runner.model_config.dtype, width)
            self.buffers[key] = buffer
            self.hooks.append(module.register_forward_hook(
                lambda owner, args, kwargs, result, target=buffer, inplace=match[2] in {"linear_attn", "self_attn"}:
                    observe_module_output(target, args, kwargs, result, output_argument=inplace),
                with_kwargs=True))
            self.layer_coverage[f"{layer}:{boundary}"] = "installed_before_warmup"
        for layer in wanted:
            if (layer, "decoder_output") not in self.buffers:
                self.layer_coverage[f"{layer}:decoder_output"] = "module_not_found"
        helper_path = Path(__file__).with_name("service_trace_boundaries.py")
        if helper_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("oscar_diagnostic_boundaries", helper_path)
            helper = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = helper
            spec.loader.exec_module(helper)
            helper.install_boundaries(self, model)
        self.flush()

    def begin(self, runner, num_tokens_padded, input_ids, positions, *, inputs_embeds=None, intermediate_tensors=None):
        import torch
        self.context = None
        if self.control_phase == "ordinary":
            return
        # Dummy/capture forwards have no active real request; hook copies still
        # participate in capture, but their values are never called observations.
        req_ids = list(getattr(runner.input_batch, "req_ids", []))
        requests = getattr(runner, "requests", {})
        real = [r for r in req_ids if r in requests]
        if not real:
            return
        self.observe_input_form(runner, num_tokens_padded, input_ids, positions, inputs_embeds,
                                intermediate_tensors, real)
        if self.control_phase != "numerical":
            raise ValueError("real forward occurred before observing a controller phase")
        if len(real) != 1:
            raise ValueError("numerical trace requires one real request at a time")
        if getattr(runner, "pcp_size", 1) != 1 or getattr(runner, "dcp_size", 1) != 1:
            raise ValueError("numerical trace does not support context parallel token layouts")
        parallel = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
        if getattr(parallel, "pipeline_parallel_size", 1) != 1 or intermediate_tensors is not None:
            raise ValueError("numerical trace does not support pipeline parallel handoff")
        req_id = real[0]
        if (getattr(requests[req_id], "mm_features", []) or getattr(requests[req_id], "prompt_embeds", None) is not None):
            raise ValueError("numerical trace requires text tokens, not multimodal or prompt embeddings")
        prompt = getattr(requests[req_id], "prompt_token_ids", None)
        if prompt is None:
            raise ValueError("runner request does not expose actual prompt token IDs")
        case = self.cases.get(digest(list(prompt)))
        if case is None:
            raise ValueError("actual service prompt token IDs do not match a diagnostic case")
        name = case["case"]
        previous = self.request_cases.get(name)
        natural = self.natural_request_cases.get(name)
        if natural is not None:
            if req_id != natural:
                raise ValueError("a diagnostic case was submitted beyond its one natural repeat")
            self.context = dict(case=case, req_id=req_id, trace=False, natural_repeat=True)
            return
        if previous is not None and previous != req_id:
            if not self.plan.get("allow_natural_repeat", False):
                raise ValueError("a diagnostic case was submitted more than once")
            if self.plan["mode"] != "force" or not self.forced_prefix_verified(case):
                raise ValueError("natural repeat requires the complete committed forced prefix")
            self.natural_request_cases[name] = req_id
            self.context = dict(case=case, req_id=req_id, trace=False, natural_repeat=True)
            self.flush()
            return
        self.request_cases[name] = req_id
        prefix = self.outputs.setdefault(name, [])
        step = len(prefix)
        if step >= self.plan.get("max_steps", 128) or step not in self.plan.get("selected_steps", []):
            self.context = dict(case=case, req_id=req_id, step=step, trace=False)
            return
        from vllm.forward_context import get_forward_context
        forward = get_forward_context()
        scheduled = getattr(self.active_scheduler, "total_num_scheduled_tokens", None)
        n = int(scheduled if scheduled is not None else getattr(forward, "num_actual_tokens", 0))
        if n <= 0:
            raise ValueError("actual scheduled token extent unavailable; do not infer it from padding")
        actual_ids, token_source = self.resolve_input_ids(runner, input_ids, positions, inputs_embeds,
            intermediate_tensors, requests[req_id], n, int(num_tokens_padded))
        if (actual_ids is None or actual_ids.ndim != 1 or actual_ids.dtype not in (torch.int32, torch.int64)
                or positions is None or positions.ndim not in (1, 2) or n > int(num_tokens_padded)
                or n > actual_ids.shape[0] or n > positions.shape[-1]):
            raise ValueError("actual scheduled token extent exceeds model input storage")
        ids = actual_ids[:n].detach().cpu().tolist()
        pos = positions[..., :n].detach().cpu().tolist()
        computed = int(runner.input_batch.num_computed_tokens_cpu[0])
        phase = "prefill" if computed < len(prompt) else "decode"
        phase_key = (name, phase, step)
        occurrence = self.phase_counts.get(phase_key, 0)
        self.phase_counts[phase_key] = occurrence + 1
        logical = dict(phase=phase, actual_tokens=n, padded_tokens=int(num_tokens_padded),
                       computed_tokens=computed, prompt_tokens=len(prompt), occurrence=occurrence,
                       graph_mode=str(getattr(forward, "cudagraph_runtime_mode", "unknown")))
        accepted = getattr(runner.input_batch, "num_accepted_tokens_cpu", None)
        if accepted is not None:
            logical["incoming_accepted_tokens"] = [int(x) for x in accepted[:1]]
        self.context = dict(case=case, req_id=req_id, step=step, trace=True, phase=phase,
            n=n, padded=int(num_tokens_padded), logical=logical, ids=ids, positions=pos,
            prefix=list(prompt)+list(prefix), phase_occurrence=occurrence)
        evidence = self.root / f"forward-{self.forward_index:06d}.json"
        self.forward_index += 1
        evidence.write_text(json.dumps(dict(actual_input_token_ids=ids, positions=pos,
            token_source=token_source, input_form=self.last_input_diagnostic,
            logical_metadata=logical), separators=(",", ":"), allow_nan=False))
        self.context["forward_evidence"] = dict(path=evidence.name,
            sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())
        for buffer in self.buffers.values():
            buffer.stamp.zero_()
        for observer in self.boundary_observers:
            observer.reset()

    def record(self, layer, boundary, tensor=None, *, reason=None, extra=None):
        context = self.context
        if not context or not context.get("trace"):
            return
        key = dict(case=context["case"]["case"], phase=context["phase"], step=context["step"],
                   layer=layer, boundary=boundary, rank=self.rank)
        # More than one prefill chunk may occur before any output. Preserve its
        # ordinal in the boundary rather than silently overwriting duplicate keys.
        if context["phase_occurrence"]:
            key["boundary"] += f".chunk{context['phase_occurrence']}"
        self.expected.append(key)
        # Without a verified row mapping, conservatively bind every actual
        # forward ID as well as committed history. Draft differences must not
        # masquerade as equal numerical inputs.
        row = dict(**key, input_token_ids_sha256=digest(dict(history=context["prefix"],
                                                           actual_forward_ids=context["ids"])),
                   positions_sha256=digest(context["positions"]),
                   logical_metadata_sha256=digest(context["logical"]),
                   logical_metadata=context["logical"], status="skipped" if tensor is None else "captured")
        # Generated draft suffixes do not belong to the committed first target
        # position. Keep them as provenance; last-row records bind them below.
        row["actual_forward_token_ids_sha256"] = digest(context["ids"])
        row["forward_evidence"] = context["forward_evidence"]
        if extra:
            row.update(extra)
            if extra.get("logical_boundary_metadata") is not None:
                logical = dict(context["logical"], boundary_metadata=extra["logical_boundary_metadata"])
                row.update(logical_metadata=logical, logical_metadata_sha256=digest(logical))
            selected = extra.get("selected_physical_row")
            if selected is not None:
                positions = context["positions"]
                if positions and isinstance(positions[0], list):
                    positions = positions[0]
                if type(selected) is int and 0 <= selected < len(positions) and selected < len(context["ids"]):
                    absolute = int(positions[selected])
                    history = list(context["prefix"])
                    mismatch = False
                    for p, token in zip(positions[:selected+1], context["ids"][:selected+1]):
                        p = int(p)
                        if p < 0 or p > len(history):
                            mismatch = True
                            break
                        if p < len(history) and history[p] != token:
                            mismatch = True
                            break
                        if p == len(history):
                            history.append(token)
                    if not mismatch and 0 <= absolute < len(history):
                        row["input_token_ids_sha256"] = digest(history[:absolute+1])
                    else:
                        tensor = None
                        row.update(status="skipped", reason="actual forward IDs do not bind sampled row to committed logical prefix")
                else:
                    tensor = None
                    row.update(status="skipped", reason="selected row is outside actual input extent")
        if tensor is None:
            row.setdefault("reason", reason or "unavailable")
        else:
            import torch
            cpu = tensor.detach().cpu().contiguous().clone()
            path = self.root / f"tensor-{self.index:06d}.pt"
            self.index += 1
            torch.save(cpu, path)
            row["tensor"] = dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 shape=list(cpu.shape), dtype=str(cpu.dtype))
        self.records.append(row)

    def end_forward(self):
        if not self.context or not self.context.get("trace"):
            return
        for (layer, boundary), buffer in self.buffers.items():
            stamp = int(buffer.stamp.detach().cpu().item())
            extent = int(buffer.extent.detach().cpu().item())
            if stamp != 1:
                self.record(layer, boundary+".first", reason=f"device copy execution count {stamp}; expected one")
                self.record(layer, boundary+".last", reason=f"device copy execution count {stamp}; expected one")
                continue
            if extent == self.context["padded"]:
                self.record(layer, boundary+".first", buffer.values[0],
                            extra=dict(selected_physical_row=0, captured_row_extent=extent))
            else:
                self.record(layer, boundary+".first", reason="sequence-parallel extent prevents logical row mapping")
            if extent == self.context["n"] == self.context["padded"]:
                self.record(layer, boundary+".last", buffer.values[1],
                            extra=dict(selected_physical_row=self.context["n"]-1,
                                       captured_row_extent=extent))
            else:
                self.record(layer, boundary+".last", reason="padding or sequence-parallel extent prevents last-valid mapping")
        for layer in self.plan["layer_ids"]:
            if (layer, "decoder_output") not in self.buffers:
                self.record(layer, "decoder_output.first", reason="module_not_found")
        for observer in self.boundary_observers:
            for observation in observer.drain():
                self.record(**observation)
        self.flush()

    def before_sample(self, logits, spec):
        if self.context and self.context.get("trace"):
            final_layer = max(self.plan["layer_ids"])+1
            indices = getattr(self.runner, "logits_indices", None)
            if indices is None or indices.numel() < 1 or getattr(self.runner, "pcp_size", 1) != 1:
                self.record(final_layer, "logits.first", reason="native logits-to-physical-row mapping unavailable")
                self.record(final_layer, "sample_hidden.first", reason="native logits-to-physical-row mapping unavailable")
                return
            selected = int(indices.reshape(-1)[0].detach().cpu().item())
            extra = dict(selected_physical_row=selected,
                         logits_scope="full vocabulary; first target row before sampler mutations")
            self.record(final_layer, "logits.first", logits[0], extra=extra)
            state = self.pending_state
            if state is not None:
                hidden = state.sample_hidden_states
                self.record(final_layer, "sample_hidden.first", hidden[0, :self.plan.get("max_tensor_elements", 4096)],
                            extra=dict(selected_physical_row=selected))
            else:
                self.record(final_layer, "sample_hidden.first", reason="native sample_hidden_states unavailable")

    def after_sample(self, output, logits):
        context = self.context
        if context is None or context.get("natural_repeat"):
            return
        name = context["case"]["case"]
        budget = self.plan.get("max_steps", 128)
        if len(self.outputs[name]) >= budget:
            # The HTTP request continues naturally. Do not synchronize/copy
            # sampler tensors or restart forcing after the captured prefix.
            return
        runner = self.runner
        discard = 0 in list(runner.discard_request_indices.np[:runner.num_discarded_requests])
        forced = context["case"].get("forced_token_ids", [])
        offset = len(self.outputs[name])
        indices = getattr(runner, "logits_indices", None)
        mapped = indices is not None and indices.numel() > 0 and getattr(runner, "pcp_size", 1) == 1
        extra = dict(discarded_prefill=discard, scope="native sampler before forced-prefix intervention")
        if mapped and context.get("trace"):
            extra["selected_physical_row"] = int(indices.reshape(-1)[0].detach().cpu().item())
            self.record(max(self.plan["layer_ids"])+1, "sampler.original_ids",
                        output.sampled_token_ids[0], extra=extra)
        if self.plan["mode"] == "force" and offset < min(len(forced), self.plan.get("max_steps", 128)):
            if force_one_token(output, forced[offset], discard=discard, vocab_size=logits.shape[-1]):
                self.forced_counts[name] = self.forced_counts.get(name, 0) + 1
        if mapped and context.get("trace"):
            self.record(max(self.plan["layer_ids"])+1, "sampler.committed_ids",
                        output.sampled_token_ids[0], extra=dict(extra,
                            scope="IDs supplied to native bookkeeping after optional forced-prefix intervention"))
        if not discard:
            ids = output.sampled_token_ids.detach().cpu().tolist()
            if len(ids) != 1:
                raise ValueError("trace received multiple sampler output rows")
            remaining = budget - len(self.outputs[name])
            self.outputs[name].extend([int(x) for x in ids[0] if x >= 0][:remaining])
            # Raw IDs remain crash-visible without rewriting every large
            # tensor manifest at every generated token.
            token_path = self.root / "raw-output-token-ids.json"
            temporary = token_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(dict(raw_output_token_ids=self.outputs,
                forced_counts=self.forced_counts, capture_limit=budget,
                scope="worker sampled prefix, not HTTP completion tokens"), separators=(",", ":")))
            temporary.replace(token_path)
        count = len(self.outputs[name])
        if context.get("trace") or offset < self.plan.get("max_steps", 128) <= count or count // 64 != offset // 64:
            self.flush()


def patch_runner(module, plan, root):
    cls = module.NPUModelRunner
    if getattr(cls, "_oscar_service_trace_installed", False):
        return
    required = ("load_model", "_model_forward", "_sample", "sample_tokens", "execute_model")
    if any(not callable(getattr(cls, name, None)) for name in required):
        raise ValueError("installed model runner lacks required diagnostic seams")
    original_load, original_forward, original_sample, original_sample_tokens, original_execute = (getattr(cls, name) for name in required)
    forward_signature = inspect.signature(original_forward)
    adapter = forward_input_adapter(cls, original_forward)
    original_preprocess = getattr(cls, "_preprocess", None)
    preprocess_signature = inspect.signature(original_preprocess) if original_preprocess is not None else None

    @functools.wraps(original_load)
    def load(runner, *args, **kwargs):
        result = original_load(runner, *args, **kwargs)
        collector = Collector(runner, plan, root)
        collector.input_adapter = adapter
        runner._oscar_service_trace = collector
        try:
            collector.attach_layers()
        except BaseException as error:
            collector.fail(error)
            raise
        return result

    @functools.wraps(original_forward)
    def forward(runner, *args, **kwargs):
        collector = getattr(runner, "_oscar_service_trace", None)
        if collector is None or collector.control_phase == "ordinary":
            return original_forward(runner, *args, **kwargs)
        try:
            bound = forward_signature.bind(runner, *args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            collector.begin(runner, values["num_tokens_padded"], values.get("input_ids"), values.get("positions"),
                            inputs_embeds=values.get("inputs_embeds"),
                            intermediate_tensors=values.get("intermediate_tensors"))
            result = original_forward(runner, *args, **kwargs)
            collector.end_forward()
            return result
        except BaseException as error:
            collector.fail(error)
            raise

    if original_preprocess is not None:
        @functools.wraps(original_preprocess)
        def preprocess(runner, *args, **kwargs):
            collector = getattr(runner, "_oscar_service_trace", None)
            if collector is None or collector.control_phase != "numerical":
                return original_preprocess(runner, *args, **kwargs)
            try:
                result = original_preprocess(runner, *args, **kwargs)
                bound = preprocess_signature.bind(runner, *args, **kwargs)
                bound.apply_defaults()
                collector.observe_preprocess(bound.arguments["scheduler_output"],
                                             bound.arguments["num_input_tokens"], result)
                return result
            except BaseException as error:
                collector.fail(error)
                raise
        cls._preprocess = preprocess

    @functools.wraps(original_sample)
    def sample(runner, logits, spec_decode_metadata):
        collector = getattr(runner, "_oscar_service_trace", None)
        if collector is None:
            return original_sample(runner, logits, spec_decode_metadata)
        try:
            collector.before_sample(logits, spec_decode_metadata)
            result = original_sample(runner, logits, spec_decode_metadata)
            collector.after_sample(result, logits)
            return result
        except BaseException as error:
            collector.fail(error)
            raise

    @functools.wraps(original_sample_tokens)
    def sample_tokens(runner, *args, **kwargs):
        collector = getattr(runner, "_oscar_service_trace", None)
        if collector is not None:
            collector.pending_state = getattr(runner, "execute_model_state", None)
        try:
            return original_sample_tokens(runner, *args, **kwargs)
        finally:
            if collector is not None:
                collector.pending_state = None

    @functools.wraps(original_execute)
    def execute(runner, scheduler_output, *args, **kwargs):
        collector = getattr(runner, "_oscar_service_trace", None)
        try:
            if collector is not None:
                collector.start_execute(scheduler_output)
            return original_execute(runner, scheduler_output, *args, **kwargs)
        except BaseException as error:
            if collector is not None and (not collector.errors or collector.errors[-1] != f"{type(error).__name__}: {error}"):
                collector.fail(error)
            raise
        finally:
            if collector is not None:
                collector.active_scheduler = None

    cls.load_model, cls._model_forward, cls._sample, cls.sample_tokens = load, forward, sample, sample_tokens
    cls.execute_model = execute
    cls._oscar_service_trace_installed = True


class _Loader(importlib.abc.Loader):
    def __init__(self, delegate, plan, root):
        self.delegate, self.plan, self.root = delegate, plan, root

    def create_module(self, spec):
        method = getattr(self.delegate, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module):
        self.delegate.exec_module(module)
        patch_runner(module, self.plan, self.root)

    def __getattr__(self, name):
        return getattr(self.delegate, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, plan, root):
        self.plan, self.root = plan, root

    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        # Delegate through the remaining finders so OSCAR's own deferred hooks
        # still execute; never bypass a native/source instrumentation loader.
        passed_self = False
        for finder in tuple(sys.meta_path):
            if finder is self:
                passed_self = True
                continue
            if not passed_self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is None:
                    raise ImportError("diagnostic runner module has no loader")
                spec.loader = _Loader(spec.loader, self.plan, self.root)
                return spec
        return None


def install():
    path, root = os.environ.get("OSCAR_SERVICE_TRACE_PLAN"), os.environ.get("OSCAR_SERVICE_TRACE_DIR")
    if not path or not root:
        raise ValueError("explicit trace plan and output directory required")
    plan = validate_plan(json.loads(Path(path).read_text()))
    if TARGET in sys.modules:
        patch_runner(sys.modules[TARGET], plan, root)
    else:
        sys.meta_path.insert(0, _Finder(plan, root))
