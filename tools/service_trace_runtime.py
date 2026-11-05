"""Archive #163/#174/#180: opt-in, bounded service numerical observation.

Imported by an isolated diagnostic bootstrap, never the production entry point.
Runner seams stay outside target graph execution. Module copies must actually
replay (device stamps are checked); an absent hook is reported, not guessed.
Forced mode changes sampled IDs after sampling and before native bookkeeping.
It is an interventional prefix test, not a natural generation/quality run.
"""
from __future__ import annotations

import atexit
import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import re
import sys


TARGET = "vllm_ascend.worker.model_runner_v1"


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
    # Native GDN.forward(hidden_states, output) writes its explicit output and
    # returns None. Do not mistake that supported contract for absent replay.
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
            completion[name] = dict(output_tokens=len(outputs), forced_prefix_verified=prefix_ok,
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
                natural_repeat_scope="one later request per case bypasses forcing and numerical recording; HTTP completion verified by caller",
                raw_output_token_ids=self.outputs, forced_counts=self.forced_counts,
                raw_output_snapshot_scope="manifest checkpoint; latest raw emitted IDs in raw-output-token-ids.json",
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
                lambda owner, args, kwargs, result, target=buffer, inplace=match[2] == "linear_attn":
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

    def begin(self, runner, num_tokens_padded, input_ids, positions):
        import torch
        self.context = None
        # Dummy/capture forwards have no active real request; hook copies still
        # participate in capture, but their values are never called observations.
        req_ids = list(getattr(runner.input_batch, "req_ids", []))
        requests = getattr(runner, "requests", {})
        real = [r for r in req_ids if r in requests]
        if not real:
            return
        if len(real) != 1:
            raise ValueError("numerical trace requires one real request at a time")
        req_id = real[0]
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
        if input_ids is None or positions is None or n > input_ids.shape[0] or n > positions.shape[-1]:
            raise ValueError("actual scheduled token extent exceeds model input storage")
        ids = input_ids[:n].detach().cpu().tolist()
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
        runner = self.runner
        discard = 0 in list(runner.discard_request_indices.np[:runner.num_discarded_requests])
        name = context["case"]["case"]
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
            self.outputs[name].extend(int(x) for x in ids[0] if x >= 0)
            if len(self.outputs[name]) > 1027:
                raise ValueError("trace output exceeded the 1024-client budget plus one speculative batch")
            # Raw IDs remain crash-visible without rewriting every large
            # tensor manifest at every generated token.
            token_path = self.root / "raw-output-token-ids.json"
            temporary = token_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(dict(raw_output_token_ids=self.outputs,
                forced_counts=self.forced_counts), separators=(",", ":")))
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

    @functools.wraps(original_load)
    def load(runner, *args, **kwargs):
        result = original_load(runner, *args, **kwargs)
        collector = Collector(runner, plan, root)
        runner._oscar_service_trace = collector
        try:
            collector.attach_layers()
        except BaseException as error:
            collector.fail(error)
            raise
        return result

    @functools.wraps(original_forward)
    def forward(runner, num_tokens_padded, input_ids=None, positions=None, *args, **kwargs):
        collector = getattr(runner, "_oscar_service_trace", None)
        if collector is None:
            return original_forward(runner, num_tokens_padded, input_ids, positions, *args, **kwargs)
        try:
            collector.begin(runner, num_tokens_padded, input_ids, positions)
            result = original_forward(runner, num_tokens_padded, input_ids, positions, *args, **kwargs)
            collector.end_forward()
            return result
        except BaseException as error:
            collector.fail(error)
            raise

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
        if collector is not None:
            collector.active_scheduler = scheduler_output
        try:
            return original_execute(runner, scheduler_output, *args, **kwargs)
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
