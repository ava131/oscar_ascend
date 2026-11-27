"""Bounded host execution evidence; never reads tensors or measures devices.

Archive #27/#34/#36/#70-73/#157: an operator/graph call returning establishes
submission only. A graph's operators are observed during its capture, never
inferred from configuration. This module is independent of existing timers.
"""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import os
import sys
import weakref

EXECUTION_LIMIT = 16
SETUP_LIMIT = 4
GRAPH_LIMIT = 128
MANIFEST_LIMIT = 32
NATIVE_FIA = "torch.ops.npu.npu_fused_infer_attention_score"

_pid = os.getpid()
_seen = set()
_count = 0
_setup_count = 0
_finished = False
_identity_written = False
_rotation_identity = None
_graphs = OrderedDict()
_captures = ContextVar("oscar_execution_capture", default=())


def _process():
    global _pid, _seen, _count, _setup_count, _finished, _identity_written, _graphs
    pid = os.getpid()
    if pid != _pid:
        _pid, _seen, _count, _setup_count = pid, set(), 0, 0
        _finished, _identity_written, _graphs = False, False, OrderedDict()


def _rank():
    torch = sys.modules.get("torch")
    distributed = getattr(torch, "distributed", None)
    if distributed is not None and distributed.is_initialized():
        return distributed.get_rank()
    return os.environ.get("RANK")


def _print(name, fields):
    print("[oscar] " + name + " " + json.dumps(
        {"pid": os.getpid(), "rank": _rank(), **fields},
        sort_keys=True, separators=(",", ":"), allow_nan=False), flush=True)


def _emit(key, fields, *, setup=False):
    global _count, _setup_count, _finished
    if _finished or key in _seen or (setup and _setup_count >= SETUP_LIMIT):
        return
    _seen.add(key)
    _count += 1
    _setup_count += int(setup)
    _print("OSCAR_EXECUTION", {**fields, "device_completion": False,
                               "evidence": "host_call_returned"})
    if _count >= EXECUTION_LIMIT:
        _finished = True
        _print("OSCAR_EXECUTION_SUPPRESSED", {
            "limit_per_rank": EXECUTION_LIMIT,
            "reason": "record limit reached; subsequent execution records omitted"})


def remember_rotation_identity(path, artifact):
    """Called only after the existing PT loader has validated its artifact."""
    global _rotation_identity
    _rotation_identity = {
        "path": str(path), "content_sha256": "unavailable",
        "evidence": "validated_artifact_loaded",
        **{name: artifact.get(name) for name in (
            "model_fingerprint", "pr_fingerprint", "format_version", "rotation_variant")},
    }


def runtime_identity(provider):
    global _identity_written
    _process()
    if _identity_written:
        return
    _identity_written = True
    loader = sys.modules.get("oscar_ascend.ops.loader")
    loaded = getattr(loader, "_loaded_path", None)
    extension = None
    if isinstance(loaded, tuple) and len(loaded) >= 5:
        extension = dict(extension_path=loaded[0], extension_sha256=loaded[1],
                         kernel_path=loaded[2], kernel_sha256=loaded[3],
                         build_signature=loaded[4], evidence="already_verified_loaded_artifacts")
    modules = {}
    for name in ("oscar_ascend.plugin", "oscar_ascend.runtime", "oscar_ascend.integration.impl"):
        module = sys.modules.get(name)
        if module is not None:
            modules[name] = getattr(module, "__file__", None)
    _print("OSCAR_RUNTIME_IDENTITY", {
        "loaded_modules": modules, "loaded_extension": extension,
        "rotation": _rotation_identity or {"evidence": "unavailable"},
        "runtime_provider": type(provider).__module__ + "." + type(provider).__qualname__,
        "compile_cache_key": os.environ.get("OSCAR_COMPILE_CACHE_KEY"),
        "device_completion": False,
    })


def record_dispatch(provider, metadata, *, operator, route, layer, tokens,
                    stage, auxiliary_operator=None, fresh_tokens=None, prefix_tokens=None):
    """Call after the executed attention route and its guards return."""
    _process()
    if _finished:
        return
    runtime_identity(provider)
    captures = _captures.get()
    if captures:
        for capture in captures:
            for name in (operator, auxiliary_operator):
                if name is not None and name not in capture.operators:
                    if len(capture.operators) < MANIFEST_LIMIT:
                        capture.operators.add(name)
                    else:
                        capture.truncated = True
        return
    # Dummy warmup is not evidence of a serving route and consumes no budget.
    if getattr(metadata, "dummy_origin", False):
        return
    capture = bool(getattr(metadata, "capture_origin", False))
    mode = "capture_dispatch_unassociated" if capture else "eager_dispatch_return"
    draft = getattr(metadata, "draft_index", 0) if getattr(metadata, "is_draft", False) else None
    key = (mode, operator, auxiliary_operator, route, stage, draft)
    if key in _seen:
        return
    _emit(key, {"event": mode, "operator": operator, "route": route,
                "auxiliary_operator": auxiliary_operator, "layer": str(layer),
                "tokens": tokens, "stage": stage, "draft_index": draft,
                "fresh_tokens": fresh_tokens, "batch_prefix_tokens": prefix_tokens}, setup=capture)


@dataclass
class Capture:
    operators: set = field(default_factory=set)
    truncated: bool = False


def needs_graph_observation():
    _process()
    return not _finished


@contextmanager
def graph_scope(*, active, replay):
    """Only an actual capture branch associates submitted operators to a graph."""
    if not active or replay:
        yield None
        return
    capture = Capture()
    token = _captures.set((*_captures.get(), capture))
    try:
        yield capture
    finally:
        _captures.reset(token)


def graph_return(wrapper, descriptor, graph, *, replay, capture, dummy=False):
    """Called after successful native wrapper return; graph may still be unknown."""
    if graph is None or _finished:
        return
    if replay and dummy:
        return  # Warmup replay must not consume or deduplicate live evidence.
    try:
        key = (weakref.ref(wrapper), descriptor)
        hash(key)
    except TypeError:
        key = None
    if not replay and capture is not None and key is not None:
        _graphs[key] = (id(graph), tuple(sorted(capture.operators)), capture.truncated)
        _graphs.move_to_end(key)
        while len(_graphs) > GRAPH_LIMIT:
            _graphs.popitem(last=False)
    manifest = _graphs.get(key) if key is not None else None
    observed = bool(manifest is not None and manifest[0] == id(graph) and manifest[1])
    operators = manifest[1] if observed else ()
    event = "graph_replay_return" if replay else "graph_capture_return"
    # A representative graph for each observed operator set is sufficient;
    # descriptor/cardinality variations cannot consume an unbounded log budget.
    identity = (event, operators, observed)
    _emit(identity, {"event": event, "descriptor": str(descriptor)[:512],
                     "wrapper_id": id(wrapper), "graph_id": id(graph),
                     "dummy_origin": dummy,
                     "operators": operators,
                     "manifest": "observed_capture" if observed else "unknown",
                     "manifest_truncated": manifest[2] if observed else False},
          setup=not replay)
