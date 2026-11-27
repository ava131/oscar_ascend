"""Host-only execution evidence: actual call returns, capture ownership, bounds."""
import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from oscar_ascend import plugin, runtime_evidence as evidence


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    plugin.unregister()
    for name, value in (("_seen", set()), ("_count", 0), ("_setup_count", 0),
                        ("_finished", False), ("_identity_written", False),
                        ("_rotation_identity", None), ("_graphs", evidence.OrderedDict())):
        monkeypatch.setattr(evidence, name, value)
    for name in ("OSCAR_TRACE_DIR", "OSCAR_PROFILE_CONTROL", "OSCAR_TIMER_CONTROL",
                 "OSCAR_INTERNAL_BREAKDOWN_DIR", "OSCAR_FLIGHT_LOG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    yield
    plugin.unregister()


def records(capsys, name="OSCAR_EXECUTION"):
    prefix = "[oscar] " + name + " "
    return [json.loads(line[len(prefix):]) for line in capsys.readouterr().out.splitlines()
            if line.startswith(prefix)]


def dispatch(operator="actual_cv_out", **metadata):
    evidence.record_dispatch(NS(), NS(**metadata), operator=operator,
                             route="ascendc_int2_cv", layer="actual.layer", tokens=4,
                             stage="draft" if metadata.get("is_draft") else "decode")


def test_warmup_capture_and_live_draft_are_distinct(capsys):
    dispatch(dummy_origin=True)
    dispatch(capture_origin=True)
    dispatch()
    dispatch(is_draft=True, draft_index=1)
    dispatch(is_draft=True, draft_index=2)
    dispatch()
    rows = records(capsys)
    assert [row["event"] for row in rows] == ["capture_dispatch_unassociated",
                                               "eager_dispatch_return",
                                               "eager_dispatch_return",
                                               "eager_dispatch_return"]
    assert [row["draft_index"] for row in rows] == [None, None, 1, 2]
    assert all(row["device_completion"] is False for row in rows)


def test_setup_cannot_exhaust_live_budget_and_finished_is_cheap(capsys, monkeypatch):
    for index in range(30):
        dispatch(f"capture_{index}", capture_origin=True)
    for index in range(30):
        dispatch(f"eager_{index}")
    lines = capsys.readouterr().out.splitlines()
    rows = [json.loads(line.split("OSCAR_EXECUTION ", 1)[1]) for line in lines
            if "OSCAR_EXECUTION " in line]
    assert len(rows) == evidence.EXECUTION_LIMIT
    assert sum(row["event"] == "capture_dispatch_unassociated" for row in rows) == evidence.SETUP_LIMIT
    assert sum("OSCAR_EXECUTION_SUPPRESSED " in line for line in lines) == 1
    monkeypatch.setattr(evidence, "_print", lambda *args: pytest.fail("serialized after cap"))
    for _ in range(100):
        dispatch("unseen_after_cap")
        assert not evidence.needs_graph_observation()
    assert len(evidence._seen) == evidence.EXECUTION_LIMIT


def graph_fixture(monkeypatch, *, fail=False):
    context = NS(cudagraph_runtime_mode="FULL", batch_descriptor=(4, 1))
    submissions = []

    class Wrapper:
        runtime_mode = "FULL"

        def __init__(self):
            self.concrete_aclgraph_entries = {}

        def __call__(self):
            if context.cudagraph_runtime_mode != self.runtime_mode:
                dispatch("eager_cv_out")
                return "eager"
            entry = self.concrete_aclgraph_entries.get(context.batch_descriptor)
            if entry is not None and entry.aclgraph is not None:
                submissions.append("replay")
                return "replay"
            submissions.append("capture")
            dispatch("captured_cv_out", capture_origin=True, dummy_origin=True)
            if fail:
                raise RuntimeError("capture failed")
            self.concrete_aclgraph_entries[context.batch_descriptor] = NS(aclgraph=object())
            return "captured"

    module = NS(ACLGraphWrapper=Wrapper, get_forward_context=lambda: context)
    plugin._patch_graph_evidence(module)
    return Wrapper(), context, submissions


def test_actual_graph_replay_uses_observed_manifest_not_configuration(monkeypatch, capsys):
    wrapper, context, submissions = graph_fixture(monkeypatch)
    assert wrapper() == "captured"
    assert wrapper() == "replay"
    rows = records(capsys)
    assert [row["event"] for row in rows] == ["graph_capture_return", "graph_replay_return"]
    assert all(row["operators"] == ["captured_cv_out"] for row in rows)
    assert all(row["manifest"] == "observed_capture" for row in rows)
    assert submissions == ["capture", "replay"]  # replay never reran the Python op
    # A replacement or previously unseen graph cannot inherit stale provenance.
    previous = wrapper.concrete_aclgraph_entries[context.batch_descriptor].aclgraph
    wrapper.concrete_aclgraph_entries[context.batch_descriptor].aclgraph = object()
    assert wrapper() == "replay"
    row, = records(capsys)
    assert row["manifest"] == "unknown" and row["operators"] == []
    assert previous is not wrapper.concrete_aclgraph_entries[context.batch_descriptor].aclgraph


def test_capture_failure_emits_no_success_or_manifest(monkeypatch, capsys):
    wrapper, _, _ = graph_fixture(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="capture failed"):
        wrapper()
    assert records(capsys) == []
    assert not evidence._graphs and evidence._captures.get() == ()


def test_dummy_capture_keeps_manifest_but_dummy_replay_does_not_hide_live(monkeypatch, capsys):
    from oscar_ascend.integration.dummy_context import native_dummy_run
    wrapper, _, _ = graph_fixture(monkeypatch)
    with native_dummy_run():
        assert wrapper() == "captured"
        assert wrapper() == "replay"
    row, = records(capsys)
    assert row["event"] == "graph_capture_return" and row["dummy_origin"] is True
    assert wrapper() == "replay"
    row, = records(capsys)
    assert row["event"] == "graph_replay_return" and row["dummy_origin"] is False
    assert row["operators"] == ["captured_cv_out"] and row["manifest"] == "observed_capture"


def test_inactive_graph_wrapper_records_real_eager_call(monkeypatch, capsys):
    wrapper, context, submissions = graph_fixture(monkeypatch)
    context.cudagraph_runtime_mode = "NONE"
    assert wrapper() == "eager"
    row, = records(capsys)
    assert row["event"] == "eager_dispatch_return" and row["operator"] == "eager_cv_out"
    assert submissions == [] and not evidence._graphs


def test_manifest_capacity_is_bounded_and_unobserved_replay_is_unknown(monkeypatch, capsys):
    monkeypatch.setattr(evidence, "GRAPH_LIMIT", 2)
    # Native wrapper objects support weakrefs; use an ordinary host class.
    class Wrapper:
        pass
    wrappers = [Wrapper() for _ in range(3)]
    graphs = [object() for _ in wrappers]
    for wrapper, graph in zip(wrappers, graphs):
        with evidence.graph_scope(active=True, replay=False) as capture:
            for index in range(40):
                dispatch(f"op_{index}", capture_origin=True)
        evidence.graph_return(wrapper, (4,), graph, replay=False, capture=capture)
    assert len(evidence._graphs) == 2
    assert all(len(value[1]) == evidence.MANIFEST_LIMIT and value[2]
               for value in evidence._graphs.values())
    records(capsys)
    evidence.graph_return(wrappers[0], (4,), graphs[0], replay=True, capture=None)
    row, = records(capsys)
    assert row["manifest"] == "unknown"


def test_current_only_fia_is_an_actual_separate_route(capsys):
    evidence.record_dispatch(NS(), NS(is_draft=False), operator=evidence.NATIVE_FIA,
                             route="current_only", layer="layer.3", tokens=2305,
                             stage="prefill", fresh_tokens=2305, prefix_tokens=0)
    row, = records(capsys)
    assert row["operator"] == "torch.ops.npu.npu_fused_infer_attention_score"
    assert row["route"] == "current_only" and row["fresh_tokens"] == 2305


@pytest.mark.parametrize("invalid_context", [False, True])
def test_current_only_real_host_dispatch_logs_only_after_success(monkeypatch, capsys, invalid_context):
    import torch
    from test_current_only_dispatch import test_current_suffix_keeps_prefix_and_checks_gpu_context_before_fia
    test_current_suffix_keeps_prefix_and_checks_gpu_context_before_fia(
        monkeypatch, invalid_context, False, False, torch.float32, False)
    rows = records(capsys)
    if invalid_context:
        assert rows == []
    else:
        row, = rows
        assert row["operator"] == evidence.NATIVE_FIA and row["route"] == "current_only"
        assert row["fresh_tokens"] == 10 and row["batch_prefix_tokens"] == 4


def test_actual_selected_cv_reader_is_logged_after_mock_operator_return(capsys):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order
    test_forward_dispatches_native_draft_strides_and_int32_slots_in_order(
        8, 1, 1, 8, 16, False, True, True, True, _member_pipeline=True, _c16_l1=True,
        _bf16_expected="attention_cv_bf16_decode_out")
    row, = records(capsys)
    assert row["operator"] == "attention_cv_bf16_decode_out"
    assert row["route"] == "ascendc_int2_cv"


def test_runtime_identity_uses_loaded_state_without_file_scans(monkeypatch, capsys):
    # Ensure temporary sys.modules replacement restores a real module, rather
    # than leaving a parent-package alias pointing to an orphaned test import.
    importlib.import_module("oscar_ascend.ops.loader")
    loader = NS(_loaded_path=("/loaded/op.so", "a" * 64, "/loaded/kernel.so", "b" * 64,
                             "c" * 64, ("some_capability",)))
    monkeypatch.setitem(sys.modules, "oscar_ascend.ops.loader", loader)
    evidence.remember_rotation_identity("/validated/calibrated.pt", {
        "model_fingerprint": "d" * 64, "format_version": 2,
        "rotation_variant": "perhead_center"})
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("new artifact read"))
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **kw: pytest.fail("new source scan"))
    dispatch()
    dispatch()
    row, = records(capsys, "OSCAR_RUNTIME_IDENTITY")
    assert row["loaded_extension"]["extension_sha256"] == "a" * 64
    assert row["rotation"]["path"] == "/validated/calibrated.pt"
    assert row["rotation"]["content_sha256"] == "unavailable"


def test_execution_instrumentation_preserves_attention_and_rotation_ast():
    """Only new evidence imports/calls may differ from the shipped math path."""
    root = Path(__file__).resolve().parents[1]

    class WithoutEvidence(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.module == "runtime_evidence":
                return None
            if node.module == "rotations" and [item.name for item in node.names] == ["rotation_artifact_path"]:
                return None
            return node

        def visit_Expr(self, node):
            if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in {"record_dispatch", "remember_rotation_identity"}):
                return None
            return self.generic_visit(node)

    for path in ("oscar_ascend/integration/impl.py", "oscar_ascend/integration/current_only_dispatch.py",
                 "oscar_ascend/runtime.py"):
        baseline = ast.parse(subprocess.check_output(["git", "show", "fb1a507:" + path], cwd=root, text=True))
        actual = WithoutEvidence().visit(ast.parse((root / path).read_text()))
        assert ast.dump(actual, include_attributes=False) == ast.dump(baseline, include_attributes=False), path


def test_existing_graph_timer_bodies_are_identical_to_baseline():
    root = Path(__file__).resolve().parents[1]
    old = ast.parse(subprocess.check_output(["git", "show", "fb1a507:oscar_ascend/plugin.py"], cwd=root, text=True))
    new = ast.parse((root / "oscar_ascend/plugin.py").read_text())
    for name in ("internal_graph", "flight_graph", "observe"):
        def body(tree):
            graph = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                         and node.name == "_patch_graph_evidence")
            return next(node for node in ast.walk(graph) if isinstance(node, ast.FunctionDef) and node.name == name)
        assert ast.dump(body(old), include_attributes=False) == ast.dump(body(new), include_attributes=False)
