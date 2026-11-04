"""Archive #180: saved HTTP identity, exact answer boundaries and CPU handoff."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools import accuracy_completion_controls as completion
from tools import accuracy_completion_inspection as inspection
from tools import accuracy_diagnosis as diagnosis
from tools import probe_model_regression as probe
from test_accuracy_completion_controls import PROFILE, response


def write_run(shared, name="one", revision="revision-one", devices=(0, 1, 2, 3)):
    run = shared / ("oscar-accuracy-diagnosis-" + name)
    run.mkdir()
    profile = dict(PROFILE, cushion=True)
    profile_id = probe.digest(profile)
    golds = dict(no_terminal_drop="B", lost_terminal_drop="D", gained_terminal_drop="A", gain="B", stable_terminal="A")
    prompts = {case: [1, 2, i] for i, case in enumerate(golds)}
    config = dict(served_model_name="test", devices=list(devices), port=8989)
    identity = dict(config=dict(served_model_name="test"), question_profile=profile_id,
                    output_tokens=completion.PROTOCOL, prompts={k: probe.digest(v) for k, v in prompts.items()})
    report = dict(status="completed", run_id=name, inputs_unchanged=True, config=config, devices=list(devices),
        service_checkout=dict(revision=revision), artifact_signature="build-"+revision,
        completion_protocol=completion.PROTOCOL, question_protocol=completion.PROTOCOL,
        question_history=dict(profile=profile, profile_id=profile_id), comparison_identity=identity,
        prompts={k: dict(tokens=len(v), sha256=probe.digest(v)) for k,v in prompts.items()},
        retained_provenance={k: dict(gold=gold, prompt_sha256=probe.digest(k), prompt_token_sha256=probe.digest(prompts[k]))
                             for k,gold in golds.items()}, arms=[])
    probe.save(run / "prompt-token-ids.json", prompts)
    for name, matrix in completion.ARMS:
        arm = dict(name=name, native=matrix is None, matrix_sha256=matrix, status="completed",
            route_evidence=dict(status="passed"), server=dict(cleanup_complete=True), release=dict(status="passed"), responses={})
        report["arms"].append(arm)
        for case, ids in prompts.items():
            for mode in completion.PROTOCOL["modes"]:
                key = mode + "_" + case
                if case == "gained_terminal_drop":
                    tokens = ["The correct answer is (A). "] + ["reasoning "]*1023 + ["</think>\nThe correct answer is (B)"]
                elif case in ("no_terminal_drop", "gain"):
                    tokens = ["Article "]*1024 + ["</think>\nThe correct answer is (B)"]
                else:
                    tokens = ["reasoning</think>\nThe correct answer is (" + golds[case] + ")"]
                body = response(tokens)
                folder = run / name / "requests" / (key + "-unique")
                folder.mkdir(parents=True)
                probe.save(folder / "request.json", dict(payload=completion.payload(config, ids)))
                probe.save(folder / "response.json", dict(status="passed", body=body))
                arm["responses"][key] = completion.response_record(body, ids, golds[case], profile)
    probe.save(run / "completion-controls.json", report)
    return run


@pytest.mark.parametrize("raw,finish,exact", [
    ("reasoning</think>\nThe correct answer is (B)", "stop", True),
    ("<think>reasoning</think> The correct answer is: (B). ", "stop", True),
    ('Need final: "The correct answer is (B)" likely.', "stop", False),
    ('reasoning</think>Need final: "The correct answer is (B)"', "stop", False),
    ("reasoning</think>The correct answer is (B) but maybe A", "stop", False),
    ("reasoning</think>The correct answer is (B)", "length", False),
    ("reasoning</think>again</think>The correct answer is (B)", "stop", False),
    ("reasoning</think><think>The correct answer is (B)", "stop", False),
])
def test_answer_region_requires_stop_and_exact_unambiguous_suffix(raw, finish, exact):
    result = inspection.answer_region(dict(text=raw, finish_reason=finish, gold="B"), PROFILE)
    assert (result["status"] == "exact_post_think_answer") is exact
    assert result["correct"] == (1 if exact else None)


def test_raw_http_cutoff_and_full_reconstruction_preserves_originals(tmp_path):
    run = write_run(tmp_path)
    before = {str(p): probe.sha(p) for p in run.rglob("*.json")}
    row = inspection.inspect_run(run / "completion-controls.json")
    assert row["status"] == "verified", row
    assert row["verified_responses"] == 30 and row["inputs_unchanged"]
    counts = inspection.totals(row["details"])
    assert counts["cutoff_correct"] == 18 and counts["full_correct"] == 24
    assert counts["transitions"] == {"0->1": 12, "1->0": 6, "1->1": 12}
    assert counts["exact_post_think"] == 30 and counts["exact_correct"] == 24
    assert counts["exact_scorer_disagreements"] == 0
    assert all(probe.sha(Path(p)) == sha for p,sha in before.items())


@pytest.mark.parametrize("fault", ["prompt", "payload", "record", "protocol", "pt", "missing_http", "profile", "config", "cleanup"])
def test_inconsistent_saved_evidence_is_refused(tmp_path, fault):
    run = write_run(tmp_path)
    path = run / "completion-controls.json"
    report = json.loads(path.read_text())
    if fault == "prompt": probe.save(run / "prompt-token-ids.json", {"different": [1]})
    if fault == "payload":
        file = next(run.rglob("request.json"))
        value = json.loads(file.read_text())
        value["payload"]["max_tokens"] = 1024
        probe.save(file, value)
    if fault == "record": next(iter(report["arms"][0]["responses"].values()))["text"] += "forged"
    if fault == "protocol": report["completion_protocol"]["seed"] = 999
    if fault == "pt": report["arms"][1]["matrix_sha256"] = "wrong"
    if fault == "missing_http": next(run.rglob("response.json")).unlink()
    if fault == "profile": report["question_history"]["profile_id"] = "wrong"
    if fault == "config": report["config"]["served_model_name"] = "different"
    if fault == "cleanup": report["arms"][0]["server"]["cleanup_complete"] = False
    probe.save(path, report)
    row = inspection.inspect_run(path)
    assert row["status"] == "failed" and row["error"]


def test_parallel_inspection_ignores_order_devices_and_incomplete_runs(tmp_path):
    first = write_run(tmp_path, "z-later-name", "revision-two", (4, 5, 6, 7))
    write_run(tmp_path, "a-earlier-name", "revision-one")
    broken = tmp_path / "oscar-accuracy-diagnosis-failed"
    broken.mkdir()
    probe.save(broken / "completion-controls.json", dict(status="failed", error="old startup failure"))
    # A copied report is not a new independent observation.
    shutil.copytree(first, tmp_path / "oscar-accuracy-diagnosis-copy")
    output = tmp_path / "inspection"
    output.mkdir()
    result = inspection.inspect(tmp_path, output)
    assert result["status"] == "completed" and result["comparison_status"] == "completed"
    assert sorted(r["status"] for r in result["runs"]) == ["duplicate", "skipped", "verified", "verified"]
    assert len(result["cohorts"]) == 1
    cohort = result["cohorts"][0]
    assert cohort["by_arm"]["new_first"]["n"] == 20
    assert cohort["cross_environment"][0]["exact_pairs"] == 30
    assert cohort["cross_environment"][0]["exact_answer_changes"] == 0
    assert result["examples"] and len(json.dumps(result)) < 48000
    assert result["inputs_unchanged"]


def test_missing_or_conflicting_environment_evidence_is_not_promoted(tmp_path):
    output = tmp_path / "inspection"
    output.mkdir()
    assert inspection.inspect(tmp_path, output)["status"] == "partial"
    first = write_run(tmp_path)
    assert inspection.inspect(tmp_path, output)["comparison_status"] == "partial"
    other = tmp_path / "oscar-accuracy-diagnosis-copy"
    shutil.copytree(first, other)
    path = other / "completion-controls.json"
    report = json.loads(path.read_text())
    report["devices"] = [4,5,6,7]
    probe.save(path, report)
    result = inspection.inspect(tmp_path, output)
    assert result["status"] == "partial" and not result["cohorts"]
    assert all(r["status"] == "failed" for r in result["runs"])


def test_distinct_cohorts_and_changed_inputs_cannot_claim_complete_comparison(tmp_path, monkeypatch):
    write_run(tmp_path, "one", "revision-one")
    other = write_run(tmp_path, "two", "revision-two")
    path = other / "completion-controls.json"
    report = json.loads(path.read_text())
    report["comparison_identity"]["model"] = "different-model"
    probe.save(path, report)
    output = tmp_path / "inspection"
    output.mkdir()
    result = inspection.inspect(tmp_path, output)
    assert len(result["cohorts"]) == 2 and result["comparison_status"] == "partial"
    monkeypatch.setattr(completion, "hashes", lambda *a: {})
    result = inspection.inspect(tmp_path, output)
    assert result["status"] == "partial" and not result["inputs_unchanged"] and not result["cohorts"]


def test_equal_accuracy_does_not_hide_different_answers_or_unclassified_pairs():
    def row(option, exact=True):
        return dict(full=dict(answer=option), answer_region=dict(
            status="exact_post_think_answer" if exact else "unclassified", option=option if exact else None))
    result = inspection.compare({"one": row("A"), "two": row("B")}, {"one": row("B"), "two": row("A", False)})
    assert result == dict(compared=2, full_answer_changes=2, exact_pairs=1, exact_answer_changes=1)
    with pytest.raises(ValueError, match="request set"):
        inspection.compare({"one": row("A")}, {})


def test_cli_selects_cpu_and_skips_model_and_historical_scans(tmp_path, monkeypatch):
    from tools import discover_python, phase
    def discover(root, required, explicit):
        assert required == ["json"]
        return dict(executable=sys.executable)
    called = []
    monkeypatch.setattr(discover_python, "discover", discover)
    monkeypatch.setattr(phase, "run_phase", lambda name, cmd, **kw:
        called.append(cmd) or SimpleNamespace(returncode=1, cleanup_complete=True, timed_out=False))
    assert diagnosis.main(["--inspect-completions", "--shared-dir", str(tmp_path), "--output", str(tmp_path/"out")]) == 1
    assert "--inspect-completions" in called[0]
    def forbidden(*a): raise AssertionError("must not start model or scan historical benchmark")
    monkeypatch.setattr(diagnosis, "model_controls", forbidden)
    monkeypatch.setattr(diagnosis, "saved_models", forbidden)
    monkeypatch.setattr(inspection, "inspect", lambda *a: dict(status="completed"))
    assert diagnosis.worker(SimpleNamespace(inspect_completions=True, shared_dir=tmp_path, output=tmp_path)) == 0
    assert set(json.loads((tmp_path/"report.json").read_text())["phases"]) == {"completion_inspection"}


def test_real_shell_cpu_audit_after_shared_mount_move(tmp_path):
    shared = tmp_path / "before"
    shared.mkdir()
    write_run(shared, "one", "revision-one")
    write_run(shared, "two", "revision-two", (4, 5, 6, 7))
    shared.rename(tmp_path / "after")
    shared = tmp_path / "after"
    result = subprocess.run(["bash", "scripts/diagnose_accuracy.sh", "--inspect-completions", "--shared-dir", str(shared)],
        cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, OSCAR_PYTHON=sys.executable),
        capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("DIAG_COMPLETION_INSPECTION ")]
    assert len(lines) == 1
    data = json.loads(lines[0].split(" ", 1)[1])
    assert data["comparison_status"] == "completed" and data["cohorts"][0]["by_arm"]["native_first"]["n"] == 20
