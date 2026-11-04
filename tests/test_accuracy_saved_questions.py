"""Archive #180: saved-question evidence, scoring spans and no-inference CLI."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools import accuracy_diagnosis as diagnosis
from tools import accuracy_question_controls as questions
from tools import accuracy_saved_questions as saved
from tools import accuracy_saved_benchmark as scorer
from tools import collect_benchmark_regression as collector
from tools import probe_model_regression as probe
from tools.accuracy_saved_controls import ARMS

PROFILE = dict(name="first_option_postprocess", options="ABCD", cushion=True,
    patterns=[r"answer is ([ABCD])", r"([ABCD])"], cushion_start=1,
    model_postprocessor=dict(name="identity"))


def body(text="The answer is A", tokens=None, finish="stop"):
    tokens = tokens or ["The answer is ", "A"]
    return dict(usage=dict(prompt_tokens=3, completion_tokens=len(tokens)), choices=[dict(
        text=text, finish_reason=finish, logprobs=dict(tokens=tokens, token_logprobs=[-.1]*len(tokens),
        top_logprobs=[{"A": -.1, "B": -.2} for _ in tokens]))])


def write_run(shared, name, revision):
    run = shared / ("oscar-accuracy-diagnosis-"+name)
    run.mkdir()
    prompts = {k: [1, 2, i] for i, k in enumerate(("drop_a", "drop_b", "gain_c", "stable_d"))}
    probe.save(run / "prompt-token-ids.json", prompts)
    profile_id = probe.digest(PROFILE)
    identity = dict(question_profile=profile_id, output_tokens=questions.PROTOCOL,
                    prompts={k: probe.digest(v) for k, v in prompts.items()})
    report = dict(status="completed", config=dict(served_model_name="test"), devices=[0, 1, 2, 3],
        service_checkout=dict(revision=revision), artifact_signature="build-"+revision,
        question_protocol=questions.PROTOCOL, question_history=dict(profile=PROFILE, profile_id=profile_id),
        comparison_identity=identity, prompts={k: dict(tokens=len(v), sha256=probe.digest(v)) for k, v in prompts.items()},
        retained_provenance={k: dict(gold="A", prompt_sha256=collector.digest(f"question {i}"), prompt_token_sha256=probe.digest(v))
                             for i, (k, v) in enumerate(prompts.items())}, arms=[])
    for name, matrix in ARMS.items():
        arm = dict(name=name, native=matrix is None, matrix_sha256=matrix, status="completed",
            route_evidence=dict(status="passed"), server=dict(cleanup_complete=True),
            release=dict(status="passed"), responses={})
        report["arms"].append(arm)
        for case, ids in prompts.items():
            for mode in questions.PROTOCOL["modes"]:
                key = mode+"_"+case
                folder = run / name / "requests" / (key+"-unique")
                folder.mkdir(parents=True)
                response = body()
                if name.startswith("new") and case.startswith("drop"):
                    response = body("B seems plausible", ["B", " seems plausible"])
                probe.save(folder / "request.json", dict(payload=questions.payload(report["config"], ids)))
                probe.save(folder / "response.json", dict(status="passed", body=response))
                arm["responses"][key] = questions.response_record(response, ids, "A", PROFILE)
    probe.save(run / "question-controls.json", report)
    return run


@pytest.fixture
def archive(tmp_path):
    return write_run(tmp_path, "one", diagnosis.HISTORICAL_REVISIONS[0])


def test_full_http_audit_preserves_inputs_and_describes_matches_and_divergences(archive):
    before = {str(p): probe.sha(p) for p in archive.rglob("*.json")}
    row = saved.inspect_run(archive / "question-controls.json")
    assert row["status"] == "verified" and row["verified_responses"] == 48 and row["inputs_unchanged"]
    assert all(probe.sha(p) == sha for p, sha in before.items())
    detail = row["details"]["new_first"]["serial_a_drop_a"]
    assert detail["cushion"] and not detail["correct"] and detail["match_span"] == [0, 1]
    assert detail["match_context"] == "B seems plausible"
    pair = next(r for r in row["comparisons"] if r["contrast"] == "pt_first" and r["request"] == "serial_a_drop_a")
    assert pair["first_divergence"]["step"] == 0
    assert pair["first_divergence"]["left"]["top_two_gap"] == pytest.approx(.1)
    assert pair["answer_changed"]


@pytest.mark.parametrize("kind", ["payload", "http", "prompt", "matrix", "record", "missing", "cohort"])
def test_corrupted_evidence_is_rejected(archive, kind):
    path = archive / "question-controls.json"
    report = json.loads(path.read_text())
    folder = archive / "old_first/requests/serial_a_drop_a-unique"
    if kind in ("payload", "http"):
        file = folder / ("request.json" if kind == "payload" else "response.json")
        value = json.loads(file.read_text())
        if kind == "payload": value["payload"]["seed"] = 999
        else: value["body"]["choices"][0]["text"] = "answer is B"
        probe.save(file, value)
    elif kind == "prompt": probe.save(archive / "prompt-token-ids.json", {"wrong": [1, 2, 3]})
    elif kind == "matrix": report["arms"][0]["matrix_sha256"] = probe.OLD
    elif kind == "record": report["arms"][0]["responses"]["serial_a_drop_a"]["correct"] = False
    elif kind == "missing": (folder / "response.json").unlink()
    else: report["comparison_identity"]["prompts"]["drop_a"] = "bad"
    probe.save(path, report)
    result = saved.inspect_run(path)
    assert result["status"] == "failed" and result["error"]


def test_incomplete_original_is_reported_but_not_promoted(archive):
    path = archive / "question-controls.json"
    report = json.loads(path.read_text()); report["status"] = "failed"
    probe.save(path, report)
    result = saved.inspect_run(path)
    assert result["status"] == "skipped" and result["original_status"] == "failed"
    assert "comparisons" not in result


@pytest.mark.parametrize("v1", [False, True])
def test_spans_are_in_postprocessed_text_not_raw_text(v1):
    profile = copy.deepcopy(PROFILE)
    profile["model_postprocessor"] = dict(name="extract_non_reasoning_content", think_start_token="<think>", think_end_token="</think>")
    if v1: profile["name"] = "first_option_postprocess_v1"
    text = "<think>answer is B</think>" + "x"*300 + " answer is A"
    record = questions.response_record(body(text), [1, 2, 3], "A", profile)
    result = saved.answer_context(record, profile)
    assert result["answer"] == "A" and "answer is B" not in result["match_context"]
    assert result["scoring_chars"] == (200 if v1 else 312)


def test_end_of_sequence_divergence_and_no_postdivergence_comparison():
    left = questions.response_record(body(tokens=["A", "A"]), [1, 2, 3], "A", PROFILE)
    right = questions.response_record(body(tokens=["A"]), [1, 2, 3], "A", PROFILE)
    pair = saved.divergence(left, right)
    assert pair["first_divergence"]["step"] == 1 and pair["first_divergence"]["right"]["ended"]


def test_parallel_two_run_inspection_has_bounded_summary(tmp_path, monkeypatch):
    for i, rev in enumerate(diagnosis.HISTORICAL_REVISIONS): write_run(tmp_path, str(i), rev)
    # Real spawned workers validate all 96 HTTP records; no model modules imported.
    monkeypatch.setattr(saved, "available_cpus", lambda: 2)
    monkeypatch.setattr(questions, "historical", lambda shared: dict(profile_id=probe.digest(PROFILE),
        categories={}, question_changes={}, net_correct_change=-32, changes=[], sources={},
        cases={collector.digest(f"question {i}"): dict(gold="A") for i in range(4)}))
    monkeypatch.setattr(saved, "historical_categories", lambda evidence: {collector.digest(f"question {i}"): {} for i in range(4)})
    out = tmp_path / "out"; out.mkdir()
    result = saved.inspect(tmp_path, out)
    assert result["status"] == "completed" and result["parallelism"]["workers"] == 2
    assert len(result["runs"]) == 2 and result["inputs_unchanged"]
    assert len(json.dumps(result)) <= 48000
    assert all(r["verified_responses"] == 48 for r in result["runs"])


def test_historical_categories_are_distributions_not_arbitrary_run_pairs(tmp_path):
    from tools.collect_benchmark_regression import RUNS
    runs = []
    for side, names in RUNS.items():
        for name in names:
            runs.append(dict(run=name, status="reproduced", details=[dict(prompt_sha256="q",
                answer="A", cushion=side == "new", correct=side == "old")]))
    path = tmp_path / "receipt.json"; probe.save(path, dict(runs=runs))
    assert saved.historical_categories(dict(sources={str(path): probe.sha(path)})) == {
        "q": {"old": {"primary_correct": 10}, "new": {"cushion_wrong": 10}}}


def test_new_cli_forwards_cpu_mode_without_model_imports(tmp_path, monkeypatch):
    from tools import discover_python, phase
    required, commands = [], []
    def discover(root, imports, explicit):
        required.extend(imports)
        return dict(executable=sys.executable)
    monkeypatch.setattr(discover_python, "discover", discover)
    def run(name, command, **kwargs):
        commands.append(command)
        assert kwargs["timeout"] == 600
        return SimpleNamespace(returncode=0, timed_out=False, cleanup_complete=True)
    monkeypatch.setattr(phase, "run_phase", run)
    assert diagnosis.main(["--shared-dir", str(tmp_path), "--inspect-questions"]) == 0
    assert required == ["json"] and "--inspect-questions" in commands[0]
    with pytest.raises(SystemExit): diagnosis.main(["--inspect-questions"])
    file = tmp_path / "not-a-directory"; file.write_text("x")
    with pytest.raises(SystemExit): diagnosis.main(["--shared-dir", str(file), "--inspect-questions"])


def test_worker_mode_does_not_reenter_old_scans_or_model_controls(tmp_path, monkeypatch):
    def forbidden(*args): raise AssertionError("must not run model/old scans")
    monkeypatch.setattr(diagnosis, "model_controls", forbidden)
    monkeypatch.setattr(diagnosis, "saved_models", forbidden)
    monkeypatch.setattr(saved, "inspect", lambda *a: dict(status="completed"))
    assert diagnosis.worker(SimpleNamespace(inspect_questions=True, shared_dir=tmp_path, output=tmp_path)) == 0


def test_shell_requires_explicit_path_noninteractively_and_help_never_prompts():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OSCAR_PYTHON=sys.executable)
    fail = subprocess.run(["bash", "scripts/diagnose_accuracy.sh", "--inspect-questions"],
        cwd=root, env=env, input="", capture_output=True, text=True)
    assert fail.returncode == 2 and "--shared-dir" in fail.stderr
    help_result = subprocess.run(["bash", "scripts/diagnose_accuracy.sh", "--help"],
        cwd=root, env=env, input="", capture_output=True, text=True)
    assert help_result.returncode == 0 and "--inspect-questions" in help_result.stdout


def test_real_shell_cpu_run_checks_both_archives_and_preserves_sources(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shared = tmp_path / "shared directory with spaces"; shared.mkdir()
    for i, rev in enumerate(diagnosis.HISTORICAL_REVISIONS): write_run(shared, str(i), rev)
    cases = {collector.digest(f"question {i}"): dict(prompt=f"question {i}", gold="A") for i in range(127)}
    runs = []
    for names in collector.RUNS.values():
        for name, accuracy in names.items():
            details = [dict(prompt_sha256=key, gold="A", answer="A" if i < round(accuracy*127/100) else "B",
                            correct=int(i < round(accuracy*127/100)), cushion=False) for i, key in enumerate(cases)]
            runs.append(dict(run=name, status="reproduced", accuracy=accuracy, details=details, source_profile=probe.digest(PROFILE)))
    probe.save(shared / "oscar-scored-evidence-fixture.json", dict(schema=1, plan_sha256=collector.PLAN,
        tool_sha256=probe.sha(scorer.__file__), cases=cases, profiles={probe.digest(PROFILE): PROFILE}, runs=runs))
    protected = {str(p): probe.sha(p) for p in shared.rglob("*.json")}
    output = tmp_path / "new report"
    completed = subprocess.run(["bash", "scripts/diagnose_accuracy.sh", "--inspect-questions", "--shared-dir", str(shared),
                               "--output", str(output)], cwd=root,
        env=dict(os.environ, OSCAR_PYTHON=sys.executable, TORCH_DEVICE_BACKEND_AUTOLOAD="0"),
        input="", capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = (output / "summary.txt").read_text()
    assert len(summary) <= 65535 and len(summary.splitlines()) == 2
    assert "DIAG_QUESTION_INSPECTION " in summary and '"verified_responses": 48' in summary
    assert completed.stdout.count("DIAG_QUESTION_INSPECTION ") == 1
    assert all(probe.sha(p) == h for p, h in protected.items())
    result = json.loads((output / "question-inspection.json").read_text())
    assert result["status"] == "completed" and result["historical"]["net_correct_change"] == -32
    assert len(result["historical"]["per_question_categories"]) == 127
