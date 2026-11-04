"""Archive #180: corrected scores, all-row denominators and order-independent CLI."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools import accuracy_diagnosis as diagnosis
from tools import accuracy_final_score as fixed
from tools import accuracy_saved_benchmark as scorer
from tools import collect_benchmark_regression as collector
from tools import probe_model_regression as probe
from test_accuracy_score_audit import PROFILE


def fixtures(tmp_path):
    shared = tmp_path / "shared evidence"; shared.mkdir()
    profile_id = probe.digest(PROFILE)
    cases = {collector.digest(f"question {i}"): dict(prompt=f"question {i}", gold="A") for i in range(127)}
    collections, scored, expected_fixed = [], [], {}
    for side, names in collector.RUNS.items():
        for name, accuracy in names.items():
            folder = tmp_path / "archives" / name
            path = folder / "predictions/model/LongBenchv2.jsonl"
            path.parent.mkdir(parents=True)
            rows, details = [], []
            correct_count = round(accuracy*127/100)
            expected_fixed[name] = sum(i % 3 == 0 for i in range(correct_count))
            for i, (key, case) in enumerate(cases.items()):
                answer = "A" if i < correct_count else "B"
                if i % 3 == 0:
                    text = f"<think>Checking.</think>\nThe correct answer is ({answer})"
                else:
                    text = "1. Article. B seems likely." if answer == "A" else "Method TPB: layers."
                rows.append(dict(origin_prompt=case["prompt"], prediction=text, gold="A"))
                details.append(dict(prompt_sha256=key, gold="A", **scorer.extract(text, PROFILE),
                    correct=int(answer == "A")))
            path.write_text(json.dumps(rows) + "\n")
            collections.append(collector.collect_run(folder))
            scored.append(dict(run=name, status="reproduced", accuracy=accuracy, details=details,
                               prediction_sha256=probe.sha(path), source_profile=profile_id))
    probe.save(shared / "oscar-benchmark-evidence-fixture.json", dict(schema=1, plan_sha256=collector.PLAN, runs=collections))
    probe.save(shared / "oscar-scored-evidence-fixture.json", dict(schema=1, plan_sha256=collector.PLAN,
        tool_sha256=probe.sha(scorer.__file__), cases=cases, profiles={profile_id: PROFILE}, runs=scored))
    return shared, collections, scored, expected_fixed


@pytest.mark.parametrize("first_side", ["old", "new"])
def test_actual_shell_scores_both_namespaces_in_either_order_without_model(tmp_path, first_side):
    shared, collections, _, expected = fixtures(tmp_path)
    paths = {r["run"]: Path(r["folder"]) / collector.select_predictions(r)["path"] for r in collections}
    original = {p: p.read_bytes() for p in paths.values()}
    sources = {p: p.read_bytes() for p in shared.iterdir()}
    second_side = "new" if first_side == "old" else "old"
    for name in collector.RUNS[second_side]: paths[name].unlink()

    def execute(label):
        output = tmp_path / label
        result = subprocess.run(["bash", "scripts/diagnose_accuracy.sh", "--final-score", "--shared-dir", str(shared),
            "--output", str(output)], cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, OSCAR_PYTHON=sys.executable, TORCH_DEVICE_BACKEND_AUTOLOAD="0"),
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.count("DIAG_FINAL_SCORE ") == 1
        lines = (output / "summary.txt").read_text().splitlines()
        assert len(lines) == 2 and len("\n".join(lines)) < 24000
        return json.loads(lines[0].split(" ", 1)[1])

    first = execute("first")
    assert first["comparison_status"] == "partial" and first["historical_runs"] == 10
    assert "corrected_gap_pp" not in first
    for name in collector.RUNS[first_side]: paths[name].unlink()
    for name in collector.RUNS[second_side]: paths[name].write_bytes(original[paths[name]])
    second = execute("second")
    assert second["comparison_status"] == "completed" and second["historical_responses"] == 2540
    assert second["by_side"]["old"]["original_correct"] == 551
    assert second["by_side"]["new"]["original_correct"] == 519
    assert second["original_gap_pp"] == pytest.approx(-32/1270*100)
    for side, names in collector.RUNS.items():
        group = second["by_side"][side]
        correct = sum(expected[name] for name in names)
        assert group["n"] == 1270 and group["corrected_correct"] == correct
        assert group["corrected_accuracy"] == pytest.approx(100*correct/1270)
        assert group["invalid_or_missing_answers"] == 840
        assert group["accepted_with_unknown_finish"] == 430
        assert group["finish_reasons"] == {"unknown": 1270}
    # Receipt copies/repeated execution do not add observations.
    again = execute("repeat")
    assert again["by_side"] == second["by_side"]
    assert again["inputs_unchanged"] and again["quality_acceptance"] == "not_measured"
    assert all(p.read_bytes() == data for p, data in sources.items())
    assert all(p.read_bytes() == original[p] for p in paths.values() if p.exists())


def test_changed_raw_predictions_fail_even_with_previous_good_receipt(tmp_path):
    shared, collections, scores, _ = fixtures(tmp_path)
    run = collections[0]; selected = collector.select_predictions(run)
    path = Path(run["folder"]) / selected["path"]
    job = dict(run=run, selected=selected, expected=scores[0], profile=PROFILE, side="old")
    assert fixed._score_job(job)["status"] == "verified"
    path.write_text(path.read_text() + "\n")
    row = fixed._score_job(job)
    assert row["status"] == "failed" and "changed since collection" in row["error"]


@pytest.mark.parametrize("fault", ["duplicate", "response", "original", "corrected", "finish", "missing"])
def test_shared_receipt_integrity(tmp_path, fault):
    _, collections, scores, _ = fixtures(tmp_path)
    run = collections[0]; selected = collector.select_predictions(run)
    row = fixed._score_job(dict(run=run, selected=selected, expected=scores[0], profile=PROFILE, side="old"))
    assert row["status"] == "verified"
    row = copy.deepcopy(row)
    if fault == "duplicate": row["details"][1] = row["details"][0]
    if fault == "response": row["details"][0]["response_sha256"] = "changed"
    if fault == "original": row["details"][0]["original"]["correct"] = 0
    if fault == "corrected": row["details"][0]["corrected"]["correct"] = 0
    if fault == "finish": row["details"][0]["corrected"]["finish_reason"] = "stop"
    if fault == "missing": row["details"].pop()
    with pytest.raises(ValueError):
        fixed._validate_receipt(row, {r["run"]: r for r in scores}, probe.digest(PROFILE), {run["run"]: selected})


def test_worker_routes_to_corrected_scoring_without_device_phases(tmp_path, monkeypatch):
    def forbidden(*a, **kw): raise AssertionError("device or legacy audit invoked")
    monkeypatch.setattr(diagnosis, "model_controls", forbidden)
    monkeypatch.setattr(diagnosis, "saved_models", forbidden)
    monkeypatch.setattr(fixed, "score", lambda *a: dict(status="completed", comparison_status="partial"))
    assert diagnosis.worker(SimpleNamespace(final_score=True, shared_dir=tmp_path, output=tmp_path)) == 0


def test_invalid_source_reasoning_contract_is_not_silently_relaxed(tmp_path):
    _, collections, scores, _ = fixtures(tmp_path)
    run = collections[0]; profile = dict(PROFILE, model_postprocessor={"name": "unknown"})
    row = fixed._score_job(dict(run=run, selected=collector.select_predictions(run),
        expected=scores[0], profile=profile, side="old"))
    assert row["status"] == "failed" and "contract" in row["error"]


def test_stale_good_receipt_does_not_hide_a_changed_local_prediction(tmp_path, monkeypatch):
    shared, collections, _, _ = fixtures(tmp_path)
    output = tmp_path / "out"; output.mkdir()
    monkeypatch.setattr(fixed, "worker_capacity", lambda jobs: dict(workers=1))
    assert fixed.score(shared, output)["comparison_status"] == "completed"
    run = collections[0]
    path = Path(run["folder"]) / collector.select_predictions(run)["path"]
    path.write_text(path.read_text() + "\n")
    result = fixed.score(shared, output)
    assert result["status"] == "failed" and result["comparison_status"] == "partial"
    assert result["errors"] and "corrected_gap_pp" not in result


def test_conflicting_shared_corrected_answers_fail_instead_of_selecting_latest(tmp_path, monkeypatch):
    shared, _, _, _ = fixtures(tmp_path)
    output = tmp_path / "out"; output.mkdir()
    monkeypatch.setattr(fixed, "worker_capacity", lambda jobs: dict(workers=1))
    first = fixed.score(shared, output)
    value = json.loads(Path(first["snapshot"]).read_text())
    row = value["runs"][0]["details"][0]["corrected"]
    row.update(answer="D", correct=0)
    probe.save(shared / "oscar-final-score-evidence-conflict.json", value)
    with pytest.raises(ValueError, match="conflicting corrected-score receipts"):
        fixed.score(shared, output)
