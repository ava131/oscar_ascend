"""Archive #180: immutable saved evidence, partitions and noninteractive CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import accuracy_diagnosis as diagnosis
from tools import accuracy_score_audit as audit
from tools import accuracy_score_breakdown as breakdown
from tools import probe_model_regression as probe
from test_accuracy_score_audit import fixtures, PROFILE


@pytest.fixture
def evidence(tmp_path):
    shared, collections, _ = fixtures(tmp_path)
    output = shared / "oscar-accuracy-diagnosis-20261104T054050"
    output.mkdir()
    summary = audit.audit(shared, output)
    assert summary["historical_responses"] == 2540
    return shared, output / "score-audit.json", collections


def test_stage_separates_planned_quotes_marker_and_terminal_observations():
    examples = [
        ('Need final: "The correct answer is (B)" likely.', "no_end_no_terminal"),
        ('The correct answer is (B)', "no_end_terminal"),
        ('Thinking</think>\nThe correct answer is (B)', "end_present_terminal"),
        ('Thinking</think>\nMaybe B.', "end_present_no_terminal"),
        ('<think>\nThe correct answer is (B)', "unclosed_start"),
    ]
    rows = [audit.observation(text, "B", PROFILE) for text, _ in examples]
    assert [breakdown.stage(r) for r in rows] == [expected for _, expected in examples]
    group = breakdown.run_groups(dict(run="fixture", details=rows))
    assert sum(r["n"] for r in group["by_stage"].values()) == 5
    assert sum(r["original_correct"] for r in group["by_pattern_stage"].values()) == sum(r["correct"] for r in rows)


def test_actual_cli_reads_shared_receipts_after_mount_move_without_original_predictions(evidence, tmp_path):
    shared, _, collections = evidence
    for run in collections:
        from tools import collect_benchmark_regression as collector
        (Path(run["folder"]) / collector.select_predictions(run)["path"]).unlink()
    moved = tmp_path / "different mount with spaces"
    shared.rename(moved)
    before = {str(p): probe.sha(p) for p in moved.rglob("*.json")}
    output = tmp_path / "breakdown"
    result = subprocess.run(["bash", "scripts/diagnose_accuracy.sh", "--score-breakdown",
        "--shared-dir", str(moved), "--output", str(output)],
        cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, OSCAR_PYTHON=sys.executable,
        TORCH_DEVICE_BACKEND_AUTOLOAD="0"), capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = (output / "summary.txt").read_text().splitlines()
    assert len(lines) == 2 and len("\n".join(lines)) < 65535
    assert result.stdout.count("DIAG_SCORE_BREAKDOWN ") == 1
    summary = json.loads(lines[0].split(" ", 1)[1])
    assert summary["original_net_correct_change"] == -32
    assert summary["by_side"]["old"]["original_correct"] == 551
    assert summary["by_side"]["new"]["original_correct"] == 519
    for group in summary["differences"].values():
        assert sum(r["old"]["n"] for r in group.values()) == 1270
        assert sum(r["new"]["n"] for r in group.values()) == 1270
        assert sum(r["net_original_correct"] for r in group.values()) == -32
    full = json.loads((output / "score-breakdown.json").read_text())
    assert len(full["questions"]) == 127 and len(full["per_run"]) == 20
    assert sum(q["net_original_correct"] for q in full["questions"]) == -32
    assert all(q[side]["n"] == 10 for q in full["questions"] for side in ("old", "new"))
    assert full["question_cohorts"]["no_end_present_terminal"]["questions"] == 127
    assert summary["inputs_unchanged"] and all(probe.sha(p) == sha for p, sha in before.items())


def test_mutated_counts_or_receipts_and_incomplete_latest_are_rejected(evidence):
    shared, source, _ = evidence
    original = source.read_bytes()
    report = json.loads(original)
    name = next(iter(report["historical"]))
    report["historical"][name]["details"][0]["flags"]["no_end_marker"] = False
    probe.save(source, report)
    with pytest.raises(ValueError, match="differs from its hashed receipt"):
        breakdown.read_source(shared)
    source.write_bytes(original)
    receipt = Path(next(iter(report["receipt_sources"])))
    data = receipt.read_bytes()
    receipt.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="changed since collection"):
        breakdown.read_source(shared)
    receipt.write_bytes(data)
    report = json.loads(original)
    del report["historical"][name]
    newer = shared / "oscar-accuracy-diagnosis-z-incomplete"
    newer.mkdir()
    probe.save(newer / "score-audit.json", report)
    with pytest.raises(ValueError, match="latest score audit is failed/incomplete"):
        breakdown.read_source(shared)


def test_breakdown_branch_never_starts_services(tmp_path, monkeypatch):
    from types import SimpleNamespace
    def forbidden(*args):
        raise AssertionError("unexpected model/dependency phase")
    monkeypatch.setattr(diagnosis, "model_controls", forbidden)
    monkeypatch.setattr(diagnosis, "dependency_identity", forbidden)
    monkeypatch.setattr(breakdown, "breakdown", lambda *args: dict(status="completed"))
    assert diagnosis.worker(SimpleNamespace(score_breakdown=True, shared_dir=tmp_path, output=tmp_path)) == 0


def test_missing_shared_argument_does_not_consume_stdin(tmp_path):
    result = subprocess.run(["bash", "scripts/diagnose_accuracy.sh", "--score-breakdown"],
        cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, OSCAR_PYTHON=sys.executable),
        input=str(tmp_path) + "\n", capture_output=True, text=True, timeout=10)
    assert result.returncode == 2 and "required: --shared-dir" in result.stderr
    assert not list(tmp_path.iterdir())
