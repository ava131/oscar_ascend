"""Archive #180: accidental lexical matches, preserved scores and CPU export."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import accuracy_diagnosis as diagnosis
from tools import accuracy_score_audit as audit
from tools import accuracy_saved_benchmark as scorer
from tools import accuracy_saved_questions as saved
from tools import collect_benchmark_regression as collector
from tools import probe_model_regression as probe
from test_accuracy_saved_questions import write_run


PROFILE = dict(name="first_option_postprocess", options="ABCD", cushion=True,
    patterns=[r"[Tt]he correct answer is:?\s+\(?([ABCD])\)?", r"1.\s?(.*?)$", r"([ABCD]):"],
    cushion_start=2, model_postprocessor=dict(name="extract_non_reasoning_content",
        think_start_token="<think>", think_end_token="</think>"))


@pytest.mark.parametrize("text,answer,word,multi", [
    ("1. Discuss B first. Article 2 follows", "A", "Article", True),
    ("1x Actually the answer might be B", "A", "Actually", True),
    ("Method: TPB: three layers", "B", "TPB", False),
    ("1. But not in choices", "B", "But", False),
    ("1. Protect Against disease", "A", "Against", False),
])
def test_reported_lexical_counterexamples(text, answer, word, multi):
    row = audit.observation(text, "D", PROFILE)
    assert row["answer"] == answer and row["option_word"] == word
    assert row["flags"]["embedded_letter"] and row["flags"]["multi_option_capture"] == multi
    assert row["flags"]["no_end_marker"] and row["flags"]["scoring_text_equals_raw"]
    assert not row["flags"]["terminal_format_present"]


def test_quote_of_planned_answer_is_not_a_terminal_format_line():
    row = audit.observation('Need final: "The correct answer is (B)" likely. Need verify.', "B", PROFILE)
    assert row["answer"] == "B" and row["correct"] == 1
    assert not row["flags"]["terminal_format_present"]


def test_closed_reasoning_is_removed_but_absent_open_marker_is_not_completion_proof():
    row = audit.observation('The correct answer is (A)\n</think>\nThe correct answer is (B)', "B", PROFILE)
    assert row["answer"] == "B" and row["flags"]["terminal_format_present"]
    assert not row["flags"]["scoring_text_equals_raw"]
    row = audit.observation('<think>The correct answer is (A)', "B", PROFILE)
    assert row["answer"] == "A" and row["flags"]["unclosed_start_marker"]
    row = audit.observation('Still thinking. Need decide.', "B", PROFILE)
    assert not row["flags"]["unclosed_start_marker"] and row["flags"]["no_end_marker"]


def test_terminal_disagreement_is_diagnostic_only_not_a_rescore():
    row = audit.observation('Maybe The correct answer is (A), need check.\nThe correct answer is (B)', "B", PROFILE)
    assert row["answer"] == "A" and row["correct"] == 0
    assert row["terminal_format_option"] == "B" and row["flags"]["terminal_format_disagrees"]
    totals = audit.aggregate([row])
    assert totals["original_correct"] == 0 and totals["flags"]["terminal_format_disagrees"] == 1


def fixtures(tmp_path):
    shared = tmp_path / "shared directory"; shared.mkdir()
    profile_id = probe.digest(PROFILE)
    cases = {collector.digest(f"question {i}"): dict(prompt=f"question {i}", gold="A") for i in range(127)}
    collections, scored = [], []
    for names in collector.RUNS.values():
        for name, accuracy in names.items():
            folder = tmp_path / "archives" / name
            path = folder / "predictions/vllm-api-stream-chat/LongBenchv2.jsonl"
            path.parent.mkdir(parents=True)
            rows, details = [], []
            for i, (key, case) in enumerate(cases.items()):
                text = "1. Article follows. B seems likely." if i < round(accuracy*127/100) else "Method TPB: layers."
                rows.append(dict(origin_prompt=case["prompt"], prediction=text, gold=case["gold"]))
                details.append(dict(prompt_sha256=key, gold="A", **scorer.extract(text, PROFILE),
                                    correct=int(i < round(accuracy*127/100))))
            # Include the real observed one-line JSON array in a .jsonl file.
            path.write_text(json.dumps(rows) + "\n")
            collected = collector.collect_run(folder)
            collections.append(collected)
            scored.append(dict(run=name, status="reproduced", accuracy=accuracy, details=details,
                               prediction_sha256=probe.sha(path), source_profile=profile_id))
    probe.save(shared / "oscar-benchmark-evidence-fixture.json", dict(schema=1, plan_sha256=collector.PLAN, runs=collections))
    probe.save(shared / "oscar-scored-evidence-fixture.json", dict(schema=1, plan_sha256=collector.PLAN,
        tool_sha256=probe.sha(scorer.__file__), cases=cases, profiles={profile_id: PROFILE}, runs=scored))
    controls = [write_run(shared, str(i), rev) for i, rev in enumerate(diagnosis.HISTORICAL_REVISIONS)]
    inspection = shared / "oscar-accuracy-diagnosis-z-inspection"; inspection.mkdir()
    probe.save(inspection / "question-inspection.json", dict(status="completed", inputs_unchanged=True,
        runs=[saved.inspect_run(p / "question-controls.json") for p in controls]))
    return shared, collections, scored


def test_actual_shell_merges_two_namespace_collections_without_inference(tmp_path):
    shared, collections, _ = fixtures(tmp_path)
    root = Path(__file__).resolve().parents[1]
    paths = [Path(r["folder"]) / collector.select_predictions(r)["path"] for r in collections]
    protected = {str(p): probe.sha(p) for p in shared.rglob("*.json")}
    original = {p: p.read_bytes() for p in paths}
    for p in paths[10:]: p.unlink()
    def execute(name):
        output = tmp_path / name
        result = subprocess.run(["bash", "scripts/diagnose_accuracy.sh", "--score-audit", "--shared-dir", str(shared),
            "--output", str(output)], cwd=root, env=dict(os.environ, OSCAR_PYTHON=sys.executable,
            TORCH_DEVICE_BACKEND_AUTOLOAD="0"), capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        lines = (output / "summary.txt").read_text().splitlines()
        assert len(lines) == 2 and len("\n".join(lines)) < 65535
        assert result.stdout.count("DIAG_SCORE_AUDIT ") == 1
        return json.loads(lines[0].split(" ", 1)[1])
    first = execute("first-export")
    assert first["comparison_status"] == "partial" and first["historical_runs"] == 10
    assert first["local_verified"] == 10 and len(first["namespace_missing"]) == 10
    for p in paths[:10]: p.unlink()
    for p in paths[10:]: p.write_bytes(original[p])
    second = execute("second-export")
    assert second["comparison_status"] == "completed" and second["historical_responses"] == 2540
    assert second["original_net_correct_change"] == -32
    assert second["by_side"]["old"]["original_correct"] == 551
    assert second["by_side"]["new"]["original_correct"] == 519
    assert second["by_side"]["old"]["flags"]["embedded_letter"] == 1270
    assert second["by_side"]["old"]["finish_reasons"] == {"unknown": 1270}
    assert sum(r["n"] for r in second["controls"]) == 96
    assert sum(second["net_correct_by_pattern"].values()) == -32
    assert second["net_correct_by_match_class"] == {"embedded_letter": -32}
    assert second["inputs_unchanged"] and all(probe.sha(p) == h for p, h in protected.items())


def test_changed_predictions_are_rejected_before_new_statistics(tmp_path):
    shared, collections, scores = fixtures(tmp_path)
    run = collections[0]
    selected = collector.select_predictions(run)
    path = Path(run["folder"]) / selected["path"]
    path.write_text(path.read_text() + "\n")
    row = audit._job(dict(kind="historical", run=run, selected=selected, expected=scores[0], profile=PROFILE, side="old"))
    assert row["status"] == "failed" and "changed since collection" in row["error"]


def test_unicode_budget_preserves_letter_and_all_counts():
    row = audit.observation("文"*1000 + "1. Article" + "尾"*1000, "B", PROFILE)
    row["request"] = "q"
    example = audit._examples([row])[0]
    group = dict(**audit.aggregate([row]), examples=[example]*12)
    summary = dict(by_side={"old": group, "new": group}, controls=[group]*2, errors=[], status="completed")
    result = audit.bounded_summary(summary)
    assert len(json.dumps(result, ensure_ascii=True)) <= 48000
    for group in [*result["by_side"].values(), *result["controls"]]:
        assert group["n"] == 1 and len(group["examples"]) == 12
        assert all("Article" in r["option_context"] for r in group["examples"])


def test_worker_does_not_start_model_or_scan_device_packages(tmp_path, monkeypatch):
    from types import SimpleNamespace
    def forbidden(*args): raise AssertionError("device/old phase called")
    monkeypatch.setattr(diagnosis, "model_controls", forbidden)
    monkeypatch.setattr(diagnosis, "saved_models", forbidden)
    monkeypatch.setattr(audit, "audit", lambda *args: dict(status="completed", comparison_status="partial"))
    assert diagnosis.worker(SimpleNamespace(score_audit=True, shared_dir=tmp_path, output=tmp_path)) == 0
