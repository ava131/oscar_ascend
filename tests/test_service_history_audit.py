"""Archive #175/#180/#181: preserve raw evidence and missing-mode uncertainty."""
import json
from pathlib import Path

import pytest

from tools import collect_benchmark_regression as collector
from tools import service_history_audit as audit
from tools.probe_model_regression import digest, save, sha


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, "RUNS", {"old": {"old-run": 1.}, "new": {"new-run": 1.}})
    shared = tmp_path / "shared"
    shared.mkdir()
    cases, raw = {}, []
    for i in range(127):
        prompt = f"question {i}\u0085\u2028\u2029"
        key = collector.digest(prompt)
        cases[key] = dict(prompt=prompt, gold="B")
        prediction = dict(choices=[dict(message=dict(content="work\u2028more</think>\nThe correct answer is (B)",
            reasoning_content="recorded separate reasoning"))]) if i == 0 else "ordinary prose without markers"
        raw.append(dict(prompt=prompt, gold="B", prediction=prediction))
    history = dict(cases=cases, profile={"name": "fixture"}, profile_id=digest({"name": "fixture"}))
    normalized = [collector.normalize(*r) for r in collector.records(raw)]
    data = b"\r\n".join(json.dumps(row, ensure_ascii=False).encode() for row in raw) + b"\r\n"
    collections, scored, paths = [], [], {}
    for side in ("old", "new"):
        folder = tmp_path / side
        (folder / "predictions").mkdir(parents=True)
        path = folder / "predictions" / "answers.jsonl"
        path.write_bytes(data)
        paths[side] = path
        selected = dict(path="predictions/answers.jsonl", sha256=sha(path), records=normalized)
        collections.append(dict(run=side + "-run", folder=str(folder), files=[selected],
            bundle_sha256=collector.digest([(selected["path"], selected["sha256"])])))
        scored.append(dict(run=side + "-run", status="reproduced", prediction_sha256=sha(path),
            source_profile=history["profile_id"]))
    collection = shared / "oscar-benchmark-evidence-fixture.json"
    save(collection, dict(schema=1, plan_sha256=collector.PLAN, runs=collections))
    source = shared / "oscar-scored-evidence-fixture.json"
    save(source, dict(runs=scored))
    history["sources"] = {str(source): sha(source)}
    latest = shared / "oscar-longbench-rerun-fixture"
    latest.mkdir()
    runs = []
    for i in range(10):
        path = latest / f"run-{i}.jsonl"
        path.write_bytes(data)
        runs.append(dict(prediction=str(path), prediction_sha256=sha(path)))
    common = dict(max_out_len=1024, client_config_sha256="config", question_set_sha256="questions")
    save(latest / "plan.json", dict(**common, profile=history["profile"]))
    save(latest / "report.json", dict(**common, status="completed", planned_runs=10,
        questions_per_run=127, runs=runs))
    return shared, history, latest / "report.json", paths


def test_all_cohorts_separate_and_unicode_raw_unchanged(tmp_path, monkeypatch):
    shared, history, latest, paths = fixture(tmp_path, monkeypatch)
    before = {p: sha(p) for p in paths.values()}
    result = audit.audit_history(shared, history, latest, tmp_path / "output")
    report = result["report"]
    assert report["comparison_status"] == "completed"
    assert report["local_verified_runs"] == 12 and report["missing_runs"] == []
    for side, n in (("old", 127), ("new", 127), ("latest", 1270)):
        cohort = report["cohorts"][side]
        assert cohort["n"] == n
        assert cohort["finish_reasons"] == {"unknown": n}
        assert cohort["token_count_vs_cap"] == {"unknown": n}
        assert cohort["thinking_mode"] == "not_established_from_saved_output"
        assert cohort["separate_reasoning"]["records_with_nonempty_field"] == n // 127
        assert cohort["reasoning_marker_states"]["end_only_nonempty_prefix"] == n // 127
        assert "accuracy" not in cohort
    assert before == {p: sha(p) for p in paths.values()}
    for path, expected in result["protected"].items():
        assert sha(path) == expected


@pytest.mark.parametrize("first", ["old", "new"])
def test_namespace_merge_any_order_and_duplicates_do_not_add_samples(tmp_path, monkeypatch, first):
    shared, history, latest, paths = fixture(tmp_path, monkeypatch)
    second = "new" if first == "old" else "old"
    absent = paths[second].with_suffix(".away")
    paths[second].rename(absent)
    one = audit.audit_history(shared, history, latest, tmp_path / "one")["report"]
    assert one["comparison_status"] == "partial" and one["missing_runs"] == [second + "-run"]
    absent.rename(paths[second])
    paths[first].rename(paths[first].with_suffix(".away"))
    two = audit.audit_history(shared, history, latest, tmp_path / "two")["report"]
    assert two["comparison_status"] == "completed" and two["namespace_missing"] == [first + "-run"]
    three = audit.audit_history(shared, history, latest, tmp_path / "three")["report"]
    assert {k: v["n"] for k, v in three["cohorts"].items()} == dict(old=127, new=127, latest=1270)


def test_changed_visible_prediction_is_not_hidden_by_good_receipt(tmp_path, monkeypatch):
    shared, history, latest, paths = fixture(tmp_path, monkeypatch)
    audit.audit_history(shared, history, latest, tmp_path / "first")
    paths["old"].write_bytes(paths["old"].read_bytes() + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        audit.audit_history(shared, history, latest, tmp_path / "second")


def test_receipt_tampering_rejected(tmp_path, monkeypatch):
    shared, history, latest, _ = fixture(tmp_path, monkeypatch)
    report = audit.audit_history(shared, history, latest, tmp_path / "first")["report"]
    receipt = Path(report["receipt"])
    value = json.loads(receipt.read_text())
    value["runs"]["old-run"]["observations"][0]["think_end_count"] = 99
    save(receipt, value)
    with pytest.raises(ValueError, match="content hash mismatch"):
        audit.audit_history(shared, history, latest, tmp_path / "second")


def test_conflicting_valid_receipts_rejected(tmp_path, monkeypatch):
    shared, history, latest, _ = fixture(tmp_path, monkeypatch)
    report = audit.audit_history(shared, history, latest, tmp_path / "first")["report"]
    receipt = Path(report["receipt"])
    value = json.loads(receipt.read_text())
    value["runs"]["old-run"]["observations"][0]["think_end_count"] = 99
    value.pop("payload_sha256")
    value["payload_sha256"] = digest(value)
    save(receipt, value)
    with pytest.raises(ValueError, match="conflicting historical behavior"):
        audit.audit_history(shared, history, latest, tmp_path / "second")


def test_collection_normalization_mismatch_rejected(tmp_path, monkeypatch):
    shared, history, latest, _ = fixture(tmp_path, monkeypatch)
    path = shared / "oscar-benchmark-evidence-fixture.json"
    value = json.loads(path.read_text())
    value["runs"][0]["files"][0]["records"][0]["response_sha256"] = "f" * 64
    save(path, value)
    with pytest.raises(ValueError, match="normalization differs"):
        audit.audit_history(shared, history, latest, tmp_path / "output")


def test_separate_fields_never_scan_prompt_or_invent_empty_missing():
    row = dict(prompt={"reasoning_content": "user text"}, prediction="ordinary")
    assert audit.separate_reasoning_fields(row, "prediction") == []
    row["prediction"] = {"choices": [{"message": {"content": "B", "reasoning_content": ""}}]}
    assert audit.separate_reasoning_fields(row, "prediction")[0]["status"] == "empty"
    row["reasoning"] = None
    assert audit.separate_reasoning_fields(row, "prediction")[0]["status"] == "null"


def test_latest_hash_identity_not_interchangeable(tmp_path, monkeypatch):
    shared, history, latest, _ = fixture(tmp_path, monkeypatch)
    plan = latest.parent / "plan.json"
    value = json.loads(plan.read_text())
    value["question_set_sha256"] = "different"
    save(plan, value)
    with pytest.raises(ValueError, match="report/plan identity mismatch"):
        audit.audit_history(shared, history, latest, tmp_path / "output")


def test_original_receipt_prediction_binding_cannot_change(tmp_path, monkeypatch):
    shared, history, latest, _ = fixture(tmp_path, monkeypatch)
    path = shared / "oscar-benchmark-evidence-fixture.json"
    value = json.loads(path.read_text())
    row = value["runs"][0]
    row["files"][0]["sha256"] = "f" * 64
    row["bundle_sha256"] = collector.digest([(f["path"], f["sha256"]) for f in row["files"]])
    save(path, value)
    with pytest.raises(ValueError, match="original scoring receipt"):
        audit.audit_history(shared, history, latest, tmp_path / "output")


def test_bad_jsonl_reports_physical_record_without_repair(tmp_path):
    path = tmp_path / "malformed.jsonl"
    path.write_bytes(b'{}\n\n{}\n{"unterminated\n')
    protected = {}
    with pytest.raises(ValueError, match="malformed.jsonl physical record 4"):
        audit._read(path, protected, json_lines=True)
