"""Archive #175/#180: failed/incompatible environments remain visible."""
import json

import pytest

from tools.service_contract_audit import compare_previous_contracts, contract_differences
from tools.probe_model_regression import digest, save


def write_report(tmp_path, name, contract, **kwargs):
    path = tmp_path / ("oscar-service-check-" + name) / "report.json"
    path.parent.mkdir()
    save(path, dict(comparison_contract=contract, comparison_identity=digest(contract), **kwargs))
    return path


def test_failed_contracts_still_explain_every_different_field(tmp_path):
    current = dict(config=dict(dtype="bf16", budget=16384), helpers={"trace": "new"})
    old = dict(config=dict(dtype="bf16", budget=8192), helpers={"trace": "old"})
    write_report(tmp_path, "failed", old, status="failed", inputs_unchanged=None)
    result = compare_previous_contracts(tmp_path, current, digest(current))
    row = result["reports"][0]
    assert row["original_status"] == "failed"
    assert row["status"] == "verified" and not row["compatible"]
    assert not row["numerical_comparison_eligible"]
    assert {d["path"] for d in row["differences"]} == {"/config/budget", "/helpers/trace"}


def test_matching_failed_is_not_numerical_evidence(tmp_path):
    current = {"config": {"budget": 16384}}
    write_report(tmp_path, "a", current, status="failed", inputs_unchanged=True)
    write_report(tmp_path, "b", current, status="completed", inputs_unchanged=True)
    result = compare_previous_contracts(tmp_path, current, digest(current))
    assert result["compatible"] == 2
    assert [r["numerical_comparison_eligible"] for r in result["reports"]] == [False, True]


def test_hash_mismatch_is_invalid_and_never_pairable(tmp_path):
    current = {"config": {"budget": 16384}}
    path = write_report(tmp_path, "a", current, status="completed", inputs_unchanged=True)
    value = json.loads(path.read_text())
    value["comparison_contract"]["config"]["budget"] = 0
    save(path, value)
    result = compare_previous_contracts(tmp_path, current, digest(current))
    assert result["invalid"] == 1 and result["compatible"] == 0
    assert "hash mismatch" in result["reports"][0]["error"]


def test_missing_contract_and_self_exclusion(tmp_path):
    current = {"x": 1}
    self_path = write_report(tmp_path, "self", current, status="running")
    other = tmp_path / "oscar-service-check-old" / "report.json"
    other.parent.mkdir()
    save(other, dict(status="failed"))
    result = compare_previous_contracts(tmp_path, current, digest(current), exclude_report=self_path)
    assert len(result["reports"]) == 1 and result["reports"][0]["status"] == "unavailable"


def test_current_tampered_contract_fails():
    with pytest.raises(ValueError, match="current comparison contract"):
        compare_previous_contracts("/unneeded", {"x": 1}, "wrong")


def test_malformed_report_root_is_reported_not_ignored(tmp_path):
    path = tmp_path / "oscar-service-check-bad" / "report.json"
    path.parent.mkdir()
    path.write_text("[]")
    result = compare_previous_contracts(tmp_path, {}, digest({}))
    assert result["invalid"] == 1
    assert result["reports"][0]["error"] == "ValueError: saved service report is not an object"


def test_differences_preserve_null_missing_types_and_array_order():
    rows = contract_differences({"a": None, "b": True, "c": [1, 2]}, {"b": 1, "c": [2, 1], "d": None})
    assert {(r["path"], r["kind"]) for r in rows} == {
        ("/a", "removed"), ("/b", "changed"), ("/c/0", "changed"), ("/c/1", "changed"), ("/d", "added")}
    assert contract_differences({"enabled": True}, {"enabled": 1}) == [
        dict(path="/enabled", kind="changed", left=True, right=1)]
