"""Archive #180: saved tensor comparisons cannot outrun their input coverage."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from tools import service_trace_compare as compare


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def trace(root, values=(1., 2., 3.), *, layer=3, step=0, dtype=torch.float32):
    root.mkdir()
    tensor = torch.tensor(values, dtype=dtype)
    path = root / "values.pt"
    torch.save(tensor, path)
    key = dict(case="real-question", phase="prefill", step=step, layer=layer, boundary="attention_output", rank=0)
    record = dict(**key, status="captured", input_token_ids_sha256=digest([1, 2, 3]),
                  positions_sha256=digest([0, 1, 2]), logical_metadata_sha256=digest({"query_length": 3}),
                  tensor=dict(path=path.name, sha256=compare.sha(path), shape=list(tensor.shape), dtype=str(dtype)))
    data = dict(schema_version=1, status="completed", metadata={"devices": [0, 1, 2, 3]},
                expected_keys=[key], records=[record])
    save(root, data)
    return data


def save(root, data):
    (root / "trace.json").write_text(json.dumps(data))


def test_actual_tensors_compare_with_descriptive_metrics_and_no_quality_pass(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    data = trace(right, (1., 2., 5.))
    data["metadata"]["devices"] = [4, 5, 6, 7]
    data["records"][0]["physical_page_ids"] = [100, 75]
    save(right, data)
    report = compare.compare_traces(left, right)
    assert report["status"] == "completed"
    assert report["quality_acceptance"] == "not_measured"
    assert report["rows"][0]["max_abs"] == pytest.approx(2.)
    assert report["rows"][0]["rms"] == pytest.approx((4/3)**.5)
    assert report["rows"][0]["cosine"] == pytest.approx(20 / (14*30)**.5)
    assert report["inputs_unchanged"]
    assert report["earliest_observed_changed_layers"][0]["layer"] == 3
    assert report["rows"][0]["value_equal"] is False


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_equal_values_have_zero_error_and_byte_identity(tmp_path, dtype):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left, dtype=dtype)
    trace(right, dtype=dtype)
    report = compare.compare_traces(left, right)
    assert report["status"] == "completed"
    assert report["rows"][0]["value_equal"] is True
    assert report["rows"][0]["bitwise_equal"] is True
    assert report["rows"][0]["max_abs"] == 0
    assert report["earliest_observed_changed_layers"] == []


@pytest.mark.parametrize("field", compare.IDENTITY_FIELDS)
def test_different_input_identity_prevents_numeric_comparison(tmp_path, field):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    data = trace(right)
    data["records"][0][field] = digest("different")
    # A mismatched input must be rejected before opening even an invalid tensor.
    data["records"][0]["tensor"]["path"] = "absent.pt"
    save(right, data)
    report = compare.compare_traces(left, right)
    assert report["status"] == "partial"
    assert report["rows"][0]["status"] == "input_mismatch"
    assert report["compared"] == 0
    assert "max_abs" not in report["rows"][0]


def test_missing_raw_token_identity_is_not_substituted_with_string_identity(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    data = trace(right)
    del data["records"][0]["input_token_ids_sha256"]
    data["records"][0]["token_strings_sha256"] = digest(["1", "2", "3"])
    save(right, data)
    report = compare.compare_traces(left, right)
    assert report["status"] == "partial"
    assert report["rows"][0]["status"] == "identity_unavailable"


@pytest.mark.parametrize("fault", ["missing", "skipped", "undeclared", "incomplete", "empty"])
def test_missing_capture_never_becomes_complete_coverage(tmp_path, fault):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    data = trace(right)
    if fault == "missing":
        data["records"] = []
    elif fault == "skipped":
        data["records"][0].update(status="skipped", reason="graph bypassed Python hook")
    elif fault == "undeclared":
        del data["expected_keys"]
    elif fault == "incomplete":
        data["status"] = "partial"
    else:
        data["records"] = []
        data["expected_keys"] = []
    save(right, data)
    report = compare.compare_traces(left, right)
    assert report["status"] == "partial"
    assert report["right"]["coverage"]["status"] == "partial"


@pytest.mark.parametrize("fault", ["hash", "shape", "dtype", "payload", "traversal", "symlink", "oversize"])
def test_corrupt_or_inconsistent_tensor_is_rejected(tmp_path, fault):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    data = trace(right)
    entry = data["records"][0]["tensor"]
    limit = compare.MAX_TENSOR_BYTES
    if fault == "hash":
        (right / "values.pt").write_bytes(b"corrupt")
    elif fault in ("shape", "dtype"):
        entry[fault] = [99] if fault == "shape" else "torch.float16"
    elif fault == "payload":
        (right / "values.pt").write_bytes(b"not a torch payload")
        entry["sha256"] = compare.sha(right / "values.pt")
    elif fault == "traversal":
        entry["path"] = "../left/values.pt"
    elif fault == "symlink":
        (right / "outside.pt").symlink_to(left / "values.pt")
        entry["path"] = "outside.pt"
    else:
        limit = 1
    save(right, data)
    report = compare.compare_traces(left, right, max_tensor_bytes=limit)
    assert report["status"] == "failed"
    assert report["rows"][0]["status"] == "invalid_tensor"


@pytest.mark.parametrize("values", [(float("nan"),), (float("inf"),), (-float("inf"),)])
def test_nonfinite_not_accepted_even_when_both_tensors_match(tmp_path, values):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left, values)
    trace(right, values)
    report = compare.compare_traces(left, right)
    assert report["status"] == "failed"
    assert report["rows"][0]["status"] == "nonfinite"


def test_empty_tensor_is_unmeasured(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left, ())
    trace(right, ())
    report = compare.compare_traces(left, right)
    assert report["status"] == "partial"
    assert report["rows"][0]["status"] == "empty_tensor"


def test_zero_vectors_and_signed_zero_are_explicit(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left, (0.,))
    trace(right, (-0.,))
    row = compare.compare_traces(left, right)["rows"][0]
    assert row["value_equal"] and not row["bitwise_equal"]
    assert row["max_abs"] == row["rms"] == 0
    assert row["cosine"] is None


@pytest.mark.parametrize("dtype,left_values,right_values,expected", [
    (torch.uint8, (0, 1, 255), (255, 1, 0), 255),
    (torch.int32, (-2147483648, 0), (2147483647, 0), 4294967295),
    (torch.int64, (2**62,), (2**62+1,), 1),
    (torch.int64, (-2**63,), (2**63-1,), 2**64-1),
    (torch.bool, (False, True), (True, True), 1),
])
def test_integer_cache_codes_and_tags_use_exact_differences(tmp_path, dtype, left_values, right_values, expected):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left, left_values, dtype=dtype)
    trace(right, right_values, dtype=dtype)
    report = compare.compare_traces(left, right)
    assert report["status"] == "completed"
    row = report["rows"][0]
    assert row["max_abs"] == expected and type(row["max_abs"]) is int
    assert row["value_equal"] is False
    assert row["changed_elements"] == sum(a != b for a, b in zip(left_values, right_values))
    assert row["metric_arithmetic"].startswith("exact integer")


def test_declared_shape_or_dtype_mismatch_across_sides_rejected(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left, (1., 2.))
    trace(right, (1., 2., 3.))
    assert compare.compare_traces(left, right)["rows"][0]["status"] == "tensor_mismatch"


def test_duplicate_record_prevents_ambiguous_pairing(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    data = trace(right)
    data["records"].append(copy.deepcopy(data["records"][0]))
    save(right, data)
    report = compare.compare_traces(left, right)
    assert report["status"] == "failed"
    assert "duplicate trace key" in report["error"]


def test_repeat_control_metrics_are_joined_at_identical_keys(tmp_path):
    paths = [tmp_path / name for name in ("a", "b", "ar", "br")]
    for path, values in zip(paths, [(1., 2.), (1., 4.), (1., 2.25), (1., 4.5)]):
        trace(path, values)
    report = compare.compare_with_repeats(paths[0], paths[1], left_repeat=paths[2], right_repeat=paths[3])
    assert report["status"] == "completed"
    point = report["pointwise"][0]
    assert point["cross"]["max_abs"] == pytest.approx(2.)
    assert point["left_repeat"]["max_abs"] == pytest.approx(.25)
    assert point["right_repeat"]["max_abs"] == pytest.approx(.5)
    assert report["quality_acceptance"] == "not_measured"


def test_repeat_at_different_step_never_supplies_a_noise_control(tmp_path):
    left, right, repeat = (tmp_path / name for name in ("left", "right", "repeat"))
    trace(left)
    trace(right)
    trace(repeat, step=1)
    report = compare.compare_with_repeats(left, right, left_repeat=repeat)
    assert report["status"] == "partial"
    assert report["pointwise"][0]["left_repeat"] is None


def test_earliest_observed_layer_does_not_claim_unmatched_predecessor_was_equal(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    a = trace(left)
    b = trace(right, (1., 2., 7.))
    for data in (a, b):
        for layer in (1, 9):
            key = dict(data["expected_keys"][0], layer=layer)
            data["expected_keys"].append(key)
            data["records"].append(dict(data["records"][0], layer=layer))
    b["records"][1]["positions_sha256"] = digest("different first layer input")
    save(left, a)
    save(right, b)
    report = compare.compare_traces(left, right)
    assert report["status"] == "partial"
    assert report["earliest_observed_changed_layers"][0]["layer"] == 3
    assert "not the first causal defect" in report["earliest_scope"]
    assert report["counts"]["input_mismatch"] == 1


def test_tensor_mutation_during_comparison_is_detected(tmp_path, monkeypatch):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    trace(right)
    original = compare._pair
    def change_after_read(*args, **kwargs):
        row = original(*args, **kwargs)
        (left / "values.pt").write_bytes(b"changed after reading")
        return row
    monkeypatch.setattr(compare, "_pair", change_after_read)
    report = compare.compare_traces(left, right)
    assert report["status"] == "failed"
    assert report["inputs_unchanged"] is False


def test_cli_saved_only_and_no_repeat_is_partial(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    trace(right)
    output = tmp_path / "comparison.json"
    result = subprocess.run([sys.executable, "-m", "tools.service_trace_compare", "--left", str(left),
                             "--right", str(right), "--output", str(output)],
                            capture_output=True, text=True, timeout=60,
                            env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})
    assert result.returncode == 1
    assert "SERVICE_TRACE_COMPARE" in result.stdout
    report = json.loads(output.read_text())
    assert report["status"] == "partial" and report["cross"]["status"] == "completed"


def test_cli_cannot_overwrite_source_evidence(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    trace(left)
    trace(right)
    source = left / "trace.json"
    before = source.read_bytes()
    result = subprocess.run([sys.executable, "-m", "tools.service_trace_compare", "--left", str(left),
                             "--right", str(right), "--output", str(source)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and "outside" in result.stderr
    assert source.read_bytes() == before
