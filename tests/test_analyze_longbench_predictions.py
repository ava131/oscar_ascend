"""Saved-response issue classification and round discovery, independent of gold."""
import json
from pathlib import Path
import subprocess

import pytest

from tools import analyze_longbench_predictions as audit


def write_run(root, name, predictions, *, model="vllm-api-stream-chat", jsonl=False):
    run = root / name
    pred = run / "predictions" / model / ("LongBenchv2.jsonl" if jsonl else "LongBenchv2.json")
    pred.parent.mkdir(parents=True, exist_ok=True)
    payload = ("\n".join(json.dumps(row, ensure_ascii=False) for row in predictions) if jsonl else
               json.dumps({str(i): row for i, row in enumerate(predictions)}, ensure_ascii=False))
    pred.write_text(payload)
    config = run / "configs/config.py"
    config.parent.mkdir(exist_ok=True)
    config.write_text("raise RuntimeError('do not execute')\nmodels = [dict(max_out_len=1024)]\n")
    summary = run / "summary" / f"summary_{name}.csv"
    summary.parent.mkdir(exist_ok=True)
    summary.write_text("dataset,metric,model\nLongBenchv2,accuracy,50\n")
    return pred, summary


def flags(text, **metadata):
    return audit.classify(dict(prediction=text, **metadata), cap=1024)["flags"]


def test_accuracy_log_resolves_rounds_and_distinguishes_macro_from_pooled(tmp_path, capsys):
    root = tmp_path / "outputs"
    _, summary1 = write_run(root, "20261101_010101", [dict(prediction="The correct answer is (B)", gold="A", finish_reason="length")])
    _, summary2 = write_run(root, "20261101_020202", [dict(prediction="B", finish_reason="stop")] * 3)
    log = tmp_path / "accuracy.log"
    log.write_text("LongBenchv2 accuracy\n" + "\n".join(
        f"Current exp folder: outputs/default/{s.parent.parent.name}\nwrite summary to {s}\nwrite csv to {s}"
        for s in (summary1, summary2)))
    out = tmp_path / "audit.json"
    assert audit.main([str(log), "--output", str(out)]) == 0
    data = json.loads(out.read_text())
    assert len(data["rounds"]) == 2
    assert data["rounds"][0]["counts"]["length_terminated"] == 1
    a = data["aggregate"]
    assert a["total_counts"]["length_terminated"] == 1
    assert a["mean_count_per_round"]["length_terminated"] == .5
    assert a["mean_rate_per_round_pct"]["length_terminated"] == 50
    assert a["pooled_rates_pct"]["length_terminated"] == 25
    assert a["unequal_round_sizes"] is True
    assert "MEAN_COUNT" in capsys.readouterr().out


@pytest.mark.parametrize("filename,expected", [
    ("sink1024_recent2048_bench_c87127409da59b0d0b6e70ed3609095353905600.log", 10),
    ("sink1024_recent2048_bench_9f29433f46aed58db2089127dcae50fa72f2402e.log", 10),
])
def test_discovery_on_real_accuracy_log_samples(filename, expected):
    path = Path(__file__).resolve().parents[1] / "logs" / filename
    runs = audit.discover_runs(path, path.read_bytes())
    assert len(runs) == expected
    assert all(any(p.is_absolute() for p in paths) for paths in runs.values())


def test_relocated_runs_and_missing_rounds_are_not_zero_filled(tmp_path):
    root = tmp_path / "moved"
    write_run(root, "20261101_010101", [dict(prediction="B")])
    log = tmp_path / "accuracy.log"
    log.write_text("LongBenchv2\nwrite summary to /nonexistent/20261101_010101/summary/s.txt\n"
                   "Current exp folder: outputs/default/20261101_020202\n")
    out = tmp_path / "audit.json"
    assert audit.main([str(log), "--outputs-root", str(root), "--output", str(out)]) == 2
    report = json.loads(out.read_text())
    assert report["aggregate"]["rounds_included"] == 1
    assert report["aggregate"]["rounds_excluded"] == 1
    assert report["aggregate"]["mean_count_per_round"]["termination_unknown"] == 1
    assert report["rounds"][1]["status"] == "unavailable"


@pytest.mark.parametrize("kind", ["summary", "result"])
def test_single_result_entrypoint_locates_raw_prediction_and_never_uses_scored_text(tmp_path, kind):
    pred, summary = write_run(tmp_path, "round1", [dict(prediction="Article continued", gold="A")], jsonl=True)
    result = tmp_path / "round1/results/vllm-api-stream-chat/LongBenchv2.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps(dict(accuracy=100, details=[dict(prediction="A", correct=True)])))
    source = summary if kind == "summary" else result
    out = tmp_path / "audit.json"
    assert audit.main([str(source), "--output", str(out)]) == 0
    run = json.loads(out.read_text())["rounds"][0]
    assert run["predictions"] == str(pred)
    assert run["counts"]["no_explicit_final_choice"] == 1
    assert run["counts"]["termination_unknown"] == 1


def test_wrong_answers_are_not_a_category_or_a_filter():
    a = audit.classify(dict(prediction="The correct answer is (B)", gold="A", correct=False))
    b = audit.classify(dict(prediction="The correct answer is (B)", gold="B", correct=True))
    assert a == b
    assert a["flags"]["any_issue"] is False


def test_length_stop_vs_unknown_at_cap():
    assert flags("B", finish_reason="length")["length_terminated"]
    f = flags("B", usage=dict(completion_tokens=1024))
    assert not f["length_terminated"]
    assert f["possible_cap_hit_unknown_finish"]
    f = flags("B", finish_reason="stop", completion_tokens=1024)
    assert f["at_output_cap"] and not f["possible_cap_hit_unknown_finish"]
    assert not f["any_issue"]
    assert flags("B", completion_tokens=1025)["above_output_cap"]


def test_nested_api_metadata_refusal_and_errors():
    row = dict(prediction=dict(choices=[dict(message=dict(content="", refusal="blocked"), finish_reason="content_filter")], usage=dict(completion_tokens=0)))
    data = audit.classify(row)
    assert data["flags"]["explicit_api_refusal"] and data["flags"]["content_filtered"]
    assert data["completion_tokens"] == 0
    assert audit.classify(dict(error="HTTP timeout", prediction=None))["flags"]["request_error"]


@pytest.mark.parametrize("text", ["I cannot answer this question.", "I'm sorry, I can't determine the answer.", "抱歉，我无法回答这个问题。", "There is insufficient information."])
def test_refusal_candidates(text):
    assert flags(text)["text_refusal_candidate"]


@pytest.mark.parametrize("text", [
    'The passage quotes "I cannot answer".',
    "<think>I cannot determine this yet</think>The correct answer is (B)",
    "<think>I cannot answer this yet",
    "I cannot determine it initially. The correct answer is (B)",
])
def test_reasoning_and_answered_uncertainty_not_refusals(text):
    assert not flags(text)["text_refusal_candidate"]


def test_missing_empty_malformed_and_ambiguous():
    assert audit.classify(dict(origin_prompt="q"))["flags"]["missing_prediction"]
    assert flags("  ")["empty_response"]
    assert flags("<think>working")["reasoning_unclosed"]
    assert flags("</think>x<think>")["reasoning_markers_malformed"]
    assert flags("Answer: A. Answer: B.")["multiple_final_choices"]
    assert not flags("Choices: A, B, C, D")["multiple_final_choices"]
    assert flags(("This is a repeated sentence.\n" * 4))["repetition_candidate"]


def test_unknown_metadata_is_explicit_not_assumed_truncated():
    f = flags("Article one ended mid sentence")
    assert f["termination_unknown"]
    assert not f["length_terminated"]


def test_conflicting_metadata_not_silently_selected():
    row = dict(finish_reason="stop", prediction=dict(choices=[dict(text="B", finish_reason="length")]))
    data = audit.classify(row)
    assert data["flags"]["metadata_conflict"]
    assert data["finish_reason"] is None
    assert data["flags"]["termination_unknown"]


def test_jsonl_unicode_separators_do_not_split_records(tmp_path):
    pred, _ = write_run(tmp_path, "round", [dict(prediction="a\u2028b\u0085c"), dict(prediction="D")], jsonl=True)
    assert len(audit.load_rows(pred, {})) == 2


def test_duplicate_json_keys_and_malformed_records_rejected(tmp_path):
    pred = tmp_path / "pred.jsonl"
    pred.write_text('{"prediction":"A", "prediction":"B"}\n')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.load_rows(pred, {})
    pred.write_text('{"prediction":"A"}\n{bad\n')
    with pytest.raises(ValueError, match="record 2"):
        audit.load_rows(pred, {})


def test_model_ambiguity_requires_selection(tmp_path):
    _, summary = write_run(tmp_path, "round", [dict(prediction="B")], model="a")
    write_run(tmp_path, "round", [dict(prediction="B")], model="b")
    out = tmp_path / "audit.json"
    assert audit.main([str(summary), "--output", str(out)]) == 2
    assert "ambiguous" in json.loads(out.read_text())["rounds"][0]["error"]
    assert audit.main([str(summary), "--model", "b", "--output", str(out)]) == 0


def test_multiple_candidates_not_silently_counted_as_one():
    with pytest.raises(ValueError, match="multiple prediction"):
        audit.classify(dict(prediction=["A", "B"]))


def test_input_cannot_be_overwritten(tmp_path):
    pred, summary = write_run(tmp_path, "round", [dict(prediction="B")])
    before = pred.read_bytes()
    assert audit.main([str(summary), "--output", str(pred)]) == 2
    assert pred.read_bytes() == before


def test_recorded_cap_precedes_reference_cap():
    data = audit.classify(dict(prediction="B", max_tokens=4096, completion_tokens=1024), 1024)
    assert data["output_cap"] == 4096
    assert not data["flags"]["at_output_cap"]


def test_saved_config_never_executes_and_ambiguous_caps_stay_unknown(tmp_path):
    _, summary = write_run(tmp_path, "round", [dict(prediction="B")])
    protected = {}
    root = summary.parent.parent
    assert audit.saved_cap(root, protected)[0] == 1024
    (root / "configs/other.py").write_text("x = dict(max_out_len=4096)\n")
    assert audit.saved_cap(root, {})[0] is None


def test_english_article_not_misread_as_answer_a():
    assert flags("The answer is a complicated matter.")["no_explicit_final_choice"]
    assert flags("Answer: Article one.")["no_explicit_final_choice"]
    assert not flags("答案是B。")["no_explicit_final_choice"]


def test_wrapper_runs_from_other_working_directory_with_relative_argument(tmp_path):
    pred, summary = write_run(tmp_path, "round", [dict(prediction="B")])
    before = pred.read_bytes()
    wrapper = Path(__file__).resolve().parents[1] / "scripts/analyze_longbench_predictions.sh"
    result = subprocess.run(["bash", str(wrapper), str(summary.relative_to(tmp_path))],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert "PREDICTION_ISSUES_DONE" in result.stdout
    assert pred.read_bytes() == before
