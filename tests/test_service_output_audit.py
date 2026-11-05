"""Archive #180: CPU evidence must distinguish settings, markers and termination."""
import hashlib
import json
from pathlib import Path

import pytest

from tools import service_output_audit as audit


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Tokenizer:
    chat_template = "a fixture template"

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert ids == [1, 2, 3]
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        return "private prompt body<|im_start|>assistant\n<think>\n"


def config_fixture(tmp_path, text="models = [dict(extra_body=dict(chat_template_kwargs=dict(enable_thinking=False)))]"):
    root = tmp_path / "oscar-longbench-rerun-fixture"
    root.mkdir()
    report = root / "report.json"
    report.write_text("{}")
    source = tmp_path / "vllm_api_stream_chat.py"
    source.write_text(text)
    plan = dict(model_config=str(source), protected_sha256={str(source): sha(source)})
    return root, report, source, plan


def evidence(plan, report, *, tokenizer=None, config=None, protected=None):
    return audit.config_evidence(plan, report, tokenizer or Tokenizer(),
        [dict(case="drop", prompt_token_ids=[1, 2, 3])], config or {}, protected if protected is not None else {})


def test_absent_setting_is_unknown_not_disabled():
    result = audit.thinking_setting({})
    assert result["status"] == "unknown"
    assert result["enable_thinking"] is None and result["sources"] == []


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_setting_retains_boolean_and_sources(enabled):
    result = audit.thinking_setting(dict(request_settings=dict(enable_thinking=enabled),
        generation_settings=dict(extra_body=dict(chat_template_kwargs=dict(enable_thinking=enabled)))))
    assert result["status"] == "explicit" and result["enable_thinking"] is enabled
    assert len(result["sources"]) == 2


def test_conflicting_explicit_settings_fail_without_precedence_guess():
    with pytest.raises(ValueError, match="conflicting"):
        audit.thinking_setting(dict(request_settings=dict(enable_thinking=False),
                                    generation_settings=dict(enable_thinking=True)))


@pytest.mark.parametrize("value", ["False", "true", 0, 1, None])
def test_non_boolean_thinking_settings_are_not_coerced(value):
    with pytest.raises(ValueError, match="explicit boolean"):
        audit.thinking_setting(dict(generation_settings=dict(enable_thinking=value)))


def test_recorded_length_and_cap_are_distinct_from_reasoning_markers():
    row = audit.observe("<think>unfinished", dict(finish_reason="length", completion_tokens=1024))
    assert row["finish_kind"] == "length" and row["token_count_vs_cap"] == "at"
    assert row["recorded_completion_tokens"] == 1024
    assert row["think_start_count"] == 1 and row["no_end_marker"]
    assert "recorded_length_termination" in row["evidence_flags"]
    assert "unclosed_start_marker" in row["evidence_flags"]


def test_stop_at_cap_does_not_become_truncation_and_unknown_stays_unknown():
    stop = audit.observe("The correct answer is (B)", dict(finish_reason="stop", completion_tokens=1024))
    missing = audit.observe("word " * 10000, {})
    assert stop["finish_kind"] == "stop" and stop["token_count_vs_cap"] == "at"
    assert "recorded_length_termination" not in stop["evidence_flags"]
    assert missing["recorded_completion_tokens"] is None
    assert missing["token_count_vs_cap"] == "unknown" and missing["finish_kind"] == "unknown"
    assert len(missing["example"]["tail"]) == audit.EXAMPLE_CHARS


@pytest.mark.parametrize("tokens", [True, -1, "1024", 1.5, None])
def test_invalid_recorded_token_count_is_unknown_not_estimated(tokens):
    row = audit.observe("content", dict(completion_tokens=tokens))
    assert row["recorded_completion_tokens"] is None and row["token_count_vs_cap"] == "unknown"


def test_over_cap_is_reported_as_inconsistent_with_expected_budget():
    row = audit.observe("</think>answer", dict(completion_tokens=2048, finish_reason="stop"))
    assert row["token_count_vs_cap"] == "above"
    assert "recorded_count_exceeds_expected_cap" in row["evidence_flags"]
    assert row["think_end_count"] == 1 and not row["no_end_marker"]


def test_summary_retains_full_denominator_unknown_metadata_and_bounded_examples():
    rows = [audit.observe("<think>x", dict(finish_reason="length", completion_tokens=1024)),
            audit.observe("answer", dict(finish_reason="stop", completion_tokens=10)),
            audit.observe("no stored usage", {})]
    result = audit.summarize(rows * 10)
    assert result["n"] == 30
    assert result["finish_reasons"] == dict(length=10, stop=10, unknown=10)
    assert result["recorded_token_count_coverage"] == 20
    assert result["recorded_completion_tokens"] == dict(min=10, max=1024, mean=517.)
    assert result["marker_counts"]["no_end"] == 30
    assert len(result["examples"]) == 3
    assert "accuracy" not in result
    assert audit.summarize([])["recorded_completion_tokens"] is None


def test_summary_refuses_mixed_budgets():
    with pytest.raises(ValueError, match="different output caps"):
        audit.summarize([audit.observe("a", {}, 1024), audit.observe("b", {}, 4096)])


def test_bound_python_config_is_read_as_literals_not_executed(tmp_path):
    marker = tmp_path / "never-executed"
    root, report, source, plan = config_fixture(tmp_path,
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n"
        "secret='sensitive-private-value'\n"
        "models = [dict(extra_body=dict(chat_template_kwargs=dict(enable_thinking=False)), "
        "reasoning_effort='high', thinking_mode=secret)]\n")
    protected = {}
    result = evidence(plan, report, protected=protected)
    entry = result["client_configs"]["files"][0]
    assert entry["status"] == "inspected" and entry["sha256"] == sha(source)
    assert entry["literal_enable_thinking_values"] == [False]
    assert any(row["path"].endswith("extra_body.chat_template_kwargs.enable_thinking") for row in entry["findings"])
    assert any(row["key"] == "thinking_mode" and row["literal"] is False for row in entry["findings"])
    assert not marker.exists()
    assert "sensitive-private-value" not in json.dumps(result)
    assert protected[str(source.resolve())] == sha(source)
    # A saved literal is not silently promoted into an actual request setting.
    assert result["thinking_control"]["enable_thinking"] is None


def test_mismatched_model_config_is_not_parsed_or_bound(tmp_path):
    _, report, source, plan = config_fixture(tmp_path)
    source.write_text("enable_thinking=True")
    protected = {}
    entry = evidence(plan, report, protected=protected)["client_configs"]["files"][0]
    assert entry["status"] == "hash_mismatch" and "findings" not in entry
    assert str(source.resolve()) not in protected


def test_unbound_original_is_not_inspected(tmp_path):
    _, report, source, plan = config_fixture(tmp_path)
    plan["protected_sha256"] = {}
    entry = evidence(plan, report)["client_configs"]["files"][0]
    assert entry["status"] == "unbound" and "findings" not in entry


def test_missing_original_mount_can_use_only_hash_bound_saved_literals(tmp_path):
    root, report, source, plan = config_fixture(tmp_path)
    archive = root / "run-1" / "configs"
    archive.mkdir(parents=True)
    saved = archive / "vllm_api_stream_chat.py"
    saved.write_bytes(source.read_bytes())
    (archive / "unbound.py").write_text("enable_thinking=True")
    source.unlink()
    protected = {}
    result = evidence(plan, report, protected=protected)["client_configs"]
    assert result["files"][0]["status"] == "unavailable"
    assert len(result["files"]) == 2 and result["files"][1]["source"] == "hash_bound_archive"
    assert result["files"][1]["literal_enable_thinking_values"] == [False]
    assert result["archive_unbound_files"] == 1
    assert str(saved.resolve()) in protected


def test_archived_symlink_cannot_escape_selected_report(tmp_path):
    root, report, source, plan = config_fixture(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_bytes(source.read_bytes())
    (root / source.name).symlink_to(outside)
    source.unlink()
    assert len(evidence(plan, report)["client_configs"]["files"]) == 1


def test_python_parse_error_does_not_export_source_or_secret(tmp_path):
    _, report, source, plan = config_fixture(tmp_path, "enable_thinking = 'hidden-sensitive-value\n")
    result = evidence(plan, report)
    entry = result["client_configs"]["files"][0]
    assert entry["status"] == "parse_error" and entry["error"] == "SyntaxError"
    assert "hidden-sensitive-value" not in json.dumps(result)


def test_conflicting_config_literals_remain_static_evidence_not_effective_setting(tmp_path):
    _, report, _, plan = config_fixture(tmp_path,
        "enable_thinking=False\nif unknown_runtime_condition:\n    enable_thinking=True\n")
    result = evidence(plan, report)
    assert result["client_configs"]["files"][0]["literal_enable_thinking_values"] == [False, True]
    assert result["thinking_control"]["status"] == "unknown"


def test_template_hash_and_decoded_suffix_do_not_dump_prompt_or_prove_wire_mode(tmp_path):
    _, report, _, plan = config_fixture(tmp_path)
    result = evidence(plan, report)
    template = result["tokenizer_template"]
    suffix = result["diagnostic_prompt_suffix"]
    assert template["status"] == "observed" and len(template["sha256"]) == 64
    assert suffix["markers"] == ["<|im_start|>", "<think>"]
    assert suffix["ends_with_open_think"] is True
    assert "private prompt body" not in json.dumps(result)
    assert "not historical" in suffix["scope"]


def test_unavailable_template_and_decoder_stay_explicit(tmp_path):
    _, report, _, plan = config_fixture(tmp_path)
    result = evidence(plan, report, tokenizer=object())
    assert result["tokenizer_template"]["status"] == "unavailable"
    assert result["diagnostic_prompt_suffix"]["status"] == "decode_unavailable"


def test_service_and_model_generation_configs_are_hashed_with_limited_fields(tmp_path):
    _, report, _, plan = config_fixture(tmp_path)
    model = tmp_path / "model"
    model.mkdir()
    source = model / "generation_config.json"
    source.write_text(json.dumps(dict(enable_thinking=True, thinking_budget=512,
        api_key="do-not-dump", extra_body=dict(reasoning_effort="high"))))
    override = tmp_path / "override.json"
    override.write_text(json.dumps(dict(enable_thinking=False, secret="private-override")))
    protected = {}
    result = evidence(plan, report, config=dict(model=str(model), generation_config=str(override),
        chat_template_kwargs=dict(enable_thinking=False)), protected=protected)
    generation = result["service_generation_config"]
    assert len(generation["files"]) == 2
    assert generation["files"][0]["sha256"] == sha(source)
    assert generation["files"][1]["sha256"] == sha(override)
    assert str(source.resolve()) in protected and str(override.resolve()) in protected
    assert generation["service_fields"][0]["value"] is False
    assert "do-not-dump" not in json.dumps(result) and "private-override" not in json.dumps(result)


def test_generation_config_arbitrary_strings_are_redacted(tmp_path):
    _, report, _, plan = config_fixture(tmp_path)
    result = evidence(plan, report, config=dict(reasoning_effort="an-arbitrary-secret"))
    assert "an-arbitrary-secret" not in json.dumps(result)
    assert result["service_generation_config"]["service_fields"][0]["value_redacted"] is True


def test_existing_protected_identity_cannot_be_replaced(tmp_path):
    _, report, source, plan = config_fixture(tmp_path)
    with pytest.raises(ValueError, match="protected input identity"):
        evidence(plan, report, protected={str(source.resolve()): "0" * 64})


@pytest.mark.parametrize("text,form,state,nonempty", [
    (" B \n", "bare_choice_letter", "no_markers", None),
    ("The correct answer is (B)", "required_answer_sentence", "no_markers", None),
    ("<think>\n\n</think>\nB", "post_think_bare_choice_letter", "empty_think_block", False),
    ("<think>reasoning text</think>The correct answer is (B)", "post_think_required_answer_sentence", "nonempty_think_block", True),
    ("reasoning text</think>B", "post_think_bare_choice_letter", "end_only_nonempty_prefix", True),
    ("</think>The correct answer is (B)", "post_think_required_answer_sentence", "end_only_empty_prefix", False),
    ("<think>still writing", "other_or_prose", "unclosed_think_block", None),
    ("The answer might be B", "other_or_prose", "no_markers", None),
    ("<think>x</think><think>y</think>B", "ambiguous_reasoning_markers", "ambiguous", None),
])
def test_answer_shape_and_empty_reasoning_are_diagnostic_only(text, form, state, nonempty):
    row = audit.observe(text, {})
    assert row["output_form"] == form
    assert row["reasoning_marker_state"] == state
    assert row["reasoning_region_nonempty"] is nonempty
    assert row["empty_think_tags"] is (state == "empty_think_block")
    assert "answer" not in row and "correct" not in row


def test_summary_counts_short_answer_formats_without_replacing_scorer():
    result = audit.summarize([audit.observe("A", {}), audit.observe("The correct answer is (B)", {}),
                             audit.observe("<think></think>C", {}), audit.observe("<think>x</think>D", {})])
    assert result["output_forms"] == dict(bare_choice_letter=1, required_answer_sentence=1, post_think_bare_choice_letter=2)
    assert result["empty_think_tags"] == 1 and result["nonempty_region_before_end"] == 1


def test_explicit_disabled_with_active_diagnostic_suffix_requires_review(tmp_path):
    _, report, _, plan = config_fixture(tmp_path)
    plan["generation_settings"] = dict(enable_thinking=False)
    result = evidence(plan, report)
    assert result["diagnostic_thinking_consistency"]["status"] == "needs_review"
    assert result["diagnostic_thinking_consistency"]["explicit_disabled_but_prompt_ends_open_think"] is True
    del plan["generation_settings"]
    literal_result = evidence(plan, report)
    assert literal_result["thinking_control"]["enable_thinking"] is None
    assert literal_result["diagnostic_thinking_consistency"]["literal_only_disabled_but_prompt_ends_open_think"] is True
    assert literal_result["diagnostic_thinking_consistency"]["explicit_disabled_but_prompt_ends_open_think"] is False


def test_explicit_disabled_with_empty_think_suffix_does_not_claim_output_fit(tmp_path):
    _, report, _, plan = config_fixture(tmp_path)
    plan["request_settings"] = dict(enable_thinking=False)
    tokenizer = Tokenizer()
    tokenizer.decode = lambda *args, **kwargs: "<think>\n</think>\n"
    result = evidence(plan, report, tokenizer=tokenizer)
    assert result["diagnostic_prompt_suffix"]["ends_with_empty_think"] is True
    assert result["diagnostic_thinking_consistency"]["status"] == "no_open_marker_observed"


def test_decoded_prompt_tail_reports_instruction_literals_without_prompt_dump(tmp_path):
    _, report, _, plan = config_fixture(tmp_path)
    tokenizer = Tokenizer()
    tokenizer.decode = lambda *args, **kwargs: (
        "confidential question body" + "x" * 3000 + "Let's think step by step. "
        "Based on the above, what is the single, most likely answer choice? "
        'Format your response as follows: "The correct answer is (insert answer here)"'
        "<|im_start|>assistant\n<think>\n")
    result = evidence(plan, report, tokenizer=tokenizer)
    suffix = result["diagnostic_prompt_suffix"]
    assert suffix["step_by_step_instruction"] is True and suffix["requested_answer_sentence"] is True
    assert suffix["instruction_window_chars"] == 2048
    assert "confidential question body" not in json.dumps(result)
