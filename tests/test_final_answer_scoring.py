"""Archive #180: real lexical counterexamples and explicit final-answer contract."""
import pytest

from tools.final_answer_scoring import extract_final_answer, final_answer_postprocess


@pytest.mark.parametrize("raw", [
    "1. Article 2: information", "Method TPB: three layers", "1. Also consider B",
    "1. But not in choices", "1. Abstract says 67.2", "1. Answer B.",
    "Choices: (A) first (B) second (C) third (D) fourth",
    'Need final: "The correct answer is (B)" likely. Need verify.',
    "<think>The correct answer is (B)", "The correct answer is (B)",
])
def test_unfinished_reasoning_never_becomes_an_answer(raw):
    assert final_answer_postprocess(raw) == ""


@pytest.mark.parametrize("raw", [
    "thinking</think> The correct answer is (B)",
    "<think>Article. Also. TPB:</think>\nThe correct answer is: (B).\n",
    'Need final: "The correct answer is (A)"</think>The correct answer is (B)',
])
def test_only_the_delivered_answer_is_used(raw):
    result = extract_final_answer(raw, finish_reason="stop")
    assert result["answer"] == "B" and result["status"] == "accepted"
    assert result["termination_verified"]


@pytest.mark.parametrize("raw", [
    'thinking</think>Need final: "The correct answer is (B)"',
    'thinking</think>"The correct answer is (B)"',
    "thinking</think>The correct answer is (B) but maybe A",
    "thinking</think>The correct answer is (B)\nThe correct answer is (A)",
    "thinking</think>The correct answer is (B)\nExplanation follows.",
    "thinking</think>more</think>The correct answer is (B)",
    "<think>thinking</think><think>The correct answer is (B)",
    "<think><think>thinking</think>The correct answer is (B)",
    "thinking</think>", "thinking</think>The correct answer is (E)",
    "thinking</think>The correct answer is (BB)",
])
def test_ambiguous_or_nonconforming_answer_region_is_not_guessed(raw):
    assert final_answer_postprocess(raw, finish_reason="stop") == ""


@pytest.mark.parametrize("finish", ["length", "error", "content_filter", "tool_calls"])
def test_known_unfinished_response_cannot_get_credit(finish):
    result = extract_final_answer("thinking</think>The correct answer is (B)", finish_reason=finish)
    assert result["answer"] == "" and result["status"] == "incomplete_response"


def test_unknown_termination_remains_unknown_and_missing_open_marker_is_supported():
    result = extract_final_answer("thinking</think>The correct answer is (B)")
    assert result["answer"] == "B" and not result["termination_verified"]
    assert result["finish_reason"] is None


def test_answer_only_requires_explicit_protocol_and_still_does_not_search_inside_text():
    assert final_answer_postprocess("The correct answer is (B)", reasoning_required=False) == "B"
    assert final_answer_postprocess('Need final: "The correct answer is (B)"', reasoning_required=False) == ""
    assert final_answer_postprocess("<think>The correct answer is (B)", reasoning_required=False) == ""


def test_invalid_inputs_fail_and_custom_marker_contract_is_respected():
    with pytest.raises(TypeError):
        extract_final_answer(None)
    with pytest.raises(ValueError):
        extract_final_answer("text", think_start_token="", think_end_token="")
    with pytest.raises(ValueError):
        extract_final_answer("text", reasoning_required="false")
    assert final_answer_postprocess("[reason]analysis[/reason]The correct answer is (C)",
        think_start_token="[reason]", think_end_token="[/reason]") == "C"
