"""Archive #180: score a delivered answer, never letters in unfinished reasoning.

Versioned evaluation policy; it does not replace the historical AISBench scorer.
The parser is independent of the gold label. Missing/invalid answers stay in the
evaluation denominator. Use raw model output, before any reasoning stripping.
"""
from __future__ import annotations

import re


POLICY = dict(
    name="oscar_final_answer_v1",
    pattern=r"[Tt]he correct answer is:?\s+\(([ABCD])\)\.?",
    region="entire stripped suffix after one closing reasoning marker",
    missing_answer="empty string; zero credit; retain denominator",
    unknown_finish="accept exact syntax, record termination as unverified",
    known_non_stop="reject",
    reasoning_required=True,
)


def extract_final_answer(text, *, finish_reason=None, reasoning_required=True,
                         think_start_token="<think>", think_end_token="</think>"):
    """Return an explicit answer or a structured refusal, without guessing.

    The opening marker may have been supplied in the prompt. Its absence does
    not permit treating reasoning as an answer. Answer-only models must opt in
    with reasoning_required=False; the complete raw response must then match.
    Historical files without a finish reason can establish syntax, not EOS.
    """
    if not isinstance(text, str):
        raise TypeError("final-answer scoring requires raw response text")
    if type(reasoning_required) is not bool:
        raise ValueError("reasoning_required must be an explicit boolean")
    if (not isinstance(think_start_token, str) or not isinstance(think_end_token, str)
            or not think_start_token or not think_end_token or think_start_token == think_end_token):
        raise ValueError("invalid reasoning markers")
    result = dict(answer="", status="missing_final_answer", finish_reason=finish_reason,
                  termination_verified=finish_reason == "stop")
    if finish_reason not in (None, "unknown", "stop"):
        return dict(result, status="incomplete_response")
    starts, ends = text.count(think_start_token), text.count(think_end_token)
    if ends > 1 or starts > 1 or (ends and text.rfind(think_start_token) > text.find(think_end_token)):
        return dict(result, status="ambiguous_reasoning_boundary")
    if ends:
        region = text.split(think_end_token, 1)[1].strip()
    elif starts or reasoning_required:
        return dict(result, status="missing_reasoning_end")
    else:
        region = text.strip()
    if not region:
        return result
    match = re.fullmatch(POLICY["pattern"], region)
    if match is None:
        return dict(result, status="invalid_final_format")
    return dict(result, answer=match[1], status="accepted")


def final_answer_postprocess(text, **kwargs):
    """Callable for evaluators supplied with raw responses and this policy."""
    return extract_final_answer(text, **kwargs)["answer"]
