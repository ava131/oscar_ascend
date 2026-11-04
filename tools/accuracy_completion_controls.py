"""Archive #180: selected completion controls, not model-quality acceptance.

Keep the historical scorer unchanged. A 1024-token prefix of a longer response
is not an independently executed short request or historical wire replay.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path

from tools import accuracy_question_controls as questions
from tools import accuracy_saved_questions as saved_questions
from tools import accuracy_score_audit as audit
from tools import accuracy_score_breakdown as breakdown
from tools import probe_model_regression as probe
from tools.cpu_parallelism import available_cpus


PROTOCOL = dict(max_tokens=4096, cutoff_tokens=1024, temperature=.01, ignore_eos=False, seed=175,
    modes=["mixed_a", "mixed_b"], questions=5, services=3,
    scope="Selected completion diagnostic; same-trajectory prefix, not an independent 1024-cap request or historical replay")
ARMS = (("native_first", None), ("old_first", probe.OLD), ("new_first", probe.NEW))


def hashes(paths):
    """Stream independent files in parallel; do not hold binaries in memory."""
    paths = sorted({str(Path(p)) for p in paths})
    def read(path):
        with open(path, "rb") as stream:
            value = hashlib.file_digest(stream, "sha256").hexdigest()
        return path, value
    if not paths:
        return {}
    with ThreadPoolExecutor(max_workers=min(available_cpus(), len(paths))) as pool:
        return dict(pool.map(read, paths))


def historical(shared):
    # Independent saved sources are checked together, before any service starts.
    with ThreadPoolExecutor(max_workers=min(2, available_cpus())) as pool:
        scoring = pool.submit(questions.historical, shared)
        source_audit = pool.submit(breakdown.read_source, shared)
        evidence = scoring.result()
        source, full, protected = source_audit.result()
    if probe.digest(full["profile"]) != evidence["profile_id"]:
        raise ValueError("completion selection profile differs")
    rows, _ = breakdown.question_groups(full["historical"])
    expected = {r["prompt_sha256"]: r for r in evidence["changes"]}
    if {r["prompt_sha256"] for r in rows} != set(expected):
        raise ValueError("completion selection question set differs")
    for row in rows:
        original = expected[row["prompt_sha256"]]
        if (row["gold"] != evidence["cases"][row["prompt_sha256"]]["gold"] or
                row["net_original_correct"] != original["change"] or
                any(row[side]["original_correct"] != original[side] for side in ("old", "new"))):
            raise ValueError("completion selection scores/golds differ")
    evidence.update(completion_pool=rows, completion_source=str(source),
                    sources={**evidence["sources"], **protected})
    return evidence


def prepare(tokenizer, evidence, output):
    from tools.accuracy_diagnosis import prompt_messages
    rows = evidence["completion_pool"]
    def terminal_change(r):
        return r["new"]["end_present_terminal"]["n"] - r["old"]["end_present_terminal"]["n"]
    categories = (
        ("no_terminal_drop", lambda r: r["net_original_correct"] < 0 and r["marker_cohort"] == "no_end_present_terminal"),
        ("lost_terminal_drop", lambda r: r["net_original_correct"] < 0 and terminal_change(r) < 0),
        ("gained_terminal_drop", lambda r: r["net_original_correct"] < 0 and terminal_change(r) > 0
            and r["new"]["end_present_terminal"]["original_correct"] < r["new"]["end_present_terminal"]["n"]),
        ("gain", lambda r: r["net_original_correct"] > 0),
        ("stable_terminal", lambda r: r["net_original_correct"] == 0 and r["marker_cohort"] == "all_20_end_present_terminal"))
    prompts, provenance, rejected = {}, {}, []
    for category, accept in categories:
        candidates = sorted((r for r in rows if accept(r)), key=lambda r:
            (-r["net_original_correct"] if category == "gain" else
             -r["old"]["original_correct"] if category == "stable_terminal" else r["net_original_correct"], r["prompt_sha256"]))
        for row in candidates:
            key = row["prompt_sha256"]
            case = evidence["cases"][key]
            try:
                ids = tokenizer.apply_chat_template(prompt_messages(case["prompt"]), tokenize=True,
                                                    add_generation_prompt=True, return_dict=False)
                if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                    raise ValueError("tokenizer did not return token IDs")
                if not 1024 <= len(ids) <= 32768:
                    raise ValueError(f"outside diagnostic prompt length range: {len(ids)}")
            except (ValueError, TypeError, KeyError) as error:
                rejected.append(dict(category=category, prompt_sha256=key, error=str(error)))
                continue
            label = category + "_" + key[:16]
            prompts[label] = ids
            provenance[label] = dict(prompt_sha256=key, category=category, gold=case["gold"],
                tokens=len(ids), prompt_token_sha256=probe.digest(ids),
                old=row["old"]["original_correct"], new=row["new"]["original_correct"],
                historical_marker_counts={s: row[s]["end_present_terminal"]["n"] for s in ("old", "new")},
                adaptation="current local chat template; historical wire tokenization not established")
            break
        else:
            probe.save(output / "completion-selection.json", dict(status="failed", selected=provenance, rejected=rejected))
            raise ValueError("no eligible question in completion category " + category)
    probe.save(output / "completion-selection.json", dict(status="completed", selected=provenance,
        rejected=rejected, protocol=PROTOCOL, source_audit=evidence["completion_source"], sources=evidence["sources"]))
    return prompts, provenance, rejected


def payload(config, ids):
    return dict(model=config["served_model_name"], prompt=ids, max_tokens=PROTOCOL["max_tokens"],
        temperature=PROTOCOL["temperature"], ignore_eos=False, seed=PROTOCOL["seed"],
        stream=False, add_special_tokens=False, logprobs=5)


def text_observation(text, gold, profile):
    row = audit.observation(text, gold, profile)
    row["stage"] = breakdown.stage(row)
    # Store bounded context, precise coordinates and the complete raw response.
    span = row["option_span"]
    scoring_text = saved_questions.scoring_text(text, profile)
    row["option_context"] = scoring_text[max(0, span[0]-90):span[1]+90] if span else None
    return row


def response_record(body, ids, gold, profile):
    usage, choices = body.get("usage", {}), body.get("choices", [])
    if body.get("error") or len(choices) != 1:
        raise ValueError("completion request needs one successful completion")
    choice = choices[0]
    values = choice.get("logprobs") or {}
    tokens, scores, tops = (values.get(k) for k in ("tokens", "token_logprobs", "top_logprobs"))
    if (not isinstance(tokens, list) or not 1 <= len(tokens) <= PROTOCOL["max_tokens"]
            or usage.get("prompt_tokens") != len(ids) or usage.get("completion_tokens") != len(tokens)
            or not all(isinstance(t, str) for t in tokens)
            or not isinstance(scores, list) or len(scores) != len(tokens)
            or not all(type(v) in (int, float) and math.isfinite(v) for v in scores)
            or not isinstance(tops, list) or len(tops) != len(tokens)
            or any(not isinstance(t, dict) or not t or any(not isinstance(k, str) or
                   type(v) not in (int, float) or not math.isfinite(v) for k, v in t.items()) for t in tops)):
        raise ValueError("completion response token counts/logprobs are invalid")
    finish, text = choice.get("finish_reason"), choice.get("text")
    if finish not in ("stop", "length") or not isinstance(text, str):
        raise ValueError("completion response has unsupported finish reason/text")
    if finish == "length" and len(tokens) != PROTOCOL["max_tokens"]:
        raise ValueError("completion response exhausted an unexpected output limit")
    count = min(len(tokens), PROTOCOL["cutoff_tokens"])
    prefix = text if len(tokens) <= count else "".join(tokens[:count])
    usable = len(tokens) <= count or bool(prefix) and text.startswith(prefix) and "\ufffd" not in prefix
    cutoff = dict(status="verified" if usable else "unavailable", tokens=count,
        scope="actual whole response" if len(tokens) <= count else "same-trajectory API-string prefix, not an independent short request")
    if usable:
        cutoff.update(observation=text_observation(prefix, gold, profile), text=prefix, text_sha256=probe.digest(prefix))
    else:
        cutoff["error"] = "API strings do not reconstruct an unambiguous response prefix; not scored"
    full = text_observation(text, gold, profile)
    return dict(prompt_sha256=probe.digest(ids), prompt_tokens=len(ids), completion_tokens=len(tokens),
        text=text, tokens=tokens, logprobs=scores, top_logprobs=tops, finish_reason=finish,
        output_sha256=probe.digest(dict(text=text, tokens=tokens, logprobs=scores, top_logprobs=tops)),
        answer={k: full[k] for k in ("answer", "pattern_index", "cushion", "match_span")}, gold=gold,
        correct=bool(full["correct"]), full=full, cutoff=cutoff,
        token_identity_scope="API token strings; raw token IDs unavailable",
        open_think="<think>" in text and "</think>" not in text)


def summary(report):
    rows, counts = [], {}
    for arm in report["arms"]:
        totals = Counter()
        for mode in PROTOCOL["modes"]:
            for case in report["prompts"]:
                response = arm["responses"].get(mode + "_" + case)
                if response is None:
                    continue
                cutoff, full = response["cutoff"], response["full"]
                before = cutoff.get("observation", {})
                totals.update(requests=1, cutoff_verified=int(cutoff["status"] == "verified"),
                    cutoff_original_correct=int(before.get("correct", 0)), full_original_correct=int(full["correct"]),
                    length=int(response["finish_reason"] == "length"), stopped=int(response["finish_reason"] == "stop"),
                    stopped_with_end_terminal=int(response["finish_reason"] == "stop" and full["stage"] == "end_present_terminal"))
                rows.append([arm["name"], mode, case, response["completion_tokens"], response["finish_reason"],
                    cutoff["status"], before.get("answer"), before.get("correct"), before.get("stage"),
                    full["answer"], full["correct"], full["stage"], full["terminal_format_option"]])
        counts[arm["name"]] = dict(totals)
    return dict(status=report["status"], service_revision=report["service_checkout"]["revision"],
        build=report["artifact_signature"], devices=report["devices"], protocol=PROTOCOL,
        selected_questions=report["retained_provenance"], by_arm=counts,
        columns=["arm", "mode", "case", "tokens", "finish", "cutoff_status", "cutoff_answer", "cutoff_correct",
                 "cutoff_stage", "full_answer", "full_correct", "full_stage", "terminal_option"], rows=rows,
        route_cleanup=[dict(arm=a["name"], matrix_sha256=a["matrix_sha256"], status=a["status"], error=a.get("error"),
            route=a.get("route_evidence", {}).get("status"), cleanup=a["server"].get("cleanup_complete"),
            release=a.get("release", {}).get("status")) for a in report["arms"]],
        inputs_unchanged=report["inputs_unchanged"], contrasts=probe.compact(report["comparisons"]),
        preparation_parallelism=report.get("preparation_parallelism"),
        scope="30 selected requests; original scorer on prefix/full text; format/stop flags do not prove finality; no quality acceptance")
