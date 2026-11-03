"""Archive #180: targeted question replay, separate from model quality acceptance.

Selection uses already reproduced historical scores. Serving math/configuration
is unchanged. No AISBench invocation, prompt truncation, or alternative scorer.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

from tools import accuracy_saved_benchmark as saved
from tools import collect_benchmark_regression as collector
from tools import probe_model_regression as probe

PROFILE_FIELDS = ("name", "options", "cushion", "patterns", "cushion_start", "model_postprocessor")
PROTOCOL = dict(max_tokens=1024, temperature=.01, ignore_eos=False, seed=175,
                modes=["serial_a", "mixed"], questions=4,
                scope="selected diagnostic questions; not an unbiased accuracy estimate")


def historical(shared):
    """Merge unchanged scorer receipts; reject ambiguity before model startup."""
    merged, profiles, sources, cases = {}, {}, {}, {}
    expected = {name: score for names in collector.RUNS.values() for name, score in names.items()}
    tool_sha = probe.sha(Path(saved.__file__))
    for path in sorted(shared.glob("oscar-scored-evidence-*.json")):
        value = json.loads(path.read_text())
        if (value.get("schema") != 1 or value.get("plan_sha256") != collector.PLAN
                or value.get("tool_sha256") != tool_sha):
            continue
        sources[str(path)] = probe.sha(path)
        for key, case in value["cases"].items():
            if collector.digest(case["prompt"]) != key or case["gold"] not in "ABCD" or len(case["gold"]) != 1:
                raise ValueError("invalid retained question identity")
            if key in cases and cases[key] != case:
                raise ValueError("conflicting retained question/gold")
            cases[key] = case
        for key, profile in value["profiles"].items():
            semantics = {k: profile[k] for k in PROFILE_FIELDS}
            if probe.digest(semantics) != key:
                raise ValueError("invalid saved scoring profile")
            profiles[key] = semantics
        for row in value["runs"]:
            if row["status"] != "reproduced":
                continue
            if row["run"] not in expected or len(row["details"]) != 127:
                raise ValueError("unexpected reproduced benchmark run")
            details = row["details"]
            if len({d["prompt_sha256"] for d in details}) != 127:
                raise ValueError("duplicate question in reproduced benchmark run")
            if any(d["correct"] != int(d["answer"] == d["gold"]) for d in details):
                raise ValueError("inconsistent saved correctness")
            accuracy = 100 * sum(d["correct"] for d in details) / 127
            if abs(accuracy - expected[row["run"]]) >= 1e-8 or abs(accuracy - row["accuracy"]) >= 1e-8:
                raise ValueError("saved benchmark score no longer reproduces")
            key = probe.digest(dict(details=details, source_profile=row["source_profile"]))
            merged.setdefault(row["run"], {})[key] = row
    if set(merged) != set(expected) or any(len(v) != 1 for v in merged.values()):
        raise ValueError("question controls require all 20 unambiguous reproduced runs")
    runs = {k: next(iter(v.values())) for k, v in merged.items()}
    ids = {r["source_profile"] for r in runs.values()}
    if len(ids) != 1 or not ids <= profiles.keys():
        raise ValueError("question controls require one shared verified scoring profile")
    indexed = {k: {d["prompt_sha256"]: d for d in r["details"]} for k, r in runs.items()}
    keys = set(next(iter(indexed.values())))
    if any(set(v) != keys for v in indexed.values()) or not keys <= cases.keys():
        raise ValueError("historical question sets differ or raw questions are unavailable")
    if any(d["gold"] != cases[k]["gold"] for rows in indexed.values() for k, d in rows.items()):
        raise ValueError("historical gold identity differs")
    changes = []
    for key in sorted(keys):
        counts = {side: sum(indexed[n][key]["correct"] for n in names) for side, names in collector.RUNS.items()}
        changes.append(dict(prompt_sha256=key, **counts, change=counts["new"]-counts["old"]))
    categories = {}
    for side, names in collector.RUNS.items():
        counts = Counter()
        for name in names:
            for d in runs[name]["details"]:
                category = "missing" if not d["answer"] else "cushion" if d["cushion"] else "explicit"
                counts[category + ("_correct" if d["correct"] else "_wrong")] += 1
        categories[side] = dict(counts)
    profile_id = next(iter(ids))
    return dict(cases=cases, changes=changes, profile=profiles[profile_id], profile_id=profile_id,
                sources=sources, categories=categories,
                net_correct_change=sum(r["change"] for r in changes),
                question_changes=dict(Counter("drop" if r["change"] < 0 else "gain" if r["change"] > 0 else "tie" for r in changes)))


def prepare(tokenizer, evidence, output):
    from tools.accuracy_diagnosis import prompt_messages
    changes = evidence["changes"]
    candidates = {
        "drop": sorted((r for r in changes if r["change"] < 0), key=lambda r: (r["change"], r["prompt_sha256"])),
        "gain": sorted((r for r in changes if r["change"] > 0), key=lambda r: (-r["change"], r["prompt_sha256"])),
        "stable": sorted((r for r in changes if r["change"] == 0), key=lambda r: (-r["old"], r["prompt_sha256"]))}
    prompts, provenance, rejected = {}, {}, []
    for category, count in (("drop", 2), ("gain", 1), ("stable", 1)):
        selected = 0
        for row in candidates[category]:
            key = row["prompt_sha256"]
            case = evidence["cases"][key]
            try:
                ids = tokenizer.apply_chat_template(prompt_messages(case["prompt"]), tokenize=True,
                                                   add_generation_prompt=True, return_dict=False)
                if not isinstance(ids, list) or not all(type(i) is int and i >= 0 for i in ids):
                    raise ValueError("tokenizer did not return a list of token IDs")
                if not 1024 <= len(ids) <= 32768:
                    raise ValueError(f"outside diagnostic length selection: {len(ids)}")
                label = category + "_" + key[:16]
                if label in prompts:
                    raise ValueError("question label collision")
                prompts[label] = ids
                provenance[label] = dict(**row, category=category, gold=case["gold"], tokens=len(ids),
                    prompt_token_sha256=probe.digest(ids),
                    adaptation="current local chat template; historical wire tokenization not established")
                selected += 1
                if selected == count:
                    break
            except (ValueError, TypeError, KeyError) as error:
                rejected.append(dict(category=category, prompt_sha256=key, reason=str(error)))
        if selected != count:
            probe.save(output / "question-selection.json", dict(selected=provenance, rejected=rejected, status="failed"))
            raise ValueError(f"not enough eligible {category} questions; no service started")
    probe.save(output / "question-selection.json", dict(status="completed", selected=provenance, rejected=rejected,
        protocol=PROTOCOL, profile_id=evidence["profile_id"], source_sha256=evidence["sources"],
        historical_categories=evidence["categories"], net_correct_change=evidence["net_correct_change"],
        question_changes=evidence["question_changes"]))
    return prompts, provenance, rejected


def payload(config, ids):
    return dict(model=config["served_model_name"], prompt=ids, max_tokens=PROTOCOL["max_tokens"],
                ignore_eos=False, temperature=PROTOCOL["temperature"], seed=PROTOCOL["seed"],
                stream=False, add_special_tokens=False, logprobs=5)


def response_record(body, ids, gold, profile):
    usage, choices = body.get("usage", {}), body.get("choices", [])
    if body.get("error") or len(choices) != 1:
        raise ValueError("question request needs one successful completion")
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
        raise ValueError("question response token counts/logprobs are invalid")
    finish, text = choice.get("finish_reason"), choice.get("text")
    if finish not in ("stop", "length") or not isinstance(text, str):
        raise ValueError("question response has unsupported finish reason/text")
    if finish == "length" and len(tokens) != PROTOCOL["max_tokens"]:
        raise ValueError("question response exhausted an unexpected output limit")
    answer = saved.extract(text, profile)
    return dict(prompt_sha256=probe.digest(ids), prompt_tokens=len(ids), completion_tokens=len(tokens),
        text=text, tokens=tokens, logprobs=scores, top_logprobs=tops, finish_reason=finish,
        output_sha256=probe.digest(dict(text=text, tokens=tokens, logprobs=scores, top_logprobs=tops)),
        answer=answer, gold=gold, correct=answer["answer"] == gold,
        token_identity_scope="API token strings; raw token IDs unavailable",
        open_think="<think>" in text and "</think>" not in text)


def summary(report):
    rows = []
    for case, meta in report["retained_provenance"].items():
        observations = {}
        for arm in report["arms"]:
            observations[arm["name"]] = {mode: dict(answer=r["answer"]["answer"], correct=r["correct"],
                cushion=r["answer"]["cushion"], tokens=r["completion_tokens"], finish=r["finish_reason"])
                for mode in PROTOCOL["modes"] if (r := arm["responses"].get(mode + "_" + case))}
        rows.append(dict(case=case, gold=meta["gold"], historical_old=meta["old"], historical_new=meta["new"],
                         prompt_tokens=meta["tokens"], observations=observations))
    return dict(status=report["status"], service_revision=report["service_checkout"]["revision"],
                devices=report["devices"], selected_questions=rows, protocol=PROTOCOL,
                route_cleanup=[dict(arm=a["name"], matrix_sha256=a["matrix_sha256"], status=a["status"], error=a.get("error"),
                    route=a.get("route_evidence", {}).get("status"), cleanup=a["server"].get("cleanup_complete"),
                    release=a.get("release", {}).get("status")) for a in report["arms"]],
                scope="48 selected-question requests; not a full benchmark or quality acceptance")
