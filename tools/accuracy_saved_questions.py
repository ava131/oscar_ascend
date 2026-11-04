"""Archive #175/#180: inspect retained question controls without model execution.

Original HTTP/prompt/scorer receipts are checked before describing answer
matches or divergent prefixes. No NPU imports, rescoring policy changes, or
claims of full benchmark accuracy. Full evidence stays on disk.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import re

from tools import accuracy_question_controls as questions
from tools import accuracy_saved_benchmark as scorer
from tools import probe_model_regression as probe
from tools.accuracy_saved_controls import ARMS
from tools.cpu_parallelism import available_cpus


def scoring_text(text, profile):
    """The scorer's coordinate frame, checked against its original extraction."""
    model = profile.get("model_postprocessor", {"name": "identity"})
    if model["name"] == "extract_non_reasoning_content":
        start, end = model["think_start_token"], model["think_end_token"]
        if start not in text and end in text:
            text = text.split(end)[-1].strip()
        else:
            text = re.sub(rf'{start}(.*?){end}', '', text, flags=re.DOTALL).strip()
    elif model["name"] != "identity":
        raise ValueError("unknown model postprocessor")
    if profile["name"] == "first_option_postprocess_v1":
        text = text[-200:]
    return text.strip()


def answer_context(record, profile):
    raw = record["text"]
    text = scoring_text(raw, profile)
    direct = dict(profile, model_postprocessor={"name": "identity"}, name="first_option_postprocess")
    if scorer.extract(text, direct) != record["answer"]:
        raise ValueError("scoring coordinate reconstruction differs")
    answer = record["answer"]
    span = answer["match_span"]
    # Match span is in POSTPROCESSED text, not raw text or token coordinates.
    context = text[max(0, span[0]-100):min(len(text), span[1]+160)] if span else None
    index = answer["pattern_index"]
    option_span = option_context = None
    if index is not None:
        match = re.search(profile["patterns"][index], text, re.DOTALL)
        if match is None or list(match.span()) != span:
            raise ValueError("stored regex span differs")
        group = 1 if match.group(1) is not None and match.group(1) != "" else 0
        offset = match.group(group).find(answer["answer"])
        if offset < 0:
            raise ValueError("extracted option absent from matched group")
        start = match.start(group) + offset
        option_span = [start, start + len(answer["answer"])]
        option_context = text[max(0, start-90):option_span[1]+90]
    return dict(answer=answer["answer"], correct=record["correct"], cushion=answer["cushion"],
        finish=record["finish_reason"], completion_tokens=record["completion_tokens"],
        raw_chars=len(raw), scoring_chars=len(text), pattern_index=index,
        pattern=profile["patterns"][index] if index is not None else None,
        match_span=span, match_context=context, scoring_tail=text[-240:], raw_tail=raw[-240:],
        option_span=option_span, option_context=option_context,
        open_think_marker=record["open_think"],
        interpretation="regex observation; final-answer completeness not established")


def divergence(left, right):
    result = probe.compare(left, right)
    result = {k: v for k, v in result.items() if k not in ("top_candidate_intersections", "tolerance")}
    step = result.get("first_different_token_string")
    result["answer_changed"] = left["answer"]["answer"] != right["answer"]["answer"]
    if step is not None:
        sides = {}
        for name, record in (("left", left), ("right", right)):
            if step >= len(record["tokens"]):
                sides[name] = dict(ended=True)
                continue
            top = sorted(record["top_logprobs"][step].items(), key=lambda p: (-p[1], p[0]))
            sides[name] = dict(token=record["tokens"][step], chosen_logprob=record["logprobs"][step],
                reported_top=top[:3], top_two_gap=top[0][1]-top[1][1] if len(top) > 1 else None)
        result["first_divergence"] = dict(step=step, **sides,
            scope="reported token strings and API logprobs; not raw IDs or sampling probabilities")
    return result


def inspect_run(path):
    """Independent process task; never launches services or modifies inputs."""
    path = Path(path)
    protected = {}
    row = dict(run=path.parent.name, report=str(path), status="failed")
    def read(file):
        raw = file.read_bytes()
        protected[str(file)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    try:
        report = read(path)
        row.update(original_status=report.get("status"), devices=report.get("devices"),
            revision=report.get("service_checkout", {}).get("revision"), build=report.get("artifact_signature"))
        if report.get("status") != "completed":
            row.update(status="skipped", reason="original run incomplete; not admitted to paired evidence",
                       original_error=report.get("error"))
        else:
            if report["question_protocol"] != questions.PROTOCOL:
                raise ValueError("question protocol mismatch")
            prompts = read(path.parent / "prompt-token-ids.json")
            profile = report["question_history"]["profile"]
            profile_id = probe.digest({k: profile[k] for k in questions.PROFILE_FIELDS})
            if profile_id != report["question_history"]["profile_id"]:
                raise ValueError("scorer identity mismatch")
            if set(prompts) != set(report["retained_provenance"]) or len(prompts) != questions.PROTOCOL["questions"]:
                raise ValueError("question set mismatch")
            identity = report["comparison_identity"]
            if identity["question_profile"] != profile_id or identity["output_tokens"] != questions.PROTOCOL:
                raise ValueError("comparison identity mismatch")
            for case, ids in prompts.items():
                if (not isinstance(ids, list) or not all(type(i) is int and i >= 0 for i in ids)
                    or report["prompts"][case] != dict(tokens=len(ids), sha256=probe.digest(ids))
                    or identity["prompts"][case] != probe.digest(ids)
                    or report["retained_provenance"][case]["prompt_token_sha256"] != probe.digest(ids)):
                    raise ValueError("prompt identity mismatch: " + case)
            arms, details, receipts = {}, {}, []
            for arm in report["arms"]:
                name = arm["name"]
                if (name not in ARMS or name in arms or arm["matrix_sha256"] != ARMS[name]
                        or arm["native"] is not (ARMS[name] is None) or arm["status"] != "completed"):
                    raise ValueError("arm assignment/status mismatch")
                receipts.append(dict(arm=name, matrix_sha256=arm["matrix_sha256"],
                    route=arm.get("route_evidence", {}).get("status"),
                    cleanup=arm.get("server", {}).get("cleanup_complete"),
                    release=arm.get("release", {}).get("status")))
                expected = {f"{mode}_{case}": (case, ids) for case, ids in prompts.items() for mode in questions.PROTOCOL["modes"]}
                if set(arm["responses"]) != set(expected):
                    raise ValueError("missing/unexpected response")
                arms[name], details[name] = {}, {}
                for key, (case, ids) in expected.items():
                    matches = list((path.parent / name / "requests").glob(key + "-*"))
                    if len(matches) != 1:
                        raise ValueError("missing/ambiguous raw HTTP: " + key)
                    request, response = (read(matches[0] / f) for f in ("request.json", "response.json"))
                    if request["payload"] != questions.payload(report["config"], ids) or response.get("status") != "passed":
                        raise ValueError("HTTP/payload mismatch: " + key)
                    actual = questions.response_record(response["body"], ids, report["retained_provenance"][case]["gold"], profile)
                    if actual != arm["responses"][key]:
                        raise ValueError("raw HTTP disagrees with retained record: " + key)
                    arms[name][key] = actual
                    details[name][key] = answer_context(actual, profile)
            if set(arms) != set(ARMS):
                raise ValueError("missing control arm")
            comparisons = []
            for a, b, label in (("old_first", "old_repeat", "old_restart"), ("new_first", "new_repeat", "new_restart"),
                    ("native_first", "native_repeat", "native_restart"), ("old_first", "new_first", "pt_first"),
                    ("old_repeat", "new_repeat", "pt_repeat")):
                for key in sorted(arms[a]):
                    comparisons.append(dict(contrast=label, request=key, **divergence(arms[a][key], arms[b][key])))
            for name, records in arms.items():
                for case in prompts:
                    comparisons.append(dict(contrast="serial_vs_mixed", arm=name, request=case,
                        **divergence(records["serial_a_"+case], records["mixed_"+case])))
            row.update(status="verified", verified_responses=sum(map(len, arms.values())), profile_id=profile_id,
                comparison_identity=identity, provenance=report["retained_provenance"], details=details,
                comparisons=comparisons, receipts=receipts)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
    row["input_sha256"] = protected
    try:
        row["inputs_unchanged"] = all(probe.sha(Path(p)) == h for p, h in protected.items())
    except OSError:
        row["inputs_unchanged"] = False
    if not row["inputs_unchanged"]:
        row.update(status="failed", error="saved inputs changed during inspection")
    return row


def compact_run(row):
    result = {k: row.get(k) for k in ("run", "status", "original_status", "revision", "devices", "build", "error", "reason", "verified_responses")}
    if row["status"] != "verified":
        return result
    cases, endings, examples = [], Counter(), []
    for case in row["provenance"]:
        counts = {}
        for family in ("native", "old", "new"):
            records = [row["details"][family+suffix][mode+"_"+case]
                       for suffix in ("_first", "_repeat") for mode in questions.PROTOCOL["modes"]]
            counts[family] = dict(correct=sum(r["correct"] for r in records), n=len(records),
                cushion=sum(r["cushion"] for r in records), answers=[r["answer"] for r in records])
            endings.update(r["finish"] for r in records)
        cases.append(dict(case=case, gold=row["provenance"][case]["gold"], counts=counts,
                          historical_categories=row.get("historical_categories", {}).get(case)))
        # One old and one new example per case; full per-response contexts remain in the report.
        for family in ("old", "new"):
            candidates = [(name, key, r) for name, records in row["details"].items() if name.startswith(family+"_")
                          for key, r in records.items() if key.endswith("_"+case)]
            name, key, r = min(candidates, key=lambda v: (v[2]["correct"], not v[2]["cushion"], v[0], v[1]))
            examples.append(dict(arm=name, request=key, **{k: r[k] for k in (
                "answer", "correct", "finish", "cushion", "pattern_index", "match_span", "option_span", "option_context", "raw_tail")}))
    contrasts = {}
    for label in sorted({r["contrast"] for r in row["comparisons"]}):
        rows = [r for r in row["comparisons"] if r["contrast"] == label]
        changed = [r for r in rows if r.get("first_different_token_string") is not None]
        first = min(changed, key=lambda r: r["first_different_token_string"], default=None)
        contrasts[label] = dict(compared=len(rows), answer_changes=sum(r["answer_changed"] for r in rows),
            token_changes=len(changed), earliest_divergence=(dict(request=first["request"], **first["first_divergence"]) if first else None))
    result.update(cases=cases, finish_reasons=dict(endings), examples=examples, contrasts=contrasts,
                  saved_receipts=row["receipts"])
    return result


def historical_categories(evidence):
    """Question-level distributions; independent runs are NOT paired by index."""
    from tools.collect_benchmark_regression import RUNS
    rows = {}
    for source, expected in evidence["sources"].items():
        raw = Path(source).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("historical evidence changed")
        for run in json.loads(raw)["runs"]:
            if run["status"] == "reproduced":
                rows.setdefault(run["run"], run)
    counts = {}
    for side, names in RUNS.items():
        for name in names:
            for item in rows[name]["details"]:
                key = item["prompt_sha256"]
                category = "missing" if not item["answer"] else "cushion" if item["cushion"] else "primary"
                counts.setdefault(key, {"old": Counter(), "new": Counter()})[side][category + ("_correct" if item["correct"] else "_wrong")] += 1
    return {key: {side: dict(c) for side, c in sides.items()} for key, sides in counts.items()}


def inspect(shared, output):
    paths = sorted(shared.glob("oscar-accuracy-diagnosis-*/question-controls.json"))
    workers = min(available_cpus(), max(1, len(paths)))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(inspect_run, paths))
    else:
        rows = [inspect_run(p) for p in paths]
    history = {}
    try:
        evidence = questions.historical(shared)
        history = dict(status="verified", profile_id=evidence["profile_id"], categories=evidence["categories"],
            question_changes=evidence["question_changes"], net_correct_change=evidence["net_correct_change"],
            changes=evidence["changes"], input_sha256=evidence["sources"],
            per_question_categories=historical_categories(evidence),
            pairing="per-question distributions across ten runs; no matched run/seed transition claim")
        for row in rows:
            if row["status"] == "verified":
                if row["profile_id"] != history["profile_id"]:
                    row.update(status="failed", error="question scorer differs from reproduced historical scorer")
                elif any(evidence["cases"].get(meta["prompt_sha256"], {}).get("gold") != meta["gold"]
                         for meta in row["provenance"].values()):
                    row.update(status="failed", error="question/gold not bound to historical evidence")
                else:
                    row["historical_categories"] = {case: history["per_question_categories"][meta["prompt_sha256"]]
                                                   for case, meta in row["provenance"].items()}
        if not all(probe.sha(Path(p)) == h for p, h in evidence["sources"].items()):
            raise ValueError("historical evidence changed during inspection")
    except (OSError, ValueError, KeyError, TypeError) as error:
        history = dict(status="unavailable", error=f"{type(error).__name__}: {error}")
    verified = [r for r in rows if r["status"] == "verified"]
    from tools.accuracy_diagnosis import HISTORICAL_REVISIONS
    complete = (set(HISTORICAL_REVISIONS) <= {r["revision"] for r in verified}
                and not any(r["status"] == "failed" for r in rows) and history["status"] == "verified")
    complete = complete and all(r["route"] == "passed" and r["cleanup"] is True and r["release"] == "passed"
                                for row in verified for r in row["receipts"])
    identities = Counter(probe.digest(r["comparison_identity"]) for r in verified)
    # Report comparability explicitly; do not pool different prompt/protocol cohorts.
    if len(identities) != 1:
        complete = False
    full = dict(status="completed" if complete else "partial", runs=rows, historical=history,
        parallelism=dict(available_cpus=available_cpus(), workers=workers), comparison_cohorts=dict(identities),
        inputs_unchanged=all(r["inputs_unchanged"] for r in rows) and history["status"] == "verified",
        scope="CPU saved HTTP/scoring audit; no model run, no quality acceptance; route receipts not re-executed")
    probe.save(output / "question-inspection.json", full)
    summary = {k: full[k] for k in ("status", "parallelism", "comparison_cohorts", "inputs_unchanged", "scope")}
    summary.update(runs=[compact_run(r) for r in rows], historical={k: v for k, v in history.items() if k not in ("changes", "input_sha256", "per_question_categories")},
                   report=str(output / "question-inspection.json"))
    # Bound the WHOLE cross-container return, never each run independently.
    if len(json.dumps(summary, ensure_ascii=True)) > 48000:
        for run in summary["runs"]:
            run.pop("examples", None)
        summary["examples_on_disk"] = True
    if len(json.dumps(summary, ensure_ascii=True)) > 48000:
        summary["runs"] = [{k: v for k, v in r.items() if k not in ("contrasts", "cases", "saved_receipts")} for r in summary["runs"]]
        summary["details_on_disk"] = True
    if len(json.dumps(summary, ensure_ascii=True)) > 48000:
        summary["run_status_counts"] = dict(Counter(r["status"] for r in summary["runs"]))
        summary["runs"] = summary["runs"][-4:]
        summary["earlier_runs_on_disk"] = True
    if len(json.dumps(summary, ensure_ascii=True)) > 48000:
        raise ValueError("copy-back summary exceeds character budget; full report saved")
    return summary


def _detail_run(job):
    """Reuse a successful audit, but bind excerpts to its unchanged source report."""
    shared, row = job
    if Path(row["run"]).name != row["run"]:
        raise ValueError("invalid saved run directory")
    source = Path(shared) / row["run"] / "question-controls.json"
    expected = row["input_sha256"][row["report"]]
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("question report changed since HTTP audit: " + row["run"])
    report = json.loads(raw)
    if report["status"] != "completed" or report["question_protocol"] != questions.PROTOCOL:
        raise ValueError("source question report is not completed under this protocol")
    profile = report["question_history"]["profile"]
    arms = {a["name"]: a for a in report["arms"]}
    if set(arms) != set(ARMS) or len(report["arms"]) != len(ARMS):
        raise ValueError("source arm set differs")
    cases = []
    for case, provenance in row["provenance"].items():
        records = []
        for name in ARMS:
            if arms[name]["matrix_sha256"] != ARMS[name]:
                raise ValueError("source PT assignment differs")
            for mode in questions.PROTOCOL["modes"]:
                key = mode + "_" + case
                record = arms[name]["responses"][key]
                detail = answer_context(record, profile)
                previous = row["details"][name][key]
                if any(detail[k] != v for k, v in previous.items()):
                    raise ValueError("answer reconstruction differs from saved audit: " + key)
                records.append(dict(arm=name, mode=mode, **detail))
        cases.append(dict(case=case, gold=provenance["gold"], records=records))
    if probe.sha(source) != expected:
        raise ValueError("source changed during excerpt extraction")
    return dict(run=row["run"], revision=row["revision"], cases=cases,
        profile=profile, source=str(source), source_sha256=expected)


def detail_summary(full, report_path):
    """Keep every response; shrink excerpt lengths instead of dropping examples."""
    columns = ["arm", "mode", "answer", "correct", "cushion", "finish", "pattern_index",
               "option_span_in_scoring_text", "option_context", "raw_tail", "scoring_tail_if_different"]
    for radius, tail_chars in ((90, 200), (70, 140), (45, 90), (25, 50), (12, 24)):
        runs = []
        for run in full["runs"]:
            cases = []
            used_patterns = {}
            for case in run["cases"]:
                records = []
                for r in case["records"]:
                    index = r["pattern_index"]
                    if index is not None:
                        used_patterns[str(index)] = r["pattern"]
                    context = r["option_context"]
                    if context is not None:
                        pos = min(90, r["option_span"][0])
                        context = context[max(0, pos-radius):pos+len(r["answer"])+radius]
                    raw_tail, scoring_tail = r["raw_tail"][-tail_chars:], r["scoring_tail"][-tail_chars:]
                    records.append([r["arm"], r["mode"], r["answer"], r["correct"], r["cushion"], r["finish"],
                        index, r["option_span"], context, raw_tail, scoring_tail if scoring_tail != raw_tail else None])
                cases.append(dict(case=case["case"], gold=case["gold"], rows=records))
            runs.append(dict(run=run["run"], revision=run["revision"], cases=cases,
                patterns=used_patterns, model_postprocessor=run["profile"].get("model_postprocessor")))
        summary = dict(status="completed", source_inspection=full["source_inspection"],
            source_inspection_sha256=full["source_inspection_sha256"],
            source_reports_unchanged=True, rows=sum(len(c["rows"]) for r in runs for c in r["cases"]),
            columns=columns, runs=runs, excerpt_radius=radius, tail_chars=tail_chars,
            full_context_on_disk=True, report=str(report_path),
            scope="excerpts bound to reports verified by previous HTTP audit; no HTTP re-audit or model run; no final-answer classification")
        if len(json.dumps(summary, ensure_ascii=True)) <= 48000:
            return summary
    raise ValueError("all-response excerpt summary exceeds budget; full details saved")


def details(shared, output):
    paths = sorted(shared.glob("oscar-accuracy-diagnosis-*/question-inspection.json"))
    if not paths:
        raise ValueError("no saved question-inspection.json; run --inspect-questions first")
    # Never silently fall back past a failed latest inspection.
    source = paths[-1]
    raw = source.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    inspection = json.loads(raw)
    if inspection["status"] != "completed" or inspection["inputs_unchanged"] is not True:
        raise ValueError("latest saved question inspection is incomplete")
    verified = [r for r in inspection["runs"] if r["status"] == "verified"]
    from tools.accuracy_diagnosis import HISTORICAL_REVISIONS
    if not set(HISTORICAL_REVISIONS) <= {r["revision"] for r in verified}:
        raise ValueError("saved inspection lacks both revisions")
    workers = min(available_cpus(), len(verified))
    jobs = [(str(shared), row) for row in verified]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            runs = list(pool.map(_detail_run, jobs))
    else:
        runs = [_detail_run(job) for job in jobs]
    if probe.sha(source) != source_sha:
        raise ValueError("inspection changed during excerpt extraction")
    full = dict(source_inspection=str(source), source_inspection_sha256=source_sha, runs=runs,
                parallelism=dict(workers=workers, available_cpus=available_cpus()))
    destination = output / "question-details.json"
    probe.save(destination, full)
    return detail_summary(full, destination)
