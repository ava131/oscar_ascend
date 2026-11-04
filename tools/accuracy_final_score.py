"""Archive #180: corrected final-answer scoring of saved historical predictions.

CPU only. Verify the original prediction/score identities, score both sides with
one frozen policy, and merge receipts independent of container order or devices.
Historical files, original scores, model configuration and PTs remain unchanged.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import uuid

from tools import accuracy_question_controls as questions
from tools import accuracy_saved_benchmark as historical
from tools import collect_benchmark_regression as collector
from tools import final_answer_scoring as final
from tools import probe_model_regression as probe
from tools.accuracy_score_audit import worker_capacity


SCOPE = ("CPU corrected scoring of saved raw predictions; all responses remain in the denominator; "
         "historical scores preserved; no model run, missing-answer recovery or quality acceptance")


def _score_job(job):
    run, selected, expected, profile = (job[k] for k in ("run", "selected", "expected", "profile"))
    path = Path(run["folder"]) / selected["path"]
    base = dict(run=run["run"], side=job["side"], source=str(path))
    try:
        try:
            data = historical.checked_read(path, selected["sha256"])
        except FileNotFoundError:
            return dict(base, status="namespace_missing")
        payload = ([json.loads(line) for line in data.splitlines() if line.strip()]
                   if path.suffix == ".jsonl" else json.loads(data))
        raw_rows = list(collector.records(payload))
        normalized = [collector.normalize(*row) for row in raw_rows]
        if normalized != selected["records"] or len(raw_rows) != 127:
            raise ValueError("prediction records differ from original collection")
        model = profile["model_postprocessor"]
        if model.get("name") != "extract_non_reasoning_content" or profile["options"] != "ABCD":
            raise ValueError("unsupported source reasoning/options contract")
        expected_rows = {r["prompt_sha256"]: r for r in expected["details"]}
        details = []
        for (_, raw, key), norm in zip(raw_rows, normalized):
            original = expected_rows[norm["prompt_sha256"]]
            text = collector.response_text(raw[key])
            gold = raw.get("gold")
            if isinstance(gold, list) and len(gold) == 1:
                gold = gold[0]
            if not isinstance(text, str) or gold not in ("A", "B", "C", "D") or gold != original["gold"]:
                raise ValueError("unsupported or changed raw response/gold")
            old = dict(**historical.extract(text, profile), gold=gold)
            old["correct"] = int(old["answer"] == gold)
            if any(old[k] != original[k] for k in ("answer", "pattern_index", "cushion", "match_span", "correct", "gold")):
                raise ValueError("original scoring receipt no longer reproduces")
            fixed = final.extract_final_answer(text, finish_reason=norm["finish_reason"],
                think_start_token=model["think_start_token"], think_end_token=model["think_end_token"])
            fixed["correct"] = int(fixed["answer"] == gold)
            details.append(dict(prompt_sha256=norm["prompt_sha256"], response_sha256=collector.digest(text),
                gold=gold, original=old, corrected=fixed))
        accuracy = 100 * sum(r["original"]["correct"] for r in details) / 127
        if abs(accuracy - expected["accuracy"]) >= 1e-8:
            raise ValueError("original aggregate no longer reproduces")
        historical.checked_read(path, selected["sha256"])
        return dict(base, status="verified", source_profile=expected["source_profile"],
                    prediction_sha256=selected["sha256"], details=details)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return dict(base, status="failed", error=f"{type(error).__name__}: {error}")


def aggregate(rows):
    n = len(rows)
    old = sum(r["original"]["correct"] for r in rows)
    corrected = sum(r["corrected"]["correct"] for r in rows)
    accepted = sum(r["corrected"]["status"] == "accepted" for r in rows)
    return dict(n=n, original_correct=old, corrected_correct=corrected,
        original_accuracy=100*old/n if n else None,
        corrected_accuracy=100*corrected/n if n else None,
        accepted_answers=accepted, invalid_or_missing_answers=n-accepted,
        answer_coverage=100*accepted/n if n else None,
        statuses=dict(Counter(r["corrected"]["status"] for r in rows)),
        finish_reasons=dict(Counter(r["corrected"]["finish_reason"] or "unknown" for r in rows)),
        accepted_with_unknown_finish=sum(r["corrected"]["status"] == "accepted" and
            not r["corrected"]["termination_verified"] for r in rows),
        transitions=dict(Counter(f'{r["original"]["correct"]}->{r["corrected"]["correct"]}' for r in rows)))


def _validate_receipt(row, expected, profile_id, selected):
    """Bind merged results to the same original rows; never trust count summaries."""
    name = row["run"]
    if (name not in expected or row["source_profile"] != profile_id
            or row["prediction_sha256"] != expected[name]["prediction_sha256"]
            or len(row["details"]) != 127):
        raise ValueError("invalid corrected-score receipt identity")
    old = {r["prompt_sha256"]: r for r in expected[name]["details"]}
    raw = {r["prompt_sha256"]: r for r in selected[name]["records"]}
    details = row["details"]
    if len({r["prompt_sha256"] for r in details}) != 127 or {r["prompt_sha256"] for r in details} != set(old):
        raise ValueError("corrected-score question set differs")
    for r in details:
        key = r["prompt_sha256"]
        if (r["gold"] != old[key]["gold"] or r["response_sha256"] != raw[key]["response_sha256"]
                or any(r["original"][k] != old[key][k] for k in
                       ("answer", "pattern_index", "cushion", "match_span", "correct", "gold"))):
            raise ValueError("corrected-score receipt changed original evidence")
        fixed = r["corrected"]
        if (fixed["answer"] not in ("", "A", "B", "C", "D")
                or fixed["status"] not in ("accepted", "incomplete_response", "missing_reasoning_end",
                    "ambiguous_reasoning_boundary", "missing_final_answer", "invalid_final_format")
                or (fixed["status"] == "accepted") != bool(fixed["answer"])
                or fixed["correct"] != int(fixed["answer"] == r["gold"])
                or fixed["finish_reason"] != raw[key]["finish_reason"]
                or fixed["termination_verified"] != (fixed["finish_reason"] == "stop")):
            raise ValueError("inconsistent corrected-score receipt")


def score(shared, output):
    baseline = questions.historical(shared)
    expected, protected = {}, dict(baseline["sources"])
    for path, sha in baseline["sources"].items():
        for row in json.loads(historical.checked_read(Path(path), sha))["runs"]:
            if row["status"] == "reproduced":
                expected[row["run"]] = row
    protected.update({str(path): probe.sha(path) for path in shared.glob("oscar-benchmark-evidence-*.json")})
    collections, problems = historical.known_runs(shared)
    jobs, selected_by_run = [], {}
    for side, names in collector.RUNS.items():
        for name in names:
            versions = list(collections.get(name, {}).values())
            if len(versions) != 1:
                raise ValueError("missing/conflicting original collection: " + name)
            selected = collector.select_predictions(versions[0])
            if selected is None or selected["sha256"] != expected[name]["prediction_sha256"]:
                raise ValueError("prediction identity differs from reproduced score: " + name)
            selected_by_run[name] = selected
            jobs.append(dict(kind="historical", run=versions[0], selected=selected,
                expected=expected[name], profile=baseline["profile"], side=side))
    parallelism = worker_capacity(jobs)
    if parallelism["workers"] > 1:
        with ProcessPoolExecutor(max_workers=parallelism["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(_score_job, jobs))
    else:
        results = [_score_job(job) for job in jobs]
    identity = probe.digest({p.name: probe.sha(p) for p in
        (Path(__file__), Path(final.__file__), Path(historical.__file__), Path(collector.__file__), Path(questions.__file__))})
    contract = dict(schema=1, implementation_sha256=identity, policy=final.POLICY,
                    plan_sha256=collector.PLAN, profile_id=baseline["profile_id"])
    snapshot = shared / ("oscar-final-score-evidence-" + uuid.uuid4().hex + ".json")
    probe.save(snapshot, dict(**contract, runs=results))  # Atomic .tmp -> .json publication.
    merged, receipt_sources, ignored = {}, {}, 0
    for path in sorted(shared.glob("oscar-final-score-evidence-*.json")):
        data = path.read_bytes()
        value = json.loads(data)
        if any(value.get(k) != v for k, v in contract.items()):
            ignored += 1
            continue
        receipt_sources[str(path)] = hashlib.sha256(data).hexdigest()
        for row in value["runs"]:
            if row["status"] != "verified":
                continue
            _validate_receipt(row, expected, baseline["profile_id"], selected_by_run)
            merged.setdefault(row["run"], {})[probe.digest(row["details"])] = row
    if any(len(v) != 1 for v in merged.values()):
        raise ValueError("conflicting corrected-score receipts; no comparison emitted")
    usable = {k: next(iter(v.values())) for k, v in merged.items()}
    errors = [r for r in results if r["status"] == "failed"]
    by_side = {side: dict(runs=sum(name in usable for name in names),
        **aggregate([r for name in names if name in usable for r in usable[name]["details"]]))
        for side, names in collector.RUNS.items()}
    for path, sha in {**protected, **receipt_sources}.items():
        historical.checked_read(Path(path), sha)
    complete = set(usable) == set(expected) and not errors
    summary = dict(status="failed" if errors else "completed", comparison_status="completed" if complete else "partial",
        policy=final.POLICY["name"], historical_runs=len(usable),
        historical_responses=sum(r["n"] for r in by_side.values()), by_side=by_side,
        local_verified=sum(r["status"] == "verified" for r in results),
        namespace_missing=[r["run"] for r in results if r["status"] == "namespace_missing"],
        missing_runs=sorted(set(expected)-set(usable)), errors=errors, ignored_receipts=ignored,
        inputs_unchanged=not errors, parallelism=parallelism, quality_acceptance="not_measured",
        snapshot=str(snapshot), report=str(output / "final-score.json"), scope=SCOPE)
    if complete:
        summary["original_net_correct_change"] = by_side["new"]["original_correct"] - by_side["old"]["original_correct"]
        summary["corrected_net_correct_change"] = by_side["new"]["corrected_correct"] - by_side["old"]["corrected_correct"]
        summary["original_gap_pp"] = by_side["new"]["original_accuracy"] - by_side["old"]["original_accuracy"]
        summary["corrected_gap_pp"] = by_side["new"]["corrected_accuracy"] - by_side["old"]["corrected_accuracy"]
    full = dict(**summary, contract=contract, historical=usable, local_results=results,
                baseline_sources=protected, receipt_sources=receipt_sources, discovery_problems=problems)
    probe.save(output / "final-score.json", full)
    if len(json.dumps(summary, ensure_ascii=True)) > 24000:
        raise ValueError("corrected-score summary exceeds two-container copy budget; full report saved")
    return summary
