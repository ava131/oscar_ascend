"""Archive #180: describe saved score differences without rescoring or inference.

Marker/format strata describe text, not proven final answers. Question groups
are distributions over ten runs per side, never paired run/seed transitions.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

from tools import accuracy_saved_benchmark as scorer
from tools import collect_benchmark_regression as collector
from tools import probe_model_regression as probe
from tools.cpu_parallelism import available_cpus


SCOPE = ("CPU breakdown of saved, receipt-bound observations; no raw prediction/HTTP re-audit, "
         "model run or rescoring. Marker/terminal format does not prove a final answer. "
         "Stratum differences are descriptive, not causal; ten runs are not seed-paired.")


def stage(row):
    flags = row["flags"]
    if flags["unclosed_start_marker"]:
        return "unclosed_start"
    return (("no_end" if flags["no_end_marker"] else "end_present") +
            ("_terminal" if flags["terminal_format_present"] else "_no_terminal"))


def match_class(row):
    return ("missing" if not row["answer"] else
            "embedded_letter" if row["flags"]["embedded_letter"] else
            "multiple_options_in_capture" if row["flags"]["multi_option_capture"] else "other_match")


def counts(rows):
    n, correct = len(rows), sum(r["correct"] for r in rows)
    return dict(n=n, original_correct=correct, original_accuracy=100*correct/n if n else None)


def groups(rows, key):
    labels = {}
    for row in rows:
        labels.setdefault(key(row), []).append(row)
    return {label: counts(group) for label, group in sorted(labels.items())}


def run_groups(run):
    rows = run["details"]
    return dict(run=run["run"], **counts(rows),
        by_stage=groups(rows, stage),
        by_pattern_stage=groups(rows, lambda r: str(r["pattern_index"]) + "|" + stage(r)),
        by_match_class_stage=groups(rows, lambda r: match_class(r) + "|" + stage(r)),
        finish_reasons=dict(Counter(r.get("finish") or "unknown" for r in rows)))


def read_source(shared):
    paths = sorted(shared.glob("oscar-accuracy-diagnosis-*/score-audit.json"))
    if not paths:
        raise ValueError("missing score-audit.json; complete --score-audit in both containers first")
    source = paths[-1]
    protected = {str(source): probe.sha(source)}
    full = json.loads(scorer.checked_read(source, protected[str(source)]))
    expected = {n: (side, score) for side, runs in collector.RUNS.items() for n, score in runs.items()}
    runs = full.get("historical", {})
    if full.get("status") != "completed" or full.get("inputs_unchanged") is not True or set(runs) != set(expected):
        raise ValueError("latest score audit is failed/incomplete; require all 20 runs, without stale fallback")
    receipts, identities = {}, set()
    profile_id = probe.digest(full["profile"])
    for original, sha in full["receipt_sources"].items():
        # These receipts live directly under the shared root. Rebase only this
        # recorded file name, preserving its hash, for different mount paths.
        path = shared / Path(original).name
        if not path.name.startswith("oscar-score-audit-evidence-"):
            raise ValueError("unexpected audit receipt path")
        value = json.loads(scorer.checked_read(path, sha))
        protected[str(path)] = sha
        if (value.get("schema") != 1 or value.get("plan_sha256") != collector.PLAN
                or value.get("profile_id") != profile_id or not value.get("audit_sha256")):
            raise ValueError("audit receipt identity differs")
        identities.add(value["audit_sha256"])
        for run in value["runs"]:
            if run["status"] != "verified":
                continue
            name = run["run"]
            if name not in expected:
                raise ValueError("unexpected audit run")
            if name in receipts and probe.digest(receipts[name]) != probe.digest(run):
                raise ValueError("conflicting audit receipts")
            receipts[name] = run
    if len(identities) != 1 or set(receipts) != set(expected):
        raise ValueError("incomplete or mixed-version audit receipts")
    common = None
    for name, run in runs.items():
        if probe.digest(run) != probe.digest(receipts[name]):
            raise ValueError("saved audit differs from its hashed receipt: " + name)
        rows = run["details"]
        keys = [r["prompt_sha256"] for r in rows]
        question_golds = {r["prompt_sha256"]: r["gold"] for r in rows}
        if len(rows) != 127 or len(set(keys)) != 127 or (common is not None and common != question_golds):
            raise ValueError("audit prompt/gold set differs")
        common = question_golds
        if (run["run"] != name or run["side"] != expected[name][0]
                or run["source_profile"] != profile_id):
            raise ValueError("audit run/profile identity differs")
        for row in rows:
            if row["gold"] not in ("A", "B", "C", "D") or row["correct"] != int(row["answer"] == row["gold"]):
                raise ValueError("audit correctness differs")
            if any(type(v) is not bool for v in row["flags"].values()):
                raise ValueError("invalid structural flags")
            stage(row)  # Require all stage inputs, without inferring absent flags.
        if abs(counts(rows)["original_accuracy"] - expected[name][1]) >= 1e-8:
            raise ValueError("audit score differs from historical metric")
    return source, full, protected


def delta_groups(sides, field):
    old, new = sides["old"][field], sides["new"][field]
    zero = dict(n=0, original_correct=0, original_accuracy=None)
    return {k: dict(old=old.get(k, zero), new=new.get(k, zero),
                    net_original_correct=new.get(k, zero)["original_correct"]-old.get(k, zero)["original_correct"])
            for k in sorted(set(old) | set(new))}


def question_groups(runs):
    by_question = {}
    for side, names in collector.RUNS.items():
        for name in names:
            for row in runs[name]["details"]:
                by_question.setdefault(row["prompt_sha256"], {}).setdefault(side, []).append(row)
    questions = []
    for key, sides in sorted(by_question.items()):
        result = dict(prompt_sha256=key, gold=sides["old"][0]["gold"])
        for side, rows in sides.items():
            terminal = [r for r in rows if r["flags"]["terminal_format_present"]]
            closed_terminal = [r for r in rows if stage(r) == "end_present_terminal"]
            result[side] = dict(**counts(rows), terminal=counts(terminal),
                end_present_terminal=counts(closed_terminal), by_stage=groups(rows, stage),
                answers=dict(sorted(Counter(r["answer"] for r in rows).items())))
        result["net_original_correct"] = result["new"]["original_correct"]-result["old"]["original_correct"]
        result["terminal_count_change"] = result["new"]["terminal"]["n"]-result["old"]["terminal"]["n"]
        strong = sum(result[s]["end_present_terminal"]["n"] for s in ("old", "new"))
        result["marker_cohort"] = ("all_20_end_present_terminal" if strong == 20 else
                                   "no_end_present_terminal" if strong == 0 else "mixed_marker_coverage")
        questions.append(result)
    cohorts = {}
    for label in sorted({q["marker_cohort"] for q in questions}):
        selected = [q for q in questions if q["marker_cohort"] == label]
        cohorts[label] = dict(questions=len(selected),
            by_side={side: dict(n=sum(q[side]["n"] for q in selected),
                original_correct=sum(q[side]["original_correct"] for q in selected)) for side in ("old", "new")},
            net_original_correct=sum(q["net_original_correct"] for q in selected))
    return questions, cohorts


def breakdown(shared, output):
    source, full, protected = read_source(shared)
    runs = full["historical"]
    workers = min(available_cpus(), len(runs))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            per_run = list(pool.map(run_groups, runs.values()))
    else:
        per_run = [run_groups(run) for run in runs.values()]
    sides = {side: run_groups(dict(run=side,
        details=[row for name in names for row in runs[name]["details"]])) for side, names in collector.RUNS.items()}
    questions, cohorts = question_groups(runs)
    net = sides["new"]["original_correct"] - sides["old"]["original_correct"]
    partitions = {field: delta_groups(sides, field) for field in
                  ("by_stage", "by_pattern_stage", "by_match_class_stage")}
    if any(sum(r["net_original_correct"] for r in group.values()) != net for group in partitions.values()):
        raise ValueError("stratum accounting does not sum to historical difference")
    for path, sha in protected.items():
        scorer.checked_read(Path(path), sha)
    result = dict(status="completed", source_report=str(source), source_sha256=protected[str(source)],
        receipt_sources=protected, inputs_unchanged=True, historical_runs=len(runs), historical_responses=2540,
        original_net_correct_change=net, by_side=sides, differences=partitions,
        question_cohorts=cohorts, questions=questions, per_run=per_run,
        parallelism=dict(workers=workers, available_cpus=available_cpus()), scope=SCOPE)
    path = output / "score-breakdown.json"
    probe.save(path, result)
    summary = {k: v for k, v in result.items() if k not in ("receipt_sources", "questions", "per_run", "by_side")}
    summary["by_side"] = {side: {k: group[k] for k in ("n", "original_correct", "original_accuracy", "finish_reasons")}
                          for side, group in sides.items()}
    def compact(q):
        return {k: ({f: v[f] for f in ("original_correct", "terminal", "end_present_terminal", "answers")}
                    if k in ("old", "new") else v) for k, v in q.items()}
    summary["largest_drops"] = [compact(q) for q in sorted(questions,
        key=lambda q: (q["net_original_correct"], q["prompt_sha256"])) if q["net_original_correct"] < 0][:6]
    summary["largest_gains"] = [compact(q) for q in sorted(questions,
        key=lambda q: (-q["net_original_correct"], q["prompt_sha256"])) if q["net_original_correct"] > 0][:6]
    summary["largest_terminal_coverage_changes"] = [compact(q) for q in sorted(questions,
        key=lambda q: (-abs(q["terminal_count_change"]), q["prompt_sha256"])) if q["terminal_count_change"]][:6]
    summary["report"] = str(path)
    if len(json.dumps(summary, ensure_ascii=True)) > 48000:
        raise ValueError("score breakdown exceeds copy-back budget; full report saved")
    return summary
