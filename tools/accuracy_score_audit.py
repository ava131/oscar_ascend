"""Archive #180: audit accidental answer matches without changing any score.

Original scorer/profile and reproduced scores remain authoritative for the
historical metric. Structural flags are observations, not a replacement parser
or proof of final-answer correctness. CPU only; no benchmark or model startup.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
from pathlib import Path
import re
import uuid

from tools import accuracy_question_controls as questions
from tools import accuracy_saved_benchmark as scorer
from tools import accuracy_saved_questions as saved
from tools import collect_benchmark_regression as collector
from tools import probe_model_regression as probe
from tools.cpu_parallelism import available_cpus


TERMINAL_FORMAT = r'(?:^|\n)[ \t]*[Tt]he correct answer is:?\s+\(?([ABCD])\)?[.!。]?[ \t\r\n]*\Z'
FLAGS = ("embedded_letter", "multi_option_capture", "no_end_marker", "unclosed_start_marker",
         "scoring_text_equals_raw", "terminal_format_present", "terminal_format_disagrees")


def worker_capacity(jobs):
    """Bound independent JSON jobs by CPU quota and visible memory headroom."""
    memory = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                memory.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError):
        pass  # Non-Linux: CPU count and task count still apply.
    root = Path("/sys/fs/cgroup")
    groups = {root}
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                group = root / line[3:].lstrip("/")
                groups.update(p for p in (group, *group.parents) if p.is_relative_to(root))
    except OSError:
        pass
    for group in groups:
        try:
            limit = (group / "memory.max").read_text().strip()
            if limit != "max":
                memory.append(max(0, int(limit) - int((group / "memory.current").read_text())))
        except (OSError, ValueError):
            pass
    sizes = []
    for job in jobs:
        path = (Path(job["run"]["folder"]) / job["selected"]["path"] if job["kind"] == "historical"
                else Path(job["shared"]) / job["row"]["run"] / "question-controls.json")
        try:
            sizes.append(path.stat().st_size)
        except FileNotFoundError:
            continue  # Explicit namespace-missing result is produced by the worker.
    estimated = 64 * 1024**2 + 8 * max(sizes, default=0)
    workers = min(available_cpus(), len(jobs))
    if memory:
        workers = min(workers, max(1, min(memory) // 2 // estimated))
    return dict(workers=workers, available_cpus=available_cpus(),
                visible_memory_headroom_bytes=min(memory) if memory else None,
                estimated_bytes_per_worker=estimated)


def observation(raw, gold, profile):
    answer = scorer.extract(raw, profile)
    detail = saved.answer_context(dict(text=raw, answer=answer, correct=answer["answer"] == gold,
        finish_reason=None, completion_tokens=None, open_think=False), profile)
    text = saved.scoring_text(raw, profile)
    span, word, word_chars, captured_options, capture_chars = detail["option_span"], None, 0, [], 0
    if span is not None:
        start, end = span
        while start > 0 and text[start-1].isalpha():
            start -= 1
        while end < len(text) and text[end].isalpha():
            end += 1
        word_chars = end-start
        word = text[start:min(end, start+48)] + ("…" if word_chars > 48 else "")
        match = re.search(detail["pattern"], text, re.DOTALL)
        capture = match.group(1) if match.group(1) not in (None, "") else match.group(0)
        capture_chars = len(capture)
        captured_options = [o for o in profile["options"] if o in capture]
    model = profile.get("model_postprocessor", {})
    start_marker, end_marker = model.get("think_start_token", "<think>"), model.get("think_end_token", "</think>")
    terminal = re.search(TERMINAL_FORMAT, text)
    terminal_option = terminal.group(1) if terminal else None
    flags = dict(embedded_letter=word_chars > len(answer["answer"]),
        multi_option_capture=len(captured_options) > 1, no_end_marker=end_marker not in raw,
        unclosed_start_marker=raw.rfind(start_marker) > raw.rfind(end_marker),
        scoring_text_equals_raw=text == raw.strip(), terminal_format_present=terminal is not None,
        terminal_format_disagrees=terminal is not None and terminal_option != answer["answer"])
    return dict(**answer, correct=int(answer["answer"] == gold), gold=gold,
        response_sha256=collector.digest(raw), raw_chars=len(raw), scoring_chars=len(text),
        option_span=span, option_word=word, option_word_chars=word_chars,
        capture_chars=capture_chars, captured_options=captured_options,
        flags=flags, terminal_format_option=terminal_option, option_context=detail["option_context"],
        raw_tail=raw[-160:], scoring_tail=text[-160:])


def _historical_job(job):
    run, selected, expected, profile = (job[k] for k in ("run", "selected", "expected", "profile"))
    path = Path(run["folder"]) / selected["path"]
    try:
        data = scorer.checked_read(path, selected["sha256"])
    except FileNotFoundError as error:
        return dict(run=run["run"], status="namespace_missing", error=f"FileNotFoundError: {error}")
    payload = ([json.loads(line) for line in data.splitlines() if line.strip()]
               if path.suffix == ".jsonl" else json.loads(data))
    raw_rows = list(collector.records(payload))
    normalized = [collector.normalize(*r) for r in raw_rows]
    if normalized != selected["records"] or len(raw_rows) != 127:
        raise ValueError("prediction records differ from original collection")
    expected_rows = {r["prompt_sha256"]: r for r in expected["details"]}
    details = []
    for (_, raw, key), norm in zip(raw_rows, normalized):
        gold = raw.get("gold")
        if isinstance(gold, list) and len(gold) == 1:
            gold = gold[0]
        text = collector.response_text(raw[key])
        if not isinstance(text, str) or gold not in ("A", "B", "C", "D"):
            raise ValueError("unsupported saved text/gold")
        row = observation(text, gold, profile)
        original = expected_rows[norm["prompt_sha256"]]
        if any(row[k] != original[k] for k in ("answer", "pattern_index", "cushion", "match_span", "correct", "gold")):
            raise ValueError("original scoring receipt no longer reproduces")
        details.append(dict(prompt_sha256=norm["prompt_sha256"], finish=norm["finish_reason"],
                            completion_tokens=norm["completion_tokens"], **row))
    accuracy = 100 * sum(r["correct"] for r in details) / 127
    if abs(accuracy - expected["accuracy"]) >= 1e-8:
        raise ValueError("historical aggregate no longer reproduces")
    scorer.checked_read(path, selected["sha256"])
    return dict(status="verified", run=run["run"], side=job["side"], details=details,
        source_profile=expected["source_profile"], prediction_sha256=selected["sha256"],
        original_accuracy=accuracy, source=str(path))


def _control_job(job):
    validated = saved._detail_run((job["shared"], job["row"]))
    report = json.loads(scorer.checked_read(Path(validated["source"]), validated["source_sha256"]))
    details = []
    for arm in report["arms"]:
        for key, record in arm["responses"].items():
            row = observation(record["text"], record["gold"], validated["profile"])
            if row["correct"] != record["correct"] or row["answer"] != record["answer"]["answer"]:
                raise ValueError("control scoring changed")
            details.append(dict(arm=arm["name"], request=key, finish=record["finish_reason"],
                                completion_tokens=record["completion_tokens"], **row))
    scorer.checked_read(Path(validated["source"]), validated["source_sha256"])
    return dict(status="verified", run=validated["run"], revision=validated["revision"],
                source=validated["source"], source_sha256=validated["source_sha256"], details=details)


def _job(job):
    try:
        return (_historical_job if job["kind"] == "historical" else _control_job)(job)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return dict(run=job.get("run", job.get("row"))["run"],
                    status="failed", error=f"{type(error).__name__}: {error}")


def aggregate(rows):
    flags, patterns, words, classes = Counter(), {}, Counter(), {}
    for row in rows:
        flags.update(k for k, v in row["flags"].items() if v)
        index = str(row["pattern_index"])
        group = patterns.setdefault(index, dict(n=0, original_correct=0, embedded_letter=0, multi_option_capture=0))
        group["n"] += 1
        group["original_correct"] += row["correct"]
        for flag in ("embedded_letter", "multi_option_capture"):
            group[flag] += row["flags"][flag]
        if row["flags"]["embedded_letter"]:
            words[row["option_word"]] += 1
        label = ("missing" if not row["answer"] else "embedded_letter" if row["flags"]["embedded_letter"]
                 else "multiple_options_in_capture" if row["flags"]["multi_option_capture"] else "other_match")
        category = classes.setdefault(label, dict(n=0, original_correct=0))
        category["n"] += 1
        category["original_correct"] += row["correct"]
    return dict(n=len(rows), original_correct=sum(r["correct"] for r in rows),
        flags={k: flags[k] for k in FLAGS}, patterns=patterns, match_classes=classes,
        embedded_words=words.most_common(12), word_prefix_chars_max=48,
        finish_reasons=dict(Counter(r.get("finish") or "unknown" for r in rows)))


def _examples(rows, limit=6):
    selected, seen = [], set()
    # Deterministic structural variety, never selected by correctness/gold.
    for row in rows:
        signature = (row["pattern_index"], row["flags"]["embedded_letter"], row["flags"]["terminal_format_disagrees"])
        if signature in seen:
            continue
        seen.add(signature)
        selected.append({k: row[k] for k in ("answer", "gold", "correct", "pattern_index", "option_word",
            "option_span", "option_context", "raw_tail", "terminal_format_option", "flags")})
        selected[-1]["key"] = row.get("prompt_sha256", row.get("request"))
        if len(selected) == limit:
            break
    return selected


def bounded_summary(summary):
    # Counts and failure statuses are never dropped to meet the copy limit.
    for limit in (160, 80, 40, 20):
        candidate = copy.deepcopy(summary)
        def shorten(group):
            result, rows = copy.deepcopy(group), []
            for original in group.get("examples", []):
                row = copy.deepcopy(original)
                row["raw_tail"] = row["raw_tail"][-limit:]
                if row["option_context"] is not None:
                    center = min(90, row["option_span"][0])
                    row["option_context"] = row["option_context"][max(0, center-limit//2):center+1+limit//2]
                rows.append(row)
            if "examples" in group:
                result["examples"] = rows
            return result
        candidate["by_side"] = {key: shorten(group) for key, group in summary["by_side"].items()}
        candidate["controls"] = [shorten(group) for group in summary["controls"]]
        candidate["example_tail_chars_max"] = limit
        if len(json.dumps(candidate, ensure_ascii=True)) <= 48000:
            return candidate
    raise ValueError("score audit summary exceeds budget; full report saved")


def audit(shared, output):
    baseline = questions.historical(shared)
    expected = {}
    for path, sha in baseline["sources"].items():
        value = json.loads(scorer.checked_read(Path(path), sha))
        for row in value["runs"]:
            if row["status"] == "reproduced":
                expected[row["run"]] = row
    collections, problems = scorer.known_runs(shared)
    jobs, local_errors = [], []
    for side, names in collector.RUNS.items():
        for name in names:
            versions = list(collections.get(name, {}).values())
            if len(versions) != 1:
                local_errors.append(dict(run=name, status="failed", error="missing/conflicting original collection"))
                continue
            selected = collector.select_predictions(versions[0])
            if selected is None or selected["sha256"] != expected[name]["prediction_sha256"]:
                raise ValueError("prediction identity differs from reproduced score: " + name)
            jobs.append(dict(kind="historical", run=versions[0], selected=selected,
                             expected=expected[name], profile=baseline["profile"], side=side))
    inspections = sorted(shared.glob("oscar-accuracy-diagnosis-*/question-inspection.json"))
    if not inspections:
        raise ValueError("missing saved question inspection")
    source = inspections[-1]
    source_sha = probe.sha(source)
    inspection = json.loads(scorer.checked_read(source, source_sha))
    if inspection["status"] != "completed" or inspection["inputs_unchanged"] is not True:
        raise ValueError("latest question inspection is incomplete")
    verified_controls = [r for r in inspection["runs"] if r["status"] == "verified"]
    from tools.accuracy_diagnosis import HISTORICAL_REVISIONS
    if not set(HISTORICAL_REVISIONS) <= {r["revision"] for r in verified_controls}:
        raise ValueError("question inspection lacks both revisions")
    for row in inspection["runs"]:
        if row["status"] == "verified":
            jobs.append(dict(kind="control", shared=str(shared), row=row))
    parallelism = worker_capacity(jobs)
    workers = parallelism["workers"]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(_job, jobs))
    else:
        results = [_job(job) for job in jobs]
    historical = [r for job, r in zip(jobs, results) if job["kind"] == "historical"]
    controls = [r for job, r in zip(jobs, results) if job["kind"] == "control"]
    for path, sha in {str(source): source_sha, **baseline["sources"]}.items():
        scorer.checked_read(Path(path), sha)
    identity = probe.digest({p.name: probe.sha(p) for p in
        (Path(__file__), Path(saved.__file__), Path(scorer.__file__), Path(questions.__file__))})
    snapshot = dict(schema=1, plan_sha256=collector.PLAN, audit_sha256=identity,
                    profile_id=baseline["profile_id"], runs=historical)
    destination = shared / ("oscar-score-audit-evidence-" + uuid.uuid4().hex + ".json")
    probe.save(destination, snapshot)
    merged, receipt_sources, ignored = {}, {}, 0
    for path in sorted(shared.glob("oscar-score-audit-evidence-*.json")):
        data = path.read_bytes()
        value = json.loads(data)
        if (value.get("schema") != 1 or value.get("audit_sha256") != identity or
                value.get("plan_sha256") != collector.PLAN or value.get("profile_id") != baseline["profile_id"]):
            ignored += 1
            continue
        receipt_sources[str(path)] = probe.sha(path)
        for row in value["runs"]:
            if row["status"] != "verified":
                continue
            name = row["run"]
            if (name not in expected or row["source_profile"] != baseline["profile_id"] or
                    row["prediction_sha256"] != expected[name]["prediction_sha256"] or len(row["details"]) != 127):
                raise ValueError("invalid shared score audit identity")
            original = {r["prompt_sha256"]: r for r in expected[name]["details"]}
            if {r["prompt_sha256"] for r in row["details"]} != set(original):
                raise ValueError("shared score audit question set differs")
            for r in row["details"]:
                if any(r[k] != original[r["prompt_sha256"]][k] for k in ("answer", "gold", "correct", "pattern_index", "match_span", "cushion")):
                    raise ValueError("shared score audit changed historical score")
            merged.setdefault(name, {})[probe.digest(row["details"])] = row
        if path.read_bytes() != data:
            raise ValueError("shared receipt changed while read")
    if any(len(v) != 1 for v in merged.values()):
        raise ValueError("conflicting shared score audit results")
    usable = {k: next(iter(v.values())) for k, v in merged.items()}
    by_side = {}
    for side, names in collector.RUNS.items():
        rows = [r for name in names if name in usable for r in usable[name]["details"]]
        by_side[side] = dict(runs=sum(name in usable for name in names), **aggregate(rows), examples=_examples(rows))
    errors = local_errors + [r for r in results if r["status"] == "failed"]
    complete = len(usable) == 20
    full = dict(status="failed" if errors else "completed", historical=usable, controls=controls,
        inputs_unchanged=not errors, baseline_sources=baseline["sources"], source_inspection=str(source),
        source_inspection_sha256=source_sha, receipt_sources=receipt_sources, local_results=historical + local_errors,
        discovery_problems=problems, profile=baseline["profile"], diagnostic_terminal_pattern=TERMINAL_FORMAT)
    probe.save(output / "score-audit.json", full)
    control_summary = []
    for run in controls:
        if run["status"] != "verified":
            control_summary.append(run)
            continue
        control_summary.append(dict(run=run["run"], revision=run["revision"], **aggregate(run["details"]),
            by_arm={name: aggregate([r for r in run["details"] if r["arm"] == name]) for name in saved.ARMS},
            examples=_examples(run["details"])))
    summary = dict(status=full["status"], comparison_status="completed" if complete else "partial",
        historical_runs=len(usable), historical_responses=sum(r["n"] for r in by_side.values()),
        missing_runs=sorted(set(expected)-set(usable)), by_side=by_side, controls=control_summary,
        local_verified=sum(r["status"] == "verified" for r in historical),
        namespace_missing=[r["run"] for r in historical if r["status"] == "namespace_missing"],
        errors=errors, ignored_receipts=ignored, inputs_unchanged=not errors,
        parallelism=parallelism,
        profile_id=baseline["profile_id"], patterns={str(i): p for i, p in enumerate(baseline["profile"]["patterns"])},
        snapshot=str(destination), report=str(output / "score-audit.json"),
        scope="CPU structural audit; original scores unchanged; terminal-format flags are not a corrected accuracy or final-answer proof; historical finish reasons may be unknown")
    if complete:
        summary["original_net_correct_change"] = by_side["new"]["original_correct"] - by_side["old"]["original_correct"]
        patterns = set(by_side["new"]["patterns"]) | set(by_side["old"]["patterns"])
        summary["net_correct_by_pattern"] = {p: by_side["new"]["patterns"].get(p, {}).get("original_correct", 0)
            - by_side["old"]["patterns"].get(p, {}).get("original_correct", 0) for p in sorted(patterns)}
        classes = set(by_side["new"]["match_classes"]) | set(by_side["old"]["match_classes"])
        summary["net_correct_by_match_class"] = {k: by_side["new"]["match_classes"].get(k, {}).get("original_correct", 0)
            - by_side["old"]["match_classes"].get(k, {}).get("original_correct", 0) for k in sorted(classes)}
    return bounded_summary(summary)
