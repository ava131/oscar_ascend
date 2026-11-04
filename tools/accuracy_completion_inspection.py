"""Archive #180: CPU verification of saved completion HTTP and answer regions.

Original scores stay unchanged. Exact post-think syntax is a structural check,
not a replacement benchmark or a semantic judgment of the model's reasoning.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import re

from tools import accuracy_completion_controls as completion
from tools import accuracy_question_controls as questions
from tools import probe_model_regression as probe
from tools.cpu_parallelism import available_cpus


SCOPE = ("CPU saved HTTP/prompt/scorer verification and exact post-think answer syntax; "
         "no model run, production/scorer change or quality acceptance; saved route/cleanup not re-executed")
ARMS = dict(completion.ARMS)


def answer_region(record, profile):
    """Accept only a stopped response with one complete, exact answer suffix."""
    raw = record["text"]
    model = profile["model_postprocessor"]
    start, end = model.get("think_start_token"), model.get("think_end_token")
    result = dict(status="unclassified", option=None, correct=None, suffix=None)
    if model.get("name") != "extract_non_reasoning_content" or not start or not end:
        return dict(result, reason="unsupported reasoning marker contract")
    if record["finish_reason"] != "stop":
        return dict(result, reason="response did not stop")
    if raw.count(end) != 1 or raw.count(start) > 1 or raw.rfind(start) > raw.find(end):
        return dict(result, reason="missing or ambiguous reasoning boundary")
    suffix = raw.split(end, 1)[1].strip()
    result["suffix"] = suffix[:240]
    match = re.fullmatch(r"[Tt]he correct answer is:?\s+\(([ABCD])\)\.?", suffix)
    if match is None:
        return dict(result, reason="post-think text is not exactly one answer sentence")
    option = match[1]
    return dict(result, status="exact_post_think_answer", option=option,
                correct=int(option == record["gold"]))


def inspect_run(path):
    path = Path(path)
    protected = {}
    row = dict(run=path.parent.name, report=str(path), status="failed")

    def read(file):
        raw = file.read_bytes()
        protected[str(file)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    try:
        report = read(path)
        row.update(original_status=report.get("status"), revision=report.get("service_checkout", {}).get("revision"),
                   build=report.get("artifact_signature"), devices=report.get("devices"),
                   run_id=report.get("run_id", path.parent.name))
        if report.get("status") != "completed":
            row.update(status="skipped", reason="original run incomplete; excluded from comparisons",
                       original_error=report.get("error"))
        else:
            if report.get("completion_protocol") != completion.PROTOCOL or report.get("question_protocol") != completion.PROTOCOL:
                raise ValueError("completion protocol mismatch")
            if not row["revision"] or not row["build"] or report.get("inputs_unchanged") is not True:
                raise ValueError("missing environment identity or original input integrity")
            prompts = read(path.parent / "prompt-token-ids.json")
            profile = report["question_history"]["profile"]
            profile_id = probe.digest({k: profile[k] for k in questions.PROFILE_FIELDS})
            identity = report["comparison_identity"]
            if (profile_id != report["question_history"]["profile_id"] or identity["question_profile"] != profile_id
                    or identity["output_tokens"] != completion.PROTOCOL):
                raise ValueError("scorer/comparison identity mismatch")
            config_identity = {k: v for k, v in report["config"].items() if k not in
                               {"devices", "port", "host", "device_policy", "rotation_artifact", "model"}}
            if identity["config"] != config_identity:
                raise ValueError("configuration identity mismatch")
            provenance = report["retained_provenance"]
            if (len(prompts) != completion.PROTOCOL["questions"] or set(prompts) != set(provenance)
                    or set(prompts) != set(report["prompts"]) or set(prompts) != set(identity["prompts"])):
                raise ValueError("question set mismatch")
            for case, ids in prompts.items():
                if (not isinstance(ids, list) or not ids or not all(type(i) is int and i >= 0 for i in ids)
                        or report["prompts"][case] != dict(tokens=len(ids), sha256=probe.digest(ids))
                        or identity["prompts"][case] != probe.digest(ids)
                        or provenance[case]["prompt_token_sha256"] != probe.digest(ids)
                        or provenance[case]["gold"] not in ("A", "B", "C", "D")):
                    raise ValueError("prompt/gold identity mismatch: " + case)
            arms, details, receipts = set(), [], []
            for arm in report["arms"]:
                name = arm["name"]
                if (name not in ARMS or name in arms or arm["matrix_sha256"] != ARMS[name]
                        or arm["native"] is not (ARMS[name] is None) or arm["status"] != "completed"):
                    raise ValueError("arm/PT/status mismatch")
                arms.add(name)
                receipts.append(dict(arm=name, route=arm.get("route_evidence", {}).get("status"),
                    cleanup=arm.get("server", {}).get("cleanup_complete"), release=arm.get("release", {}).get("status")))
                if receipts[-1]["route"] != "passed" or receipts[-1]["cleanup"] is not True or receipts[-1]["release"] != "passed":
                    raise ValueError("completed arm has unsuccessful saved route/cleanup/release")
                expected = {f"{mode}_{case}": (mode, case, ids) for case, ids in prompts.items()
                            for mode in completion.PROTOCOL["modes"]}
                if set(arm["responses"]) != set(expected):
                    raise ValueError("missing/unexpected response")
                for key, (mode, case, ids) in expected.items():
                    folders = list((path.parent / name / "requests").glob(key + "-*"))
                    if len(folders) != 1:
                        raise ValueError("missing/ambiguous raw HTTP: " + key)
                    request, response = (read(folders[0] / f) for f in ("request.json", "response.json"))
                    if request["payload"] != completion.payload(report["config"], ids) or response.get("status") != "passed":
                        raise ValueError("HTTP/payload mismatch: " + key)
                    actual = completion.response_record(response["body"], ids, provenance[case]["gold"], profile)
                    if actual != arm["responses"][key]:
                        raise ValueError("raw HTTP disagrees with retained record: " + key)
                    before = actual["cutoff"].get("observation")
                    details.append(dict(arm=name, mode=mode, case=case, request=key, gold=actual["gold"],
                        tokens=actual["completion_tokens"], finish=actual["finish_reason"],
                        cutoff_status=actual["cutoff"]["status"], cutoff=before, full=actual["full"],
                        answer_region=answer_region(actual, profile)))
            if arms != set(ARMS):
                raise ValueError("missing control arm")
            # Group by the recorded comparison identity, including protocol and
            # prompts; devices/order are provenance, never old/new identifiers.
            cohort = probe.digest(dict(identity=identity, golds={k: dict(gold=v["gold"],
                prompt_sha256=v["prompt_sha256"]) for k, v in provenance.items()}))
            row.update(status="verified", verified_responses=len(details), cohort=cohort,
                       details=details, receipts=receipts, profile_id=profile_id)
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


def totals(rows):
    paired = [r for r in rows if r["cutoff_status"] == "verified"]
    exact = [r for r in rows if r["answer_region"]["status"] == "exact_post_think_answer"]
    return dict(n=len(rows), cutoff_verified=len(paired), cutoff_correct=sum(r["cutoff"]["correct"] for r in paired),
        full_correct=sum(r["full"]["correct"] for r in rows),
        transitions=dict(Counter(f'{r["cutoff"]["correct"]}->{r["full"]["correct"]}' for r in paired)),
        exact_post_think=len(exact), exact_correct=sum(r["answer_region"]["correct"] for r in exact),
        exact_scorer_disagreements=sum(r["answer_region"]["option"] != r["full"]["answer"] for r in exact),
        unclassified=len(rows)-len(exact), finish_reasons=dict(Counter(r["finish"] for r in rows)),
        cutoff_embedded_letters=sum(r["cutoff"]["flags"]["embedded_letter"] for r in paired))


def compare(left, right):
    if set(left) != set(right):
        raise ValueError("paired request set differs")
    strict = [(left[k], right[k]) for k in left if all(r["answer_region"]["status"] == "exact_post_think_answer"
                                                     for r in (left[k], right[k]))]
    return dict(compared=len(left), full_answer_changes=sum(left[k]["full"]["answer"] != right[k]["full"]["answer"] for k in left),
        exact_pairs=len(strict), exact_answer_changes=sum(a["answer_region"]["option"] != b["answer_region"]["option"] for a,b in strict))


def worker_budget(paths):
    sizes = [p.stat().st_size for p in paths]
    estimated = 64 * 1024**2 + 10 * max(sizes, default=0)
    memory = []
    try:
        memory = [int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                  if line.startswith("MemAvailable:")]
    except (OSError, ValueError):
        pass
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
            maximum = (group / "memory.max").read_text().strip()
            if maximum != "max":
                memory.append(max(0, int(maximum)-int((group / "memory.current").read_text())))
        except (OSError, ValueError):
            pass
    workers = min(available_cpus(), len(paths))
    if memory:
        workers = min(workers, max(1, min(memory)//2//estimated))
    return dict(workers=workers, available_cpus=available_cpus(), estimated_bytes_per_worker=estimated)


def inspect(shared, output):
    paths = sorted(shared.glob("oscar-accuracy-diagnosis-*/completion-controls.json"))
    budget = worker_budget(paths)
    if budget["workers"] > 1:
        with ProcessPoolExecutor(max_workers=budget["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            runs = list(pool.map(inspect_run, paths))
    else:
        runs = [inspect_run(p) for p in paths]
    # A file verified by an early worker must also remain unchanged until all
    # workers finish. Stream independent hashes without loading JSON again.
    all_paths = {p for r in runs for p in r["input_sha256"]}
    try:
        current = completion.hashes(all_paths)
    except OSError:
        current = {}
    for run in runs:
        if any(current.get(p) != h for p,h in run["input_sha256"].items()):
            run.update(status="failed", inputs_unchanged=False, error="saved inputs changed during inspection")
    seen, admitted = {}, []
    for run in runs:
        if run["status"] != "verified":
            continue
        signature = probe.digest({str(Path(p).relative_to(Path(run["report"]).parent)): h
                                  for p, h in run["input_sha256"].items()})
        prior = seen.get(run["run_id"])
        if prior:
            if prior[0] == signature:
                run.update(status="duplicate", duplicate_of=prior[1]["report"])
            else:
                run.update(status="failed", error="conflicting evidence for one run_id")
                prior[1].update(status="failed", error="conflicting evidence for one run_id")
        else:
            seen[run["run_id"]] = (signature, run)
            admitted.append(run)
    admitted = [r for r in admitted if r["status"] == "verified"]
    cohorts = []
    for key in sorted({r["cohort"] for r in admitted}):
        members = [r for r in admitted if r["cohort"] == key]
        rows = [r for member in members for r in member["details"]]
        comparisons = []
        for member in members:
            arms = {arm: {r["request"]: r for r in member["details"] if r["arm"] == arm} for arm in ARMS}
            for a, b in combinations(ARMS, 2):
                comparisons.append(dict(run=member["run"], arms=[a,b], **compare(arms[a], arms[b])))
        cross = []
        for a, b in combinations(members, 2):
            if (a["revision"], a["build"]) != (b["revision"], b["build"]):
                cross.append(dict(runs=[a["run"], b["run"]], **compare(
                    {(r["arm"], r["request"]): r for r in a["details"]},
                    {(r["arm"], r["request"]): r for r in b["details"]})))
        cohorts.append(dict(identity=key, runs=[r["run"] for r in members],
            by_arm={arm: totals([r for r in rows if r["arm"] == arm]) for arm in ARMS},
            by_case={case: dict(gold=next(r["gold"] for r in rows if r["case"] == case),
                **totals([r for r in rows if r["case"] == case])) for case in sorted({r["case"] for r in rows})},
            within_run=comparisons, cross_environment=cross))
    summary = dict(status="completed" if admitted and not any(r["status"] == "failed" for r in runs) else "partial",
        comparison_status="completed" if len(cohorts) == 1 and cohorts[0]["cross_environment"] else "partial",
        scope=SCOPE, parallelism=budget, cohorts=cohorts,
        runs=[{k: r[k] for k in ("run", "status", "original_status", "revision", "build", "devices", "error", "reason",
                               "duplicate_of", "verified_responses", "receipts") if k in r} for r in runs],
        inputs_unchanged=all(r["inputs_unchanged"] for r in runs), report=str(output / "completion-inspection.json"))
    # Include every changed/unclassified case on disk; representative contexts
    # in the single copy-back block avoid a separate details round.
    examples = {}
    for run in admitted:
        for row in run["details"]:
            before = row["cutoff"]
            if before and (before["answer"] != row["full"]["answer"] or row["answer_region"]["status"] != "exact_post_think_answer"):
                key = (row["arm"], row["case"], before["answer"], row["full"]["answer"])
                examples.setdefault(key, dict(run=run["run"], arm=row["arm"], case=row["case"],
                    cutoff_answer=before["answer"], cutoff_word=before["option_word"],
                    cutoff_context=before["option_context"], full_answer=row["full"]["answer"], answer_region=row["answer_region"]))
    summary["examples"] = list(examples.values())[:12]
    summary["example_groups"] = len(examples)
    probe.save(output / "completion-inspection.json", dict(summary=summary, runs=runs, scope=SCOPE))
    if len(json.dumps(summary, ensure_ascii=True)) > 48000:
        raise ValueError("completion inspection exceeds copy budget; full report saved")
    return summary
