"""CPU-only analysis of response delivery issues, never answer correctness.

Accept an AISBench accuracy log (one or many rounds), summary file, or
results/<model>/LongBenchv2.json. Locate raw predictions from its run paths.
Uses only the Python standard library; never executes saved configurations.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sys


PRED_KEYS = ("prediction", "pred", "response", "generated_text")
METRICS = (
    "length_terminated", "termination_unknown", "at_output_cap", "above_output_cap",
    "possible_cap_hit_unknown_finish", "request_error", "content_filtered",
    "explicit_api_refusal", "text_refusal_candidate", "refusal_any",
    "missing_prediction", "empty_response", "reasoning_unclosed",
    "reasoning_markers_malformed", "no_explicit_final_choice",
    "multiple_final_choices", "repetition_candidate", "metadata_conflict", "any_issue",
)
ISSUES = set(METRICS) - {"termination_unknown", "at_output_cap", "possible_cap_hit_unknown_finish", "any_issue"}
CHOICE = re.compile(r"(?:the\s+(?:correct\s+)?answer\s+is|(?:final\s+)?answer\s*[:：]|答案(?:是|为|：|:))\s*\(?\*{0,2}((?-i:[ABCD]))(?![A-Za-z0-9_])", re.I)
BARE = re.compile(r"\s*\*{0,2}\(?([ABCD])\)?\*{0,2}[.。]?\s*", re.I)
REFUSAL = re.compile(
    r"(?:^|[.!?\n]\s*)(?:sorry[,!]?\s*|i(?:'m| am) sorry[,!]?\s*)?"
    r"(?:i\s+(?:cannot|can't|won't|am unable to|must decline to)\s+(?:answer|determine|provide|assist|help|comply)|"
    r"(?:there is|i have)\s+(?:not enough|insufficient)\s+(?:information|context)|"
    r"(?:the\s+)?(?:provided\s+)?(?:information|context)\s+is\s+insufficient|"
    r"(?:抱歉[，,]?\s*)?(?:我(?:无法|不能|不便)(?:回答|确定|提供)|无法(?:回答|确定)|信息不足))", re.I)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, protected):
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    digest = sha(raw)
    if str(path) in protected and protected[str(path)] != digest:
        raise ValueError(f"input changed: {path}")
    protected[str(path)] = digest
    return raw


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


def discover_runs(source, raw):
    # A result/summary file has a structural sibling predictions directory.
    for parent in source.parents:
        if parent.name in {"results", "summary"}:
            return {parent.parent.name: [parent.parent]}
    text = raw.decode("utf-8-sig")
    if "longbenchv2" not in text.lower():
        raise ValueError("input does not identify LongBenchv2")
    runs = {}
    for line in text.splitlines():
        summary = re.search(r"write (?:summary|csv|markdown summary) to\s+(.+?)[\r\n]*$", line)
        if summary:
            path = Path(summary[1].strip())
            if path.parent.name == "summary":
                root = path.parent.parent
                runs.setdefault(root.name, []).append(root)
        current = re.search(r"Current exp folder:\s*(.+?)\s*$", line)
        if current:
            root = Path(current[1])
            runs.setdefault(root.name, []).append(root)
    if not runs:
        raise ValueError("no saved run paths found; supply the original accuracy log or a file inside summary/results")
    return runs


def resolve_run(run_id, hints, source, outputs_roots, model):
    candidates = set()
    for hint in hints:
        if hint.is_absolute():
            candidates.add(hint)
        else:
            candidates.update((source.parent / hint, Path.cwd() / hint))
    for root in outputs_roots:
        candidates.update((root / run_id, root / "outputs/default" / run_id))
        if root.name == run_id:
            candidates.add(root)
    files = set()
    for root in candidates:
        prediction_root = root / "predictions"
        if prediction_root.is_dir():
            for p in prediction_root.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".json", ".jsonl"} and "longbenchv2" in p.stem.lower():
                    relative = p.relative_to(prediction_root)
                    if model is None or relative.parts[0] == model:
                        files.add(p.resolve())
    if not files:
        raise ValueError(f"{run_id}: raw LongBenchv2 predictions missing; use --outputs-root for relocated runs")
    if len(files) != 1:
        raise ValueError(f"{run_id}: ambiguous prediction files (use --model or a single evidence root): " + ", ".join(map(str, sorted(files))))
    path = files.pop()
    prediction_root = next(p for p in path.parents if p.name == "predictions")
    return prediction_root.parent, path, path.relative_to(prediction_root).parts[0]


def rows(value, prefix=""):
    if isinstance(value, list):
        for i, row in enumerate(value):
            yield from rows(row, f"{prefix}/{i}")
    elif isinstance(value, dict):
        if any(k in value for k in PRED_KEYS) or "choices" in value or any(k in value for k in ("error", "origin_prompt", "prompt")):
            yield prefix or "0", value
        elif isinstance(value.get("predictions"), list):
            # Parallel prediction arrays are supported without using gold labels.
            for i, pred in enumerate(value["predictions"]):
                yield f"{prefix}/predictions/{i}", {"prediction": pred}
        elif value and all(str(k).isdigit() for k in value):
            for k, row in value.items():
                if not isinstance(row, dict):
                    raise ValueError("indexed prediction record must be an object")
                yield f"{prefix}/{k}", row
        elif set(value) & {"data", "records"}:
            yield from rows(value.get("data", value.get("records")), prefix)
        else:
            raise ValueError("unsupported raw prediction schema")
    else:
        raise ValueError("prediction record must be an object")


def load_rows(path, protected):
    raw = read(path, protected)
    if path.suffix.lower() == ".jsonl":
        # Split bytes on LF only: Unicode line separators can occur inside JSON strings.
        result = []
        for i, line in enumerate(raw.split(b"\n"), 1):
            if line.strip():
                try:
                    result.extend(rows(parse_json(line), str(i)))
                except ValueError as exc:
                    raise ValueError(f"{path}: record {i}: {exc}") from exc
    else:
        result = list(rows(parse_json(raw)))
    if not result:
        raise ValueError(f"empty prediction file: {path}")
    return result


def saved_cap(root, protected):
    values = set()
    sources = []
    for path in sorted((root / "configs").glob("*.py")):
        raw = read(path, protected)
        tree = ast.parse(raw.decode("utf-8"))
        for node in ast.walk(tree):
            pairs = []
            if isinstance(node, ast.keyword):
                pairs = [(node.arg, node.value)]
            elif isinstance(node, ast.Dict):
                pairs = [(k.value, v) for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)]
            elif isinstance(node, ast.Assign):
                pairs = [(t.id, node.value) for t in node.targets if isinstance(t, ast.Name)]
            for key, value in pairs:
                if key in {"max_out_len", "max_tokens", "max_new_tokens"} and isinstance(value, ast.Constant) and type(value.value) is int and value.value > 0:
                    values.add(value.value)
                    sources.append(dict(path=str(path), key=key, value=value.value))
    return (next(iter(values)) if len(values) == 1 else None), sources


def unwrap(row):
    value = next((row[k] for k in PRED_KEYS if k in row), row if "choices" in row else None)
    holders = [row]
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("multiple prediction candidates are unsupported")
        value = value[0]
    if isinstance(value, dict):
        holders.append(value)
        if "choices" in value:
            if not isinstance(value["choices"], list) or len(value["choices"]) != 1:
                raise ValueError("expected exactly one saved API choice")
            value = value["choices"][0]
            holders.append(value)
        if isinstance(value, dict) and isinstance(value.get("message"), dict):
            value = value["message"]
            holders.append(value)
        if isinstance(value, dict):
            value = next((value[k] for k in ("content", "text", "generated_text") if isinstance(value.get(k), str)), None)
    return value if isinstance(value, str) else None, holders


def classify(row, cap=None):
    text, holders = unwrap(row)
    finishes, tokens, limits = set(), set(), set()
    api_refusal = error = False
    for h in holders:
        if not isinstance(h, dict):
            continue
        f = h.get("finish_reason")
        if isinstance(f, str) and f and f.lower() not in {"unknown", "none"}:
            finishes.add(f.lower())
        usage = h.get("usage") if isinstance(h.get("usage"), dict) else {}
        for k in ("completion_tokens", "output_tokens"):
            for v in (h.get(k), usage.get(k)):
                if type(v) is int and v >= 0:
                    tokens.add(v)
        for k in ("max_tokens", "max_out_len", "max_new_tokens"):
            v = h.get(k)
            if type(v) is int and v > 0:
                limits.add(v)
        api_refusal |= bool(h.get("refusal"))
        status = h.get("status_code")
        error |= bool(h.get("error")) or h.get("success") is False or (type(status) is int and status >= 400)
    conflict = any(len(v) > 1 for v in (finishes, tokens, limits))
    finish = next(iter(finishes)) if len(finishes) == 1 else None
    count = next(iter(tokens)) if len(tokens) == 1 else None
    limit = next(iter(limits)) if len(limits) == 1 else cap if not limits else None
    flags = {name: False for name in METRICS}
    flags.update(length_terminated=finish in {"length", "max_tokens", "max_output_tokens"},
        termination_unknown=finish not in {"length", "max_tokens", "max_output_tokens", "stop", "eos", "end_turn", "content_filter"},
        at_output_cap=count is not None and limit is not None and count == limit,
        above_output_cap=count is not None and limit is not None and count > limit,
        explicit_api_refusal=api_refusal, request_error=error,
        content_filtered=finish == "content_filter", missing_prediction=text is None,
        metadata_conflict=conflict)
    flags["possible_cap_hit_unknown_finish"] = flags["termination_unknown"] and flags["at_output_cap"]
    region = text or ""
    starts, ends = region.count("<think>"), region.count("</think>")
    malformed = starts > 1 or ends > 1 or (starts == ends == 1 and region.find("<think>") > region.find("</think>"))
    flags["reasoning_markers_malformed"] = bool(malformed)
    flags["reasoning_unclosed"] = starts > ends
    if ends == 1 and not malformed:
        region = region.split("</think>", 1)[1]
    elif starts or malformed:
        region = ""  # Never classify words inside unfinished reasoning as final choices/refusal.
    flags["empty_response"] = text is not None and not text.strip()
    letters = set(m.group(1).upper() for m in CHOICE.finditer(region))
    bare = BARE.fullmatch(region)
    if bare:
        letters.add(bare.group(1).upper())
    flags["no_explicit_final_choice"] = not letters
    flags["multiple_final_choices"] = len(letters) > 1
    refusal_match = REFUSAL.search(region) if not letters else None
    flags["text_refusal_candidate"] = bool(refusal_match)
    flags["refusal_any"] = api_refusal or flags["text_refusal_candidate"]
    lines = [line.strip() for line in region.splitlines() if len(line.strip()) >= 20]
    flags["repetition_candidate"] = bool(lines and max(Counter(lines).values()) >= 4)
    flags["any_issue"] = any(flags[k] for k in ISSUES)
    return dict(flags=flags, finish_reason=finish, completion_tokens=count, output_cap=limit,
        final_choice_syntax_count=len(letters), response_sha256=sha((text or "").encode()),
        refusal_text_evidence=refusal_match.group(0) if refusal_match else None,
        tail=(text or "")[-160:])


def analyze_round(run_id, hints, source, roots, model, cap_override):
    protected = {}
    try:
        root, path, model_name = resolve_run(run_id, hints, source, roots, model)
        saved, cap_sources = saved_cap(root, protected)
        cap = cap_override if cap_override is not None else saved
        details = [dict(record=key, **classify(row, cap)) for key, row in load_rows(path, protected)]
        counts = {k: sum(d["flags"][k] for d in details) for k in METRICS}
        n = len(details)
        return dict(run=run_id, status="completed", model=model_name, predictions=str(path), n=n,
            cap=cap, cap_source="command_line_reference" if cap_override else "saved_literals" if saved else "unknown_or_ambiguous",
            cap_literals=cap_sources, counts=counts, rates_pct={k: 100*v/n for k, v in counts.items()},
            finish_reason_coverage=sum(d["finish_reason"] is not None for d in details),
            token_count_coverage=sum(d["completion_tokens"] is not None for d in details),
            cap_coverage=sum(d["output_cap"] is not None for d in details),
            details=details, input_sha256=protected)
    except (OSError, ValueError, SyntaxError, TypeError) as exc:
        return dict(run=run_id, status="unavailable", error=str(exc), input_sha256=protected)


def aggregate(rounds):
    good = [r for r in rounds if r["status"] == "completed"]
    if not good:
        return None
    models = {r["model"] for r in good}
    if len(models) > 1:
        raise ValueError("multiple model labels across rounds; select one with --model")
    n = sum(r["n"] for r in good)
    total = {k: sum(r["counts"][k] for r in good) for k in METRICS}
    return dict(rounds_included=len(good), rounds_excluded=len(rounds)-len(good), responses=n,
        total_counts=total, pooled_rates_pct={k: 100*v/n for k, v in total.items()},
        mean_count_per_round={k: v/len(good) for k, v in total.items()},
        mean_rate_per_round_pct={k: sum(r["rates_pct"][k] for r in good)/len(good) for k in METRICS},
        mean_responses_per_round=n/len(good), unequal_round_sizes=len({r["n"] for r in good}) > 1,
        observed_output_caps=sorted({d["output_cap"] for r in good for d in r["details"] if d["output_cap"] is not None}),
        scope="available rounds only; pooled rates weight responses, mean rates weight rounds equally")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accuracy_file", type=Path, help="accuracy log containing round paths, summary file, or AISBench result JSON")
    parser.add_argument("--outputs-root", type=Path, action="append", default=[], help="optional relocated outputs/default parent (repeatable)")
    parser.add_argument("--model", help="prediction model directory when a run contains multiple models")
    parser.add_argument("--max-out-len", type=int, help="optional reference cap when archived config lacks it; recorded request cap takes precedence")
    parser.add_argument("--output", type=Path, help="JSON output, default beside input as <stem>-prediction-issues.json")
    parser.add_argument("--workers", type=int, default=min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.workers < 1 or args.workers > 32 or (args.max_out_len is not None and args.max_out_len < 1):
        parser.error("workers must be 1..32 and max-out-len must be positive")
    protected = {}
    try:
        source = args.accuracy_file.resolve(strict=True)
        raw = read(source, protected)
        runs = discover_runs(source, raw)
        roots = [p.resolve(strict=True) for p in args.outputs_root]
        with ThreadPoolExecutor(max_workers=min(args.workers, len(runs))) as pool:
            futures = [pool.submit(analyze_round, run, hints, source, roots, args.model, args.max_out_len) for run, hints in runs.items()]
            results = [f.result() for f in futures]
        for result in results:
            for path, digest in result["input_sha256"].items():
                if path in protected and protected[path] != digest:
                    raise ValueError(f"input changed across rounds: {path}")
                protected[path] = digest
        averages = aggregate(results)
        for path, digest in protected.items():
            if sha(Path(path).read_bytes()) != digest:
                raise ValueError(f"input changed during analysis: {path}")
        output = (args.output or source.with_name(source.stem + "-prediction-issues.json")).resolve()
        if str(output) in protected:
            raise ValueError("output must not overwrite an input")
        report = dict(schema_version=1, status="completed" if all(r["status"] == "completed" for r in results) else "partial",
            source=str(source), resources="CPU-only; one arbitrary container", rounds=results, aggregate=averages,
            input_sha256=protected, inputs_unchanged=True, rules=dict(
                correctness="not inspected; no wrong-answer category, no filtering by gold/score",
                truncation="length termination is confirmed; count at cap alone and missing think markers are not proof; unknown remains unknown",
                refusals="explicit API refusal or conservative text candidate outside explicit reasoning, without a clear answer; text candidates require review",
                issues="flags overlap; any_issue is their union; missing metadata is reported separately",
                answer_syntax="heuristic explicit answer statements/bare letters only; no semantic or accuracy judgment"))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("CPU-only | one container | answer correctness excluded")
        print("ROUND                       N  LENGTH  UNKNOWN  REFUSAL*  ERROR  EMPTY  NO_CHOICE*  ANY*")
        for r in results[:100]:
            if r["status"] != "completed":
                print(f"{r['run']}: UNAVAILABLE: {r['error'][:500]}")
                continue
            c = r["counts"]
            print(f"{r['run']:24} {r['n']:5} {c['length_terminated']:7} {c['termination_unknown']:8} {c['refusal_any']:9} {c['request_error']:6} {c['empty_response']:6} {c['no_explicit_final_choice']:11} {c['any_issue']:6}")
        if len(results) > 100:
            print(f"{len(results)-100} additional round rows are in the JSON report; all are included in aggregation.")
        if averages:
            print("AVERAGES / TOTALS (available rounds only)")
            print("ISSUE                              MEAN_COUNT  MEAN_RATE%  TOTAL  POOLED_RATE%")
            for k in METRICS:
                print(f"{k:35} {averages['mean_count_per_round'][k]:10.2f} {averages['mean_rate_per_round_pct'][k]:10.2f} {averages['total_counts'][k]:6} {averages['pooled_rates_pct'][k]:12.2f}")
        print("* Text/format heuristics need review; flags overlap. LENGTH is confirmed stops, UNKNOWN is not zero truncation.")
        print("PREDICTION_ISSUES_DONE " + json.dumps(dict(status=report["status"], planned_rounds=len(results), analyzed_rounds=sum(r["status"] == "completed" for r in results), report=str(output))))
        return 0 if report["status"] == "completed" else 2
    except (OSError, ValueError, SyntaxError, TypeError) as exc:
        print(f"PREDICTION_ISSUES_ERROR {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
