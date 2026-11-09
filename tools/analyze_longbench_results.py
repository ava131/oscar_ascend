#!/usr/bin/env python3
"""Stream an AISBench console log into per-round and aggregate accuracy CSVs."""

import argparse
import ast
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import statistics
import sys


LINE_LIMIT = 256 * 1024
MARKERS = (b"Current exp folder:", b"/LongBenchv2:", b"write summary to",
           b"Start warmup,", b"Warmup finished", b"Debug mode, run with concurrency:",
           b"Api infer task time elapsed:")
ANSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
TASK = re.compile(r"\bTask\s+([^\s]+)/LongBenchv2:\s*(\{.*\})\s*$")
TIMESTAMP = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d[,.]\d+)\]")
TIME_FIELDS = ("started_at", "finished_at", "round_elapsed_seconds", "warmup_started_at",
               "warmup_finished_at", "warmup_seconds", "testing_started_at",
               "testing_finished_at", "testing_seconds", "api_infer_reported_seconds")


def timestamp(line):
    match = TIMESTAMP.search(line)
    return datetime.fromisoformat(match[1].replace(",", ".")).isoformat(sep=" ") if match else ""


def relevant_lines(stream):
    """Bound memory even for multi-GB single-line prediction/debug records."""
    number = 0
    while True:
        line = stream.readline(LINE_LIMIT + 1)
        if not line:
            return
        number += 1
        if len(line) > LINE_LIMIT:
            relevant = any(marker in line for marker in MARKERS)
            tail = line[-64:]
            while not line.endswith(b"\n"):
                line = stream.readline(LINE_LIMIT + 1)
                if not line:
                    break
                relevant |= any(marker in tail + line for marker in MARKERS)
                tail = line[-64:]
            if relevant:
                raise ValueError(f"line {number}: result metadata exceeds 256 KiB")
            continue
        if any(marker in line for marker in MARKERS):
            yield number, ANSI.sub(b"", line).decode("utf-8", errors="strict").strip()


def parse_log(path, warn):
    rounds = []
    current = None
    seen = set()

    def finish():
        if current is None:
            return
        if not current["scores"]:
            warn(f"line {current['line']}: no full-precision LongBenchv2 score; "
                 f"excluded {current['output_dir']}")
            return
        identity = current["output_dir"]
        if identity in seen:
            raise ValueError(f"repeated output directory: {identity}; supply one log per cohort")
        seen.add(identity)
        for prefix, start, end in (("round_elapsed", "started_at", "finished_at"),
                                   ("warmup", "warmup_started_at", "warmup_finished_at"),
                                   ("testing", "testing_started_at", "testing_finished_at")):
            if current[start] and current[end]:
                seconds = (datetime.fromisoformat(current[end]) -
                           datetime.fromisoformat(current[start])).total_seconds()
                if seconds < 0:
                    raise ValueError(f"negative {prefix} duration: {identity}")
                current[f"{prefix}_seconds"] = seconds
        rounds.append(current)

    with path.open("rb", buffering=1024 * 1024) as stream:
        for number, line in relevant_lines(stream):
            if "Current exp folder:" in line:
                finish()
                folder = line.split("Current exp folder:", 1)[1].strip()
                if not folder:
                    raise ValueError(f"line {number}: empty output directory")
                current = dict(output_dir=folder, line=number, scores={}, model="",
                               **dict.fromkeys(TIME_FIELDS, None))
                current["started_at"] = timestamp(line)
            elif "/LongBenchv2:" in line:
                match = TASK.search(line)
                if not match or current is None:
                    raise ValueError(f"line {number}: malformed score or missing Current exp folder")
                try:
                    raw = ast.literal_eval(match[2])
                except (ValueError, SyntaxError) as exc:
                    raise ValueError(f"line {number}: invalid score dictionary") from exc
                if not isinstance(raw, dict):
                    raise ValueError(f"line {number}: expected score dictionary")
                scores = {k: v for k, v in raw.items()
                          if isinstance(k, str) and (k == "accuracy" or k.startswith("accuracy_"))}
                if "accuracy" not in scores or any(
                    type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 100
                    for v in scores.values()
                ):
                    raise ValueError(f"line {number}: accuracy must be finite percentages in [0, 100]")
                if current["scores"] and (current["scores"] != scores or current["model"] != match[1]):
                    raise ValueError(f"line {number}: conflicting scores/models in one round")
                current.update(scores=scores, model=match[1])
            elif "write summary to" in line and current is not None:
                summary = Path(line.split("write summary to", 1)[1].strip())
                if summary.parent.name == "summary":
                    folder = summary.parent.parent
                    declared = Path(current["output_dir"])
                    if folder != declared and not (not declared.is_absolute() and
                            folder.as_posix().endswith("/" + declared.as_posix())):
                        raise ValueError(f"line {number}: summary/output directory mismatch")
                    current["output_dir"] = str(folder)
                current["finished_at"] = timestamp(line)
            elif current is not None:
                for marker, field in (("Start warmup,", "warmup_started_at"),
                                      ("Warmup finished", "warmup_finished_at"),
                                      ("Debug mode, run with concurrency:", "testing_started_at"),
                                      ("Api infer task time elapsed:", "testing_finished_at")):
                    if marker in line:
                        if current[field] is not None:
                            raise ValueError(f"line {number}: multiple {field} events in one round")
                        current[field] = timestamp(line)
                if "Api infer task time elapsed:" in line:
                    elapsed = re.search(r"Api infer task time elapsed:\s*([0-9]+(?:\.[0-9]+)?)s\b", line)
                    if not elapsed:
                        raise ValueError(f"line {number}: invalid API inference duration")
                    current["api_infer_reported_seconds"] = float(elapsed[1])
    finish()
    if not rounds:
        raise ValueError("no full-precision LongBenchv2 rounds found")
    metrics = set(rounds[0]["scores"])
    if any(set(r["scores"]) != metrics or r["model"] != rounds[0]["model"] for r in rounds):
        raise ValueError("rounds have different accuracy metrics/models; analyze separate logs")
    return rounds


def summarize(rounds):
    order = sorted(range(len(rounds)), key=lambda i: (rounds[i]["scores"]["accuracy"], i))
    trimmed = order[1:-1]
    trim_count = len(rounds) // 10
    trimmed_10pct = order[trim_count:len(order) - trim_count]
    rows = []
    for metric in sorted(rounds[0]["scores"], key=lambda k: (k != "accuracy", k)):
        values = [r["scores"][metric] for r in rounds]
        rows.append(dict(metric=metric, round_count=len(values), mean_acc=statistics.fmean(values),
                         mean_acc_without_highest_lowest=(statistics.fmean(
                             rounds[i]["scores"][metric] for i in trimmed) if trimmed else None),
                         mean_acc_without_lowest_highest_10pct=statistics.fmean(
                             rounds[i]["scores"][metric] for i in trimmed_10pct),
                         trim_10pct_count_per_tail=trim_count,
                         median_acc=statistics.median(values)))
        for label, indices in (("bottom", order[:trim_count]),
                               ("top", order[len(order) - trim_count:])):
            rows[-1][f"{label}_10pct_mean_acc"] = (
                statistics.fmean(values[i] for i in indices) if indices else None)
            rows[-1][f"{label}_10pct_scores"] = json.dumps([values[i] for i in indices])
    return rows, order


def display(value):
    return "N/A" if value is None else f"{value:.6f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="AISBench console log for one comparable cohort")
    parser.add_argument("--output-dir", type=Path, help="CSV destination (default: beside input log)")
    args = parser.parse_args(argv)
    try:
        rounds = parse_log(args.log, lambda message: print(f"WARNING: {message}", file=sys.stderr))
        stats, order = summarize(rounds)
        metrics = [s["metric"] for s in stats]
        destination = args.output_dir if args.output_dir is not None else args.log.parent
        destination.mkdir(parents=True, exist_ok=True)
        round_csv = destination / f"{args.log.stem}-rounds.csv"
        overall_csv = destination / f"{args.log.stem}-analysis.csv"
        if args.log.resolve() in {round_csv.resolve(), overall_csv.resolve()}:
            raise ValueError("CSV destination would overwrite input log")
        extrema = {}
        for label, index in (("highest", order[-1]), ("lowest", order[0])):
            value = rounds[index]["scores"]["accuracy"]
            extrema[label] = [i for i, r in enumerate(rounds) if r["scores"]["accuracy"] == value]
        with round_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["round", "model", *metrics, "output_dir", "source_line", *TIME_FIELDS])
            writer.writeheader()
            for i, row in enumerate(rounds, 1):
                writer.writerow(dict(round=i, model=row["model"], **row["scores"],
                                     output_dir=row["output_dir"], source_line=row["line"],
                                     **{k: row[k] for k in TIME_FIELDS}))
        extra = {}
        for label, indices in extrema.items():
            extra[f"{label}_accuracy"] = rounds[indices[0]]["scores"]["accuracy"]
            extra[f"{label}_rounds"] = json.dumps([i + 1 for i in indices])
            extra[f"{label}_output_dirs"] = json.dumps([rounds[i]["output_dir"] for i in indices], ensure_ascii=False)
        extra["trimmed_out_rounds"] = json.dumps([order[0] + 1, order[-1] + 1]) if len(rounds) > 2 else "[]"
        trim_count = len(rounds) // 10
        extra["trimmed_10pct_out_rounds"] = json.dumps(
            [i + 1 for i in order[:trim_count] + order[len(order) - trim_count:]])
        tails = {"bottom": order[:trim_count], "top": order[len(order) - trim_count:]}
        for label, indices in tails.items():
            extra[f"{label}_10pct_rounds"] = json.dumps([i + 1 for i in indices])
            extra[f"{label}_10pct_output_dirs"] = json.dumps(
                [rounds[i]["output_dir"] for i in indices], ensure_ascii=False)
        with overall_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*stats[0], *extra])
            writer.writeheader()
            writer.writerows(dict(row, **extra) for row in stats)
        print("Accuracy scores are percentages; full precision is retained in CSVs.")
        for i, row in enumerate(rounds, 1):
            scores = "  ".join(f"{k}={display(row['scores'][k])}" for k in metrics)
            print(f"Round {i}: {scores}  output_dir={row['output_dir']}")
            print(f"  executed={row['started_at'] or 'N/A'} -> {row['finished_at'] or 'N/A'}  "
                  f"round_elapsed_seconds={display(row['round_elapsed_seconds'])}  "
                  f"warmup_seconds={display(row['warmup_seconds'])}  "
                  f"testing_seconds={display(row['testing_seconds'])}  "
                  f"api_infer_reported_seconds={display(row['api_infer_reported_seconds'])}")
        for label, indices in extrema.items():
            for i in indices:
                print(f"{label.title()} round {i + 1}: accuracy={display(rounds[i]['scores']['accuracy'])}  "
                      f"output_dir={rounds[i]['output_dir']}")
        print(f"Round count: {len(rounds)}")
        print("Trimmed mean excludes one lowest and one highest overall-accuracy round "
              "(ties: first lowest, last highest); fewer than 3 rounds: N/A.")
        print(f"10% trimmed mean excludes {trim_count} rounds per tail "
              "(floor(round_count / 10)), ranked by overall accuracy; "
              "fewer than 10 rounds: same as mean.")
        for label, indices in tails.items():
            print(f"{label.title()} 10%: {len(indices)} rounds" +
                  (" (N/A: fewer than 10 rounds)" if not indices else ""))
            for i in indices:
                scores = "  ".join(f"{k}={display(rounds[i]['scores'][k])}" for k in metrics)
                print(f"  Round {i + 1}: {scores}  output_dir={rounds[i]['output_dir']}")
        for row in stats:
            print(f"{row['metric']}: mean={display(row['mean_acc'])}  "
                  f"mean_without_highest_lowest={display(row['mean_acc_without_highest_lowest'])}  "
                  f"mean_without_lowest_highest_10pct={display(row['mean_acc_without_lowest_highest_10pct'])}  "
                  f"bottom_10pct_mean={display(row['bottom_10pct_mean_acc'])}  "
                  f"top_10pct_mean={display(row['top_10pct_mean_acc'])}  "
                  f"median={display(row['median_acc'])}")
        print(f"Per-round CSV: {round_csv}\nOverall analysis CSV: {overall_csv}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
