"""Run one five-evaluation AISBench round per sink/recent configuration.

Archive #94/#95/#125: live logs, actual exit status and durable evidence.
#51/#52/#127/#128: bounded owned service cleanup and unchanged page checks.
#148: shared candidate preset. User metric: mean of highest 3 of exactly 5.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
from urllib.parse import urlsplit

from .model_config import add_model_arguments, apply_model_options
from .phase import atomic_json, run_phase
from .serving_variants import variant_config
from .sweep_sink_recent import PAPER_PAIRS, ROOT, values
from .target_cli import target_env

# Match the user's working direct AISBench invocation, including --debug.
BENCH_COMMAND = ["ais_bench", "--models", "vllm_api_stream_chat",
                 "--datasets", "longbenchv2_gen", "--debug"]
RUNS = 5
TOP = 3


def score_from_workdir(work):
    """Read only this invocation's primary full-precision evaluator result."""
    matches = list(Path(work).glob("*/results/vllm-api-stream-chat/LongBenchv2.json"))
    if len(matches) != 1:
        raise ValueError(f"expected one LongBenchv2 result in {work}; found {len(matches)}")
    data = json.loads(matches[0].read_text())
    score = data.get("accuracy") if isinstance(data, dict) else None
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError(f"missing/invalid overall accuracy in {matches[0]}")
    return {"score": score, "source": str(matches[0]), "metric": "accuracy"}


def aggregate(runs):
    if len(runs) != RUNS or any(r.get("status") != "passed" for r in runs):
        raise ValueError("a round needs exactly 5 successful evaluations")
    if {r["index"] for r in runs} != set(range(1, RUNS + 1)):
        raise ValueError("round run indices must be unique 1..5")
    for run in runs:
        score = run["score"]
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 100:
            raise ValueError("invalid round score")
    top = sorted(runs, key=lambda r: (-r["score"], r["index"]))[:TOP]
    return {"top3_run_indices": [r["index"] for r in top],
            "top3_scores": [r["score"] for r in top],
            "final_score": math.fsum(r["score"] for r in top) / TOP,
            "all5_mean": math.fsum(r["score"] for r in runs) / RUNS,
            "metric": "LongBenchv2 accuracy: mean of highest 3 of 5 (percent)"}


def write_benchmark_config(directory, base_url, model_name):
    """Bind the evaluator to the service owned by this round, not a saved remote URL.

    Archive #51/#52/#94/#95/#125: results must belong to the owned service;
    use AISBench's documented read_base config composition, never edit its install.
    """
    endpoint = urlsplit(base_url)
    if (endpoint.scheme != "http" or not endpoint.hostname or endpoint.port is None
            or endpoint.username or endpoint.password or endpoint.path not in ("", "/")
            or endpoint.query or endpoint.fragment):
        raise ValueError("owned service requires a plain HTTP host/port URL")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("owned service requires a served model name")
    path = Path(directory) / "aisbench-owned.py"
    path.write_text(
        "# Archive #51/#52/#125: evaluate this round's owned service only.\n"
        "from mmengine.config import read_base\n"
        "with read_base():\n"
        "    from ais_bench.benchmark.configs.models.vllm_api.vllm_api_stream_chat import models\n"
        "    from ais_bench.benchmark.configs.datasets.longbenchv2.longbenchv2_gen import LongBenchv2_datasets as datasets\n"
        "    from ais_bench.benchmark.configs.summarizers.example import summarizer\n"
        "if len(models) != 1 or models[0].get('abbr') != 'vllm-api-stream-chat':\n"
        "    raise ValueError('sweep requires one vllm-api-stream-chat model')\n"
        f"models[0]['host_ip'] = {endpoint.hostname!r}\n"
        f"models[0]['host_port'] = {endpoint.port!r}\n"
        f"models[0]['model'] = {model_name!r}\n"
        "# A full URL, when supported/configured, overrides host_ip/host_port.\n"
        "if 'url' in models[0]:\n"
        "    models[0]['url'] = ''\n"
    )
    return path


def benchmark_env(base_url):
    # Keep explicit proxy settings for other services, but never send this
    # local owned-service connection through a remote HTTP proxy.
    env = dict(os.environ)
    host = urlsplit(base_url).hostname
    excluded = [item.strip() for name in ("NO_PROXY", "no_proxy")
                for item in env.get(name, "").split(",") if item.strip()]
    excluded.append(host)
    env["NO_PROXY"] = env["no_proxy"] = ",".join(dict.fromkeys(excluded))
    return env


def evaluate_round(server, directory, bench_cwd, timeout, record, *, model_name):
    benchmark_config = write_benchmark_config(directory, server.base_url, model_name)
    record["benchmark_endpoint"] = {"base_url": server.base_url, "model": model_name,
                                    "config": str(benchmark_config)}
    print(f"[sweep] AISBench endpoint={server.base_url} model={model_name} config={benchmark_config}", flush=True)
    for index in range(1, RUNS + 1):
        run_dir = directory / f"eval-{index:02d}"
        run_dir.mkdir()  # Fresh directories are mandatory; no reuse of predictions.
        work = run_dir / "aisbench"
        command = ["ais_bench", str(benchmark_config), "--debug", "--work-dir", str(work)]
        server.check_alive()
        print(f"[sweep] {directory.parent.name} evaluation {index}/{RUNS}", flush=True)
        phase = run_phase("aisbench", command, cwd=bench_cwd, log_dir=run_dir,
                          timeout=timeout, env=benchmark_env(server.base_url), grace=30)
        row = {"index": index, "status": "failed", "phase": asdict(phase)}
        record["runs"].append(row)
        atomic_json(directory / "round.json", record)
        if phase.interrupted:
            raise KeyboardInterrupt("AISBench interrupted")
        if phase.returncode or not phase.cleanup_complete:
            raise RuntimeError(f"AISBench run {index} failed rc={phase.returncode}; {phase.log}")
        server.check_alive()
        row.update(score_from_workdir(work), status="passed")
        atomic_json(directory / "round.json", record)
    return aggregate(record["runs"])


def run_config(config, directory, bench_cwd, timeout):
    from .service_probe import managed_server
    from .npu_resources import read_npu_resources, wait_for_release
    directory.mkdir(parents=True)
    effective = directory / "target.json"
    atomic_json(effective, config)
    record = {"sink": config["sink_tokens"], "recent": config["recent_tokens"],
              "status": "running", "runs": [], "directory": str(directory)}
    lifecycle = {}
    before = None
    interrupted = False
    try:
        before = read_npu_resources(config, log_dir=directory / "resources-before")
        with managed_server(config, effective, log_dir=directory / "service",
                            lifecycle=lifecycle, worker_trace=False) as server:
            record.update(evaluate_round(server, directory, bench_cwd, timeout, record,
                                         model_name=config["served_model_name"]))
        if not lifecycle.get("cleanup_complete"):
            raise RuntimeError("service cleanup incomplete")
        record["status"] = "passed"
    except (Exception, KeyboardInterrupt) as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        record.update(status="interrupted" if interrupted else "failed",
                      error=f"{type(error).__name__}: {error}")
        print(f"[sweep] {record['status']}: {record['error']}", flush=True)
    finally:
        record["service"] = lifecycle
        # Failure of cleanup/release invalidates the round and stops the sweep.
        if before is not None:
            try:
                release = wait_for_release(config, before, log_dir=directory / "resources-after",
                                           timeout=120)
                record["release"] = release
                if release["status"] != "passed":
                    record.update(status="failed", error="NPU resources did not release")
            except (Exception, KeyboardInterrupt) as error:
                interrupted = interrupted or isinstance(error, KeyboardInterrupt)
                record.update(status="failed", error=f"resource release: {error}")
        atomic_json(directory / "round.json", record)
    return record, interrupted


def write_summary(output, records, total):
    ranked = sorted((r for r in records if r["status"] == "passed"),
                    key=lambda r: (-r["final_score"], r["sink"] + r["recent"], r["sink"]))
    summary = {"planned_configs": total, "completed_configs": len(ranked),
               "status": "complete" if len(ranked) == total else "partial",
               "ranking": ranked, "rounds": records, "best": ranked[0] if ranked else None,
               "selection_rule": "mean of highest 3 of 5 successful runs per configuration",
               "performance": "not_measured"}
    atomic_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sink", "recent", "status", "top3_mean", "all5_mean", "top3_scores", "round_directory"])
        for row in records:
            writer.writerow([row["sink"], row["recent"], row["status"], row.get("final_score", "") if row["status"] == "passed" else "",
                             row.get("all5_mean", ""), json.dumps(row.get("top3_scores", [])), row["directory"]])
    return summary


def source_identity():
    digest = hashlib.sha256()
    for folder in (ROOT / "tools", ROOT / "oscar_ascend", ROOT / "csrc"):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".cpp", ".h", ".json", ".sh"}:
                digest.update(str(path.relative_to(ROOT)).encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def benchmark_identity():
    executable = shutil.which("ais_bench")
    if executable is None:
        raise ValueError("ais_bench is not installed in the current environment")
    spec = importlib.util.find_spec("ais_bench")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("ais_bench must use the current Python environment")
    files = {}
    for root in spec.submodule_search_locations:
        for path in sorted(Path(root).rglob("*.py")):
            if "configs" not in path.parts:
                continue
            try:
                content = path.read_bytes()
            except OSError as error:
                # 2026-10-21 real machine: benchmark trees can carry dangling
                # symlinks under configs (FileNotFoundError on read). AISBench
                # cannot load such entries either, so they are outside identity.
                print(f"[sweep] ignoring unreadable AISBench config entry {path}: {error}",
                      file=sys.stderr, flush=True)
                continue
            files[str(path.resolve())] = hashlib.sha256(content).hexdigest()
    if not files:
        raise ValueError("cannot identify installed AISBench configs for safe resume")
    return {"executable": executable, "config_sha256": files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/target.json")
    parser.add_argument("--preset", choices=("grid", "paper"), default="grid")
    parser.add_argument("--sink", type=values)
    parser.add_argument("--recent", type=values)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bench-cwd", type=Path, default=Path.cwd(), help="working directory used for your normal AISBench command")
    parser.add_argument("--eval-timeout", type=float, default=86400, help="seconds per AISBench invocation")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip complete configurations; restart an incomplete round with 5 fresh runs")
    parser.add_argument("--stop-on-error", action="store_true", help="stop after a failed configuration even when cleanup succeeded")
    parser.add_argument("--skip-build", action="store_true", help="use already installed current artifacts/rotations")
    add_model_arguments(parser)
    args = parser.parse_args(argv)
    if (args.sink is None) != (args.recent is None):
        parser.error("provide both --sink and --recent")
    if args.resume and args.output is None:
        parser.error("--resume requires --output")
    if not math.isfinite(args.eval_timeout) or args.eval_timeout <= 0:
        parser.error("--eval-timeout must be positive and finite")
    pairs = list(itertools.product(args.sink, args.recent)) if args.sink is not None else (
        list(PAPER_PAIRS) if args.preset == "paper" else sorted(set(PAPER_PAIRS) |
            set(itertools.product((32, 64, 128, 256), (128, 256, 512, 1024)))))
    # Current production default first; no-protection ablation last.
    pairs.sort(key=lambda p: (p != (64, 256), p == (0, 0), p))
    config = variant_config(apply_model_options(json.loads(args.config.read_text()), args,
                                               require_model=not args.plan), "candidate")
    target_env(config, base={})
    bench_cwd = args.bench_cwd.resolve()
    if not bench_cwd.is_dir():
        parser.error("--bench-cwd must be an existing directory")
    manifest = {"config": config, "pairs": pairs, "source_command": BENCH_COMMAND,
                "command": ["ais_bench", "<round>/aisbench-owned.py", "--debug",
                            "--work-dir", "<eval>/aisbench"],
                "endpoint_policy": "owned_service",
                "runs_per_round": RUNS, "top_k": TOP, "bench_cwd": str(bench_cwd),
                "eval_timeout": args.eval_timeout, "source_sha256": source_identity()}
    if args.plan:
        print(json.dumps(manifest, indent=2))
        print(f"[sweep] {len(pairs)} configurations x 5 evaluations = {len(pairs)*RUNS}; no processes started")
        return 0
    manifest["aisbench"] = benchmark_identity()
    output = (args.output or ROOT / "logs" / ("sink-recent-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            if not args.resume or json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest)):
                raise ValueError("existing output or changed resume identity; choose a new --output")
        elif any(p.name != ".lock" for p in output.iterdir()):
            raise ValueError("output is not empty")
        atomic_json(manifest_path, manifest)
        print(f"[sweep] output={output}; AISBench targets each owned service; generation settings preserved", flush=True)
        if not args.skip_build:
            from .deploy import plan
            from .install_serve import BUILD_PHASES
            effective = output / "base-target.json"
            atomic_json(effective, config)
            stages = [(name, cmd) for name, cmd in plan(effective, output / "build") if name in BUILD_PHASES]
            if [name for name, _ in stages] != list(BUILD_PHASES):
                raise RuntimeError("build plan no longer matches install_serve")
            for name, command in stages:
                phase = run_phase(name, command, cwd=ROOT, log_dir=output / "build",
                                  timeout=config["phase_timeout_seconds"], env=target_env(config),
                                  grace=config["shutdown_timeout_seconds"])
                if phase.returncode:
                    return phase.returncode
        records = []
        for sink, recent in pairs:
            pair_dir = output / f"sink-{sink}_recent-{recent}"
            receipt = pair_dir / "result.json"
            if args.resume and receipt.exists():
                prior = json.loads(receipt.read_text())
                if prior["status"] == "passed":
                    if aggregate(prior["runs"])["final_score"] != prior["final_score"]:
                        raise ValueError("resume score receipt is inconsistent")
                    records.append(prior)
                    continue
            attempt = pair_dir / ("round-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
            row, interrupted = run_config(dict(config, sink_tokens=sink, recent_tokens=recent),
                                          attempt, bench_cwd, args.eval_timeout)
            atomic_json(receipt, row)
            records.append(row)
            write_summary(output, records, len(pairs))
            safe = (row.get("service", {}).get("cleanup_complete") is True
                    and row.get("release", {}).get("status") == "passed"
                    and all(r.get("phase", {}).get("cleanup_complete") is True for r in row["runs"]))
            if interrupted or (row["status"] != "passed" and (args.stop_on_error or not safe)):
                print(f"[sweep] stopped; resume with --output {output} --resume", flush=True)
                return 130 if interrupted else 1
            if row["status"] == "passed":
                print(f"[sweep] sink={sink} recent={recent} top3={row['top3_scores']} final={row['final_score']:.6f}", flush=True)
            else:
                print(f"[sweep] failed configuration excluded; cleanup passed, continuing", flush=True)
        summary = write_summary(output, records, len(pairs))
        best = summary["best"]
        if best:
            print(f"[sweep] best completed round: sink={best['sink']} recent={best['recent']} final={best['final_score']:.6f}")
        print(f"[sweep] status={summary['status']}; summary={output / 'summary.csv'}")
    return 0 if summary["status"] == "complete" else 1


def interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
