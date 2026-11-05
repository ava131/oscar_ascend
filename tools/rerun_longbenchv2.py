"""Archive #180: ten full AISBench runs against an already-running service.

Uses the user's original client command/configuration, adding only an isolated
output directory. Original AISBench scores stay intact. A separate frozen
final-answer scorer reads each run's raw predictions, with all 127 denominators.
No server startup, PT changes, or automatic side labels. Explicit output-budget
and thinking overrides create an isolated new evaluation protocol.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
from urllib.parse import urlsplit

from tools import collect_benchmark_regression as collector
from tools import accuracy_saved_benchmark as historical
from tools import accuracy_question_controls as questions
from tools import final_answer_scoring as final
from tools.phase import atomic_json, run_phase
from tools.cpu_parallelism import available_cpus

ROOT = Path(__file__).resolve().parents[1]
CLIENT_ARGS = ["--models", "vllm_api_stream_chat", "--datasets", "longbenchv2_gen", "--debug"]
METRICS = ("accuracy", "accuracy_easy", "accuracy_hard", "accuracy_short")
RUNS = 10


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def canonical(value):
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [canonical(v) for v in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    if callable(value) and hasattr(value, "__module__"):
        return value.__module__ + "." + value.__qualname__
    raise ValueError("unsupported configuration object: " + type(value).__name__)


def metrics(details, score):
    groups = {"accuracy": details,
              "accuracy_easy": [r for r in details if r["difficulty"] == "easy"],
              "accuracy_hard": [r for r in details if r["difficulty"] == "hard"],
              "accuracy_short": [r for r in details if r["length"] == "short"]}
    if any(not rows for rows in groups.values()):
        raise ValueError("required accuracy/easy/hard/short cohort is empty")
    return {key: 100 * sum(r[score]["correct"] for r in rows) / len(rows)
            for key, rows in groups.items()}


def metadata_from_dataset(dataset, samples, expected):
    """Bind difficulty/length to exact historical prompts, never guessed lengths."""
    if len(samples) != 127:
        raise ValueError(f"expected all 127 questions; client dataset contains {len(samples)}")
    rounds = dataset["infer_cfg"]["prompt_template"]["template"]["round"]
    if not isinstance(rounds, list) or len(rounds) != 1 or set(rounds[0]) != {"role", "prompt"}:
        raise ValueError("unsupported prompt template; no input adaptation attempted")
    metadata = {}
    for sample in samples:
        prompt = [dict(role=rounds[0]["role"], prompt=rounds[0]["prompt"].format(**sample))]
        key = collector.digest(prompt)
        gold = sample["answer"]
        if key in metadata or key not in expected or expected[key]["gold"] != gold:
            raise ValueError("client question/gold differs from the historical 127-question set")
        if sample["difficulty"] not in ("easy", "hard") or sample["length"] not in ("short", "medium", "long"):
            raise ValueError("unsupported dataset difficulty/length metadata")
        metadata[key] = dict(gold=gold, difficulty=sample["difficulty"], length=sample["length"])
    if set(metadata) != set(expected):
        raise ValueError("client does not cover exactly the historical question set")
    metrics([dict(**r, check={"correct": 0}) for r in metadata.values()], "check")
    return metadata


def prepare(model_config, shared, max_out_len=1024, disable_thinking=False, output=None, service_port=None):
    """CPU preflight using the actual installed client's config/dataset loader."""
    model_config = model_config.resolve(strict=True)
    if model_config.parts[-5:] != ("benchmark", "configs", "models", "vllm_api", "vllm_api_stream_chat.py"):
        raise ValueError("--model-config must identify the supplied vllm_api_stream_chat.py")
    client_root = model_config.parents[5]
    package_root = model_config.parents[3]
    command = shutil.which("ais_bench")
    if not command:
        raise ValueError("ais_bench is not on PATH; use the benchmark client's normal environment")
    os.chdir(client_root)
    # Ask the actual executable which files it resolves before loading them in
    # this helper's interpreter. --search performs no inference.
    search = subprocess.run([command, "--models", "vllm_api_stream_chat", "--datasets", "longbenchv2_gen", "--search"],
        cwd=client_root, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    if search.returncode or str(model_config) not in search.stdout + search.stderr:
        raise ValueError("actual ais_bench executable did not resolve the supplied model config; "
                         + (search.stdout + search.stderr)[-2000:])
    sys.path.insert(0, str(client_root))
    from mmengine.config import Config
    from ais_bench.benchmark.cli.argument_parser import ArgumentParser
    from ais_bench.benchmark.cli.config_manager import ConfigManager
    from ais_bench.benchmark.utils.config import build_dataset_from_cfg
    from ais_bench.benchmark.datasets.utils.datasets import get_data_path
    argv = sys.argv
    try:
        sys.argv = [command, *CLIENT_ARGS]
        parsed = ArgumentParser().parse_args()
        cfg = ConfigManager(parsed)._get_config_from_arg()
    finally:
        sys.argv = argv
    if len(cfg.models) != 1 or len(cfg.datasets) != 1:
        raise ValueError("expected one model and one LongBenchv2 dataset")
    model, dataset = cfg.models[0], cfg.datasets[0]
    explicit = Config.fromfile(str(model_config)).models
    if canonical(cfg.models) != canonical(explicit):
        raise ValueError("AISBench resolved a different model config from --model-config")
    if model.get("max_out_len") != 1024:
        raise ValueError("max_out_len must remain 1024 on both sides; config not modified")
    kwargs = model.get("generation_kwargs", {})
    for name in ("max_tokens", "max_completion_tokens", "max_new_tokens"):
        if name in kwargs and kwargs[name] != 1024:
            raise ValueError("conflicting client generation limit: " + name)
    if kwargs.get("num_return_sequences", 1) != 1 or dataset.get("abbr") != "LongBenchv2":
        raise ValueError("requires one response per LongBenchv2 question")
    retained = questions.historical(shared)
    samples = list(build_dataset_from_cfg(copy.deepcopy(dataset)).test)
    metadata = metadata_from_dataset(dataset, samples, retained["cases"])
    # Verify the same original parser implementation before interpreting its
    # results. Config/source execution here is the live trusted client loader,
    # not execution of archived configs or predictions.
    _, model_specs = historical.config_contract(model_config.read_text())
    if len(model_specs) != 1:
        raise ValueError("ambiguous client model postprocessor")
    post = dataset["eval_cfg"]["pred_postprocessor"]
    name = post["type"] if isinstance(post["type"], str) else post["type"].__name__
    profile = historical.scorer_profile(package_root,
        (name, post.get("options"), post.get("cushion", True)), next(iter(model_specs)))
    if {k: profile[k] for k in questions.PROFILE_FIELDS} != retained["profile"]:
        raise ValueError("client original scorer differs from the verified historical profile")
    data_file = Path(get_data_path(dataset["path"])).resolve(strict=True)
    protected = set((package_root / "configs").rglob("*.py"))
    protected.update((model_config, data_file, Path(command), Path(final.__file__),
                      Path(__file__), Path(historical.__file__), Path(collector.__file__)))
    protected.update(Path(p) for p in profile["source_sha256"])
    with ThreadPoolExecutor(max_workers=min(8, available_cpus())) as pool:
        hashes = dict(zip(map(str, sorted(protected)), pool.map(sha, sorted(protected))))
    endpoint = {k: model.get(k) for k in ("host_ip", "host_port", "model")}
    if model.get("url"):
        url = urlsplit(model["url"])
        endpoint["url_without_credentials_or_query"] = dict(scheme=url.scheme, host=url.hostname,
                                                             port=url.port, path=url.path)
    effective_config = None
    if max_out_len != 1024 or disable_thinking:
        if output is None or max_out_len < 1:
            raise ValueError("positive output limit and isolated output directory required")
        from tools.service_client_wire import mode_config
        from ais_bench.benchmark.registry import ICL_RETRIEVERS
        loaded = build_dataset_from_cfg(copy.deepcopy(dataset))
        retriever_cfg = copy.deepcopy(dataset["infer_cfg"]["retriever"])
        retriever_cfg.update(dataset=loaded, prompt_template=dataset["infer_cfg"].get("prompt_template"),
                             ice_template=dataset["infer_cfg"].get("ice_template"))
        reader = ICL_RETRIEVERS.build(retriever_cfg).dataset_reader
        limits = reader.get_max_out_len()
        if limits is not None and any(v and v != max_out_len for v in limits):
            raise ValueError("dataset output budgets conflict with requested limit")
        baseline_config = output / "source-client.py"
        cfg.dump(str(baseline_config))
        cfg = Config.fromfile(str(baseline_config), format_python_code=False)
        model = cfg.models[0]
        modified = mode_config(model, "disabled" if disable_thinking else "as_configured")
        modified["max_out_len"] = max_out_len
        if service_port is not None:
            modified.update(host_ip="127.0.0.1", host_port=service_port, url="", enable_ssl=False)
            endpoint = {k: modified.get(k) for k in ("host_ip", "host_port", "model")}
        for container in (modified.setdefault("generation_kwargs", {}), modified["generation_kwargs"].get("extra_body", {})):
            for key in ("max_tokens", "max_completion_tokens", "max_new_tokens"):
                if key in container:
                    container[key] = max_out_len
        cfg.models = [modified]
        effective_config = str(output / "effective-client.py")
        cfg.dump(effective_config)
        reloaded = Config.fromfile(effective_config, format_python_code=False)
        if canonical(reloaded.models) != canonical(cfg.models):
            raise ValueError("effective configuration round-trip changed model settings")
        hashes[effective_config] = sha(effective_config)
    return dict(client_root=str(client_root), command=command, model_config=str(model_config), endpoint=endpoint,
        max_out_len=max_out_len, disable_thinking=disable_thinking, effective_config=effective_config, requests_per_run=127, runs=RUNS, profile=profile, metadata=metadata,
        protected_sha256=hashes, policy=final.POLICY,
        client_config_sha256=collector.digest(canonical(dict(models=cfg.models, datasets=cfg.datasets))),
        question_set_sha256=collector.digest(metadata),
        request_settings={k: canonical(v) for k, v in model.items() if k in collector.SETTINGS or k == "batch_size"},
        generation_settings={k: canonical(v) for k, v in kwargs.items() if k in collector.SETTINGS},
        service_identity="not established by client config; no old/new label inferred",
        scope="existing service, unchanged client request settings; original and strict scores separate")


def verify_inputs(plan):
    with ThreadPoolExecutor(max_workers=min(8, available_cpus())) as pool:
        paths = list(plan["protected_sha256"])
        actual = list(pool.map(sha, paths))
    if any(value != plan["protected_sha256"][path] for path, value in zip(paths, actual)):
        raise ValueError("client config/dataset/scorer source changed; stopping before further requests")


def score_run(directory, plan):
    # Check the actual CLI's archived config as well as the preflight loader.
    config_files = [p for p in directory.rglob("*.py") if "configs" in p.relative_to(directory).parts]
    limits = [r["value"] for p in config_files for r in collector.python_settings(p.read_text())
              if r["key"] == "max_out_len" and r.get("literal")]
    if not limits or any(limit != plan.get("max_out_len", 1024) for limit in limits):
        raise ValueError("saved AISBench config does not confirm requested max_out_len")
    candidates = sorted(p for p in directory.rglob("*") if p.is_file() and
                        "predictions" in p.relative_to(directory).parts and p.suffix in (".json", ".jsonl"))
    if len(candidates) != 1:
        raise ValueError(f"expected one raw prediction file, found {len(candidates)}")
    path = candidates[0]
    before = sha(path)
    raw = path.read_bytes()
    payload = ([json.loads(line) for line in raw.splitlines() if line.strip()]
               if path.suffix == ".jsonl" else json.loads(raw))
    rows = list(collector.records(payload))
    if len(rows) != 127:
        raise ValueError(f"expected 127 raw responses, got {len(rows)}; failed requests must not disappear")
    details, seen = [], set()
    for row in rows:
        _, source, field = row
        normalized = collector.normalize(*row)
        key = normalized["prompt_sha256"]
        if key in seen or key not in plan["metadata"]:
            raise ValueError("duplicate/unexpected question in raw predictions")
        seen.add(key)
        meta = plan["metadata"][key]
        gold = source.get("gold")
        if isinstance(gold, list) and len(gold) == 1:
            gold = gold[0]
        if gold != meta["gold"]:
            raise ValueError("raw prediction gold differs from dataset")
        text = collector.response_text(source[field])
        if not isinstance(text, str):
            raise ValueError("raw response is unavailable")
        original = historical.extract(text, plan["profile"])
        original["correct"] = int(original["answer"] == gold)
        corrected = final.extract_final_answer(text, finish_reason=normalized["finish_reason"])
        corrected["correct"] = int(corrected["answer"] == gold)
        details.append(dict(prompt_sha256=key, **meta, original=original, corrected=corrected))
    original_metrics = metrics(details, "original")
    reported = []
    for result in directory.rglob("*.json"):
        if "results" not in result.relative_to(directory).parts:
            continue
        value = json.loads(result.read_text())
        if isinstance(value, dict) and all(k in value for k in METRICS):
            reported.append(value)
    if len(reported) != 1 or any(abs(reported[0][k] - original_metrics[k]) > 1e-6 for k in METRICS):
        raise ValueError("original four metrics do not reproduce AISBench's saved results")
    if sha(path) != before:
        raise ValueError("raw predictions changed during scoring")
    accepted = sum(r["corrected"]["status"] == "accepted" for r in details)
    result = dict(status="completed", n=127, prediction=str(path), prediction_sha256=before,
        original_metrics=original_metrics, corrected_metrics=metrics(details, "corrected"),
        accepted_answers=accepted, invalid_or_missing_answers=127-accepted,
        answer_coverage=100*accepted/127,
        statuses=dict(Counter(r["corrected"]["status"] for r in details)),
        finish_reasons=dict(Counter(r["corrected"]["finish_reason"] or "unknown" for r in details)),
        details=details)
    if plan.get("disable_thinking"):
        result["corrected_metrics"] = None
        for key in ("accepted_answers", "invalid_or_missing_answers", "answer_coverage", "statuses"):
            result.pop(key, None)
        result["strict_policy_applicability"] = "inapplicable to non-thinking protocol; original AISBench metrics authoritative"
    atomic_json(directory / "corrected-score.json", result)
    return {k: v for k, v in result.items() if k != "details"}


def summarize(runs):
    if not runs:
        return {}
    result = {}
    for policy in ("original_metrics", "corrected_metrics"):
        if not all(isinstance(r.get(policy), dict) for r in runs):
            continue
        top = sorted(range(len(runs)), key=lambda i: (-runs[i][policy]["accuracy"], i))[:3]
        result[policy] = dict(mean={k: sum(r[policy][k] for r in runs)/len(runs) for k in METRICS},
            top3_by_accuracy_runs=[i+1 for i in top],
            top3_by_accuracy_mean={k: sum(runs[i][policy][k] for i in top)/len(top) for k in METRICS},
            independent_top3_mean={k: sum(sorted((r[policy][k] for r in runs), reverse=True)[:3])/min(3, len(runs)) for k in METRICS})
    return result


def execute(plan, output):
    # Local overlap prevention; different endpoints/containers are still not
    # assumed to be independent NPUs. This lock never labels a comparison side.
    lock_path = output.parent / (".oscar-longbench-" + plan["client_config_sha256"] + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = dict(status="running", runs=[], planned_runs=RUNS, questions_per_run=127,
            max_out_len=plan.get("max_out_len", 1024), disable_thinking=plan.get("disable_thinking", False), policy="original_aisbench" if plan.get("disable_thinking") else final.POLICY["name"],
            client_config_sha256=plan["client_config_sha256"],
            endpoint=plan.get("endpoint"),
            question_set_sha256=plan["question_set_sha256"],
            service_identity=plan["service_identity"], quality_acceptance="not_established",
            output=str(output), inputs_unchanged=True)
        atomic_json(output / "report.json", report)
        try:
            for index in range(RUNS):
                verify_inputs(plan)
                directory = output / f"round-{index+1:02d}"
                directory.mkdir()
                client_args = [plan["effective_config"], "--debug"] if plan.get("effective_config") else CLIENT_ARGS
                command = [plan["command"], *client_args, "--work-dir", str(directory / "aisbench")]
                atomic_json(directory / "command.json", dict(argv=command, cwd=plan["client_root"]))
                with ExitStack() as stack:
                    proxy = None
                    if plan.get("effective_config"):
                        from tools.service_client_wire import RecordingProxy
                        from mmengine.config import Config
                        cfg = Config.fromfile(plan["effective_config"], format_python_code=False)
                        model = cfg.models[0]
                        if model.get("url") or model.get("enable_ssl"):
                            raise ValueError("wire recording requires the configured local HTTP endpoint")
                        proxy = stack.enter_context(RecordingProxy(directory / "wire",
                            target=(model["host_ip"], int(model["host_port"])),
                            benchmark_cap=plan["max_out_len"], disable_thinking=plan["disable_thinking"]))
                        model.update(host_ip="127.0.0.1", host_port=proxy.port)
                        round_config = directory / "effective-client.py"
                        cfg.dump(str(round_config))
                        command[1] = str(round_config)
                        atomic_json(directory / "command.json", dict(argv=command, cwd=plan["client_root"], upstream=plan["endpoint"]))
                    phase = run_phase(f"longbench_{index+1:02d}", command, cwd=Path(plan["client_root"]),
                        log_dir=directory, timeout=7200, grace=30, heartbeat=60)
                if proxy is not None:
                    atomic_json(directory / "wire-summary.json", dict(attempts=len(proxy.records),
                        unique_questions=len(proxy.seen), rejected=proxy.rejected,
                        finish_reasons=dict(Counter(str(r.get("wire", {}).get("finish_reason")) for r in proxy.records))))
                    verified = {r["messages_sha256"] for r in proxy.records if not r.get("error") and r.get("wire", {}).get("termination") == "verified"}
                    if proxy.rejected or len(proxy.seen) != 127 or verified != proxy.seen:
                        raise ValueError("wire coverage or transport verification failed; see wire evidence")
                if phase.returncode or phase.timed_out or not phase.cleanup_complete:
                    raise RuntimeError(f"round {index+1} client failed: rc={phase.returncode}, timeout={phase.timed_out}, cleanup={phase.cleanup_complete}")
                verify_inputs(plan)
                row = score_run(directory, plan)
                report["runs"].append(row)
                report["summary"] = summarize(report["runs"])
                atomic_json(output / "report.json", report)
                print("LONGBENCH_ROUND " + json.dumps(dict(round=index+1, **row)), flush=True)
            report["status"] = "completed"
        except BaseException as error:
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
            if "changed" in str(error):
                report["inputs_unchanged"] = False
        finally:
            atomic_json(output / "report.json", report)
            summary = {k: v for k, v in report.items() if k != "runs"}
            summary.update(completed_runs=len(report["runs"]), report=str(output / "report.json"))
            line = "LONGBENCH_DONE " + json.dumps(summary)
            (output / "summary.txt").write_text(line + "\n")
            print(line, flush=True)
        return 0 if report["status"] == "completed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--shared-dir", type=Path)
    parser.add_argument("--max-out-len", type=int, default=1024)
    parser.add_argument("--service-endpoint-port", type=int, help="explicit local service endpoint for managed launch")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--status", action="store_true", help="CPU-only readout of saved rerun progress/results")
    parser.add_argument("--worker-plan", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.status:
        if not args.shared_dir or args.background or args.worker_plan:
            parser.error("--status requires --shared-dir and cannot start a worker")
        shared = args.shared_dir.resolve(strict=True)
        folders = sorted(shared.glob("oscar-longbench-rerun-*"), reverse=True)
        summaries = []
        for folder in folders:
            report = folder / "report.json"
            if report.is_file():
                data = json.loads(report.read_text())
                row = {k: v for k, v in data.items() if k != "runs"}
                row.update(completed_runs=len(data.get("runs", [])), report=str(report))
            else:
                row = dict(status="starting_or_no_report", output=str(folder), console=str(folder / "console.log"))
            summaries.append(row)
            if len(json.dumps(summaries)) > 20000:
                summaries.pop()
                break
        print("LONGBENCH_STATUS " + json.dumps(dict(found=len(folders), shown=len(summaries),
            omitted=len(folders)-len(summaries), runs=summaries,
            scope="CPU saved progress; no service request or old/new identity inferred")), flush=True)
        return 0
    if args.worker_plan:
        try:
            return execute(json.loads(args.worker_plan.read_text()), args.worker_plan.parent)
        except Exception as error:
            report = dict(status="failed", completed_runs=0, error=f"{type(error).__name__}: {error}",
                          output=str(args.worker_plan.parent), quality_acceptance="not_established")
            atomic_json(args.worker_plan.parent / "report.json", report)
            line = "LONGBENCH_DONE " + json.dumps(report)
            (args.worker_plan.parent / "summary.txt").write_text(line + "\n")
            print(line, flush=True)
            return 1
    if not args.model_config or not args.shared_dir:
        parser.error("--model-config and --shared-dir are required; no interactive prompts")
    if args.max_out_len != 1024 or args.disable_thinking:
        from tools.service_client_wire import _normal_interpreter
        command = shutil.which("ais_bench")
        if not command:
            parser.error("ais_bench is not on PATH")
        interpreter = _normal_interpreter(command)
        if os.path.abspath(sys.executable) != os.path.abspath(interpreter):
            os.execv(interpreter, [interpreter, "-m", "tools.rerun_longbenchv2", *sys.argv[1:]])
    shared = args.shared_dir.resolve(strict=True)
    if not shared.is_dir():
        parser.error("--shared-dir must be a directory")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    output = shared / f"oscar-longbench-rerun-{stamp}-{uuid.uuid4().hex[:8]}"
    output.mkdir()
    plan = prepare(args.model_config, shared, args.max_out_len, args.disable_thinking, output, args.service_endpoint_port)
    atomic_json(output / "plan.json", plan)
    if args.background:
        log = output / "console.log"
        with log.open("wb") as stream:
            child = subprocess.Popen([sys.executable, "-m", "tools.rerun_longbenchv2", "--worker-plan", str(output / "plan.json")],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        atomic_json(output / "process.json", dict(pid=child.pid, console=str(log)))
        print("LONGBENCH_STARTED " + json.dumps(dict(pid=child.pid, runs=RUNS, questions=127,
            max_out_len=plan["max_out_len"], output=str(output), console=str(log), summary=str(output / "summary.txt"))), flush=True)
        return 0
    return execute(plan, output)


if __name__ == "__main__":
    raise SystemExit(main())
