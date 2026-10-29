"""Zero-argument, real-service APC smoke. Archive #37–49/#94/#125/#171.

Uses target.json and the normal candidate build/rotation path. Only APC is
explicitly enabled; native scheduling, graph, MTP and window settings survive.
This is a functional cache-hit check, not numerical/performance acceptance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import signal
import sys
import time
import traceback
import urllib.request

from .cpu_parallelism import launch_policy
from .deploy import plan
from .install_serve import BUILD_PHASES
from .model_config import apply_model_options
from .phase import atomic_json, run_phase
from .service_probe import (
    _assert_port_free, completion, exact_prompt, load_tokenizer, managed_server,
)
from .serving_variants import variant_config
from .target_cli import target_env

ROOT = Path(__file__).resolve().parents[1]


def effective_config(source):
    return variant_config({**source, "enable_prefix_caching": True}, "candidate")


def counter_value(text, name="hits"):
    """Only local hit-token counters; exclude connector metrics and HELP text."""
    values = []
    for line in text.splitlines():
        match = re.fullmatch(
            rf'vllm:prefix_cache_{name}_total(?:\{{[^\n]*\}})?\s+(\S+)(?:\s+\S+)?', line)
        if match:
            value = float(match[1])
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid prefix hit counter")
            values.append(value)
    if not values:
        raise ValueError(f"/metrics exposes no vllm:prefix_cache_{name}_total counter")
    return sum(values)


def snapshot(server, directory, label):
    server.check_alive()
    with urllib.request.urlopen(server.base_url + "/metrics", timeout=10) as response:
        text = response.read(8 * 1024 * 1024).decode()
    (directory / f"metrics-{label}.txt").write_text(text)
    return {name: counter_value(text, name) for name in ("hits", "queries")}


def wait_hits(server, directory, label, before, require_hit):
    deadline = time.monotonic() + 30
    while True:
        after = snapshot(server, directory, label)
        if any(after[key] < before[key] for key in before):
            raise RuntimeError("prefix hit counter reset during owned service run")
        if after["queries"] > before["queries"]:
            delta = after["hits"] - before["hits"]
            if require_hit and delta <= 0:
                raise RuntimeError(f"{label}: query accounted but no prefix-cache hits")
            if not require_hit and delta != 0:
                raise RuntimeError("cold request unexpectedly hit: test isolation not established")
            return {"before": before, "after": after, "hit_tokens_delta": delta}
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{label}: no new prefix query metrics within 30s")
        time.sleep(1)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    directory = ROOT / "logs" / ("prefix-cache-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    directory.mkdir(parents=True)
    report = {"status": "running", "scope": "real_service_prefix_reuse_smoke",
              "phases": [], "requests": [], "lifecycle": {},
              "numerical_acceptance": "not_measured", "performance": "not_measured"}
    print(f"[oscar] prefix-cache test logs={directory}", flush=True)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    previous = signal.signal(signal.SIGTERM, interrupted)
    rc = 1
    try:
        source = json.loads((ROOT / "configs/target.json").read_text())
        atomic_json(directory / "source-target.json", source)
        config = effective_config(apply_model_options(source, require_model=True))
        config_path = directory / "effective-target.json"
        atomic_json(config_path, config)
        report["config_override"] = {"enable_prefix_caching": True}
        _assert_port_free(config["host"], config["port"])
        policy = launch_policy(config, None, None)
        env = target_env(config)
        env.update(OSCAR_TARGET_CONFIG=str(config_path), PYTHONUNBUFFERED="1",
                   OSCAR_STARTUP_CPU_THREADS=str(policy["startup_threads_per_worker"]))
        stages = [(name, list(command)) for name, command in plan(config_path, directory)
                  if name in BUILD_PHASES]
        if [name for name, _ in stages] != list(BUILD_PHASES):
            raise RuntimeError("normal installation phase sequence changed")
        for name, command in stages:
            if name == "build-ops":
                command += ["--jobs", str(policy["build_jobs"])]
            result = run_phase(name, command, cwd=ROOT, log_dir=directory,
                               timeout=config["phase_timeout_seconds"], env=env,
                               grace=config["shutdown_timeout_seconds"], heartbeat=60)
            report["phases"].append(asdict(result))
            atomic_json(directory / "result.json", report)
            if result.returncode:
                rc = result.returncode if result.returncode > 0 else 128 - result.returncode
                raise RuntimeError(f"{name} failed rc={result.returncode}")
        tokenizer = load_tokenizer(config["model"])
        # Cross several joint FULL/GDN boundaries while keeping this a short smoke.
        length = 8192
        if config["max_model_len"] < length + 16:
            raise ValueError("prefix smoke needs max_model_len >= 8208")
        prompt = exact_prompt(tokenizer, length)
        suffix = tokenizer.encode("A different final question.", add_special_tokens=False)
        if not suffix or len(suffix) >= length or prompt[-len(suffix):] == suffix:
            raise ValueError("cannot construct a distinct shared-prefix suffix")
        fork = prompt[:-len(suffix)] + suffix
        atomic_json(directory / "prompt-ids.json", {"original": prompt, "fork": fork})
        with managed_server(config, config_path, log_dir=directory,
                            lifecycle=report["lifecycle"]) as server:
            snapshot(server, directory, "initial")
            for label, ids, require_hit in (
                ("cold", prompt, False), ("repeat", prompt, True),
                ("shared-prefix-fork", fork, True), ("repeat-after-fork", prompt, True),
            ):
                before = snapshot(server, directory, label + "-before")
                result = completion(server, config, tokenizer, length, label=label,
                                    timeout=config["phase_timeout_seconds"], prompt_ids=ids)
                report["requests"].append(result)
                atomic_json(directory / "result.json", report)
                result["prefix_hits"] = wait_hits(
                    server, directory, label + "-after", before, require_hit)
                atomic_json(directory / "result.json", report)
                print(f"[oscar] PASS {label} hits={result.get('prefix_hits', 'cold')}", flush=True)
        if not report["lifecycle"].get("cleanup_complete"):
            raise RuntimeError("owned server cleanup incomplete")
        report["status"] = "passed"
        rc = 0
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        if isinstance(error, KeyboardInterrupt):
            rc = 130
        traceback.print_exc()
    finally:
        signal.signal(signal.SIGTERM, previous)
        report["exit_code"] = rc
        atomic_json(directory / "result.json", report)
        print(f"[oscar] PREFIX_CACHE_TEST {report['status']} rc={rc} result={directory / 'result.json'}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
