"""Generate individual candidate launch scripts for manual accuracy evaluation.

Archive #94/#95/#125: delegate to the existing live-logged install/serve entry;
#127/#128: leave native page geometry and runtime capacity checks unchanged.
Paper: https://arxiv.org/html/2605.17757v1#S5.SS3 (Table 5).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[1]
PAPER_PAIRS = [(0, 0), (32, 128), (64, 256), (128, 512), (256, 1024)]
PAPER_URL = "https://arxiv.org/html/2605.17757v1#S5.SS3"


def values(text):
    """Comma-separated integers or inclusive start:stop[:step] ranges."""
    result = set()
    try:
        for part in text.split(","):
            fields = [int(x) for x in part.split(":")]
            if len(fields) == 1:
                result.add(fields[0])
            elif len(fields) in (2, 3):
                start, stop = fields[:2]
                step = fields[2] if len(fields) == 3 else 1
                if step <= 0 or stop < start:
                    raise ValueError("range must ascend with positive step")
                result.update(range(start, stop + 1, step))
            else:
                raise ValueError("expected integer or start:stop[:step]")
        if not result or min(result) < 0:
            raise ValueError("values must be nonnegative")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return sorted(result)


def generate(config, output, pairs):
    """Write a fresh bundle; never overwrite a user's manual score sheet."""
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output must be empty to protect manual results: {output}")
    if not isinstance(config, dict):
        raise ValueError("target config must be a JSON object")
    from .serving_variants import variant_config
    from .target_cli import target_env
    target_env(variant_config(config, "candidate"), base={})
    output.mkdir(parents=True, exist_ok=True)
    root_relative = shlex.quote(os.path.relpath(ROOT, output))
    entries = []
    for sink, recent in pairs:
        if type(sink) is not int or type(recent) is not int or min(sink, recent) < 0:
            raise ValueError("sink/recent must be nonnegative integers")
        name = f"sink-{sink}_recent-{recent}"
        selected = dict(config, sink_tokens=sink, recent_tokens=recent)
        (output / f"{name}.json").write_text(json.dumps(selected, indent=2) + "\n")
        script = output / f"{name}.sh"
        script.write_text(
            '#!/usr/bin/env bash\n'
            '# Archive #94/#95/#125: existing entry owns logs and exit codes.\n'
            'set -euo pipefail\n'
            'SWEEP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            f'cd -- "$SWEEP_DIR"/{root_relative}\n'
            f'echo "[sweep] sink={sink} recent={recent}; run your evaluation in another terminal after service is healthy."\n'
            f'exec bash scripts/install_serve.sh --variant candidate --config "$SWEEP_DIR/{name}.json" "$@"\n')
        script.chmod(0o755)
        entries.append({"sink": sink, "recent": recent, "config": f"{name}.json",
                        "script": script.name, "paper_pair": (sink, recent) in PAPER_PAIRS})
    manifest = {"paper": PAPER_URL, "paper_pairs": PAPER_PAIRS,
                "scope": "all requested combinations; cross-pairs are extensions, not paper experiments",
                "runtime_validation": "native page padding must fit sink+recent+MTP; checked at service startup",
                "accuracy": "not_measured", "performance": "not_measured", "runs": entries}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sink", "recent", "status", "score", "num_examples", "seed", "eval_log", "notes"])
        for sink, recent in pairs:
            writer.writerow([sink, recent, "not_run", "", "", "", "", ""])
    (output / "README.md").write_text(
        "# Manual sink/recent sweep\n\n"
        "Run one .sh at a time from any working directory. Wait for service readiness, "
        "then run your usual evaluation in another terminal. Save its result in results.csv. "
        "Stop the service with Ctrl-C and wait for worker cleanup before starting the next script.\n\n"
        "Start with sink-64_recent-256.sh (current default), then the paper pairs "
        "32/128, 128/512, 256/1024. The 0/0 pair is a no-protection ablation. "
        "Cross-pairs isolate sink and recent effects. All scripts accept --rear-cards, "
        "--model, and --plan through the existing launcher. --plan does not start a service.\n\n"
        "Keep dataset, prompt template, generation length, sampling, seed and concurrency identical. "
        "Record startup/OOM/evaluation failures as failed, not zero accuracy. "
        "These windows have not been validated on your NPU; native snapshot capacity checks remain active.\n\n"
        f"Source: [OSCAR Section 5.3, Table 5]({PAPER_URL}). The paper's model differs "
        "from this project's Qwen3.8-27B; its optimum need not transfer.\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/target.json")
    parser.add_argument("--output", type=Path, default=ROOT / "scripts/sink_recent_sweep")
    parser.add_argument("--preset", choices=("grid", "paper"), default="grid",
                        help="grid: 16 cross-pairs plus 0/0; paper: five Table 5 pairs")
    parser.add_argument("--sink", type=values, help="custom comma list or inclusive start:stop[:step]")
    parser.add_argument("--recent", type=values, help="custom comma list or inclusive start:stop[:step]")
    args = parser.parse_args(argv)
    if (args.sink is None) != (args.recent is None):
        parser.error("custom grids require both --sink and --recent")
    if args.sink is not None:
        pairs = list(itertools.product(args.sink, args.recent))
    elif args.preset == "paper":
        pairs = PAPER_PAIRS
    else:
        pairs = sorted(set(PAPER_PAIRS) | set(itertools.product((32, 64, 128, 256), (128, 256, 512, 1024))))
    result = generate(json.loads(args.config.read_text()), args.output, pairs)
    print(f"Generated {len(result['runs'])} manual launch scripts in {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
