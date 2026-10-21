#!/usr/bin/env bash
# Archive #94/#95/#125: exec Python supervisor, preserve live logs and real status.
set -euo pipefail
SWEEP_BENCH_CWD="$PWD"
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "$TASK_ROOT"
export PYTHONUNBUFFERED=1
exec "${OSCAR_PYTHON:-python3}" -m tools.run_sink_recent_sweep --bench-cwd "$SWEEP_BENCH_CWD" "$@"
