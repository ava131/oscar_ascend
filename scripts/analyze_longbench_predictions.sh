#!/usr/bin/env bash
# CPU-only saved prediction analysis. Run once in any container with evidence.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
exec "${OSCAR_PYTHON:-python3}" "${TASK_ROOT}/tools/analyze_longbench_predictions.py" "$@"
