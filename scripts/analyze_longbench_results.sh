#!/usr/bin/env bash
# CPU-only analysis; Python standard library supplies the bounded streaming parser.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
exec "${OSCAR_PYTHON:-python3}" "${TASK_ROOT}/tools/analyze_longbench_results.py" "$@"
