#!/usr/bin/env bash
# Archive #175/#180/#182: CPU+NPU isolated diagnostics. No runtime prompts.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
export PYTHONUNBUFFERED=1
exec "${OSCAR_PYTHON:-python3}" -m tools.service_precision_round "$@"
