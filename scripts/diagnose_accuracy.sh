#!/usr/bin/env bash
# Archive #175–#180: one entry, bounded output, existing evidence before devices.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
export PYTHONUNBUFFERED=1
exec "${OSCAR_PYTHON:-python3}" -m tools.accuracy_diagnosis "$@"
