#!/usr/bin/env bash
# Explicit local A2 operator tests; never part of the direct service startup.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
export PYTHONUNBUFFERED=1
exec "${OSCAR_PYTHON:-python3}" -m tools.test_offload_simulator "$@"
