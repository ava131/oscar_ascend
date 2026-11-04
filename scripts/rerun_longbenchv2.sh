#!/usr/bin/env bash
# Archive #180: actual AISBench client, unchanged serving/request parameters, owned output.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
exec "${OSCAR_PYTHON:-python3}" -m tools.rerun_longbenchv2 "$@"
