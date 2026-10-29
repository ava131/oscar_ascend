#!/usr/bin/env bash
# Archive #94/#95/#125/#171: live logs, owned cleanup, real prefix reuse.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
export PYTHONUNBUFFERED=1
exec "${OSCAR_PYTHON:-python3}" -m tools.test_prefix_cache "$@"
