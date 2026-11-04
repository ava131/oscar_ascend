#!/usr/bin/env bash
# Archive #175–#180: one entry, bounded output, existing evidence before devices.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
export PYTHONUNBUFFERED=1
HAS_SHARED_PATH=0
for arg in "$@"; do
    case "$arg" in --shared-dir|--shared-dir=*|--help|-h) HAS_SHARED_PATH=1 ;; esac
done
if [[ "$HAS_SHARED_PATH" == 0 ]]; then
    if [[ ! -t 0 ]]; then
        echo 'Pass --shared-dir with the shared directory visible in this container.' >&2
        exit 2
    fi
    read -r -p 'Shared directory for data/logs visible in this container (no default): ' OSCAR_DIAG_SHARED_DIR
    if [[ -z "$OSCAR_DIAG_SHARED_DIR" || ! -d "$OSCAR_DIAG_SHARED_DIR" ]]; then
        echo 'The shared directory must exist; no path was assumed.' >&2
        exit 2
    fi
    set -- "$@" --shared-dir "$OSCAR_DIAG_SHARED_DIR"
fi
exec "${OSCAR_PYTHON:-python3}" -m tools.accuracy_diagnosis "$@"
