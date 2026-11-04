#!/usr/bin/env bash
# Archive #175–#180: one entry, bounded output, existing evidence before devices.
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
export PYTHONUNBUFFERED=1
# The agent supplies the confirmed path in --shared-dir before handoff.
# argparse rejects omission; never wait for terminal input during a run.
exec "${OSCAR_PYTHON:-python3}" -m tools.accuracy_diagnosis "$@"
