#!/usr/bin/env bash
set -euo pipefail
cd -- "${BASH_SOURCE[0]%/*}/.."
exec "${OSCAR_PYTHON:-python3}" -m tools.serve_benchmark "$@"
