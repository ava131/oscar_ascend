#!/usr/bin/env bash
# Archive #94/#95/#125: existing entry owns logs and exit codes.
set -euo pipefail
SWEEP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SWEEP_DIR"/../..
echo "[sweep] sink=128 recent=1024; run your evaluation in another terminal after service is healthy."
exec bash scripts/install_serve.sh --variant candidate --config "$SWEEP_DIR/sink-128_recent-1024.json" "$@"
