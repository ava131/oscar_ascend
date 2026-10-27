#!/usr/bin/env bash
# Run from the target checkout; also supports three extracted sibling scripts.
set -euo pipefail
script_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
tools_dir="$script_dir/../tools"
if [[ -f "$script_dir/discover_python.py" ]]; then
    tools_dir="$script_dir"
fi
python_bin="$(python3 "$tools_dir/discover_python.py" --repo "$PWD" \
    --require torch torch_npu vllm vllm_ascend transformers numpy)"
exec "$python_bin" "$tools_dir/check_capture_repeatability.py" --repo "$PWD" "$@"
