#!/usr/bin/env bash
# Install the CANNBot helper and the project-selected workflows for Codex and OpenCode.
# Generated .codex, .opencode, .agents, and .cannbot content is intentionally local.
set -euo pipefail

PROJECT_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${PROJECT_ROOT}"

PLUGIN_IDS=(
  ops-direct-invoke
  ops-direct-invoke-flash
  model-infer-optimize
  ops-perf-optimize
  torch-compile
  ops-code-reviewer
)

if ! command -v install-helper >/dev/null 2>&1; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "ERROR: npm is required to install @cannbot-ai/install-helper." >&2
    exit 1
  fi

  npm_global_prefix="$(npm prefix -g)"
  if [[ -w "${npm_global_prefix}" ]]; then
    npm install -g @cannbot-ai/install-helper
  else
    if ! command -v sudo >/dev/null 2>&1; then
      echo "ERROR: sudo is required to install install-helper into ${npm_global_prefix}." >&2
      exit 1
    fi
    sudo npm install -g @cannbot-ai/install-helper
  fi
fi

tools=()
for tool in codex opencode; do
  if command -v "${tool}" >/dev/null 2>&1; then
    tools+=("${tool}")
  else
    echo "Skipping ${tool}: command not found."
  fi
done

if [[ ${#tools[@]} -eq 0 ]]; then
  echo "ERROR: Neither codex nor opencode is installed." >&2
  exit 1
fi

for tool in "${tools[@]}"; do
  echo "Installing CANNBot scenes for ${tool} at project level..."
  install-helper install -t "${tool}" -l project -y "${PLUGIN_IDS[@]}"
done

echo "CANNBot scenes installed for: ${tools[*]}"
