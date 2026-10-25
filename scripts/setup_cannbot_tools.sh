#!/usr/bin/env bash
# 档案 trace: root AGENTS.md 2026-10-25 CANNBot governance: snapshot/restore the installer-overwritten AGENTS.md.
# Install the CANNBot helper and the project-selected workflows for Codex and OpenCode.
# Generated .codex, .opencode, .agents, .cannbot, and cann-recipes-infer content is
# intentionally local (gitignored); this script recreates it.
#
# install-helper 1.2.4 quirks handled here (verified 2026-10-25):
# - install overwrites the repo-root AGENTS.md with the installed plugin's trigger
#   file (regular overwrite or symlink to the plugin file) and leaves
#   AGENTS.md.cannbot-backup.*/AGENTS.md.cannbot-migration.* residue: this script
#   snapshots the root AGENTS.md before installing, restores it verbatim afterwards
#   (preserving uncommitted edits, removing any installer symlink first), and
#   removes the residue. Only this project's own governance file is restored; no
#   native code is touched (H02).
# - doctor/status/info do not list ops-perf-optimize (upstream catalog gap); its
#   skills load via symlinks and are unaffected (see AGENTS.md 2026-10-25 note).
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

AGENTS_SNAPSHOT=""
if [[ -L AGENTS.md ]]; then
  echo "ERROR: repo-root AGENTS.md is a symlink; restore the regular governance file first" >&2
  echo "(git checkout -- AGENTS.md after stashing local edits, or re-create it manually)." >&2
  exit 1
fi
if [[ -f AGENTS.md ]]; then
  AGENTS_SNAPSHOT="$(mktemp "${TMPDIR:-/tmp}/oscar-agents-md.XXXXXX")"
  cp -- AGENTS.md "${AGENTS_SNAPSHOT}"
fi

restore_root_agents_md() {
  if [[ -n "${AGENTS_SNAPSHOT}" && -f "${AGENTS_SNAPSHOT}" ]]; then
    # install-helper may leave AGENTS.md as a symlink to a plugin trigger file; remove
    # it first so the restore writes a regular file instead of through the symlink.
    rm -f -- AGENTS.md
    cp -- "${AGENTS_SNAPSHOT}" AGENTS.md
    rm -f -- "${AGENTS_SNAPSHOT}"
  elif [[ -z "${AGENTS_SNAPSHOT}" && -e AGENTS.md ]]; then
    rm -f -- AGENTS.md
  fi
  rm -f -- AGENTS.md.cannbot-backup.* AGENTS.md.cannbot-migration.*
}
trap restore_root_agents_md EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for tool in "${tools[@]}"; do
  echo "Installing CANNBot scenes for ${tool} at project level..."
  install-helper install -t "${tool}" -l project -y "${PLUGIN_IDS[@]}"
done

restore_root_agents_md
trap - EXIT INT TERM

if [[ -e AGENTS.md && ! -f AGENTS.md ]]; then
  echo "ERROR: repo-root AGENTS.md is not a regular file after restore." >&2
  exit 1
fi

for d in .agents/skills .opencode/skills .opencode/agents .codex/agents; do
  if [[ -d "${d}" && -z "$(ls -A "${d}" 2>/dev/null)" ]]; then
    echo "ERROR: ${d} exists but is empty after install." >&2
    exit 1
  fi
done

echo "CANNBot scenes installed for: ${tools[*]}"
echo "Repo-root AGENTS.md preserved; installer residue removed."
echo "Note: doctor/status/info do not list ops-perf-optimize (catalog gap); its"
echo "skills load via symlinks and are unaffected."
