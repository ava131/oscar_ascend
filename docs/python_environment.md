# Python environment discovery

On the current development host, verified on 2026-10-27:

- Interpreter: `/home/luxinliang/miniconda3/envs/llm_deploy/bin/python`
- `torch` and `pytest` are installed and import successfully.
- The earlier missing-import diagnostics were from a language server using a
  different environment, not evidence that those packages needed installing.

Environment names and managers are not requirements. Use:

```bash
PY=$(python3 tools/discover_python.py --configure-pyright) &&
TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" -m pytest -q tests/test_capture_repeatability.py
```

Discovery probes real imports in isolated subprocesses (45-second timeout per
candidate), in this order: active environment prefixes
(`VIRTUAL_ENV`, `CONDA_PREFIX`, `UV_PROJECT_ENVIRONMENT`), bootstrap interpreter, project `.venv`/`venv`/`env`,
PATH interpreters, Conda's environment list and registry, then `uv python find`.
No environment is created and no package is installed. Symlinked venv interpreters
retain their environment identity. Other environments can be activated or selected
with `OSCAR_PYTHON=/path/to/python` or `--python /path/to/python`; an explicit choice
fails rather than falling back. Default requirements are `torch pytest`;
`--require` customizes them for the task.

`--configure-pyright` writes an ignored, machine-local `pyrightconfig.json` with
the discovered prefix. It only replaces its own generated configuration, preserving
user-written configurations. Restart/reload an already-running editor language
server to pick up its new environment. No missing-import checks are disabled.

For device capture, the wrapper requires `torch torch_npu vllm vllm_ascend
transformers numpy`, then uses that same interpreter for both native children.
Import probes disable automatic Torch backend loading; this does not modify the
environment inherited by the actual device captures. Successful imports alone
do not establish device readiness. `llm_deploy` on this development host is a CPU
test environment, not proof of a usable Ascend service stack.
