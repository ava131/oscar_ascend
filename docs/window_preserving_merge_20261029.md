# Upstream GDN fix merged while preserving the window branch

Archive #163/#172/#174; previous preservation proof:
[2026-10-28 merge](window_preserving_merge_20261028.md).

- Destination: `codex/oscar-bf16-sink1024-recent2048`.
- Pre-merge baseline: `bc245ff6bd3c4f5ff9ea52adb1fa96617a866e9f`.
- Upstream: `fdb8eba90522bd8942333bc27472bb3e6808649b` from
  `https://gitcode.com/jpl123/gpt_new_oscar_kimi.git`, branch
  `codex/oscar-bf16-attention` (tip rechecked after tests).
- Four upstream commits merged, including the native-exact experiment's
  withdrawal. That experiment remains retired; its reports are historical.

## Production delta and preservation

The net production delta is exactly upstream's changes to
`oscar_ascend/integration/prefill_state_contract.py`, the two logging/comment
hunks in `oscar_ascend/plugin.py`, and retired-policy cleanup in
`tools/serving_variants.py`. The plugin retains all window and startup hooks.
None/align MTP prefill preserves committed GDN state and avoids an incorrect
decode graph for actual warm prompt tails. Normal decode/dummy/capture retains
its previous graph selection. See [upstream fix](gdn_prefill_state_20261028.md).

Against the pre-merge window baseline, the complete production CANN tree,
headers/build integration, `configs/`, and `scripts/` have no diff. All other
production Python files are unchanged. This preserves:

- sink1024/recent2048/MTP3, component-slab snapshots and physical-page budgeting;
- BF16 exact tiles, zero tails, contiguous Hkv=1 DMA and window-run offsets;
- q4/q1 single-repeat Cast rollback and existing C4/C16 optimizations;
- lifecycle, prefix checkpoint retention, runtime dispatch and CPU startup/build
  parallelism, including the one-command prefix-cache verification tool;
- frozen numerical contracts, PT/recipe3/clip, 16K budget, launch argv and timers.

The original window kernel hashes and inverse-Cast proof remain intact.
The plugin gate reverses only the exact upstream logging/comment hunks before
checking the old hash. The serving-policy gate similarly removes only the
retired-policy cleanup before checking its original hash. The upstream config
snapshot is retained unchanged; comparison explicitly accounts for only the
two pre-existing window defaults. The whole-CANN-tree test uses `bc245ff`, not
upstream's different window sources. No numerical tolerance was changed.

Documentation conflicts preserve both branches' history. Two stale upstream
native-exact descriptions are explicitly marked withdrawn. Upstream performance
and quality evidence does not certify this merged window branch.

## Local validation

- Main regression run: **757 passed, 8 skipped, 16 subtests passed**.
- Startup thread regression run: **12 passed**.
- Eight skips are the existing redundant large FULL host-route cases at
  `tests/test_runtime.py:334`.
- Logs: [main](../reports/window_preserving_merge_20261029/host_tests.log),
  [startup](../reports/window_preserving_merge_20261029/startup_tests.log).
- Diff whitespace checks pass except for trailing whitespace in three imported
  raw evidence files (`baseline_client.txt`, `candidate_client.txt`, and
  `host_initial_identity_gate.log` under `reports/precision_stability_20261028`).
  Those files are byte-identical to upstream and intentionally not reformatted.

The first run had 18 missing-reference failures (128 passed). Supplying two
verified native files exposed a third missing file (751 passed, 6 failed,
8 skipped). The final run above uses the
[read-only reference adapter](../reports/window_preserving_merge_20261029/run_reference_tests.py):
it supplies only absent reference reads in memory, verifies complete SHA256
against upstream `align_repro.json` / `numeric_repro.json`, and does not change
test assertions or local reference files. Existing files must match too.

The vLLM utility comes from pinned `0fc695fc`; the two Ascend files come from
the official v0.23.0 commit `5cb98caa`. The documented local Ascend commit
`19e43698` is not retrievable from GitHub (404); both files from `5cb98caa`
match upstream's recorded full-file hashes exactly. No native source is edited.

Run from the repository root:

```bash
PY=$(python3 tools/discover_python.py)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" reports/window_preserving_merge_20261029/run_reference_tests.py -q --tb=short \
  tests/test_universal_bf16_regression_protection.py tests/test_align_prefill_state_contract.py \
  tests/test_gdn_folded_initial_state.py tests/test_prefill_state_contract_hooks.py \
  tests/test_prefill_state_numeric.py tests/test_prefill_state_performance_protection.py \
  tests/test_request_window*.py tests/test_official_window.py tests/test_official_attention_generation.py \
  tests/test_official_decode_cast_transform.py tests/test_c16_cast_transform.py tests/test_c16_softmax_transform.py \
  tests/test_prefix_checkpoint*.py tests/test_prefix_caching.py tests/test_prefix_cache_service_script.py \
  tests/test_install_serve.py tests/test_serving_variants.py tests/test_stable_launch_frozen.py \
  tests/test_stable_optimized_dispatch.py tests/test_lifecycle.py tests/test_runtime.py tests/test_runtime_native.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" -m pytest -q tests/test_startup_threads.py
```

No CANN kernel changed, so this merge has no fresh compilation/simulator/device
execution claim. No NPU connection or benchmark was performed. Source and CPU
checks do not establish model quality or end-to-end performance; the corrected
warm prefill step uses native prefill work and is not claimed to be zero-cost.

The merged fix is active through the existing candidate command:

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate
```
