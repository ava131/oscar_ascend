# BF16 branch integration — 2026-10-25

Merged local `gpt_new_oscar_kimi:codex/oscar-bf16-attention` at
`232b563b69e01495046a9b0025ac9150bc11b9d7` into
`codex/oscar-bf16-sink1024-recent2048`, starting from `ea38d92`.
Common ancestor: `e2a1a97`. This delivery is local only; no push.

## Result and review

- Retained sink1024/recent2048, separate component-slab snapshots, native
  controller memory accounting and shared snapshot ownership.
- Retained exact-window BF16 tile retention and contiguous single-head DMA
  optimization, including the generator and generated production kernels.
- Retained rotation matrix digest/reference warnings and cache import/reuse.
- Integrated FP32-metadata dequantization policy for candidate across prefill,
  decode, MTP and capture; recipe3 remains default. Withdrawn recipe4 clipping
  remains explicit research functionality, never automatically enabled.
- Integrated prefix checkpoint boundary selection and native-pool leases.
  APC remains disabled by default; enabled align-mode uses actual physical
  FULL/GDN geometry. Native `BlockPool.touch` increments ownership references;
  native free precedes lease release. Existing tests cover shared references,
  preemption, abort, unregister, turnover and terminal hash checks.
- Checked calibration rank coverage: complete unique ranks and layer/head
  geometry are validated before per-head clip table construction. No speculative
  initialization workaround was needed.
- Python implementation files auto-merged. The two textual conflicts were
  AGENTS.md and optimization_ledger.md; both histories were retained.

No production CANN kernel, generator, timer, launch argv, target config,
canonical rotation reference or existing acceptance tolerance changed relative
to the target branch. The incoming precision overlay and CPU experiment
sources are additional artifacts, not changes to frozen production kernels.
Archive context: #26/#37–49/#127–129/#164/#171; see the incoming FP32 dequant
and prefix checkpoint reports for their original evidence boundaries.

## Fixes made during integration

1. The incoming per-head clip runtime test mocked `SnapshotLayout.views` but
   the target branch now calls `allocate_views` and reports separate-storage
   costs. Updated the host double to that interface, retaining assertions that
   target layers receive the calibrated scalar and draft layers do not.
2. Legacy v3 forward tests derived configuration from today's v4 candidate and
   disabled official math without resetting the new dequant policy. Explicitly
   selected `native_phase` in those legacy fixtures. Production policy validation
   remains strict and current candidate coverage remains FP32 metadata.
3. Fixed all three previously reported aligned-probe failures: legacy v3
   lifecycle/reader fixtures now explicitly select v3; the default candidate
   gate assertion requires the current official gate and excludes the old gate.

## Local reference prerequisites

Restored missing fixtures from the pinned local vLLM commit
`0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`: `kv_cache_coordinator.py`,
`kv_cache_manager.py`, and scheduler `request_queue.py`, `utils.py`,
`async_scheduler.py`. Hashes are recorded in local, gitignored
`references/restored-files.json`. Existing reference files were not rewritten.
The two initial collection errors were resolved. The local vLLM-Ascend object
`5cb98caaadeff42b5b62b996e34bb2aaa29d20fd` was also confirmed present.

## Verification

Interpreter: `/home/luxinliang/miniconda3/envs/llm_deploy/bin/python`.
Environment: `TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1`.
Tests used `-q -p no:cacheprovider --tb=short` and no device opt-in.

| Run | Passed | Failed | Errors | Skipped |
| --- | ---: | ---: | ---: | ---: |
| Pre-merge `ea38d92`, isolated worktree with same references | 2505 | 51 | 8 | 140 |
| Merged tree after integration fixes | 2728 | 48 | 8 | 140 |
| Focused integration suite | 761 | 0 | 0 | 8 |

Both full runs also passed 29 subtests. Remaining failure/error test IDs match
the pre-merge set, except for the three fixed probe tests. No newly failing
test IDs remain. Full-suite green is **not** claimed.

The focused run includes prefix checkpoint audit/integration/lifecycle/retention,
FP32 dequant policy/dispatch/precision, clipping, center calibration/cache
reuse/digest, runtime/native snapshot budgets, lifecycle, official reader
generation/oracles, legacy aligned routing, C16 routing and mixed prepare reuse.

Remaining pre-existing failures include missing historical server/instruction
logs, missing native C++ reference fixtures, older scheduler/window/model default
assertions and static audit assumptions. The eight errors all require the absent
`reports/target_64k_120_20261009.txt`. These were not hidden by new skips or by
fabricated evidence. Full console logs for this local session are in
`/tmp/opencode/baseline-tests.log`, `/tmp/opencode/merge-final-tests.log` and
`/tmp/opencode/merge-focused.log`.

NPU correctness, graph execution, model quality and performance were not run.
No claim of on-device quality or speed improvement follows from this merge.
