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

## Test-suite cleanup (follow-up, same day)

The remaining 48 pre-existing failures and 8 collection errors were triaged
one by one with read-only root-cause analysis. Verdict: no production bug was
found except two small harness-quality items; every other failure was a stale
expectation, a missing local fixture, or absent real-machine evidence. No
frozen kernel (`FE0_KERNEL_SHA256`), timer, argv, acceptance tolerance or
serving default changed.

1. Restored pinned local reference fixtures (gitignored, hashes recorded in
   `references/restored-files.json`): GDN `recurrent_gated_delta_rule.h` and
   `causal_conv1d.h` from vLLM-Ascend `5cb98caa`, and the chunk-tiling host
   source from the approved PR12607 pin `16e0ef6` (fetched from the upstream
   remote on demand). Fixes the GDN-folded-state and mamba-precision tests.
2. Harness fixes: `test_mtp_small_shape_flow` now supplies the real
   `prepare_reuse` helpers and package context to the extracted `forward`
   (the AST harness drops module imports); `impl.py` in-function relative
   imports became absolute, matching the existing in-function import style —
   no semantic change. The balanced-schedule clone regained the 3-line D256
   guard comment missing from `attention_cv_fast_balanced.cpp` since 729baa5.
3. Static audits: three experiment tools now record cleanup outcomes instead
   of silently swallowing `ProcessLookupError`/`OSError`; the CPU-mirror audit
   was extended to a per-function sanctioned table (each entry must carry an
   inline non-CPU rejection or a builder-validated CPU-mirror operand) with
   the `OSCAR_C16_BREAKDOWN_DIR`-gated diagnostic module explicitly exempt;
   `setup_cannbot_tools.sh`'s two AGENTS.md snapshot/restore `cp` lines are
   the only sanctioned copies (root-AGENTS.md governance), all other `cp`
   stays banned; archive-trace headers were batch-added to the 40 files the
   header audit covers.
4. Stale expectations updated to the current frozen contracts (APC off,
   explicit 16384 budget, sink1024/recent2048 geometry, v4 official gate,
   retired whole-prefill scheduler rewritten as retirement guards, explicit
   BF16/physical-page rejection ordering, synthetic `Qwen3_5` model fixtures
   for argv-level tests, `Qwen3_5ForCausalLM` in the plog fixture config).
5. Real-machine evidence tests (17: 2026-10-09 AISBench attachment, CAModel
   instruction dumps, 2026-09-30 LongBench logs/traces) now carry
   `skipif` guards naming the absent artifact — they were never recoverable
   from git and remain runnable on the machine that holds the evidence. These
   are skips, not passes. The host-reproducible packaging receipt was
   regenerated as `reports/request_window_member_pipeline_packaging_20261025.json`
   (deterministic source inventory; no device claim) and the registration test
   compares against it.
6. Compiler-dependent host checks select a canary-verified toolchain
   (`tests/host_cpp.py`, g++ preferred); on this machine g++-13 passes and the
   broken-headers clang++ is skipped over, so no test was skipped for the
   compiler.

Final full-suite result (same interpreter/env as above):
2767 passed, 157 skipped (140 baseline opt-outs + 17 evidence guards),
0 failed, 0 errors, 29 subtests passed. Session logs:
`/tmp/opencode/cleanup-run1.log`, `/tmp/opencode/cleanup-run2.log`.

This cleanup verifies host-side contracts only. It is not NPU, graph, model
quality or performance acceptance, and the 17 evidence-guarded tests must not
be reported as passing on any machine that lacks the original artifacts.
