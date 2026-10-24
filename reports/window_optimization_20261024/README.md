# A2 exact-window optimization continuation

Target: Ascend 910B/A2, explicit `ascend910b4`. Local compiler/CPU SDK: CANN
9.3; this is not a target CANN 9.1 or NPU qualification. Archive references:
#34/#36/#126/#127–129/#145/#164 and startup D.4 raw timing log.

The inherited working tree contained three independent changes. Component
slabs for separate snapshots and retention of exact BF16 tiles are retained.
The unfinished head-major migration was removed: it changed a page-stride ABI
to a head stride, did not migrate the frozen aligned writer/readers, retained
the old DMA row gap, and incorrectly derived padding page bases. The original
working patch was saved to `/tmp/oscar_window_inherited.patch` before edits.
All K/V views retain `[page,row,head,D]`; separate tags alone are contiguous.

The v4 generator now publishes the retained exact BF16 tile after unchanged
FP32 finite checks. Only INT2 reconstruction performs the existing BF16 RNE
publication. BF16 zero initialization covers tails and invalid rows; redundant
full FP32 scratch initialization is removed because scratch is only read after
each live-row conversion. On the target's single KV head per rank, a valid
window run uses one contiguous DMA burst. Multihead runs keep the original
interleaved DMA stride. Tag filtering, physical128/ring splits, finite-check
ordering, all DMA ownership fences, FP32 online state/LSE/merge, and final
inverse rotation remain intact. No workspace, capacity, timer, codec,
calibration, argv, MTP/APC policy or acceptance-tolerance change is introduced.

These changes reduce work in D.4's fused attention path, without restoring
full history. They do not remove the intrinsic extra exact-window work or
the lower cache capacity at 1024/2048. No end-to-end speed claim is made.

Validation:

- Both `build/window-device` and `build/official-cpu` compiled and linked with
  `cmake --build <directory> --parallel 96`. The device build covers generated
  q1/q4/C4/C16 readers; it is a narrow kernel-library build, not a complete
  Torch extension build. Logs: `device-build.log`, `cpu-build.log`.
- Combined focused host gate: **309 passed**, `pytest.log`. It covers native
  padding/separate layouts, multihead page strides, frozen kernels and launch
  arguments, exact BF16 bit patterns, generated source identity, v4 dispatch,
  lifecycle probes and frozen references.
- Extra tests ran as **13 concurrent module processes**, one per selected
  file, with no shared pytest cache. See `parallel-tests/summary.json`.
  Twelve modules pass; `test_probe_aligned_attention.py` has three unchanged
  legacy assertions expecting v3 defaults (`striped_fp32_v2`, aligned reader
  and aligned gate), whereas current candidate defaults select v4. These are
  recorded as failures, not counted as passes or hidden by changing defaults.
- Actual SDK CPU numerical cases and exact return codes are in
  `summary.json` and each case's `summary.json`. Independent v4 goldens are
  computed before execution; the harness checks writer bytes, query copies,
  prepare metadata, partials/LSE, FP32 merge, status, immutable inputs and GM
  guards. Early singlehead fixtures incorrectly kept twelve query heads and
  were rejected before execution; corrected fixtures use six query heads per
  KV head. Both first failures are retained. The inherited C16 matrix timed
  out at 180 seconds; no full C16 CPU pass is claimed here.

Numerical checks can be reproduced using
`csrc.experiments.official_math_20261021.fixture make q4 <fixture> --kv-heads 1`,
then `build/official-cpu/oscar_official_decode_cpu q4 <fixture> <golden> 0 prepare-only`,
the fixture module's `golden` action, and the same binary without `prepare-only`.
The decoder's existing `--fault` fixtures also cover the q1 error domain.

`log_inventory.json` records every top-level supplied log. The explicitly
labeled 64/256 logs have median API-task times of 897.69 and 890.20 seconds;
`bf16_acc.log` has 835.47 seconds. These are client task times, not device
kernel times. No supplied log labels a 1024/2048 run or provides service device
timers/preemption evidence, so the reported roughly 25-minute large-window
run remains user evidence rather than an independently attributed regression.

The fixed candidate entry selects these regenerated v4 kernels automatically:
`git pull --ff-only && bash scripts/install_serve.sh --variant candidate`.
Validation was performed on the uncommitted worktree in the existing branch;
the optimization and compact evidence are now included in the delivery commit.
Large binary fixtures and detailed local build/execution logs are not committed.
No remote was updated.
The configured origin differs from the historically authorized GitCode URL.
NPU completion, capture/replay, LongBench quality and speed remain unverified;
no device connection or performance run was made.
