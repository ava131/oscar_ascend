# Historical OSCAR + SparsePC integration record (2026-11-27)

This document records the earlier implementation discussed in archive #178,
including its configuration and observations. The clean rebuild uses independent
feature switches, rank-confirmed checkpoints and a private BF16 window.
The [current README](../README.md#oscar-与-sparsepc-联合部署) describes its launch procedure.

The `codex/oscar-sparsepc` branch starts from the committed OSCAR performance
snapshot `fb1a507882009f884ea81ae79e213b49d5ded971`. `configs/target.json`
adds independent requested `enable_oscar` and `enable_sparsepc` booleans. Both
remain requested in this branch's target. Under the current accuracy
protection policy, OSCAR-on means effective sparsePC-off: no additional sparse
retention, planner, lookup wrapper or allocation predictor wrapper is installed.
Missing fields in older configurations preserve OSCAR-on/sparsePC-off behavior.
See the README for requested/effective modes and the unchanged candidate command.

## 2026-11-27 accuracy correction

The user reported accuracy **59.84** on this branch versus **61.5** on the
OSCAR performance branch under the same protocol. No prediction-level logs
were provided for causal attribution. The current repair restores the
`fb1a507` OSCAR checkpoint behavior whenever OSCAR is enabled, while preserving
the requested flags and explicitly reporting effective sparsePC-off through
`SPARSEPC_POLICY additional_retention=0 reason=accuracy_baseline_protection`.
This is a baseline-restoration policy, not measured recovery to 61.5.

A read-only CPU reproduction confirmed a distinct integration defect:
`Scheduler._request_remaining_blocks`, a capacity-accounting query, triggered
the sparse pressure callback outside `allocate_slots`. Nine optional GDN page
references became zero and native free pages changed from 77 to 80, despite
no allocation. The predictor now remains pure outside an explicit allocation
scope, including zero-reservation allocations; native same-step admission
barriers are not interpreted as reclaimable capacity pressure. This defect
can change later cache hits/recomputation, but does not establish the cause
of the full 1.66-point reported accuracy difference.

Hash publication was also previously described too strongly as committed
device state. Native `cache_blocks` can run before forward. A native-manager
CPU check with three 2304-token prefills and 2400 q4/accepted1 decode steps
found no later running-page alias among nine retained GDN pages and returned
all 199 usable pages after cleanup. This only verifies host ownership;
it does not verify conv/SSM tensor values or BF16 recomputation equivalence.

The standalone sparse-only mode remains available for `enable_oscar=false`
and `enable_sparsepc=true`, with its limitations below. Independently
installed reference sparsePC entry points are excluded from launch environments;
already-imported reference plugins cause an explicit failure rather than
allowing conflicting patches.

## Reference and implementation boundary

The placement algorithm is attributed to the read-only reference
`references/vllm-ascend-sparsepc-plugin`, commit
`a3df5010b02d91ca2facd480f5a1cfe579b29c6f`, under Apache-2.0. The integrated
runtime does not import or auto-install the reference package: that package's
all-mode snapshot/restore assumptions do not match the deployed native align
state protocol.

In sparse-only mode, the adapter preserves native FULL/GDN allocation, hash publication, hit
lookup, EAGLE/MTP trimming, state commit, graph dispatch and restore. It adds
optional references to already published GDN pages at actual joint aligned
prefill endpoints. It never creates an intermediate checkpoint, copies a
device tensor, changes a native chunk boundary, or declares a hit from a
planned position. Existing OSCAR terminal checkpoint references remain
independent.

The default histogram strategy records 100 positive native hits and observed
published endpoints. A one-time independent CPU subprocess solves the
reference expected-recompute objective subject to those candidate endpoints
and a maximum of 16 selected positions. The constrained interval-DP solver
is checked against exhaustive subset enumeration. The warmup adds no optional
references. Solved positions can retain future real publications; they do not
create resident data. Fixed-interval selection is also available, rounded up
to the actual native joint alignment. No input-length-based implementation
selection is introduced.

Optional ownership is limited to 16 checkpoints per request and 1 GiB per
rank of unique native-page capacity. One physical page is charged and touched
once even when multiple requests share it. The conservative page charge is
the sum of configured native tensor bytes divided by the pool block count.
Admission pressure releases optional owners before native preemption, and
the predictor is recomputed when refcounts change; reserved blocks are
included in the per-step pressure check. Native/legacy owners are preserved.
Completion, cancellation, preemption and unregister release the optional
owners. Re-registering after cleanup creates a live replacement.

The scheduler thread exclusively owns the histogram, retained-page maps and
planner lifecycle. The CPU subprocess receives a snapshot via a temporary
input file and returns only at most 16 positions; it never shares mutable
runtime state or imports torch/NPU. Polling does not wait for unfinished
planning. Unregister/exit closes or terminates the child and is idempotent.

## 2026-11-27 host validation

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 /home/luxinliang/miniconda3/envs/llm_deploy/bin/python \
  -m pytest -q tests/test_sparsepc_plugin.py tests/test_sparsepc_retention.py
```

Result: **41 passed**. Added regressions execute the milestone checkpoint
wrappers as an independent behavior comparator, verify combined-mode absence
of sparse planner/lookup/predictor hooks, preserve the actual native accounting
query's nine references/77 free pages, cover zero-reservation allocation scope,
and prevent reclaim on native same-step admission barriers. These checks do
not substitute for a model-quality or performance result.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 /home/luxinliang/miniconda3/envs/llm_deploy/bin/python \
  -m pytest -q tests/test_sparsepc_plugin.py tests/test_sparsepc_retention.py \
  tests/test_plugin.py tests/test_prefill_state_contract_hooks.py \
  tests/test_prefix_checkpoint_integration.py tests/test_prefix_checkpoint_retention.py \
  tests/test_prefix_checkpoint_lifecycle.py tests/test_prefix_checkpoint_audit.py \
  tests/test_runtime_native.py tests/test_prefill_state_performance_protection.py
```

Result: **277 passed in 26.22 seconds**. After strengthening the native
accounting-query regression to require more blocks than currently free but
no more than total pool capacity, that test was rerun and passed. This ensures
the purity regression is not accidentally satisfied only by the separate
native admission-barrier guard. These suites overlap the 41-test group.

## Historical 2026-11-23 host validation

All commands below were run locally with:

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
PYTHON=/home/luxinliang/miniconda3/envs/llm_deploy/bin/python
```

`TORCH_DEVICE_BACKEND_AUTOLOAD=0` is a host-test setting: this environment has
both CUDA torch and an NPU backend entry point, whose automatic simultaneous
loading otherwise fails before test collection. It is not a deployment
requirement or an NPU execution result.

```bash
$PYTHON -m pytest -q tests/test_sparsepc_retention.py \
  tests/test_prefix_checkpoint_retention.py tests/test_sparsepc_plugin.py
```

Result: **37 passed**. Coverage includes exhaustive constrained placement,
real CPU planner subprocess, warmup invariance, fixed-interval alignment,
shared-page deduplication, multi-GDN atomic budget enforcement, 16-checkpoint
limit, hash/null/missing/ownership rejection, native and OSCAR geometry,
pressure/release/re-register lifecycle, the four plugin modes, and existing
native checkpoint turnover. One new test runs the actual referenced native
coordinator/manager/pool/hash methods: three actual joint endpoints retain
nine GDN pages, native EAGLE lookup remains authoritative, and all 99 usable
pool pages return after request/optional ownership release. These are host
ownership checks, not tests of device tensor values.

```bash
$PYTHON -m pytest -q tests/test_serving_features.py \
  tests/test_serving_variants.py tests/test_install_serve.py \
  tests/test_compile_cache.py tests/test_calibration_processes.py \
  tests/test_deploy_launcher.py tests/test_deploy_bf16.py \
  tests/test_prefix_caching.py tests/test_mamba_precision_config.py
```

Result: **204 passed**. The 60 feature-configuration tests were also rerun
after the final deployment exception-handling adjustment and passed.

```bash
$PYTHON -m pytest -q tests/test_observe_serve.py tests/test_service_workflow.py \
  tests/test_serving_statistics.py tests/test_profile_native.py \
  tests/test_profile_recovery.py tests/test_profile_comparison.py
```

Result: **87 passed**. Service-related tests use mocks/fake HTTP; no model
service or NPU was started. `git diff --check` passed.

Final cross-feature rerun:

```bash
$PYTHON -m pytest -q tests/test_sparsepc_retention.py \
  tests/test_sparsepc_plugin.py tests/test_serving_features.py
```

Result: **95 passed in 2.82 seconds**. These overlap earlier groups and are
not added together as a unique-test count.

```bash
$PYTHON -m pytest -q tests/test_sparsepc_plugin.py tests/test_plugin.py \
  tests/test_prefill_state_contract_hooks.py tests/test_prefix_checkpoint_integration.py \
  tests/test_prefix_checkpoint_retention.py tests/test_prefix_checkpoint_lifecycle.py \
  tests/test_prefix_checkpoint_audit.py tests/test_runtime_native.py \
  tests/test_prefill_state_performance_protection.py
```

Result: **250 passed in 25.01 seconds** (overlapping focused host tests).
The broader selection also ran `tests/test_prefill_state_numeric.py` (5 tests)
and `tests/test_align_prefill_state_contract.py` (13 tests); these **18 tests
failed because required read-only reference files are absent**:

- `references/vllm-ascend/tests/e2e/nightly/single_node/ops/singlecard_ops/test_recurrent_gated_delta_rule.py`
- `references/vllm/vllm/v1/attention/backends/utils.py`

Those tests are not recorded as passes and remain an explicit validation gap;
the reference tree was not altered to bypass them.

## Actual OSCAR execution evidence

The default terminal output now distinguishes requested configuration from
observed execution. It adds no device readback, event timing, synchronization,
native-source scan, or new checksum pass.

- `OSCAR_RUNTIME_IDENTITY` appears once per worker process at its first
  observed attention return, possibly during warmup. It reports loaded Python
  module paths, the extension/kernel paths and hashes already verified by the
  existing loader, and PT path/model fingerprint/schema recorded after the
  existing artifact validation. PT content hashes are explicitly `unavailable`
  when not retained by that loader. Missing loaded identities remain unknown.
- `OSCAR_EXECUTION` records the actual selected CV operator or
  `torch.ops.npu.npu_fused_infer_attention_score` after the attention route and
  its guards return. Fields include `route`, `stage`, `draft_index`, and an
  observed representative layer/token shape. For current-only batches,
  `batch_prefix_tokens` is the earlier batch segment processed separately,
  **not** a prefix-cache hit length; `fresh_tokens` describes the fresh segment.
- `eager_dispatch_return`, `graph_capture_return`, and `graph_replay_return`
  are distinct events. Successful capture associates observed operators with
  that wrapper, native batch descriptor, and graph identity. Replay reports
  that manifest or `manifest=unknown`; configuration cannot create a manifest.
  Failed capture publishes no successful graph record or manifest.
- Dummy warmup produces no eager-serving or replay record. Its actual capture
  can establish a manifest, marked `dummy_origin=true`, without suppressing the
  first live replay. Execution logs are representative evidence, not per-request
  or per-layer counts.
- Each rank emits at most **16 execution records**, with at most **4 setup
  records**, then one `OSCAR_EXECUTION_SUPPRESSED` notice. Graph-manifest storage
  is capped at 128 descriptors and 32 distinct operator names per manifest;
  truncation is explicit. Once the execution limit is reached, subsequent
  hot-path calls skip serialization and graph evidence collection.

Illustrative field excerpts, **not hardware observations**:

```text
OSCAR_EXECUTION {"event":"eager_dispatch_return","operator":"torch.ops.npu.npu_fused_infer_attention_score","route":"current_only","stage":"prefill","device_completion":false}
OSCAR_EXECUTION {"event":"graph_replay_return","operators":["attention_cv_official_decode_out"],"manifest":"observed_capture","device_completion":false}
```

Every execution record carries `evidence=host_call_returned` and
`device_completion=false`. Operator return, graph capture return, and replay
submission are not proof of device completion, model quality, or speed.
The existing timer implementations and telemetry state are unchanged.

Host verification after the dummy-replay correction:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 "$PYTHON" -m pytest -q \
  tests/test_runtime_evidence.py tests/test_sparsepc_prefix_numeric.py \
  tests/test_device_timing.py tests/test_plugin.py tests/test_telemetry.py \
  tests/test_current_only_dispatch.py tests/test_official_runtime.py \
  tests/test_center_runtime.py
```

Result: **75 passed in 2.85 seconds**. Tests exercise actual host dispatch
fixtures, failed attention/capture, unknown/replaced graphs, dummy capture and
replay followed by live replay, log/manifests limits, and identity collection
without file reads. AST comparisons against `fb1a507` establish that attention,
current-only and rotation preparation differ only by evidence imports/calls;
the existing inner graph-timer functions are unchanged.

The final combined selection (`test_runtime_evidence`, `test_plugin_isolation`,
`test_serving_features`, `test_sparsepc_plugin`, `test_sparsepc_retention`)
passed **128 tests in 3.99 seconds**. The separate numeric witness passed **1
test in 1.44 seconds**, giving **129 disjoint final targeted passes**. These
overlap other reported groups and must not be added to them.

An expanded run also encountered six preexisting fixture failures in
`tests/test_bf16_runtime_dispatch.py`: both cases of
`test_natural_bf16_rv_is_cached_during_workspace_reservation_without_changing_writer`
and the four cases of `test_missing_bf16_capability_fails_before_npu_initialization`.
They disable official math but leave the candidate finite fastpath enabled.
Executing the unchanged `fb1a507` runtime, serving-variant source, and target
config with those same fixture overrides reproduces all six
`OscarReadinessError: cluster finite fastpath requires official BF16 math`
failures before the edited rotation-identity seam. They are not reported as
passes, and runtime validation was not relaxed.

### Numerical witness and its limits

`tests/test_sparsepc_prefix_numeric.py` uses the existing independent v4
oracles and unchanged scheduler splitter. A 32768-token prompt under the
16384-token budget starts with 16128 fresh tokens when cold; a valid aligned
2304-token prefix hit also schedules 16128 fresh tokens. At absolute query
position 4608, the cold route uses exact current values while the warm route
has 1984 INT2 history rows outside the unchanged sink64/recent256 window.

With D256 rotated rows repeating `[-3,-1,0.5,3]`, zero query, identity inverse,
unchanged K/V clipping `.96/.92`, and FP32 metadata mode0, the existing codec
maps historical `0.5` values to `1.0`. The sampled output changes from **0.5
to 0.71484375** in 64 dimensions; maximum absolute difference is **0.21484375**,
while LSE is identical. Zero query gives exact uniform weights, avoiding an
assumption about closed native-FIA internal probability rounding.

This proves that valid additional reuse can change attention through its
lossy-history route even with correct state ownership. It does **not** identify
the cause of the reported 59.84 versus 61.5 model scores, establish final-logit
changes on that dataset, or show that the protective policy restored 61.5.

## Acceptance boundary

No agent NPU connection, hardware build, graph capture/replay, model-quality
run or performance experiment was performed for these changes. The original
2026-11-23 host-only work added no true-device incident; the later user-reported
accuracy regression is now recorded separately in archive #178. Host tests
do not prove model accuracy recovery or unchanged end-to-end speed. Those
claims remain pending the user's hardware evidence under the existing frozen
quality and performance criteria; tolerances were not widened.

This implementation is sparse retention over existing native endpoints,
not a rewrite of native GDN allocation or arbitrary-position state capture.
Its hit benefit depends on the endpoint distribution and cache workload.
