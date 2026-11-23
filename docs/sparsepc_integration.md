# OSCAR + sparsePC integration record (2026-11-23)

The `codex/oscar-sparsepc` branch starts from the committed OSCAR performance
snapshot `fb1a507882009f884ea81ae79e213b49d5ded971`. `configs/target.json`
adds independent `enable_oscar` and `enable_sparsepc` booleans. Both are enabled
in this branch's target; missing fields in older configurations preserve
OSCAR-on/sparsePC-off behavior. See the README for the four service modes and
the unchanged candidate launch command.

## Reference and implementation boundary

The placement algorithm is attributed to the read-only reference
`references/vllm-ascend-sparsepc-plugin`, commit
`a3df5010b02d91ca2facd480f5a1cfe579b29c6f`, under Apache-2.0. The integrated
runtime does not import or auto-install the reference package: that package's
all-mode snapshot/restore assumptions do not match the deployed native align
state protocol.

The adapter preserves native FULL/GDN allocation, hash publication, hit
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

## Host validation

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

## Acceptance boundary

No NPU connection, hardware build, graph capture/replay, model-quality run or
performance experiment was performed for this integration. No new true-device
incident was added to the historical incident archive. Source/runtime
isolation protects the OSCAR-only path, but host tests do not prove the
combined mode has unchanged model accuracy or end-to-end speed. Those claims
remain pending the user's hardware evidence under the existing frozen
quality and performance criteria; tolerances were not widened.

This implementation is sparse retention over existing native endpoints,
not a rewrite of native GDN allocation or arbitrary-position state capture.
Its hit benefit depends on the endpoint distribution and cache workload.
