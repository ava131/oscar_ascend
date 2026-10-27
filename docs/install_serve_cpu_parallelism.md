# Direct-launch CPU parallelism

`bash scripts/install_serve.sh --variant candidate` automatically selects:

- **CANN build:** one compilation job per available logical CPU, replacing
  the build helper's eight-job default for this entry point. CPU affinity and
  visible cgroup v2 quotas (including ancestors) are respected; conventional
  cgroup v1 root CPU quotas are also checked. Compilation memory requirements
  still depend on the source files being compiled concurrently.
- **Worker startup:** available CPUs divided by TP × DP (TP=4, DP=1 by
  default). An explicit `OMP_NUM_THREADS` is respected unless `--cpu-threads`
  overrides it for startup only.
- **Request processing:** the original worker PyTorch thread count is restored
  after each startup RPC, including on exceptions. No request-method thread
  hook, OMP/BLAS environment override, CPU affinity override, or inter-op pool
  change is installed. With no explicit OMP setting the launcher retains its
  existing one-thread default.

Optional overrides:

```bash
bash scripts/install_serve.sh --variant candidate --build-jobs 32 --cpu-threads 16
bash scripts/install_serve.sh --variant candidate --plan
```

`--cpu-threads` applies inside NPUWorker `init_device`, `load_model`,
`determine_available_memory`, `initialize_from_config`, and
`compile_or_warm_up_model`. It is **not** a persistent serving thread count.
The parent/EngineCore thread pools keep their existing defaults, following
archive #84/#166's fork/thread-pool lessons. Standalone rotation calibration
with OSCAR disabled retains its existing thread policy.

## Graph-mode constraint

TorchDynamo guards the thread count. Native runner `_dummy_run`, `profile_run`,
and `capture_model` therefore temporarily use the original serving count even
inside a boosted startup RPC. This preserves compilation/request consistency;
the surrounding initialization and warmup orchestration can use more CPUs.
It does not parallelize NPU execution or promise faster graph capture.

The effective policy is printed as `CPU_PARALLELISM` and included in `--plan`
and the run status JSON. Worker startup logs show phase, PID, boosted thread
count and the count to restore. Missing required native lifecycle methods fail
at hook installation rather than silently leaving an incomplete policy.

## Validation

Host tests cover build/exec propagation, TP4 sizing, overrides, affinity/quota
limits, real PyTorch thread restoration on success/failure, runner graph seams,
and a CPU TorchDynamo compile followed by a request without recompilation.
Native NPU initialization, graph capture/replay and startup speed remain
unmeasured; these host tests are not device acceptance evidence.

Local result: **42 passed** (`test_startup_threads.py`, `test_install_serve.py`,
`test_plugin.py`, `test_stable_launch_frozen.py`). Shell syntax and
`git diff --check` also passed. No CANN rebuild or device run was performed.
