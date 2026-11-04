# Direct-launch CPU parallelism

## Next-round requirement (2026-11-04; documentation only)

The user reports that execution and each diagnostic/test round take too long.
For the **next round**, use multithreading wherever independent debugging,
testing and analysis work can run concurrently, and use as many available CPU
cores as practical. Prioritize **warm-up and vLLM startup**. CPU-bound Python
work may use processes when threads cannot exploit multiple cores.

This instruction is recorded now; implementation is deferred to the next
round. No executable code, launch configuration, environment variables,
running services or tests are changed by this documentation update.

| Stage | Required policy for the next round |
| --- | --- |
| Debugging, testing, analysis, saved-evidence processing | Parallelize independent tasks and use the effective available CPU budget. Avoid repeated scans, parsing or hashing of identical inputs within a round. |
| Build, model loading, worker initialization, startup and warm-up | Aggressively use available cores for work that can safely run concurrently. Audit the diagnostic entry as well as direct launch; do not assume the existing direct-launch hook covers every path. |
| Request processing, including diagnostic requests | Follow vLLM's native default thread policy under the same environment. Restore startup-only boosts before requests; keep request scheduling, batch/token budgets and the diagnostic request protocol intact. |

Discover usable cores from affinity and container quotas, rather than a
hard-coded count or the host's total CPU count alone. Coordinate the total
budget across TP workers, simultaneous containers and nested OMP/BLAS/PyTorch
pools so parallel work uses the cores effectively without multiplying the
same whole-machine allocation per worker. Account for memory pressure.

The implementation pass should:

1. Inspect existing phase logs to locate repeated startup, warm-up and CPU
   analysis costs, then parallelize independent work and reuse valid saved
   inputs/results. Preserve fresh restarts where repeatability controls need
   them and serialize conflicting NPU resource ownership.
2. Scope thread increases to preparation/startup/warm-up, restoring the native
   request settings on success and failure. Audit blanket single-thread
   debugging settings rather than carrying them across the entire workflow.
3. Keep graph compilation/capture compatible with the thread settings used
   for request execution. Parallelize surrounding work; do not retain an
   incompatible warmed graph or keep a startup thread override during requests.
4. Validate parallel/serial result consistency, thread restoration, graph
   reuse, cleanup and resource limits. Use existing phase timestamps to assess
   startup/warm-up and total-round savings; do not claim a speedup before it is
   measured. Keep the one-script, Git-delivered diagnostic workflow.

### Batched checks, Git delivery and manual copy-back

In the next round, check multiple relevant areas and their interactions in one
invocation. For comparisons, collect both revisions/environments through the
same entry point. Plan the batch before asking the user to run it, minimizing
one-check-at-a-time commands and repeated manual exchanges.

Provide one maintained script entry point with a short run command. Commit
and push that script and its supporting scripts to this repository so the user
can obtain them with `git pull`. Do not require hand-copying temporary Python
programs or disguising multiline programs as a one-line command.

Every test or diagnostic command handoff, including reproduction commands,
must explicitly state **CPU-only, NPU, or CPU + NPU** and **one container or
multiple containers** immediately beside the command. Identify the container
or its role and how many times to run the command in each. For multiple
containers, state whether to run sequentially or concurrently, accounting for
shared physical devices and CPU resources. Do not leave the user to infer
these instructions from the script name or earlier messages. Reading saved
NPU evidence on CPU is CPU-only; starting or invoking an NPU model must be
labeled as requiring NPU. If complete shared evidence makes one execution
sufficient, say explicitly that either eligible container can run it once
and that running it in both is unnecessary.

The user may not know which container corresponds to which revision. Container
execution order must not affect correctness or require the user to identify
an old/new environment. Prefer the same command in each container, once per
container, **in either order**. Scripts must identify and pair results using
recorded service revisions, build/PT/config identities and shared evidence,
not execution position, timestamps or user-supplied old/new labels. Report
missing, duplicate or incompatible evidence explicitly rather than guessing.
When shared NPUs require sequential execution, say: “Either container first;
after it finishes cleanup, run the other.” This resource constraint does not
impose an old-before-new ordering. A later run may see more shared results;
that changes available comparison coverage, not environment identity.

Both physical NPU groups **0,1,2,3 and 4,5,6,7 were used in historical runs**.
Device IDs do not identify an old/new container, service revision, build or PT
arm, and must not determine evidence pairing, comparison eligibility or
container execution order. A different device group alone does not invalidate
otherwise comparable evidence; verify the recorded revision/build/PT/config
and protocol instead. Retain actual device IDs for provenance, resource checks
and cleanup. Decide resource conflicts from current physical allocations, not
historical old/new labels. This records historical usage, not a numerical
equivalence result for the two groups; explicit device configuration and
validation still apply. This clarification changes documentation only.

Use a shared directory to copy data and logs between containers. Its location
varies by user and container; the same shared storage may have different mount
paths in different containers. If a path or mount mapping is unknown, or the
environment changes, the agent must ask the user **in conversation before
delivering the run command**. Reuse paths already supplied for the same
confirmed environment without asking again. The agent must insert each
container's actual path as a correctly shell-quoted `--shared-dir` argument
in the complete copy-paste command, including `git pull --ff-only` when
delivering repository updates. Do not hand off a placeholder for the user to
fill in or ask for directory input after the script starts.

Scripts must receive the path as an explicit command-line argument. The next
implementation must reject missing or invalid paths with a clear error and
nonzero exit code, without an interactive fallback. Never hard-code, guess,
or default to a historical user's shared directory.
Sharing files between containers does not imply access from outside the real
machine; the manual copy-back limit below still applies.

The real machine's outbound transfer is manual copy/paste, limited to
**65,535 characters**. Budget the entire requested copy-back block, including
labels, newlines and results from both environments when requested together,
within that limit. Use few lines, such as one compact summary per phase;
deduplicate repeated failures and keep full arrays/logs/tracebacks on disk.
Include run/revision/artifact identities, check coverage, failure or missing
evidence status, key comparisons and report paths. Summarize overflow with
counts and representative examples rather than silently truncating failures
or asking for many separate pastes. Save the compact summary as well as full
reports so it can be recovered without rerunning the checks.

These are next-round delivery requirements only. This round changes no
scripts, executable code or current execution.

Follow-up implementation (2026-11-04): the user subsequently requested a run
command for the next check. The saved-question `--inspect-questions` mode now
batches CPU evidence inspection with an affinity/quota-sized process pool
and bounded copy-back summary. Its original omitted-argument prompt is
superseded by the latest delivery requirement above. The initial clarification
was documentation only; the subsequent `--score-breakdown` delivery removes
the omitted-argument interactive branch. `--shared-dir` is now required and
omission fails without reading stdin.
See the
[run command and scope](accuracy_regression_20261031.md#one-command-saved-question-audit-2026-11-04).
This does not implement or measure further startup/warm-up acceleration.

The returned `055358.703766Z` score breakdown used 20 workers on a machine
reporting 192 available CPUs, processing the twenty historical runs. A worker
count alone does not establish wasted capacity or startup performance; useful
concurrency depends on the independent work and its memory/I/O cost. The
subsequently authorized [completion diagnostic](accuracy_regression_20261031.md#completion-controls-delivery-2026-11-04)
now reuses the verified CPU audit, combines five question categories, and
reduces model startups to three per container. Independent evidence reads and
streaming hashes use task/CPU-bounded thread pools. This reduces repeated
work; it is not a measured total-round speedup or a replacement for independent
restart controls. Startup/warm-up thread changes remain deferred because the
historical native arm does not install the OSCAR startup worker hook; the new
mode rejects an inherited override that would boost only the PT arms.
Before a future delivery, verify native and PT arms receive the same startup
policy and restore native request settings, then provide the supported mode
and confirmed shared-directory argument together in one executable command.

The following sections describe the earlier direct-launch implementation and
its evidence, not completion of this broader next-round requirement.

## Existing direct-launch behavior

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
