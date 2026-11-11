# OSCAR prefix offload with Ascend Store and Memcache

> November 10 update: the `install_serve.sh --kv-offload-host-gib 160`
> profile now selects single-node `host_shm` and a connector-managed file tier
> at `/home/kvcache_lxl`. See [startup and file-tier guide](host_shm_startup_20261110.md)
> for the hugepage mount, generated configuration, capacity accounting and
> validation boundaries. Historical RDMA-only requirements below describe the
> initial integration; they do not apply to this new launcher profile.

This optional integration keeps reusable OSCAR prompt checkpoints in host DRAM
after their NPU pages can be evicted. It uses the native Ascend Store Memcache
backend through `OscarAscendStoreConnector`, with the existing native scheduler
and the same `scripts/install_serve.sh` launcher. The default `configs/target.json`
keeps offload disabled. The five Ascend910B4/A2 simulator cases below passed.
Real NPU transport, graph replay, model quality, and serving performance remain
unverified for this integration.

Archive basis: #37–49 (state and page ownership), #127/#128 (physical pages,
GDN states, and metadata128 are distinct), #157/#163 (MTP and true prefill
semantics), #171 (prompt GDN checkpoint retention), and #174 (local checks do not
establish model quality).

## One-time setup and explicit memory budget

The target machine needs the stock Memcache/MemFabric dependencies and a running
Memcache MetaService, including its configuration-store endpoint. MetaService is
required even when the DRAM tier and inference workers are on the same machine.
The initial API integration assumes Memcache and MemFabric **1.3.0**; upstream
documents a minimum of 1.3.0. This is an API/dependency pin, not a claim that these
packages were installed or tested on the target machine. Use matching packages
for the existing architecture and software stack, following the
[official Ascend Store guide](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/kv_cache_pool_ascend_store.html).
The wheel names are `memcache_hybrid` and `memfabric_hybrid`; provision the pinned
versions rather than an unbounded latest-version install. See the
[official wheel installation instructions](https://github.com/Ascend/memcache/blob/master/doc/install_whl.md).
Do not upgrade vLLM or CANN as part of this setup.

The launcher does not install arbitrary backend versions or start MetaService.
Provision these once, then supply the actual stock configuration paths. Backend
initialization and registration run as part of normal service startup; failures
are visible in the terminal and prevent a false `READY` result. No extra diagnostic
command or startup inference probe is required.

The official file-based MetaService entrypoint is `MetaService.main()`. With the
actual `MMC_META_CONFIG_PATH` already set, run it in a separate managed process:

```bash
python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
```

This follows the [official MetaService startup example](https://github.com/Ascend/memcache/blob/master/example/benchmark/start_meta_service.py).
Keep that service running while the inference engine uses the pool.

`host_pool_gib` is the **total TP4 Memcache DRAM pool budget**, not a per-worker
value and not a bound on all service-process RAM. It must be a positive integer
multiple of four. Each worker receives one quarter; choose this budget from the
machine's available RAM after reserving memory for weights, workers, OS, and other
services. There is no guessed default.

The supplied `mmc-local.conf` must contain these stock fields:

```text
ock.mmc.meta_service_url=tcp://<actual-meta-host>:<actual-meta-port>
ock.mmc.local_service.config_store_url=tcp://<actual-config-store-host>:<actual-port>
ock.mmc.local_service.protocol=device_rdma
ock.mmc.local_service.dram.size=<host_pool_gib / 4, in bytes or GiB>
ock.mmc.local_service.max.dram.size=<the same per-worker limit>
ock.mmc.local_service.storage.enabled=false
```

The placeholders above are not runnable settings. The validator rejects a DRAM
allocation that differs from the explicit budget. Keep stock HBM pool allocation
disabled; this tier is host DRAM. If an `mmc-meta.conf` path is supplied, its
`ock.mmc.meta_service_url` and `ock.mmc.meta_service.config_store_url` must match
the local configuration. Endpoints and credentials are provisioned by the operator,
not invented by OSCAR.

## Configure once, use the existing launcher

Add the following object to the target configuration, replacing both placeholders
with the chosen budget and existing local configuration file:

```json
"oscar_kv_offload": {
  "enabled": true,
  "host_pool_gib": null,
  "memcache_config_path": "/REPLACE/with/actual/mmc-local.conf"
}
```

`null` deliberately fails validation until replaced. An optional
`memcache_meta_config_path` points to the actual `mmc-meta.conf`; an optional
`namespace` adds a deployment-specific identity component. Model/PT/layout identity
checks still apply. Instead of JSON paths, omit the path fields and set
`MMC_LOCAL_CONFIG_PATH` and, when needed, `MMC_META_CONFIG_PATH` in the launch
environment.

After editing the target once, the normal command is unchanged:

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate
```

For a separate configuration, edit the full
[`configs/offload_memcache.example.json`](../configs/offload_memcache.example.json)
template, retain the existing model/device settings appropriate to this deployment,
and pass its path:

```bash
bash scripts/install_serve.sh --variant candidate --config configs/offload_memcache.example.json
```

The template intentionally contains no usable RAM budget or backend path until
edited. Alternatively, `--kv-offload-host-gib <TOTAL_GiB>` supplies the explicit
budget and enables offload; it still requires the actual MMC configuration via
the target or environment. `--rear-cards` remains available as before. Explicit
offload enables prefix caching; `--no-enable-prefix-caching` conflicts and fails.
The normal no-offload launch keeps its existing APC policy and arguments.

Configuration is normalized once into the effective target used by build phases
and the foreground service: custom connector, `kv_both`, Memcache backend,
asynchronous non-layerwise loads, prompt-checkpoint saving, no decode-cache saving,
and failed loads reported as errors. The native 16384 token budget, MTP depth,
OSCAR numerical route, and timer code remain unchanged. This direct launcher still
runs installation, compilation, rotation preparation, and formal serving without
adding tests or probes.

## Compatibility work and implementation

The stock connector's existence does not make an OSCAR cache transferable. The
ordinary tensor passed to attention exposes compressed FULL data, while the
same native allocation also owns exact-window snapshots and hybrid GDN state
views. Correct prefix reuse needs all of these at one committed position. A
serializer that copies only the exposed FULL tensor loses data needed by the
next attention or GDN operation.

The integration therefore implements the native `KVConnectorBase_V1` and
`SupportsHMA` interfaces in an external `OscarAscendStoreConnector`. It reuses
Ascend Store's `MemcacheBackend` for backend initialization and its initialized
`DistributedObjectStore` for transport. It does not patch installed vLLM/Ascend
files or substitute a different inference cache layout.

| Compatibility requirement | Implemented behavior |
| --- | --- |
| Native hybrid allocator and multiple cache groups | `SupportsHMA`, grouped block mappings, all-group finish handling, and a scheduler/worker handshake covering every registered layer. |
| OSCAR packed KV plus exact data outside the exposed tensor | Explicit FULL descriptors transfer both the packed payload and the original snapshot bytes, including tags. |
| GDN state in separate conv and SSM views | Explicit per-component byte ranges use each native tensor's actual block stride and dtype. Only the state checkpoint at the selected endpoint is required. |
| Native page IDs can change after eviction | Persistent object keys are separate from physical addresses; restore maps logical group/block positions to newly allocated destination page IDs. |
| Asynchronous NPU writes and MTP draft writes | Save starts behind a producer NPU event at native connector finalization after draft processing. The transfer thread waits for this dependency before reading bytes. |
| Several TP ranks contribute one reusable checkpoint | The scheduler publishes a manifest only after a successful receipt from all four ranks; incomplete groups are never advertised as hits. |
| Existing graph addresses and registration alignment | Native aligned allocation is selected only in offload mode. Registered owners and attention views remain stable during restore. |
| Real backend failures must remain visible | The transport validates the status of every registration, existence check, put, and get; a failed load cannot resume inference with partial state. |

The initial supported topology is one inference server with TP4, DP1, PP1,
PCP1, and DCP1, using the official physical-page OSCAR candidate and native
APC `align` mode. Request-window sidecars and other connectors are rejected.
The scheduler client performs metadata/existence operations without registering
device buffers. Each worker owns its registered byte ranges and separate
single-thread save/load executors. The scheduler allows at most four in-flight
loads and one in-flight save. If a new eligible save arrives while another save
is active, it is skipped with a `DEGRADED` receipt; the implementation does not
promise to retain every prompt under sustained write pressure.

### Exact transferred bytes and physical mapping

[`offload_payload.py`](../oscar_ascend/integration/offload_payload.py) constructs
descriptors from the runtime's real views and storage owners. It validates
shape, dtype, stride, address, component size, and allocation bounds. The
descriptor identity includes format, physical token block size, head geometry,
metadata width, and sink/recent/speculative-window sizes. It excludes physical
addresses and pool capacity so a checkpoint can be restored to a different
physical page in a compatible pool.

For a FULL layer, let `N` be the native physical-block count, `b` a physical
block ID, `C` the native conv bytes/block, `S` the native SSM bytes/block, and
`P` the native padding bytes/block. Offsets relative to the raw owner's pointer
are:

```text
packed_offset(b)   = N * C + b * S
snapshot_offset(b) = N * (C + S) + b * P
```

The packed range is exactly `layout.payload_bytes`, including the active
INT2/metadata representation. The snapshot range is exactly
`SnapshotLayout.required_bytes`: original BF16 K and V for
`sink + recent + speculative` rows, followed by their int64 position tags.
Unused gaps are not transported. Copying `b * native_page_size` as one presumed
interleaved page would be incorrect because these allocations are arranged as
all conv pages, then all SSM pages, then all padding pages.

For GDN, conv and SSM are described separately. Each block address is
`tensor.data_ptr() + b * tensor.stride(0) * element_size`; its copy length is
the product of inner dimensions times `element_size`. Inner block contiguity is
validated, while outer padding is excluded. This preserves native tensor bytes
and state-slot layout without adding a GDN numerical conversion or generating
new intermediate checkpoints.

The scheduler selects every FULL block preceding the reusable endpoint and the
single terminal GDN block in each state group. Within a group, workers use
deterministic layer/component order when building the pointer/length lists.
The native 128-token metadata view is never treated as a physical allocation
or an offload object size. Source and destination page counts, bounds, and
payload identities remain explicit; no history is dequantized or staged as
full BF16 KV to perform transport.

### Checkpoint publication, restore, and ownership

The external plugin binds the connector after the native scheduler constructs
its cache manager. After native `cache_blocks`, the existing
`PrefixCheckpointLeases` mechanism first retains the genuine final reusable
prompt GDN checkpoint. The connector observes that point and validates the
actual native group/page hashes before creating a save transaction. It does
not wait until request completion to discover the checkpoint: the old prompt
GDN page can already have left the request's active block table by then.

```mermaid
sequenceDiagram
    participant S as Native scheduler + OSCAR adapter
    participant W as TP workers
    participant M as Memcache host tier
    S->>S: Native committed checkpoint and matching hashes
    S->>S: Pin source FULL/GDN pages
    S->>W: Save transaction with grouped physical mappings
    W->>W: Native finalize after MTP; record producer event
    W->>M: Wait for producer; put original byte ranges
    W->>S: Per-rank completion receipts
    S->>S: All ranks succeed: publish manifest, release transfer pins
    S->>M: Later prefix lookup checks every required rank object
    S->>S: Native allocator reserves destination pages
    S->>W: Load transaction; request waits for remote KV
    M->>W: Get into destination byte ranges
    W->>S: Receive completion and per-rank receipts
    S->>S: Native scheduling resumes with complete restored state
    S->>S: Successful consuming request completion establishes WORKING
```

The reusable endpoint comes from the existing checkpoint policy: native
`prompt_length - 1` lookup limits, the FULL manager's MTP lookahead page drop,
and the LCM of the actual FULL/GDN block sizes. Neither 2304 nor 768 is hardcoded
as the universal transfer boundary. The policy only chooses checkpoints that
were actually computed; it does not synthesize missing GDN states.

Save transactions add native pool references for all unique source blocks.
Those references remain until all TP receipts arrive, regardless of whether
the originating request has finished. Request completion can defer the native
free through the connector's existing send-completion path. The producer event
is a required data dependency, distinct from profiling: a host hash publication
or queued copy does not establish device completion.

For a lookup, the scheduler starts above the local APC hit and searches cached
manifest endpoints in decreasing legal-alignment order. It checks that every
required group/rank object still exists. The native allocator then reserves
destination pages and the request enters `WAITING_FOR_REMOTE_KVS`. A FULL block
already covered by the local prefix is left untouched; only the missing FULL
suffix and the selected terminal GDN state are restored. Native receive
completion gates admission, and the all-rank receipt barrier records a complete
load. Restored prompt suffixes still follow the existing true-prefill/MTP state
contract, including short spec-width warm prefills.

Canceled loads retain their destination ownership until native receive
completion. Late or duplicate receipts do not publish another checkpoint or
release a source pin twice; conflicting per-rank receipts are rejected. A cache
reset refuses while transfers remain in flight, then clears the session's
manifest and lookup state. On an engine failure, uncertain in-flight references
are not released early for reuse; native allocation teardown owns cleanup.

### Object identity and session lifetime

[`offload_protocol.py`](../oscar_ascend/integration/offload_protocol.py) binds a
checkpoint to the model fingerprint, the prepared rotation artifact's SHA256,
the numerical/layout feature policy, dtype, quantization, RoPE overrides,
window sizes, clip settings, TP configuration, and MTP configuration. Optional
namespace text adds another deployment boundary. The worker handshake checks
this identity, payload geometry, and group byte sizes across all TP ranks
before setting scheduler readiness.

Token identity uses the existing native chained block hash at the chosen
endpoint, including the native hashing policy's inputs; it does not introduce
a simplified prompt-text hash. The scheduler indexes manifests by endpoint and
that hash. Backend object keys additionally contain the compatibility identity,
a fresh session UUID, the save transaction UUID, group/logical-block position,
and TP rank. A source physical page ID is only a transfer address, not the
identity under which its bytes can later be reused.

The manifest index is bounded to 4096 checkpoints with LRU eviction. It is not
stored as a cross-process discovery index. Restarting creates a new session,
and an index eviction/reset does not imply an immediate backend object purge;
the configured Memcache pool handles its own storage capacity. There is no
general cross-request per-page deduplication: an already indexed identical
endpoint/hash avoids another save, but distinct checkpoint transactions have
distinct object keys.

### Memcache API, allocation, and error handling

[`offload_backend.py`](../oscar_ascend/integration/offload_backend.py) lazily
initializes the installed Ascend Store backend and uses its object-store
pointer APIs: `register_buffer`, `batch_is_exist`, `batch_put_from_layers`, and
`batch_get_into_layers`. It checks exact status-list length, integer status
types, and per-object return codes. This avoids relying on the native backend's
convenience `put` wrapper, which can catch exceptions without returning an
actionable per-object completion status. The production adapter has no CPU
payload implementation; injected fake stores are host-test fixtures only.

Offload mode selects the runner's native 2-MiB-aligned int8 allocation for each
shared raw cache tensor. Logical pool sizes and SoA offsets are unchanged. The
extra alignment allocation is tracked separately and reported per rank at
`READY`; it is not silently counted as additional usable KV capacity. Descriptor
registration coalesces aliases of the same allocation and registers the aligned
accessible interval. It rejects alignment that would round an address before
the backing allocation. Restores write into the already registered buffers and
do not replace graph-visible tensor addresses.

Host memory configuration is validated against the stock Memcache local file,
not implemented by an unrelated OSCAR cache allocator. Both DRAM initial/max
limits must equal the explicit per-rank share. Nonzero `hbm.size` or
`max.hbm.size` settings are rejected; omitted values use the documented zero
default. Storage offload must be disabled, `device_rdma` selected, and supplied
local/meta endpoints must agree.

| Situation | Behavior |
| --- | --- |
| Cold prefix, explicit prefix-read bypass, or backend object already evicted before selection | No external hit is advertised; native OSCAR computes the required prompt tokens. |
| More than four loads already in flight | Lookup defers admission through the native connector contract. |
| Save busy or save transfer fails | Print `DEGRADED`; do not publish a new manifest or claim saved capacity. Existing inference retains its valid resident state. |
| Initialization/registration/identity mismatch | Print the error and fail startup/registration. |
| An object disappears or a get fails after an external hit was selected | Fail the load with `kv_load_failure_policy=fail`; never execute with an incomplete FULL/window/GDN bundle. |
| Lookup RPC or malformed backend result | Surface an error rather than convert a backend fault into a claimed miss or success. |

These are implemented protocol and failure rules, not evidence of an actual
Memcache/NPU transfer. Production transport correctness, event ordering on the
target device, and the cost of transfer/pinning remain device validation items.

## Read the terminal evidence

Every message starts with `[oscar-offload]`. Configuration is distinct from
observed external cache use:

| Event | What it establishes |
| --- | --- |
| `DISABLED` | This launch did not enable offload. |
| `CONFIGURED` | The effective launch has the requested connector and budget; no transfer is established. |
| `INITIALIZING` | Connector/backend setup is in progress. |
| `READY` | All TP ranks registered compatible caches; external prefix reuse remains unverified. |
| `SAVE_COMPLETE` | A complete checkpoint was saved; this alone does not show a later hit. |
| `WORKING` | A complete external restore was consumed successfully, with `verified=true` and reused-prefix evidence. |
| `DEGRADED` / `ERROR` | A real save/load/setup problem, with its reason; never a success receipt. |
| `SUMMARY` | Current counters and in-flight/retained-checkpoint gauges. |

The first save and verified reuse are printed immediately. Subsequent receipts
remain in JSONL, while summaries are emitted at most every 30 seconds from normal
connector activity; there is no device timer or synchronization for logging.
Errors remain visible immediately. A quiet/idle service or zero external hits is
not proof of failure: there may be no eligible repeated prefix. Native local APC
hits are reported separately and do not establish external reuse.

The launcher sets `OSCAR_OFFLOAD_LOG_DIR` to `<launch-log-directory>/offload`.
Each reporting process writes `<scope>-<pid>.jsonl` and an atomically replaced
`<scope>-<pid>-status.json`; scheduler scope holds the aggregate view. No
`OSCAR_TRACE_DIR` opt-in is needed. Useful counters include saved checkpoints,
external hits/tokens reused, misses, transfer bytes/failures, and completed local
prefix/prefill tokens. These are completed-work facts, not a claim of measured
latency improvement. `READY` also reports `cache_alignment_bytes_per_rank`: the
native shared raw cache allocation needs 2-MiB alignment, and any extra allocation
padding is accounted for separately from the host DRAM pool.

## What this version reuses

The initial policy saves the final reusable prompt checkpoint: compressed FULL
payload and original exact-window snapshots, with native GDN conv/SSM checkpoint
state at the same legal boundary across all layer groups and TP ranks. It keeps
native physical-page ownership through transfer completion and restores into
fresh allocator-assigned pages. It does not reconstruct exact windows from INT2.

This extends retained prefix capacity beyond the NPU pool. It does **not** page
active requests' working KV in and out during attention. A restored active prefix
must fit the NPU cache. Saved manifests are indexed in the current scheduler
session; restarting the engine does not rediscover/reuse old backend entries.
Backend data persistence alone therefore does not establish cross-restart reuse.

It also does not eliminate all prefill. Cold prompts, uncached suffixes, missing
intermediate GDN checkpoints, native block alignment, last-token recomputation,
and MTP lookahead limits can require prompt computation. Arbitrary overlapping
prefixes may have FULL KV but no matching GDN state. No additional checkpoint
density, active KV paging, or zero-prefill behavior is implied by a `WORKING`
receipt. Actual capacity benefit, device correctness, and end-to-end latency must
be established on the target deployment; local configuration and protocol tests
do not replace those results.

## Local validation, 2026-11-09

The consolidated host run passed **458 tests**, with **8 existing runtime skips**.
Coverage includes all-rank checkpoint publication, byte-exact FULL/window/MTP/GDN
restore after source-page overwrite, different destination IDs, local-prefix
preservation, cancellation, delayed native frees, graph-address stability,
startup configuration, terminal evidence, and existing prefill/source guards.
See [validation.json](../reports/kv_offload_memcache_20261109/validation.json).

Two native reference files are absent from this checkout. For the existing
align-prefill tests only, exact-path reads were supplied from official pinned
snapshots in `/tmp`, verified by Git blob hashes; reference trees and test
assertions were not changed. The three affected whole-host-file source checks
reverse only the explicit offload extensions before applying their original
hashes. CANN sources, numerical tolerances and timer files were not changed.
These are host results; device execution, model quality and speed remain untested.

## Ascend910B4/A2 operator simulator tests

Run this separately from service startup, with a Python environment containing
PyTorch for the independent CPU oracle and a local CANN installation containing
the `dav_2201` simulator, Bisheng, CMake and host C++ development headers:

```bash
bash scripts/test_offload_simulator.sh --ascend-home "$ASCEND_HOME_PATH"
```

`OSCAR_PYTHON` selects the interpreter, as with `install_serve.sh`. An explicit
`--output DIR` must name a fresh directory. The default runs all five cases;
`--families q1` runs q1 mixed and cold restoration for a focused check. Missing
simulator/compiler dependencies or a failed case produce a nonzero exit and a
visible `[oscar-offload-sim] FAILED` message. Build and execution output is
mirrored live and retained in the output directory's phase logs; `report.json`
contains individual results, original phase exit codes and source/library hashes.
No simulator check is inserted into `install_serve.sh`.

The default uses the installed **A2 CAModel simulator**. Explicit
`--simulator-mode pv` is retained only for simulator diagnostics: the installed
PVModel failed the mixed Cube/Vector q1 numerical check despite byte-identical
fixtures, writer output and compiled library to a passing CAModel run. Its log
also reported unconsumed QK/PV completion flags. No configuration fix or root
cause has been established; this is not a passing alternative backend.
CANN documents `pv` as
functional simulation and `ca` as performance simulation in its
[operator test options](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC3alpha003/devaids/auxiliarydevtool/atlasopdev_16_0113.html).
The installed `msopst/runtime/rts_api.py` loads the mode-specific library list
from `dav_2201/conf/release_config.json`. The runner uses `libruntime_cmodel.so`
and the PV driver/model libraries for `pv`, or `libruntime_camodel.so` for `ca`;
it does not guess an undocumented `sim_type` setting or silently switch modes.
Neither mode uses the Ascend950-only `npusim` workflow described by the current
simulator skill. The separate
[CMake project](../csrc/experiments/offload_910b4/CMakeLists.txt) compiles six
unchanged production files, providing eight store/query/prepare/q1/q4/C4/C16/merge
entry points. It requires `SOC_VERSION=ascend910b4`; the runner also checks the
actual `dav-c220-cube` and `dav-c220-vec` compiler flags. Before device
initialization, the replay verifies the selected simulator library and seven global
runtime symbol bindings, then selects simulated device 0 and requires the
runtime to report `Ascend910B4`. SDK runtime dependency libraries can be mapped
alongside the model; the symbol-binding check prevents mistaking their presence
for actual device execution. The installed model topology and `sim_type` are
preserved. Instruction logging is disabled; the separately qualified host-thread
configuration below changes only the documented `pem` parallelism fields.
This is functional testing, not timing data
for the physical B4 machine. Build and fixture phases have a 900-second wall
deadline. A complete simulator case has two attention/merge arms and defaults to
a finite 7200-second wall deadline (`--timeout` can reduce it). Large cluster
cases can take tens of minutes in CAModel. The original C4 run passed its
resident arm but exceeded the former 900-second whole-case deadline during
restoration; that run remains incomplete, rather than being relabelled a pass.

### Simulator CPU utilization and acceleration controls

The local host exposes 96 logical CPUs, the simulator process is allowed to use
all 96, and the inspected cgroup has no CPU quota. Low overall CPU utilization
therefore was not caused by a restricted affinity mask or quota. The installed
`config_stars.json` has `pem.parsim=0`, which disables the model's parallel
simulation path. A two-core kernel launch also exposes little independent work;
the host CPU count alone does not make one simulated instruction stream parallel.

Huawei documents A2 simulator threading through `config_stars.json` fields
`pem.parsim=1` and `pem.parsim_thd_limit=N`, with 24 as the documentation's example.
The local trials copy the configuration into their output directory and change
only those fields. They preserve `model_top.num_aic`, `model_top.num_aiv`,
`model_top.sim_type`, `stars.ffts_mode`, memory/cache configuration, and the
existing `LOG.core_enable_mask=["0x0"]` setting. They do not edit the installed
SDK. See the [official A2 simulator configuration instructions](https://www.hiascend.com/document/detail/zh/mindstudio/70RC3/ODtools/Operatordevelopmenttools/msopdev_16_0151.html).

The following complete q1 replays used identical fixture and compiled-library
bytes, with the same two-core launch grid. Each completed both resident and
restored attention/merge arms and the independent numerical checks:

| Host simulation setting | Local case wall time | Change from serial | Recorded bytes |
| --- | ---: | ---: | --- |
| Stock `parsim=0` | 222.510539 s | Baseline | Baseline |
| `parsim=1`, thread limit 2 | 205.563166 s | 7.62% less time | Bit-identical to serial |
| `parsim=1`, thread limit 24 | 233.840838 s | 5.09% more time | Bit-identical to serial |

The byte comparison includes writer output, saved components, partials, LSE,
merged outputs, and statuses. Receipts are in the
[two-thread trial](../reports/offload_simulator_20261109/parallel_trial2/report.json)
and [24-thread trial](../reports/offload_simulator_20261109/parallel_trial24/report.json).
These are single local wall-time observations with other simulator work running
in the background, not isolated repeated benchmarks or NPU performance results.
Using more host threads did not improve this small q1 case; the two-thread result
does not establish the same benefit for C4, C16, a full suite, or serving.

The runner implements three independent controls. Conservative defaults are
`--simulator-threads 0 --kernel-cores 2 --case-jobs 1`:

| Control | Scope and supported values |
| --- | --- |
| `--simulator-threads N` | Threads inside each CAModel process, from 0 to 24. `0` preserves the installed SDK configuration, which is serial locally; positive values select `parsim=1` and thread limit `N`. Positive values require CA mode. |
| `--kernel-cores N` | Launch-grid size from 1 to 20 for the unchanged test kernels, separate from the simulated chip's topology. Only the manifest's launch grid changes; binary fixture inputs, independent goldens, and numerical tolerances remain identical. |
| `--case-jobs N` | From one to four independent case processes, each with a separate simulated device-0 address space. This differs from `--jobs`, which controls CMake build parallelism. |

For large cases, the recommended explicit acceleration settings are:

```bash
bash scripts/test_offload_simulator.sh --ascend-home "$ASCEND_HOME_PATH" \
  --simulator-threads 24 --kernel-cores 20 --case-jobs 2
```

These settings preserve the installed model topology and `sim_type`. They are
supported by the completed C4, C16, and concurrent-case checks below. The simulator controls do
not change `install_serve.sh` or production serving settings.

The [C4 grid-20 trial](../reports/offload_simulator_20261109/grid20_trial/report.json)
passed all 13 checks, including a real mature four-member cluster and its C1
tail. Both resident and restored arms completed. Its 12 partial, LSE, merged
output, and status files were bit-identical to the serial grid-2 result. With
the same compiled library and binary fixture/golden bytes, grid 20 and 24 host
threads took **845.872160 s**, versus **1584.162007 s** for serial grid 2: a
**1.8728×** local wall-time ratio, or **46.60% less time** in this observation.

The [concurrent q4/q1-cold trial](../reports/offload_simulator_20261109/concurrent_cases_trial2/report.json)
used two case jobs, two kernel cores, and two host threads per case. Both cases
passed all 13 checks. Cold q1 took **231.140005 s**, q4 took **269.720312 s**,
and the concurrent case interval was **269.722058 s**. All 15 recorded q4 binary
outputs matched the passed serial q4 result exactly; cold q1 passed the complete
independent oracle and restore checks. The report binds all 23 fixture files
per case and the shared library identity. Other C16 and C4 simulator trials
were running concurrently, so these observations are not controlled benchmarks
or evidence of NPU or serving speedups.

The independent-case supervisor uses unique working directories, `TMPDIR`s,
phase logs, and CAModel/STARS log directories. The main thread owns each direct
child's process group, signals, and deadlines. On the first failure it stops
launching queued cases, preserves that exit code, terminates/reaps its own active
groups, and writes cancellation receipts. Seventeen short host-process tests
cover bounded overlap, directory/log isolation, real exit codes, timeout,
descendant cleanup, SIGINT/SIGTERM, and cleanup after a supervisor exception.
Those tests do not stand in for concurrent CAModel numerical qualification.

The updated runner also completed a fresh build and four-case run with the
24/20/2 settings: q1, q4, C4, and q1-cold all passed, including the final source,
configuration, fixture, and library identity gates. The simulation interval was
1018.307804 s; C4 was the longest case at 1018.303459 s. Concurrent C16 experiments
were still running, so this does not replace the earlier C4 timing observation.
All 62 binary artifacts from these four cases are byte-identical to their prior
serial or grid-2 baselines. See the [runner receipt](../reports/offload_simulator_20261109/run6_parallel_acceptance/report.json)
and [byte comparisons](../reports/offload_simulator_20261109/run6_parallel_acceptance/cross_grid_comparison.json).
The separate [full C16 run](../reports/offload_simulator_20261109/grid20_c16_trial/report.json)
also passed all 13 checks in **2614.952370 s**, including one real sixteen-member
cluster and its C1 tail in both arms. Its resident and restored outputs are
bit-identical, and both satisfy the unchanged independent oracle. The serial
C16 case also completed in **5131.442609 s**: the accelerated local trial was
**1.9623×** faster, or **49.04% less wall time**. All 15 binary artifacts from
the two full C16 cases match exactly. See the
[complete C16 comparison](../reports/offload_simulator_20261109/grid20_c16_trial/cross_grid_final_artifacts.json).
As with C4, these are single trials with background simulator work, not hardware
or serving benchmarks. The C16 receipt binds an immutable replay and the same
compiled library. Regenerating C16 with the final fixture CLI reproduced all
23 input/golden files and the complete manifest; the
[fixture bridge](../reports/offload_simulator_20261109/grid20_c16_trial/current_fixture_bridge.json)
records that check.

The old serial runner correctly failed its final source-identity gate because
its orchestration and fixture sources were extended during execution. Its
original source snapshots preserve the completed C16 case's provenance; that
old aggregate is not treated as a current-tree pass. The intended early stop
was not completed during the interruption, and the old queued cases finished
naturally. All owned processes have exited; the
[cleanup confirmation](../reports/offload_simulator_20261109/run5_ca_extended/cleanup_confirmation.json)
records the actual outcome without claiming an interruption that did not occur.

Together these receipts establish a **five-case simulator matrix pass**;
they are a four-case current-wrapper run plus a separate full C16 run, not one
five-case invocation. The focused host regression suite passed **443 tests**,
including the runner, fixture, process supervisor, connector, and serving
configuration. The [consolidated validation ledger](../reports/offload_simulator_20261109/validation.json)
records the provenance, earlier failures, and remaining hardware/service checks.

Parallel workers cannot split every individual kernel's work. This C4 fixture
has one mature cluster assigned to one simulated AIC/AIV group. Its two vector
units took about 906.75k model cycles while every other group finished by
246.23k. The [completed model-profile audit](../reports/offload_simulator_20261109/grid20_c16_trial/completed_profile_audit/report.json)
preserves the source profiles and hashes. This explains why unused CPU capacity
can remain even with 24 workers; independent cases provide additional work.
These are simulator-cycle diagnostics, not real NPU timing. Production kernels,
independent oracles, and acceptance tolerances are unchanged by this work.

| Case | Queries | Cache restore |
| --- | ---: | --- |
| q1 | 1 plus padding | Local first page, external second page |
| q4 | 4 plus padding | Local first page, external second page |
| C4 | 85 plus padding | A full four-member cluster and C1 tail |
| C16 | 337 plus padding | A full sixteen-member cluster and C1 tail |
| q1 cold | 1 plus padding | Both prefix pages external, including the sink snapshot |

[The fixture generator](../csrc/experiments/offload_910b4/fixture.py) creates
deterministic D256/Hkv1/Hq6 inputs, a 512-token prefix, two complete physical
256-token pages, metadata128 tables, and a shared native-style SoA allocation.
It calls the production `describe_runtime_caches` to obtain the exact packed
and snapshot ranges. Independent `tools.official_reference` goldens are written
before operator execution. The tests use the current candidate's mode-0 FP32
metadata policy and the unchanged v4 per-element `atol=rtol=0.005` contract.

[The replay](../csrc/experiments/offload_910b4/replay.py) checks actual writer
bytes against the independent packed INT2/FP32 metadata/BF16 snapshot/tag
golden, including untouched padding and conv/SSM gaps. It then runs prepare,
the selected fused CV reader, and FP32 LSE merge. Descriptor-selected bytes are
saved to host buffers, the original source ranges are overwritten, and those
bytes are restored into different physical pages. With the native table and
slots remapped, the same real operators must produce **bit-identical** partials,
LSE, merged output and statuses before and after restoration, and both must pass
the independent numerical oracle. The harness also checks actual mature-cluster
ownership counters, fixed addresses, full-pool/local-prefix preservation,
allocation canaries, read-only inputs, padding zero/negative-infinity rules,
and nonfinite writer/query errors without cache publication.

To bound simulator setup work, the real writer executes three ordered intervals
`[0,64)`, `[237,275)` and `[493,512)`: 121 live rows plus three poisoned padding
rows. These cover every sink/ring snapshot and the physical-page crossing.
The other 391 packed history rows are preseeded by the independent oracle;
**all snapshots start empty and are generated by the real writer**. The entire
512-token cache is still consumed and compared by the real readers. The report
records this distinction; it does not claim that all 512 rows were quantized by
the simulator in the final bounded suite.

The simulated transfer uses ACL copies and production descriptors. It does not
exercise Memcache/MemFabric RDMA or native GDN computation. The bounded fixture
uses physical256/recent16, not the deployment's full physical2304/recent256
geometry. Final BF16 inverse rotation, graph capture/replay, TP4 communication,
injected reader/merge faults, model quality and service speed are outside this
suite. The host protocol tests separately cover GDN bytes and all-rank lifecycle.
A simulator pass therefore supports the tested operator/byte-layout behavior;
production offload still needs target-device transport and successful external
reuse evidence from the unchanged service launch (`WORKING`, not merely `READY`).


### Editable offload settings

Edit `oscar_kv_offload` in `configs/target.json`, then use the normal candidate
launch. `enabled` defaults to false; `load_async` defaults to false. Set both
true for background loading. Synchronous loading waits before model execution;
request admission still uses the existing all-rank receipt barrier. Scheduler
async mode, MTP and graph settings are independent and unchanged.

`host_pool_gib` is total TP4 RAM (default160GiB, positive multiple of4).
The launcher generates per-rank profile sizes without modifying source profiles.
Profile paths override environment variables; null uses the environment or the
bundled host_shm local profile. Relative profile paths are repository-relative.
The optional metadata profile and namespace may be null. `file_cache` contains
absolute directory, capacity_bytes and headroom_bytes (defaults /home/kvcache_lxl,
1TiB and256GiB); null disables files. Existing CLI budget/directory overrides
do not change load_async. Dry runs write nothing, and disabled offload performs
no profile or cache initialization. Settings are reported at startup.

Archive #177: dependency ordering and fatal load errors remain enforced. Host
regressions do not establish device stability or a performance advantage.
