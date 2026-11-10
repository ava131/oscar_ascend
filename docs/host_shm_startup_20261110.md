# Single-node Memcache DRAM and file offload

Implementation commit: `a2c96b7` on `codex/add-offload`. This document describes
the delivered implementation, including differences from the earlier plan.

## Launch and configuration

Run from the repository root on the target machine:

```bash
git pull --ff-only
bash scripts/install_serve.sh --variant candidate \
  --kv-offload-host-gib 160 \
  --kv-offload-cache-dir /home/kvcache_lxl
```

| Setting | Delivered behavior |
| --- | --- |
| `--kv-offload-host-gib` | Enables the launcher profile; total TP4 DRAM budget, not per worker. Must match the supplied MMC pool configuration. |
| `--kv-offload-cache-dir` | Overrides the file directory; default `/home/kvcache_lxl`. Requires the RAM flag or already enabled offload in the JSON config. |
| Protocol | The RAM-flag launcher profile selects `host_shm` explicitly before startup. It does not switch protocols after a failed transfer. |
| DRAM | 160 GiB total / 40 GiB per rank in the supplied profile. Other budgets require matching per-rank MMC settings. |
| File payload budget | 1 TiB across workers; index and filesystem overhead are additional. |
| Filesystem headroom | 256 GiB, conservatively including pending writes. |
| Staging | Two worker threads per rank, each lazily allocating one reusable 64 MiB pinned buffer; 512 MiB total at TP4. |
| Normal launch without offload enabled | Keeps the existing offload-disabled policy. |

JSON configuration can supply `oscar_kv_offload.file_cache.directory`,
`capacity_bytes`, and `headroom_bytes`. The directory CLI argument overrides
only the directory, preserving configured byte budgets. The service creates
an `oscar-files-v1` subdirectory under the selected directory.

The same MetaService must already be running, and Memcache/MemFabric must be
installed. The launcher does not install these libraries or start MetaService.
`install_serve.sh` still runs no tests or probes. `--plan` prints the effective
launch without creating a cache or generated configuration.

## Startup failure and repair

The supplied node93 trace identifies Worker_TP3/device 3 failing in
`HcclCommInitClusterInfoMemConfig` with return 19 (HCCL_E_NETWORK).
MemFabric then fails local-service initialization; the native Python backend
replaces the return code with an empty assertion. Other workers successfully
allocate their 40-GiB pools. Neither the MTP identity warning nor the common
missing optional HCOM warning establishes this failure's cause.

The external adapter now checks native initialization results explicitly and
preserves exception text. Connector error records include the full Python
exception chain. Native vLLM/Ascend sources and production kernels are unchanged.

For the single-node deployment, the existing launcher now derives a local
host-shared-memory configuration and enables the ordinary-file tier:

```bash
bash scripts/install_serve.sh --variant candidate --kv-offload-host-gib 160
```

Override the file-cache directory with `--kv-offload-cache-dir /home/kvcache_lxl`
(or another mounted directory). Relative paths are resolved at launch; paths
containing spaces must be quoted. The override is propagated to all workers
through the effective configuration and is printed in CONFIGURED. `--plan`
does not create the cache directory or allocate storage.

This preserves MetaService ports 5010/6010 and allocates 40 GiB per worker.
The reported writable 2-MiB hugetlbfs mount at `/dev/hugepages` has a 192-GiB
limit. Global free hugepages exceed 160 GiB; container hugepage/NUMA limits
still apply. Normal TP4 HCCL stays enabled. Do not remove active MemFabric
rank backing files or change shared-memory mounts while workers are running.

Upstream reference 004d931 of Ascend/memfabric_hybrid supports synchronous
device-to-host and host-to-device copies through host_shm without the RDMA
transport manager. Installed commit 310e14e was unavailable for source review;
real-device compatibility is not established by host tests.

It preserves the supplied MMC endpoints and memory budget. Without a supplied
MMC_LOCAL_CONFIG_PATH it uses configs/mmc-local.tp4-host-shm.conf. The generated
configuration is saved in logs/<run>/mmc-local.conf; the original is untouched.
Full foreground output is streamed to the terminal and saved as serve.log.
No real NPU or Memcache service was started by the agent.

Final local verification: 472 host/fixture/deployment/source-identity tests
passed. Evidence: reports/offload_file_tier_20261110/validation.json. New
CAModel execution, installed MemFabric transfers, live reuse, model quality
and performance remain unmeasured.

## Ordinary-file tier

The connector stores immutable packed objects under
`/home/kvcache_lxl/oscar-files-v1`. A transactional SQLite index binds each
object key (including model/PT identity and session) to its length and SHA256.
Temporary payload files are fsynced and renamed before index publication.
Only the existing all-TP barrier publishes a reusable joint checkpoint.

The payload limit is 1 TiB; SQLite metadata and filesystem block overhead are
additional. Pending payload writes count against the limit. A 256-GiB free
space margin also accounts conservatively for pending writes. Whole
checkpoints are evicted by LRU, except those leased for saving or loading.
Space exhaustion skips a new save rather than publishing incomplete state.

Memcache is read first. A confirmed absence selects file restoration;
ambiguous Memcache errors remain fatal. File length/checksum failures likewise
prevent request continuation. Native page references and file leases remain
held until all ranks complete. Per-thread reusable 64-MiB pinned byte buffers
bound save/load staging to 512 MiB for TP4; OS page cache is separate.

The service parent holds an exclusive cache-directory lock. Reuse is scoped
to one engine session; startup cleans indexed objects of the previous stopped
session without deleting unrelated files. Native SSD/UBSIO stays disabled.

Terminal WORKING source=file requires actual file bytes restored and a
successfully completed consuming request. READY is not reuse evidence.
Simulator fixture preparation now round-trips its packed pool through this
file store without changing input bytes or oracle tolerances. Host fixture
tests do not establish hardware transport or new CAModel execution.

## Save, lookup and restore

1. The scheduler selects an existing reusable joint prompt checkpoint, retains
   native page references and leases its file-cache checkpoint group.
2. Each worker waits for the existing producer event after MTP finalization,
   writes each packed object to Memcache, then writes its file copy. FULL
   packed data, exact snapshots and native GDN state retain their byte layout.
3. Capacity is reserved per object in SQLite before writing. File data and the
   containing directory are fsynced before the checksum is committed. A failure
   prevents checkpoint publication; already committed objects from an aborted
   save can remain until eviction or next-session cleanup.
4. Only successful receipts from all TP ranks publish a reusable checkpoint.
   Lookup accepts available DRAM/file objects and leases the selected group
   before issuing the load.
5. Workers read DRAM objects when present. Confirmed DRAM misses read files
   directly into the NPU destination through pinned byte buffers. File restores
   do not automatically repopulate Memcache. Device copies finish before buffer
   reuse or completion receipts; checksum/length failure prevents continuation.
6. All-rank completion releases file leases. `WORKING` requires subsequent
   successful consumption by a non-preempted request, not merely a lookup hit.

This preserves prefix state after device/DRAM eviction; it does not eliminate
prefill for new prefixes, missing checkpoints, or an uncached suffix. Active
request paging and reuse across service restarts are not implemented.

## Code boundaries and verification

| Area | Changed files and responsibility |
| --- | --- |
| Memcache startup | `oscar_ascend/integration/offload_backend.py`: external subclass retains native initialization return codes and exception text. |
| File backing | `oscar_ascend/integration/offload_files.py`: SQLite index, checksums, reservations, group eviction, leases, directory lock and byte staging. |
| Checkpoint coordination | `store_connector.py`, `offload_scheduler.py`, `offload_protocol.py`: file transfers, all-rank completion and file-read evidence. |
| Launch | `tools/install_serve.py`, `tools/target_cli.py`, `oscar_ascend/offload_config.py`: CLI/config propagation, shared-memory capacity check, session lock and foreground log supervision. |
| Simulator preparation | `csrc/experiments/offload_910b4/fixture.py`: file round trip of packed input bytes before the existing simulator replay. |

**No OSCAR production kernel was changed.** INT2 arithmetic, attention,
rotation, clipping, GDN computation, MTP mathematics, numerical tolerances and
timers are unchanged. Native vLLM/Ascend files are not overwritten. Offload
does change host-side checkpoint scheduling/lifetimes and adds transfer work;
unchanged kernels do not establish unchanged end-to-end performance.

The frozen kernel/baseline hashes remain unchanged. The source-identity test
records the exact authorized service-wrapper addition separately in
`tests/data/offload_host_extensions.json`.

The 472 passing tests cover byte integrity, chunk/component boundaries,
corruption, failed writes, checkpoint eviction and leases, file restore on DRAM
miss, refusal to hide ambiguous transfer errors, launch arguments, simulator
fixture generation and frozen source identities. CPU staging tests substitute
host tensors/streams and therefore cannot validate NPU DMA/event behavior.
No new CAModel execution, real-device Memcache/file transfer, graph replay,
live reuse, model-quality or performance acceptance is claimed.

## Logs and operation

The launch directory contains `effective-target.json`, generated
`mmc-local.conf` for the RAM-flag profile, `serve.log`, `serve.json`,
`status.json`, and per-process offload JSONL/status files under `offload/`.
Service output remains visible in the terminal; the launcher records service
exit status and uses its existing process-group shutdown handling.

- `CONFIGURED`: selected protocol, RAM budget and file settings.
- `SHARED_MEMORY`: selected backing path and available/required bytes.
- `READY`: all workers registered and agreed on cache geometry; reuse unverified.
- `SAVE_COMPLETE`: all workers completed the required save.
- `WORKING` with `source=file` and positive `file_bytes`: file data was restored
  and consumed successfully. A mixed DRAM/file restore also uses `source=file`.
- `DEGRADED`: a save could not be published; inspect its reason.
- `ERROR`: initialization or selected-load failure; inspect `serve.log` and
  the structured exception chain.

An exclusive directory lock prevents two live engines from managing the same
file tier. Restarting cleans indexed objects from the stopped engine, so the
directory is not a persistent prefix catalog. Do not manually remove backing
files or change the shared-memory mount while the service is running.

## Verify offloading on the running service

The strongest evidence is `WORKING` after a request successfully consumes
restored KV state. Configuration, initialization, file growth and a lookup hit
alone do not establish reuse. These instructions describe verification by the
operator; they do not record a completed real-machine test.

From the repository root, watch the current launch directory:

```bash
RUN=$(ls -td logs/20*/ | head -1)
tail -F "$RUN/serve.log" |
  grep --line-buffered -E 'oscar-offload|ERROR|DEGRADED'
```

If multiple launches exist or `--log-dir` was supplied, set `RUN` to the exact
directory printed by the active launcher instead of selecting the latest one.

| Evidence | Meaning |
| --- | --- |
| `CONFIGURED` | Confirm `host_shm`, the intended total RAM budget and file-cache directory. |
| `READY`, `ranks="4/4"` | All four workers initialized; reuse is still unverified. |
| `SAVE_COMPLETE`, positive `bytes` | All four ranks completed a checkpoint save. |
| `WORKING`, `source="memcache"`, positive `external_tokens` | A successful request consumed externally restored DRAM KV. |
| `WORKING`, `source="file"`, positive `file_bytes` | A successful request consumed file-backed KV; the restore may include both DRAM and file objects. |

To exercise reuse within one engine session:

1. Submit a long prompt through the existing client and let its response finish.
2. Wait for `SAVE_COMPLETE`.
3. Repeat the identical prompt, including its prefix and request formatting.
4. If the prefix remains in NPU cache, external restoration is unnecessary.
   Submit other distinct long prompts to create cache pressure, then repeat
   the original prompt. A miss or an evicted checkpoint can still require
   prefill; this sequence does not guarantee an external hit.

For `WORKING`, `external_tokens` reports tokens reused from offload,
`local_tokens` reports the local prefix, and `remaining_prefill` reports the
prompt suffix still requiring prefill. Successful completion requires no
intervening preemption and computation beyond the restored checkpoint.
The terminal reports the first successful reuse for each source; inspect the
per-process logs under `$RUN/offload/` for subsequent structured events.

Check file storage separately:

```bash
du -sh /home/kvcache_lxl/oscar-files-v1
df -h /home/kvcache_lxl
```

Substitute the directory selected by `--kv-offload-cache-dir` if different.
Directory growth proves storage activity, not restoration. File reads occur
after confirmed absence of selected objects from Memcache DRAM. With a
160-GiB DRAM pool, a small workload may never exercise that path; only
`WORKING` with `source="file"` and positive `file_bytes` verifies consumption.
Memcache's native `get_hit_ssd` counter does not measure this ordinary-file
tier, which is managed by OSCAR.

Keep the same service running throughout the check: checkpoint discovery is
session-scoped, and restart cleans indexed files from the stopped session.
Do not delete live cache files or stop MetaService to force misses. Those
actions can cause corruption or transport errors instead of valid eviction.
`DEGRADED` means a save was not published; `ERROR` requires inspection of the
reported failure. Neither marker establishes working offload.

## Startup CPU parallelism

`install_serve.sh` now accepts `--build-jobs auto|N` and
`--rotation-workers auto|N`; both default to `auto`. Automatic selection uses
CPU affinity and visible cgroup-v2 CPU quotas, without the previous eight-job
cap. Explicit positive counts support memory-constrained build hosts. CMake's
existing Make jobserver coordinates nested AscendC compilation. Installation
phases remain ordered. CPU covariance tasks and individual FP64 eigensolves
run independently, with one BLAS thread per task and ordered result assembly.
Capture, NPU validation and graph warmup retain their existing order.

Serving clears inherited CPU-thread overrides and uses OMP/Torch intraop=1,
retaining explicit parent pool initialization (archive #84). This does not
change TP4, CPU binding, request scheduling, or the offload save/load workers.
Generated MMC paths are represented by configuration contents in compiler-cache
identity, allowing unchanged configurations to reuse caches between launches.
Production kernels and existing calibrated artifacts are unchanged.

For the 160-GiB profile, local configuration must use:

```properties
ock.mmc.meta_service_url = tcp://127.0.0.1:5010
ock.mmc.local_service.config_store_url = tcp://127.0.0.1:6010
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = host_shm
ock.mmc.local_service.dram.size = 40GB
ock.mmc.local_service.max.dram.size = 40GB
ock.mmc.local_service.hbm.size = 0
ock.mmc.local_service.max.hbm.size = 0
ock.mmc.local_service.storage.enabled = false
```

HBM=0 disables only Memcache's additional HBM pool. Model weights, active KV,
activations and workspaces still occupy NPU HBM. Native SSD is disabled because
OSCAR manages the ordinary-file tier selected by `--kv-offload-cache-dir`.
MemFabric world_size is rank capacity, not the model's TP degree.

MetaService endpoints must match:

```properties
ock.mmc.meta_service_url = tcp://127.0.0.1:5010
ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:6010
```

No local/meta thread-pool settings need changing. Preserve HTTP/logging/eviction
settings; restart MetaService after stopping workers if its endpoints change.
Startup speed and real-device transport compatibility remain unmeasured.

Startup change validation: 155 affected host tests passed, including serial/
parallel matrix equality, exception-path thread restoration, compiler cache
content identity and frozen launch settings. Covariance concurrency additionally
uses a conservative scratch estimate from actual tensor geometry, with 20% of
available host/cgroup memory held back; eigensolve tasks share the CPU pool.
No real-machine performance or NPU execution was performed for this change.


## Memcache 1.2.0 invalid-key repair (archive #176)

The node93 07:00:15 failure was `Invalid key <ock.mmc.ubs_io.enable>`.
Earlier versions of this guide and launcher incorrectly supplied that key.
Remove it from manually maintained local configurations. The RAM-flag launcher
now strips it when deriving its generated config, including stale source files,
and keeps the original source untouched. Direct configurations without the
RAM flag reject it before model loading. Keep
`ock.mmc.local_service.storage.enabled=false`; OSCAR's ordinary-file tier stays
enabled independently. No MetaService configuration change is needed for this
repair. Pull the fix and rerun the same launch command. Real-device restart
success still requires verification; this log contains no successful offload.
