# Single-node Memcache startup repair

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
