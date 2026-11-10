# Offload scheduling and guard incident, 2026-11-10

User evidence identifies `oscar_status_guard_kernel_14`, physical NPU6,
PID32218, stream47/task17037, error507035 at07:34:57. HCCL explicitly reports
that the failing task is not an HCCL task. `_14` does not identify model layer14.
Counts5418/5418/5418/903 are compatible with multiple guard sites; no actual
status code or family was captured. User reported success with `--diagnose-trap`,
which changes synchronization and graph execution. Normal-mode stability and
the underlying status violation remain unverified. Frozen guard/CANN math,
GDN execution, MTP, native scheduler and token budget are unchanged.

The supplied run completed35 saves but skipped54 saves as `save_busy`.
External reuse was recorded for6 completed requests/163584tokens. The581
lookup misses are lookup attempts, not unique requests: native allocation
retries can repeat lookups. DRAM used about13.6% of its configured capacity,
with no reported allocation/get failures or evictions. HBM was often95–99.7%.
These observations do not establish that offload caused every slow interval.

Changes in this delivery:

- Busy saves retain a bounded FIFO of live request identities, without extra
  page references. At metadata construction, generation/hash/ownership are
  revalidated; already published identities are coalesced. Finishing a queued
  request drops it immediately. The existing prompt GDN lease supplies the
  immutable terminal state even after native align cleanup removes its table
  entry. One active save and the all-rank publication/free barrier remain.
- Receive saturation gates external candidates only; local hits and catalog
  misses proceed. File existence checks cover only DRAM misses.
- Memcache transfers batch up to64 objects/64MiB of logical payload; one
  oversized object remains intact. File copies reuse a thread-local stream
  and combine component ranges in the existing64MiB staging buffer. File
  existence reads no longer acquire a SQLite write transaction. File writes
  still use per-object reservation/publication and fsync; grouped file
  transactions are not implemented in this delivery.
- Normal offload launch prints `flight_log_dir`. Each process keeps at most64
  batches,256 events/64KiB per batch, with two8MiB JSONL files, written by a
  once-per-second background thread. Capture manifests have a1MiB cap. These
  are serialized-byte bounds, not total Python memory bounds. Guard records
  contain site/family/shape/count only. Graph replay records refer to wrapper
  and descriptor; Python guard calls are not fabricated on replay. Scheduler
  batch IDs link worker execution with transfer IDs. Runner/graph and async
  output exceptions flush available history and preserve the original error.

The recorder adds no tensor readback or device synchronization. Launch-return
events do not establish device completion. Abrupt process death may lose the
unflushed tail, and bounded history can omit events. Recorder I/O failures
print once to stderr. Exact family/code attribution still requires the
existing explicit `--diagnose-trap` mode.

Normal launch retains the established command (omit diagnostic mode):

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate --rear-cards --enable-prefix-caching --kv-offload-host-gib 160 --kv-offload-cache-dir /home/kvcache_lxl
```

On the real machine, use standard tools rather than `rg`:

```bash
# Substitute the flight_log_dir printed by the launcher.
TRACE_DIR=/path/to/run/flight
find "$TRACE_DIR" -type f -name '*.jsonl*' -print
grep -hE 'exception|guard_submit|graph_submit|transfer_' "$TRACE_DIR"/*.jsonl* > /tmp/oscar-flight-context.jsonl
grep -nE 'fault kernel_name|stream_id=47|task_id=17037|507035' /root/ascend/log/debug/plog/plog-32218_20261110073457758.log
```

Validation is host-only: scheduler ownership/retries, file byte roundtrip,
recorder bounds/rotation, plugin hooks, guard diagnostics and launcher tests.
No NPU connection, performance measurement or model-quality acceptance is
claimed. Pending candidates that finish before their turn cannot be saved;
the queue does not guarantee a hit-rate improvement for every workload.
