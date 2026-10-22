# Flexible physical-page sink/recent windows

Branch: `codex/oscar-bf16-sink1024-recent2048`; repository:
`git@gitcode.com:xl_lu/new_oscar_ascend.git`. Defaults remain
`sink_tokens=1024`, `recent_tokens=2048`, MTP3. Archive #27/#34/#36,
#37–49 and #127–129 govern allocation, graph lifetime and physical ownership.
No native source, GDN spec, scheduling, launch argv, timer, C++ kernel or
frozen BF16 tolerance changes are involved.

The fixed command remains:

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate
```

## Geometry and allocation

`sink_tokens` is an integer ≥ 0; `recent_tokens` is an integer > 0.
Booleans, fractional values and integer-address overflow are rejected.
For the actual runtime FULL physical-page capacity B:

- sink ≤ B;
- recent + speculative_tokens ≤ B;
- odd sizes are supported; this native mapping has no eight-token constraint.

The layout derives B from the actual native conv/SSM allocation and metadata
width. For documented TP4 D256/Hkv1 geometry, v4 gives B=2688 with APC off
and B=2304 with APC on. These are examples, not hard-coded limits.

Each page retains `(sink + recent + speculative)` rows of BF16 K/V and
int64 position tags. At 1024/2048/MTP3, this is **3,173,400 payload bytes per physical
page per FULL storage owner**, allocated with a **3,173,408-byte stride** to
preserve 32-byte DMA alignment. Odd window sizes are not rounded; only the
end of each storage page is padded. The budget charges that padding too. If the entire snapshot fits aligned native
padding, the existing zero-copy padding layout and capacity remain. Otherwise
one separate persistent byte allocation holds typed K/V/tag views with the
same physical-page IDs. Selection precedes allocation; an allocation failure
propagates, never switches modes. Views retain the allocation through cache
lifetime and are created before native graph capture.

The external plugin wraps native `get_kv_cache_configs`. It obtains the
native one-block allocation topology, counts each native allocation and each
separate FULL snapshot owner once (including MTP), and computes the largest
block count fitting each measured worker budget. Native admission checking,
cross-rank minimum reconciliation and proportional tensor shrinking then run
unchanged on that affordable capacity. Explicit block overrides exceeding
any worker's budget fail before native override handling. Workers reject
window geometry differing from the serialized controller spec.

Shared native tensors share their snapshot storage; distinct live native
page IDs keep FULL/GDN owners separate. Recycling, cached immutable prefix
pages, private fork tails and MTP rollback use existing tags and mapping.
The v4 fixed-per-forward window cut, rotated BF16 sources, FP32 partial/LSE
merge and single final inverse rotation remain unchanged.

## Durable startup evidence

`logs/<run>/effective-target.json` proves selected configuration only. In the
same directory, `snapshot-storage-<pid>.jsonl` records:

1. `snapshot_budget`: measured memory, selected sizes/bounds/storage modes,
   affordable and reconciled physical-block counts, native/separate/total
   planned allocation bytes. `allocation_completed=false`.
2. `snapshot_allocation`: actual storage-owner sizes, bounds, snapshot bytes
   and strides per page, final block count and total cache allocation bytes.
   `allocation_completed=true`, `device_validation=false`.

These records also print immediately to the terminal. Total bytes refer to
native cache plus separate snapshots; already-profiled weights, rotations and
workspaces are outside this cache budget. Allocation success does not prove
kernel completion, graph replay, model quality or throughput.

## Local verification and device boundary

Local tests execute the pinned native grouping, allocation, rank reconciliation,
MTP and prefix-cache contracts. They cover padding boundaries, 1024/2048,
odd/zero/max windows, invalid input, allocation failure without fallback,
insufficient memory, overrides, aliases, page reuse, prefix forks, chunked
prefill, page-boundary reads and all four MTP acceptance lengths. q1/q4/C4/C16
host dispatch checks assert the actual separate K/V/tag objects reach the
unchanged v4 writer/readers. Frozen kernel hashes and BF16 reference checks
are retained. Results are in `reports/snapshot_windows_20261022.json`.

The compiler-only check used local CANN 9.3 and explicit `ascend910b4`.
The device kernel library compiled and linked. After `torch_npu` was installed,
local Torch/Torch-NPU 2.14 headers required C++20, while the target Torch 2.10
project uses C++17; the complete Python extension build failed at that host
binding boundary. The deterministic automatic clean retry was stopped.
The local standard-header search path was supplied through environment only;
no kernel/build-rule changes were made. This is not a target CANN 9.1 build
or a complete extension pass. No NPU execution, capture/replay, model-quality
or performance pass is claimed.

For the user's fixed-command device run, check each worker's allocation
record against the controller budget and verify 1024/2048/MTP3, `separate`,
consistent final block counts and bounded total bytes. Native capture must
complete and subsequent decode must replay successfully. Larger-window
correctness remains a separate acceptance item: cross-page/chunked-prefill
requests, MTP accepted lengths 0–3, and (when explicitly enabling the existing
APC option) shared prefix hits/forks/recycling must pass against the frozen v4
oracle. The direct entry runs no probes and cannot certify these checks by
itself. No AISBench rerun or performance experiment is requested.

Only the padding-capacity restriction is removed. Windows beyond one physical
page remain unsupported; larger windows reduce available cache capacity.
No quality or throughput improvement is assumed.

## Speed and accuracy non-regression status

The new code runs during spec construction, budgeting and cache allocation.
It adds no per-token Python work, synchronization, kernel launches or alternate
numerical path. Kernel sources, frozen guard hashes, timers, v4 tolerances and
launch argv are unchanged. CPU reference, dispatch and storage checks are
local safeguards, not end-to-end speed or model-accuracy measurements.
Larger exact windows read more BF16 data and reduce the physical-block budget;
therefore speed and model accuracy must remain **unverified**, not "no
regression", until the user's device acceptance evidence establishes them.
