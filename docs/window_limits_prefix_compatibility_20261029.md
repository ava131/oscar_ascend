# Sink/recent limits and prefix-cache compatibility

Date: 2026-10-29. Scope: current repository configuration and source review.

## Conclusion

The current defaults, **sink=1024 / recent=2048 / MTP3**, fit both the
prefix-cache-disabled and prefix-cache-enabled physical-page layouts described
below. The implemented physical-page snapshot path supports prefix caching.
Prefix caching remains **disabled by default** by `tools/serving_variants.py`.

## Upper limits

`SnapshotLayout` in `oscar_ascend/lifecycle.py` enforces:

```text
0 <= sink_tokens <= B
1 <= recent_tokens <= B - speculative_tokens
```

`B` is the runtime physical FULL-page token capacity, derived by
`HybridPageLayout` in `oscar_ascend/layout.py` from the native SSM storage,
INT2 token size, and native cache-mode alignment. It is not a universal constant.

For the documented model geometry with the current 144-byte INT2 format:

| Prefix-cache mode | Physical FULL-page capacity B | Maximum sink | Maximum recent with MTP3 |
| --- | ---: | ---: | ---: |
| Disabled / native `none` | 2688 | 2688 | 2685 |
| Enabled / native `align` | 2304 | 2304 | 2301 |

For this geometry, a configuration intended to work in **both modes** must use
**sink <= 2304 and recent <= 2301**. These are layout limits, not performance
recommendations. Different runtime model/cache geometry can change the limits;
startup snapshot records report the actual bounds.

The limits apply separately: `sink + recent + speculative` need not fit within
one FULL page. The sink region and recent ring are separately addressed, and
recent reads can cross physical-page boundaries. With the current defaults,
`1024 <= 2304` and `2048 + 3 = 2051 <= 2304`, so both modes satisfy the bounds.

## Why the current windows support prefix caching

- Exact BF16 snapshots belong to native physical page IDs, preserving immutable
  shared prefix pages, private forked tails, and page reuse/tag checks.
- Large windows that exceed native padding use persistent separate snapshot
  storage. Its actual cost is included before final cache-block allocation.
- The recent ring retains three additional speculative positions for MTP
  rollback. Snapshot buffers are allocated before graph capture.
- The prefix-checkpoint policy supports native `align` mode, joint FULL/GDN
  boundaries, and checkpoint reference retention for active requests.

This conclusion applies to the established physical-page snapshot path, not
the separate experimental compact/request-window layouts. Larger exact windows
consume more memory and reduce available cache-block capacity; the maximum
legal sizes do not establish optimal speed or quality.

## Evidence and scope

### One-command real-machine verification

```bash
bash scripts/test_prefix_cache.sh
```

No arguments are required. Run from the repository in the normal deployment
Python environment. The script reads `configs/target.json`, applies the shared
candidate preset, and enables prefix caching in a run-local effective config.
It does not edit `target.json`; model, devices, port, sink/recent, MTP, graph,
and token budget come from the normal configuration.

It runs the normal dependency/plugin/kernel build and rotation preparation,
starts its own service, then sends four 8192-token/16-output-token requests:
cold, identical repeat, changed-suffix shared-prefix fork, and repeat after
the fork. Each reuse request must complete and increase the local prefix-cache
hit-token counter. Query-counter publication is awaited before proceeding;
missing metrics, a reuse miss, request/build failure, or incomplete cleanup
fails the run. A busy configured port is rejected without touching its owner.

Full build and server logs stream to the terminal. Source/effective config,
prompt IDs, responses, raw metrics, phase exits, server lifecycle/cleanup, and
`result.json` are saved under `logs/prefix-cache-<UTC timestamp>/`. The owned
service is stopped after the test, including failure/interruption cleanup.
This is a real-service reuse smoke, not numerical, performance, eviction-stress,
or exhaustive concurrent-lifecycle acceptance. The existing synthetic
`tools/probe_prefix_cache.py` uses 64/256 and does not validate 1024/2048 by itself.

This conclusion is based on source review and existing local validation.
`reports/snapshot_windows_20261022.json` records **432 passed and 2 subtests
passed**. Its documented coverage includes large-window geometry, prefix forks,
page reuse, boundary reads, and MTP rollback. Those are historical local checks,
not a new test run or device acceptance for `c8712740`.

The user's positive LongBenchv2 result for
`c87127409da59b0d0b6e70ed3609095353905600` did not specify whether prefix caching
was enabled. It therefore does not independently establish prefix-cache
correctness, hit rate, graph replay, or performance for that revision.

## References

- [Window layout, bounds, budget, and validation](sink1024_recent2048.md)
  (archive references #27/#34/#36/#37–49/#127–129).
- [Prefix checkpoint alignment](prefix_checkpoint_alignment_20261023.md).
- [Prefix checkpoint retention](prefix_checkpoint_retention_20261023.md).
- [Reported LongBenchv2 quality](longbenchv2_c8712740_20261029.md).
- Source: `configs/target.json`, `oscar_ascend/lifecycle.py`,
  `oscar_ascend/layout.py`, `oscar_ascend/integration/snapshot_budget.py`,
  `oscar_ascend/integration/prefix_checkpoint.py`, `tools/serving_variants.py`.
