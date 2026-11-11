# Serving statistics

Archive #130/#157/#177: host observations do not establish device performance.

Normal OSCAR scheduling prints `[oscar-stats] DECODE_BATCH_SUMMARY` every
30 seconds when completed batches arrive, and at graceful shutdown. The
decode-only classification is captured before native token advancement.
`logits_only` requests have at most one prompt token remaining at their first
execution. Their TPOT is observed at scheduler output processing, not at the
client. Full checkpoint hits can still have substantial prefill tails.

Existing `[oscar-offload] SUMMARY` records now contain deduplicated completed
request reuse and combined token reuse fractions. Async resume preserves the
original admission coverage. Empty denominators produce null.

MTP settings already live in `configs/target.json`, under `speculative_config`.
Supported configured depths are 1, 2 and 3; default remains 3 with eager
drafting. This is host validation, not hardware certification of each depth.

The independent standard-library script needs no OSCAR runtime:

```bash
python3 tools/analyze_mtp.py --log baseline.log
python3 tools/analyze_mtp.py --baseline baseline.log --candidate oscar.log --output comparison.json
```

Acceptance uses summed accepted/drafted integer counters. Raw interval records
are retained in JSON. Missing integer counters are warnings. Use one original
log per run: copied/overlapping fragments are not deduplicated in this version.

Remaining implementation work: full request lifecycle cleanup and TTFT/E2E
cohorts, interval rather than cumulative summaries, background structured
persistence, exact per-position MTP aggregation, baseline statistics-only
registration, prompt fingerprints/publication correlation, and the separate
cache analysis command. This is a partial delivery of the agreed plan.
