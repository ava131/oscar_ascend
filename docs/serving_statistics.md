# Live serving statistics and standalone analysis

Archive #130/#157/#171/#177: host observations do not establish device speed,
model quality, or that the native ArgSort warning caused the measured regression.

Normal candidate serving automatically prints `[oscar-stats] SUMMARY` every
30 seconds (including idle periods after the first request), and on graceful
shutdown. Each summary has **interval** and **cumulative** views:

- Completed request cohorts, counts, mean scheduler-observed TTFT/E2E/TPOT.
- Combined local/external/fresh token shares using one prompt-token denominator,
  plus deduplicated request reuse. Preempted, streaming and aborted requests are
  separately labeled and excluded from this cache-coverage denominator.
- Decode-only batch count, mean batch size, emitted tokens and host-observed
  schedule-to-result latency. Overlapping async durations are not throughput.
- Lookup attempt outcomes explaining save publication delays, load saturation,
  local-only coverage and missing required objects. Attempts are not requests.

`zero_prompt_compute` and `logits_only` (at most one prompt token recomputed)
are separate from `full_checkpoint_with_tail`. A maximum valid checkpoint can
still require thousands of prefill tokens. Empty cohorts print N=0/null timings.
Request times are observed by the scheduler, not AISBench or network clients.
Fully cached requests can still share batches with other requests doing prefill.

The launcher prints `statistics_dir`; the scheduler prints its JSONL filename.
One completed-request record plus lifecycle/transfer records and periodic
aggregates are written by a background thread. The queue holds at most4096
records; saturation drops diagnostic records, never blocks inference. Summaries
report dropped records, persistence errors and unfinished work. Abrupt process
death can lose the unflushed tail. JSONL files are append-only per run; use
normal run-log retention. No raw prompts/token IDs are logged.

OSCAR does not print MTP counters or summaries during serving. Raw MTP
accepted/drafted/event/position counts (including decode-only and request-cohort
counts) remain in the JSONL journal. Acceptance rates and mean acceptance length
are calculated only by `tools/analyze_mtp.py`. Native vLLM `SpecDecoding metrics`
logging is unchanged and remains usable by the standalone baseline analyzer.

MTP configuration remains in `configs/target.json`:

```json
"speculative_config": {
  "method": "qwen3_5_mtp",
  "num_speculative_tokens": 3,
  "enforce_eager": true
}
```

Depths1/2/3 are configurable; default remains3. The launcher prints the selected
configuration and the scheduler reports the effective draft depth. Eager here
applies to drafting; target graph settings remain separate. Fixed historical
MTP3 timing experiments retain their own restrictions. Host tests are not NPU
certification of all depths.

## Independent MTP tool

No OSCAR runtime, PyTorch, NPU, or additional baseline instrumentation is needed:

```bash
python3 tools/analyze_mtp.py --log baseline.log
python3 tools/analyze_mtp.py --baseline baseline.log --candidate oscar.log --output comparison.json
```

Native `SpecDecoding metrics` integer counts are interval counts, summed without
assuming10-second windows. Acceptance is total accepted/total drafted, never an
average of percentages. Text means and per-position values are rounded window
observations; aggregate exact mean/positions are unavailable without exact draft
event counts. The script retains those observations and highlights recent ones.
JSONL statistics can also be passed as input: the latest cumulative snapshot per
run supplies exact event counts, including zero-effective-draft events. Text in
the same file is not double-counted. Reset segments, duplicate timestamp/identity/
payload records, malformed lines and partial telemetry are reported. Unidentified
engine/process fields remain unknown. Logs without timestamps cannot be safely
deduplicated. No throughput is reconstructed from rounded timestamps.

## Cache and request analysis

```bash
python3 tools/analyze_cache_reuse.py --input /path/to/run/statistics --output cache-reuse.json
```

The report groups exact token fingerprints, shows repetition counts and arrivals
before the first observed checkpoint publication, summarizes lookup reasons and
transfer events, and computes request-cohort latency percentiles. Native cache
identities are recorded separately: identical tokens with different salt/LoRA or
other native identity inputs do not guarantee reusable state. Missing publication
events are inconclusive if the log is partial. A selected lookup followed by a
retry without allocation is labeled as such, not assumed to be an HBM failure.

For25 unique prompts repeated10 times,90% request reuse assumes only the first
25 are cold and later arrivals can access a published compatible checkpoint.
With29952-token checkpoints and8500390 total prompt tokens,225 checkpoint reuses
represent approximately79.3% combined token coverage, not90%.

Future native runs may optionally collect the same host statistics using the
installed plugin with `OSCAR_ENABLED=0 OSCAR_SERVING_STATS=1` and an optional
`OSCAR_SERVING_STATS_DIR`. If `VLLM_PLUGINS` is explicitly restricted, include
`oscar_ascend` along with the native plugins. This mode installs scheduler
observers only, without OSCAR attention/checkpoint/timer hooks. It is not required
to analyze existing baseline logs. Native local/external coverage is reported
only when request statistics expose those fields; missing coverage is not0.

Validation is host-only. Native scheduling, file write-through, inference math,
frozen kernels and existing timer modules are unchanged. The boolean GDN sort
hook uses exactly representable0/1 float32 keys with stable ordering; non-boolean
keys retain the native implementation. Activation is printed once per process.
