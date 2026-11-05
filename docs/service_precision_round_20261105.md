# Service numerical and output checks (2026-11-05)

Archive #175/#180/#181/#182. The user requested one batch of checks to run on the real
machine, and confirmed `bash scripts/install_serve.sh --variant candidate`.
The original ten-run LongBenchv2 gap remains unresolved. This entry collects
evidence for a service fix; it neither replaces AISBench scoring nor changes
the normal candidate service.

## Self-attention capture repair (#184)

Run073804 verified all five prefixes and selected logit steps on all four
ranks, but each rank skipped702 self_attn_output records because the capture
stamp remained zero. All skips were this category, not padding limitations.
The pinned Ascend full-attention forward writes its explicit output argument
and returns None. The observer now handles this contract for self_attn as well
as linear_attn. Stamp and coverage gates remain strict. CPU compiled-hook
tests exercise actual attachment with positional and keyword calls; they do
not establish NPU graph replay or accuracy acceptance. Use the command below
once in one container to validate the repaired capture and collect comparisons.
Production attention, PTs, request settings and the4096 benchmark are unchanged.

## Run

**CPU + NPU. Run once in one arbitrary service container with both PT artifacts
and the required evidence available through the shared directory.** Different
tests may run in different containers, in any order; no container has a fixed
OLD/NEW or test role. A duplicate run in the other container is not required.
Device IDs do not identify a version:
both 0–3 and 4–7 were used historically.

Identify and compare results by recorded commit, build, PT hash, effective
configuration and request protocol. Share saved PTs, predictions, logs and
identity records; recreate live KV/GDN state and runtime caches locally.
Missing or incompatible evidence remains explicit. Another container run is
needed only for a specific environment comparison or unavailable evidence.
Concurrent tests require nonoverlapping physical NPUs and nonconflicting
endpoints; otherwise run sequentially in arbitrary order. This clarification
supersedes earlier two-container instructions for this diagnostic.

Within each container, the service and its actual AISBench client run together.
The `/workspace` trees are local to each container; only the explicit shared
evidence directory must be visible from both. A missing path is requested by
the agent before assembling the command, never by a runtime prompt.

Stop the existing foreground service with Ctrl+C before starting this batch.
The script refuses an occupied configured port, starts its own services, and
cleans up only its owned process groups. Do not run `install_serve.sh` alongside
it. The local target config determines the port and devices exactly as for the
confirmed candidate command; the saved benchmark endpoint is reported
separately and is not substituted for the service port.

```bash
git pull --ff-only && bash scripts/check_service_precision.sh \
  --install-variant candidate \
  --shared-dir '/softwarePlatform/l00918739' \
  --benchmark-report '/softwarePlatform/l00918739/oscar-longbench-rerun-20261104T092509-e1f20193/report.json' \
  --client-model-config '/workspace/benchmark-3.1-20260119-master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py'
```

Run in the terminal. Output is streamed there; detailed phase, HTTP, numerical
and failure evidence is saved under a unique `oscar-service-check-*` directory.
Return the final `SERVICE_CHECK_DONE` line from the test. It is also in
that directory's `summary.txt`; two summaries together fit the 65,535-character
copy limit. No runtime questions or placeholder paths are required. An explicit
`--service-config` can replace `--install-variant` for a different already
confirmed launch; the agent must assemble that full command before execution.

## Native capture failure and revised round

The returned `20261105T021420-c4829197` and `20261105T020258-3bc0fbf3`
runs completed the CPU output audit, then failed in the first native arm.
The server became healthy and received a 20,570-token prompt. Its scheduler
assigned the first 16,384 tokens; the diagnostic's `collector.begin` raised
`actual scheduled token extent exceeds model input storage` before native
forward execution. All four ranks reported the same failure, and the request
returned HTTP 500. Later PT arms were not started. Cleanup/release passed;
the earlier `inputs_unchanged=null` meant final verification was not reached.

Native preprocessing can legally pass `input_ids=None` with text-derived
`inputs_embeds`. The old observer rejected that form. The repair binds the
actual forward signature without changing arguments, records input shapes and
scheduler extents before validation, and accepts text embeddings only with
verified native preprocessing and matching device staging storage. It rejects
ambiguous multimodal/soft-prompt/parallel handoffs; it does not clamp counts or
substitute saved prompt IDs. CPU tests execute the native preprocessing AST for
the 16,384+4,186 split and subsequent speculative decode. Remote tensor shapes
were absent from the supplied traceback, so real-machine confirmation remains
necessary.

The revised round separates ordinary and numerical stages. Ordinary AISBench
controls run first with capture/forcing disabled at the worker request boundary.
The installed graph observation copies remain present; these are instrumented
controls, not production performance measurements. A numerical failure remains
a failure, but after successful cleanup the remaining distinct PT arms can
still collect ordinary evidence. Numerical retries and duplicate restart arms
are then withheld. Startup, client identity, input-integrity or cleanup failure
halts later services. The first exception is preserved, secondary errors are
listed, and protected inputs are checked in `finally` even after failure.

## JSONL preparation failure and repair (2026-11-05)

The returned runs `20261105T015056-b53463c7` (port 9090) and
`20261105T015137-5f065bea` (port 1010) both failed with
`JSONDecodeError: Unterminated string starting at: line 1 column 146 (char 145)`.
Both reported `arms=[]`: no diagnostic service arm started. Their
`inputs_unchanged=null` is an uncompleted check, not evidence of changed inputs.

Local reproduction found that the new prediction reader used decoded-text
`splitlines()`. It splits U+0085/U+2028/U+2029 inside otherwise valid JSON
strings. A valid JSONL fixture reproduced the exact reported column 146 error.
The earlier successful benchmark reader framed records as bytes. The remote
failing source file has not been inspected, so the matching reproduction does
not establish which character was present in that file.

The repaired reader splits only LF bytes, accepts CRLF without rewriting,
and checks the hash of the same bytes it parses. It preserves Unicode prompt
and response text and still rejects malformed/truncated records and changed
inputs. JSON failures now report the source path, physical JSONL record,
line and column. Phase checkpoints are printed and saved; a failure traceback
is printed to the terminal and saved as `error-traceback.log`, with its path in
`SERVICE_CHECK_DONE`. The original scorer, PTs, service settings and output cap
are unchanged. This fixes a diagnostic preparation defect, not the accuracy gap.

Retry the command above in one arbitrary container with shared artifacts;
no additional ten-run benchmark is needed for this repair. Preparation is CPU;
the subsequent six service arms use NPU. The command still takes all paths as
arguments and asks no runtime questions.

## What the batch checks

The CPU preparation verifies the saved ten-round original scores and inputs,
retained binaries, model content identity, service configuration, both PT
constant identities and helper sources. Model hashes are streamed with bounded
parallelism; a final content check and per-arm file-stat checks detect changes.
The historical service checkout is selected by the retained complete CANN
source map. Its selected Python revision is recorded as a reconstruction, not
proof of the server that produced the latest client report.

Six services run sequentially: native, old PT, new PT, then new PT, old PT,
native again. Each uses the same service argv, APC, MTP, graph and token-budget
settings. The intentional diagnostic interventions are disclosed in the report:

- CPU startup uses symmetric historical native defaults, omitting the normal
  OSCAR-only startup thread boost. Request-thread defaults are retained.
- A fresh compiler-cache directory per arm ensures graphs contain the new
  observation copies; existing caches are not deleted.
- First, the installed AISBench adapter makes serial streaming chat requests
  through a byte-preserving loopback observer. It uses its real configuration,
  retriever, request serializer, stream parser and model postprocessor. Its
  normal Python interpreter is discovered from the `ais_bench` executable.
  A CPU stub checks these interfaces before any model starts. Endpoint routing
  to the owned service is explicit; the normal benchmark config is not edited.
- Then token-ID numerical requests use the actual baseline client messages
  and supported sampling/template options. Unsupported adaptation blocks that
  numerical stage and retains the ordinary checks. Local rendering and server
  render-endpoint evidence are reported separately; this is not historical
  wire replay or the full concurrent benchmark.
- A bounded prefix from saved generated text is forced identically across
  arms. This rejects speculative extra tokens and changes natural MTP
  acceptance. The prefix is retokenized text, not authenticated historical
  output IDs. The bound is at most 128 tokens and is reduced when a selected
  saved answer is shorter; actual selected steps are recorded.

Four questions are selected deterministically using original scores: two drops,
one gain and one stable case. A synthetic budget-plus-four-token prompt is
added when it fits the unchanged explicit context/batch budget. It tests whether
the actual scheduler exercises a short prefill; input length alone does not
certify that route. Each request retains the 1,024 output cap.

Observation copies are installed before warmup/capture. Device execution stamps
and logical indices bind sampled layer outputs, full-vocabulary target logits,
GDN committed conv/SSM state, and OSCAR rotation, centering, finalization and
new-token storage boundaries. Packed-byte and exact-window coverage is limited
to the supported, tag-verified storage layout. Unsupported layouts, padding,
mixed/PCP mappings or missing replay are explicit skips. Bounded samples do not
certify every tensor element or every layer.

Comparisons require identical actual token prefixes, positions and logical
metadata. Reported differences include maximum absolute error, RMS and cosine,
with same-point restart observations. The earliest *observed* changed layer is
not necessarily the first defective operation. There is no new numeric pass
threshold or automatic quality verdict.

## Thinking mode, answer format and truncation

The user expects thinking disabled and concise multiple-choice answers. The
batch checks this expectation rather than inferring it from the dataset type:

- Audit OLD, NEW and latest rerun separately (1,270 responses per complete
  cohort), retaining hashes, literal markers, separate reasoning fields and
  recorded termination/token metadata. Fresh versioned behavior receipts merge
  across the shared directory in either container order. Missing local raw
  files are distinguished from missing merged evidence; old summary flags are
  not silently promoted to fresh observations. Unknown metadata stays unknown.
- Inspect hash-bound saved client settings/configuration literals, current
  tokenizer/template evidence and service/model generation controls. Static
  Python literals do not establish which values reached an historical HTTP
  request. Missing nested kwargs in an old report remain a coverage limitation.
- Before numerical collection, submit the four real questions in three modes:
  unchanged configuration, explicit `enable_thinking=false`, and explicit
  `enable_thinking=true`. Each retains the 1,024 cap. The CPU preflight requires
  explicit mode controls to reach the actual top-level HTTP template kwargs.
  Save raw request/SSE bytes, content and reasoning channels, `[DONE]`, finish
  reason, usage when supplied, client-assembled prediction and postprocessing.
  Server render results show the effective prompt when the API supports them;
  unsupported rendering and missing usage remain explicit missing details.
- Compare per-case client output across modes, PT arms, restarts and compatible
  environments without replacing the scorer. Incompatible contracts—including
  the two failed prior runs—get field-level differences instead of being
  silently ignored. No identity is inferred from container order or NPU IDs.

`finish_reason="length"` is evidence that generation hit a length bound.
`finish_reason="stop"` indicates normal stop semantics; being exactly at the
cap alone does not establish a lost answer. Missing `</think>` alone proves
neither truncation nor disabled thinking. Empty thinking tags are distinguished
from nonempty text before the end marker. Single letters, answer sentences,
post-think forms and extra prose are counted separately without grading them.

## Comparison with official sources

Sources checked on 2026-11-05. The published sources are comparison references;
the real machine's hash-bound installed config remains the experiment evidence.

| Item | Published behavior | Relation to returned evidence |
| --- | --- | --- |
| Official direct-answer prompt | Requests `The correct answer is (X)`, not only a bare letter. | A concise answer sentence is expected; a long unfinished discussion does not satisfy that requested format. |
| Official prediction script | Direct mode uses 128 output tokens; CoT mode uses 1,024 for reasoning, followed by a separate 128-token answer request. | This differs from treating one 1,024-token response as necessarily a short direct answer. The user's 1,024 protocol remains unchanged. |
| AISBench `longbenchv2_gen` | Published prompt includes a step-by-step instruction and the answer sentence; it selects `first_option_postprocess`. | The returned prompt excerpts contain that instruction. Dataset prompting and the model's thinking-mode flag are separate controls. |
| Original official answer extractor | Searches the answer phrase, with or without parentheses, after removing asterisks. | It is distinct from both AISBench's broader fallback patterns and our optional strict post-think policy. None is substituted for the user's original acceptance scorer. |

References: [official direct prompt](https://github.com/THUDM/LongBench/blob/main/prompts/0shot.txt),
[official prediction and extraction code](https://github.com/THUDM/LongBench/blob/main/pred.py),
[official CoT answer prompt](https://github.com/THUDM/LongBench/blob/main/prompts/0shot_cot_ans.txt),
[AISBench dataset prompt/config](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/longbenchv2/longbenchv2_gen_75fbba.py),
[AISBench model parameter documentation](https://ais-bench-benchmark.readthedocs.io/en/latest/base_tutorials/all_params/models.html).

The earlier 1,024-token diagnostic had 94/96 responses ending with `length`.
That is confirmed cutoff evidence for those diagnostic requests, not proof
that the separate historical AISBench requests had the same thinking settings
or finish reason. Their saved outputs contain extended reasoning and accidental
letter matches; that observation does not prove PT calibration was contaminated
or establish how much of the original accuracy gap a service fix will recover.

## Validation and decision boundary

The revised #182 round passed **307 CPU tests** across ten modules, including
21 native-preprocessing input-form tests and 20 client-wire tests. The client
tests also ran with an isolated real mmengine 0.10.7 installation: native
`Config.dump`/reload and class-valued configuration were exercised. The actual
installed AISBench distribution and NPU stack are unavailable locally; the
real-machine CPU preflight checks those interfaces before service startup.
Shell syntax, CLI help and diff checks passed. Production code, frozen kernels,
PT constants, installed client files and benchmark scoring were not changed.

Local validation after the JSONL repair passed **236 CPU tests** across the six test modules,
plus shell syntax, CLI help and diff checks. These fixtures cover actual-prefix binding, native sampler
bookkeeping, bounded graph-copy hooks, GDN/storage index validation, source
identity, unforced-repeat isolation, original-output audits and full six-arm
orchestration including cleanup failures. Eight added regressions cover real
10×127 record parsing/scoring with Unicode separators, LF/CRLF JSONL and JSON,
malformed records, hash rejection and main-entry failure reporting/lock release.
The 10×127 fixture is synthetic CPU evidence, not a new benchmark run.
No NPU, full graph replay, new model
quality or performance acceptance has been run by the agent.

**CPU-only; one local development environment, not both real containers:**

```bash
PY=$(python3 tools/discover_python.py) && TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" -m pytest -q tests/test_service_trace_identity.py tests/test_service_trace_boundaries.py tests/test_service_trace_runtime.py tests/test_service_trace_input_forms.py tests/test_service_trace_compare.py tests/test_service_output_audit.py tests/test_service_precision_round.py tests/test_service_history_audit.py tests/test_service_contract_audit.py tests/test_service_client_wire.py
```

Startup/client/identity/cleanup failure stops later services; numerical failure
retains successful ordinary evidence and suppresses further numerical attempts.
Incomplete numerical coverage remains explicit. Cross-container pairing uses actual model/config/helper identities
and shared evidence, never container order or card numbers. Missing peer
evidence is not a zero difference. Only a subsequent service change followed
by the original 127-question, ten-run/top-three four-metric evaluation can
establish that the LongBenchv2 gap is closed.

## Trace-prefix repair (#183)

The returned worker error in both 031731 and 045949 was the diagnostic's own
1027-token assertion. It counted worker sampler IDs before scheduler trimming,
not emitted HTTP tokens. Capture now ends at the verified controlled prefix
(maximum128), while ordinary service generation continues. No sampler reads or
forcing resume after that prefix. Observe mode bounds only saved data, never
changes sampled output. Metadata uses captured_prefix_tokens; the legacy
raw_output_token_ids field is explicitly a bounded worker prefix. HTTP token
usage and finish reason remain independent checks.

CPU+NPU: execute once in one arbitrary service container with shared artifacts,
with existing services stopped. The script starts and cleans all six diagnostic
arms itself. Historical reports used windows2024 and1024; these are report
settings, not container identities. Native/OLD/NEW comparisons hold the selected
window and service commit fixed. Cross-container
incompatibilities are reported rather than hidden. The separate4096 benchmark
must not run concurrently on the same devices.

```bash
git pull --ff-only && bash scripts/check_service_precision.sh \
  --install-variant candidate \
  --shared-dir /softwarePlatform/l00918739 \
  --benchmark-report /softwarePlatform/l00918739/oscar-longbench-rerun-20261104T092509-e1f20193/report.json \
  --client-model-config /workspace/benchmark-3.1-20260119-master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py
```

This selected numerical diagnostic retains1024 HTTP output cap and a controlled
prefix of at most128. It is distinct from the full4096 thinking-disabled run.
Return SERVICE_CHECK_DONE; it now preserves worker_failures, sink_tokens and
window_differences even when repeated ordinary comparison details are omitted.
Earliest captured divergence is a localization clue, not a causal defect proof.

Local validation for #183:190 distinct CPU checks across trace runtime, native
input forms, tensor comparison, round orchestration, contract auditing and
boundary capture passed (focused rerun after summary corrections). Shell syntax
and git diff whitespace checks passed. No NPU run, performance or model-quality
acceptance was performed locally.
