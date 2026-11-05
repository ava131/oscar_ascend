# Service numerical and output checks (2026-11-05)

Archive #175/#180/#181. The user requested one batch of checks to run on the real
machine, and confirmed `bash scripts/install_serve.sh --variant candidate`.
The original ten-run LongBenchv2 gap remains unresolved. This entry collects
evidence for a service fix; it neither replaces AISBench scoring nor changes
the normal candidate service.

## Run

**CPU + NPU. Run once in each of the two service containers, sequentially,
either container first.** Wait for the first command to finish and release
its resources before running the same command in the other container. No
old/new container labels are needed. Device IDs do not identify a version:
both 0–3 and 4–7 were used historically.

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
  --benchmark-report '/softwarePlatform/l00918739/oscar-longbench-rerun-20261104T092509-e1f20193/report.json'
```

Run in the terminal. Output is streamed there; detailed phase, HTTP, numerical
and failure evidence is saved under a unique `oscar-service-check-*` directory.
Return the final `SERVICE_CHECK_DONE` line from each container. It is also in
that directory's `summary.txt`; both summaries together fit the 65,535-character
copy limit. No runtime questions or placeholder paths are required. An explicit
`--service-config` can replace `--install-variant` for a different already
confirmed launch; the agent must assemble that full command before execution.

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

Retry the command above in both containers, sequentially in either order;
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
- Requests are serial token-ID completions, rather than a replay of AISBench's
  streaming chat/concurrency path. They use the current local chat template,
  applying any explicit saved `enable_thinking` boolean. Missing mode evidence
  stays unknown; it is not silently treated as disabled.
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

- Audit all 1,270 saved responses for recorded finish reason, recorded output
  token count, thinking markers and answer syntax. Unknown historical finish
  metadata stays unknown. No retokenized length is presented as API usage.
- Inspect hash-bound saved client settings/configuration literals, current
  tokenizer/template evidence and service/model generation controls. Static
  Python literals do not establish which values reached an historical HTTP
  request. Missing nested kwargs in an old report remain a coverage limitation.
- After numerical collection, submit an ordinary, unforced repeat for each of
  the four real questions in every service. The collector verifies that it
  bypassed forcing for those request IDs. Save raw responses, API usage,
  `finish_reason` and syntax classification separately. These selected current
  completions are not a full benchmark or a historical wire replay.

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
PY=$(python3 tools/discover_python.py) && TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" -m pytest -q tests/test_service_trace_identity.py tests/test_service_trace_boundaries.py tests/test_service_trace_runtime.py tests/test_service_trace_compare.py tests/test_service_output_audit.py tests/test_service_precision_round.py
```

Failure stops later expensive services; incomplete numerical coverage remains
`partial`. Cross-container pairing uses actual model/config/helper identities
and shared evidence, never container order or card numbers. Missing peer
evidence is not a zero difference. Only a subsequent service change followed
by the original 127-question, ten-run/top-three four-metric evaluation can
establish that the LongBenchv2 gap is closed.
