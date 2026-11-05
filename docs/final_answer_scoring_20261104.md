# Corrected final-answer scoring (2026-11-04)

**2026-11-05 acceptance clarification:** `oscar_final_answer_v1` is our local
alternative scoring policy, not the user's original AISBench/LongBenchv2
acceptance metric. The report field `corrected_metrics` describes an offline
regrade of the same predictions; it does not mean corrected service outputs.
Acceptance continues to use `original_metrics`, the unchanged 1,024-token
client cap, all 127 questions, and the original ten-run/top-three four-metric
requirement. The latest full rerun still has a gap; see the
[returned original scores](accuracy_regression_20261031.md#full-rerun-returned-2026-11-05-original-benchmark-gap-remains).

Archive #180. The user explicitly requested a fix after returning the `080634`
completion inspection. That report repeats verification of the same sixty
responses as `075444`; it is not another sixty model samples. The observed
bug is answer extraction from unfinished reasoning: A from `Article`, `Also`
or `Abstract`, B from `TPB:`, and letters from quoted plans or option lists.
The new evaluation path fixes those matches. It does not change PT generation,
model inference, the production output limit, or the installed AISBench source.

The frozen historical scorer remains available to reproduce 551/1270 versus
519/1270 (43.3858% versus 40.8661%). The new `oscar_final_answer_v1` policy is
separate and applies identically to both sides. Comparing an original score
on one side with a corrected score on the other is invalid.

## Policy fixed before rescoring

`tools/final_answer_scoring.py` takes **raw response text**, before the original
model postprocessor removes reasoning. Its parsing function never receives
the gold label.

- In this reasoning-model protocol, require exactly one closing marker and
  at most one opening marker, which must precede the closing marker. The
  opening marker can already be in the prompt and need not appear in the
  response. Absence of an opening marker does not establish that reasoning
  ended.
- Strip surrounding whitespace from the whole post-think suffix and require
  a full match of `[Tt]he correct answer is:?\s+\(([ABCD])\)\.?`.
  An exact answer sentence with optional colon/period is accepted; searching
  somewhere inside arbitrary prose is prohibited. Quotes, repeated answers,
  explanations outside this format, and malformed boundaries are rejected.
- A known finish reason other than `stop` is rejected. Historical missing
  finish reasons remain **unknown**. Exact syntax with unknown termination
  is counted under this syntax policy, with a separate count; it is not
  relabeled as verified EOS or a stopped response.
- A rejected/missing answer is `""`, receives zero credit, and remains in the
  full denominator. Status and answer coverage are reported separately.
  There is no accuracy computed only over accepted answers that could hide
  missing answers. This conservative format policy is not semantic grading
  of arbitrary free-form answers.
- The reusable parser supports explicitly declared answer-only models through
  `reasoning_required=False`, still requiring a full-response exact match.
  Historical rescoring always uses the reasoning-required policy above and
  the recorded marker strings; it does not infer a different mode per row.

This fixes evaluation behavior. It cannot recover an answer beyond a saved
1,024-token cutoff. It can remove accidental correct credit as well as wrong
letter matches, so the score is not guaranteed to increase. It also does not
remedy model failures to deliver an answer under the original token limit.

## Run the correction

The user has now completed this command in both containers (`082822` and
`082931` below). No repeat is needed; the instructions remain for reproduction.

**CPU-only. Run once in each of the two historical containers, sequentially,
either container first.** Use the same command in both. Each container has
access to different archived raw predictions; the first run exports its
corrected scores, and the second merges both. No old/new container labeling
or card selection is required. NPU IDs are provenance, not environment labels.
The known shared mount for this session is explicitly supplied below; scripts
have no hard-coded shared path and never prompt at runtime.

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --final-score --shared-dir '/softwarePlatform/l00918739'
```

This is actual rescoring of existing raw predictions, with no model requests,
NPU allocation, installation change, or repeated completion diagnostic. It
reproduces each original row and checks prediction hashes before applying
the corrected parser. CPU processes are bounded by available CPU affinity/
quota, task count and memory headroom. Receipts bind the policy/implementation,
original profile, prediction and question identities. Repeated receipts do
not add samples, incompatible versions are excluded, conflicts fail, and a
changed locally accessible input fails even when an older receipt exists.
Atomic receipt publication prevents partial-file reads.

The first run can report `status=completed, comparison_status=partial`; that
means the local correction/export succeeded and the other namespace is still
missing. A gap is emitted only after all twenty historical runs are available
with no local failures. The second command's `DIAG_FINAL_SCORE` includes:

- Original and corrected correct counts and accuracy, always using all
  1,270 responses per side once complete.
- Accepted, invalid/missing and unknown-finish counts, plus transitions from
  original to corrected credit.
- `original_gap_pp` and `corrected_gap_pp`, both **NEW minus OLD** in percentage
  points; missing runs, errors, and evidence/report paths.

All per-response corrected answers are saved in `final-score.json` under the
new diagnosis output directory. The source files and old reports are not
rewritten. Each summary is limited to 24,000 characters, leaving room for both
containers' summaries within the manual copy limit. Shared receipts allow
later inspection without labeling containers or repeating model inference.
If both sides' raw files are already visible in one container, its first run
can complete the comparison; a second execution then adds no evidence.

`final_answer_postprocess` is a reusable callable, but adding it to this
repository does not automatically replace another tool's installed evaluator.
The command above is the delivered corrected evaluator for these saved
predictions. Ordinary AISBench runs continue using their configured parser
until explicitly integrated with the new policy. Likewise,
`install_serve.sh --variant candidate` still serves the same model code;
server startup cannot fix an external client's answer extraction.

## What can be concluded about the gap

On the five selected completed questions, native, OLD PT and NEW PT already
agree on every full answer and each scores 16/20. The `de088…` question remains
wrong in all twelve completed responses, including native. Corrected scoring
does not turn that B into the gold A, and it does not implicate PT calibration.

The user returned the full historical rescoring below. It measures the same
archived responses using the new policy and preserves the original result.
It does not establish a model improvement, completion at the original token
budget or top-three/four-metric acceptance. No automatic quality-pass flag is
set.

## Historical rescoring returned (2026-11-04)

The CPU-only `082822.091127Z` report exported ten locally visible OLD runs;
its comparison was partial because NEW raw predictions were in the other
namespace. The `082931.838150Z` report merged all twenty runs and 2,540
responses: status/comparison completed, missing runs and errors empty,
inputs unchanged, rc=0 and cleanup complete. The latter report is
`/softwarePlatform/l00918739/oscar-accuracy-diagnosis-20261104T082931.838150Z/final-score.json`.
Its nonempty `namespace_missing` lists files unavailable in that container,
not missing merged evidence. Each command used twenty CPU workers; neither
performed model inference. The two reports do not add new model samples.

| Same 1,270 saved responses per side | OLD | NEW | NEW minus OLD |
| --- | ---: | ---: | ---: |
| Original correct / accuracy | 551 / 43.3858% | 519 / 40.8661% | −32 / −2.519685 pp |
| Strict final correct / accuracy | 277 / 21.8110% | 274 / 21.5748% | −3 / −0.236220 pp |
| Accepted answer format / coverage | 345 / 27.1654% | 353 / 27.7953% | +8 answers |
| Invalid or missing final answer | 925 | 917 | −8 responses |

OLD loses 274 previously correct credits and NEW loses 245; neither gains
correct credit. Their difference, 29, accounts arithmetically for the change
from a 32-credit gap to a three-credit gap. This does **not** prove that all
29 were individual lexical extraction errors or that 29 lost answers have
been recovered. The new policy also rejects missing boundaries and
nonconforming final formats; no new answer was generated.

Missing reasoning-end counts are 918 OLD and 912 NEW; invalid-format counts
are six and four; missing-final-answer counts are one each. All 2,540 finish
reasons remain unknown, including the 345/353 accepted answers. The historical
files therefore do not establish how many responses hit the output cap.
About 72% on each side receive zero under the strict policy. The smaller gap
has low answer coverage and cannot certify model equivalence or the original
acceptance requirement. Comparing accuracy only among accepted answers would
also select different response sets and would not solve that limitation.

No rerun was needed to finish the historical scoring diagnosis. The user
subsequently requested a **new full 127-question evaluation**; that is now the
active next step. Historical rescoring alone does not satisfy that request.
Saved incomplete text cannot supply its missing continuation, and the
five-question completed-answer diagnostic cannot certify the full set.

## Full-set protocol selected by the user (2026-11-04)

The user confirmed the separate benchmark client's `max_out_len=1024` and
explicitly selected **1,024 on both sides** for the rerun. Do not silently
substitute 4,096, the original OSCAR research benchmark's settings, or a new
sampling/scheduling protocol. This evaluation tests answer delivery under the
existing limit; the strict scorer cannot recover text beyond that limit.

Use the same effective service configuration and explicit launch options as
the user's `install_serve.sh` invocation. The client runs separately on the
real machine. `install_serve.sh` does not specify a per-response generation
limit: `max_num_batched_tokens=16384` is a scheduler budget, and
`max_model_len=262144` is a context limit. Neither replaces the client's
`max_out_len`. Record actual effective configuration rather than assuming
the launcher's defaults, especially for prefix caching and rear-card mode.

Both sides must use the same 127 questions, client request settings, and
versioned final-answer policy. Retain missing/invalid answers in the
denominator, report answer coverage and available termination evidence,
and preserve original-score results separately. Keep the existing ten runs
per side, top-three means and accuracy/easy/hard/short acceptance criteria;
one run or a small corrected mean gap does not establish acceptance.

The user supplied `ais_bench --models vllm_api_stream_chat --datasets
longbenchv2_gen --debug`, normally repeated ten times, and the model config
`/workspace/benchmark-3.1-20260119-master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`.
The search was cancelled. The unattended rerun is now available below.

## Unattended ten-run command

**CPU client + NPU inference. Run once in the benchmark-client container for
the currently configured, already-running service.** Execute from this OSCAR
checkout using the same Python environment as `ais_bench`. Keep the service
started by `install_serve.sh` running. The script does not start, stop, rebuild,
reconfigure, or switch a service. It performs **ten sequential full127-question
runs**, with the original client's warm-up/retry settings unchanged; do not
wrap this script in another ten-run loop.

```bash
git pull --ff-only && bash scripts/rerun_longbenchv2.sh --model-config '/workspace/benchmark-3.1-20260119-master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py' --shared-dir '/softwarePlatform/l00918739' --background
```

CPU preflight checks the actual AISBench executable's config search, loads its
model/dataset, requires1024 and all127 exact historical prompt/gold identities,
and binds easy/hard/short metadata to those prompts. It verifies the original
scorer implementation. Configuration, dataset and scoring sources are hashed
and checked before/after each round. Incompatible files fail before continuing;
the script neither filters long questions nor substitutes diagnostic prompts.

Each inference command is the supplied command plus an isolated `--work-dir`.
Original config, requests, installed AISBench code and saved original metrics
remain intact. After each successful run, the script reads its raw predictions,
requires127 unique questions, reproduces AISBench's four original metrics, and
writes a separate `corrected-score.json` with the frozen parser. No generated
text is sent through the old reasoning stripper before corrected scoring.
Both correct and wrong missing-answer credits are handled by the existing
strict policy; all questions stay in each applicable denominator. Known
non-stop responses are rejected; absent finish metadata remains unknown.

`--background` detaches the client runner after CPU preflight. `LONGBENCH_STARTED`
prints PID and output paths; progress, commands and full logs are saved under
a unique `oscar-longbench-rerun-*` directory. An owned client failure, two-hour
per-round timeout, changed input or scoring/coverage mismatch stops later
rounds and retains completed results. The existing server is not killed.
Keeping that server available overnight is still necessary.

For a two-service comparison, run this once per configured service endpoint,
sequentially and in either order. This is ten runs per side, not ten scripts.
Use each client's normal endpoint configuration; the script does not invent
an alternative endpoint or automatically switch containers. Run IDs/config
fingerprints and endpoint observations are recorded; neither execution order
nor NPU IDs assigns OLD/NEW. Client-side collection alone cannot authenticate
the running server revision/PT, so automatic quality acceptance remains
`not_established` pending that identity and a valid two-sided comparison.

Tomorrow read the results with this command: **CPU-only, once in any one
container that can read the shared directory; no model request or rerun.**

```bash
bash scripts/rerun_longbenchv2.sh --status --shared-dir '/softwarePlatform/l00918739'
```

Return the `LONGBENCH_STATUS` line. It includes completion/failure, per-metric
means and two explicitly distinguished top-three summaries: three runs
selected by overall accuracy, and independent per-metric top-three means.
The latter is not silently substituted for the former. Full per-round and
per-question evidence remains on disk. Status output is bounded to about
20,000 characters and reports omitted records. A smaller gap is not proof
that incomplete answers at1024 were recovered.

Local verification:44 CPU tests passed, including ten real subprocess calls
to a fixture client, failed-client stop, exact question/metadata binding,
all-row denominators, saved config/metric mismatch, input changes, detached
worker failure reporting and CPU status readout. The fixture client does not
perform inference; no NPU or real AISBench benchmark was run by the agent.
AISBench integration was checked against its published January2026
[client configuration manager](https://github.com/AISBench/benchmark/blob/42bb6858/ais_bench/benchmark/cli/config_manager.py)
and [evaluation task](https://github.com/AISBench/benchmark/blob/42bb6858/ais_bench/benchmark/tasks/openicl_eval.py).

## Local verification

CPU tests cover the reported word/quote/list counterexamples, complete correct
and wrong answers, missing/multiple/reopened markers, known truncation,
unknown finish reasons, unchanged gold labels, all-row denominators, genuine
shell execution through both simulated namespaces in either order, duplicate
receipts, source/receipt inconsistency, and avoiding device phases. These are
host tests with fixtures; the historical files are on the user's machine.

**144 distinct CPU tests passed** across the new parser/rescorer and existing
diagnosis, saved-question, score-audit, completion-control and completion-
inspection suites. `git diff --check` passed. No NPU or performance test was
run by the agent. To reproduce locally: **CPU-only, once in one development
container/environment** with the project checkout:

```bash
PY=$(python3 tools/discover_python.py) && TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" -m pytest -q tests/test_final_answer_scoring.py tests/test_accuracy_final_score.py tests/test_accuracy_diagnosis.py tests/test_accuracy_saved_questions.py tests/test_accuracy_score_audit.py tests/test_accuracy_completion_controls.py tests/test_accuracy_completion_inspection.py
```
