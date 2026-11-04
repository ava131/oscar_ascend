# Corrected final-answer scoring (2026-11-04)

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

The full historical gap after correction is **not yet measured**. The command
measures it on the same archived responses using the new policy, while keeping
the original −2.519685-point result visible. Even if the corrected gap shrinks,
this does not establish a model improvement, completion at the original token
budget, top-three/four-metric acceptance, or unbiased equivalence inferred
from the five selected questions. No automatic quality-pass flag is set.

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
