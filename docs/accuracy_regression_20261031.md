# c8712740 → 9f29433 accuracy investigation

Archive #163/#174/#175/#176/#177/#178/#179/#180. Source/host investigation and subsequently
user-executed device diagnostics are recorded separately below. There is no
accepted model-quality fix. Production behavior is unchanged.

## Full rerun returned (2026-11-05): original benchmark gap remains

The user returned `LONGBENCH_DONE` for
`/softwarePlatform/l00918739/oscar-longbench-rerun-20261104T092509-e1f20193/report.json`:
ten completed runs, 127 questions per run, `max_out_len=1024`, inputs unchanged.
The endpoint is `127.0.0.1:9090`, model `qwen3.8`. Client config SHA256 is
`87e4e12cf9998103a3fdbbbf9cb436a57675be686e5a7bfb025174f094c35beb`;
question-set SHA256 is
`525123d345a1289f253569445c3e12f389f8e6d87c07b02d5de5a63d1008ae5a`.
These are user-returned summary facts, not a new local inspection of the
machine's raw predictions or server process. Server revision and loaded PT
are not established by this client report. Device IDs, port and execution
order do not establish them.

| Original AISBench metric | Historical OLD | Returned rerun | Difference (pp) |
| --- | ---: | ---: | ---: |
| Ten-run mean accuracy | 43.385827% | 41.102362% | -2.283465 |
| Top-three mean accuracy | 45.931759% | 43.044619% | -2.887139 |
| Top-three mean easy | 50.387597% | 53.488372% | +3.100775 |
| Top-three mean hard | 43.650794% | 37.698413% | -5.952381 |
| Top-three mean short | 45.931759% | 43.044619% | -2.887139 |

The returned top three are runs 2/7/10, selected by overall accuracy; all
four metrics use those same runs. The historical OLD selection and its tie
rule are preserved in the Observed regression section below. This is a
descriptive comparison against the recorded historical baseline, not a new
seed-paired or authenticated same-service comparison. The original quality
gap is still present; the report does not establish quality acceptance.

The actual evaluation chain is AISBench request -> vLLM response -> AISBench
postprocessing and evaluation. The rerun wrapper executes the user's original
AISBench command ten times, adding only isolated work directories. It checks
that independently reproduced original metrics match the saved AISBench
results. `original_metrics` therefore reports that original evaluation.
The additional `corrected_metrics` is computed afterward from the same raw
responses by `oscar_final_answer_v1`. It is not used by vLLM, fed into PT
calibration, or installed over the user's AISBench evaluator.

The local alternative policy gave a mean of 21.496063% and a top-three mean
of 22.834646% in this report. Those numbers do not repair the original result.
Previous evidence that the permissive extractor reads letters from reasoning
remains useful for diagnosis, but neither regrading those outputs nor the
five-question 4,096-token experiment satisfies the fixed 1,024-token task.
Delivering a usable answer within the agreed budget is part of service
performance under that task. The numerical/PT cause of the remaining service
gap is unresolved, and no production fix was delivered by the scoring work.

Use the unchanged original AISBench metrics for subsequent acceptance.
Keep the local policy as a separately named diagnostic only. Do not request
another unchanged ten-run evaluation merely to confirm this already observed
gap; a future acceptance rerun needs a concrete service change to evaluate.
This update records the result and corrects the evaluation priority; it
changes no service, scorer, client configuration, PT or kernel.

## Earlier historical rescoring (2026-11-04)

2026-11-04: the user returned completed `082931` corrected scoring
after the partial `082822` export. All twenty historical runs/2,540 responses
are covered, with unchanged inputs and no missing merged runs or errors.
OLD/NEW strict final scores are 277/1270 (21.8110%) and 274/1270 (21.5748%):
the gap is −0.236220 pp, versus the preserved original −2.519685 pp. Only
345/353 responses have accepted final formats; about 72% on each side receive
zero, and historical finish reasons remain unknown. This is a metric-policy
result, not model improvement or full quality acceptance. The historical
diagnosis is complete; no repeated historical rescore is needed. The user
subsequently requested fresh evaluation of all 127 questions and confirmed
the existing client limit: 1024 tokens on both sides, with the same effective
`install_serve.sh` service settings. The supplied independent AISBench command
is now wrapped for ten unattended runs with separate corrected scoring. See
the [full-set command](final_answer_scoring_20261104.md#unattended-ten-run-command).
The installed external AISBench evaluator is not implicitly modified.

## Next-round execution-time requirement (2026-11-04)

The user requests documentation only for now: next round, use multithreading
and as many available CPU cores as practical for debugging, testing and
analysis, especially warm-up and vLLM startup. Request processing must follow
vLLM's native default thread policy. See the
[phase-specific requirements and implementation checklist](install_serve_cpu_parallelism.md#next-round-requirement-2026-11-04-documentation-only).
Implementation and verification are pending; the current diagnostic code,
request protocol and ongoing execution are unchanged.

Also batch multiple relevant checks, including both sides of comparisons,
behind one maintained script entry point. Commit and push all supporting
scripts for `git pull` delivery. The user can only hand-copy up to **65,535
characters** from the real machine: keep the whole requested return summary
within that limit and on few lines, with full evidence retained on disk. See
the [delivery and copy-back requirements](install_serve_cpu_parallelism.md#batched-checks-git-delivery-and-manual-copy-back).
Data and logs may be copied between containers through shared storage. If the
current path or mount mapping is unknown or has changed, the agent asks in
conversation before handing off a command; reuse an established path for the
same environment. The agent supplies the full command with the actual path
as a shell-quoted `--shared-dir` argument. No runtime directory input is part
of the handoff. Never hard-code a historical path as a script default.

Every command handoff must explicitly label CPU-only/NPU/CPU + NPU and
one-container/multiple-container execution beside the command. Name the
container scope, runs per container, and sequential or concurrent execution
when more than one container is required. Do not require the user to identify
old/new containers or run them in a particular order: pair evidence by its
recorded identities. Reproduction commands follow the same rule; inspecting
saved NPU reports alone is CPU-only.

Both NPU groups **0,1,2,3 and 4,5,6,7 were used historically**. Device IDs are
not old/new environment or PT-arm labels and do not determine pairing,
comparison eligibility or container order. Match revision/build/PT/config
and protocol evidence; retain the actual device list for provenance and
resource management. Different card IDs alone are not an identity mismatch.
This clarification does not establish hardware numerical equivalence or
change configured devices and resource validation.

The command examples below use `'<confirmed-shared-dir>'` as a documentation
template only: the agent must replace it with the confirmed path visible in
that container before giving the user a command. Historical commands further
below retain their original paths as evidence, not defaults for another user.
The initial clarification changed documentation only. The subsequent saved
score-breakdown delivery below removes the shell prompt: `--shared-dir` is
required, and omission fails without reading stdin.

## Saved completion verification returned (2026-11-04)

The user returned `oscar-accuracy-diagnosis-20261104T075444.842834Z/`
`completion-inspection.json`: audit and comparison completed, rc=0,
unchanged inputs, three CPU workers on 192 available CPUs. It verified the
sixty original HTTP/request/prompt/scorer records from `063857` and `071203`
in one comparison cohort (`f15d3b38c7b4da80f5d632e22356e92ed581e8f3d9545339f210a699af9e3c3b`).
The earlier `063459` run was failed and remains excluded. This is a CPU
verification of already generated responses, not sixty additional model
samples; route/cleanup/release are saved receipts, not re-executed checks.

All sixty stopped responses have an unambiguous post-think region consisting
of exactly one answer sentence. None remains unclassified and none disagrees
with the original scorer on the full response. Every native/OLD/NEW pair
within each run agrees on all ten matched answers, and all thirty same-arm
cross-environment answers agree. This establishes agreement of the explicit
answer text on the five selected questions, beyond merely equal score totals.

| Arm, pooled over two environments | Prefix correct / 20 | Exact completed answer correct / 20 | Wrong→correct | Correct→wrong | Prefix letter inside a word |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 14 | 16 | 3 | 1 | 7 |
| OLD PT | 13 | 16 | 5 | 2 | 5 |
| NEW PT | 9 | 16 | 7 | 0 | 8 |

The observed OLD-over-NEW advantage of four correct prefix scores is absent
in the completed answers: OLD has five wrong-prefix/correct-completion cases
and two correct-prefix/wrong-completion cases, while NEW has seven and zero.
These are paired observations on the same generated trajectories. They do not
measure an independent short-cap run or the causal contribution to the
historical 32-correct-answer loss.

The audit directly identifies the extraction mechanism. On `883c…`, ten
prefixes select A from **Article** but all twelve explicit completed answers
are the correct B. On `1b27…`, five prefixes score wrong, with examples taking
A from a repeated option list or **Also**, while all twelve completed answers
are the correct B. On `de088…`, all twelve completed answers are B against
gold A; three prefixes had instead received correct credit for A. The returned
examples include **Also** in OLD PT and **Abstract** in native. All arms,
including native, therefore share this completed-answer disagreement with the
stored gold; it is not a demonstrated PT-specific failure or proof that the
gold is wrong. In total twenty prefix answers came from inside words; this
count overlaps the transition counts and must not be added to them.

The confirmed defect is the evaluator treating incidental reasoning text as
an answer before a completed answer is available. Generated wording and
completion timing can change these scores, although completed answers agree
in this sample. This is not evidence that PT calibration consumed incorrect
extracted answers. The current calibration source collects native prompt
prefill Q/K/V tensors and fits statistics; its one-token request schedules no
subsequent decode forward (`tools/calibrate_model_rotations.py`,
`oscar_ascend/integration/rotation_capture.py`). This source observation does
not certify every historical PT artifact or exclude calibration coverage and
numerical issues independently.

This focused completion/verification round is complete. Do not repeat its
NPU requests or CPU audit to seek the same evidence. Keep the original
127-question scores, scorer, output limit, PTs and production configuration
unchanged. Any later corrected evaluation must define the same answer and
completion rules for both sides, report incomplete/ambiguous coverage
separately, and preserve historical results. Saved truncated text cannot
reveal the missing final answer. Under a fixed 1,024-token contract, failure
to deliver an answer remains a real delivery limitation even when a longer
diagnostic later finishes correctly. Genuine completed-answer differences on
a broader matched set would justify targeted model/PT investigation; these
five questions do not establish overall quality recovery or a 4,096-token
production fix. No new benchmark or model run is requested by this update.

For reproduction only, the supported command below remains **CPU-only, once
in one container, either container with the shared evidence**. The completed
check does not need to be rerun.

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --inspect-completions --shared-dir '<confirmed-shared-dir>'
```

## Completion results returned and saved-answer verification (2026-11-04)

The user returned completed `063857.531005Z/completion-controls.json`
(service `c8712740`, build `dbb823ca`) and
`071203.164076Z/completion-controls.json` (service `9f29433f`, build `6a4ab92e`),
both under `oscar-accuracy-diagnosis-20261104T…` in the confirmed shared
directory. Each contains thirty requests, with identical selected prompt-token
hashes and protocol. Both returned rc=0, unchanged inputs and successful
route/cleanup/release receipts. Their reported devices happen to be 0–3;
revision/build evidence identifies the environments. The additional `063459`
reference has an empty comparison summary; it supplies no additional admitted
sample in this account.

The following counts come from the returned rows, before the new CPU HTTP
verification below. OLD/NEW refer to PT arms within each service environment.

| Service revision | Arm | Original correct at 1,024-token cutoff | Original correct at full response |
| --- | --- | ---: | ---: |
| c8712740 | native | 6/10 | 8/10 |
| c8712740 | OLD PT | 6/10 | 8/10 |
| c8712740 | NEW PT | 5/10 | 8/10 |
| 9f29433f | native | 8/10 | 8/10 |
| 9f29433f | OLD PT | 7/10 | 8/10 |
| 9f29433f | NEW PT | 4/10 | 8/10 |

Across both environments the native/OLD/NEW counts are respectively
**14→16, 13→16 and 9→16 out of twenty per arm**. In the sixty rows, fifteen
change from wrong to correct, three from correct to wrong, thirty-three remain
correct and nine remain wrong under the unchanged scorer: **36→48** in total.
All sixty stop before 4,096 tokens (range 432–3,706); each has a closing marker
and terminal-format observation. These flags alone do not establish that the
entire post-reasoning region is exactly a final answer.

The full scored answer agrees **per question and repetition**, not merely
in aggregate: all twelve observations of each question produce B/D/B/B/A
for `883c…` / `6d775…` / `de088…` / `1b27…` / `1b9…` respectively.
Gold is B/D/A/B/A. The no-terminal drop `883c…` has ten wrong-prefix→correct-full
transitions; the gain `1b27…` has five. The gained-terminal drop `de088…` has
three correct-prefix→wrong-full transitions and remains wrong in all twelve
full responses, including native. The lost-terminal and stable controls remain
correct throughout this round. Matching full extracted answers coexist with
different token strings and reported logprobs, including all thirty matched
cross-environment response strings.

This supports the working explanation that generated wording and completion
timing interact with the previously demonstrated overbroad scorer. On these
selected trajectories, the OLD-versus-NEW prefix score gap disappears on the
full text. It does not prove that a 4,096-token production budget fixes the
historical 2.519685-point gap, that OLD PT/model quality is superior, or that
OSCAR's numerical path is cleared. Five deliberately selected questions with
two within-service batches are not an unbiased benchmark; the current chat
template and same-trajectory cutoff are not historical wire replay or an
independent 1,024-cap experiment. No further NPU rerun of these same cases is
needed to inspect their already saved answer text.

The subsequently completed check is `--inspect-completions`: **CPU-only, once in one
container, either container with the shared evidence; do not run in both**.
It discovers all saved completion reports, verifies raw HTTP payload/response,
prompt/scorer/PT/config identity, and reconstructs the original full and cutoff
records. It also checks whether a stopped response's entire suffix after one
unambiguous closing reasoning marker is exactly `The correct answer is (X)`
(optional colon/period). Tentative quotes, extra prose, missing/ambiguous markers
and length-limited responses remain unclassified. This is a separate structural
diagnostic, not a new scorer or a corrected accuracy metric.

It aggregates transitions and exact-answer agreement per arm/case across
compatible environments, with representative cutoff word/context and answer
suffixes in the same summary. Full per-response observations stay on disk.
Incomplete runs stay excluded; copied run IDs are deduplicated and conflicting
copies fail. Different comparison identities stay in separate cohorts. Actual
devices and run order do not assign old/new sides. Independent reports run in
CPU processes bounded by available cores, task count and memory; file hashes
are streamed concurrently and inputs checked for changes. Existing route and
cleanup receipts are reported, not re-executed.

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --inspect-completions --shared-dir '<confirmed-shared-dir>'
```

The agent substitutes the confirmed path in the actual handoff. Return
`DIAG_COMPLETION_INSPECTION` and `DIAG_DONE` only, plus any failure message.
The summary is limited to 48,000 serialized characters, keeping the requested
return below 65,535 characters. This check starts no vLLM service, loads no
model and changes no request/startup threads, PT, kernels, scorer or production
token limit. Local validation and real-machine inspection are recorded
separately; the returned `075444` inspection is recorded above.

Local validation: **88 CPU host tests passed**, including raw HTTP/scoring
reconstruction, exact versus tentative answer suffixes, changed-input refusal,
incompatible cohorts, conflicting/duplicate run IDs, different device groups,
equal totals with different answers, and the actual shell entry after moving
the shared directory. Existing completion and saved-question modes remain
covered. No new NPU execution or performance measurement was performed locally.

## Completion controls delivery (2026-11-04)

The user explicitly authorized the next implementation round with “yes,
continue.” The supported entry is now `--completion-controls`, implemented
in `tools/accuracy_completion_controls.py` and the existing orchestrator.
The `061559.973077Z` CPU rerun used the same `054050` source SHA and returned
the same counts as `055358`; it is not an additional model sample. There is
no need to repeat that CPU breakdown.

**CPU + NPU: run once in each of the two service containers, sequentially,
in either order.** There is no need to identify which container is old or new.
Both latest question-control reports list devices 0–3; this is a recorded
allocation, not a fixed assignment of either environment to that group.
For this handoff, choose either container first and finish its cleanup before
starting the other. Resource conflicts depend on current physical allocations.
The configured four cards must be idle; the script checks resources and does
not stop other jobs. Use the confirmed shared mount visible in each container.

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --completion-controls --shared-dir '<confirmed-shared-dir>'
```

The agent substitutes the confirmed path in the actual handoff command.
The same command works in both containers and binds each service to its
retained build/historical source. The diagnostic does not rebuild kernels or
infer the container's identity from execution order. The later run can compare
against the first run's shared report regardless of which environment ran first;
the first run's absent cross-container comparison is expected. Reports retain
their actual service revision, build and devices for interpretation. It does not
change the production launch configuration. It selects one eligible question
from each of the five categories described below, without truncating prompts.
Each native/OLD/NEW service receives two mixed batches of five questions:
**three startups and thirty requests per container**, with seed 175,
temperature 0.01, EOS enabled and up to 4,096 output tokens.

For every response, it preserves original-scorer results at the first 1,024
tokens and at the full text, with marker state, match spans/contexts and finish
reason. The prefix must reconstruct the start of the actual API text without
replacement characters; otherwise its score is unavailable and the overall
diagnostic is partial. Responses ending within 1,024 tokens use their actual
whole text at both checkpoints. A response can still exhaust 4,096 tokens.
This is a same-trajectory comparison, not a separately executed short-cap
request, historical replay, corrected benchmark or quality acceptance.

Independent evidence reads and streaming artifact hashes run concurrently,
bounded by effective available CPUs and task count. The mode reuses the
verified score receipts and avoids repeating saved HTTP/pipeline audits,
dependency-tree hashing and the full tokenizer audit. It retains source,
PT/build/config, route, MTP and cleanup checks. Source-score/profile mismatch
fails before any model startup. It does not supply a fresh independent
restart contrast; the two batches measure within-service repeat variation.

Startup/warm-up thread boosting remains deferred: the historical OSCAR
worker hook is not installed for the native arm. Applying it only to PT arms
would change the comparison. This mode rejects an inherited
`OSCAR_STARTUP_CPU_THREADS` override and preserves native request-thread
defaults; it does not increase OMP/BLAS/request pools. Three rather than six
startups reduces startup work, but the larger output allowance can add request
time. No total-round or warm-up speedup has been measured.

Return only **`DIAG_COMPLETION` and `DIAG_DONE` from each container**, plus
the failure message if the run fails. Each completion summary is bounded to
24,000 serialized characters, leaving room for both within the 65,535-character
manual transfer limit. The summary retains all observed requests, per-arm
coverage, failures and cleanup; full text, prefix, logprobs and cross-run
details remain in `completion-controls.json`. Recent cross-run summaries are
bounded with total/mismatch counts; nothing is silently declared successful.

Local validation: **66 CPU host tests passed**, covering prefix/full extraction,
ambiguous-prefix rejection, five-category selection, invalid response refusal,
three-service/two-batch execution, independent arm failure cleanup, CLI/native
stack selection, and real saved receipts after a shared-mount move with original
predictions removed. Context overflow and asymmetric startup-thread overrides
are rejected before service preparation. Older diagnostic modes remain covered.
The subsequently returned NPU results are recorded above; model-quality
acceptance and runtime savings remain unestablished.

## Score breakdown returned: evidence and next-round plan (2026-11-04)

User report `oscar-accuracy-diagnosis-20261104T055358.703766Z/score-breakdown.json`
completed with rc=0, cleanup complete and unchanged inputs. It reads the
complete `054050.395722Z/score-audit.json`, SHA256
`2182d9f2ca3cb6a01a255eed6a01c5b871c9ff848e72803ccb9afac02bd61512`.
Coverage is **20 historical runs / 2,540 responses / 127 questions**. This is
a CPU breakdown of previously verified observations, not a fresh prediction
or HTTP audit, model run, corrected score, or quality acceptance.

| Response text state | Old responses / original correct | New responses / original correct | Net correct change |
| --- | ---: | ---: | ---: |
| Closing reasoning marker and terminal answer format | 346 / 278 | 353 / 274 | −4 |
| Neither closing marker nor terminal format | 918 / 273 | 912 / 245 | −28 |
| Closing marker without terminal format | 6 / 0 | 5 / 0 | 0 |
| Total | 1,270 / 551 | 1,270 / 519 | −32 |

The original metric remains **43.38582677% → 40.86614173%**, down
**2.51968504 percentage points**. The −28/−4 partition describes where
counts differ; it does **not** establish that the scorer caused 28 of the
32 losses. These groups contain different observations on each side, and
the ten runs are not seed-paired. In particular, new has seven more terminal
formats and six fewer no-end observations, so a simple overall increase in
unfinished responses is not supported. All historical finish reasons are
unknown: missing markers alone cannot prove length truncation.

The per-question grouping also isolates the observed gap:

| Coverage across all twenty observations of a question | Questions | Old original correct / responses | New original correct / responses | Net |
| --- | ---: | ---: | ---: | ---: |
| Every observation has closing marker plus terminal format | 17 | 140 / 170 | 140 / 170 | 0 |
| Mixed coverage | 42 | 240 / 420 | 233 / 420 | −7 |
| No observation has closing marker plus terminal format | 68 | 171 / 680 | 146 / 680 | −25 |

Equal totals in the first group do not establish identical per-question
answers or absence of regressions. The groups were selected using observed
outputs, so their conditional accuracies are not unbiased model-quality
estimates. Closing markers and format matches alone do not prove finality.

The leading working hypothesis is an interaction between variable generated
text, incomplete answer delivery in the selected controls, and the confirmed
overbroad extractor. Earlier examples establish letters taken from `Article`,
`Answer`, `But`, and `TPB:`, as well as tentative quoted answer plans. Earlier
native and PT controls also establish token-string changes on restart and
between serial and mixed requests. Their numerical/sampling cause and the
share of the historical gap attributable to each mechanism remain unresolved.
The no-end `other_match` group alone contributes −24; that label still includes
discussed choices and quoted plans, not just demonstrated final answers.

A useful counterexample is question `de088cea3e3f8805…` (gold A): old has
8/10 correct and no terminal formats; new has 2/10 correct and **seven
terminal formats, all scored wrong**. Longer completion cannot be assumed to
recover the baseline. Conversely, `6d77501f481c1ad5…` (gold D) changes from
ten correct terminal-format observations to five, with the other five scored
A. These two cases require different checks. The two previously inspected
no-terminal drops and the `1b27ad8c412379e6…` gain remain diagnostic examples,
not a representative accuracy sample. Tested pipeline equality is limited to
its recorded cases; it does not clear all OSCAR/PT/numerical behavior.

For the next implementation round, a focused completion diagnostic should
cover five categories together: a no-terminal drop, a lost-terminal drop, a
gained-terminal-but-wrong drop, a gain, and a control from the always-terminal
group. A proposed budget is native/OLD PT/NEW PT, each with two mixed batches
of five requests: **three startups and thirty requests per container**.
Let each response generate up to 4,096 tokens and audit its first 1,024 tokens
and full text with the unchanged historical scorer. The prefix is from the
same trajectory, **not** an independently executed 1,024-cap request or a
historical replay. Preserve finish reasons, raw text, marker observations,
scorer match spans, exact identities, and cleanup results. If API token strings
cannot reconstruct the cutoff reliably, mark that comparison unavailable.
An output may still hit 4,096; neither a larger budget nor a format match is
an automatic quality pass. No new independent restart comparison is supplied
by this reduced-startup design; existing restart evidence remains separate.

At the time of that documentation update this proposal was not implemented
or run. The subsequently authorized implementation is recorded in
[completion controls delivery](#completion-controls-delivery-2026-11-04) above.
Keep request processing at native vLLM thread defaults, and apply any future
startup/warm-up parallelism equally to native and PT arms before restoring
those defaults. Reuse verified CPU evidence and batch independent checks;
coordinate CPU/memory and NPU ownership across containers. Do not change the
production budget, scoring contract, PT, kernels or launch policy to perform
this isolated diagnostic. Any supporting scripts must be tested and pushed
before an executable command for the new mode is handed off.

No repeat of the successful CPU breakdown is required. For reproduction
only: **CPU-only; run once in one container, either container with access to
the complete shared reports and receipts. Do not run it in both containers;
no NPU is used.** The existing supported command is:

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --score-breakdown --shared-dir '<confirmed-shared-dir>'
```

The agent replaces the documentation placeholder with the already confirmed
path in its complete handoff command; ask in conversation only if that path
or container mapping is unknown. There is no runtime path prompt. If this
check is repeated, return only `DIAG_SCORE_BREAKDOWN` and `DIAG_DONE` within
the existing 65,535-character total copy-back limit. This update changes
documentation only and adds no device, quality or performance acceptance.

## Historical score audit returned; marker and question breakdown (2026-11-04)

User reports `054026.435433Z` and `054050.395722Z` completed with rc=0,
cleanup complete and unchanged inputs. The first contains the local old ten
runs; the second merges both containers into **20 runs / 2,540 responses**,
with no missing runs, errors or ignored receipts. The earlier partial result
does not require a rerun. The audit used 22 CPU jobs on a 192-CPU environment;
these reports do not measure startup/warm-up acceleration.

| Historical observation (1,270 responses per side) | Old | New |
| --- | ---: | ---: |
| Original correct | 551 | 519 |
| Embedded-letter matches | 461 | 458 |
| Multi-option captures (overlaps embedded-letter flag) | 513 | 501 |
| No closing reasoning marker | 918 | 912 |
| Terminal-format line present | 346 | 353 |
| Terminal-format disagreement with original extractor | 0 | 0 |
| Missing extracted answer | 10 | 18 |

The historical mean remains **43.38582677% → 40.86614173%**, a loss of 32
correct responses / 2.51968504 percentage points. Disjoint match-class
accounting is embedded-letter −2, additional multi-option captures −2,
other matches −28, and missing matches 0. Missing counts still rise by eight;
zero correct in that class does not mean missing answers have no effect.
Class populations change across sides, so these are accounting partitions,
not causal attribution or matched-run transitions. Pattern contributions are
39: −17, 48: −14, 50: −8, 51: +8, 26: −1, 36: 0, and missing: 0.

Word examples verify that the extraction issue is widespread in historical
responses, with similar prevalence on both sides. New has seven more
terminal-format observations and six fewer responses without an end marker.
This does not support a simple aggregate claim that new produces more
unfinished outputs. Historical finish reasons remain unknown for all 2,540
responses; only separate selected controls establish 94/96 length finishes.
`other_match` includes quoted plans and discussed choices; pattern 39 is not
automatically a final answer. No replacement score or acceptance metric is
introduced, and OSCAR/PT/numerical causes remain unresolved.

Run the next combined check **once in either container** with the shared
reports, using the confirmed path in place of this documentation placeholder:

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --score-breakdown --shared-dir '<confirmed-shared-dir>'
```

The same script groups original counts by closing-marker/terminal-format
state, pattern × state, and match class × state; reports per-question
distributions over ten runs on each side; and separates questions with all,
none or mixed coverage of end-marker plus terminal-format observations.
Largest losses, gains and terminal-coverage changes are returned together.
Every partition must sum to −32. Output-conditioned groups are not unbiased
cohorts or proof of final-answer quality; run indices/seeds are not paired.

The latest audit must be complete; an incomplete latest report cannot fall
back silently to an older one. Rows must match hash-bound shared receipts,
profile, question/gold identity and original scores. Receipt paths are rebased
to the explicit shared root with hash checks; original prediction files need
not be visible. Source hashes are recorded and checked again after reading.
This reuses the earlier audit, without re-auditing raw HTTP/predictions or
starting models. No scorer, PT, production code, native request threading or
startup/warm-up policy changes are included. The shell's runtime directory
prompt is removed; a missing `--shared-dir` fails immediately.

Local validation: 39 host tests passed across breakdown, score audit and
orchestration. A real shell/worker fixture preserved 551/519 after moving the
shared mount and deleting original predictions. Checks cover immutable inputs,
receipt/report mutation rejection, refusal of an incomplete latest audit,
text-state distinctions, partition sums, bounded two-line copy-back and missing
argument failure without reading stdin. The real-data breakdown has now
returned as `055358.703766Z`, recorded above. For reproduction, paste only
`DIAG_SCORE_BREAKDOWN` and `DIAG_DONE`; all 127 question
distributions and per-run counts remain in `score-breakdown.json`.

## Confirmed lexical scoring artifacts; historical audit (2026-11-04)

User export `20261104T051956.125077Z` contains all 96 response excerpts bound
to the unchanged reports verified by inspection `033851`. It exposes concrete
cases where the historical scorer selects letters from reasoning prose or
copied choices, rather than a demonstrated final answer:

| Verified pattern | Observed behavior |
| --- | --- |
| 48: `1.\s?(.*?)$` | The dot after `1` is unescaped. Under DOTALL the capture can cover a long remainder. The scorer tests `A`, `B`, `C`, `D` in option order anywhere in that capture, selecting `A` in “Article”, “Actually”, “Answer”, or “Against”, or `B` in “But”. |
| 50: `([ABCD]):` | No left word boundary: `TPB:` supplies a `B`. A quoted or discussed `D:` choice can supply `D` without a final decision. |
| 39: explicit answer phrase | It also matches a quoted plan such as `Need final: "The correct answer is (B)" likely. Need verify.` |

The new-build native gain response ends with “Least among choices: player_3
with 8 wins. Answer B. ... Need”, but its scored `A` comes from “Answer”.
All 24 stable-question observations use pattern 48; most examples select the
copied `(A)` choice, and one selects “Against” in “Protect Against and Treat”.
Thus the prior stable scores are **not evidence of stable final-answer quality**.
Likewise, prior selected OLD/NEW counts remain valid historical-extractor
counts but do not directly measure changes in final answers. The exported
two stop responses do show a closing reasoning marker followed by the required
answer sentence. Many length-limited responses continue analysis; the absence
of an opening `<think>` marker does not prove that reasoning has finished.

This is a confirmed evaluation failure mode. It does not establish what share
of the historical 32-answer loss it explains, nor prove OSCAR/PT, clipping,
layout, alignment or sink/recent behavior correct. Numerical changes may alter
the text that this scorer sees. Original scores and the frozen acceptance
requirements remain unchanged; no alternative parser is substituted to improve
accuracy.

The same entry now checks **all 20 historical runs and the 96 saved controls**:

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --score-audit --shared-dir '<confirmed-shared-dir>'
```

Run once in each historical container, preferably sequentially, using the
complete command supplied by the agent with that container's shared path;
both paths must refer to the shared evidence storage. Each execution reads
local original predictions, checks their collected hashes and row identities, reuses the verified scorer
profile, and reproduces every saved answer/span and aggregate score before
counting structural flags. It publishes a new audit receipt to shared storage
and merges matching receipts from the other container. No prediction files,
historical scorer, serving code, request settings or PT are changed, and no
vLLM service, tokenizer or benchmark is started.

Independent file jobs use CPU processes bounded by affinity/quota, task count
and an estimate from visible memory headroom. Analysis includes embedded-letter
matches, captures containing multiple options, marker presence and postprocessor
effects, recorded finish reasons, and a diagnostic exact terminal-format line.
The terminal-format flag is a fixed textual observation, not a new answer score
or proof of completion. Historical missing finish/token metadata stays unknown.
Original correct-count changes are broken down by pattern and disjoint match
classes; this is descriptive accounting, not paired run transitions or causal
attribution. Example selection does not depend on correctness or gold answers.

After the first container, `status=completed` means local collection succeeded;
`comparison_status=partial` explicitly reports the missing historical side.
After both collections, require `historical_runs=20`,
`historical_responses=2540`, `comparison_status=completed` and no errors.
Paste the second run's `DIAG_SCORE_AUDIT` and `DIAG_DONE`; combined output is
bounded below 65,535 characters. Complete row flags and evidence identities
stay in `score-audit.json`. Shared receipts are analysis-version bound and
conflicting evidence is rejected. No model rerun is needed for this audit.

Local validation: 78 host tests passed, including a real shell/worker run
over two simulated namespaces merging 20 historical runs and 96 controls,
original-score preservation, prediction mutation rejection, actual regex
counterexamples and Unicode copy-back limits. The subsequent historical audit
return is recorded above.

## Saved-question audit returned; bounded excerpt export (2026-11-04)

User return `20261104T033851.010534Z` completed the CPU audit, verifying all
96 saved HTTP responses in the two completed question runs without changing
inputs. Both belong to the same comparison cohort. The two earlier incomplete
runs remain skipped. Route/cleanup results are saved receipts, not re-executed.

The earliest reported token-string divergences occur at indices 7–16, often
between ` based`/` question`, ` analyze`/` read`, or ` parse`/` analyze`, with
reported leading-candidate gaps of 0, 0.125 or 0.25. Native restart controls
also show these ties and changes. Extracted answers change on 4/8 and 3/8
native restart pairs, 2/8 and 3/8 OLD restart pairs, and 2/8 NEW restart pairs
in both environments. PT first/repeat contrasts change 5/8 in c871 and 4/8
in 9f; serial/mixed changes 9/24 and 6/24. These are selected observations,
not independent estimates of a causal effect. API strings/logprobs do not
identify raw token IDs, sampling probabilities, arithmetic dtype or an RNG bug.

The previous summary reported `examples_on_disk=true`: whole-pattern regex
contexts could span most of a response and exceeded the copy-back budget.
The next command exports the selected option letter's bounded context and
response tails for **every one of the 96 responses**, along with the used
patterns, postprocessor, answer, correctness, fallback flag and finish reason:

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --question-details --shared-dir '<confirmed-shared-dir>'
```

Run once in a container with the retained reports, using its confirmed shared
directory in the command argument. The exporter reuses the latest completed
`question-inspection.json`, verifies its source report hashes and reconstructs
the saved scorer matches. It rejects a failed latest inspection or changed
source report. It does not rerun the HTTP audit, model or benchmark. Independent
source reports are processed in parallel. Cross-container source reports are
resolved relative to the supplied shared directory.

The two-line `summary.txt` contains `DIAG_QUESTION_DETAILS` and `DIAG_DONE`.
The detail block uses a declared column list and retains all response rows;
if necessary it reduces excerpt lengths to stay within 48,000 serialized
characters rather than dropping rows. Full details remain in
`question-details.json`. Match locations refer to postprocessed scoring text,
not raw response/token offsets. Excerpts do not automatically classify an
answer as final. No scoring, PT, clipping, sink/recent, production kernel,
request protocol or startup thread policy changes are included.

Working hypothesis remains an interaction of PT-dependent changes, sensitivity
of early token choices to execution/restart/batch conditions, and scoring of
length-limited responses. The observed regression is real under the reproduced
historical scorer; its root cause is not established. Layout/alignment and
sink/recent lifecycle faults are not demonstrated or ruled out globally by
these HTTP observations. The next export supplies the missing textual evidence
before any further model experiment is designed.

Local validation: 66 host tests passed across saved-question inspection,
question controls, saved controls and diagnosis orchestration. This includes
the real shell/parent/worker export of all 96 fixture responses from the older
inspection format, unchanged input hashes, changed-source rejection, refusal
to bypass an incomplete latest inspection, whole-response regex matches, and
non-ASCII output within the character budget. Shell syntax and diff checks
passed. The subsequent user export and its scoring findings are recorded above.

## One-command saved-question audit (2026-11-04)

After the user requested an executable command with every diagnostic handoff,
the existing entry now supports this CPU-only batch:

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --inspect-questions --shared-dir '<confirmed-shared-dir>'
```

Run once from the repository in a container that can see both retained question
runs. The agent confirms any unknown path in conversation and includes that
container's shared-directory path as `--shared-dir` in the complete command.
Different mount paths are handled by reading raw HTTP files relative to the
discovered run directory, not by assuming another container's absolute paths.
Missing evidence is reported and never substituted with a model rerun.

The batch verifies prompt IDs, six-arm PT assignment, protocol/scorer identity,
raw HTTP payloads and responses, and input hashes. It then reports answer
regex spans in postprocessed text, raw response tails, finish reasons, first
divergent token strings and reported candidate gaps, restart and serial/mixed
controls, and per-question historical extraction-category distributions.
Independent benchmark repetitions are not artificially paired by run index.
Native route and cleanup receipts are reported as saved evidence, not rerun.

Independent run inspections use spawned CPU processes up to the available
affinity/quota-aware core budget and the number of run files. This mode skips
the previous tokenizer/dependency/pipeline rescans and never starts vLLM or
imports a device backend. Startup/request thread policies are unchanged.
Full details go to `question-inspection.json`; `summary.txt` contains the
compact copy-back block. The combined inspection summary is limited to
48,000 serialized characters, leaving room within the 65,535-character user
limit. If examples exceed the budget they remain on disk, with omission flags
and statuses retained. The requested return is `DIAG_QUESTION_INSPECTION`
and `DIAG_DONE`; no manual log filtering is needed.

Validation: 59 host tests passed, including a real shell/subprocess invocation
over two synthetic saved runs (96 HTTP records), spawned parallel workers,
input immutability, evidence tampering, scorer coordinates, bounded two-line
summary and explicit path handling. This is host diagnostic validation only;
the subsequent user execution and its limits are recorded above.

## Selected-question results returned (2026-11-04)

User reports `20261104T011634.656049Z` (service c871, build dbb823ca) and
`20261104T021542.029355Z` (service 9f, build 6a4ab92e) both completed with
48 requests each. All six arms in each report have route, cleanup and release
passed. The pasted current reports both list devices `[0,1,2,3]`; do not carry
forward the earlier assumption that the new environment uses cards 4–7, or
infer identical physical hardware across containers from these lists alone.
OLD arms used the higher-historical-accuracy PT `9aaebb27…dc3b511`; NEW arms
used `dcc7720d…7ef530a`, with full digests in the returned receipts.

The following counts are computed from the pasted per-question observations,
not newly executed model tests. Each entry is correct answers out of four
(two service starts × serial/mixed), shown as c871 / 9f.

| Selected question | Native | OLD PT | NEW PT |
| --- | --- | --- | --- |
| drop_883c73a3bb73b6c5 (gold B) | 2 / 3 | 1 / 2 | 1 / 0 |
| drop_be69b6524a571bd7 (gold D) | 2 / 2 | 3 / 3 | 1 / 1 |
| gain_1b27ad8c412379e6 (gold B) | 3 / 2 | 0 / 0 | 4 / 3 |
| stable_07272ae0f088d332 (gold A) | 4 / 4 | 4 / 4 | 4 / 4 |

Across both builds, the two selected drops have OLD 9/16 versus NEW 3/16;
the selected gain has OLD 0/8 versus NEW 7/8. This is a PT-associated,
question-dependent signal under both builds, with improvement as well as
degradation. It does not establish the cause or size of the full benchmark
regression: selection deliberately uses historical extremes, repetitions are
few, and request/restart effects remain. Across all four selected questions,
OLD totals 17/32 and NEW 18/32; that selected total is not a quality estimate.

Native restart controls change generated token strings on all eight paired
requests in each build and change extracted answers too. Thus fixed seed 175
does not establish observed repeatability here. Common-prefix logprob maxima
remain descriptive, can refer to different positions, and cannot be subtracted
to assign a cause. Current comparisons stop at the first token-string
divergence; raw token IDs are unavailable.

**94/96 responses finish at the 1024-token limit**; the two others are native
responses stopping at 895 and 955 tokens. Code inspection confirms that
`cushion` denotes a fallback regex match in the verified scorer, not completion
of a final answer. The second dropped question uses that fallback in 23/24
observations. Primary-pattern matches also do not prove an answer is final.
This makes the saved match spans, answer context and response tails important
next evidence; the identical configured output cap does not by itself explain
the historical score difference, and it is not changed.

Historical category accounting is consistent: primary-pattern correct counts
fall 490→458 while fallback-pattern correct counts stay 61→61. Wrong counts
increase by 5 primary, 19 fallback and 8 missing, totaling the 32 net lost
correct answers. These are aggregate categories, not paired per-question
transitions or proof that fallback extraction caused the loss.

The empty cross-environment summaries for earlier `005311`/`005331` reports
are not equality evidence: the comparison code can emit `{}` when no completed
matching-arm response pairs exist. The later report explicitly compares 48
matching-arm requests against `011634`, with all token strings changed.

Next evidence pass should reuse both saved question reports and raw HTTP
records: verify input/protocol/PT identities, inspect scorer pattern/span and
response tails, pair historical extraction-category transitions, and compare
the first divergent token/candidate margin with same-PT/native restart
controls. Batch these CPU checks through one maintained script with bounded
copy-back output; no fresh model run is needed to inspect retained responses.
No execution code, scoring rules, PT, clipping, sink/recent or request budget
was changed for this analysis. Layout/alignment corruption and the full
accuracy-regression cause remain unproven.

## Historical scores reproduced; selected-question controls (2026-11-03)

User return `20261103T122311.106316Z` completed the merged CPU inspection:
all 20 original scores reproduced under one scoring profile. Across ten runs
per side, OLD has 551/1270 correct (43.38582677%), NEW 519/1270
(40.86614173%), a mean difference of −2.51968504 percentage points. The
previously recorded top-three difference remains −2.36220472 points. This
confirms the saved score difference, not its causal origin. Cushion-pattern
answers total 225/244 and missing extracted answers 10/18; these counts alone
do not attribute the 32 net lost correct answers. No unfinished-think marker
was detected; absence of that marker does not rule out output truncation.

The earlier `122257.558243Z` report had only the NEW namespace's ten scores
when it collected shared evidence. Its partial status is expected; the later
20-run merge supersedes that availability limitation. No saved-only rerun is
needed for that partial report.

Both historical six-arm runs passed raw HTTP consistency checks: nine
requests per arm, six arms per environment, with route/cleanup/release
receipts passed. Each yielded 144 common chosen-token positions across all
six arms. The selected 128-token step-2 PT effect changes sign across
environments (NEW-minus-OLD observed mean +0.03630265 logprob on 4–7,
−0.01244929 on 0–3). Neither this small selected sample nor the repeated
native score variation establishes PT or commit causality.

The missing real prompts were a diagnostic interface error: all 127 default
tokenizer results were `BatchEncoding`; the old probe expected lists. The
already-delivered explicit `return_dict=False` produces valid IDs for all
127, of which 111 meet the diagnostic 1024..32768-token bound. No original
benchmark request was affected by that diagnostic check.

The next mode uses the **same single entry**, in each original service
container from `/workspace/new_oscar_ascend`, with its configured cards idle:

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --question-controls --shared-dir '<confirmed-shared-dir>'
```

It validates the existing 20 reproduced score receipts and selects four
eligible questions deterministically: the two largest historical drops,
largest improvement, and highest-correctness tie. Overlength questions are
recorded and skipped, never truncated. Both containers must use identical
prompt hashes/protocol before cross-environment comparisons are admitted.
Selection is diagnostic and biased by observed outcomes, not a new unbiased
quality sample or dataset-dependent production route.

Native / OLD PT / NEW PT each run twice in the same six-arm order. Each
service handles the four questions serially, then as a concurrent batch:
**48 requests per container**, with up to 1024 output tokens, temperature
0.01, EOS enabled, and an explicit common diagnostic seed 175. This seed and
serial/mixed schedule are controls, not a claim to reproduce historical
request scheduling or exact wire tokenization. Normal service argv,
TP4/MTP/graph, sink1024/recent2048, PT constants, clipping, CANN sources,
build artifacts and the deployment entry remain unchanged. Historical
service Python stays bound to the retained build.

The batch also retains existing CPU evidence checks and reports historical
correct/wrong counts by primary/cushion/missing answer extraction. New
answers use that same source-verified scorer. `DIAG_QUESTIONS` contains the
four per-question answer tables, output lengths/finish reasons, routes and
cleanup, common-prefix score/token comparisons, and cross-environment
comparisons. Raw request/response JSON and full outputs are retained in
`question-controls.json` and each arm's `requests/` directory. This separate
filename prevents old fixed-16-token inspectors from rejecting the new
variable-length observations.

Validation: 98 host tests passed, including all 20 score identities, category
accounting, deterministic selection/length rejection, explicit tokenizer
return contract, EOS and length validation, finite logprobs, source and
HTTP checks, CLI forwarding, and both six-arm modes with failure cleanup.
The selected-question NPU run has not been executed by the agent. Model
accuracy cause and quality acceptance remain unresolved.

## Six-arm return and CPU-only follow-up (2026-11-03, archive #180)

The user returned runs `20261103T111118.227362Z` (c871, cards 0–3) and
`20261103T111104.377777Z` (9f, cards 4–7). Each supplied nine requests for
each of six arms, but **zero retained benchmark prompts**. All reported
comparisons kept the same generated token strings. Native restart controls
also varied: maximum chosen-logprob difference was 0.05496034 / 0.07220665,
versus OLD restart 0.08595890 / 0.12869418 and first PT swap
0.05552062 / 0.10536554 (old/new environments respectively). These maxima
can concern different positions. They cannot be subtracted to estimate a PT
effect; native variation neither clears OSCAR nor explains LongBench accuracy.
The 54 same-arm cross-environment pairs had maximum chosen difference
0.08415976, again with unchanged token strings. Native package hashes match
between containers; this is current-file evidence. The torch `+cpu` version
label alone does not establish CPU inference when torch_npu is present.

Offline rescoring still failed with `unrecognized local postprocessor`.
The diagnostic's old `ast.dump` fingerprint was version dependent: Python
3.12 includes empty optional fields which the tested Python 3.14 omits.
The same source now uses a canonical semantic-field JSON digest. Source
recognition also includes the January 2026 scalar reasoning processor and
its verified list wrapper, alongside the October implementation. The original
score-reproduction gate is unchanged; unknown algorithms remain unsupported.
Actual published source from AISBench revisions
`42bb685850704e4e1f4e6173d41f4895ad07e7ac` and
`5a63d936e40dd04addfcffb2401f84cd0e53bb46` passed AST admission and
reasoning-removal/answer-extraction checks under Python 3.12.3 and 3.14.7.
No benchmark Python or configuration was imported/executed.

Run **only the saved-analysis mode now**, in each original service container:

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --saved-only --shared-dir '<confirmed-shared-dir>'
```

This starts no model service and needs no idle cards. It batches:

- Rescoring both available namespaces, merging shared results; separate local
  scorer failures from counts of unavailable files in the other namespace.
- Validation of retained six-arm request payloads, prompt identities and raw
  HTTP responses against saved score records. At each matching chosen-token
  position, report OLD/NEW/native restart differences, signed PT changes and
  separation of the two observed PT ranges. This is descriptive, not a
  significance test or new route/quality acceptance.
- Exact saved prompt-rejection reasons, structural prompt summaries, and
  CPU-only local tokenizer checks with both default return type and explicit
  `return_dict=False`. No prompt truncation, model forward or tokenizer
  download. The actual reason all 127 were rejected still needs this evidence;
  no unsupported prompt structure is silently flattened or guessed.
- Existing saved pipeline and dependency checks. The original clip-off writer
  failures and original partial model-run statuses remain preserved.

Paste the final `DIAG_BENCHMARK`, `DIAG_SAVED_CONTROLS`, `DIAG_PROMPTS`, and
`DIAG_DONE` lines. Complete details are in `benchmark.json`,
`saved-controls.json`, and `prompt-audit.json` under the new output directory;
`summary.txt` retains the terminal summary. The first container can remain
partial until the other namespace's score collection is merged.

Validation: 85 focused host tests passed, including a real Python 3.12/current
cross-version fingerprint check, HTTP/payload/prompt/PT tampering rejection,
prefix divergence, broken-run isolation, namespace summaries, prompt return
types, and the real shell saved-only entry. No agent NPU run, production or
CANN change, PT change, clipping change or model-quality conclusion.

## Diagnostic startup/parser repair (2026-11-03, archive #179)

The user's `oscar-accuracy-diagnosis-20261103T093918.114918Z` retained 127
questions but reconstructed zero scores (`nonliteral archived scoring type`).
Its native-first service then failed during worker initialization with
`ModuleNotFoundError: No module named 'acl'`. These are diagnostic failures;
this output supplies no new model comparison or accuracy evidence.

The historical-launch wrapper replaced `PYTHONPATH` with the detached
checkout, discarding inherited SDK directories. It now prepends the checkout
and preserves the original search paths, making relative/empty entries
absolute before changing cwd. A bounded fresh-process check imports ACL and
the native Python stack in that exact environment before any model service
starts. Failures retain module errors, origins and process cleanup evidence in
`service-imports.json`; later model arms are withheld. Nothing is installed,
rebuilt or added using a guessed CANN path.

The archived-config scanner also incorrectly required an evaluator beside
every `pred_postprocessor`, including the model-level processor. This valid
configuration reproduces the reported parser error locally. Model and dataset
processors are now parsed separately, with simple static aliases supported.
The model's reasoning-text processing runs before dataset answer extraction,
matching the primary [AISBench evaluation flow](https://github.com/AISBench/benchmark/blob/5a63d936e40dd04addfcffb2401f84cd0e53bb46/ais_bench/benchmark/tasks/openicl_eval.py).
Its local implementation must match the recognized AST from the published
2026-10-13 release. Unknown processors, ambiguous configs and mismatched saved
scores still remain unavailable; no original score is manufactured. Parsing
errors now name the archived file. The user's exact archived configuration
has not been read on this host.

Validation: 74 focused host tests passed, including a real child process with
an SDK module available only through an inherited relative path, missing
imports stopping all model arms, combined model/dataset configurations, and
20-run fixtures requiring reasoning removal before answer extraction. A
separate smoke check against the actual published AISBench release configs
and source passed. No new NPU run was performed. Update and rerun the same
single command below after any previous batch has finished its cleanup.

## One Git-delivered investigation entry (2026-11-03)

The user authorized a larger, batched diagnostic and requested one script
delivered through Git instead of manually copying Python files. Run in each
original service container, with its configured four cards idle and port free:

```bash
git pull --ff-only && bash scripts/diagnose_accuracy.sh --shared-dir '<confirmed-shared-dir>'
```

Pass the confirmed shared directory explicitly through `--shared-dir`, as
required by the updated handoff policy above. `--saved-only` collects CPU
evidence without starting model services. The existing shared PT snapshots, benchmark evidence,
and saved model/pipeline reports are reused. Missing evidence stays partial;
unsupported scoring implementations are not guessed. No production source,
target.json, native library, PT tensor, clipping policy or tolerance is edited.

The single invocation performs these independent checks:

1. Read completed model reports and compare PT/restart scores at matching
   request/token positions. Two OLD runs define only an observed range, not
   a confidence interval or accuracy threshold.
2. Record installed torch version and native vLLM/vLLM-Ascend/torch-NPU Python
   and shared-library hashes, plus selected execution environment flags.
   These describe current files, not historical loaded processes.
3. Locate original benchmark predictions/configs from existing authenticated
   discovery receipts. Check the retained local evaluator/postprocessor AST;
   extract its literal regexes without importing or executing benchmark code.
   Per-question correctness is admitted only when its reconstructed **overall**
   accuracy matches the saved run. Merge both containers' results, report
   per-question changes, missing answers, cushion-pattern selections and
   unfinished thinking markers. Markers are not proof of token-limit truncation.
   Recognition follows the primary [AISBench evaluator](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/datasets/longbenchv2.py)
   and [postprocessor](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/utils/postprocess/text_postprocessors.py);
   the actual local source and archived configuration must pass the checks.
4. Recheck the saved q1/q4/C4/C16 pipeline tensors on CPU, including sink/recent
   mirrors, metadata/bytes/guards and both PTs. The original32 clip-off writer
   failures per build remain failures; this does not rerun or waive their gate.
5. Run six fresh owned services: native_first → OLD first → NEW first → NEW
   repeat → OLD repeat → native_repeat. Each receives128/8192/20000-token
   synthetic inputs and two deterministic retained benchmark prompts, with
   two serial passes and one concurrent pass. Normally90 requests/container,
   each16 output tokens. A missing/unsupported real-prompt shape does not stop
   independent synthetic/native controls, but the final result stays partial.
   Original benchmark questions are not scored from these16-token probes.

After `git pull`, the retained OLD binary would reject the newer complete
`csrc` fingerprint even though the production kernels match. The entry
therefore finds which historical Git revision exactly matches the signed
build's full source map, creates an isolated detached worktree inside its
output directory, and launches **that revision's service Python** with the
original absolute build manifest. It verifies the native argv and package
origin before startup. The strict loader remains unchanged; nothing is rebuilt
or copied over a native installation. The worktree is retained as evidence.
Current diagnostic revision, selected historical service revision, build and
PT identities are all recorded separately.

Sink1024/recent2048, K.96/V.92, MTP3, TP4, graph mode and16384 budget are kept;
each arm uses an isolated fresh compilation cache. Native arms deliberately
disable OSCAR via the existing native entry, and report MTP counters; absence
of OSCAR traces is not advertised as independent native graph-replay proof.
Candidate arms retain all four-rank route/allocation checks. All owned services
must clean up and release memory; failure of those gates withholds later arms.
An independent numerical/request arm failure is retained while other safe
arms can run, avoiding another round of copy/paste. No other service is killed.

Output is under `oscar-accuracy-diagnosis-<UTC>/`. Detailed HTTP responses,
logs, source identities, scoring evidence and per-position comparisons remain
there; `summary.txt` and final `DIAG_*` lines are the bounded handoff. The second
container automatically compares compatible completed arms from the first.
Six-hour outer deadline, per-request deadlines and owned process-group cleanup
apply. These are diagnostic limits, not performance measurements.

Local validation:71 focused host tests passed, including real Git worktree
creation without moving HEAD, real isolated service-wrapper imports/argv,
all-six-arm orchestration and independent failure cleanup, and the real shell
entry in CPU-only mode. The recognized ASTs were also checked against primary
AISBench source on the development host. No new NPU/model run was performed
by the agent; this new six-arm batch still requires the user's execution.

## Returned per-position scores (2026-11-03)

The latest user output compares the twelfth generated token (zero-based11)
of the8192-token request at the same position and reported prefix:

| Environment / execution | OLD first probability | NEW probability | OLD repeat probability |
| --- | ---: | ---: | ---: |
| New / serial | 99.762148% | 97.996715% | 99.652430% |
| New / mixed | 99.701606% | 98.866104% | 99.676396% |
| Old / serial | 99.645091% | 99.561702% | 99.727469% |
| Old / mixed | 99.688431% | 99.803738% | 99.754248% |

In the new environment the PT change at this position exceeds the observed
OLD restart difference in both execution modes. This is a concrete lead for
a PT/execution interaction, not proof of a commit effect: only one NEW service
instance had been run per environment, and build/cards/native execution differ.
The new six-arm sequence adds the missing NEW repeat and native controls.

At128 tokens, serial OLD restart changes the second token's probability from
70.165039% to65.654213% in the old environment and63.726394% to61.317773% in the
new one. These requests and their16 outputs fit inside the sink; no INT2
history is consumed. This variation cannot be explained solely by historical
INT2 clipping/reader arithmetic. BF16 rotation, exact-window reading, native
model/state execution and reporting still remain in scope; it does not clear
those components or establish their fault. The long synthetic prompts repeat
the same river paragraph and strongly favor the sampled continuation, so
unchanged token strings were never a strong test of the quality regression.

The returned benchmark schemas now confirm127 reference answers on both
sides. Raw prediction rows contain gold/id/origin_prompt/prediction/success/
uuid/data_abbr; result files contain only four aggregate accuracy fields.
There are no retained per-question correctness flags in these files. The new
offline scoring phase must therefore verify the original parser and reproduce
aggregate accuracy before interpreting per-question changes.

## Completed old/new/old model diagnostics (2026-11-03)

The user returned `MODEL_DONE` for both complete three-arm runs:

- New build `6a4ab92e`, devices4–7:
  `/softwarePlatform/l00918739/oscar-model-regression-20261103T060232.818245Z/report.json`.
- Old build `dbb823ca`, devices0–3:
  `/softwarePlatform/l00918739/oscar-model-regression-20261103T075738.337949Z/report.json`.

Both report completed/error=null. Each executed old_first → new → old_repeat,
with six requests per arm (128/8192/20000 tokens, serial and mixed). In every
reported contrast, generated token strings agree, while complete score records
differ. The second run additionally compared all18 same-arm/same-PT requests
across environments, again with no token-string changes. Completion means the
diagnostic's route/cleanup and input-preservation gates passed; it does not
measure LongBench accuracy or certify every memory/async execution path.

| Maximum absolute chosen-token logprob difference | Old build | New build |
| --- | ---: | ---: |
| OLD PT restart repeatability (6 pairs) | 0.0664483905 | 0.0385290980 |
| OLD first → NEW PT (6 pairs) | 0.0229511480 | 0.0795781612 |
| OLD repeat → NEW PT (6 pairs) | 0.0557290316 | 0.1181072593 |
| Serial → mixed, all three arms (9 pairs) | 0.0622834861 | 0.1182668507 |

Same-PT cross-environment chosen-token maximum:0.0962513387. The corresponding
common top-five candidate maximum is3.6780610085 (mixed_8192,step11,` meas`).
Within-build top-five maxima also vary under restarts (old3.5386674404,
new1.8067893982). Large top-five candidate gaps must not be described as
chosen-token gaps or accuracy losses. Aggregate maxima need not occur at the
same request/token; subtracting them does not isolate a PT effect. There is
only one NEW arm per environment and two OLD arms, not a distribution of
restart noise or a statistical significance test.

These short repetitive synthetic requests did not reproduce differing output
strings. They neither establish a new-build regression nor clear PT, window,
quantization, long autoregressive propagation, or historical compiled-cache
effects. The source comparison of native Ascend rejection_sampler preserves
raw target logits for logprob reporting when using raw mode; the local OSCAR
sampling patch changes greedy acceptance/output, not the reported score tensor.
The inherited base sampler implementation is absent from the pinned reference
tree, so this is an interface audit, not end-to-end proof of score reporting.

Next use the already-saved per-token chosen scores and first-step top-five
distributions from both completed runs, with the existing benchmark JSON
schemas/record counts, in one CPU-only read. This separates the128-token
no-INT2-history control from the8192/20000-token cases and avoids comparing
unrelated worst-token maxima. The benchmark schemas identify whether original
per-question evaluator results are retained; no new answer parser is assumed.
No model rerun or script replacement is needed for that extraction. These
conclusions use the user's terminal summaries; the remote full reports have
not been read locally. Production, CANN, configs and tolerances remain unchanged.

## Verified first-arm model observations with the same PT (2026-11-03)

The user returned `oscar-model-inspection-20261103T045013.854446Z.json`.
Both six-response first arms now pass the independent route/allocation
reassessment, with cleanup/resource release passed and saved inputs unchanged.
Receipts were recovered from the respective retained server logs (new:line400,
old:line397). Original run statuses remain failed; no missing arms are promoted
to completed. The two earlier memory-admission failures contain no responses
or service traces and contribute no numerical evidence.

Both reported first-rank layouts match:17 layers/owners,162 physical blocks,
2688 tokens per physical block,817152 native-page bytes,3173400 snapshot bytes,
3173408 snapshot allocation stride, and8739565632 separate snapshot bytes.
All four ranks are checked before route_status passes. This confirms the
reported separate-allocation geometry and resolves the diagnostic's obsolete
page-size assertion; it does not establish the absence of every runtime
memory/synchronization defect or the benchmark's accuracy cause.

Both first arms use the OLD9aaebb27 PT. Across builds/environments, all six
paired requests have identical reported generated token strings, but none
have identical complete score records. Maximum common-prefix chosen-token
logprob difference is0.0657469630241394; the maximum common top-candidate gap
is3.1038646697998047 for the top-five candidate ` measurement` at step15 of mixed_128
(new-build logprob-3.9025368690490723 versus old-7.006401538848877).
Serial-versus-mixed chosen-token maxima are0.013959705829620361(old build)
and0.08163952827453613(new build), with unchanged generated token strings in
all three comparisons per build. These are descriptive maxima, not model
accuracy changes or significance tests. Since devices, service instances and
native scheduling can differ, the observations do not isolate a commit effect.

At that point, the remaining planned experiment was the old PT → new PT → old PT
three-service sequence in each original container. It measures within-build
PT effects together with restart-repeatability and serial/mixed controls,
then pairs completed runs across environments. Each invocation uses18 short
synthetic requests; no AISBench or full quality rerun. The recovered first-arm
results could not substitute for the then-unexecuted new-PT and repeat arms.
Those arms have now completed; see the newer section above. The following
command is retained as the historical invocation, not a request to rerun it.
The already-transferred repaired script supports this sequence; no further
script transfer or source change is needed for the next command:

```bash
python3 /softwarePlatform/l00918739/probe_model_regression.py --repo /workspace/new_oscar_ascend --shared-dir /softwarePlatform/l00918739 --historical-window
```

Each configured four-card group must be idle and its port free. This starts
three owned services sequentially and retains full logs with compact terminal
output. Current sink2024 is overridden only in the diagnostic copy; both
archived benchmark configs remain confirmed as1024/2048. Production code,
CANN, clipping and numerical tolerances remain unchanged. No new local tests
were needed for recording these user results; the40 previously passing tests
remain the current local validation evidence.

## Returned saved-model inspection and receipt discovery repair (2026-11-03)

User report `oscar-model-inspection-20261103T033320.007341Z.json` verifies
six raw HTTP responses in each completed first-arm request set, with cleanup
and resource release passed. Both original runs remain failed. Both retained
historical effective configs show sink1024/recent2048; the current old-container
sink2024 is therefore not evidence that the historical benchmark window differed.
Each first arm used the OLD matrix9aaebb27; no new-PT/repeat arm has executed.

For each build, all three serial-versus-mixed comparisons preserve generated
token strings, while no complete response/logprob record is identical.
Maximum common-prefix top-candidate logprob differences are2.5614285469055176
(old build) and3.167304515838623 (new build). These maxima need not concern
chosen tokens and do not quantify an accuracy regression. The old inspector
withheld cross-build comparisons because route reassessment failed, so pairs=0
means no comparison was produced, not equal or different outputs.

The compact summary also hid the new allocation failure behind the first two
legacy layout errors. The original inspector is repaired to print allocation
errors and first-rank source/geometry evidence separately. Verified HTTP
comparisons now remain available even when route checks fail; both route and
cleanup statuses accompany every pair, with no promotion to acceptance.
Chosen-token, first-step and worst top-candidate logprob differences are
reported separately and remain restricted to matching reported prefixes.

A further local reproduction calls the real `target_cli.main` model-option
resolution and `snapshot_budget.report`: adding model_resolution moves the
effective config and snapshot JSONL into TemporaryDirectory, which is removed
when the owned service exits. The unchanged runtime prints the same JSON to
server.log. The inspector now reads both sources, deduplicates identical
records and retains source-line provenance. It still rejects missing or
conflicting receipts, invalid geometry/strides/byte totals and graph failures.
This supplies a concrete receipt-discovery bug; the user run's precise failure
must still be confirmed from recovered records.

The unnecessary versioned transfer copy was removed at the user's request;
`tools/probe_model_regression.py` remains the single maintained file. No saved
user evidence was deleted. Local checks:39 targeted tests passed in2.66s,
plus the real target_cli temporary-directory reproduction passed in0.09s
(40 distinct tests). The next user action is the same CPU-only --inspect-saved
command after replacing that original shared script; no model restart is needed.

## Post-request layout-validator failure and saved-run recovery (2026-11-03)

The returned summaries show two early attempts stopped by the diagnostic's
90% free-memory requirement. Later runs
`20261103T021431.775782Z` (devices4–7, build6a4ab92e) and
`20261103T025602.912375Z` (devices0–3, builddbb823ca) reached the
post-request route check. Each reported68 invalid native cache-layout entries
(16 FULL layers plus one MTP layer on four ranks). The script reaches that
check after its six first-arm HTTP responses validate and owned-service
cleanup/resource-release checks succeed. It then stops, leaving the first arm
marked running in the failed report; new-PT and repeat arms have not run.
The actual saved HTTP/telemetry files still require offline inspection.

Source audit found an obsolete predicate in `tools.service_probe.evaluate_telemetry`:
`snapshot_bytes_per_page <= page_bytes`. `SnapshotLayout` explicitly allocates
separate component slabs when native padding is insufficient. For the tested
D256/local-KV1 window,3075 retained rows require3,173,400 bytes and a3,173,408-byte
aligned allocation allowance per page, independently of native page capacity.
A local fixture using the real layout class reproduces all68 false errors.
This establishes a validator defect, not a model numerical defect or the exact
saved-field values from the user runs.

Only the standalone diagnostic is changed. Its replacement check pairs every
worker PID and distinct FULL storage owner with `snapshot_allocation` receipts,
verifies window geometry, component strides, owner counts and native/separate/
total byte accounting, and preserves every TP/FULL/MTP/graph requirement.
An obsolete layout error is removed only after all four ranks' independent
allocation checks pass. Original validator errors are retained in the report.
The general service helper, production/runtime/CANN and numerical tolerances
are unchanged. This checks reported allocation geometry, not memory contents.

`--inspect-saved` reads both builds' existing runs in one invocation, with no
NPU access, service launch or resume. It authenticates each saved response
against its raw HTTP response and saved prompt/payload, compares serial/mixed
results and eligible same-PT observations across runs, and records current,
diagnostic and available archived window settings. Both original failures and
all input files are preserved; the inspector writes a separate report and
prints compact SAVED_MODEL/SAVED_PAIR/SAVED_DONE lines. The current0–3 config
reports sink2024 and the diagnostic copy1024; this alone does not establish
the October benchmark's window. Missing archived configs remain missing.

```bash
python3 /softwarePlatform/l00918739/probe_model_regression.py --repo /workspace/new_oscar_ascend --shared-dir /softwarePlatform/l00918739 --inspect-saved
```

Future diagnostic launches use the existing quiet service-log mode: complete
logs remain saved, while progress and detected worker failures stay visible.
Route error text is bounded; full errors remain in report.json. Memory readings
are saved and printed without changing the original admission threshold.
Local checks:34 targeted tests passed in2.60s; one additional transferred-script
CLI test passed in0.22s (35 distinct tests), including corrupted allocation/HTTP
rejection and preservation of original failures. Actual saved-run comparison
and corrected full-model execution remain pending user results.

## Model diagnostic preparation failures and repair (2026-11-03)

The user returned two failed invocations. Neither reached `MODEL_ARM_START`
or launched a service; both phase results have exit code1 and completed cleanup.
The first (`20261103T010322.461785Z`) failed at offline bundle validation:
`rotation computation requires NPU; CPU is permitted only with testing=True`.
This was a diagnostic bug: `repackage` selected CPU but passed its default
`testing=False`; the earlier host test explicitly passed `True`, missing the
actual worker call path. The second (`20261103T010411.307990Z`) failed the
`sink_tokens=1024` configuration requirement. The old error omitted the actual
value, so it does not establish what window was configured, nor that the
historical benchmark used a different window.

The repaired standalone script keeps production loading unchanged. Offline
`load_active_artifact` explicitly uses CPU validation with `testing=True`,
after rejecting test-only artifact/calibration flags and reconstructing the
pair with `testing=False`. It publishes the unchanged original artifact;
no CPU inference fallback or serving test flag is introduced. Tests now call
the same default `repackage` signature as the worker, including rejection of
test-only metadata and non-orthogonal constants.

The revised command explicitly supplies `--historical-window`: only the
in-memory diagnostic config copy receives sink1024/recent2048. Current values
and all other checked configuration mismatches are printed together as
`MODEL_CONFIG` and saved in `configuration.json`. `target.json` is never
modified. The two previously identified `effective-target.json` files are
also read if retained, with hashes and contents recorded; absence stays
missing evidence. They are not silently selected as the current configuration.
Preparation failures now emit `MODEL_DONE` with `service_started=false` and
save a failed report, instead of omitting the summary entirely.

Local validation:21 targeted host tests passed in2.22s, covering default CPU
bundle validation, rejected constants, explicit window override and unchanged
argv/source files, all mismatch reporting, parent/worker option forwarding,
serial/mixed request failure cleanup and actual OS-signal child cleanup.
The corrected script still requires user execution on the target. These
preparation failures provide no full-model numerical or accuracy evidence.

## Project-level follow-up: numerical and storage boundaries (2026-11-02)

The user explicitly requests checking combinations of layout, alignment,
PT generation, clipping and quantization, including sink/recent. Equal source
hashes do not exclude a latent defect exposed by different matrices, tensor
contents, allocation or execution order. This follow-up traces the complete
calibration → TP selection → BF16 centering/rotation → clipping/INT2 writer →
physical storage → source selection → FP32 merge → final inverse chain.

### Newly returned historical build evidence

Both historical service logs contain a build record. Their recorded production
source hashes and environment are equal; the only additional source entries
are three files under `experiments/native_exact_current_20261028`. These are
not compiled by the production CMake target. The build fingerprint scans this
experimental tree too and is incorporated into the kernel library SONAME;
therefore changed library/file hashes alone do not establish changed kernel
instructions. No instruction-level binary equivalence is claimed.

Model selection, CPU parallelism and parsed engine configuration compare
equal; runtime configuration differs only in devices/port, as the user stated.
Both report native attention block768, 3.76% mamba-page padding, 10.29GiB
available KV memory and 386066-token capacity. Both show the same allocator
32-byte-padding warning; it is not evidence of a newly introduced alignment
change. Both have four sampler-fix markers and no prefill/prefix-fix markers.

The old compile cache was reused, the new cache was fresh. Only the new cache
identity receipt survives in the collected namespace. All three collection
snapshots identify the same hostname and mount namespace, so they do not
establish that both containers' private cache directories were inspected.
This does **not** negate the two build records recovered from shared logs.
Historical native loaded-code identity and numerical equivalence remain more
limited than a matching build receipt. Post-test external kills remain excluded.

### Sink and recent: precise storage versus unused compressed copies

`integration/official_math.py:store_rotated` supplies the same *unclipped*
BF16-rotated K/V as both quantizer input and exact-window input. Centering is
BF16 K subtraction before rotation; it is not applied to V or repeated on
reading. `store_aligned_int2.cpp` clips a UB copy for INT2, then separately
reads `originalK/originalV` for snapshot DMA. It does produce a packed copy of
sink/recent tokens; the existence of that copy does not mean it is consumed.

For cached context C, the active reader uses:

- exact sink `[0, min(1024,C))`;
- INT2 history `[min(1024,C), max(min(1024,C),C+1-2048))`;
- exact cached recent `[max(min(1024,C),C+1-2048), C)`;
- exact current `[C, query_position+1)`.

Thus steady single-token decode uses 2047 cached recent tokens plus the
current token. The cut stays fixed within a forward; later rows of q4 or
prefill can have more than2048 exact recent/current tokens in total. This is
the explicitly implemented fixed-per-forward policy, not a sliding cut at
every query position. The storage ring has2051 slots, reserving three extra
positions for MTP writes, and is separate from the1024 sink slots.

All three production reader sources have identical `LogicalPosition` and
`Physical` method bodies after whitespace normalization. `LoadWindowRuns`
differs only in the scratch-view extent (`Get<float>()` versus
`Get<float>(128)`), not the address or tag formula. This is source evidence,
not execution of C4/C16's distinct shared-workspace synchronization.

The writer uses144-byte packed rows and160-byte UB rows; K codes0:64, V
codes64:128, FP32 `(scaleK,zeroK,scaleV,zeroV)` at128:144. Matching reader
unpack uses those offsets. A2 DataCopyPad documentation permits unaligned GM
addresses and pads each UB row to32bytes. Exact D256 BF16 rows are512bytes;
the separate snapshot component slabs preserve that alignment. Native raw
storage is SoA (all conv pages, then SSM pages), and packed addressing uses
`num_blocks*conv_bytes + physical_page*ssm_bytes`, not an AoS page offset.
The legacy `SlotLayout` component-offset properties do not describe striped
144B storage, but they are not called by this production path.

### Checks of other interacting boundaries

- Calibration captures the native attention input after projection/RoPE,
  checks one real unchunked prompt and its order, and excludes padded tokens.
  Fitting groups Q heads with their KV head and assigns matrices/means by
  logical TP rank. Runtime uses that same rank, not the physical NPU ID.
  Both recovered PTs pass identity/shape checks; their numerical influence is
  not dismissed merely because the recipe is unchanged.
- Scalar clips remain K=.96/V=.92 (D256 order-statistic indices245/235),
  followed by FP32 scale/normalized-zero and INT2 half-up code assignment.
  The active reader uses mode0 FP32 dequantization followed by BF16; retired
  per-head recipe4 selection is not enabled. Raw snapshots bypass clipping.
- Q scratch is reused for the final inverse only after attention; the K/V
  rotation buffers consumed by the delayed writer are distinct. Mixed request
  partitions finish their reads/stores before sequential scratch reuse.
  Prepare reuse is scoped to native forward-context identity, stream and
  disjoint token/task spans. No host-proven alias defect was found here;
  actual graph replay and asynchronous device ordering remain separate checks.

214 existing host tests passed in this follow-up (8.33s), covering lifecycle,
TP centering, runtime, rotation calibration, head clipping and prepare reuse.
This overlaps prior counts and must not be added as214 new unique tests.

A target-geometry diagnostic now builds on the existing CPU-debug harness:
`tools/audit_sink_recent_cpu.py`. It checks the actual compiled writer,
prepare, q4/q1 readers and merge against the frozen independent reference,
with sink1024/recent2048, permuted pages, physical block2688/2304, ring/page
boundaries, retained MTP high-water writes, padding and nonfinite rejection.
It also deliberately corrupts **valid but unused INT2 V mirrors** while
preserving exact snapshots. **All four cases passed**, and both clean/poison
pairs produced bitwise-identical merged outputs. Writer packed bytes,
unclipped raw K/V and tags matched the independent expected bytes exactly.
Maximum FP32 merged-output absolute errors were3.8147e-6 (q4) and1.90735e-6
(q1); LSE errors were0. Reader inputs and allocation guards stayed intact;
all eight prepare/execute phases exited0 and no SDK `[ERROR]` appeared.
The existing CPU-debug executable was rebuilt from current sources with
`cmake --build build/official-cpu --target oscar_official_decode_cpu --parallel 2`.
Final results are recorded in
`reports/accuracy_regression_20261031/sink_recent_cpu_20261102/summary.json`;
CPU-debug does not certify true device races, graph replay or model quality.
C4/C16 shared pipelines were inspected in source but were not executed by
this new sink1024/recent2048 numerical matrix.

### Verified interaction, not established score attribution

`window_partition_witness.py/json` repeats the chunk-dependence experiment
with the actual1024/2048 policy. For the same synthetic query at6000 and the
same BF16 K/V, input partitions `[6001]` and `[4096,1905]` change token1500
from exact current to INT2 history. The first output changes from0.197265625
to0.330078125 (max_abs0.1328125). An all-BF16 split control is bitwise equal;
separate sink-token512 and recent-token4095 controls also remain equal.

This demonstrates a real interaction between chunk boundaries and precision
tiers without changing PT, clip settings or input tensors. It does not run
the scheduler/GDN/model, establish that the tested services used different
partitions, or explain the observed top3 drop. It is not a reason to adjust
RPS, budgets or windows. Coupling this effect with different PTs is plausible,
but its benchmark contribution remains unmeasured.

## Corrected service evidence and user clarifications

The first supplied c871 service excerpt was the wrong run and is superseded.
The corrected c871 log covers 2026-10-28 08:33–12:54, matching its accuracy
client; the 9f log covers 2026-10-30 01:11–05:35. User confirms the later
worker deaths were deliberate external termination **after** testing; exclude
them from the accuracy investigation. No live-service binding is expected
once the service has stopped.

Both actual launches report APC **off**, recipe3/perhead_center, scalar clip,
FP32 metadata, BF16 attention, token budget16384 and the same model config
hash. User explicitly confirms target.json differs **only** in physical NPU
IDs and port: old0–3/9090 versus new4–7/1010. Do not request another config
check or infer a window-size difference from the modified-file marker.

All six supplied current source hashes match the locally audited plugin,
prefill hook, native GDN, native GDN builder, runner, and the authenticated
native mamba-preprocessing reference. Current disk identity does not certify
historical loaded binaries. Neither log contains PREFILL_STATE_FIX or
PREFIX_CHECKPOINT_FIX. More decisively, with APC=False/mode=none/MTP the old
and new predicates both return true; after predicate-name normalization both
hook bodies are AST-identical. `audit.py` executes those native predicates
and verifies body identity. Actual resolved mamba mode was not printed in
the supplied excerpts. Follow-up execution of the pinned native
`MambaModelConfig.verify_and_update_config` proves that APC-off forces
`none` from all three starting values (`none`, `align`, `all`). The Ascend
adapter calls that method first; its subsequent align override requires a
KV-store connector, which this launch CLI does not configure. This further
weakens the changed align predicate as an explanation, subject to the
historical native module actually matching the reference.

The corrected logs **do not** have equal PT matrix hashes:

| Evaluated revision | Matrix SHA256 |
| --- | --- |
| c8712740 | `9aaebb27f754160c56531538e21a4be52944db45edc058000d3f50926dc3b511` |
| 9f29433 | `dcc7720d726b1e3802ee016181c83b23e92eb06cb13b8d43cb8ebdc317ef530a` |

Both log the same artifact pathname, recipe, model fingerprint and
`official_qqt_sst_cache/reused=true/model_forward_executed=false`. Thus neither
evaluated startup generated new matrices. Same pathname across historical
checkouts/containers is not proof of the same file contents or of an overwrite.
`rotation_matrix_digest` hashes sorted tensor contents converted to FP32,
excluding PID/path/capture metadata; it is not a file-provenance-only mismatch.
For this recipe the fitted pair constructs Rk, Rv and k_mean. The hash alone
does not locate the changed component, quantify BF16/INT2 output error or
establish the cause of the 2.36-point drop.

Calibration preparation, fitting, publication, loading and digest code are
unchanged between commits. Cache identity encodes model/recipe/prompt settings,
not the resulting matrix digest. Publication/loads authenticate a coherent
K/V/combined generation under a file lock, but do not enforce the same
generation between separate launches. The committed reference is explicitly
warning-only and belongs to an older comparison; do not substitute it for
the actual c871 artifact or silently change serving policy.

43 additional rotation identity/cache/pair tests passed, bringing local
verification to **300 tests + 6 subtests**. PT files and retained captures
from these two services are unavailable locally; the user subsequently
recovered both PTs and ran the comparison described below. The user disputes treating PT variation as the major
cause without measuring its effect; this investigation does not do so.

The script the user pointed to is `scripts/check_capture_repeatability.sh`
(`tools/check_capture_repeatability.py`). It starts two native engines with
OSCAR disabled, compares retained Q Gram/K/V tensors for A↔B/old↔A/old↔B,
and verifies production PT files were untouched. It **does not fit two PTs**,
compare their INT2 attention results, or establish model-score causality.
It has no read-existing-results CLI mode; saved `report.json`/`summary.txt`
can be read directly without re-running it. No saved report from this check
was found in the local workspace. Do not request its expensive device runs
merely because the script exists.

### Next diagnostic: one shared NPU batch

`tools/probe_accuracy_pipeline.py` is a single transferable file that imports
the existing reference/loader modules from `--repo`. Copy it once to shared
storage, then run the same invocation in the old and new containers:

```bash
python3 /softwarePlatform/l00918739/probe_accuracy_pipeline.py --repo /workspace/new_oscar_ascend --shared-dir /softwarePlatform/l00918739
```

It authenticates the two already recovered PTs by their actual benchmark
matrix digests, selects the first physical NPU from that container's
`configs/target.json`, and loads its existing verified extension/kernel
artifacts. It does not rebuild, change serving settings or start the model.
An inherited conflicting device selection is an explicit error. Reports and
full logs get unique timestamped directories under the shared path; numerical
failures retain tensors; successful cases retain sampled outputs for subsequent
cross-container comparison. `PIPELINE_DONE` includes per-reader pass counts,
maximum oracle errors, and paired PT summaries, so the user need only return
that line and `PIPELINE_RUN`. The child has a 1800s deadline and owned-process-group
cleanup. Numeric failures continue to independent cases if device sync is
healthy; a device-context failure stops and preserves partial evidence.

There are 64 cases: four declared layer/head anchors (23/0,35/2,55/1,63/3),
both PTs, all four q1/q4/C4/C16 readers, and production versus clip-off control.
The anchors include sensitive points in the returned PT proxy and collectively
cover all four global KV heads. This is not all 64 layer/head combinations.
Physical blocks 2688/2304 and 16-byte-offset packed allocations are covered.
Each case checks actual NPU BF16 rotation against the CPU reference, then
checks packed bytes/raw snapshots/tags from the actual history writer against
an independent golden constructed from the checked rotated input tensors.

Attention checks use the exact production cutoff `max(min(S,C),C+1-R)`,
permuted virtual 128/physical pages, separately poisoned unused sink/recent
K and V INT2 mirrors,
positive mature-cluster counters for C4/C16, padding/finite/status domains,
three identical eager runs, graph replay, and changed Q/current-V replay.
The current writer executes **after** attention, including long C16 chunks,
and its complete resulting cache bytes are checked. q1 also receives a native
length retaining rejected tokens, so its position must come from the slot.
Guarded allocations and readonly inputs are checked. Attention oracle samples
first/group-boundary/last active query rows; statuses and repeat/poison/graph
equality cover every output row. It does not claim a dense oracle for every
C16 row. Graph capture includes prepare/read/merge/inverse/current-write; the
initial PT rotation is tested separately, not as part of the full model graph.

Local validation: 13 fixture/metadata/ABI tests passed in 13.03s; CLI help
works from an external copied path; missing PTs fail before any NPU query,
with exit code 1 and the traceback preserved in the phase log. All eight
imported project modules exist in both tested revisions. This new NPU batch
has not been executed by the agent. Matching results across the two containers
would narrow kernel/layout/graph explanations but would not prove model-score
causality, native GDN correctness, TP collectives or all-device consistency.

Audit correction: the earlier `compare_oscar_pts.py` CPU proxy used
`context-recent` as its exclusive history end, one token short of the actual
`context+1-recent` cutoff. Preserve the user-returned numbers as that proxy's
results; they must not be described as an exact production-boundary replay.
The new diagnostic and the 1024/2048 partition witness use the actual cutoff.

### Returned paired NPU batch (2026-11-02)

User ran the exact saved-build diagnostic in both containers. Old build
`dbb823ca3347bbc964110543ee72813a0bc0a570ec39912ff0ff4fee75951750`
used physical device 0, directory `oscar-pipeline-20261102T105414.500210Z`;
new build `6a4ab92e120b9faba80d0ee2415c52c0eec87d2bcb384b495b4070ee14ecbde1`
used device 4, directory `oscar-pipeline-20261102T105421.001882Z`.
Both directories are under `/softwarePlatform/l00918739`. Each ran all 64
cases and returned exit 1, with no timeout and completed process cleanup.

All **32 production-clip cases passed in each build**, including exact writer
bytes/snapshots/tags, individually poisoned sink/recent K and V mirrors,
repeated eager execution and changed-input graph replay. The printed per-reader
maximum output errors match across builds: q1 `3.0517578125e-05`, q4
`6.103515625e-05`, C4 `0.000213623046875`, C16 `0.00018310546875`;
maximum LSE error `9.5367431640625e-07` in all families. The 16 printed
production PT-pair summaries also match; largest relative-L2 difference is
`0.02882777713239193` at L23/H0/q1, maximum absolute difference `0.0262451171875`.
Identical summaries do not establish bitwise equality across containers;
the full-output hashes and sampled tensor files were saved for that check.

All **32 clip-off controls failed in each build** at
`history writer differs from independent bytes: raw`, before attention and
graph checks. The binding, kernel and frozen reference explicitly permit
clip=0, so this cannot be dismissed as an invalid control setting. The terminal
message does not reveal whether codes, FP32 metadata or addresses differ.
No tolerance was relaxed, no golden changed, and no production kernel was
modified. This is an observed diagnostic failure shared by both builds, not
evidence that production clipping changed or caused the model-score regression.

`tools/inspect_accuracy_pipeline.py` is a CPU-only single-file follow-up. It
automatically finds a complete pair with these build/PT identities and matching
diagnostic-script identity; recomputes every saved clip-off golden; distinguishes
prefix/unwritten corruption, packed K/V code changes, metadata bit/ULP changes,
decision-boundary changes and resulting BF16 dequant differences; compares all
32 recorded full-output hashes and saved production samples across builds; and
compares all 32 failed writers' rotated inputs/actual/golden hashes across builds.
Arithmetic variants are reported as hypotheses, never as device-instruction
proof or a reason to change the original FAIL verdict. All input files are
hashed before/after inspection. Full detail is saved; console output is bounded
to aggregate counts and the first failure's arithmetic details per build.

Copy the inspector once to the shared directory and execute once in **either**
container with its service Python environment:

```bash
python3 /softwarePlatform/l00918739/inspect_accuracy_pipeline.py --repo /workspace/new_oscar_ascend --shared-dir /softwarePlatform/l00918739
```

Local inspector validation: 10 host tests passed, including deliberate metadata
ULP, code-plane, prefix, unwritten-page and NaN corruption; bad-golden and
incomplete/mismatched-run rejection; full paired saved-file processing with an
intentional cross-build output change. Actual remote tensors are not available
locally; their classification remains pending. Model-score causality remains
unconfirmed; production, contracts, PTs and serving settings remain unchanged.

### Returned saved-tensor inspection and remaining service scope

User returned `oscar-pipeline-inspection-20261102T112054.462575Z.json`:

- All 64 case input identities match across builds. All 32 production full-output
  hashes and all 32 saved samples match exactly; sample max-abs difference is 0.
- All 32 clip-off writer input, actual-byte and golden-byte hashes also match
  across builds. The failure is shared by the old and new implementations for
  these inputs, not a differential build/layout failure in this diagnostic.
- Each build has 241 K-code and 262 V-code differences from the independent CPU
  golden, aggregated across the 32 clip-off cases (not unique model tokens).
  Every difference is within 1e-5 of a CPU quantization decision boundary.
  All metadata bits match, including all four scale/zero fields; all prefix and
  unwritten bytes match. The first case's maximum distance is 1.1920928955078125e-7.
- A one-code change is not necessarily a tiny dequantized error: observed maximum
  BF16 value differences are 0.5615234375 for K and 0.680908203125 for V. The exact
  contract failure remains a failure. No rounding epsilon or relaxed byte gate
  was introduced. Device intermediate division/addition values were not captured,
  so the precise instruction-level cause is not established by these dumps.

The device result covers the declared one-request/single-split synthetic cases,
not all native mixed batches, multi-split reductions, current-only FIA, GDN,
TP collectives, or model-layer propagation. It materially narrows the evidence
but cannot justify a general declaration that all layout/quantization paths are
correct or that PT generation caused the original top3 difference.

Further host audit followed production `OscarAttentionImpl.forward`, mixed
request slicing, projection scratch, mean subtraction, all-source rotation,
final inverse and delayed store. New `test_official_mixed_buffer_lifetime.py`
executes those actual Python paths with checking CPU device-op doubles:
q4/C4 mixed batches, sink1024/recent2048, contiguous and strided joint QKV views,
two differently rotated/centered layers sharing scratch, two successive steps,
and prepare reuse both on/off. All four cases pass; original projections,
rotated K/V consumed by the writer, per-request positions, padding and arena
addresses are preserved. This is host ownership/wiring evidence, not another
NPU numerical or native-model result.

The next missing evidence is the original per-question benchmark artifacts.
The two local client logs identify all 20 exact run directories under
`/workspace/benchmark-3.1-20260119-master/outputs/default`. None of those
per-question artifacts is available in the local project. A standalone
`tools/collect_benchmark_regression.py` searches `/workspace` and the shared
directory for both dates, reads archived predictions/configs, hashes prompts
and golds, records response length and saved finish/token/correctness fields,
and merges immutable collection files from multiple container namespaces.
It never executes saved Python or reruns a benchmark; archived config literals
are explicitly not proof of the effective request settings. Missing correctness
or prompt identity stays unknown, with no invented answer parser or ordinal
matching. Conflicting saved copies remain ambiguous rather than selecting one.

Transfer that single file to shared storage and use the same command in either
container; if the first collection lacks either date, run it in the other
container to merge the additional evidence automatically:

```bash
python3 /softwarePlatform/l00918739/collect_benchmark_regression.py --shared-dir /softwarePlatform/l00918739
```

The collector's seven tests and four new mixed-buffer tests pass (11 tests,
2.10s). Tests include an actual external-copy CLI run over two simulated
container collections, archived-input preservation, missing/schema/conflicting
evidence, field extraction and refusal to execute saved config code. Production
and frozen numerical contracts remain unchanged; root cause is still unconfirmed.

### Returned benchmark archives and next full-model diagnostic

The user returned two collections, merged in
`oscar-benchmark-regression-a25410c4d75a4ac0a832e03c7760affb.json`.
All 20 requested runs have one unambiguous 127-record prediction file,
no reported read errors and no empty responses. The saved prompt/hash keys
match across all runs (`same_prompt_gold_set_all_runs=true`). Every question
has varying response hashes within each ten-run cohort. Nonzero archived
temperature0.01 means response variation alone is not proof of a race.

The four extracted config literals agree: `ignore_eos=false`,
`max_out_len=1024`, `request_rate=10`, `temperature=0.01`. This does not prove
all effective client/server generation parameters agree. Mean response length
is4070.8976 old versus4078.4331 new characters. These summaries show no broad
response-length collapse, but contain no finish reasons or token counts and
cannot rule out truncation. `stored_correct_count=0` counts available boolean/
numeric correctness fields, **not correct answers**; no per-question scoring
claim can be derived from it. The collector's gold-hash tuple can contain
missing golds, so the compact summary alone does not independently establish
that all reference answers were present. All127 prompt hashes are present.
Discovery recorded89 problems per namespace, but all20 requested runs were
ultimately recovered; no claim of an exhaustive filesystem search is made.

The next diagnostic is `tools/probe_model_regression.py`, one transferable
script, run in each original **service** container with its configured four
cards idle. It launches old PT → new PT → old PT in three owned services.
Each service executes the same128/8192/20000-token synthetic prompts serially
and as a simultaneous three-request batch, generating16 greedy tokens per
request with fixed seed175 and API top5 log probabilities. That is18 short
requests per container, not another AISBench run or model-quality acceptance.
It exercises the full model/TP/GDN/MTP path missing from single-op tests.

Recovered combined PTs are authenticated against the two original matrix
digests, then repackaged into **diagnostic** K/V/combined bundles in a new
output directory using unchanged production publication and runtime validation.
No fit or tensor alteration occurs; these derived pair files are not described
as the original historical K/V files. The original PTs, config and compiled
artifacts are hashed before/after. Candidate flags and full native serving argv
are preserved. Each arm receives a fresh isolated compiler cache, so differences
cannot be attributed solely to one arm reusing an old cache; conversely this
does not reproduce the historical reused-cache condition.

Reports compare restart repeatability, PT changes and serial/mixed responses;
after the second container runs they also compare the same PT across builds.
Log-probability comparisons stop after the first differing generated token,
where the prior generated prefix still agrees. They never compare later
conditional distributions as though their prefixes remained equal. API token
strings are not claimed to be raw token IDs, top5 is not the full logits, and
native scheduler partitions are neither forced nor recorded. Any differences
remain descriptive until reproduced/localized; no quality threshold is invented.

One command after transferring the standalone file to the shared directory:

```bash
python3 /softwarePlatform/l00918739/probe_model_regression.py --repo /workspace/new_oscar_ascend --shared-dir /softwarePlatform/l00918739 --historical-window
```

The configured port must be free and the four cards have at least90% free
memory before each launch; existing jobs are never stopped. It saves full live
logs, HTTP responses, TP/FULL/MTP/graph route evidence and resource-release
results. SIGTERM/SIGINT unwinds the owned service; failures stop subsequent
arms. Local validation:15 new host tests plus7 existing collector tests passed
(22 total,2.62s), including real PT publication/runtime-loader validation,
simulated full orchestration/failure cleanup, prefix-aware comparisons,
cross-container evidence pairing, standalone CLI and actual OS-signal cleanup
of an owned subprocess. **The new full-model diagnostic has not run on NPU.**

Remaining evidence gaps after the CPU comparison below: actual model-level
effect of the two PTs, any already collected capture-repeatability results, historical loaded binary/runtime
identity, and serving numerical variability across the two physical NPU
groups. Identical kernel sources do not prove device numerical determinism;
different device IDs do not prove defective hardware. No production patch
is justified by the evidence so far.

### Surviving PTs identified by the user

The subsequent `tools.rotation_digest --provenance` outputs identify surviving
artifacts matching **both** tested matrix hashes exactly. They are reported at
the same absolute pathname in their respective environments; do not assume
they are simultaneously accessible from one process.

- Both: schema2, perhead_center, layer_kv_head, 16 layers, 4 global KV heads,
  head dimension256, TP4, 24 global query heads, 29867 captured tokens, budget
  30000, prompt SHA `bc2279ebf68c5ba4bf4bad2f7fec37e9463fdb670eb74cba2e9d429ddfd4a8f9`.
- Old fit timestamp1792636830.5455093, new1793168182.9091105. Both declare
  native NPU sampling, offline CPU statistics, no import and no refit.
- Rk, Rv and k_mean component digests each differ in FP32 **and after BF16
  rounding**. Thus this is not merely differing capture paths/timestamps or
  FP32 differences all disappearing under BF16 conversion.
- All four capture-file hashes differ too, but these serialize metadata as
  well as tensors. They do not independently prove elementwise Q/K/V changes.
- Both disagree with the older `fcacf588...` canonical reference. That
  reference is neither one of this comparison's PTs and is not a reason to
  replace either file or enable a new serving gate.

This establishes a real inference-constant difference, **not its magnitude or
the cause of the score regression**. Requested next prerequisite: distinct
paths accessible in one environment for a CPU-only pairwise numeric check
on identical inputs. No new native captures, model benchmarks, production
artifact replacement or NPU connection are authorized by this evidence.

### One-run CPU comparator delivery

The user verified immutable snapshots named `oscar-<matrix_sha256>.pt` in
`/softwarePlatform/l00918739`, accessible across containers. The read-only
`tools/compare_oscar_pts.py` diagnostic checks both expected digests and shared
model/profile/geometry, FP32/BF16 per-component errors, and all64 layer/KV-head
combinations on identical synthetic inputs. It uses the existing v4 CPU
reference for centering, BF16 rotation, scalar clipping .96/.92, mode0 INT2,
KV256 online softmax/PV and final inverse. The controls are exact-rotated,
sink1024/recent2048 mixed INT2, and an explicitly non-production all-history
compression stress case. Context4096 plus four current queries is a bounded
sensitivity fixture, not a reproduction of the LongBench sequences or FIA.

When retained rank files authenticate against their capture manifests, the
same run repeats the paired comparison using sampled K/V and deterministic
queries drawn from their Q second moments. These are **not recorded queries**,
and sampled K/V can span prompts. If both complete tensor inputs for a rank
are available, it also compares raw old/new Q Gram/K/V elementwise with
bounded scratch memory. Missing/hash-mismatched files are explicitly skipped
and counted, never replaced with unverified data. Neither a proxy pass nor
failure establishes the score difference's cause.

Local validation: four comparator tests passed; full CLI smoke exercised all
64 synthetic heads and retained data, missing/hash-mismatch branches, and a
second smoke exercised both authenticated cohorts plus48 raw tensor comparisons.
These local validations use synthetic artifacts only; actual user PT results
are recorded in the next section. The user rejected encoded one-line delivery;
the readable standalone script and a normal Python invocation supersede it.
No production code, serving switches or numerical contracts changed.

### User CPU result, 2026-11-02

[Complete pasted output](../reports/accuracy_regression_20261031/user_pt_comparison_20261102.txt).
The user reports `inputs_unchanged=true`, 123.08 seconds, and full JSON at
`/softwarePlatform/l00918739/oscar-pt-comparison-20261102-011723.json`.
The complete JSON has not been transferred locally. Both expected PT identities
passed; 64 synthetic heads and 64 heads from authenticated new retained inputs
were evaluated. Four old capture files were missing, four new ones verified;
there is no raw old/new capture comparison.

Mean output relative-L2 values below are percentages of the reference output
norm, **not accuracy percentages or acceptance tolerances**:

| Captured-K/V proxy mode | Old PT vs base | New PT vs base | New vs old | New RMSE worse heads |
| --- | ---: | ---: | ---: | ---: |
| Exact rotated, no INT2 | 0.4211% | 0.4101% | 0.5194% | 26/64 |
| sink1024/recent2048 mixed INT2 | 9.0439% | 8.5001% | 9.5704% | 28/64 |
| All-history INT2 stress, not production policy | 25.7996% | 26.0704% | 26.7422% | 34/64 |

The synthetic window means likewise slightly improve (34.5121% to 33.9036%).
This does **not** establish a systematically inferior new PT. Large raw Rk/Rv
relative differences (65.45%/74.36%) measure different bases, not their quality;
small exact-rotated output differences show that interpretation matters.
However, the 9.57% mean window output difference is not zero and cannot rule
out a PT contribution to token decisions. New window max-absolute error is
higher (10.1875 vs 6.75), despite lower mean/max relative-L2. An aggregate
mean is not a per-head non-regression guarantee.

Only the new calibration inputs are available, and they were also used to fit
the new PT; this is not an independent held-out comparison. Queries are sampled
proxies from second moments, not actual recorded model queries. Context4096,
sampled rows that may span prompts, CPU reference arithmetic and the lack of
layer-by-layer model propagation limit causal conclusions. Do not replace PTs,
alter clipping, or conclude that PT variation is either the main cause or fully
exonerated from this result.

### Follow-up source checks and historical-build collection

`runtime._prepare_rotations` obtains the **TP rank** from vLLM; both fitting
and serving slice global heads by this rank, never by a physical NPU ID.
The host regression now exercises all four TP ranks with visible physical IDs
0–3 and 4–7, checking matrix/mean ownership and the MTP identity/zero mean.
This rules out that specific indexing error in the audited code, not a
device-side layout or asynchronous execution defect.

The build signature fingerprints the entire csrc directory, including the
three new historical experiment files, although CMake explicitly compiles
unchanged production sources only. The signature suffix enters the kernel
ELF SONAME, so whole-library hashes can differ without altered kernel
arithmetic. Compile-cache identity additionally includes plugin source,
config (including devices/port), versions, and build artifacts. A new cache
key is expected here; it is not proof of a stale-cache fault or numerical bug.

`tools/compare_saved_service_identity.py` batches the remaining passive checks:
both full service logs' printed build records and source hashes, CANN/version/
compiler settings, package versions, engine config, cache geometry notes,
route markers, and any hash-bound compile-cache receipts still accessible.
`tools.build_ops.main` prints its complete build JSON into deployment output,
so separate build logs need not survive. If that record is absent, the collector
follows recorded launch paths and searches mounted roots for the same timestamped
run's `build-ops.log`. It does not substitute the current `reports/build.json`
or a different run. Missing/inconsistent/multiple records remain explicit.
No cross-machine connection, rebuild, restart, model inference, or PT change
is performed. The user clarified that command transfer, not machine execution
cost, is the burden: batch independent checks and save the full report.

The initial instruction to run only in the new container was incomplete:
both shared service logs were read, but discovery could not see the old
container's private files. The collector now saves atomic, checksummed
evidence snapshots on the shared mount and combines prior collections only
when both service-log hashes match exactly. Run the same command once in
**each original container**, in either order. The second run incorporates
private build-log/receipt evidence found by the first, without reopening its
paths in the wrong filesystem namespace. Collection host/mount namespace,
source paths and file hashes remain attached. Conflicts, missing evidence and
corrupt snapshots are explicit; the current checkout/build never replaces a
missing historical record. No third command is required to merge reports.
All 11 collector tests passed, including two isolated-file collection sequences
in opposite orders, corrupt snapshot rejection and exclusion of evidence for
a different service log. These are host fixtures, not access to the user's
containers or proof that the historical files still exist there.

## Observed regression

Both supplied client logs contain ten runs of 127 LongBenchv2 questions.
Selecting three runs by overall accuracy (the convention reproducing the
previous c871 report) gives:

| Metric | c8712740 | 9f29433 | Change (percentage points) |
| --- | ---: | ---: | ---: |
| accuracy | 45.931759 | 43.569554 | -2.362205 |
| easy | 50.387597 | 51.162791 | +0.775194 |
| hard | 43.650794 | 39.682540 | -3.968254 |
| short | 45.931759 | 43.569554 | -2.362205 |

Selected runs: old 5/10/6, new 6/4/8 (one-based). Old runs 6/8 tie
on overall accuracy; the earlier report uses run 6's easy score. Selecting
run 8 instead gives old easy 51.162791; overall/hard conclusions do not change.
Independent per-metric top-three selection is a different statistic; both are
saved in the audit. Overall ten-run means are 43.385827 → 40.866142.
This establishes a score decrease in the supplied logs, not its cause or a
paired statistical significance claim. No RPS-based explanation is assumed.

Reproduce with `python3 reports/accuracy_regression_20261031/audit.py`.
[Structured evidence](../reports/accuracy_regression_20261031/audit.json)
includes log hashes, exact score lines, all runs, and source blob identities.

## Code and layout audit

- All 107 non-experiment `csrc/` files are byte-identical. The `csrc/` tree
  ID differs only because historical native-exact experiment files were added.
  There is no new attention layout, alignment, DMA, Cast or kernel change.
- `configs/` and the generated default candidate dictionaries match exactly.
  Request-window mapping/storage, checkpoint retention, FULL cache readers,
  rotation/clip arithmetic, q4/q1/C4/C16 selectors, and launch/timer code match.
- The net production behavior change is `prefill_state_contract.py`: extend
  the existing none/APC-off MTP protection to none/align regardless of APC.
  `plugin.py` changes only its associated log and comment. Policy cleanup
  removes a retired config key; production has no reader of that key. The new
  prefix-cache test command is opt-in, not part of normal serving.
- The changed native fold would otherwise select only true warm prefills of
  `num_spec + 1` tokens with previous state, not ordinary long prefills or
  genuine speculative decode rows. The graph override applies when the
  maximum scheduled width also matches that speculative width.
- The old fold's accepted-count replacement (1 → 4) really does read the
  wrong incoming SSM column and conv offset in the pinned source. Merely
  restoring that fold is not a justified fix. The current prefill path
  gathers column zero, uses native `[B, Nv, Dv, Dk]` state and TND inputs,
  then commits the returned final state to column zero. The chunk tiling
  agrees with this state shape; no transpose mismatch was found in this
  local interface audit.
- Disabling the fold can expose native chunk-prefill arithmetic and mixed
  metadata that the old route bypassed. A valid stale-state counterexample
  does **not** certify those kernels' numerical results on four-token inputs.

## Verification and limits

156 existing tests + 6 subtests passed for state protocol, numeric witness,
graph dispatch, checkpoint lifecycle, source protection and window storage.
The verified-reference adapter supplied three absent native reads in memory;
reference files were not edited. Initial Python discovery timed out importing
torch; discovery with OMP/MKL threads bounded to one succeeded.

48 new tests execute the complete pinned GDN metadata `build` method through
graph → mixed → graph transitions, all 24 permutations of two spec rows and
two prompt rows, with 4/4 and 4/12 prompt lengths. They check token permutation,
SSM/conv page selection, initial-state flags, accepted counts and sequence
lengths. The fixture starts with an already gathered four-column state table;
unused Triton chunk-planning and conv-launch payloads are stubs. This does not
execute device kernels, async copies or graph replay.

53 additional reader/resume, attention-fixture, prefix/window protocol,
window-config and serving-variant tests passed. Total: **257 + 6 subtests**.
Logs are in `reports/accuracy_regression_20261031/`.

Before the project-level follow-up above there was no CANN change,
compilation or CPU-debug execution. That follow-up rebuilds/runs the existing
CPU-debug harness, with no production change, NPU connection, inference,
quality rerun or performance measurement. The native chunk kernel
implementation is absent from this sparse reference tree (only its tiling is
available). Existing numerical witnesses execute recurrent golden equations
and prefill state assignment, not the actual native chunk kernel.

## Missing evidence and next decision

Root cause remains **unconfirmed**. Corrected service evidence has established
APC-off, distinct tested PTs, and the user's device/port-only config change.
Current disk hashes do not establish historical native package/binary identity.
The historical log collector recovered matching production build receipts,
as described above, without another inference run.
`logs/oscar-launch-diagnostics.json` describes another window/model identity and
must not be substituted for either service.

No new attention layout/alignment defect has been demonstrated. The new CPU
result does not justify PT replacement; the source audit does not justify
reverting the state fix, changing physical-head indexing, deleting graph
caches, or rebuilding with different flags. If saved historical identities
agree, a controlled device comparison with fixed PT/input/route is needed to
separate data-dependent numerical variability from a source regression;
the current proxy cannot make that causal claim.
