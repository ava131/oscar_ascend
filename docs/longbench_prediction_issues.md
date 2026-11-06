# Saved LongBenchv2 prediction issues

This is CPU-only analysis in one arbitrary container. It reads existing files,
does not call a model, and needs only Python's standard library. It does not
read gold labels or correctness scores to classify responses, rescore answers,
or certify that an accuracy gap is closed. A well-formed wrong answer is not
an issue; a length-terminated response is counted regardless of correctness.

## Command and input discovery

CPU-only, one container with the saved predictions, once per accuracy file:

```bash
git pull --ff-only && bash scripts/analyze_longbench_predictions.sh logs/sink1024_recent2048_bench_c87127409da59b0d0b6e70ed3609095353905600.log
```

The positional argument accepts:

- An AISBench accuracy log containing `Current exp folder` / `write summary to`
  paths, including the ten-round samples in `logs/`. Repeated txt/csv/md paths
  for the same round are deduplicated.
- A file under a saved run's `summary/`, or its
  `results/<model>/LongBenchv2.json`. This identifies one round.

The analyzer finds the sibling `predictions/<model>/LongBenchv2.json` or
`.jsonl` file. It does not analyze postprocessed evaluator answers instead of
raw text. Multiple candidates are an error; `--model` selects a model directory.
Indexed JSON objects, record lists and LF-separated JSONL are supported.

Optional arguments:

| Argument | Purpose |
| --- | --- |
| `--outputs-root PATH` | Search relocated `PATH/<run>/predictions` or `PATH/outputs/default/<run>/predictions`; repeatable. No whole-machine scan. |
| `--model NAME` | Select the prediction model directory if multiple models exist. |
| `--max-out-len N` | Reference output cap when needed. Recorded per-response request caps take precedence. This never changes generation. |
| `--output PATH` | JSON output; defaults to `<input-stem>-prediction-issues.json` beside the input. Inputs cannot be overwritten. |
| `--workers N` | Concurrent independent round reads, default up to eight available CPU cores, maximum32. |

Archived configuration caps are read as Python literals, never executed.
Conflicting literals leave the inferred cap unknown. No cap is assumed to be
1024 or4096. Actual finish reasons can prove length termination even without
a saved cap. The analyzer does not reconstruct API token counts by retokenizing.

## Count definitions

| Field | Meaning |
| --- | --- |
| `length_terminated` | Recorded finish reason `length`, `max_tokens`, or `max_output_tokens`; generation was stopped by a length limit. Does not prove the response lacks an answer, or distinguish context exhaustion from an output cap without further metadata. |
| `termination_unknown` | No recognized termination reason; these responses must not be treated as known untruncated. |
| `at_output_cap`, `above_output_cap` | Recorded generated token count compared with the recorded/reference cap. Equality alone is not truncation proof; a normal stop can occur exactly at the cap. |
| `possible_cap_hit_unknown_finish` | At the cap, but no recognized finish reason. Separate from confirmed length stops. |
| `explicit_api_refusal` | Saved API refusal field is nonempty. |
| `text_refusal_candidate` | Conservative refusal/inability wording in the apparent answer region, without an explicit choice. A heuristic needing review, not a semantic classifier. |
| `refusal_any` | Union of explicit API refusal and text candidates. |
| `request_error`, `content_filtered` | Recorded request error/failure/HTTP error, or content-filter finish reason. |
| `missing_prediction`, `empty_response` | Unsupported/missing raw text field, or a present but empty/whitespace string. |
| `reasoning_unclosed`, `reasoning_markers_malformed` | Literal unclosed or malformed think tags. Neither proves thinking settings or truncation. |
| `no_explicit_final_choice`, `multiple_final_choices` | No recognized answer statement/bare choice, or multiple distinct explicitly stated choices. These are syntax diagnostics, not correctness/finality judgments. |
| `repetition_candidate` | At least four identical nontrivial output lines, outside explicit reasoning. Not a comprehensive repetition detector. |
| `metadata_conflict` | Contradictory saved finish reasons, counts or per-request caps; conflicting values are not silently selected. |
| `any_issue` | Union of issue flags; excludes unknown termination and mere count-at-cap evidence. |

Refusal parsing uses text after `</think>` when present; it does not label
phrases inside an explicitly unfinished think block as refusals. A prose-only
response without tags can still contain reasoning; text classification remains
heuristic. No embedded letters from `Article` or `Also` count as choices.
Flags overlap: adding issue counts does not yield the number of affected
requests. `any_issue` counts each affected saved prediction once. Missing
termination metadata is displayed separately, not evidence of a delivery error.

## Per-round and aggregate results

The terminal displays each round's response count and major issue counts, then
all categories with four separate statistics:

- **Mean count per round:** sum of counts divided by analyzed rounds.
- **Mean rate per round:** arithmetic mean of each round's issue percentage.
- **Total count:** sum across analyzed rounds, including repeated evaluations.
- **Pooled rate:** total issues divided by total saved responses. This differs
  from mean round rate when round sizes differ.

The JSON includes every round's counts, rates, metadata coverage, source paths
and hashes; per-response flags, short tails and refusal matches allow review.
It includes all saved prediction records in denominators. It cannot infer
requests wholly absent from prediction files or recover missing outputs.
Missing/ambiguous/malformed rounds are listed as unavailable, never zero-filled;
aggregates state included/excluded round counts. Mixed output caps and unequal
round sizes are listed explicitly; results do not establish protocol equivalence.
Different model-directory labels are not combined into one average.

Exit0 means all discovered rounds were analyzed, not that they are issue-free.
Exit2 means partial evidence or an input failure. Inputs are hash-checked for
changes during analysis. Analyze completed runs. Terminal output shows at most
100 round rows; the JSON retains all rounds. Historical files lacking finish
metadata can yield zero *confirmed* length stops alongside many unknowns;
the actual truncation count remains undetermined.

Local validation uses both real repository log samples for round discovery and
synthetic prediction files for classification, relocation and CLI tests. The
real-machine prediction directories are not available in the development workspace.
