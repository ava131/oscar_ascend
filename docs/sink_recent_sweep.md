# Sink/recent accuracy sweep

Based on `https://gitcode.com/jpl123/gpt_new_oscar_kimi.git`, branch
`codex/oscar-bf16-attention`, commit `e2a1a97`. Development branch:
`codex/oscar-sink-recent-sweep`.

The original [OSCAR paper, Section 5.3 / Table 5](https://arxiv.org/html/2605.17757v1#S5.SS3)
tests (sink, recent) = (0,0), (32,128), (64,256), (128,512), (256,1024).
It selects 64/256 as an accuracy/memory tradeoff on Qwen3-4B-Thinking-2507.
This is a starting range, not proof of the best setting for Qwen3.8-27B.

The checked-in scripts cover all 16 combinations of sink {32,64,128,256}
and recent {128,256,512,1024}, plus 0/0. Cross-pairs are our extension to
separate the two effects; they are not reported paper experiments.

Run the complete automated grid with one command (from your usual AISBench
working directory, or specify `--bench-cwd`):

```bash
bash scripts/run_sink_recent_sweep.sh --output logs/sink-recent-rounds
```

The runner installs/builds the candidate and prepares rotations once. It then
starts one service per configuration, waits for health, runs this command
**5 times sequentially**, stops that service and verifies resource release:

```bash
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug --work-dir <unique-run-directory>
```

The added `--work-dir` only isolates output files. Your existing AISBench model,
dataset, endpoint (confirmed localhost:8989 / qwen3.8), generation and sampling
settings are preserved. Use the same Python environment as your working
`ais_bench` command. No seed, output length or concurrency override is added.
Stop any manually started service on port 8989 before starting the sweep.

**One configuration = one round. Final score = arithmetic mean of the highest
3 overall `accuracy` scores among exactly 5 successful runs.** Scores are read
at full precision from `results/vllm-api-stream-chat/LongBenchv2.json`, not rounded
terminal tables or category metrics. Ties select earlier run indices. All five
scores, chosen top three, their mean and the ordinary five-run mean are retained.
The requested top-three mean is the ranking metric; it is not the all-run mean.

The default grid has **17 configurations / 85 AISBench invocations** when all
rounds succeed. 64/256 runs first and the 0/0 ablation last. For five paper pairs,
add `--preset paper` (50 invocations). For a custom grid, use e.g.
`--sink 32,64,128 --recent 128,256,512`. For one round, use
`--sink 64 --recent 256`. `--plan` prints the configuration and command without
building, importing AISBench or accessing an NPU.

Outputs under `--output`:

- `summary.csv` / `summary.json`: configuration results and ranking of complete rounds.
- `manifest.json`: source/config identity and installed AISBench config hashes.
  Unreadable entries in the benchmark tree (e.g. dangling symlinks under
  `configs`) are ignored and reported: AISBench cannot load them, so they are
  not part of the resume identity.
- `sink-N_recent-M/result.json`: latest round status and all run scores.
- `sink-N_recent-M/round-*/`: effective target, live service log, cleanup evidence,
  and `eval-01` through `eval-05`, each with command, exit code, log and AISBench artifacts.

A failed invocation or missing/ambiguous score makes that round incomplete;
there is no top-three score from fewer than five successes and no automatic
replacement sampling. After safe cleanup the runner continues to the next
configuration, excluding failed rounds. It stops if interrupted or cleanup is
unconfirmed. Add `--stop-on-error` to stop on any failed configuration.
Exit status is nonzero if any configuration failed.

Resume using the same grid/options and output path:

```bash
bash scripts/run_sink_recent_sweep.sh --output logs/sink-recent-rounds --resume
```

Completed configurations are skipped. An incomplete configuration starts a fresh
5-run round in a new directory; its earlier partial round remains on disk.
Resume rejects changed source, target, grid, AISBench config or working-directory
identity. Keep the dataset files unchanged too: their potentially large contents
are not hashed. `--skip-build` is available only when this branch's artifacts and
rotations are already installed. Per-evaluation timeout defaults to 24 hours and
is configurable with `--eval-timeout`.

The previous individual manual launchers remain available, but are not needed
by the combined runner:

```bash
bash scripts/sink_recent_sweep/sink-64_recent-256.sh
```

Every script delegates to `install_serve.sh --variant candidate --config ...`:
installation, compilation, rotation preparation and live logs use the existing
entry. Build caches may be reused by that entry. Default cards 0–3, port 8989,
MTP, graph, token budget, rotation selection and timers retain existing behavior.
For rear cards, append `--rear-cards` (cards 4–7, port 7878).
For a command-only preview, append `--plan`.

Configs differ from `configs/target.json` only in sink_tokens/recent_tokens.
They are snapshots: regenerate into a new directory after changing your base
configuration. Generated bundles must stay at their generated location relative
to the repository, or be regenerated after moving them.

Generate only the five paper pairs, or a custom exhaustive bounded grid:

```bash
python3 -m tools.sweep_sink_recent --preset paper --output scripts/sweep_paper
python3 -m tools.sweep_sink_recent --sink 32:128:32 --recent 128:512:128 --output scripts/sweep_fine
```

Ranges are inclusive; comma-separated lists also work. The generator never
launches services or evaluations and refuses to overwrite a nonempty output
folder, protecting manual results. There is no unbounded “all integers” sweep.

Use identical dataset/subset, prompt template, output limit, sampling, seed,
and concurrency across runs. Repeat close results with the same seed set.
Choose by your task accuracy, considering extra exact-window storage; neither
monotonic accuracy improvement nor a global optimum is assumed.

Native snapshot checks remain authoritative: sink and recent+MTP must fit the
physical FULL page, and their storage must fit native padding. Larger pairs
may fail startup for the actual model geometry. Mark those as failed; do not
interpret a startup/OOM failure as an accuracy score or change memory budgets
between runs to hide it. Zero recent retains the configured MTP reserve.

Archive #94/#95/#125 informs reuse of live-logged deployment and real exit
codes; #127/#128 informs preserving runtime physical-page validation.
Local checks cover range parsing, generated configs, shell syntax, candidate
launch plans, exact score selection, top-three averaging, five isolated evaluator
invocations, incomplete-round rejection and service cleanup under failure. No NPU connection, model accuracy or performance test was run.

AISBench output layout and `--work-dir` contract:
[official accuracy guide](https://ais-bench-benchmark.readthedocs.io/en/latest/base_tutorials/scenes_intro/accuracy_benchmark.html).
The existing real-output example in `reports/target_longbench_regression.txt`
confirms the `LongBenchv2` / `vllm-api-stream-chat` / `accuracy` names used here.
