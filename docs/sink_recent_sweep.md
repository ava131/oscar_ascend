# Manual sink/recent accuracy sweep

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

Start with the current default:

```bash
bash scripts/sink_recent_sweep/sink-64_recent-256.sh
```

After the service is ready, run your normal evaluation in another terminal.
Record the score and evaluation log path in `scripts/sink_recent_sweep/results.csv`.
Stop the service with Ctrl-C; wait for workers to exit before starting the next
script. Start with the four nonzero paper pairs, then evaluate cross-pairs
around the best pair. Run 0/0 separately as the no-protection ablation.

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
Local checks cover range parsing, generated configs, shell syntax and candidate
launch plans. No NPU connection, model accuracy or performance test was run.
