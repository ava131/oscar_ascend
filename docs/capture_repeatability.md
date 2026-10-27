# Same-machine native capture repeatability

Run on node93 from its tested checkout root, with the configured four NPUs idle:

```bash
bash scripts/check_capture_repeatability.sh
```

The wrapper discovers Python by native-stack imports (see
[`python_environment.md`](python_environment.md)). It runs the checkout's own
`tools.calibrate_model_rotations` twice, sequentially, in fresh process groups,
with OSCAR disabled. No PT fitting or publication occurs. Existing services are
not stopped. Only child process groups started by this runner may be terminated.
Capture failure or timeout stops the experiment before starting the next engine.

Default PT is the retained `a7b5def.../qqt_sst_626c88fcd0ea10c9564c/calibrated.pt`.
The runner authenticates retained rank files and validates model identity,
calibration profile, prompts, token counts, heads, layers and TP count. It derives
an absent rotation variant from the PT, then requires the profile to match.
Use `--config path/to/historical/effective-target.json` if needed; relative config
paths are relative to the target repo. `--artifact`, `--output` (must be new),
and `--timeout` are also accepted. It hashes the existing calibrated PT, K/V
rotation files and completion marker before and after the experiment.

Outputs go to a new `logs/capture-repeatability-<timestamp>/`:

- `A/`, `B/`: fresh native manifests and retained rank tensors;
- `capture-A.log`, `capture-B.log`: full engine output;
- `report.json`: source/config/environment identity and exact elementwise
  comparisons for A vs B, old vs A, old vs B;
- `summary.txt`: bounded summary (48 lines / 16,000 bytes), including interpreter;
- `runner.log`, and on failure `runner-error.log`: parent diagnostics.

Comparisons report differing element counts, max absolute difference and RMSE for
Q Gram statistics and K/V samples, per layer/rank and aggregated. Completed
experiments return 0 even when captures differ; operational failures return nonzero
(timeout 124). Differences establish capture variability, not model-score causality.
Exact A/B equality establishes repeatability for these two runs only.

## Run while preserving an older checkout

Fetch the diagnostic commit, then extract these three files into one new temporary
directory: `scripts/check_capture_repeatability.sh`, `tools/discover_python.py`,
`tools/check_capture_repeatability.py`. Run the extracted shell script from the old
checkout root. This uses the old checkout's capture implementation and leaves its
HEAD and working files unchanged. A pinned extraction command is supplied with
delivery. Device execution and results remain pending user execution.
