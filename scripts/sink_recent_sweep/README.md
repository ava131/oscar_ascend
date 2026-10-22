# Manual sink/recent sweep

For the combined automatic five-run/top-three workflow, use
`bash scripts/run_sink_recent_sweep.sh`. See `docs/sink_recent_sweep.md`.

Run one .sh at a time from any working directory. Wait for service readiness, then run your usual evaluation in another terminal. Save its result in results.csv. Stop the service with Ctrl-C and wait for worker cleanup before starting the next script.

Start with sink-64_recent-256.sh (current default), then the paper pairs 32/128, 128/512, 256/1024. The 0/0 pair is a no-protection ablation. Cross-pairs isolate sink and recent effects. All scripts accept --rear-cards, --model, and --plan through the existing launcher. --plan does not start a service.

Keep dataset, prompt template, generation length, sampling, seed and concurrency identical. Record startup/OOM/evaluation failures as failed, not zero accuracy. These windows have not been validated on your NPU; native snapshot capacity checks remain active.

Source: [OSCAR Section 5.3, Table 5](https://arxiv.org/html/2605.17757v1#S5.SS3). The paper's model differs from this project's Qwen3.8-27B; its optimum need not transfer.
