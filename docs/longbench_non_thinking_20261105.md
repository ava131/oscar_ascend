# Explicit 4096-token non-thinking evaluation

User-authorized new protocol: full 127 questions, ten rounds, original AISBench
scorer, max_out_len=4096 and chat_template_kwargs.enable_thinking=false. This
supersedes the previous 1024 restriction only for this opt-in evaluation. It
cannot establish repair of the original 1024 protocol. Prompts still request
step-by-step reasoning; disabling template thinking does not force short answers.

CPU client plus NPU service: run once in each container, sequentially in either
order, against its already-running ordinary install_serve.sh service. Do not
start the numerical diagnostic. Use the existing endpoint in the local config.

```bash
bash scripts/rerun_longbenchv2.sh \
  --shared-dir /softwarePlatform/l00918739 \
  --model-config /workspace/benchmark-3.1-20260119-master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py \
  --max-out-len 4096 --disable-thinking
```

Original installed files remain unchanged. An isolated full client config feeds
the actual AISBench CLI. The recording proxy forwards streaming bytes, allows
native retries, checks cap/false on every outgoing request and saves raw SSE,
finish reasons and usage when present. Original four metrics and top-three by
overall accuracy remain authoritative. Strict post-think scores are inapplicable.
Service identities remain explicitly unestablished by client configuration;
container order, ports and NPU IDs do not identify versions. Window differences
must be retained and discussed, not silently normalized.

Logs and per-round wire-summary.json live in the printed output directory.
--status --shared-dir reads progress on CPU only in either container. Ctrl-C
stops the client; the independently launched service remains user-owned.

CPU-only, once in either container accessing shared evidence:

```bash
python3 -m tools.inspect_saved_service_rounds \
  --shared-dir /softwarePlatform/l00918739 \
  --report /softwarePlatform/l00918739/oscar-service-check-20261105T031731-d24cbd12/report.json \
  --report /softwarePlatform/l00918739/oscar-service-check-20261105T045949-f87813cf/report.json
```

This reads saved rank errors, input diagnostics and disabled responses. The
latest HTTP500 summaries alone do not establish their underlying worker error.
No NPU execution is performed by the reader.
