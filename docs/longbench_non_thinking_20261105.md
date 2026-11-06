# Explicit 4096-token non-thinking evaluation

User-authorized new protocol: full 127 questions, ten rounds, original AISBench
scorer, max_out_len=4096 and chat_template_kwargs.enable_thinking=false. This
supersedes the previous 1024 restriction only for this opt-in evaluation. It
cannot establish repair of the original 1024 protocol. Prompts still request
step-by-step reasoning; disabling template thinking does not force short answers.

## Current manual workflow (2026-11-06)

The user will edit the installed AISBench client configuration on the real
machine manually. No local change to that external file is implied. The regular
candidate launcher already includes current production changes; numerical trace
hooks and the auxiliary strict scorer are not part of this evaluation.

CPU+NPU, one arbitrary container, one foreground service launch:

```bash
bash scripts/install_serve.sh --variant candidate --enable-prefix-caching
```

A local CPU-only `--plan` check confirmed candidate selection and the emitted
`--enable-prefix-caching` flag. This does not establish real-machine execution.
Use the port printed by the actual launch; do not assume 9090 from historical
reports (the repository target currently specifies 8989).

In `/workspace/benchmark-3.1-20260119-master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`,
set `models[0].max_out_len=4096` and
`models[0].generation_kwargs.chat_template_kwargs.enable_thinking=False`.
These are configuration field paths, not literal Python attribute assignments.
Merge into the existing mappings, preserving sampling, template and endpoint
settings. Update conflicting existing output-limit aliases and any existing
`extra_body.chat_template_kwargs.enable_thinking` consistently. Ensure the
client endpoint matches the launched service.

CPU client calling the NPU service, same container: after service readiness,
run the following command manually ten times sequentially in a second terminal.
Keep the same service running between rounds; retain each round's result path.

```bash
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
```

Each round covers all 127 questions with original AISBench scoring. Save the
service logs/effective-target.json, build/PT identities, client configuration,
accuracy logs and predictions. Report per-round scores, ten-round means, and
all four metrics from the same three rounds ranked by overall accuracy (earlier
round breaks ties). Refusals/truncation remain separate response-quality counts;
no responses are excluded from accuracy. Unknown finish metadata remains unknown.
The saved-prediction analyzer is documented in
[the README](../README.md#longbenchv2-已保存预测问题分析).

The older managed/rerun helpers below require a source client configuration with
1024 tokens and apply isolated overrides. They are not needed for this manual
workflow and will reject an installed source config changed to 4096.

## Updated baseline and returned candidate (2026-11-06)

Baseline source: `logs/bf16_acc_baseline_pc_output4k_20261105.log` (local supplied
log, not versioned). SHA256: `ef05024cd82071a9a651b435f4d5bd4d25d92154b1dd5d3d20e232891a8f6be8`.
The user confirms prefix caching enabled and output budget 4096. The log contains
six completed rounds of 127 requests (762 total), dataset version 324293,
concurrency 32 and request rate 10. Baseline thinking mode, effective service/PT
identity and question-set hash are not established by this log.

| Baseline round | Run directory | Accuracy / short % | Easy % | Hard % |
|---|---|---:|---:|---:|
| 1 | 20261105_093907 | 58.267717 | 76.744186 | 48.809524 |
| 2 | 20261105_100858 | 61.417323 | 79.069767 | 52.380952 |
| 3 | 20261105_103225 | 61.417323 | 76.744186 | 53.571429 |
| 4 | 20261105_105633 | 65.354331 | 81.395349 | 57.142857 |
| 5 | 20261105_111920 | 66.929134 | 81.395349 | 59.523810 |
| 6 | 20261105_114252 | 61.417323 | 79.069767 | 52.380952 |

Candidate evidence is the user-returned report at
`/softwarePlatform/l00918739/oscar-longbench-rerun-20261105T064147-7c81bb38/report.json`:
ten rounds, 1270 responses, max_out_len=4096, disable_thinking=true,
original AISBench scoring, inputs unchanged. Client hash:
`1ed89e10950596976a3b77090e32fcee9599960e11acfab0bacca591c93dd43f`;
question-set hash:
`525123d345a1289f253569445c3e12f389f8e6d87c07b02d5de5a63d1008ae5a`.
Its summary does not establish candidate prefix-cache configuration or service
identity. The real-machine report has not been read locally.

| Metric | Baseline mean % (6 rounds) | Candidate mean % (10 rounds) | Baseline top-3 % | Candidate top-3 % | Top-3 change (pp) |
|---|---:|---:|---:|---:|---:|
| Accuracy | 62.467192 | 64.015748 | 64.566929 | 66.666667 | +2.099738 |
| Easy | 79.069767 | 78.372093 | 80.620155 | 79.844961 | -0.775194 |
| Hard | 53.968254 | 56.666667 | 56.349206 | 59.920635 | +3.571429 |
| Short | 62.467192 | 64.015748 | 64.566929 | 66.666667 | +2.099738 |

Baseline top-three rounds are 5,4,2 using earlier-round tie breaking; rounds
2,3,6 tie for third overall. Candidate top-three rounds are 1,5,4. Independent
per-metric top-three selection is not used. There is no observed overall
candidate deficit, but selecting three of ten versus three of six is not an
equal-round comparison. Match thinking, caching, sampling, prompts, scorer and
service identities and obtain ten baseline rounds before formal acceptance.
Existing missing-round evidence should be retrieved before requesting reruns.
This new protocol does not establish repair of the historical 1024-token gap.

## Earlier isolated-client workflow

CPU client plus NPU service: run in one arbitrary container per configuration,
against its already-running ordinary install_serve.sh service. Do not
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

## Managed startup and evaluation

CPU+NPU, one arbitrary container per invocation. Serialize runs sharing physical
NPUs; containers do not identify comparison sides. Stop any existing service on the configured port first.
The wrapper refuses an occupied port and never kills an unrelated service.

```bash
bash scripts/serve_benchmark.sh \
  --shared-dir /softwarePlatform/l00918739 \
  --model-config /workspace/benchmark-3.1-20260119-master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py
```

This invokes the ordinary install_serve.sh --variant candidate, waits up to two
hours for health, then runs ten full rounds with 4096 output tokens and thinking
disabled. It binds the isolated client config to the launched service port,
leaving installed client files unchanged. --config selects the service target;
--rear-cards uses the normal launcher's explicit rear-card option. Both streams
print live and are saved under oscar-managed-benchmark-*/. Ctrl-C or failure
cleans owned client and service process groups. Existing services are not reused.
Return LONGBENCH_DONE and MANAGED_BENCHMARK_DONE. This is not a performance test.
