# OSCAR Ascend 外部适配工程

固定优化交付入口：`git pull --ff-only && bash scripts/install_serve.sh --variant candidate`。每轮实现均须同步编译、候选配置和实际算子路由；直启与probe共用`tools/serving_variants.py`候选预设。该直启命令仍不运行测试/probe/AISBench，后四卡只需追加`--rear-cards`。

已实现 FULL 层 INT2 缓存、真正的 Cube/Vector attention、融合旋转/裁剪/写入、精确窗口、MTP 位置修正、固定图缓冲、外部插件及一键安装/探针/服务流程。GDN 使用原生状态和 reshape。新增代码不覆盖原生 vLLM/Ascend 源文件。

可选的同机 Memcache 前缀卸载通过外部 `OscarAscendStoreConnector` 接入；显式配置
RAM预算/MMC后仍用上述 `install_serve.sh --variant candidate` 启动。终端区分
`READY` 与成功消费外部恢复后的 `WORKING`。配置、兼容改造和验证边界见
[Memcache offload 指南](docs/kv_offload_memcache.md)。独立A2算子仿真入口为
`bash scripts/test_offload_simulator.sh --ascend-home "$ASCEND_HOME_PATH"`，不加入服务直启流程。
仿真加速分别控制 CAModel 线程、测试核 launch grid 和独立 case 并发；选项与验收进度见
[仿真加速说明](docs/kv_offload_memcache.md#simulator-cpu-utilization-and-acceleration-qualification)。
C4 的本机完整缓存恢复测试在 20 核 launch grid / 24 仿真线程下由 1584 秒降到 846 秒，
C16 由 5131 秒降到 2615 秒，输出均逐位一致；q4 与冷前缀恢复也通过独立进程并发检查。
q1 小用例增加线程并不总能提速。
五项 A2 仿真用例及 443 项主机回归已通过，详细来源见上述指南；这些存在后台竞争的本地
仿真结果不能视为真机性能或 Memcache RDMA / 完整服务验收。

## MTP 接受率分析（原生 baseline / OSCAR 通用）

独立脚本 [`tools/analyze_mtp.py`](tools/analyze_mtp.py) 仅依赖 Python 标准库。
OSCAR 运行时只打印缓存复用和 decode 等统计，不打印 MTP 汇总；MTP 原始计数
保存在 `statistics/*.jsonl`，接受率与平均接受长度由该独立脚本离线计算。
原生 vLLM 的 `SpecDecoding metrics` 日志保持不变，仍可用于 baseline 分析。
在项目根目录执行即可，不需要安装 OSCAR、PyTorch 或连接 NPU，也不需要重新运行 baseline。
输入使用**服务端日志**，其中应包含 `SpecDecoding metrics:` 及整数 `Accepted` / `Drafted`
计数；AISBench 的 E2EL/TTFT/TPOT 汇总表不包含这些计数，不能用于推算 MTP 接受率。

分析单个 baseline 或 OSCAR 日志：

```bash
python3 tools/analyze_mtp.py --log /path/to/baseline.log
python3 tools/analyze_mtp.py --log /path/to/oscar.log --output mtp-oscar.json
```

比较两次运行，并保存完整分析结果：

```bash
python3 tools/analyze_mtp.py \
  --baseline /path/to/baseline.log \
  --candidate /path/to/oscar.log \
  --output mtp-comparison.json
```

命令会直接打印 JSON 摘要；`--output` 可选，指定后还会保存完整采样、来源行号、进程分组和告警。
请替换示例路径；输出文件的父目录须已存在。尽量使用各自同一轮、覆盖相同负载阶段的完整原始日志，
并核对模型、MTP 深度、采样参数和请求负载是否一致。

主要字段的含义：

| 字段 | 含义 |
| --- | --- |
| `accepted` / `drafted` | 已观测日志范围内的接受 / 草稿 token 总数 |
| `acceptance` | `sum(accepted) / sum(drafted)`，取值 0–1；不是各窗口百分比的算术平均 |
| `acceptance_change_percentage_points` | OSCAR 减 baseline 的接受率差，单位为百分点；例如 `-5` 表示下降 5 个百分点 |
| `recent_native_intervals` | 最近三个原生日志窗口，包括打印的平均接受长度和逐位置接受率 |
| `mean_acceptance_length` / `position_acceptance` | 有精确草稿事件计数时才给出聚合结果；普通文本日志缺少该计数时为 `null` |
| `decode_only` | 结构化统计提供的纯 decode 批次 MTP 结果；普通原生日志无法可靠识别时为 `null` |
| `warnings` / `coverage` | 缺失或异常计数、重复记录、计数重置及覆盖范围说明 |

普通文本中的平均接受长度与逐位置比例经过舍入；工具保留这些窗口观测，不用 `drafted / 3`
猜测草稿事件数。`null` 表示无法确定，不表示接受率为零。缺少日志的时段不会被补造。

也可以把 OSCAR 自动保存的**单个统计 JSONL 文件**作为输入。启动时打印 `statistics_dir`，
调度器随后打印 `statistics_file`；将后者的实际路径传给脚本：

```bash
python3 tools/analyze_mtp.py --log /path/to/run/statistics/process-run.jsonl --output mtp-exact.json
```

结构化输入按每个运行的最新累计快照计算精确接受长度、逐位置比例和纯 decode 统计；
同一文件里的原生文本计数不会再次累加。原生 baseline 的已有日志仍可直接分析，无需开启额外插件。
服务每30秒及正常退出时一次打印三行纯文本：

```text
[oscar-stats] requests: total=120 (+8/30s) pending=27 | reuse=90/100 (90.0%)
[oscar-stats] cache total: local=46.2% external=23.8% fresh=30.0% | full-hit=18 logits-only=7
[oscar-stats] full-hit total: TTFT=0.80s E2E=23.85s TPOT=45.1ms | decode batches/30s=145
```

`total`为累计完成量，`pending`为未完成量；增量和decode批次标注实际区间。
reuse以可统计缓存覆盖的请求为分母，三种token占比共用这些请求的prompt token总数。
full-hit仅指零prompt计算，与重算一个token的logits-only分开；耗时为full-hit累计均值。
缺失测量显示`-`，丢记录或持久化失败时另加一行警告，完整JSONL保持不变。

实时 cache reuse / pure decode 输出和独立缓存分析命令见[服务统计说明](docs/serving_statistics.md)。

## fe0 精度基准与历史复用实验

用户最新candidate完整耗时约19分钟，8分钟目标尚未达到。本轮已实现q4/q1/C4共用的精确fast unpack候选（位平面布局和FP16 metadata批量转换），CANN编译与官方CPU-debug22/22通过；目标NPU精度/图/净收益仍须短probe。完整方案与边界见[fast unpack](docs/fast_unpack.md)。

2026-09-28：已从用户实际负载中定位到MTP后两轮q1的历史任务偏载，新增独立调度实验。后续不再要求重跑AISBench；下一轮仅用短probe：

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant candidate --probe-only
```

此模式完成原算子/图/速度门及新增fast unpack门后退出，不加载模型。q1真机已逐位通过，N128/S3耗时下降69.39%、N16384/S1下降85.10%；完整服务收益不外推。下一轮关注`PERF_FAST_UNPACK`。已完成的q4诊断默认不再重复，显式`--diagnose-q4`可重新采证，见[q4诊断口径](docs/q4_diagnostic.md)与[本次实际负载分析](docs/observation_20260928.md)。

当前以用户确认精度正确的`fe0e925`为基准。原`attention_cv.cpp`及store/rotate/merge等计算内核保持该版本字节一致；默认仍运行原算子。`codex/aisbench-stable`保持精确的fe0提交。新C4算子仅在显式候选模式中使用，冻结容差没有放宽，也未重新加入已回退的AR/位图或元数据向量化。

### 一键验证候选并启动，用户自行运行 AISBench

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant candidate
```

它安装/编译，先执行fe0数值门，再对新旧算子做相同输入逐位对拍、图回放及交替A/B测速；任何失败立即停止，绝不自动换成另一个服务。通过后才启动候选测试服务。模型质量与8分钟目标仍待用户完整评测，算子通过不代表这些目标完成。

### 一键观察 fe0 的实际 AISBench 负载

```bash
git pull --ff-only && bash scripts/install_observe_serve.sh --variant baseline
```

也可用`--variant native`启动不含OSCAR计算逻辑的原生对照。三种模式均从`configs/target.json`生成本次有效配置，不改原文件；同卡同端口的上一服务须先停止。看到`OBSERVE_READY`后，用自己的AISBench请求端口8989、模型名`qwen3.5`。脚本不发送测试推理请求，不生成用户数据集。

仅打印关键`PERF_HISTORY_REUSE_*`和`OBSERVE_*`行，完整数据保存在本次`logs/observe-*`。采证使用有界异步NPU Event，区分同rank、同step、同stream的attention并集与其余时间；原生扣原生attention，OSCAR扣接管的FULL路径。图回放保留整图时间，图内细项标缺失。事件采样仍有扰动，不能用稀疏样本直接反推整轮墙钟。详见[端到端方案与实验边界](docs/history_reuse_experiment.md)。

## 现有完整部署与 K4 探针入口

以下入口保留原fe0默认路径；本轮C4实验和外部负载采证使用上面的`install_observe_serve.sh`。

在 node93 的本项目目录执行这一条命令：

```bash
git pull --ff-only && bash scripts/install_probe_serve.sh
```

默认读取 `configs/target.json`：物理 NPU **0,1,2,3**、`ascend910b4`、TP=4、端口 **8989**，模型为 `/softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp`。这些值来自本次启动文档附录 A/F；全部子进程使用同一配置，不继承其他任务卡号。脚本使用当前 `python3`，也可通过 `OSCAR_PYTHON` 指定已有解释器；node93 无需创建 `.venv`、安装 Lima 或运行 `validate_vm.sh`。

默认流程：安装构建依赖/插件 → 编译算子 → 真 NPU 算子对拍及 CV/旋转探针 → 自动准备旋转文件 → TP4/MTP/长输入/图服务探针 → 回收本任务进程及 NPU 资源 → 正式服务并验证真实请求。**探针保留且失败即停止**；启动流程不执行环境清单、原生源码扫描或 readiness 前置审计。安装、编译、数值、服务或资源清理失败都会保留日志和退出码，不改走原生 FULL 或 CPU。每个阶段的输出、服务启动日志及 traceback 都实时显示在当前终端，同时写入 `logs/<本次运行>/`；失败时打印阶段名、退出码和日志路径，无需打开文件才能看到错误。该流程尚未在目标 NPU 全程执行。此次启动修订对应档案 #74–76/#94–98/#107/#117/#123–125；最新真机CV数值失败记录见 #126。

已跑通过完整探针、只想重新编译安装并直接启动时（不运行任何测试或probe）：

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate
```

它只执行安装构建依赖/插件 → 编译算子 → 自动准备旋转文件，全部成功后以 `tools.target_cli` 前台路径直接拉起正式服务（与 `scripts/serve_direct.sh` 同一启动入口）；任一相位失败即保留真实退出码并停止，不会拉起服务。该入口不执行算子/服务探针和配对性能门，不能充当验收证据；正式验收仍使用 `scripts/install_probe_serve.sh`。

`--variant candidate`生成本轮有效配置并启用C4历史复用、后续MTP q1调度和新fast unpack；新版本应先通过上面的真实NPU短probe。终端打印`SERVE_MODE variant=candidate C4=on Q1=on FAST_UNPACK=on`。它不启用独立q4 profile算子。`--variant baseline`使用fe0；省略该参数时遵循原配置，当前`configs/target.json`默认未启用这些实验路径。原配置文件不会被修改。

使用后四张物理卡 **4,5,6,7**、端口 **7878**，增加`--rear-cards`：

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate --rear-cards
```

设备与端口写入本轮有效配置，安装/编译/旋转准备和服务统一使用该配置。省略`--rear-cards`时，默认仍为0,1,2,3和8989；不修改`configs/target.json`。

不启动设备即可查看计划：

```bash
bash scripts/install_probe_serve.sh --plan
python3 -m tools.target_cli --print-command
```

需要单独调试某个阶段时：

```bash
python3 -m tools.deploy --only build-ops
python3 -m tools.deploy --only probe-ops
python3 -m tools.service_probe --config configs/target.json --output reports/service.json --log-dir logs/service
```

**最新真机结果：128、16K、32K、50K四个串行请求均已生成16个token，并开始混合并发探针（#130）。** 32K和50K仍很慢，完整并发/质量/性能尚未验收。本轮将历史INT2与当前BF16的逐token搬运改为有界分块DMA，保持计算公式、精度阈值与固定UB/GM预算；提速幅度待目标实测。日志会明确debug_sync是否启用，并区分客户端等待、host事件及设备同步检查点。ArgSort转AiCPU告警已由用户确认基线也有，本轮未改该原生路径。[最新原文](reports/target_serial_50k_progress.txt)。

当前运行的采证（只读本轮进程、日志、trace和所属PID的CANN日志，不启动模型、不接触设备、不发信号）：

```bash
python3 -m tools.inspect_run --run-dir logs/20260922T053137.509986Z
```

采证结果写到该目录的 `stall-inspection.json`。停止本轮后，可用显式调试入口重跑完整流程：

```bash
bash scripts/debug_service.sh
```

它保留目标参数、全部探针和图模式，对tokens≥1024的非捕图调用增加NPU流同步检查点，逐rank记录 `phase_begin`、`waiting_for_device`、`device_completed`。`waiting_for_prior_work` 表示还在等待此前原生工作。捕图期间不会插入同步；普通入口默认关闭这些检查点。同步调试会改变调度和耗时，不能当作性能验收数据。

以下仅用于本地开发，不是 node93 的部署步骤。已配置本项目 `.venv` 的开发机可运行 CPU 测试：

```bash
.venv/bin/python -m pytest -q
```

Mac 宿主机安装 Lima 且 `oscar` VM 已启动时，可运行：

```bash
bash scripts/validate_vm.sh
```

此命令在 Lima `oscar` VM 的独立 `/home/sunao2000.linux/gpt_new_oscar` 目录编译、链接，并运行同一份 AscendC kernel 的官方 CPU 调试器。首次配置可加 `--bootstrap`，仅安装该目录独立虚拟环境的依赖；不访问 VM 中旧项目代码。报告在 [reports/vm/validation.json](reports/vm/validation.json)，最新一轮共61个算子用例通过，另含 MTP/padding 元数据检查。

一键性能诊断已并入 `git pull --ff-only && bash scripts/install_probe_serve.sh`：它自动依次启动原生和 OSCAR 服务，对同一组 **synthetic** 的 20K/23K/27K/30K 四路并发、每路64输出 token 测量 TTFT/TPOT/E2E 与吞吐，确认两轮资源释放，再按冻结的速度比值决定是否进入正式服务。终端仅打印少量阶段/资源状态、故障与最多8行配对 `PERF_*` 摘要；完整输出仍在本轮 `logs/`。只需把这些摘要或失败行直接贴回。`bash scripts/probe_concurrency.sh` 是省去完整安装/功能门的单命令快路径：它先校验AscendC构建签名，源码漂移则自动重编并跑真NPU CV/旋转数值门，然后自动跑原生→OSCAR两轮，无需第二条 `--native` 命令。正式服务就绪后等待 `OBSERVER_READY`，再用自己的压测程序发送32并发长请求；被动报告只观测该流量，不生成数据集或请求。单批 synthetic 速度门不是全工况性能验收。详见[服务探针](docs/service_probe.md)。

一键配对中的原生阶段只用于明确的基线测量，OSCAR失败绝不会切换到原生服务。HTTP测量不伪造设备时间或MTP query长度；硬件、数值、显存、profiler证据齐全后才能做最终验收。[性能协议](benchmarks/README.md)与[分相位profiling](docs/profiling.md)给出数据格式和命令。

算子采用独立 `ascendc_library` + 同流 direct-launch 的原生已有工程方式；交付两个共享库和带签名manifest，不安装custom OPP vendor。这一实现方式的差异见[算子设计](docs/ascendc_design.md)。Python wheel本身不含NPU二进制，目标入口首次使用本机CANN编译。扩展保留相邻 `lib` 的运行搜索路径，loader 使用 manifest 中校验过的 kernel 绝对路径加载，不要求手工设置本项目的 `LD_LIBRARY_PATH`（档案 #125）。后续源码、工具链、参数签名及产物指纹一致时复用已有产物，跳过 CMake 配置和编译；有变化或产物损坏时重新构建。

默认旋转为论文明确支持的data-free Hadamard，在NPU生成、绑定模型/PR指纹，不能冒充样本校准。严格artifact加载、样本统计和旋转构造API另在 `rotations.py`；缺层不能静默identity，MTP draft采用档案#86的明确identity策略并告警。模型级质量容差仍须在目标实测前定义。

详细状态：[检查清单](docs/checklist.md)、[全局设计](docs/design.md)、[原生接缝](docs/native_integration.md)、[运行时](docs/runtime_implementation.md)、[参考语义](docs/semantics.md)、[算子清单](docs/operator_inventory.md)、[服务探针](docs/service_probe.md)。`references/` 只读且不入新工程Git；目标部署不依赖它，本地完整native源码契约测试需要这些已提供的参考树。


### Editable offload settings

### External-workload profiling (experimental)

```bash
bash scripts/profile_serve.sh --variant candidate --enable-prefix-caching \
  --kv-offload-host-gib 160 --kv-offload-cache-dir /home/kvcache_lxl --decode-steps 30
```

Run the existing benchmark in another terminal, using the printed service port.
Append `--rear-cards` for physical devices4–7/port7878. The launcher honors
`load_async` from `configs/target.json`; the budget flag does not enable async
loads. File caching uses an isolated child directory when enabled.

Wait for `[oscar-profile] READY`, then run the existing 250-request benchmark
in another terminal. The launcher waits for 250 terminal request records and
for requests/transfers to drain, disarms profiling, sends one isolated finalization
request, verifies all four worker acknowledgements, and shuts down its own service.
That finalization request is excluded from the cache/MTP report. Do not send other
traffic to this service during the test. Use `--expected-requests N` for another
workload size. Retries above N are included if already registered before drain.

After service cleanup and NPU memory release, offline analysis prints
`OSCAR_PROFILE_SUMMARY_BEGIN` through `OSCAR_PROFILE_SUMMARY_END`. Paste only
that block; large traces and `profile-report.json` remain on your machine.
The default report is limited to 80 lines / 16 KiB. For focused follow-up text:

```bash
python3 -m tools.profile_report /path/to/profile-run --section transfers --rank 0
python3 -m tools.profile_report /path/to/profile-run --section kernels --rank 0 --top 10
python3 -m tools.profile_report /path/to/profile-run --section stages --rank 0
python3 -m tools.profile_report /path/to/profile-run --section host --rank 0
python3 -m tools.profile_report /path/to/profile-run --section reuse
# Retry offline SDK export only after confirmed cleanup/resource release:
python3 -m tools.profile_report /path/to/profile-run --analyze
```

Collection uses scheduler-coordinated prefill/mixed, decode and load windows,
two warmup iterations and Level1/PipeUtilization. Decode targets 30 iterations
with at least 24 requests, capped at 120 recorded iterations. Incomplete windows,
missing ranks, exports, PMU data and ambiguous stage correlation remain explicit.
Target/draft stage attribution uses trace correlations, independently of kernel
families. Host transfer phases include file writes/fsync and may overlap; their
sums are not device time. File restore bytes of zero do not imply zero file-write
cost. Rank times are never summed into an end-to-end latency.

`--mode control` runs the same workload without a profiler for an optional
unprofiled comparison. Profiled benchmark duration includes profiling overhead
and must not be used as normal throughput. Timeout defaults: 900 seconds waiting
for traffic, 3600 seconds for workload, 120 seconds for drain/finalization;
change via `--idle-timeout`, `--workload-timeout`, `--drain-timeout`.
The launcher uses a private cache namespace/directory, preserving configured
`load_async`, MTP, native scheduling and file-tier enablement. Existing timer
scripts and production kernels are unchanged. This implementation has local
host regression coverage; real NPU capture and performance remain unverified.

### Offload configuration fields

Edit `oscar_kv_offload` in `configs/target.json`, then use the normal candidate
launch. `enabled` defaults to false; `load_async` defaults to false. Set both
true for background loading. Synchronous loading waits before model execution;
request admission still uses the existing all-rank receipt barrier. Scheduler
async mode, MTP and graph settings are independent and unchanged.

`host_pool_gib` is total TP4 RAM (default160GiB, positive multiple of4).
The launcher generates per-rank profile sizes without modifying source profiles.
Profile paths override environment variables; null uses the environment or the
bundled host_shm local profile. Relative profile paths are repository-relative.
The optional metadata profile and namespace may be null. `file_cache` contains
absolute directory, capacity_bytes and headroom_bytes (defaults /home/kvcache_lxl,
1TiB and256GiB); null disables files. Existing CLI budget/directory overrides
do not change load_async. Dry runs write nothing, and disabled offload performs
no profile or cache initialization. Settings are reported at startup.

Archive #177: dependency ordering and fatal load errors remain enforced. Host
regressions do not establish device stability or a performance advantage.

### Profiling LongBench v2 without offload

Use the same profiling entrypoint. APC remains controlled by the usual flag;
no DRAM/SSD offload is enabled in this scene. Run the two services separately:

```bash
bash scripts/profile_serve.sh --scene accuracy --variant candidate --enable-prefix-caching
# For a separate native baseline run (not historical --variant baseline):
bash scripts/profile_serve.sh --scene accuracy --native --enable-prefix-caching
```

After READY, run in another terminal:

```bash
ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug
```

When AISBench exits, use the run directory printed by the launcher:

```bash
bash scripts/profile_serve.sh --finish /path/to/profile-run
```

The finish command requests drain and four-rank finalization, not immediate
termination. Accuracy mode does not assume 250 requests; idle gaps do not end
the run. Its default workload timeout is four hours (override with
`--workload-timeout`). Both stages are captured, with 30 decode steps and a
minimum of one decode request. Actual reuse remains visible in the report;
APC enabled does not prove zero hits. Transfer reporting is not applicable.
Paste the same bounded summary block; traces remain local. Native baseline
uses observation hooks only. No real NPU validation is claimed by host tests.

### Recover an interrupted offline profile analysis

`profile_serve.sh` now defaults to `--report-mode quick`: automatic offline
export/report for rank 0 with trace attribution skipped. Capture still runs on
all ranks; raw data is retained. This reduces initial analysis work without
changing inference or the benchmark. The initial report is scoped evidence,
not a full-rank performance conclusion. Pass `--report-mode full` to the launcher
for automatic analysis of all ranks and traces instead. Either report mode works
with the offload and accuracy scenes; it is independent of `--mode control`.

Do not rerun the benchmark or collect profiles again. Reuse the existing run:

```bash
python3 -m tools.profile_report /path/to/profile-run --analyze --analysis-timeout 1800 --skip-trace
```

Complete CSV/trace exports are reused; incomplete exports are regenerated from
the retained raw data. The timeout applies separately to each capture, not to
all ranks combined. Progress identifies each capture and its local analysis log.
Do not run recovery concurrently with an older SDK parser still exporting this
run. New recovery processes use a run lock and terminate their owned process
group on timeout; raw files are never deleted by the recovery tool.

`--skip-trace` gives the CSV/kernel and host report without expensive trace stage
attribution (explicitly marked deferred). Later get full attribution for one rank:

```bash
python3 -m tools.profile_report /path/to/profile-run --rank 0 --section stages
```

Rank filtering now applies before parsing, so this does not analyze other ranks.
No service or model is started by these commands.

Compare existing baseline and OSCAR exports without collecting another profile:

```bash
python3 -m tools.profile_report /path/to/oscar-run \
  --compare-baseline /path/to/baseline-run --rank 0 --skip-trace --top 5
```

Both sides use the same rank (comparison defaults to rank 0). The bounded text
report includes kernel call counts, total/mean/p50/p95/max durations and captured
pipeline counters with units and sample coverage. Full details are saved in
`/path/to/oscar-run/profile-comparison.json`. Export raw captures separately with
`--analyze` if needed; comparison itself reuses exports. Omit `--skip-trace` for
slower exact trace attribution. Unmatched or ambiguous tasks remain unknown;
stage totals use the CSV task population and include unattributed communication.

Shape summaries expose missing/inconsistent older metadata; they do not prove
identical contexts. Early windows dominated by decode are not prefill benchmarks.
Host inclusive elapsed time includes blocking and submission, not just CPU work;
nested scope coverage can differ between native and OSCAR. Pipeline percentages
overlap and must not be added. Memory counters absent from the capture cannot be
recovered offline. These commands neither launch a service nor change serving
parameters or the launcher's default quick rank-zero analysis.
