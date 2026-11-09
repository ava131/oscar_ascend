# OSCAR Ascend 外部适配工程

固定优化交付入口：`git pull --ff-only && bash scripts/install_serve.sh --variant candidate`。每轮实现均须同步编译、候选配置和实际算子路由；直启与probe共用`tools/serving_variants.py`候选预设。该直启命令仍不运行测试/probe/AISBench，后四卡只需追加`--rear-cards`。

已实现 FULL 层 INT2 缓存、真正的 Cube/Vector attention、融合旋转/裁剪/写入、精确窗口、MTP 位置修正、固定图缓冲、外部插件及一键安装/探针/服务流程。GDN 使用原生状态和 reshape。新增代码不覆盖原生 vLLM/Ascend 源文件。

## LongBenchv2 常规手动评测（PC开启、4K、关闭thinking）

**CPU+NPU；任选一个容器启动一次服务。** 使用 `bash scripts/install_serve.sh --variant candidate --enable-prefix-caching`。用户在真机手动设置 AISBench 模型配置的 `max_out_len=4096`、`generation_kwargs.chat_template_kwargs.enable_thinking=False`，保留其余采样设置，并核对服务实际端口。

服务就绪后，在同一容器另一个终端手动执行 `ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug` 十次（顺序执行；CPU客户端调用NPU服务）。每轮全127题、原AISBench评分；不用数值诊断或managed wrapper。详细配置、保存证据和新baseline见[手动流程与4K基线](docs/longbench_non_thinking_20261105.md#current-manual-workflow-2026-11-06)。新baseline日志目前只有6轮，candidate回传10轮；不能据此宣称正式验收或原1024协议已修复。

## LongBenchv2 逐轮准确率与耗时汇总

**CPU-only；任选一个能读取 benchmark 日志的容器运行一次，不必两侧重复，无需 NPU 或 predictions 文件。** 在仓库目录运行（仅需 Python 3 标准库）：

```bash
bash scripts/analyze_longbench_results.sh logs/bf16_acc_baseline_pc_output4k_20261105.log
```

将参数替换为同一评测配置的原始 AISBench console log。脚本打印每轮全部 `accuracy*` 百分比分数、输出目录、执行开始/结束时间、warmup 和 testing 秒数，以及最高/最低 overall accuracy 的轮次与目录（并列全部列出）。对每项 accuracy 输出轮数、均值、中位数及去掉 overall accuracy 最高/最低各一轮后的均值。并列时移除最早最低轮和最晚最高轮；所有指标使用同一组保留轮次。少于三轮时去极值均值为 `N/A`，CSV 对应字段为空。

默认在日志旁生成两个 CSV，保留输入 basename 并使用不同后缀，例如 `example.log` → `example-rounds.csv`（逐轮分数、目录、时间）及 `example-analysis.csv`（每项指标的统计、最高/最低 accuracy、所有并列轮次和目录、移除轮次）。再次运行覆盖这两个派生文件；可用 `--output-dir` 指定其他目录。终端分数显示六位小数，CSV 保留日志原始浮点精度。

另输出去掉最低 10% 和最高 10% 轮次后的均值 `mean_acc_without_lowest_highest_10pct`：按 overall accuracy 排序，每端移除 `floor(轮数 / 10)` 轮，所有指标使用相同保留轮次，并列按日志顺序排序。例如 100 轮每端去掉 10 轮，19 轮每端去掉 1 轮；不足 10 轮不移除，结果等于普通均值。analysis CSV 同时记录每端移除数量 `trim_10pct_count_per_tail` 和被移除的轮次 `trimmed_10pct_out_rounds`。

终端还单独列出 bottom/top 10% 两组中每轮全部 accuracy 分数、轮次和输出目录，以及每组各项 accuracy 的均值。analysis CSV 对应保存 `bottom_10pct_mean_acc` / `top_10pct_mean_acc`、各指标的 `*_10pct_scores`、`*_10pct_rounds` 和 `*_10pct_output_dirs`；数组按 overall accuracy 升序一一对应。组内均值不等于去掉两组后的均值。不足 10 轮时两组为空，组均值为 `N/A`（CSV 空值），数组为 `[]`。

时间使用日志原有时区，不推断 UTC：`started_at` 是 `Current exp folder` 时间，`finished_at` 是 `write summary to` 时间，`round_elapsed_seconds` 为两者之差（不含进程最早启动开销）。`warmup_seconds` 为 `Start warmup` 到 `Warmup finished`；`testing_seconds` 为 `Debug mode, run with concurrency` 到 `Api infer task time elapsed`，不含前面的 warmup 和后面的评分阶段。CSV 还保存 warmup/testing 各自起止时间，以及 AISBench 原报 `api_infer_reported_seconds`；原报计时范围可能包含 warmup/其他开销，不能直接当作纯 testing 时间。缺失时间显示 `N/A`/CSV 空值，不猜测、不记零。

单次顺序扫描，按最多 256 KiB 分块读取长行，仅保留每轮小型元数据，内存随轮数而非日志体积增长，适用于超过 1 GB、100 轮以上日志。不加载预测正文或依赖 pandas。仅解析完整精度 `Task .../LongBenchv2: {...}` 分数，不重复计算后续文本/Markdown 四舍五入表格；缺分数的轮次警告并排除，重复目录、冲突分数、不同 model/指标集合及异常元数据直接报错。仅有汇总表的日志不支持。此工具复述原评分；不会重评分、确认服务/PT/配置身份或认定质量验收通过，请分别分析不同实验配置的日志。

终端按逐轮详情、最高/最低轮、汇总表、top/bottom 10% 和 CSV 路径分区显示；分数列对齐，时长使用 `HH:MM:SS.mmm`，长输出目录单独一行完整显示。交互终端自动启用彩色标题及最高/最低分高亮；重定向或管道输出默认无 ANSI 颜色。可追加 `--color always` 强制颜色，或 `--color never` 禁用；自动模式也遵循 `NO_COLOR` 和 `TERM=dumb`。颜色不影响 CSV 内容或原有统计口径。

Bash 入口内部调用 Python 3 标准库流式解析器，无需安装额外包；默认使用 `python3`，也可通过 `OSCAR_PYTHON` 指定解释器。从其他工作目录调用时，日志相对路径仍相对于当前目录解析。

## LongBenchv2 已保存预测问题分析

**CPU-only；任选一个能读取结果文件及对应 predictions 的容器运行一次，不必两侧重复。** 不启动 vLLM、不占用 NPU，可与已有 NPU benchmark 并行；分析已完成的结果。

从仓库目录执行以下一行（现有十轮 accuracy log 示例；最后一个参数替换为要分析的精度结果文件）：

```bash
git pull --ff-only && bash scripts/analyze_longbench_predictions.sh logs/sink1024_recent2048_bench_c87127409da59b0d0b6e70ed3609095353905600.log
```

支持 accuracy log、单轮 `summary` 文件或 `results/<model>/LongBenchv2.json`；按其中路径自动找到原始 predictions。输出逐轮统计、每轮平均数量/比例、总数及按响应加权比例，完整逐条证据保存在输入旁的 `*-prediction-issues.json`。统计长度触限、拒答候选、空响应、请求错误、未闭合思考标记、缺少明确答案格式等，**不统计答错、不按正确性过滤**。历史文件没有 finish reason 时标记未知，不能将缺答案或 token 数等于上限直接算作已证实截断。数据搬到共享目录后可追加 `--outputs-root /softwarePlatform/l00918739`，该目录下须有原 round 目录及 predictions；缺失轮次明确报告，不计为零。详情见[统计口径和参数](docs/longbench_prediction_issues.md)。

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
