# Flexible physical-page sink/recent windows

> 2026-10-29: [Current upper limits and prefix-cache compatibility conclusion](window_limits_prefix_compatibility_20261029.md). Defaults 1024/2048/MTP3 fit both documented APC layouts; runtime geometry determines the actual limits.

Branch: `codex/oscar-bf16-sink1024-recent2048`; repository:
`git@gitcode.com:xl_lu/new_oscar_ascend.git`. Defaults remain
`sink_tokens=1024`, `recent_tokens=2048`, MTP3. Archive #27/#34/#36,
#37–49 and #127–129 govern allocation, graph lifetime and physical ownership.
Native source, GDN specs, scheduling, launch argv, timers and frozen BF16
tolerances remain unchanged. The October 23 follow-up changes only the generated
v4 readers described below; frozen mother kernels remain unchanged.

The fixed command remains:

```bash
git pull --ff-only && bash scripts/install_serve.sh --variant candidate
```

## 原有布局：压缩历史和精确窗口分别放在哪里

下面以当前 TP4、每 rank 一个 KV head、K/V head dimension 均为 256、
MTP3 的布局说明。数值用于解释当前配置；实现从实际 runtime layout 推导，
不把这些示例值当作所有模型的固定常量。

原生缓存的一个共享 allocation 包含 N 个物理页。令每页 conv 状态大小为 C、
SSM 状态大小为 M、原生页大小为 P、padding 大小为 T=P−C−M。
实际排列是 **SoA：所有 conv 在前，所有 SSM 居中，所有 padding 在后**，
并非逐页交错排列的 `[conv, SSM, padding]`：

```text
原生 raw allocation，总字节数 N × P
┌────────────────────┬────────────────────┬────────────────────┐
│ conv[0] … conv[N−1] │ SSM[0] … SSM[N−1]   │ pad[0] … pad[N−1]   │
└────────────────────┴────────────────────┴────────────────────┘
0                    N×C                  N×(C+M)              N×P

物理页 p 的 conv：    p×C
物理页 p 的 SSM：     N×C + p×M
物理页 p 的旧快照：   N×(C+M) + p×T
```

原生 block pool 分配物理页 ID。GDN 使用其页的 conv/SSM 区；FULL attention
将 INT2 压缩历史 KV 放在其页的 SSM 区。共享 allocation 不代表共享活跃页：
FULL 与 GDN 必须持有不同的活跃物理页 ID，不能互相覆盖状态。

旧版精确窗口借用同一 allocation 尾部的 padding，每个物理页内依次存放：

```text
pad[p] = [BF16 K 的 R 行][BF16 V 的 R 行][int64 position tag 的 R 行][剩余空间]
R = sink_tokens + recent_tokens + speculative_tokens
```

这里的 K/V 是 v4 旋转域中的 BF16 精确值，不是 INT2 历史。position tag
用于判定槽位中的值是否属于所请求的位置，配合物理页所有权支持复用、prefix
命中/分叉和 MTP 回滚。快照按物理页分配，不是按请求另建一个全局 recent 环。

当前示例中 C=30,720、M=393,216、P=817,152 字节，因此每页可借用的
T=393,216 字节。这些量的定义见 [HybridPageLayout](../oscar_ascend/layout.py)，
快照布局见 [SnapshotLayout](../oscar_ascend/lifecycle.py)。

## 为什么旧布局放不下 sink=1024、recent=2048

**限制来自精确 BF16 快照的字节容量，而不是 INT2 历史的 token 容量。**
每行需要 `256×2 + 256×2 + 8 = 1,032` 字节；MTP3 还要保留 3 行：

| 配置（sink / recent / speculative） | 快照行数 R | K/V/tag 合计字节/页 | 是否装入 393,216 字节 padding |
| --- | ---: | ---: | --- |
| 旧小窗口 64 / 256 / 3 | 323 | 333,336 | 可以 |
| 新窗口 1024 / 2048 / 3 | 3,075 | 3,173,400 | 不可以 |

1024/2048 时，K 和 V 各占 1,574,400 字节，tags 占 24,600 字节。
旧实现只有 padding-backed 存储，容量校验会拒绝该配置；仅修改
`target.json` 的两个窗口值无法扩充底层空间。也不能越界写入相邻页、挪用
GDN 状态，或将精确窗口改成 INT2 来绕开检查。

另一个独立约束是物理页的 token 映射范围 B。v4 每 token 的压缩历史为
`64 字节 K codes + 64 字节 V codes + 16 字节 FP32 metadata = 144 字节`。
B 是 SSM 区能容纳、并按原生布局对齐后的 token 数：

```text
B = floor(M / (144 × alignment_tokens)) × alignment_tokens
APC off：alignment_tokens=128，B=2688
APC on： 本示例 alignment_tokens=768，B=2304
```

支持条件分别为 `sink ≤ B` 和 `recent + speculative ≤ B`。
1024 ≤ B 且 2048+3=2051 ≤ B，在上述两种布局中均成立。
**3075 是两个快照区域的总行数，不要求它小于 B**；sink 区和 recent 环分别
寻址。recent 读取可以跨相邻物理页，不能把此约束理解成请求不能跨页。
本次解除的是 padding 字节容量限制，没有解除上述物理页映射边界。

## 如何兼容：保留原生页，按同一物理页 ID 分配独立快照

实现将“快照的行数和映射”与“快照实际放在哪里”分开，在分配前确定存储模式：

1. 快照能装入满足对齐要求的原生 padding，继续使用原来的零拷贝视图；
   小窗口不新增快照 allocation，也不减少原有缓存容量。
2. 放不下时，原生 `N×P` allocation 保持原样，额外分配一个持久 NPU 字节
   buffer，再建立 BF16 K/V 与 int64 tag 视图。不是在 OOM 后切换方案；
   已选模式的分配失败会直接报错。

```text
原生 allocation： [所有 conv][所有 SSM / FULL 压缩 KV][所有原生 padding]
                   大小、偏移和物理页所有权保持不变

独立快照 buffer（2026-10-23 修订为连续分区）：
[K[0] … K[N−1]][V[0] … V[N−1]][tags[0] … tags[N−1]][尾部预留 8×N B]
K[p]：    separate_base + p×1,574,400
V[p]：    separate_base + N×1,574,400 + p×1,574,400
tags[p]： separate_base + N×3,148,800 + p×24,600
总分配 = N×Q，Q = align_up(3,173,400, 32) = 3,173,408 字节/页预算
```

初版 `c34c006` 将每页的 K/V/tags 交错放置，各组件都采用 Q 作为字节 stride。
这样初始化 int64 tags 时，相邻页的 tags 相距约 3.17 MB；2026-10-23 修订将
K、V、tags 各自排成连续分区，消除独立快照的非连续 tag fill。K/V 每页起点
仍满足 32 字节对齐，tag 保持 int64。Q 现在是每页的**预算成本**，实际
K/V/tag stride 分别由启动记录中的三个字段给出。总分配和 block 容量未变，
尾部预留不暴露为窗口行，奇数窗口仍可用。

每个实际 FULL 存储 owner 都按其全部物理页数分配快照；不能把 sink 当作
全模型只分配一次，也不能仅按当时活跃请求数估算这笔内存。

读写继续传递已有的 K/V/tag 指针和 stride，以相同物理页 ID 查找快照。
分配在 graph capture 前完成，视图持有底层 allocation 直到 cache 生命周期
结束，确保 replay 地址稳定。页回收、不可变 prefix 页、分叉后的私有尾页和
MTP acceptance 0–3 沿用原映射及 tag 协议。q1/q4/C4/C16 使用这些视图，
不需要更改算子；v4 单次 forward 固定窗口 cut、BF16 旋转域、FP32 partial/LSE
合并及最终一次逆旋转均保持原合同。

配置接口仍是 `sink_tokens` / `recent_tokens`：sink 为非负整数，recent 为正整数，
拒绝布尔值、非整数、地址溢出及不支持的几何；不要求窗口为 8 的倍数。
上限从实际 B 和 speculative 数量推导，并在启动记录中输出。

## 为什么还必须同时修改缓存预算

独立分配解决地址空间问题，但如果仍按原生页大小算 block 数，会先把预算用满，
随后再申请大块快照，可能 OOM。因此预算必须在最终确定 block 数之前计入：

```text
总缓存分配字节 = 实际原生 allocations 的字节和
               + 各实际 FULL 快照 owner 的（物理页数 × 独立快照 stride）
```

外部插件在原生 `get_kv_cache_configs` 接缝执行
[snapshot_budget.py](../oscar_ascend/integration/snapshot_budget.py)，先用原生
单 block 分配拓扑得到真实 owner 数和原生字节数。对于统一 block 数的布局：

```text
每 block 成本 = 原生各 allocation 的每 block 字节和
             + 各独立快照 owner 的 Q 之和
该 rank 可容纳 block 数 = floor(实测可用缓存预算 / 每 block 成本)
```

padding 模式的额外成本为 0；独立模式中，本示例每个 owner 的每页成本从
817,152 增至 `817,152 + 3,173,408 = 3,990,560` 字节，原生 padding 仍保留。
最终总成本按实际分配拓扑计算，不能用 FULL 层名称数量直接乘：别名共享存储
只收费一次，独立 MTP owner 也必须收费。

插件将可负担容量交回原生控制器，保留原生 admission 检查、跨 rank 取最小容量
和 tensor 缩减；超过任一 rank 实测预算的显式 block override 会被拒绝。
worker 分配前还校验窗口配置与控制器序列化 spec 一致。无需修改原生源码、
GDN spec、调度器或启动参数。

代价是大窗口会减少可分配物理 block 数，并增加精确 BF16 数据读取量。
存储兼容不等于速度或模型精度不退化；下面分别记录配置、分配和设备验收状态。

## Durable startup evidence

`logs/<run>/effective-target.json` proves selected configuration only. In the
same directory, `snapshot-storage-<pid>.jsonl` records:

1. `snapshot_budget`: measured memory, selected sizes/bounds/storage modes,
   affordable and reconciled physical-block counts, native/separate/total
   planned allocation bytes. `allocation_completed=false`.
2. `snapshot_allocation`: actual storage-owner sizes, bounds, snapshot bytes
   and strides per page, final block count and total cache allocation bytes.
   `snapshot_storage_layout` distinguishes `component_slabs` from native padding;
   `key_page_stride_bytes`, `value_page_stride_bytes`, `tag_page_stride_bytes`
   describe actual addresses. `snapshot_stride_bytes` retains the per-page
   budget cost for compatibility; it is not the component stride in slab mode.
   `allocation_completed=true`, `device_validation=false`.

These records also print immediately to the terminal. Total bytes refer to
native cache plus separate snapshots; already-profiled weights, rotations and
workspaces are outside this cache budget. Allocation success does not prove
kernel completion, graph replay, model quality or throughput.

## Local verification and device boundary

Local tests execute the pinned native grouping, allocation, rank reconciliation,
MTP and prefix-cache contracts. They cover padding boundaries, 1024/2048,
odd/zero/max windows, invalid input, allocation failure without fallback,
insufficient memory, overrides, aliases, page reuse, prefix forks, chunked
prefill, page-boundary reads and all four MTP acceptance lengths. q1/q4/C4/C16
host dispatch checks assert the actual separate K/V/tag objects reach the
unchanged v4 writer/readers. Frozen kernel hashes and BF16 reference checks
are retained. Results are in `reports/snapshot_windows_20261022.json`.

The compiler-only check used local CANN 9.3 and explicit `ascend910b4`.
The device kernel library compiled and linked. After `torch_npu` was installed,
local Torch/Torch-NPU 2.14 headers required C++20, while the target Torch 2.10
project uses C++17; the complete Python extension build failed at that host
binding boundary. The deterministic automatic clean retry was stopped.
The local standard-header search path was supplied through environment only;
no kernel/build-rule changes were made. This is not a target CANN 9.1 build
or a complete extension pass. No NPU execution, capture/replay, model-quality
or performance pass is claimed.

For the user's fixed-command device run, check each worker's allocation
record against the controller budget and verify 1024/2048/MTP3, `separate`,
consistent final block counts and bounded total bytes. Native capture must
complete and subsequent decode must replay successfully. Larger-window
correctness remains a separate acceptance item: cross-page/chunked-prefill
requests, MTP accepted lengths 0–3, and (when explicitly enabling the existing
APC option) shared prefix hits/forks/recycling must pass against the frozen v4
oracle. The direct entry runs no probes and cannot certify these checks by
itself. No AISBench rerun or performance experiment is requested.

Only the padding-capacity restriction is removed. Windows beyond one physical
page remain unsupported; larger windows reduce available cache capacity.
No quality or throughput improvement is assumed.

## Speed and accuracy non-regression status

The storage changes run during spec construction, budgeting and cache allocation.
They add no per-token Python work or kernel launches. The October 23 reader
change retains exact BF16 tiles instead of converting them back from FP32;
finite checks, frozen guard hashes, timers, v4 tolerances and launch argv remain
unchanged. CPU reference, dispatch and storage checks are
local safeguards, not end-to-end speed or model-accuracy measurements.
Larger exact windows read more BF16 data and reduce the physical-block budget;
therefore speed and model accuracy must remain **unverified**, not "no
regression", until the user's device acceptance evidence establishes them.


## 2026-10-23 回归反馈与修复边界

用户报告本分支最新版本一轮 benchmark 从窗口变更前约 13 分钟增至约 25 分钟，
且 vLLM 初始化变慢；现场日志暂不可得。用户明确要求继续默认 1024/2048。
这两轮同时改变了保护窗口工作量和存储容量，不能把总耗时差直接归因于 dtype。

同一示例 owner 的每物理 block 预算从 817,152 增至 3,990,560 字节；在相同
缓存预算和相同 owner 拓扑下，可容纳 block 数约为之前的 20.5%（不计取整）。
保护窗口的 nominal token 数由 320 增至 3072。它们能解释回归风险，但没有
现场 block、preemption、实际 batch 或设备时间证据，不能声称已解释全部 12 分钟。

本轮将独立快照改为连续 K/V/tag 分区，tags 初始化不再跨越每页约 3.17 MB
的稀疏跨度。总分配字节和最终 block 预算不变；这消除了非连续视图初始化，
尚不能据此声称已测得初始化提速。

同时修改生成的 v4 q1/q4/C4/C16 reader：精确窗口和 current 已是 BF16，
保留原始 BF16 tile，仍转 FP32 做原有有限性检查，但不再逐 tile 将其转换回
BF16 后发布。INT2 history 的重建和舍入不变；所有 tag/错误顺序、tail 置零、
跨 DMA 所有权 fence、FP32 softmax/LSE/merge 和最终一次逆旋转保持。
冻结母源与 status guard 不改，1024/2048、MTP3、timer、argv 和数值容差不改。

10月23日遗留工作区还包含未完成的 head-major 布局迁移。10月24日接续审查
发现它把 head stride 当作 page stride、未同步冻结的 aligned reader/writer，
且 window DMA 仍带旧行间距。该部分已撤回，原始补丁保存在本地
`/tmp/oscar_window_inherited.patch`；K/V 继续使用 `[page,row,head,D]`，
`window_stride` 仍是实际 page stride，padding 与 separate 都保持旧 ABI。
独立的 K/V/tag 连续分区与 BF16 保留优化继续保留。

对目标 Qwen TP4 的本地单 KV head，原布局的相邻精确行本来就连续。
v4 q1/q4/C4/C16 将每个 tag 验证通过的连续 run 合为一次 DMA burst；
多 head 仍使用原来的交错 DMA，不读取无效 tag 行。BF16 tile 负责所有
tail/error 零值，FP32 scratch 仅对随即执行有限性检查的 live rows 写入，
因此去掉每 tile 冗余的 FP32 全零初始化。原有限性归约和错误覆盖顺序不变。
目标是减少精确窗口搬运/转换开销，不代表已测得端到端加速。

自定义 writer/reader 通过 `PrivateUse1`
注册后直接调用 AscendC launch；dtype 不符由 binding 报错，不存在这些内核
静默改跑 AI CPU 的分支。BF16 Q/K/V 和旋转矩阵、FP32 partial/LSE、int64 tags
各有用途，不能把所有张量改为 BF16，也不能随意缩窄 tags。CPU 离线 FP64
校准是已声明流程，和设备 AI CPU fallback 不同。

当前仍未证明初始化时间恢复，亦未证明 benchmark 已回到 13 分钟或模型质量
无回退；设备任务的 AI CPU 归属需要已有日志或设备 trace，不能由 dtype 名字推定。

10月23日本地 CANN 9.3 CPU helper 穷举 65,280 个有限 BF16 位型（含正负零和 subnormal），
原 BF16→FP32→BF16 链与直接保留的位型全部一致。该轮遗留 CPU 数值矩阵
的 C16 mode0 在180秒期限超时，不能称完整矩阵通过；原失败保留在
`reports/window_regression_20261023/cpu_v2/summary.json`。
10月24日接续验证与实际源码绑定见
[接续报告](../reports/window_optimization_20261024/README.md)。
这些检查不代替目标 CANN 9.1 真机分配、图捕获/回放、速度或模型准确率验收。

## 2026-10-23 追加：跨机 PT 矩阵摘要与冻结参考

用户在两台同配置真机（sink64/recent256、BF16、candidate）复测发现精度差；
逐项证据显示 effective-target、KV 容量（795 blocks / 1,894,586 tokens）、
padding 存储与记录的模型指纹一致；已确认的一项数值分歧是
PT 矩阵：node93 `9aaebb27…`，参考机 `fcacf588…`（Rk/Rv/k_mean 字节级
sha256，见 `oscar_ascend/rotations.py:rotation_matrix_digest`）。文件级
sha 因含机器本地 capture manifest 不用于比较。摘要不同不能单独证明精度差
由 PT 导致，也不能判断差异来自采样、重拟合、CPU 求解器还是运行库版本。
尚未取得两台机器的 capture/refit provenance，不能断言它们走了不同路径。
重拟合只接受同一模型指纹，不能从旧的其他指纹目录推断当前 PT 来源。

2026-10-24 本地 llm_deploy CPU 检查：相同 D256/512 行 BF16 合成样本，
单线程重复拟合逐位一致；只改为四线程时 Rk 有 2 个 FP32 元素变化，
max_abs=2.2737367544323206e-13，Rv/k_mean 不变，所有 BF16 常量仍一致。
此为本地反例，说明完整 FP32 digest 不同不一定改变 BF16 输入；不是两台
真机的根因结论。`tools.rotation_digest --provenance` 分别输出 Rk/Rv/k_mean
的 FP32 与 BF16 摘要、实际 prompt token hash 和已记录的采样/重拟合信息。

按用户决策（2026-10-23）：仓库不携带 PT 数据，只冻结参考摘要
[configs/rotation_reference.json](../configs/rotation_reference.json)
（schema 1，绑定模型指纹、recipe3 校准身份和 canonical `matrix_sha256`，
其身份摘要可复现两台机器共同的缓存目录 `626c88fcd0ea10c9564c`）。
`prepare-rotations` 在复用与生成/导入两条路径上比对并打印
`rotation_matrix_reference`（`matches`/`mismatch`）；mismatch 仅告警不阻断
服务，告警附 expected/actual 摘要与 `--import-k/--import-v` 修复指引。
`tools/rotation_digest.py` 对现有产物输出同一状态。每台机器仍自动生成并
复用本地 PT；本机制只保证分歧可见，不改变任何数值路径或服务门。

跨机收集入口：`python3 tools/collect_accuracy_evidence.py --output /tmp/oscar-accuracy`。
该脚本没有项目模块依赖，可单独复制到旧 checkout，从被检查仓库根目录运行；
默认检查本次 a7b5/626c PT，也可用 `--artifact` 指定。`--run-dir` 可选，必须
指定真实历史 run 目录，不自动猜测 latest。输出 summary.txt、evidence.json、
diagnostic.log；终端限制 48 行/16 KiB，详细逐层/逐头摘要只落盘。
检查当前磁盘产物的有限性、K/V pair 一致性与 publication manifest 哈希，
记录 FP32/BF16 分量摘要、采样 provenance 与环境；不连接 NPU、不重校准、
不启动服务或 benchmark，默认不读取大型 retained samples（只记录是否存在）。
追加 `--samples` 时逐 rank 读取并核对原 capture manifest 的文件哈希、rank/
prompt/model 身份及层覆盖；输出与路径无关的 q_gram/K/V 张量摘要，并在 CPU
单线程重算 FP64 K 均值，与 PT 中各全局 KV head 的 FP32/BF16 k_mean 比较。
不重跑 eigensolver、不改 PT；此模式会读取原采样文件，需要相应 CPU RAM/IO。
摘要同时显示 tracked dirty 文件名（最多12项），避免用 commit ID 代替工作树证据。
 PASS 仅表示产物检查通过，不证明历史进程加载的字节或模型质量通过。

两台真机 `--samples` 证据（2026-10-24）：prompt 渲染 hash、token 数、recipe、
包版本一致；双方均为全新采样（非 refit/import）；认证后的 q_gram/K/V 采样
张量摘要不同，且各自 PT 的 k_mean 与本机 K 采样重放完全一致（含 BF16）。
即分歧在拟合之前、native 模型前向/采样阶段已经存在。evidence.json 过大
不宜整份传输，用 `tools/compare_accuracy_evidence.py`（同样独立无项目依赖）：
`--digest EVIDENCE` 输出约 35 行紧凑指纹；两份 JSON 同机时直接
`mine.json theirs.json` 输出首个分歧（rank/layer/component、k_mean head、
环境与模型描述差异）；`--npu-env` 补采 CANN/driver 版本（pip 包一致不证明
CANN 一致）。终端均限 48 行/16 KiB，不重跑模型、不改产物。

2026-10-24 Option A diff 结果：首个采样分歧在 rank0/L3（第一个 FULL 层）
的 k。旧比较器把三种分量的差异总数192重复写到了每种分量行；现修正为
逐分量计数，并按 layer 优先而非 rank 优先寻找首个差异。CANN 9.1.0/innerversion、npu-smi 25.5.1、
910B4、包版本与模型描述哈希均一致，无环境差异报告。分歧在拟合之前、
模型前向内已存在，但哈希不区分 ULP 级噪声与真实数据差异。追加 `--stats`：
首个 FULL 层逐 rank 的 k/v mean/std/min/max、前后各 1000 token 均值、
首 token 指定坐标值与 q_gram 对角均值，
以及模型指纹未覆盖的权重分片内容哈希（`--shards`，默认前 2 片）。
compare 工具输出 `stats_max_rel` 与 `weight_shard_differs`。统计摘要差异不是
逐元素误差或 ULP 上界；近零均值的相对差异可能很大，统计量相等也不能保证
张量接近，因此删除了先前无依据的 1e-4/1e-2 分类阈值。只比较前两片权重
不能证明全模型权重一致；分片摘要描述当前文件，不证明历史加载内容。
仍只读、不重跑模型、不改产物。

后续内容身份检查：`--stats --shards all --native-code` 会完整哈希当前模型
index 引用的权重分片，并定位已安装 vllm/vllm_ascend/torch_npu 包目录，
比较其中 Python 和共享库文件内容（含 editable install，跳过 bytecode）。
不导入这些原生包，不连接 NPU；缺失的索引分片必须报错，不静默漏检。
全分片哈希会顺序读取整个 checkpoint，需等待磁盘 IO，终端仍只输出聚合摘要。
包版本号相同不等于代码内容相同；本检查也不能证明历史采样时已加载的字节，
且不覆盖系统 CANN/driver 动态库。它提供下一步定位证据而非根因/质量验收。
