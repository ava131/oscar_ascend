# Flexible physical-page sink/recent windows

Branch: `codex/oscar-bf16-sink1024-recent2048`; repository:
`git@gitcode.com:xl_lu/new_oscar_ascend.git`. Defaults remain
`sink_tokens=1024`, `recent_tokens=2048`, MTP3. Archive #27/#34/#36,
#37–49 and #127–129 govern allocation, graph lifetime and physical ownership.
No native source, GDN spec, scheduling, launch argv, timer, C++ kernel or
frozen BF16 tolerance changes are involved.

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

独立快照 buffer： [snapshot[0]][snapshot[1]] … [snapshot[N−1]]
物理页 p 的快照：  separate_base + p×Q
snapshot[p]：     [K：1,574,400 B][V：1,574,400 B][tags：24,600 B][补齐：8 B]
Q = align_up(3,173,400, 32) = 3,173,408 字节/页
```

32 字节对齐只补齐存储 stride，不修改 sink/recent 行数，奇数窗口仍可用。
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

The new code runs during spec construction, budgeting and cache allocation.
It adds no per-token Python work, synchronization, kernel launches or alternate
numerical path. Kernel sources, frozen guard hashes, timers, v4 tolerances and
launch argv are unchanged. CPU reference, dispatch and storage checks are
local safeguards, not end-to-end speed or model-accuracy measurements.
Larger exact windows read more BF16 data and reduce the physical-block budget;
therefore speed and model accuracy must remain **unverified**, not "no
regression", until the user's device acceptance evidence establishes them.
