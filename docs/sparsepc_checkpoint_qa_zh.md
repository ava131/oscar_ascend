# SparsePC 参考插件在 Qwen3.8-27B 上如何保存和复用检查点

**把参考插件的固定间隔设为 768，不能保证与原生 vLLM-Ascend 同速。** 本文按题给的原生页长 768 token 分析。对于同一个驻留的 attention 前缀，固定间隔 256 和 768 甚至可以报告完全相同的命中长度。决定有效节省量的是下一轮请求到来时，还能在哪个位置同时取得正确的 attention K/V 和全部 GDN 状态。参考插件在确认这些条件之前就能让 scheduler 跳过 token。

本文核对独立参考插件 `vllm-ascend-sparsepc-plugin` 的提交 `a3df501`。在 `vllm serve` 的实际路径上，插件为 GDN 的 conv 和 SSM 状态选择候选位置并尝试复制，FULL attention 的 K/V 始终由原生块池管理。以下比较使用同版本、启用原生前缀缓存的 vLLM-Ascend 作为基线。[参考插件 README](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/README.md) · [GDN 捕获与恢复](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/runner.py#L82)

题给服务使用 Qwen3.8-27B、4 张 32 GB Ascend 910B4、TP4、数据并行度 1、PD 融合、BF16、异步调度和 `FULL_DECODE_ONLY`。每步调度预算 4,096，最大序列数 128，最大上下文 262,144，显存利用率 0.9，未启用 MTP。下文的 DP 指检查点放置的动态规划。主机反例用于验证源码行为，容量数字按列明的模型形状估算。实际形状和页长以服务所用模型目录的 `text_config`、缓存 dtype 和启动日志为准。本次分析没有取得这批请求在原生服务和独立插件上的配对测速或逐请求恢复记录。

## 1. 旧检查点怎么释放？其他请求能用其 HBM 存 KV 吗？FIFO 多大？

| 存储位置 | 释放方式 | 原请求仍在运行时，其他请求能否用这块 HBM 存新 KV |
|---|---|---|
| vLLM 原生块池 | 在 `align` 模式下，请求继续推进后，原生管理器可以解除旧 GDN 页的引用。最后一个引用释放，页进入空闲队列 | **可以**，前提是页已无引用 |
| SparsePC 服务端的 worker 字典 | 字典持有独立设备张量。请求完成不会删除条目，显存紧张也不会触发淘汰。相同前缀键被覆盖或 worker 销毁后，旧张量才可能随最后一个引用释放 | **不能**。匹配前缀的请求可以读取检查点来恢复状态，其他请求不能把仍被持有的张量分配成自己的新 KV 页 |
| 仓库中的独立 FIFO 容器 | 超过总预算时，按插入顺序淘汰最老的整个前缀及其所有检查点。若单个新前缀自身超限，则先删除其中 token 位置最小的检查点 | 这条 `vllm serve` 路径的 worker 没有使用该容器 |

`VLLM_ASCEND_SPARSE_PREFIX_CACHE_BUDGET_GB` 默认是 `1.0`。代码换算为**每个 FIFO 实例 1 GiB，即 1,073,741,824 字节**，只计算 conv 和 SSM 张量载荷。**实际服务字典没有这 1 GiB 上限。** `--gpu-memory-utilization 0.9` 也不会触发字典的 FIFO 淘汰。即使某个独立张量最终释放，已建立的原生块池也不会自动增加 KV 页数。[原生页回收](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/single_type_kv_cache_manager.py#L1031) · [worker 字典](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L385) · [FIFO 预算换算](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/coordinator.py#L187) · [FIFO 淘汰](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/store.py#L32)

## 2. 是否有两套检查点策略？同一个位置会有两份状态吗？

**有两套位置规则，GDN 状态由原生模型计算一次。** 原生规则决定实际在哪些位置生成状态，SparsePC 规则决定它希望保存和复用哪些位置。

原生 GDN 每处理完一次调度给该请求的 prefill chunk，就写出该 chunk 的最终状态。768 是原生跨请求复用的对齐粒度。假设一个 forward 一次处理前 3,840 个 token，它会写出 3,840 处的状态。虽然这一步覆盖了五个 768-token attention 块，却不会同时留下 768、1,536、2,304、3,072 处的四份独立 GDN 状态。[原生切分](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/sched/scheduler.py#L319) · [GDN 最终状态写回（本地参考树 gdn.py 第 444 行）](https://github.com/vllm-project/vllm-ascend/pull/12607/files)

SparsePC 的 `fixed_interval` 默认列出 `256、512、768……`，DP 在预热后改用求出的候选集合。两者沿用同一 worker 捕获路径。插件没有要求 scheduler 在每个候选位置结束 forward，也没有让 GDN 算子导出中间状态。worker 只有通过自己的完成条件才按候选位置去原生块表取数据，这个条件可能连最后一个 prefill 步都漏掉（见文末审查）。**如果正确的原生状态存在且复制成功，同一位置就会同时有原生页和 SparsePC 副本。** [固定间隔规则](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/strategies.py#L48) · [两种策略共用的位置入口](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/coordinator.py#L56) · [worker 捕获](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L480)

本版本还有一个可直接核对的索引错误。token 768 对应原生 GDN 块表第 `768 // 768 - 1 = 0` 列，插件却按默认粒度 16 去读第 `768 // 16 - 1 = 47` 列。它还用第一个 GDN 组的物理块号访问所有 GDN 层。因此，看到字典里有位置 `768` 的条目，仍不足以证明其中保存的是正确状态。[插件取块和索引](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L430) · [原生 GDN 块表](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/worker/model_runner_v1.py#L4762)

## 3. 4,096 的调度预算还有效吗？两份状态共存是否浪费显存？

**预算仍有效。** `--max-num-batched-tokens 4096` 限制每轮所有请求合计新调度的 token 数。用仓库里的原生切分函数在 CPU 上检查，单个冷请求输入 5,000 个 token、没有竞争请求时，三轮分别计算 `3840 + 768 + 392`。GDN 状态写在 **3,840、4,608、5,000**。其中 3,840 和 4,608 分别位于第 5 和第 6 个 attention 块末尾，具备原生对齐条件。SparsePC 在默认固定间隔 256 下对同一输入列出 19 个候选位置，从 256 到 4,864。调整调度预算可以改变真实 chunk 的终点，而固定间隔候选列表可以保持相同。[调度预算](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/sched/scheduler.py#L871) · [原生切分](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/sched/scheduler.py#L293)

显存是否重复，要看保存的是哪一份状态。请求继续运行需要**当前可写状态**，以后从旧位置恢复需要**稳定的历史状态**，这两份可以都有必要。如果同一个历史位置已有完整、可安全持有的原生页，插件又克隆相同内容并长期保留，两份历史载荷就会重复占用 HBM。如果目标是让 SparsePC 接管历史检查点策略，应由它统一决定哪些历史位置可保留、可命中、可淘汰，原生 GDN 继续维护当前运行状态。当前实现没有统一这两处的所有权。[捕获与恢复的张量复制](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/runner.py#L94)

## 4. “6 个 attention 块”具体是什么？SparsePC 怎样跳过更多 prefill？

这里的 **6 个 attention 块**，指前一个请求留下的六块完整 attention K/V。**每块覆盖连续 768 个 token，六块共覆盖 4,608 个 token。** “六块”是沿同一个请求的输入序列计数，与模型层数、TP 卡数无关。以下按第 1 个 token 开始编号。[原生块大小计算](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_config.py#L94)

| Attention 块 | 覆盖的 token |
|---|---|
| 第 1 块 | 1–768 |
| 第 2 块 | 769–1,536 |
| 第 3 块 | 1,537–2,304 |
| 第 4 块 | 2,305–3,072 |
| 第 5 块 | 3,073–3,840 |
| 第 6 块 | 3,841–4,608 |

假设请求 B 有 **5,000 个输入 token**，其前 4,608 个与请求 A 完全相同，而且上述六个块仍然驻留。此时 attention 查询能命中 4,608。**命中第 6 块证明第 3,841–4,608 个 token 的 K/V 可以复用。要从第 4,609 个 token 继续运行整个模型，还需要处理完第 4,608 个 token 后的 GDN 状态。** 单凭 prompt 长度 5,000，不能推断能命中六块，也不能推断 GDN 状态仍在。[原生 attention 块查询](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/single_type_kv_cache_manager.py#L547) · [原生 GDN 查询](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_manager.py#L41)

| 同样命中六个 attention 块时 | 返回给调度器的已计算长度 | 请求 B 还要执行的 prefill |
|---|---:|---|
| 原生 GDN 可恢复到 4,608 | 4,608 | **392**，处理第 4,609–5,000 个 token |
| 原生 GDN 最远只能恢复到 3,840 | 3,840 | **1,160**，重算第 6 块的 768 个 token，再处理最后 392 个 |
| 原生 GDN 没有匹配状态 | 0 | **5,000** |
| 当前 SparsePC 根据六块 attention 命中选出 4,608 | 4,608 | **392**，调度时尚未确认 worker 恢复成功 |

scheduler 对这个新请求按 `输入长度 − 返回的命中长度` 计算剩余 prefill，分轮放进预算。如果返回 4,608，worker 就从第 4,609 个 token 开始取输入。六个 FULL 页都交付时，后缀 attention 仍可读取其历史 K/V。**只有 4,608 处的 GDN 也恢复正确**，相对上表第二种原生结果才真正省 768 个 token，相对第三种省 4,608 个，相对第一种省 0 个。[调度器的减法](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/sched/scheduler.py#L684) · [worker 的输入位置](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/worker/model_runner_v1.py#L912)

CPU 检查中，真实的插件查询函数在给定六个匹配 attention 块时，返回了 **4,608 个命中 token 和空的 GDN 块列表**。如果原生页已回收，而四个 TP worker 都正确恢复了 4,608 处的 SparsePC 副本，这是有效节省。如果副本缺失，worker 也会继续执行，scheduler 不会收到补算请求。两种情况都可能表现为首 token 更快，仅凭耗时或命中率无法判断是哪一种。[插件命中分支](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L292) · [worker 查找失败处理](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L463)

## 5. 额外检查点具体存在哪里？怎样写入和恢复？

**索引在每个 TP worker 的 CPU 内存里，状态数据在该 worker 所在 NPU 的 HBM 里。** TP4 有四个独立 worker，各保存本 rank 的状态分片。额外检查点没有一个预先划好的连续显存区，每个 `.clone()` 由设备张量分配器单独提供存储。[worker 字典定义](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L385) · [设备端克隆](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/runner.py#L94)

| 单个 TP rank 的存储位置 | 布局或内容 |
|---|---|
| 原生共享 HBM 缓冲区的 attention 视图 | `[padding 区][各物理块的 K][各物理块的 V]` |
| 原生共享 HBM 缓冲区的 GDN 视图 | `[各物理块的 conv][各物理块的 SSM][padding 区]` |
| worker 的 CPU 字典 `_sparse_state_buffer` | 键是 `tuple(prompt_token_ids[:C])`，值是含位置和逐层设备张量引用的 `RecurrentCheckpoint` |
| 原生块池外的 NPU HBM | 每个成功保存的位置、每个 GDN 层各有一个独立 conv 张量和一个独立 SSM 张量 |

以 `C = 4608` 为例，**写入时**，worker 尝试从各层原生 GDN 缓存定位该位置的 conv 和 SSM 切片，分别执行 `.clone()`，再把引用存到由前 4,608 个 token IDs 构成的键下。**恢复时**，新请求用相同前缀查字典，尝试通过 `.copy_()` 写入块表指向的原生页。是否为新请求、该层组的正确目的页还受前述寻址问题影响。第 4 问中的六个 attention 块仍留在原生 KV 池，SparsePC 不复制这六块 K/V。[原生布局](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/worker/model_runner_v1.py#L4699) · [捕获与建键](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L502) · [写回原生块](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/runner.py#L108)

以 48 个 GDN 层、全模型 16 个线性注意力 K 头和 48 个 V 头、两者头维度均为 128、conv 核宽 4 为例。TP4、BF16、无 MTP 时，每层每卡的 conv 状态有 3 行，每行 `(2 × 16 + 48) × 128 / 4 = 2560` 个元素，共 15,360 B。SSM 状态占 `(48 / 4) × 128 × 128 × 2 = 393216 B`。**在这些形状下，每成功保存一个完整位置，每卡载荷约 18.70 MiB，四卡共约 74.81 MiB**，另有分配器与 CPU 字典开销。实际占用要按成功复制的位置数统计。[原生 Qwen 读取模型配置](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/model_executor/models/qwen3_5.py#L689) · [原生 GDN 状态形状](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/model_executor/layers/mamba/mamba_utils.py#L213)

## 6. SparsePC 会选择原生 GDN 生成的 checkpoint 吗？两个 selector 怎么协调？

**保存时，SparsePC 会尝试复制原生 GDN 生成的状态。新请求查命中时，开启的 SparsePC selector 不会查询原生池里当前有哪些可用 GDN checkpoint，也不会在它们和自己的副本之间择优。**

1. **原生 attention 先给出上限 `P`。** 第 4 问中六个块都命中，因此 `P = 6 × 768 = 4608`。这一步检查索引中的 FULL 页。例中生产请求已经完成；同一异步调度步刚登记的页还需满足数据就绪条件。[原生分组顺序](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L197)
2. **SparsePC 根据位置公式选 `C`。** 固定间隔模式取不超过 `P` 的最后一个候选位置。4,608 是 256 的倍数，于是 `C = 4608`。协调器将各 GDN 组的返回块列表设为空，执行 `continue`，跳过原生 GDN 的驻留查询。即使 `C = 0`，也不再调用原生 selector。只有关闭 SparsePC 时，查询才进入原生 GDN manager。[选择函数](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L99) · [跳过原生查询的分支](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L292)
3. **各 worker 随后只查自己字典里的 `C`。** 如果 4,608 的键缺失，worker 不会退到较早的 3,840，也不会改查原生块池。即使原生池恰好保留了正确的 4,608 状态，这条分支也没有把该原生块交给新请求。协调器在允许跳过 prefill 之前，没有取得四个 rank 的状态就绪确认。[worker 恢复逻辑](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L445)

例如，**attention 有六块，原生池和 SparsePC 字典都只有 3,840 的正确状态**。原生 selector 会选 3,840，重算第 6 块；开启的 SparsePC selector 仍然选择 4,608。worker 查不到 4,608 时，不会使用任何一处已有的 3,840 状态。**SparsePC 的数据来源是原生 GDN，但它在命中时选择的是一个候选位置。当前实现没有验证该位置确实可恢复，也没有在缺失时回退到真实可用的原生或 SparsePC 检查点。** [原生 GDN 反向查找](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_manager.py#L41) · [插件查找副本](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L463)

## 7. 固定间隔设为 768，会与原生 Qwen3.8-27B 同速吗？

**不能由间隔相同推出同速。** 这里有三个不同的量。

| 量 | 在题给配置下的含义 |
|---|---|
| 原生物理页长 768 | 以每 rank 一个 KV 头、头维度 256、BF16 为例，每个 FULL 层一个 token 的 K 占 `1 个 KV 头 × 256 × 2 B = 512 B`。Ascend 使一个 K 页对齐 393,216 B 的 SSM 切片，得到 `393216 / 512 = 768`。原生 `align` 可以交付在同一边界上同时可用的 FULL 页和 GDN 状态。 |
| SparsePC 的 `CHECKPOINT_INTERVAL=768` | 候选是 768 的正整数倍。不会强制每 768 个 token 做一次 forward，或让旧状态一直驻留。 |
| SparsePC 的 `KERNEL_BLOCK_SIZE=16`（默认） | 插件用它向下取整候选，worker 又用它算 GDN 块表列。只改 interval 仍会出现 `768 // 16 - 1 = 47` 的错列。两项都改为 768，也仍需解决状态来源、分组、恢复顺序和生命周期问题。 |

设 `P` 为原生 FULL 组实际命中的完整前缀长度，`C_native` 为原生 FULL 与 GDN 都可交付的最深位置。对本例完整页，`P = n × 768`。因为 768 同时是 256 和 16 的倍数，固定间隔 **256 和 768 都选出 `C_fixed=P`**。第 4 问中二者都报 4,608。原生也能到 4,608 时，三者都只需调度最后 392 个 token。原生只到 3,840 而插件在四卡都正确恢复到 4,608 时，固定策略才多省 768 个。若恢复缺失却报告 4,608，则少算了模型所需的前缀，这笔时间不能计为有效复用。[原生页长推导](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_config.py#L94) · [原生 GDN 查询](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_manager.py#L41) · [插件返回长度](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L292)

以单条冷输入 32,768 为例，无竞争、每步给足 4,096、无 MTP 时，原生先做八步 3,840 到 30,720，再做 1,536 到 32,256，最后做 512 到 32,768。原生因此有机会留下靠近 prompt 末尾的对齐状态。固定 256 则为同一输入列出 128 个候选，固定 768 列出 42 个。即使最后的读位置相同，候选枚举、成功 clone 的字节、字典查询、块回收与队列等待仍可能不同。是否实际同速需要相同质量、相同输入输出工作量下的配对耗时及其波动。[原生切分](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/sched/scheduler.py#L293) · [候选枚举](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/strategies.py#L48)

## 8. 在这批 32K 多轮请求上，DP 和固定间隔可能从哪里提速？怎样验证或让两侧接近？

**先判断上一轮的结尾能否用上。** 约 250 条数据按多轮、多步继续同一会话，中间穿插 22–28 个其他会话，没有从旧会话中段另开分支。优先看连续两轮序列化后的 token IDs 在上轮结尾附近共享多少，以及间隔过后还剩多少 FULL 页和 GDN 状态。不同会话也可能命中共同的系统提示。应以实际模板、工具消息和上轮回答计算最长公共前缀（LCP）。原生查询还给当前请求保留至少最后一个 token 计算 logits。[原生查询上限](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_manager.py#L213)

参考插件只从**上轮输入 prompt** 建键，未给该轮生成的 512 个输出 token 逐个发布状态。例如上轮输入恰为 32,768，固定 768 能为该 prompt 列出的最后一个候选是 32,256。若上轮回复也进入下轮输入，使真实公共前缀越过 33,024，原生在该处有已提交页时可以利用它。上轮 prompt 的捕获循环本身却无法产生 33,024 的快照。反过来，若较深的原生 GDN 页先周转而 FULL 页尚在，独立保留下来的正确状态就可能帮到下一轮。若 FULL 页已回收，两种策略都无法仅凭 GDN 副本越过缺失的 attention 前缀。[插件写入范围](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L492) · [原生状态页回收](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/single_type_kv_cache_manager.py#L1029)

**容量要按每卡计算。** 若部署模型有 16 个 FULL 层、每卡一个 KV 头、头维度 256，仅计 BF16 K/V 时，每 rank 每 token 占 `16 × 2（K、V）× 1 头 × 256 × 2 B = 16 KiB`，每条 32,768-token 前缀约 512 MiB。如果中间 22–28 条请求各触碰一份互不共享的完整前缀，每卡对应约 11–14 GiB 的不同 K/V 载荷。32 条若各持一份则约 16 GiB。这是工作集量级，实际同时驻留量还受共享、调度重叠、padding、权重、图和工作区影响。TP4 各卡要容纳自己的分片，利用率 0.9 覆盖的显存也有其他用途。可用启动报告的 KV 容量、运行时空闲块和抢占数验证压力。客户端 batch 32、服务上限 128 和每步总预算 4,096 分别约束不同环节。[原生每 token 的 K/V 字节数](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_config.py#L89) · [原生容量报告](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_utils.py#L1735)

| 对比 | 可检验的速度来源 |
|---|---|
| 固定间隔对原生 | 若四个 rank 具有相同前缀和位置的正确状态，且 `C_fixed > C_native`，则本轮少算 `C_fixed − C_native` 个 prefill token。预期续轮 TTFT 和 prefill 工作量下降。冷请求或原生已经到达 P 时，这条机制省 0 个。 |
| DP 对原生 | `hist_exp_decay` 预热时沿用固定间隔（题给环境默认 256）。引擎只观察正的 FULL 命中深度，默认累计 100 次观察后做一次 DP，冻结最多 16 个全局绝对位置，各前缀取其中的子集。100 次观察与 100 条样本可能不同。若少量点集中在可复用尾部，且实际恢复的 `C_dp > C_native`，可以少重算。若样本分布变化、点落在公共前缀外或没有副本，也可能更慢。约 250 条数据可能有相当一段仍在预热，甚至没有发布计划。 |
| DP 对固定间隔 | 对**同一个** `P = n × 768`，有 `C_dp ≤ P = C_fixed256 = C_fixed768`。DP 在该查询上无法比这两种固定间隔多报命中 token。如果 DP 更快，应检验是否少做了 clone、降低了内存压力、改变了实际驻留和 P 的分布，或有错误跳算、输出长度及排队差异。DP 也增加一次求解和跨进程读取计划的成本。 |

`NUM_CHECKPOINTS=16` 限制 DP 方案的位置数，服务 worker 的快照可以超过 16 份。实际服务 tracker 固定为 `mode="frozen"`，`GAMMA` 和 `REPLAN_INTERVAL` 不会启动衰减或定期重解。参考插件源码中的日志文本 `solved DP placement` 表示该次求解已发布位置，确认恢复还需检查对应请求的状态。题给服务采用 PD 融合且数据并行度为 1，这两项在各组相同。[观察与求解](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L156) · [固定预热与冻结位置](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/coordinator.py#L76) · [计划跨进程共享](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/shared.py#L105)

### 怎样区分实际加速、错误跳算和测量波动

每组从新服务进程和相同的初始缓存状态开始，使用题给的完整 `vllm serve` 公共命令。固定模型、tokenizer、软件版本、卡、图配置、AISBench 顺序及并发、关闭 thinking、相同采样和停止配置、输出上限 512。配对时重放相同的已序列化请求，避免前一轮生成差异改变下一轮输入；真实多轮链另记最终任务得分。每组用独立运行编号关联服务日志、实际加载的插件、策略环境变量、指标和 AISBench 结果。当前仓库顶层的 `logs/` 全部来自 OSCAR 运行。下表的原生与 SparsePC 对照只使用能追溯到对应服务进程的记录。

| 对照组 | 相对公共启动行的设置 | 能判别什么 |
|---|---|---|
| N 原生 | 在未安装或未加载 `ascend_sparse_pc` 的环境中使用相同 vLLM 与 Ascend，保留原生 Ascend 插件和 `--enable-prefix-caching` | 真实原生联合命中、输出和耗时基线 |
| O 插件关闭 | 加载参考插件，`VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED=0` | 插件导入即安装 wrapper。单独测 O 与 N 的差异。[插件注册入口](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/__init__.py#L106) |
| F256、F768 | `VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED=1`、`VLLM_ASCEND_SPARSE_PREFIX_CACHE_STRATEGY=fixed_interval`，分别设 `VLLM_ASCEND_SPARSE_PREFIX_CACHE_CHECKPOINT_INTERVAL=256`、`768` | 相同 P 下比较写成本、有效恢复和端到端表现 |
| D 动态规划 | 用题给两个 export，即 `ENABLED=1`、`STRATEGY=hist_exp_decay`，清除 F768 的 interval 覆盖或显式设为 256，其余用插件默认值 | 区分预热、求解与冻结后。预热与 F256 配对，发布后对同一批续轮比较。 |

1. **记录真实工作量。** 每个请求关联会话、轮次、LCP、输入数、间隔请求数、实际输出数和停止原因。按相同顺序分别汇总冷请求和续轮。记录排队、首 token 延迟（TTFT）的 p50/p95、prefill 时间及真实执行 token 数（含抢占重算）、decode 每 token 时间、总输出数和整批完成时间。512 是上限，提前 EOS 或错误输出也可能缩短时间。计时与详细 profile 分开，配对重复时报告差值和波动。
2. **把报出的命中对到 worker。** 短合成探针或诊断版按请求关联 `P、C_native、C_selected`、实际交付的 FULL 页、各 GDN 组页标识、四 rank 的捕获和恢复位置及成功掩码。用同序原生组记录 `C_native`，或在诊断版对同一时刻的块池旁路只读查询原生 selector。核对 worker 实际从何处执行、各批 prefill/decode 行及 token 数、clone/copy 次数和字节、状态库条目/活跃字节、原生块压力和抢占。参考插件缺少逐 rank 凭据。原生 prefix-hit 计数直接采用 coordinator 的返回长度，只能用来筛样本。[原生统计点](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_manager.py#L223)
3. **验证状态和输出。** 用长共享前缀、不同短后缀做冷算与缓存复用配对，覆盖完整页、非整页候选和经过多个其他会话后的恢复。冷算时单独送入恰好 C 个 token 或在诊断 forward 的 C 处显式导出状态，得到同一边界的参考值。逐层比对四个 rank 的 conv/SSM，再用同一固定后缀比较多个位置的 logits、贪心输出和任务得分。请求 prompt logprobs 可能导致服务跳过 APC，诊断时可在实际命中的 forward 内取 logits。状态不符的请求列为错误跳算，缺少凭据的列为未验证。只有状态正确、少做了前向且用时下降，才能把对应收益归给前缀复用。[跳过缓存读取的条件](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_manager.py#L201)
4. **按运行编号采集指标。** 对每一组对应的服务进程，在一段流量前后各抓一次以下指标，比较 counter 和 histogram 的增量，结合相同请求的客户端时间戳。`prompt_tokens_by_source_total{source="local_compute"}` 能帮助定位调度器计入本地计算的 token。`kv_cache_usage_perc` 是瞬时值，需在请求执行期间按固定间隔采样才能看到压力峰值。四卡状态另用上一步核实。

```bash
curl -fsS http://127.0.0.1:8011/metrics |
  grep -E '^vllm:(prefix_cache_(queries|hits)|prompt_tokens_by_source|num_preemptions|kv_cache_usage_perc|time_to_first_token_seconds|inter_token_latency_seconds|request_(prefill_time_seconds|prefill_kv_computed_tokens|queue_time_seconds)|generation_tokens)'
```

### 哪些配置可使两侧接近？

| 想验证的原因 | 可操作的单变量对照及边界 |
|---|---|
| 原生缺少可交付的中间 GDN 终点 | 首选在 N 保留全批预算 4,096 和 APC/`align`，仅新增 `--long-prefill-token-threshold 768`（另一档 1,536），限制单请求长 prefill 步长，让同一轮预算仍可服务其他行。也可另设一组只把全批 `--max-num-batched-tokens` 改为 1,536 或 768，分清单行与全批的影响。记录实际 chunk 终点、间隔 22–28 个会话后仍可命中的最深页和 TTFT。小预算能创造更多对齐终点，也增加切步成本。线性续聊若已命中上轮尾部，增加中间点可能无益。在 F/D 上用同一预算做配对。[每请求阈值](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/sched/scheduler.py#L408) |
| FULL 或 GDN 页过早被复用 | 先看各卡启动 KV 容量、空闲块、占用峰值和抢占。若确认受容量限制且设备有余量，单独调整 `--gpu-memory-utilization`。也可单独调低 `--max-num-seqs`，观察在场序列数、缓存驻留和排队。实际并发已被客户端限制时，128 改 32 可能无效。若 N 已将 `C_native` 提高到稀疏路径实际可恢复的位置，prefill 量会接近，再比较复制、调度和 decode。 |
| 让插件失去稀疏命中收益 | O 或 N 恢复原生 selector。若想在保留 F 的钩子时**主动消除稀疏命中**，设 `VLLM_ASCEND_SPARSE_PREFIX_CACHE_CHECKPOINT_INTERVAL=262145`，大于服务最大上下文。此时所有请求都无候选，启用的 selector 返回 0 并绕过原生 GDN，重复请求会重做 prefill，甚至可能慢过 N。也可在 N 和 F 各自关闭 APC 作为无跨请求复用的负对照，注明该组改变了缓存模式。两种做法均不保证毫秒数与 N 相等。 |
| 单独去掉 DP 规划收益 | 让 `VLLM_ASCEND_SPARSE_PREFIX_CACHE_WARMUP_REQUESTS` 高于该次运行实际能产生的正命中观察数，并确认未发布计划，D 将沿用固定间隔。与常规 D 的发布后区间比较。单调 `GAMMA` 或 `REPLAN_INTERVAL` 对冻结计划无效，`BUDGET_GB=0` 也不能禁止参考版服务字典入库。 |

原生 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 在这个版本只处理 sliding-window attention。此 FULL + GDN 模型没有该组，设置后校验会报错。APC+`align` 下 Ascend 将 `mamba_block_size` 设为 attention 页长，Qwen 对应的模型类也拒绝 `--mamba-cache-mode all`。这些参数无法让原生每 768 个 token 导出一份独立 GDN 状态。[retention 参数校验](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_coordinator.py#L30) · [原生块长配置](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/platform/patch_mamba_config.py#L143) · [Qwen 对 all 的限制](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/model_executor/models/qwen3_5.py#L459)

## 源码审查总结

以下定位均针对题给命令加载的**独立插件 `a3df501`**。主机反例执行的是该版本的方法，块管理器或设备复制用测试对象代替。它们可证实控制流和返回值，无法给出这 250 条数据上问题的发生率。最先应修的是 selector 与执行状态的关系，否则吞吐量越高也可能只是跳过了更多本应计算的 token。

### 一、命中正确性与块对齐

| 已确认的问题 | 为什么会影响正确性或速度 | 修正与验收 |
|---|---|---|
| **计划位置直接算作命中。** coordinator 在 GDN 分支返回空的块列表，worker 字典缺键就继续。DP 发布时只共享位置，不会为旧前缀补出新快照。 | 原生 Mamba 会延迟使用同一步刚登记的状态，空列表使这项检查无法触发。异步同批生产者尚未完成、单 rank 缺失或新计划刚冻结时，都可能报出过深的 C。相反，仍驻留的原生状态和预热时的有效副本也可能被漏用。 | 将写入候选和可读索引分开。按真实前缀、位置、状态代次记录已完整提交的各组和四 rank。在允许跳过前缀前取得可读引用，取原生和稀疏可交付位置中最深者。缺失时退至较早位置或从头算。测试同批共享前缀并延迟一个 rank、冻结前后同一请求和淘汰与恢复并发。[原生同一步保护](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/single_type_kv_cache_manager.py#L1063) · [选择分支](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L292) · [共享计划](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/shared.py#L114) |
| **非整页 C 与实际交付的 FULL 页不一致。** 两类 spec 的 simple-hybrid 分支提前结束，再按 `floor(C/768)` 截断 FULL 列表。 | 主机反例中 `P=4608`，给定候选 `C=4096`，实际函数返回 4,096 个已计算 token、5 个 FULL 页和空 GDN 列表。5 页仅含 3,840 个 token，差的 256 个 K/V 没有交付。DP 的 16-token 网格允许这类位置。F256/F768 在本例整页 P 下不触发此特例。 | 先限定 C 为所有组可交付且有真实状态的完整页末。若要支持部分页，须持有源页、复制有效行到新请求可写尾页并确认成功。测试 3,840、4,096、4,608 的交付行数、内容和后缀 logits。[截断与返回](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L339) |
| **GDN 页大小、组和页身份混用。** 捕获与恢复都用 `C//16−1` 访问第一个 Mamba 组的整行，并把同一组的物理块号用于其他组，只有数组边界检查。 | `C=768` 应查第 0 列，却查第 47 列。该配置无 MTP，原生按 `ceil(262144/768)=342` 计算每请求 GDN 逻辑列数。若实际 row 宽 342，C 大于 5,472 全部被越界检查跳过；32K 附近的整页 C=32,256 会查第 2,015 列。即使实际表有填充，落在容量内的列也可能是空页、旧内容或其他组的数据。 | 逐层使用所属组的 `MambaSpec.block_size`、有效列范围、物理块身份和所有权；只接受确有提交状态的 C，拒绝 null、填充、过时代次。在各组写不同哨兵，验证捕获与恢复地址，并检查现场行宽。[取第一个组及整行](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L430) · [原生 GDN 无虚拟拆页及列数](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/worker/model_runner_v1.py#L4762) |

### 二、捕获、恢复时序与输出精度

| 已确认的问题或触发条件 | 修正与验收 |
|---|---|
| **捕获可能错过实际提交步。** 插件在回调检查 `num_computed_tokens >= num_tokens`。前者来自 scheduler 下发的步前进度。5,000-token 例子最后一步从 4,608 开始，此时比较已经不足 5,000。异步采样还可能在钩子前把输出占位加入请求。即使进入捕获，遍历过去的候选也不能从最终状态重建未导出的中间状态。 | 按请求的步前位置、该步实际提交数和 GDN 写回事件捕获真实终点。需要 chunk 内状态时须由算子导出或从已知正确状态计算，分别计成本。测试最后短 chunk、异步占位、捕获零次与多次的计数。[捕获谓词及钩子](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L489) · [步前进度](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/worker/gpu_model_runner.py#L1333) · [采样与回调顺序](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/worker/model_runner_v1.py#L2493) |
| **普通 decode 可重复恢复旧状态。** 每次 `_update_states` 后扫描活跃行。对已保存的 768-token 完整 prompt，`prompt[:769]`、`prompt[:784]` 仍是同一个键。主机测试把设备复制替换为记录器，对 `c=768、769、783、784` 四步均读到位置 768 的状态，目标列依次为 47、47、47、48。写入条件成立时可能覆盖已推进的状态，也增加 decode 开销。 | 由调度器下发一次性恢复指令，校验 request、epoch、精确 C 和目标页，成功后消费。用连续 decode、抢占重入、同长度不同前缀验证恢复次数。[每步查询及写回](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L445) |
| **恢复时序依赖 `all` 模式的假设。** 插件注释以 `all` 为前提，实际启用条件只检查 hybrid 和开关。此 Qwen 使用 `align`，原生在插件恢复之后还会按请求选择或复制运行状态。错误目的页可能不被 forward 读取，也可能被后续 copy 覆盖。 | 在原生完成 `align` 页选择及相关 copy 后、第一次消费初始状态前，将已验证的快照导入实际目标，并保证流上可见。用逐组哨兵核对真正传给 GDN 的初始状态及后续 logits。[插件时序假设](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L537) · [原生预处理](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/worker/model_runner_v1.py#L2158) · [原生提交 copy](https://github.com/vllm-project/vllm-ascend/blob/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/worker/model_runner_v1.py#L2319) |

### 三、显存、块与主机对象的生命周期

| 所在路径 | 问题和量级 | 修正与验收 |
|---|---|---|
| 服务 worker | `_sparse_state_buffer` 对载荷无字节上限，`_sparse_captured_reqs` 对已标记请求 ID 无结束清理。相同键替换可能释放旧 clone，成功保存的不同键却可一直保留。挂在字典上的张量占池外 HBM，旧 FULL 前缀已被淘汰时也可能无法再复用。源码可确认无界持有；捕获也可能一次都没成功，没有证据证明本批次实际 OOM 或原生 BlockPool 引用泄漏。 | 对每 rank 记实际字节和峰值，入库前预留、满时淘汰无读者条目，异步 copy 完成后释放。请求结束、中止、抢占、重置时清理临时元数据和引用，保留有预算的跨请求缓存。用不断变化的前缀验证字节和条目达到上限后稳定，单独检查原生 free/refcount，以及分配器的 allocated 与 reserved。[服务端两个容器](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L383) · [载荷持有](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L502) |
| 额外状态及键 | 按第 5 问的形状，同一位置可能同时有原生页与每 rank 18.70 MiB 的副本。按纯载荷算，1 GiB 最多容纳 54 个完整位置，服务字典没有这个上限。若一个 32,768-token prompt 的 128 个固定 256 候选都成功完整复制，载荷约 2.34 GiB/rank，**仅为设计容量算例**。按前述错列、空页及捕获条件，实际可能远少于此或为零。每个位置还复制一份前缀 token 引用，位置越密，CPU 键总长度越大。 | 同一原生语义前缀和状态代次只保存一次；比较为可用原生页持有有界引用与复制的成本，避免长期锁住无关页。键复用原生增量哈希加位置。原生哈希还包含适用的 LoRA、MM、salt 等身份，只有 token tuple 时可能跨语义覆盖；题给纯文本负载未报告使用这些特性。[张量 clone](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/runner.py#L94) · [原生哈希附加身份](https://github.com/vllm-project/vllm/blob/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/core/kv_cache_utils.py#L525) |
| 仓库独立 FIFO（未接入上面的服务字典） | `put` 同键覆盖未扣旧字节。主机例中预算 100 B，同键两次写 40 B，账面 80 B、实际 40 B，会导致提前淘汰。超限条目裁掉全部检查点后还能留下 0 字节键。 | 替换前减旧账，明确替换后 FIFO 顺序，裁空条目不入库。对覆盖、零预算、超大条目验证 `gdn_used == 所有活跃张量字节之和`。单纯修此容器不会限制服务字典。[FIFO 实现](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/store.py#L65) |

### 四、调度与性能成本

固定间隔会反复枚举候选，每个成功点逐层 clone conv 和 SSM；恢复路径还会在普通 decode 逐行切片、构造并哈希长前缀。DP 冻结后仍会在位置查询时通过 Manager 读取就绪标志和列表，预热到冻结也未补齐旧前缀的新候选。对本负载，优先在一次 admission 查询已驻留的点，在各进程按版本缓存发布的计划，并用完整、可恢复的尾部命中收益选择写入位置。用同一 P 分桶比较每请求 CPU 查表时间、设备复制次数/字节、有效跳过 token 和解码每 token 时间，才能量化各项开销。[每步 worker 扫描](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/patch.py#L445) · [DP 位置读取](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/shared.py#L105)

参考仓另有一个可在 CPU 复现的策略库问题。其 14 项策略测试中 13 项通过，`test_tracker_periodic_replans` 失败。`periodic` tracker 在初次求解前调用 `get_positions` 会先返回备用位置，到不了按周期首次求解的判断。应先处理首次求解的触发条件，再选备用位置，并保留这个回归测试。题给服务走 `frozen` 且显式调用 `solve()`，该失败不能解释 D 组的现场速度。[提前返回](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/src/vllm_ascend_sparse_pc/strategies.py#L308) · [参考测试](https://github.com/Nicklaus421/vllm-ascend-sparsepc-plugin/blob/a3df5010b02d91ca2facd480f5a1cfe579b29c6f/tests/test_strategies.py#L308)
