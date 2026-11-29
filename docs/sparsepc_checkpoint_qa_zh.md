# SparsePC 检查点、显存与前缀复用：六问六答

> 本文记录对独立参考插件和原生 vLLM-Ascend 的源码分析。当前合并分支的启动参数、BF16 快照生命周期与运行日志请参阅[本分支 README](../README.md)。

本文分析 `references/vllm-ascend-sparsepc-plugin` 的独立插件，提交为 `a3df501`。启动条件为 Qwen3.8-27B、TP4、BF16、原生前缀缓存、`fixed_interval`、`--max-num-batched-tokens 4096` 和异步调度，无 MTP、无 OSCAR。下文的 **768 token/块** 对应该模型和部署配置。调度示例来自 CPU 检查，显存数字按张量形状计算，均不代表现场测速或准确率结果。

## 1. 旧检查点怎么释放？其他请求能用其 HBM 存 KV 吗？FIFO 多大？

| 存储位置 | 释放方式 | 原请求仍在运行时，其他请求能否用这块 HBM 存新 KV |
|---|---|---|
| vLLM 原生块池 | 在 `align` 模式下，请求继续推进后，原生管理器可以解除旧 GDN 页的引用。最后一个引用释放，页进入空闲队列 | **可以**，前提是页已无引用 |
| SparsePC 服务端的 worker 字典 | 字典持有独立设备张量。请求完成不会删除条目，显存紧张也不会触发淘汰。相同前缀键被覆盖或 worker 销毁后，旧张量才可能随最后一个引用释放 | **不能**。匹配前缀的请求可以读取检查点来恢复状态，其他请求不能把仍被持有的张量分配成自己的新 KV 页 |
| 仓库中的独立 FIFO 容器 | 超过总预算时，按插入顺序淘汰最老的整个前缀及其所有检查点。若单个新前缀自身超限，则先删除其中 token 位置最小的检查点 | 这条 `vllm serve` 路径的 worker 没有使用该容器 |

`VLLM_ASCEND_SPARSE_PREFIX_CACHE_BUDGET_GB` 默认是 `1.0`。代码换算为**每个 FIFO 实例 1 GiB，即 1,073,741,824 字节**，只计算 conv 和 SSM 张量载荷。**实际服务字典没有这 1 GiB 上限。** `--gpu-memory-utilization 0.9` 也不会触发字典的 FIFO 淘汰。即使某个独立张量最终释放，已建立的原生块池也不会自动增加 KV 页数。[原生页回收](../references/vllm/vllm/v1/core/single_type_kv_cache_manager.py#L1031) · [worker 字典](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L385) · [FIFO 预算换算](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/coordinator.py#L187) · [FIFO 淘汰](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/store.py#L32)

## 2. 是否有两套检查点策略？同一个位置会有两份状态吗？

**有两套位置规则，GDN 状态由原生模型计算一次。** 原生规则决定实际在哪些位置生成状态，SparsePC 规则决定它希望保存和复用哪些位置。

原生 GDN 每处理完一次调度给该请求的 prefill chunk，就写出该 chunk 的最终状态。768 是原生跨请求复用的对齐粒度。假设一个 forward 一次处理前 3,840 个 token，它会写出 3,840 处的状态。虽然这一步覆盖了五个 768-token attention 块，却不会同时留下 768、1,536、2,304、3,072 处的四份独立 GDN 状态。[原生切分](../references/vllm/vllm/v1/core/sched/scheduler.py#L319) · [GDN 最终状态写回](../references/vllm-ascend/vllm_ascend/ops/gdn.py#L444)

SparsePC 的 `fixed_interval` 默认列出 `256、512、768……`。插件没有要求 scheduler 在每个候选位置结束 forward，也没有让 GDN 算子导出中间状态。worker 在判断 prefill 完成后，才按候选位置去原生块表取数据。**如果正确的原生状态存在且复制成功，同一位置就会同时有原生页和 SparsePC 副本。** [固定间隔规则](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/strategies.py#L48) · [worker 捕获](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L480)

本版本还有一个可直接核对的索引错误。token 768 对应原生 GDN 块表第 `768 // 768 - 1 = 0` 列，插件却按默认粒度 16 去读第 `768 // 16 - 1 = 47` 列。它还用第一个 GDN 组的物理块号访问所有 GDN 层。因此，看到字典里有位置 `768` 的条目，仍不足以证明其中保存的是正确状态。[插件取块和索引](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L430) · [原生 GDN 块表](../references/vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L4762)

## 3. 4,096 的调度预算还有效吗？两份状态共存是否浪费显存？

**预算仍有效。** `--max-num-batched-tokens 4096` 限制每轮所有请求合计新调度的 token 数。用仓库里的原生切分函数在 CPU 上检查，单个冷请求输入 5,000 个 token、没有竞争请求时，三轮分别计算 `3840 + 768 + 392`。GDN 状态写在 **3,840、4,608、5,000**。其中 3,840 和 4,608 分别位于第 5 和第 6 个 attention 块末尾，具备原生对齐条件。SparsePC 对同一输入列出 19 个候选位置，从 256 到 4,864。调整调度预算可以改变真实 chunk 的终点，而固定间隔候选列表可以保持相同。[调度预算](../references/vllm/vllm/v1/core/sched/scheduler.py#L871) · [原生切分](../references/vllm/vllm/v1/core/sched/scheduler.py#L293)

显存是否重复，要看保存的是哪一份状态。请求继续运行需要**当前可写状态**，以后从旧位置恢复需要**稳定的历史状态**，这两份可以都有必要。如果同一个历史位置已有完整、可安全持有的原生页，插件又克隆相同内容并长期保留，两份历史载荷就会重复占用 HBM。如果目标是让 SparsePC 接管历史检查点策略，应由它统一决定哪些历史位置可保留、可命中、可淘汰，原生 GDN 继续维护当前运行状态。当前实现没有统一这两处的所有权。[捕获与恢复的张量复制](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/runner.py#L94)

## 4. “6 个 attention 块”具体是什么？SparsePC 怎样跳过更多 prefill？

这里的 **6 个 attention 块**，指前一个请求留下的六块完整 attention K/V。**每块覆盖连续 768 个 token，六块共覆盖 4,608 个 token。** “六块”是沿同一个请求的输入序列计数，与模型层数、TP 卡数无关。以下按第 1 个 token 开始编号。[原生块大小计算](../references/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_config.py#L94)

| Attention 块 | 覆盖的 token |
|---|---|
| 第 1 块 | 1–768 |
| 第 2 块 | 769–1,536 |
| 第 3 块 | 1,537–2,304 |
| 第 4 块 | 2,305–3,072 |
| 第 5 块 | 3,073–3,840 |
| 第 6 块 | 3,841–4,608 |

假设请求 B 有 **5,000 个输入 token**，其前 4,608 个与请求 A 完全相同，而且上述六个块仍然驻留。此时 attention 查询能命中 4,608。**命中第 6 块证明第 3,841–4,608 个 token 的 K/V 可以复用。要从第 4,609 个 token 继续运行整个模型，还需要处理完第 4,608 个 token 后的 GDN 状态。** 单凭 prompt 长度 5,000，不能推断能命中六块，也不能推断 GDN 状态仍在。[原生 attention 块查询](../references/vllm/vllm/v1/core/single_type_kv_cache_manager.py#L547) · [原生 GDN 查询](../references/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_manager.py#L41)

| 同样命中六个 attention 块时 | 返回给调度器的已计算长度 | 请求 B 还要执行的 prefill |
|---|---:|---|
| 原生 GDN 可恢复到 4,608 | 4,608 | **392**，处理第 4,609–5,000 个 token |
| 原生 GDN 最远只能恢复到 3,840 | 3,840 | **1,160**，重算第 6 块的 768 个 token，再处理最后 392 个 |
| 原生 GDN 没有匹配状态 | 0 | **5,000** |
| 当前 SparsePC 根据六块 attention 命中选出 4,608 | 4,608 | **392**，调度时尚未确认 worker 恢复成功 |

scheduler 直接计算 `待处理 token 数 = 请求长度 − 返回的命中长度`。如果返回 4,608，worker 就从第 4,609 个 token 开始取输入，前面的 token 不再执行本次模型前向，后缀 attention 仍可读取它们的历史 K/V。上表第二种情况下，SparsePC 相对原生**多跳过 768 个 token**；第三种情况下多跳过 4,608 个；第一种情况下没有额外节省。[调度器的减法](../references/vllm/vllm/v1/core/sched/scheduler.py#L684) · [worker 的输入位置](../references/vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L912)

CPU 检查中，真实的插件查询函数在给定六个匹配 attention 块时，返回了 **4,608 个命中 token 和空的 GDN 块列表**。如果原生页已回收，而四个 TP worker 都正确恢复了 4,608 处的 SparsePC 副本，这是有效节省。如果副本缺失，worker 也会继续执行，scheduler 不会收到补算请求。两种情况都可能表现为首 token 更快，仅凭耗时或命中率无法判断是哪一种。[插件命中分支](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L292) · [worker 查找失败处理](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L463)

## 5. 额外检查点具体存在哪里？怎样写入和恢复？

**索引在每个 TP worker 的 CPU 内存里，状态数据在该 worker 所在 NPU 的 HBM 里。** TP4 有四个独立 worker，各保存本 rank 的状态分片。额外检查点没有一个预先划好的连续显存区，每个 `.clone()` 由设备张量分配器单独提供存储。[worker 字典定义](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L385) · [设备端克隆](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/runner.py#L94)

| 单个 TP rank 的存储位置 | 布局或内容 |
|---|---|
| 原生共享 HBM 缓冲区的 attention 视图 | `[padding 区][各物理块的 K][各物理块的 V]` |
| 原生共享 HBM 缓冲区的 GDN 视图 | `[各物理块的 conv][各物理块的 SSM][padding 区]` |
| worker 的 CPU 字典 `_sparse_state_buffer` | 键是 `tuple(prompt_token_ids[:C])`，值是含位置和逐层设备张量引用的 `RecurrentCheckpoint` |
| 原生块池外的 NPU HBM | 每个成功保存的位置、每个 GDN 层各有一个独立 conv 张量和一个独立 SSM 张量 |

以 `C = 4608` 为例，**写入时**，worker 尝试从各层原生 GDN 缓存定位该位置的 conv 和 SSM 切片，分别执行 `.clone()`，再把引用存到由前 4,608 个 token IDs 构成的键下。**恢复时**，新请求用相同前缀查字典，通过 `.copy_()` 把各层副本写入新请求的原生 GDN 块。第 4 问中的六个 attention 块仍留在原生 KV 池，SparsePC 不复制这六块 K/V。[原生布局](../references/vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L4699) · [捕获与建键](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L502) · [写回原生块](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/runner.py#L108)

该 BF16、TP4、无 MTP 配置下，每个位置、每层、每卡的状态载荷是 **15,360 字节 conv + 393,216 字节 SSM**。48 个 GDN 层合计，**每成功额外保存一个完整位置，每卡约 18.70 MiB，四卡共约 74.81 MiB**。这是成功复制的张量载荷，未含分配器开销及 CPU 字典，不能把候选位置数量直接当成成功副本数量。[状态形状计算](../references/vllm/vllm/model_executor/layers/mamba/mamba_utils.py#L213) · [模型几何](attention_dtype_stage_map_20261016.md#L13)

## 6. SparsePC 会选择原生 GDN 生成的 checkpoint 吗？两个 selector 怎么协调？

**保存时，SparsePC 会尝试复制原生 GDN 生成的状态。新请求查命中时，开启的 SparsePC selector 不会查询原生池里当前有哪些可用 GDN checkpoint，也不会在它们和自己的副本之间择优。**

1. **原生 attention 先给出上限 `P`。** 第 4 问中六个块都命中，因此 `P = 6 × 768 = 4608`。这一步检查的是实际驻留的 attention K/V。[原生分组顺序](../references/vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L197)
2. **SparsePC 根据位置公式选 `C`。** 固定间隔模式取不超过 `P` 的最后一个候选位置。4,608 是 256 的倍数，于是 `C = 4608`。协调器将各 GDN 组的返回块列表设为空，执行 `continue`，跳过原生 GDN 的驻留查询。即使 `C = 0`，也不再调用原生 selector。只有关闭 SparsePC 时，查询才进入原生 GDN manager。[选择函数](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L99) · [跳过原生查询的分支](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L292)
3. **各 worker 随后只查自己字典里的 `C`。** 如果 4,608 的键缺失，worker 不会退到较早的 3,840，也不会改查原生块池。即使原生池恰好保留了正确的 4,608 状态，这条分支也没有把该原生块交给新请求。协调器在允许跳过 prefill 之前，没有取得四个 rank 的状态就绪确认。[worker 恢复逻辑](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L445)

例如，**attention 有六块，原生池和 SparsePC 字典都只有 3,840 的正确状态**。原生 selector 会选 3,840，重算第 6 块；开启的 SparsePC selector 仍然选择 4,608。worker 查不到 4,608 时，不会使用任何一处已有的 3,840 状态。**SparsePC 的数据来源是原生 GDN，但它在命中时选择的是一个候选位置。当前实现没有验证该位置确实可恢复，也没有在缺失时回退到真实可用的原生或 SparsePC 检查点。** [原生 GDN 反向查找](../references/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_manager.py#L41) · [插件查找副本](../references/vllm-ascend-sparsepc-plugin/src/vllm_ascend_sparse_pc/patch.py#L463)
