# candidate 的 TP 分片与 KV 复制兼容

对应用户2026-12-09的启动失败和档案#179；基于 `vllm-v0.30-release@891d925`。本次兼容代码位于 `codex/tp-flexible-rotations`，默认 `configs/target.json` 和 candidate 配方保持原值。

## 启动方式

将 `configs/target.json` 中相关字段改为下面的配置，其余模型、端口、MTP、PC和预算设置继续沿用：

```json
{
  "devices": [4, 5],
  "tensor_parallel_size": 2,
  "data_parallel_size": 1
}
```

```bash
bash scripts/install_serve.sh --variant candidate
```

可以先用同一命令追加 `--plan` 查看参数；该模式不安装、不编译、不访问NPU。TP8可将 `devices` 设置为八个实际可用的物理设备号，同时将 `tensor_parallel_size` 改为8。省略 `--rear-cards`：该开关仍固定选择4、5、6、7以及端口7878，不用于指定两卡或八卡。

设备号必须是不同的非负整数；当前单机启动入口要求可见设备至少覆盖 `TP × DP`。允许更多可见设备，但它们不会自动变成额外的TP rank或DP实例。建议仅暴露本次需要的设备。

## 原生头映射

参考只读vLLM `ced6857a` 的 `Qwen3NextAttention` 和 `QKVParallelLinear`。Q头按rank切分；KV头数不少于TP时连续切分，KV头数少于TP时按 `rank // (TP / global_kv_heads)` 选择复制的全局头。

仓库保存的Qwen27B配置有24个Q头、4个KV头、D256：

| TP | 每rank的Q头 | 每rank的KV头 | 全局KV头分配 |
|---|---:|---:|---|
| 2 | 12 | 2 | rank0: 0、1；rank1: 2、3 |
| 4 | 6 | 1 | rank0–3分别使用头0–3 |
| 8 | 3 | 1 | rank0/1使用头0，rank2/3使用头1，依此类推 |

所以4个KV头不意味着最多只能TP4。TP8复制KV，无法继续减少单rank的KV头数；它的容量和性能收益需要实测。完整模型还受原生Q头、GDN、投影层以及硬件资源等约束，不能据此承诺任意TP大小。

## 实现

- `tensor_parallel.py`统一全局KV头到rank的映射，服务与校准采集采用同一规则。
- 单rank多个KV头保存 `[Hkv,D,D]` 矩阵和 `[Hkv,D]` 均值；只有一个本地KV头时保持原来的二维矩阵和一维均值。
- K按头中心化；Q按GQA归属、K/V按各自KV头旋转。FP32 partial合并后的唯一BF16舍入及逐组逆旋转保持原顺序。输出写入已有当前步缓冲，TP4仍走原单矩阵matmul路径。
- official CANN reader的 `rotation_v` 是保留但不参与计算的ABI参数，沿用二维持久视图；实际多头逆旋转在Python最终合并后执行。未修改CANN源、INT2编解码或timer。
- MTP使用独立identity和与本地KV头数匹配的零均值。
- 设备环境、资源快照和资源采集CLI支持可变设备数。

## TP8自动校准及旧文件复用

TP8中，同一KV头的两个rank持有不同的Q头。校准先合并这些rank的Q Gram，再计算该全局KV头的能量加权V协方差；不能先分别归一化V协方差再简单平均。采样身份、token数和复制的K/V原始行必须一致，异常时显式失败。

全局逐头artifact的schema、recipe3和模型指纹规则保持原样，因此匹配的已有artifact可按新TP映射加载。旧recipe2原始采样如需重拟合，使用采样manifest或rank文件记录的原始TP，不将当前服务TP写成旧采样来源。不需要为了切换TP手动删除已有PT。

默认candidate使用recipe3标量clip。隔离的recipe4 `per_head_calibrated`研究路径在单rank多个KV头时仍明确拒绝，因为现有writer只有标量clip接口；不会悄悄复用某一个头的clip表。

## 验证边界

主机Torch2.10验证覆盖TP1/2/4/8头身份、非法配置、双卡/八卡启动计划、分组BF16旋转、独立dense attention和逆旋转方程、固定输出地址、MTP零均值、原始采样TP保留，以及同一组全局Q/K/V的TP2/4/8校准结果一致性。

核心回归：361 passed、8 skipped；跳过项是原有大型FULL主机路由的去重条件。模拟服务流程28项通过，另2项先发生本地健康检查超时，隔离复验均通过；这些HTTP服务器是主机测试替身。扩展回归中，旧测试仍假设PC默认关闭或旧C4/C16算子名；已在未修改的基线快照重现31项相同失败，未更改release当前默认值来迎合旧断言。

未连接NPU、未运行模型或性能实验。多头matmul的NPU执行、MTP、图捕获/回放、完整质量和显存容量仍需要目标环境验证，主机通过不代表这些验收完成。
