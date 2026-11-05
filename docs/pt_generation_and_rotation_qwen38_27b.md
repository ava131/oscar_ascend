# Qwen3.8-27B 的 PT 生成与 OSCAR 旋转流程

本文按 2026-11-05 当前仓库代码说明 candidate 路径。PT 指保存 OSCAR 校准常量的 PyTorch `.pt` 文件，不是重新训练的模型权重。本文仅解释实现，不代表新增真 NPU、质量或性能验收。

## 1. 当前采用的方案

当前目标配置为 Qwen3.8-27B、BF16、TP4，默认不使用模型权重量化。candidate 在原始配置之上选择 `perhead_center`：校准 recipe 3、PT schema 2。每个 FULL attention 层的每个全局 KV 头分别保存 K/V 旋转矩阵和 K 均值。

| 项目 | 当前含义 |
| --- | --- |
| `rotation_method=qqt_sst` | 根据原生模型激活统计拟合旋转 |
| `rotation_variant=perhead_center` | 按层、按 KV 头拟合，并中心化 K |
| `rotation_calibration_tokens=30000` | 校准输入 token 总数上限，不是输出长度 |
| K/V clip | 当前标量分别为 0.96 / 0.92 |
| recipe 4 | 实验性逐头 clip 选择；candidate 会清除此开关 |
| MTP | 使用独立 identity 旋转和零 K 均值，不借用目标层统计 |

注意：`configs/target.json` 是基础配置；实际 candidate 政策由 `tools/serving_variants.py` 统一叠加。不能仅因基础配置没有写 `perhead_center` 就判断服务使用旧共享矩阵。

层列表与 head dimension 从选定模型的 `config.json` 读取，支持 `text_config` 包装；FULL 层根据 `layer_types` 或 `full_attention_interval` 确定。GDN/linear attention 层不生成这种 FULL attention 旋转。不要把模型名称字符串当作模型结构校验。

## 2. 从启动到 PT 的路径

```mermaid
flowchart TD
    A[解析模型结构与校准身份] --> B{匹配的完整 PT 已存在？}
    B -->|是| C[校验并复用]
    B -->|否| D{显式导入 K/V 对？}
    D -->|是| E[校验导入文件]
    D -->|否| F{可认证的旧校准样本存在？}
    F -->|是| G[读取原始 rank 样本]
    F -->|否| H[隔离原生 NPU 引擎采集]
    H --> G
    G --> I[CPU FP64 统计与特征分解]
    I --> J[形成 FP32 矩阵与均值]
    E --> K[校验并发布 K/V 对及 combined PT]
    J --> K
    K --> L[服务按 TP rank 加载常量]
    C --> L
```

实现入口为 [`prepare_rotations.py`](../tools/prepare_rotations.py)。有效缓存优先复用；显式导入不是强制覆盖已有缓存的操作。

### 2.1 缓存身份

自动路径为：

```text
artifacts/rotations/<model-fingerprint>/qqt_sst_<profile-hash>/calibrated.pt
```

模型 fingerprint 绑定模型路径、配置/index 内容、权重文件路径/大小/mtime/inode，以及 tokenizer、chat template 等小型描述文件的摘要。它是缓存失效身份，**不是全部权重字节的完整 SHA-256**。

校准 profile 绑定模型 fingerprint、recipe、旋转目标、数据源与摘要、token 上限、选项 shuffle seed，以及 BF16/权重量化/revision/overrides/GDN state dtype 等执行配置。TP 数、全局头数等也保存在捕获和拟合元数据中并参与相应校验；不要将 profile hash 理解为整个容器环境的完整指纹。

匹配缓存必须具有完整 K/V pair manifest，且通过文件哈希和内容校验。显式 PT 不匹配或损坏时失败，不静默改标签或以其他算法替代。

### 2.2 复用旧样本重新拟合

recipe 3 可从对应旧 recipe 2 自动缓存中复用保留的原始采样材料。流程验证旧 K/V 对、combined artifact、模型与采样 profile、rank 文件和 SHA-256。只有拟合方案变化且采样身份符合要求时，才离线重新拟合。

缺少旧样本时执行正常 NPU 校准；已有材料损坏或身份冲突时不能冒充有效来源。新 PT 保留原始 capture manifest，并单独记录 refit provenance，不把离线重拟合写成新模型 forward。

## 3. 校准数据和模型运行

### 3.1 输入构造

默认使用仓库打包的 GPQA Diamond gzip 文件。解压后的 CSV 必须匹配固定 SHA-256；启动阶段不在线下载。也支持显式配置校准 CSV/JSONL。

默认 CSV 路径的处理顺序为：

1. 按数据原顺序读取问题、正确答案和三个错误答案。
2. 使用 `random.Random(0)`，依次打乱每题四个选项。
3. 构造要求逐步思考、末行 `Answer: LETTER` 的选择题提示。
4. 使用目标模型 tokenizer 的 chat template，带 generation prompt，得到真实 token IDs。
5. 依次纳入完整 prompt；下一题会超过 30000 token 时停止，不截断题目，也不跳过该题继续寻找更短题。
6. 对最终 token-ID 列表计算摘要。

因此实际校准 token 数通常不等于 30000。每题必须能放进单个 prefill chunk，并为生成一个 token 保留空间。

### 3.2 隔离的原生采样引擎

采样通过原生 vLLM Ascend 在 NPU 上运行，`OSCAR_ENABLED=0`。校准子进程使用 spawn worker、BF16、配置指定的 TP，开启 eager，关闭 prefix caching 和 chunked prefill，`max_num_seqs=1`。

这些是校准进程的设置，不改变正式服务的 MTP、图、APC 或请求期政策。模型 warm-up 完成后，才通过 worker RPC 安装采样器，避免将初始化 dummy 输入混入校准数据。

每题使用 temperature 0、`max_tokens=1`。这会执行一次输入 prefill 并从 logits 采样一个 token，不调度后续 decode forward。**提示虽然要求思考，校准实际不收集长思维链；样本来自输入 token 的 prefill。**

### 3.3 采样内容

采样器观察原生 FULL attention 调用入口，读取同一次 forward 的 post-RoPE Q/K 和 V；V 本身不施加 RoPE。它检查真实 token 范围、prompt 顺序、长度、层/rank 覆盖，拒绝误入的 warm-up、decode 或重复观测。

| 数据 | 保存方式 |
| --- | --- |
| Q | 按 KV 头对应的 GQA query-head 组累计 FP64 Gram 矩阵 |
| K | 保存实际采集的各 token/head 向量，保留输入 dtype |
| V | 保存同批次实际采集的向量，保留输入 dtype |
| 身份 | rank、TP/头几何、层、token 数、模型与 prompt 摘要 |

数据同步传到 CPU，Q 的 FP64 Gram 累计在采样阶段完成；完整 Q 序列不保存。K/V 行和 Q 的充分统计量写入 `rank<N>.pt`。`capture-manifest.json` 保存路径、SHA-256、profile 和完成状态。清理采样 hook 并关闭原生引擎后，父进程进行剩余离线拟合。

## 4. 拟合数学公式

以下固定一个 FULL 层和一个 KV 头。设采样 token 数为 N、head dimension 为 D，该 KV 头对应 g 个 query heads。为避免行列约定混淆，本节向量使用列向量；服务部分使用行向量。

### 4.1 Query 二阶矩

\[
M_q = \frac{1}{Ng}\sum_{t=1}^{N}\sum_{j=1}^{g}q_{t,j}q_{t,j}^{T}.
\]

这是未减 query 均值的二阶矩。虽然代码使用 covariance 命名，不应理解成所有输入都先做了均值中心化。

### 4.2 Value 能量加权二阶矩

先根据 K 和 query 二阶矩计算每个 token 的权重：

\[
e_t=k_t^T M_q k_t.
\]

再计算：

\[
S_v=\frac{\sum_t e_t v_t v_t^T}{\max(\sum_t e_t,10^{-12})}.
\]

这里使用采样得到的**未中心化 K**。分母仅按固定下限保护，不额外开平方，也不根据结果调整 epsilon。

### 4.3 Key 均值与逐头处理

\[
\mu_k=\frac{1}{N}\sum_t k_t.
\]

recipe 3 按全局 KV 头分别保留 `M_q`、`S_v` 和均值；不先跨头平均。统计先以 FP64 计算，按 TP rank 和 local head 重建全局头编号。

两种矩阵先做对称化 `M = (M + Mᵀ)/2`。K 侧再使用：

\[
\widetilde M_q=\frac{M_q}{\operatorname{tr}(M_q)/D}.
\]

这使平均特征值为 1。V 侧 `S_v` 不做这一步缩放。

### 4.4 生成旋转

对 `M̃_q` 和 `S_v` 分别运行 CPU FP64 `torch.linalg.eigh`。设返回特征向量矩阵为 U，则采用：

\[
R=U H P_{\mathrm{br}}.
\]

H 是归一化 Sylvester Hadamard 矩阵。当前代码中排列的精确定义为：`order = argsort(eigenvalues, descending=True)`，`br[i]` 是索引 i 的位反转，`perm[br] = order`，最后计算 `U @ H @ I[:, perm]`。不能随意换成先重排 U 再乘 H，因为矩阵乘法通常不可交换。

由 `M̃_q` 得到 `Rk`，由 `S_v` 得到 `Rv`；矩阵和 `k_mean` 最后转换为 FP32 保存。拟合不是梯度下降，不更新模型参数，也不使用题目答对率选择旋转。其目的是为低比特 KV 表示选择数据相关的坐标系，不能仅凭公式保证每个样本误差都下降。

## 5. 文件、校验与发布

| 文件 | 主要内容 |
| --- | --- |
| `k_rotation_qqt_r_h_pbr.pt` | K rotations、特征值、K 均值、校准元数据 |
| `v_rotation_sst_r_h_pbr.pt` | V rotations、特征值、校准元数据 |
| `calibrated.pt` | 服务使用的 `Rk`、`Rv`、`k_mean` 及 provenance |
| `.oscar.complete.json` | 同一代发布的文件集、哈希和 generation identity |

每层的 schema 2 数据为 `Rk/Rv: [global_kv_heads,D,D]`，`k_mean: [global_kv_heads,D]`，均为 FP32。检查覆盖模型/profile、FULL 层、头几何、有限性、正交性、K/V 同代身份，并拒绝 CPU test artifact 进入生产。正交性门为代码冻结的 `5e-4`，不按结果临时放宽。

发布时加文件锁，写临时文件并同步，创建 pending manifest，替换三份文件，再发布 complete manifest 并移除 pending。读取方验证文件集及 SHA，拒绝未完成的一代；发布后还会读回校验。

纯 Hadamard 是显式独立的 data-free 路径，不是采样失败后的自动替代方案。

## 6. Qwen3.8-27B TP4 中如何使用旋转

当前部署路线为 4 个全局 KV 头、TP4，每个 rank 持有一个 KV 头。服务实现明确要求 `global_kv_heads == tp_size`，不会将某个头的参数广播给其他头。

| TP rank | 使用每层 PT 中的索引 |
| --- | --- |
| 0 | `Rk[0]`、`Rv[0]`、`k_mean[0]` |
| 1 | `Rk[1]`、`Rv[1]`、`k_mean[1]` |
| 2 | `Rk[2]`、`Rv[2]`、`k_mean[2]` |
| 3 | `Rk[3]`、`Rv[3]`、`k_mean[3]` |

同一个 KV 头对应的多个 query heads 共用该头的 Rk。TP rank 是逻辑分片编号，不等于物理卡号，也不用于辨认旧/新环境。

### 6.1 前向变换

以下使用行向量约定，先忽略有限精度舍入：

\[
Q'=Q R_k,\quad K'=(K-\mu_k)R_k,\quad V'=V R_v.
\]

Q/K 旋转发生在原生 RoPE 之后。Q 不减均值；V 不做 K 的中心化。中心化后的 K 一致用于历史 INT2 写入、精确窗口和 current token，不能只对压缩历史减均值。

历史 KV 在旋转域中按当前 INT2 codec 和 clip 政策保存；精确窗口及 current 使用对应的旋转域数据。attention 按各路径读取并合并，不需要将整段历史先恢复成一份全量浮点 KV。

### 6.2 为什么中心化和旋转能保留理想 attention

若 Rk 正交，则：

\[
(qR_k)((k_i-\mu_k)R_k)^T=qk_i^T-q\mu_k^T.
\]

对固定 query，同一个 KV 头的所有可见 key 都减去相同的标量。包括 `1/sqrt(D)` 缩放后它仍是统一偏移，所以理想 softmax 权重不变。此结论要求参与比较的历史、窗口和 current 使用同一个均值与变换。

值域也有：

\[
O'=\sum_i a_i(v_iR_v)=OR_v,\qquad O=O'R_v^T.
\]

因此最后对输出应用 Rv 的逆旋转。旋转不等于 RoPE：RoPE 依赖 token 位置；这里的 Rk/Rv 是每层每头固定、由校准数据拟合的矩阵。

### 6.3 实际数值路径

上述等式描述实数运算。实际服务将所需常量准备成 BF16 计算形式，K 均值相减和旋转有 BF16 舍入；QK/PV 与最终逆旋转使用 BF16 操作数、硬件 FP32 累加。online softmax 的 max/sum/alpha、LSE 及 partial 合并保持 FP32。

v4 路径让 partial 保持 FP32 至合并完成，再进行一次最终 BF16 逆旋转。历史 INT2 clipping/量化、BF16 舍入以及不同归约顺序都会引入误差，因此不能把理想等式当作模型逐位等价或质量达标的证明。

设备常量在初始化阶段准备，矩阵的转置存储用于匹配核函数布局；例如 `key_transposed` 保存 Rkᵀ，不表示数学上改用了另一种前向变换。MTP 则单独使用 identity 和零均值，GDN 状态推进不由这些 PT 重写。

## 7. 多次生成为什么可能不同

| 操作 | 差异解释 |
| --- | --- |
| 正常启动命中有效缓存 | 复用同一组常量，不重新生成 |
| 同一份原始 capture 重新拟合 | 数学输入相同，但不承诺跨数值环境逐位相同 |
| 重新执行 NPU capture 并拟合 | 原生激活和拟合结果都可能出现数值差异 |

每次拟合会产生新的 `generation_id` 和时间戳，所以**文件 SHA 不同不等于矩阵不同**。固定 shuffle/模型 seed 也不自动保证整个 NPU 与 CPU 数值链 bitwise deterministic。

特征向量还存在符号不唯一问题；重根或近重根的特征子空间对微扰敏感。当前拟合直接使用 eigensolver 的 U，没有显式统一 eigenvector 符号。将它继续与 H 和排列相乘后，不应假定不同合法 U 必然生成逐值相同的 R。

核对差异应分别查看：模型与采样 profile、prompt token hash、rank payload hash、`matrix_sha256`，以及必要的逐张量差异。rank 文件自身也包含元数据，不能仅以文件哈希差异断定激活变了。`matrix_sha256` 用于识别实际变换常量；对冻结参考摘要不一致，当前策略是明显告警，服务仍使用本地有效 PT。

本文没有新增重复生成实验，不能给出差异发生概率或质量波动幅度，也不能据此直接归因历史质量回归。

## 8. 资源与验收边界

新采样需要 NPU 模型 forward 和 CPU 数据处理；统计及 eigendecomposition 在 CPU 上完成。缓存复用或离线 refit 无需重新跑模型，但生产 prepare 的常量校验仍可能使用 NPU，不能把整个生产入口笼统称为 CPU-only。

本次仅新增说明文档，没有交付新测试/诊断命令，也不要求重复执行已完成的 completion 检查。PT 成功生成只证明采样、拟合和 artifact 校验完成，prepare 明确记录 `quality_acceptance=not_run`。它不证明 127 题质量恢复、PT 校准失效或端到端性能达标。

## 9. 实现定位与相关记录

- [基础目标配置](../configs/target.json)、[candidate 政策](../tools/serving_variants.py)。
- [准备/缓存/导入/复用样本](../tools/prepare_rotations.py)。
- [校准数据](../tools/calibration_data.py)、[原生校准进程](../tools/calibrate_model_rotations.py)、[worker 采样边界](../oscar_ascend/integration/rotation_capture.py)。
- [FP64 统计、拟合与事务发布](../oscar_ascend/rotation_calibration.py)。
- [artifact 身份、校验与 TP 常量分片](../oscar_ascend/rotations.py)。
- [BF16 runtime 常量准备](../oscar_ascend/runtime.py)、[中心化实现](../oscar_ascend/integration/official_math.py)。
- [逐头中心化 recipe 3 记录](official_center_recipe_20261021.md)、[v4 数学链记录](official_math_v4_20261021.md)、[后续精度与 completion 证据](accuracy_regression_20261031.md)。

档案关联：G19/G20/G23、#23–25 涉及校准样本与数值身份；#86 区分目标 FULL 层和 draft 层；#96/#97 涉及显式 artifact 和来源；#165/#166 涉及输入与采样进程。历史文档中的 shared_v1、旧 FP32-only 或 recipe 4 默认描述须按当前 candidate 政策理解，不能覆盖本文核对的 recipe 3 服务路径。
