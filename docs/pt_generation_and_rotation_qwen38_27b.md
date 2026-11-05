# Qwen3.8-27B 的 PT 生成与 OSCAR 旋转流程

本文说明 `install_serve.sh --variant candidate` 在当前默认配置下，如何为 Qwen3.8-27B 自动生成、复用和加载 PT，以及推理时如何使用旋转。PT 指保存 OSCAR 校准常量的 PyTorch `.pt` 文件，不是重新训练的模型权重。内容按 2026-11-05 仓库实现核对。

## 1. 当前采用的方案

当前目标配置为 Qwen3.8-27B、BF16、TP4，默认不使用模型权重量化。candidate 在原始配置之上选择 `perhead_center`：校准 recipe 3、PT schema 2。每个 FULL attention 层的每个全局 KV 头分别保存 K/V 旋转矩阵和 K 均值。

| 项目 | 当前含义 |
| --- | --- |
| `rotation_method=qqt_sst` | 根据原生模型激活统计拟合旋转 |
| `rotation_variant=perhead_center` | 按层、按 KV 头拟合，并中心化 K |
| `rotation_calibration_tokens=30000` | 校准输入 token 总数上限，不是输出长度 |
| K/V clip | 当前标量分别为 0.96 / 0.92 |
| MTP | 使用独立 identity 旋转和零 K 均值，不借用目标层统计 |

注意：`configs/target.json` 是基础配置；实际 candidate 政策由 `tools/serving_variants.py` 统一叠加。不能仅因基础配置没有写 `perhead_center` 就判断服务使用旧共享矩阵。

层列表与 head dimension 从选定模型的 `config.json` 读取，支持 `text_config` 包装；FULL 层根据 `layer_types` 或 `full_attention_interval` 确定。GDN/linear attention 层不生成这种 FULL attention 旋转。不要把模型名称字符串当作模型结构校验。

### 1.1 recipe：定义“怎样生成参数”

recipe 是本工程的**校准配方版本**，记录在 `calibration_profile.recipe_version`。它约定统计与拟合方法，使缓存和加载器能够识别参数是否按当前算法生成；它不是运行次数，也不是 PyTorch 版本。

当前 candidate 的 recipe 3 包含以下步骤：

1. 使用原生 BF16 模型的 post-RoPE Q/K 与对应 V 采样。
2. 每个 FULL 层、每个 KV 头独立计算 query 二阶矩和能量加权 value 二阶矩。
3. K 侧二阶矩按平均特征值归一化，并计算该头 K 均值。
4. 通过 FP64 特征分解及 `U·H·Pbr` 构造 K/V 旋转，保存 FP32 常量。
5. 服务按头加载均值和旋转；clip 沿用 K=0.96、V=0.92，不拟合逐头 clip 表。

recipe 号只是算法版本标签。具体使用了哪个模型、哪些输入、多少 token 和什么执行 dtype，还需读取完整 calibration profile 和 capture 元数据；两个文件都写 recipe 3，不意味着矩阵必然相同。

### 1.2 PT schema：定义“参数怎样存储和读取”

schema 是 PT 字典的**数据结构版本**，对应文件顶层 `format_version`。它规定字段、张量维度及分组方式，使生产加载器知道如何解释数据。

当前 schema 2 的关键约定是 `source_grouping="layer_kv_head"`：每层矩阵包含全局 KV 头这一维，K 侧还必须提供逐头均值。它不表示张量使用 2-bit；保存的旋转和均值是 FP32，历史 KV 的 INT2 是另一层运行时存储格式。

| 概念 | 当前值 | 回答的问题 |
| --- | --- | --- |
| recipe | `recipe_version=3` | 这些常量按什么校准算法生成？ |
| PT schema | `format_version=2` | 文件中的常量按什么结构组织？ |
| 旋转策略 | `perhead_center` | 每头独立旋转，并对 K 减均值 |
| 数据类型 | FP32 常量 | 文件中的数值如何表示？ |

因此 **recipe 3 与 schema 2 是两个独立的版本维度**，编号不需要相等。只改文件里的版本号不会完成升级：算法变更需要重新拟合，结构变更需要生成满足加载合同的字段和张量。

### 1.3 头几何：注意力头的数量、维度与分组关系

本文的“头几何”指 attention 张量的结构，不是空间位置。具体包括 Q 头数、KV 头数、每头向量维度，以及这些头如何分组和分配到 TP worker。

| 参数 | 记号 | 含义 |
| --- | --- | --- |
| `num_attention_heads` | Hq | 模型一个 FULL attention 层的全局 Q 头数 |
| `num_key_value_heads` | Hkv | 该层全局 KV 头数；每个 KV 头包含一组 K 和 V |
| `head_dim` | D | 每个 Q/K/V 头的向量维度 |
| `tensor_parallel_size` | T | 张量并行组中的 worker 数 |
| GQA ratio | g = Hq / Hkv | 一个 KV 头对应多少个 Q 头 |

GQA 让一组 Q 头共用同一个 KV 头。这组 Q 头也共用该 KV 头的 Rk：拟合时将组内 Q 的 Gram 统计合并，推理时用同一个 Rk 旋转它们，从而与该头旋转后的 K 对齐。

Hq、Hkv 和 D 以实际模型配置为准。当前 Qwen3.8-27B 部署路线为 Hkv=4、T=4，因此每个 worker 持有 1 个 KV 头及 Hq/4 个 Q 头。若采集 N 个 token，每个 worker 的逻辑张量形状为：

```text
Q：      [N, Hq/4, D]
K：      [N, 1, D]
V：      [N, 1, D]
Q Gram：[1, D, D]    # 已按该 KV 头对应的 Q 头组累加
```

“校验头几何”就是检查模型配置、采样张量、TP 分片及 PT 矩阵的这些数量和维度是否相符。例如 D 不匹配、漏掉一个 KV 头或 Q 分组比例错误，都不能作为合法校准数据使用。

### 1.4 rank：并行组中 worker 的逻辑编号

本文的 rank 指 **TP rank**，即张量并行组内的 worker 编号，从 0 开始。TP4 有 rank 0、1、2、3，四个 worker 协作执行同一个模型；每个 worker 负责模型张量的一部分，并非四个互不相关的完整模型。

rank 不是层号、头维度或矩阵的数学“秩”，也不是操作系统 PID。它也不直接等于物理 NPU 卡号：使用物理卡 4–7 时，TP rank 仍然可以是 0–3，具体设备对应关系由启动时的设备映射决定。

需要区分三个编号：

| 编号 | 当前 TP4 示例 |
| --- | --- |
| TP rank | 第几个 TP worker，例如 rank 2 |
| 全局 KV 头号 | 模型中第几个 KV 头，例如 head 2 |
| 本地 KV 头号 | worker 自己持有的头列表索引；当前每个 worker 只有 head 0 |

按当前不复制 KV 头的连续分片方式，`全局头号 = TP rank × 本地 KV 头数 + 本地头号`。当前本地 KV 头数为 1，所以 rank 2 的本地 head 0 对应全局 head 2；rank 与全局头号在这里数值相同，是当前分片方式的结果。

采样文件 `rank2.pt` 保存 rank 2 负责的各 FULL 层样本。离线拟合汇总四份 rank 文件，按全局头顺序生成每层的 `Rk/Rv: [4,D,D]` 和 `k_mean: [4,D]`。服务加载时 rank 2 再取每层的 `Rk[2]`、`Rv[2]`、`k_mean[2]`，实现采样、拟合与使用之间的头身份一致。rank 文件编号不表示它是第几次采样。

## 2. 从启动到 PT 的路径

```mermaid
flowchart TD
    subgraph ENTRY[启动与缓存选择]
        A["candidate 配置解析<br/>perhead_center / recipe 3 / schema 2"]
        A --> ID["读取模型 FULL 层与头几何<br/>计算模型 fingerprint 和校准 profile"]
        ID --> B{"完整候选缓存存在<br/>且没有 pending 标记？"}
        B -->|是| C["校验 manifest、文件 SHA、模型/profile<br/>检查字段、逐头形状、有限性与正交性"]
        C -->|通过| CACHE["直接复用 PT<br/>不采样、不重新拟合"]
        B -->|否| F{"存在可复用且认证通过的<br/>旧 recipe 2 原始采样材料？"}
        F -->|是| REUSE["读取原始 capture manifest 与 rank 文件<br/>记录 refit provenance，保留原采样身份"]
    end

    subgraph CAPTURE[新校准采样：NPU 模型计算 + CPU 数据处理]
        F -->|不存在或样本缺失| DATA["校验打包 GPQA CSV 的 SHA<br/>seed 0 打乱选项并构造提示"]
        DATA --> TOK["应用模型 chat template 得到 token IDs<br/>按完整 prompt 选取，总数不超过 30000<br/>检查单题 prefill 预算并计算 prompt hash"]
        TOK --> ENGINE["启动隔离原生 BF16 TP4 引擎<br/>OSCAR 关闭，eager，单序列<br/>关闭 APC 和 chunked prefill"]
        ENGINE --> ARM["模型 warm-up 完成后<br/>为各 rank 的 FULL 层安装采样器"]
        ARM --> RUN["逐题运行原生 prefill<br/>temperature 0 / max_tokens 1"]
        RUN --> OBS["捕获同一次 forward 的 post-RoPE Q/K 与 V<br/>只取真实 token，核对 prompt 顺序与长度"]
        OBS --> HOST["同步传到 CPU<br/>按 KV 头分组累计 FP64 Q Gram<br/>保存原始 dtype 的 K/V 行"]
        HOST --> NEXT{"还有未采集的 prompt？"}
        NEXT -->|是| RUN
        NEXT -->|否| SAVE["核对各 rank 和 FULL 层完整性<br/>写 rank PT，恢复 hook 并关闭引擎<br/>计算 rank 文件 SHA，写 capture manifest"]
    end

    subgraph FIT[离线拟合：CPU FP64，每个 FULL 层与 KV 头独立计算]
        REUSE --> LOAD["校验 capture 状态、模型/profile、rank SHA<br/>加载所有 rank 的 Q Gram 与 K/V 样本"]
        SAVE --> LOAD
        LOAD --> CHECK["核对唯一 TP rank、全层覆盖和头几何<br/>确认各层采样 token 数 N 一致"]
        CHECK --> MQ["Query 二阶矩<br/>Mq = Q Gram / N / GQA ratio"]
        MQ --> ENERGY["逐 token 能量权重<br/>e = kᵀ Mq k，使用未中心化 K"]
        ENERGY --> SV["Value 加权二阶矩<br/>Sv = Σ(e·v·vᵀ) / max(Σe, 1e-12)"]
        CHECK --> MEAN["逐头 K 均值<br/>μk = Σk / N"]
        MQ --> JOIN["按 TP rank 重建全局 KV 头顺序<br/>保留各头统计，不跨头平均"]
        SV --> JOIN
        MEAN --> JOIN
        JOIN --> SYM["Mq 与 Sv 分别对称化<br/>M = 0.5 × M + 0.5 × Mᵀ"]
        SYM --> NORM["K 侧：Mq 除以 trace Mq / D<br/>V 侧：Sv 不作此归一化"]
        NORM --> EIGH["分别执行 FP64 eigh<br/>得到 K/V 两组特征值和特征向量 U<br/>保留各头 μk 供输出文件使用"]
        EIGH --> HP["构造归一化 Hadamard H<br/>按特征值降序与索引位反转构造排列 P"]
        HP --> ROT["分别计算 Rk = Uk·H·Pk、Rv = Uv·H·Pv<br/>Rk、Rv、μk 转 FP32"]
    end

    subgraph PUBLISH[PT 组装、校验与发布]
        ROT --> PACK["生成同一 generation_id<br/>组装 K PT、V PT、calibrated.pt<br/>写入 recipe 3 / schema 2 和采样溯源"]
        PACK --> VALID["验证身份、字段、层/头形状<br/>检查有限性、正交性、K/V 同代一致性"]
        VALID --> PUB["文件锁内写临时文件与 SHA<br/>pending → 替换三份 PT → complete<br/>删除 pending，读回并再次校验"]
        PUB --> DIGEST["报告 matrix_sha256<br/>得到可加载的完整 PT"]
    end

    CACHE --> SERVE["服务初始化按 TP rank 选择对应头<br/>准备旋转矩阵、逆旋转矩阵及 K 均值"]
    DIGEST --> SERVE
```

图中 N 是实际选入的完整 prompt token 总数，D 是 head dimension；Q Gram 汇总一个 KV 头对应的所有 query heads。拟合区的数学细节见第 4 节。

缓存复用分支跳过整个采样和拟合区；旧样本重拟合分支只跳过 NPU 采样。新采样时 Q Gram 已在 CPU 上累计，后续离线阶段不重新执行模型，也不需要保存完整 Q。任一必需校验失败都会停止并报告错误；图中的“样本缺失后新采样”不包含身份冲突或材料损坏。

实现入口为 [`prepare_rotations.py`](../tools/prepare_rotations.py)。默认 candidate 自动选择复用、旧样本重拟合或新采样，无需手工删除 PT。

### 2.1 缓存身份

自动路径为：

```text
artifacts/rotations/<model-fingerprint>/qqt_sst_<profile-hash>/calibrated.pt
```

模型 fingerprint 绑定模型路径、配置/index 内容、权重文件路径/大小/mtime/inode，以及 tokenizer、chat template 等小型描述文件的摘要。它是缓存失效身份，**不是全部权重字节的完整 SHA-256**。

校准 profile 绑定模型 fingerprint、recipe、旋转目标、数据源与摘要、token 上限、选项 shuffle seed，以及 BF16/权重量化/revision/overrides/GDN state dtype 等执行配置。TP 数、全局头数等也保存在捕获和拟合元数据中并参与相应校验；不要将 profile hash 理解为整个容器环境的完整指纹。

匹配缓存必须具有完整 K/V pair manifest，且通过文件哈希和内容校验。不匹配或损坏的数据不能通过修改标签变成有效缓存。

### 2.2 复用旧样本重新拟合

recipe 3 可从对应旧 recipe 2 自动缓存中复用保留的原始采样材料。旧 recipe 2 按层共享旋转，使用 schema 1；这里复用的是它留下的原始统计与 K/V 样本，不是直接把共享矩阵当成逐头矩阵。流程验证旧 K/V 对、combined artifact、模型与采样 profile、rank 文件和 SHA-256。只有采样身份符合要求时，才重新拟合并生成 recipe 3/schema 2 PT。

缺少旧样本时执行正常 NPU 校准；已有材料损坏或身份冲突时不能冒充有效来源。新 PT 保留原始 capture manifest，并单独记录 refit provenance，不把离线重拟合写成新模型 forward。

## 3. 校准数据和模型运行

### 3.1 输入构造

默认使用仓库打包的 GPQA Diamond gzip 文件。解压后的 CSV 必须匹配固定 SHA-256；启动阶段不在线下载。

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

### 5.1 schema 2 字段布局

K/V 两个分文件的 `layers` 使用整数层号作为 key；combined `calibrated.pt` 使用完整层名，例如 `model.layers.<层号>.self_attn.attn`。三份文件都使用 `format_version=2`，但各自字段按用途组织，并非三个完全相同的字典。

| 位置 | 字段 | 当前内容 |
| --- | --- | --- |
| 三份 PT 顶层 | `format_version` | `2` |
| 三份 PT 顶层 | `source_grouping` | `layer_kv_head` |
| 三份 PT 顶层 | `global_kv_heads` | 当前 TP4 目标为 `4` |
| K 分文件每层 | `rotation`、`eigenvalues`、`k_mean` | `[4,D,D]`、`[4,D]`、`[4,D]`，FP32 |
| V 分文件每层 | `rotation`、`eigenvalues` | `[4,D,D]`、`[4,D]`，FP32 |
| combined 每层 | `Rk`、`Rv`、`k_mean` | `[4,D,D]`、`[4,D,D]`、`[4,D]`，FP32 |
| 三份 PT 的 `calibration` | `generation_id`、`tokens`、`prompt_sha256` 等 | 同代身份、实际 token 数与输入溯源 |
| `calibration.calibration_profile` | `recipe_version` | `3`；combined 顶层还保存 `calibration_profile` |

K/V 分文件的 `objective` 分别是 `qqt_r_h_pbr` 和 `sst_r_h_pbr`。combined 将它们组装成运行时参数，不复制特征值到每层运行时条目；特征值是拟合产物，服务变换直接使用 Rk/Rv 和均值。

下面是 `calibrated.pt` 的结构示意，省略溯源等其他字段。`Tensor` 仅表示张量，不是实际文件文本格式：

```text
format_version: 2
source_grouping: layer_kv_head
rotation_variant: perhead_center
global_kv_heads: 4
calibration_profile:
  recipe_version: 3
calibration:
  generation_id: ...
  tokens: ...
  prompt_sha256: ...
  calibration_profile: ...
layers:
  model.layers.<层号>.self_attn.attn:
    layer_id: <层号>
    Rk: Tensor[4,D,D], float32
    Rv: Tensor[4,D,D], float32
    k_mean: Tensor[4,D], float32
```

### 5.2 校验与发布

检查覆盖模型/profile、FULL 层、头几何、有限性、正交性、K/V 同代身份。正交性门为代码冻结的 `5e-4`，不按结果临时放宽。schema 合法只是必要条件：文件结构正确但 recipe、模型或采样身份不匹配，仍不能加载为当前 candidate PT。

发布时加文件锁，写临时文件并同步，创建 pending manifest，替换三份文件，再发布 complete manifest 并移除 pending。读取方验证文件集及 SHA，拒绝未完成的一代；发布后还会读回校验。

## 6. Qwen3.8-27B TP4 中如何使用旋转

当前部署路线为 4 个全局 KV 头、TP4，每个 rank 持有一个 KV 头。服务实现明确要求 `global_kv_heads == tp_size`，不会将某个头的参数广播给其他头。

| TP rank | 使用每层 PT 中的索引 |
| --- | --- |
| 0 | `Rk[0]`、`Rv[0]`、`k_mean[0]` |
| 1 | `Rk[1]`、`Rv[1]`、`k_mean[1]` |
| 2 | `Rk[2]`、`Rv[2]`、`k_mean[2]` |
| 3 | `Rk[3]`、`Rv[3]`、`k_mean[3]` |

同一个 KV 头对应的多个 query heads 共用该头的 Rk。TP rank 是逻辑分片编号，不等于物理卡号。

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

## 7. 原版 OSCAR 理论与当前 Ascend 实现的区别和差距

### 7.1 对照对象：理论、官方代码和发布 PT 分开理解

这里的“原版 OSCAR”分为三层：旋转与低比特 KV 的理论、固定版本官方实现、官方评测实际使用的 PT/clip 配方。三者不能互相替代。

本节依据仓库已有的官方固定版本对照记录：基础 qqt/sst 校准绑定 `339368e`，逐头 center 及 SGLang/CUDA 行为对照 `38680852`。这不是对上游最新分支的声明，也不把早期 vLLM PR 与后续 SGLang 实现视为同一套运行代码。来源与文件摘要见 [官方审计 manifest](../reports/official_semantics_audit_20261021/upstream_manifest.json)。

当前 Ascend candidate 实现的是其中的**逐头正交旋转 + K 中心化 + INT2 历史 KV + 精确窗口**路线。它不是官方全部可选变体的全集，也不能仅凭相同的旋转公式宣称复现了官方 Qwen3.8-27B 发布结果。

### 7.2 原版理论逻辑

OSCAR 先改变 KV 的坐标系，再进行低比特量化，目标是在降低 KV 容量和读取带宽的同时，控制 attention 输出误差。其主要逻辑是：

1. **按 attention 敏感性选择旋转。** K 的误差会通过 Q 影响 logits，所以 K 侧使用 query 二阶矩 Mq；V 的误差通过 attention 权重影响输出，所以 V 侧用由 K/Mq 能量加权得到的 Sv。这里的权重是统计代理，不等于逐题最小化真实 softmax 输出误差。
2. **用正交变换重分配维度上的数值分布。** `U·H·Pbr` 结合统计方向与 Hadamard 混合，改善低比特表示条件。逐头 center 变体还对 K 减去该头均值，降低公共偏移对数值范围的影响。
3. **在旋转域中量化历史 KV。** clip 控制极端值，INT2 用四个离散等级表示每个分量。旋转和中心化在理想算术下可保持 attention 关系，但 clipping 和量化本身有损。
4. **混合使用压缩历史与高精度数据。** sink/recent/current 等保留较高精度，attention 统一使用旋转坐标系，按正确的 softmax/LSE 关系合并各部分，再对输出做一次 V 逆旋转。
5. **由内核兑现容量和带宽收益。** 理论降低 KV 字节数，不自动保证端到端加速；还要控制反量化、矩阵计算、调度和临时数据搬运成本。

第 4 节解释校准代理的具体公式，第 6 节解释正交旋转和中心化的理想等价性。该理论不承诺 INT2 后无损，也不承诺任意模型/任务上的质量差均小于某个阈值。

### 7.3 当前 candidate 的对应实现

| 对照项 | 官方固定版本或理论逻辑 | 当前 Ascend candidate | 差异的含义 |
| --- | --- | --- | --- |
| 校准与旋转公式 | qqt/sst；center 变体逐 KV 头统计、K 均值、`U·H·Pbr` | recipe 3 实现逐头 Mq/Sv、单位平均特征值归一化和 K 均值 | 公式路线对齐；不表示采样张量或矩阵字节一致 |
| PT 来源 | 被审计的 Qwen3.8 脚本默认加载既有 RotationZoo 文件；另有启动校准入口 | 自动生成本机 PT，或复用匹配 PT/认证后的旧样本 | 尚未取得并核验官方 Qwen3.8 实际发布 PT，不能声明参数级复现 |
| 采样执行 | 官方启动校准也使用短 GPQA、prefill-only；审计路线允许批量 prompt，Qwen 脚本默认 TP2 | 原生 vLLM Ascend、TP4、单题 eager prefill，隔离采样 | 短 GPQA 不是本地特有缺陷；批次、TP 和后端不同可能改变激活 |
| 拟合执行 | 官方审计路线在 CUDA 上执行 FP64 统计/拟合 | NPU 采样，CPU FP64 统计与 eigh | 数学精度类型一致，归约顺序和特征向量选择不保证逐位一致 |
| 变换能力 | 官方代码支持逐头中心化，也支持带独立 Q/O companion transforms 的其他变体 | 当前只采用正交 center；Q 使用 Rk，输出使用 Rvᵀ | 不支持的非正交变体不能直接换入 PT；不意味着官方该模型一定用了它 |
| clipping | 官方支持标量以及额外提供的逐层/逐头 K clip 表 | K=0.96、V=0.92，candidate 不拟合逐头 clip | 官方发布结果的实际 clip 表尚未核验；不能声称本地固定标量复现全部发布配方 |
| attention 坐标系 | 历史、精确窗口、current 一致旋转；合并后逆旋转 | 当前均使用中心化/旋转后的相应数据，FP32 partial 合并后一次逆旋转 | 此处已实施对齐；早期混合原空间与旋转域、提前逆旋转的问题不再作为当前设计描述 |
| KV 读端舍入 | 固定版本 CUDA decode 使用包含 BF16 metadata/减法舍入的路径 | `fp32_metadata`：prefill/decode/MTP 统一 FP32 减乘，再转 BF16 | 有意采用不同数值策略；减少一类附加舍入，但不保证所有模型分数单调提升 |
| 窗口生命周期 | SGLang 使用自己的 HP/INT2 分配、8-token flush 等状态协议 | 保留 vLLM 原生物理页与快照，单次 forward 固定历史 cut；本分支 sink1024/recent2048 | 不是官方分配器的逐步复制；窗口大小相同也不足以证明每步精确/量化集合相同 |
| MTP 与前缀状态 | 被审计官方 mixed-KV decode 路径明确不支持 MTP | 适配原生 MTP、GDN 和前缀状态；draft 使用 identity/零均值 | 属于额外适配范围，需要独立验证状态生命周期，不能直接继承官方该路径证据 |
| 设备内核 | 官方 CUDA/Triton 的 tile、归约与融合策略 | AscendC Cube/Vector、有界 tile 读历史、FP32 softmax/LSE/merge | 不要求跨硬件逐位相同，但必须满足本工程冻结精度合同；性能须按同协议实测 |

其中，CPU FP64 拟合不是模型 CPU 推理回退；当前读端采用 FP32 metadata 也不表示 attention 全部改为 FP32，QK/PV 仍使用 BF16 操作数和 FP32 累加。

### 7.4 目前仍未闭合的差距

**发布参数的复现差距。** 已核验的公开 RotationZoo 快照没有 Qwen3.8 文件，因此官方实际 PT、其采样数据、具体变体与逐头 clip 配方仍未完整确认。这是“缺少参数与证据”，不能改写成“已证明官方使用某种本地没有的配方”。本地 schema 2 与官方某版本文件同样叫 V2，也不意味着格式或参数完全可互换。

**执行与状态语义的差异。** 两端采样后端、拟合后端、KV 生命周期、MTP 和内核归约路线不同。现有公式及人工反例检查能够验证局部行为，但尚不能建立官方 CUDA 与当前 Ascend 全服务逐步数值等价。这些差异需要分别判断；有意的精度政策或原生服务适配不自动等于实现错误。

**模型质量目标仍未完成。** 按截至 2026-11-05 的项目回传，原 AISBench/LongBenchv2 质量 gap 仍未闭合。验收继续使用全 127 题、双方 1024 输出预算、十轮/top3 以及 accuracy/easy/hard/short 四指标。PT 校验通过、局部公式对齐或选择样本答案一致，都不能替代该质量门。当前也没有证据把全部 gap 定量归因于 PT、eigh、clip 或某一项窗口差异。

**性能结论需要独立对照。** INT2 的容量下降是设计收益，但不是“本实现达到官方 CUDA 吞吐”的证据；官方报告与本工程若模型、硬件、窗口、并发和输出协议不同，不能直接比较倍率。本节不新增性能或质量验收结论。

对照依据：[逐头 center 实施记录](official_center_recipe_20261021.md)、[统一旋转域与最终逆旋转](official_math_v4_20261021.md)、[FP32 metadata 政策及反例](fp32_dequant_precision_20261023.md)、[固定版本校准审计](../reports/official_semantics_audit_20261021/calibration_audit.md)。最后一份是修复前审计，其“本地尚无逐头/中心化”结论已被后续 recipe 3 实现更新；本节按当前状态区分了已修复问题与剩余差距。

## 8. 多次生成为什么可能不同

| 操作 | 差异解释 |
| --- | --- |
| 正常启动命中有效缓存 | 复用同一组常量，不重新生成 |
| 同一份原始 capture 重新拟合 | 数学输入相同，但不承诺跨数值环境逐位相同 |
| 重新执行 NPU capture 并拟合 | 原生激活和拟合结果都可能出现数值差异 |

每次拟合会产生新的 `generation_id` 和时间戳，所以**文件 SHA 不同不等于矩阵不同**。固定 shuffle/模型 seed 也不自动保证整个 NPU 与 CPU 数值链 bitwise deterministic。

特征向量还存在符号不唯一问题；重根或近重根的特征子空间对微扰敏感。当前拟合直接使用 eigensolver 的 U，没有显式统一 eigenvector 符号。将它继续与 H 和排列相乘后，不应假定不同合法 U 必然生成逐值相同的 R。

核对差异应分别查看：模型与采样 profile、prompt token hash、rank payload hash、`matrix_sha256`，以及必要的逐张量差异。rank 文件自身也包含元数据，不能仅以文件哈希差异断定激活变了。`matrix_sha256` 用于识别实际变换常量；对冻结参考摘要不一致，当前策略是明显告警，服务仍使用本地有效 PT。

## 9. 生成所需资源

新采样需要 NPU 模型 forward 和 CPU 数据处理；统计及 eigendecomposition 在 CPU 上完成。缓存复用或离线 refit 无需重新跑模型，但生产 prepare 的常量校验仍可能使用 NPU，不能把整个生产入口笼统称为 CPU-only。

PT 成功生成表示采样、拟合和 artifact 校验完成；模型质量需要另行评测。

## 10. 实现定位

- [基础目标配置](../configs/target.json)、[candidate 政策](../tools/serving_variants.py)。
- [准备/缓存/复用样本](../tools/prepare_rotations.py)。
- [校准数据](../tools/calibration_data.py)、[原生校准进程](../tools/calibrate_model_rotations.py)、[worker 采样边界](../oscar_ascend/integration/rotation_capture.py)。
- [FP64 统计、拟合与事务发布](../oscar_ascend/rotation_calibration.py)。
- [artifact 身份、校验与 TP 常量分片](../oscar_ascend/rotations.py)。
- [BF16 runtime 常量准备](../oscar_ascend/runtime.py)、[中心化实现](../oscar_ascend/integration/official_math.py)。
