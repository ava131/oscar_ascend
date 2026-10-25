# cannbot 工具链与本工程治理的分工（2026-10-25）

本页回答一个具体问题：install-helper 提供的 cannbot 工作流同样覆盖 AscendC 开发，为什么本工程 AscendC 算子仍以 `oscar_ascend_agent_start.md`/`docs/design.md`/`docs/checklist.md` 与冻结精度合同（`configs/acceptance*.json`）为准。本页只做路由与分工约定，不改变任何源码、算子、配置或验收门；工具安装形态见根 AGENTS.md 2026-10-25 注记。

## 三层分工

| 层 | 载体 | 职责 | 权限边界 |
|---|---|---|---|
| 治理合同（最高优先级） | `oscar_ascend_agent_start.md`（0.4–0.7 铁律、附录 D.4 对照）、`docs/design.md`、`docs/checklist.md`（42 checkpoint）、`configs/acceptance*.json`、`FE0_KERNEL_SHA256`、冻结 argv（`reports/stable_32k_64k_20261015/frozen_launch.json`）、`docs/optimization_ledger.md` | 一切进入 OSCAR 服务路径的设计、实现、验收的唯一裁决 | 不被 cannbot 工作流自身的 stage/门禁/验收口径替代 |
| 知识与工具 | `ascendc-*` skills（API 最佳实践/tiling/同步审计/崩溃与精度排障/性能经验）、`ops-profiling`、`ops-simulator`、`ops-theoretical-performance-estimation`、`ops-code-reviewer`、`ops-precision-standard`、`npu-arch`、`model-infer-*`、`torch-npugraph-ex-*` | 查询式支持：API 用法、性能经验、检视方法、测量口径、服务级优化知识 | 结论只作参考证据与方法论；不产生验收判据，不改冻结合同 |
| 脚手架（原型快速路径） | `ops-direct-invoke`（8 阶段 7 CP 全流程）、`ops-direct-invoke-flash` | 新建隔离/绿地算子原型（如 `csrc/experiments/`）的工程脚手架与提速 | 产物进入服务路径必须过冻结数值门 + D.4 对照段 + 档案引用；不得绕过 |

## 为什么不让 cannbot 工作流接管

1. **生命周期所有权冲突**：ops-direct-invoke / ops-perf-optimize 假定自己拥有整个算子项目生命周期（脚手架→冻结输入→运行目录→自有 stage 门禁→自有验收口径）。本工程已有自己的状态机（checklist 42 checkpoint + ledger 证据索引 + probe 链）。两套并行 = 两个竞争的真值来源、门禁歧义，违反本工程 fail-closed 规则（start.md 0.5）。
2. **档案记忆不可迁移**：start.md 的制度（档案强制引用制、D.4 四问、无回退铁律）是从 `issue1_full_record.md` 173 条真机故障蒸馏而来（含上一版 dequant 6.5s/步的性能崩盘）。cannbot 工作流不知道该档案；放弃自有制度等于删除失败记忆。
3. **冻结合同无对应物**：acceptance 容差测量前冻结、不得事后放宽；fe0 字节冻结集；argv 冻结；timer 不可改；一键交付命令固定。cannbot 的验收由其自身 spec/criteria 过程派生；二者冲突时若以 cannbot 为准即构成事后放宽（0.5-判例 5）。
4. **验收面在系统集成而非算子边界**：MTP/speculative、prefix caching、图捕获/回放、chunked prefill、GDN/FULL 混层、调度器行为——这些 vLLM 语义不在通用算子工作流模型内；start.md §5.0（全局架构/维度联动矩阵/长度标尺）正是为该范围设计。
5. **真机约束**：agent 不连接真机；ops-perf-optimize / ops-profiling 的设备采集阶段本就只能由用户执行，工作流按设计跑不通，只能降级为分析用户回传产物——这正是允许的用法（层 2）。

## 逐插件适用判定（2026-10-25 评估）

已装 6 插件（`scripts/setup_cannbot_tools.sh` 清单）：

| 插件 | 判定 |
|---|---|
| ops-direct-invoke v3.0.0 | 保留：绿地原型脚手架（层 3） |
| ops-direct-invoke-flash | 保留：原型快速路径（层 3）；服务路径内核必须过冻结门 |
| ops-perf-optimize | 保留：性能方法论（层 2）；设备采集阶段由用户真机执行 |
| ops-code-reviewer | 保留：检视方法补充（层 2）；不替代档案引用 + D.4 纪律 |
| model-infer-optimize | 保留：服务级优化知识（层 2） |
| torch-compile | 保留：aclgraph/npugraph_ex 与自定义算子入图支持（层 2） |

未装场景——正确缺席：ops-registry-invoke（含 cannbot 版；本工程 direct-launch 单一路线合同，见 `docs/ascendc_design.md` 单一工程路线与档案 G7/G8）、CAKE/cake、triton-auto-evolve、tilelang2ascendc、triton-op-generator（自动生成类 vs 冻结核集 + 档案治理）、catlass/pypto/tilelang（工具链不符）、hccl-op-generator（无自定义 HCCL 算子）、model-train-precision-diagnose（本工程仅推理）、ascendc-st-design 工作流（aclnn 文档驱动 ST 流程，算子非 aclnn 注册；独立 skill 已在 `.agents/skills/` 可按需查询）。

## 边界判例

| 场景 | 路由 |
|---|---|
| 新建隔离内核原型（`csrc/experiments/` 等） | 可用 ops-direct-invoke / flash 脚手架（层 3） |
| 任何内核/路径进入 OSCAR 服务 | 治理合同裁决：冻结数值门、D.4 对照段、档案引用、checkpoint 登记 |
| 性能优化任务 | 可用 ops-perf-optimize 工作流组织分析；设备采集 = 用户真机；速度结论只认用户回传证据，本地模拟不得宣称 |
| CANNBotDSL 算子（如 cann-recipes-infer 内） | cannbot-dsl-* skills 适用；与本工程 `csrc/` 内核无关 |
| 环境检查 | cannbot-dsl-env-check 的 compile_only 是其自身门禁语义，不属于本工程无回退铁律禁止的降级；本工程 probe 仍 fail-closed（无 NPU 必须失败，不能用 CPU 替代） |

## 已知工具缺陷与运维（2026-10-25 核实）

- install-helper 1.2.4 的 doctor/status/info 目录不含 ops-perf-optimize（上游目录缺口；skills 经软链接实际加载，功能不受影响，勿据 doctor "0 警告"或缺失行误判）。
- model-infer-optimize 的 AGENTS.md 主入口未接线（`.opencode/AGENTS.md` 单槽被 ops-perf-optimize 占用）；其子代理经 `.opencode/agents/` 可用。
- 安装器会覆写根 AGENTS.md（普通覆写或符号链接两种形态）；`scripts/setup_cannbot_tools.sh` 已内置快照恢复、符号链接防护与残留清理；绕过该脚本手工安装后仍须 `git checkout -- AGENTS.md` 恢复。
- `.agents/`、`.opencode/`、`.codex/`、`.cannbot/`、`cann-recipes-infer`、`AGENTS.md.cannbot-*` 均为本地工具（gitignored），经 `scripts/setup_cannbot_tools.sh` 重建。

## 不变项

本页为路由/治理文档：不修改算子、内核、服务配置、验收门或启动参数；不构成任何模型质量、性能或真机验收声明。
