# docs/archive — 历史归档（2026-10-25）

以下文档与当前工作不再有入链引用（全仓grep核实，2026-10-25），按证据保留原则整体移入本目录；内容未做任何修改，git 历史（`git log --follow`）保留完整溯源。`docs/optimization_ledger.md` 2026-10-25 条目为本次归档的索引记录。注意：文内相对链接按原 `docs/` 位置书写（如 `../reports/`），在本目录下不再解析，溯源请按原路径或 git 历史读取。

| 文件 | 主题 | 归档原因 |
|---|---|---|
| `innovation_competition_idea.md` | 竞赛材料 | 竞赛写作稿，无工程职责，无入链 |
| `release_candidate_20261012.md` | 旧120请求轮次 | 已由 2026-10-15 stable 基底（`stable_optimization_20261015.md`）取代 |
| `current_dequant_unpack32_audit.md` | 旧decode解包审计 | 逐行同步与512B行stride机制被已验证decode机制替代（文内自标） |
| `nz_value_transpose_layout_20261010.md` | Vᵀ-NZ布局设计 | 实测 -7.67% 回归，退出组合（裁定见 `quant_dequant_next_decision_20261011.md`） |
| `attention_dtype_stage_map_20261016.md` | dtype阶段图 rev2 | 自修订rev2后从未被引用；BF16链现行口径见 `official_math_v4_20261021.md` |
| `bf16_ub_fix_20261016.md` | BF16 UB越界修复 | 证据存于 `reports/bf16_ub_fix_20261016/` 与档案#164，本文无入链 |
| `integration_review.md` | 2026-09-22 集成评审 | 评审发现已于当时修复；readiness前置审计一条已被2026-09-22用户要求取代 |
| `aisbench_stable.md` | aisbench-stable分支策略 | 策略已并入根 AGENTS.md；行为由 `tests/test_aisbench_stable_policy.py` 强制 |
