# docs/ 文档索引与分工

本页是文档总导航，只保留**分工、阅读顺序与分区入口**；各专题详表保留在各自唯一目录，不再重复抄写。策略现状见 [README.md](../README.md#策略现状)，运行与开发契约见 [AGENTS.md](../AGENTS.md)。

## 阅读顺序（按任务）

| 要做什么 | 从哪里开始 |
|---|---|
| 看当前基线、权重与历史对照 | [策略现状与流程图](../README.md#策略现状) → [**`B4060_robust_v2` 主基线与权重总表**](research/b4060_robust_v2_baseline_20261227.md) · [双雷达融合](research/dual_radar_fusion_20261227.md) · [控仓 GPU 深模型](research/cash_deep_gpu_20261227.md) · [现金联合排序](research/cash_joint_rank_20261227.md) · [v2 半年 CNN](research/walkforward_v2_halfyear_results_20261112.md) |
| 判断口径、对比数字与门禁 | [研究口径与验收导航](evidence_guide.md) |
| 查全部研究报告（50 份） | [研究报告总目录](research/AGENTS.md) |
| 查仓位学习结论 | [0017 全候选回放](archive/f3_0017_full_candidate.md) · [七股价量实验](archive/f3_seven_stock_learned_actions.md) · [当前计划](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划) |
| 开发、归一化或查工程结构 | [AGENTS.md](../AGENTS.md) → [归一化规范](per_code_normalization_spec.md) · [工程总图](ENGINE_MAP_2026.md) · [实现问题](implementation_issues.md) |
| 跑实验或复现历史结果 | [研究脚本索引](../scripts/research/README.md#按任务选择入口) · [v2 协议工具链](../scripts/research/v2_pipeline.py) |

## 文档分工（单点事实源）

| 文档 | 唯一职责 | 维护状态 |
|---|---|---|
| [README.md](../README.md) | 项目目标、策略横向对照、核心术语 | 当前 |
| [AGENTS.md](../AGENTS.md) | 安装命令、架构、数据与归一化契约、测试基线 | 当前 |
| [docs/AGENTS.md](AGENTS.md) | 文档维护约定 | 当前 |
| [evidence_guide.md](evidence_guide.md) | 折集、窗口上限、主窗/十只口径、特征代际、费用、正式验收五门禁 | 当前 |
| [per_code_normalization_spec.md](per_code_normalization_spec.md) | P/R/N/G 分组与 `ColumnRule` 唯一事实源 | 活文档 |
| [ENGINE_MAP_2026.md](ENGINE_MAP_2026.md) | 引擎模块地图与 `backtest-core` wheel 版本 | 稳定 |
| [implementation_issues.md](implementation_issues.md) | 已知实现差异与工程限制 | 当前 |
| [prediction_target_and_tree_2026.md](prediction_target_and_tree_2026.md) | 预测目标与树模型收口结论（2026-10） | 稳定结论 |
| [research/AGENTS.md](research/AGENTS.md) | 全部 `docs/research/` 报告分层总目录（AI agent / 详表索引） | 当前 |
| [scripts/research/AGENTS.md](../scripts/research/AGENTS.md) | 研究脚本契约（人类速查见同级 [README.md](../scripts/research/README.md)） | 当前 |
| [artifacts/AGENTS.md](../artifacts/AGENTS.md) | 独立受控主基线权重目录（`artifacts/baseline/b4060_robust_v2/`） | 当前 |

## 其余分区

### 历史专题与快照（保留留档，不据此重启）

| 文档 | 说明 |
|---|---|
| [训练链路快照](../README_TRAINING_CHAIN.md) | 2026-09-01 旧数据路径与冒烟记录；首次运行见 [AGENTS.md](../AGENTS.md#首次检出) |
| [lambda_ablation_20260906.md](lambda_ablation_20260906.md) | λ 消融（已证伪） |
| [loss_ablation_20260905.md](loss_ablation_20260905.md) | 损失函数消融（旧口径已作废） |
| [retail_winrate_research_summary_20260920.md](retail_winrate_research_summary_20260920.md) | 单票胜率研究（已证伪） |
| [full_train_todo.md](full_train_todo.md) | 历史全量训练待办（未启动） |

### `docs/archive/` — 冻结归档（只读）

入口：[000_INDEX.md](archive/000_INDEX.md)（双轨地图与 `F53/H10` 口径）。含 `paper_jkx_2024-2026_seven_routes.md`、`main_2015-2026_prereg_A.md`、`logs_manifest.csv`、`data_contract_F53_H10_adapter.md`，以及 [0017 全候选回放](archive/f3_0017_full_candidate.md)、[七股价量实验](archive/f3_seven_stock_learned_actions.md)、[双弱退出消融](archive/double_weak_exit_prefix.md)。

### `docs/agent/` — 决策理由、交接与历史任务

<details>
<summary>展开 Agent Note、交接文档与问题跟踪</summary>

- **决策理由（`docs/agent/note/`）**：架构/技术决策唯一归属地（规范见 `agent/note/README.md`），路径 `note/{lifecycle}/{class}/yyyy-mm-dd-topic.md`。关键入口包括：`implemented/bug-fix/2026-11-15-dynamic-type-boundaries.md`（动态仓位边界验收）、`implemented/process/2026-11-13-halfyear-frozen-npz-cpu-contract.md`、`implemented/process/2026-11-15-qg-readonly-resource-budget.md`、`implemented/process/2026-11-15-f3-account-resource-budget.md`、`implemented/feature/2026-11-13-four-arm-band10-run.md`、`proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md`、`proposed/feature/2026-11-13-batched-implementation-identity.md`、`proposed/process/2026-11-09-d0-retrain-protocol.md`、`implemented/feature/2026-11-09-st-buy-eligibility-filter.md`、`implemented/bug-fix/2026-11-10-retract-unverified-beta-attribution.md` 等。
- **交接文档（内容不等价，引用须指名）**：
  - [2026-10-31 实验交接](agent/handoff-cnn-experiment-20261031.md) · [2026-11-08 D0 策略交接](agent/handoff-cnn-d0-strategy-20261108.md) · [工程整理交接](agent/handoff-cnn-engineering-consolidation-20261030.md) · [3070 训练交接](agent/handoff-3070-training.md)
  - [2026-11-11 v2 F10 退化门](agent/gate1-f10-pending-start-20261111.md) · [D0 汇总覆盖事故](agent/incident-d0-summary-overwrite-20261109.md)
  - [2026-11-27 纯 F71 交接](agent/handoff-exp-xgb-cnn-blend-20261127.md) · [2026-11-28 纯 F71 对账报告](agent/f71-pastonly-verification-report-20261128.md) · [2026-12-01 纯 F71 独立复现](agent/f71-repro-official-window-20261201.md) · [2026-12-15 v1.4 产物复现 7/10](agent/f71-repro-v14-panel-20261215.md) · [**2026-12-27 `B4060_robust_v2` 后续交接**](agent/handoff-b4060-robust-v2-next-20261227.md) · [**并行探索验收标准**](agent/acceptance-b4060-robust-v2-parallel-20261227.md)
- **问题跟踪**：`agent/issue/20260908_rolling-normalization-export/issue.md`（rolling 导出 P1）。
- **历史任务（只读 `_archive` 后缀，其余已精简入 `task/agent_task_conclusions.md`）**：`task/20261027_staged-order-strategy_archive/`、`task/20261030_2200_workspace-consolidation_archive/`、`task/20261031_1700_test-baseline-drift_archive/`。

</details>

## 已知文档债务

1. 顶部三份已证伪研究（`lambda_ablation`、`loss_ablation`、`retail_winrate_research_summary`）仅作结论留档，不据此重启实验。
