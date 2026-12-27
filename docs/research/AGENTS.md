# `docs/research/AGENTS.md` — 研究报告总目录（AI Agent 入口）

本目录是全部研究报告的**唯一详表索引**（顶层文件名保持不变以保护全仓交叉链接）。面向人类的导航见上级 [docs/README.md](../README.md) 与 [README.md](../../README.md#策略现状)，口径与门禁见 [evidence_guide.md](../evidence_guide.md)。

> 过程性审计与旧计划已于 2026-10-31 精简；下表按**状态与时间**分层归档。

## 1. 当前主基线与核心研究（2026-12）

| 报告 | 核心内容 |
|---|---|
| [b4060_robust_v2_baseline_20261227.md](b4060_robust_v2_baseline_20261227.md) | **`B4060_robust_v2` 主基线总表（28 模型 `6.86 MB`）**：20 选股树（`exp_fix100+hy_fix60`）+ 5 雷达 1 控仓树（`xgb_d2_def_es`）+ 3 雷达 2 现金雷达（`C_attn_lam050`），默认 `cautious_min @ q20→q90→0%`；含本地 `logs/` 权重目录与未解除门禁。 |
| [dual_radar_fusion_20261227.md](dual_radar_fusion_20261227.md) | 无前视双雷达控仓融合（`xgb_d2_def_es × C_attn_lam050 ± gru_l60_2l_h64`，4 格 × 3 档 × 14 折）：`cautious_min` 12 格均 `7.58/10`、`F2..F10` `7.17/9`、`MDD 6.9%`（`q20→0%` `3.7%`）、`F7 +10.4%`、`F13_POST +3.3%`；`r2_c_attn @ q60→0%` 达 4 格均 `8.25/10`。 |
| [cash_deep_gpu_20261227.md](cash_deep_gpu_20261227.md) | 控仓组 GPU 深树（`d2..d8` + `lossguide`）与深度时序网络（`ResMLP/GRU/TCN/Transformer/MultiTask`）全 14 折评估：`xgb_d2_def_es`（早停 + 净化 5 折 OOF 分位）12 格均值 `F13_POST −1.4%`、`F7 +9.1%`、年化 `+29.7%`；`gru_l60_2l_h64` `F11 +15.8%`。 |
| [cash_joint_rank_20261227.md](cash_joint_rank_20261227.md) | 现金（`[CASH]`，1.1% 逆回购）联合排序（Pointwise / Pairwise LTR / 截面自注意力 token）：单模型未胜解耦控仓；`C_attn_lam050` 在 1,505 日上呈三档单调风险信号（`−0.058% / +0.653% / +2.428%`）。 |
| [b4060_robust_upgrade_20261226.md](b4060_robust_upgrade_20261226.md) | 10 种子固定树数 `exp_fix100+hy_fix60`（`depth=5/6 mcw=150 reg_lambda=30`）与 `P_style_idx` 平滑软控仓底线阶梯评估（`50% → 0%`）。 |
| [walkforward_b4060_pit_5215_20261226.md](walkforward_b4060_pit_5215_20261226.md) | 5,215 股 170 维 T+1 PIT 面板构造、合并累计 YTD 财务特征口径与相对流动性过滤回测对照。 |
| [hparam_validation_b4060_20261226.md](hparam_validation_b4060_20261226.md) | 选股树超参数与排序标签稳健性校验（超额为宽高原，3 种子方差大，`mcw=150` 均衡）。 |
| [cash_policy_evaluation_b4060_20261226.md](cash_policy_evaluation_b4060_20261226.md) | 仓位控制规则与 `Z:/prd/` 外生源择时评估（`style_idx × 波动/回撤` 浅层树 13/13 折正 IC）。 |
| [NEXT_EXPERIMENT_PLAN.md](NEXT_EXPERIMENT_PLAN.md) | 学习型仓位动作研究优先级与正式验收前置条件；末尾折叠原 D0 冻结设计。 |

## 2. v2 十折与半年滚动基线（2026-11-09 ~ 11-15）

| 报告 | 核心内容 |
|---|---|
| [walkforward_prereg_v2_20261109.md](walkforward_prereg_v2_20261109.md) | 冻结十折协议与 8/10 门槛（实跑偏离见对应结果报告）。 |
| [v2_halfyear_protocol_plan_20261111.md](v2_halfyear_protocol_plan_20261111.md) | 对比 `expanding` 与 `half_year` 训练窗及首末折样本量预检。 |
| [walkforward_v2_halfyear_results_20261112.md](walkforward_v2_halfyear_results_20261112.md) | 历史 CNN 半年主档基线（账面 `6/10`、归零 `5/10`、#7 `8/10`、#8 `−0.066`、#3 观测账本与局限）。 |
| [walkforward_v2_results_20261110.md](walkforward_v2_results_20261110.md) | v2 多年扩展训练十折账面结果（`6/10`）与五年跨折连续账户（`+89.20%`）。 |
| [halfyear_gate1_f1_20261113.md](halfyear_gate1_f1_20261113.md) | 半年 F1 `batched_v2` 退化门：单折与固定 `target` 逐日净值、成交、意图一致。 |
| [halfyear_four_arm_f1_band10_20261114.md](halfyear_four_arm_f1_band10_20261114.md) | v2 半年 F1 固定分批四臂（固定/只分买/只分卖/双侧分批）。 |
| [halfyear_four_arm_band10_results_20261114.md](halfyear_four_arm_band10_results_20261114.md) | 固定分批十折结果（A/B `6/10`、C/D `5/10`）及动态仓位 K3 退役结论。 |
| [dynamic_position_study.md](dynamic_position_study.md) | 已退役动态仓位 K3 历史协议与证据索引。 |
| [causality_audit_v2_20261109.md](causality_audit_v2_20261109.md) | v2 链路因果检查（源数据时点可得性未核实）。 |
| [causality_audit_half_year_20261112.md](causality_audit_half_year_20261112.md) | 半年折切分与窗口身份核对。 |
| [causal_boundary_probe.md](causal_boundary_probe.md) | F80 合成因果边界探针结果与范围。 |

## 3. 稳定性、门禁与专项诊断（2026-11-04 ~ 11-12）

| 主题 | 报告与摘要 |
|---|---|
| 参数与网格稳定性 | [grid18_param_stability_20261111.md](grid18_param_stability_20261111.md)（v2 扩展 18 点最高 `6/10`） · [grid1_stability_prereg_20261111.md](grid1_stability_prereg_20261111.md) · [grid1_stability_results_20261111.md](grid1_stability_results_20261111.md)（F1/F10 种子与 dropout 六扰动，两项翻号） · [grid_stability_20261108.md](grid_stability_20261108.md)（D0 18 点最高 `6/8`） · [stability_and_loss_20261104.md](stability_and_loss_20261104.md)（稳定性判据适配性与 F1/F5 亏损归因） |
| 种子与头部 | [seed_top10_overlap_20261111.md](seed_top10_overlap_20261111.md)（F10 候选重合度低） · [seed_robustness_20261108.md](seed_robustness_20261108.md)（D0 F1/F5 双种子） · [seed_robustness_20261104.md](seed_robustness_20261104.md)（仅 F5/F8，不代表八折） · [head_diagnosis_20261108.md](head_diagnosis_20261108.md)（头部信号未达对照训练门槛） |
| 税务、占用与归因 | [tax_upper_bound_20261111.md](tax_upper_bound_20261111.md)（固定路径静态扣 20% 股息税判定不变） · [c3_occupancy_union_20261111.md](c3_occupancy_union_20261111.md)（旧 expanding F10 单折占用复核） · [failure_mode_split_20261111.md](failure_mode_split_20261111.md)（区分绝对亏损与跑输基准） · [weight_drift_20261108.md](weight_drift_20261108.md)（偏离主要在建仓时形成） |
| E 组与残差/防御 | [e_group_results_20261107.md](e_group_results_20261107.md)（D0 八折四组未晋级） · [e_residual_feasibility_20261111.md](e_residual_feasibility_20261111.md)（`TOT_SHARE` 日级一致性核验，原 probe 脚本丢失） · [e_residual_signal_diagnostic_20261111.md](e_residual_signal_diagnostic_20261111.md)（规模+流动性残差化 IC 0.0885→0.0529/0.0653，描述性负向，暂缓账户回测） · [e1_defensive_filter_signal_diagnostic_20261111.md](e1_defensive_filter_signal_diagnostic_20261111.md)（U0/UD 防御子集信号混合） |
| 已证伪/退役变体 | [beta_labelmode_diag_prereg_20261110.md](beta_labelmode_diag_prereg_20261110.md) · [beta_labelmode_diag_results_20261111.md](beta_labelmode_diag_results_20261111.md)（低 beta 假设未获支持，均 `0/3`） · [entry_budget_fixed_nav_20261108.md](entry_budget_fixed_nav_20261108.md)（固定 NAV 预算 `5/8` 已退役） · [par_value_filter_20261108.md](par_value_filter_20261108.md)（面值过滤四口径均 `5/8` 已退役） · [vol_target_20261104.md](vol_target_20261104.md)（波动率目标仓位已证伪） |
| 资产、门禁与性能 | [asset_inventory_20261105.md](asset_inventory_20261105.md)（输入资产盘点） · [source_causality_audit_20261105.md](source_causality_audit_20261105.md)（源数据因果性审计） · [account_audit_20261105.md](account_audit_20261105.md)（D1–D8 缺陷与记账闭合） · [state_gate_20261105.md](state_gate_20261105.md)（稀疏 `history_status` 门禁） · [industry_pit_audit_20261105.md](industry_pit_audit_20261105.md)（申万 2021 回填至 1999） · [perf_profile_20261104.md](perf_profile_20261104.md)（批量 1024 / 4 workers 吞吐 3.4×） |

## 4. D0 历史八折滚动与账户诊断（2026-11-01 ~ 11-08）

| 主题 | 报告与摘要 |
|---|---|
| 总览与协议 | [FINAL_STATUS_20261108.md](FINAL_STATUS_20261108.md)（历史状态与失败变体） · [EXPERIMENTS_OVERVIEW.md](EXPERIMENTS_OVERVIEW.md)（早期八折代理口径总览） · [walkforward_prereg_20261101.md](walkforward_prereg_20261101.md)（门槛 `7/8`） · [causality_audit_20261101.md](causality_audit_20261101.md) · [data_boundary_20261101.md](data_boundary_20261101.md)（`26c3db036a26` 边界） · [walkforward_validation_20261102.md](walkforward_validation_20261102.md)（**已作废**，旧基准少计 77 天） · [walkforward_review_20261104.md](walkforward_review_20261104.md) · [walkforward_evidence_20261104.md](walkforward_evidence_20261104.md) · [walkforward_t1_20261104.md](walkforward_t1_20261104.md) |
| 完整日历与门禁 | [d0_halfyear_20261106.md](d0_halfyear_20261106.md)（半年训练基线，含 F6 三口径分解） · [d0_gate_table_20261106.md](d0_gate_table_20261106.md)（六项门禁表） · [d0_fullcalendar_20261106.md](d0_fullcalendar_20261106.md)（完整日历权威口径） · [isolated_equity_exposure_20261106.md](isolated_equity_exposure_20261106.md)（58 条隔离权益核查无暴露） |
| 账户拆解 | [d0_account_diagnosis_20261106.md](d0_account_diagnosis_20261106.md)（退市终值/分段收益/执行拖累主报告） · [d0_daily_exposure_20261106.md](d0_daily_exposure_20261106.md)（`85.99%/8.29%/5.72%` 三分拆） · [d0_portfolio_bridge_20261106.md](d0_portfolio_bridge_20261106.md)（577 笔买入 rank 全 ≤10） · [d0_pnl_bridge_20261106.md](d0_pnl_bridge_20261106.md)（利润桥接未解释 `0.00`） · [d0_f8_residual_20261106.md](d0_f8_residual_20261106.md)（`301255.SZ` 除权=卖出日残差） · [d0_targetsize_verify_20261106.md](d0_targetsize_verify_20261106.md)（差异全来自退出阈值） · [d0_f56_rootcause_20261107.md](d0_f56_rootcause_20261107.md)（F5/F6 失败描述性根因） |
| 单折与置换 | [f1_execution_attribution_20261106.md](f1_execution_attribution_20261106.md)（原价/费率/清算三组对照） · [f6_identity_check_20261106.md](f6_identity_check_20261106.md)（F6 身份一致） · [f6_window_gap_20261106.md](f6_window_gap_20261106.md)（缺口段沪深300 `+26.10%`） · [d0_permutation_pilot_20261107.md](d0_permutation_pilot_20261107.md) · [d0_permutation_formal_20261107.md](d0_permutation_formal_20261107.md)（80 条置换：真实 `+6.27%` vs 置换 `+2.44%`） |

## 5. 工作树整合与早期归档（2026-10 ~ 11-24）

- 2026-11-24 多工作树整合（29 树）：[20261124_worktree_research.md](20261124_worktree_research.md)（交付导航） · [20261124_worktree_research_digest.md](20261124_worktree_research_digest.md)（结论摘要） · [逐文件清单](20261124_worktree_research_manifest.csv)
- 2026-10 交付与邻域：[final_delivery_20261030.md](final_delivery_20261030.md) · [neighborhood_validation_20261031.md](neighborhood_validation_20261031.md)（旧 F60 历史参照）
- 子目录：[`20261026/`](20261026/)（三天工程过程文档与 `source_drafts/`） · [`review_20261030/`](review_20261030/README.md)（工程整理、审计与评审答卷） · [`worktree_consolidation_20261030/`](worktree_consolidation_20261030/README.md)（CA 整合索引）
