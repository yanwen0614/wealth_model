# `docs/research/` 研究报告总目录

本目录保留全部历史与当前研究报告（不移动既有顶层文件名，以保护仓库内交叉链接）。按状态与时间分层导航；全仓入口见 [docs/README.md](../README.md) 与 [README.md](../../README.md#策略现状)。

## 1. 当前有效与最新候选（2026-12）

- [walkforward_b4060_pit_5215_20261226.md](walkforward_b4060_pit_5215_20261226.md) — 5,215 股 170 维 T+1 PIT XGBoost + 相对流动性过滤（`B4060_p10`）336 次压力回测与 OOD 验证（含 `60c7b7b` ~60× 提速说明）。
- [NEXT_EXPERIMENT_PLAN.md](NEXT_EXPERIMENT_PLAN.md) — 学习型仓位动作计划、正式验收前置条件与原 D0 冻结设计。

## 2. v2 十折与半年滚动基线（2026-11-09 ~ 11-15）

- 协议与计划：[walkforward_prereg_v2_20261109.md](walkforward_prereg_v2_20261109.md) · [v2_halfyear_protocol_plan_20261111.md](v2_halfyear_protocol_plan_20261111.md) · [dynamic_position_study.md](dynamic_position_study.md)
- 结果报告：[walkforward_v2_halfyear_results_20261112.md](walkforward_v2_halfyear_results_20261112.md) · [walkforward_v2_results_20261110.md](walkforward_v2_results_20261110.md) · [halfyear_gate1_f1_20261113.md](halfyear_gate1_f1_20261113.md) · [halfyear_four_arm_f1_band10_20261114.md](halfyear_four_arm_f1_band10_20261114.md) · [halfyear_four_arm_band10_results_20261114.md](halfyear_four_arm_band10_results_20261114.md)
- 因果审计：[causality_audit_v2_20261109.md](causality_audit_v2_20261109.md) · [causality_audit_half_year_20261112.md](causality_audit_half_year_20261112.md) · [causal_boundary_probe.md](causal_boundary_probe.md)

## 3. 稳定性、门禁与专项诊断（2026-11-04 ~ 11-12）

- 稳定性与网格：[grid18_param_stability_20261111.md](grid18_param_stability_20261111.md) · [grid1_stability_prereg_20261111.md](grid1_stability_prereg_20261111.md) · [grid1_stability_results_20261111.md](grid1_stability_results_20261111.md) · [grid_stability_20261108.md](grid_stability_20261108.md) · [stability_and_loss_20261104.md](stability_and_loss_20261104.md)
- 种子与头部：[seed_top10_overlap_20261111.md](seed_top10_overlap_20261111.md) · [seed_robustness_20261108.md](seed_robustness_20261108.md) · [seed_robustness_20261104.md](seed_robustness_20261104.md) · [head_diagnosis_20261108.md](head_diagnosis_20261108.md)
- 税务、占用与失败归因：[tax_upper_bound_20261111.md](tax_upper_bound_20261111.md) · [c3_occupancy_union_20261111.md](c3_occupancy_union_20261111.md) · [failure_mode_split_20261111.md](failure_mode_split_20261111.md) · [weight_drift_20261108.md](weight_drift_20261108.md)
- E 组与残差/防御诊断：[e_group_results_20261107.md](e_group_results_20261107.md) · [e_residual_feasibility_20261111.md](e_residual_feasibility_20261111.md) · [e_residual_signal_diagnostic_20261111.md](e_residual_signal_diagnostic_20261111.md) · [e1_defensive_filter_signal_diagnostic_20261111.md](e1_defensive_filter_signal_diagnostic_20261111.md)
- 已证伪/退役变体：[beta_labelmode_diag_prereg_20261110.md](beta_labelmode_diag_prereg_20261110.md) · [beta_labelmode_diag_results_20261111.md](beta_labelmode_diag_results_20261111.md) · [entry_budget_fixed_nav_20261108.md](entry_budget_fixed_nav_20261108.md) · [par_value_filter_20261108.md](par_value_filter_20261108.md) · [vol_target_20261104.md](vol_target_20261104.md)
- 数据、状态门禁与性能：[asset_inventory_20261105.md](asset_inventory_20261105.md) · [source_causality_audit_20261105.md](source_causality_audit_20261105.md) · [account_audit_20261105.md](account_audit_20261105.md) · [state_gate_20261105.md](state_gate_20261105.md) · [industry_pit_audit_20261105.md](industry_pit_audit_20261105.md) · [perf_profile_20261104.md](perf_profile_20261104.md)

## 4. D0 历史八折滚动与账户诊断（2026-11-01 ~ 11-08）

- 汇总与协议：[FINAL_STATUS_20261108.md](FINAL_STATUS_20261108.md) · [EXPERIMENTS_OVERVIEW.md](EXPERIMENTS_OVERVIEW.md) · [walkforward_prereg_20261101.md](walkforward_prereg_20261101.md) · [causality_audit_20261101.md](causality_audit_20261101.md) · [data_boundary_20261101.md](data_boundary_20261101.md) · [walkforward_validation_20261102.md](walkforward_validation_20261102.md)（已作废） · [walkforward_review_20261104.md](walkforward_review_20261104.md) · [walkforward_evidence_20261104.md](walkforward_evidence_20261104.md) · [walkforward_t1_20261104.md](walkforward_t1_20261104.md)
- 完整日历、门禁与账户拆解：[d0_halfyear_20261106.md](d0_halfyear_20261106.md) · [d0_gate_table_20261106.md](d0_gate_table_20261106.md) · [d0_fullcalendar_20261106.md](d0_fullcalendar_20261106.md) · [isolated_equity_exposure_20261106.md](isolated_equity_exposure_20261106.md) · [d0_account_diagnosis_20261106.md](d0_account_diagnosis_20261106.md) · [d0_daily_exposure_20261106.md](d0_daily_exposure_20261106.md) · [d0_portfolio_bridge_20261106.md](d0_portfolio_bridge_20261106.md) · [d0_pnl_bridge_20261106.md](d0_pnl_bridge_20261106.md) · [d0_f8_residual_20261106.md](d0_f8_residual_20261106.md) · [d0_targetsize_verify_20261106.md](d0_targetsize_verify_20261106.md) · [d0_f56_rootcause_20261107.md](d0_f56_rootcause_20261107.md)
- 单折与置换核查：[f1_execution_attribution_20261106.md](f1_execution_attribution_20261106.md) · [f6_identity_check_20261106.md](f6_identity_check_20261106.md) · [f6_window_gap_20261106.md](f6_window_gap_20261106.md) · [d0_permutation_pilot_20261107.md](d0_permutation_pilot_20261107.md) · [d0_permutation_formal_20261107.md](d0_permutation_formal_20261107.md)

## 5. 工作树整合与早期归档（2026-10 ~ 11-24）

- 2026-11-24 多工作树整合：[20261124_worktree_research.md](20261124_worktree_research.md) · [20261124_worktree_research_digest.md](20261124_worktree_research_digest.md)（29 树结论摘要）
- 2026-10 交付与邻域验证：[final_delivery_20261030.md](final_delivery_20261030.md) · [neighborhood_validation_20261031.md](neighborhood_validation_20261031.md)
- 归档子目录：
  - [`20261026/`](20261026/)（40 份三天工程过程文档与 `source_drafts/`）
  - [`review_20261030/`](review_20261030/README.md)（11 份工程整理与审计记录）
  - [`worktree_consolidation_20261030/`](worktree_consolidation_20261030/README.md)（整合索引）
