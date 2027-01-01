# `docs/research/AGENTS.md` — 研究报告总目录（AI Agent 入口）

本目录是全部研究报告的**唯一详表索引**（顶层文件名保持不变以保护全仓交叉链接）。面向人类的导航见上级 [docs/README.md](../README.md) 与 [README.md](../../README.md#策略现状)，口径与门禁见 [evidence_guide.md](../evidence_guide.md)。

> 过程性审计与旧计划已于 2026-10-31 精简；下表按**状态与时间**分层归档。

## 1. 当前主基线与核心研究（2026-12）

| 报告 | 核心内容 |
|---|---|
| [b4060_robust_v2_baseline_20261227.md](b4060_robust_v2_baseline_20261227.md) | **`B4060_robust_v2` 主基线总表（28 模型 `6.86 MB`，`artifacts/baseline/b4060_robust_v2/`）**：20 选股树（`exp_fix100+hy_fix60`）+ 5 雷达 1 控仓树（`xgb_d2_def_es`）+ 3 雷达 2 现金雷达（`C_attn_lam050`），默认 `cautious_min @ q20→q90→0%`；含权重目录与未解除门禁。 |
| [snap_f1_full_5206_20270101.md](snap_f1_full_5206_20270101.md) | **`F9+` 快照增强全市场 5,206 股归档与冻结候选 `F1_rg_fs_v1`**（`artifacts/candidates/f1_rg_fs_v1/`，紧凑 JSON [result](snap_f1_full_5206_20270101_result.json)）：汇总 `DAILY_ONLY_CHIP` 5,215 股对照（`保留作对照`）、`F1_min_ready` 消融与 80 新股 OOS、`corporate_action_context.py` 索引修复（直接 `118×` / 真实 `F10` 无提速）、固定比例与双雷达硬门控对比、以及自由尺度滚动联合回归 `rg_fs_all_w30/w60`（`radar_mean12` `+32.9%/+30.9%`、`F12m 13.3%`、`worst −0.8%`、离线 T10 IC `+0.0439`）。 |
| [daily_blindspot_5215_20270102.md](daily_blindspot_5215_20270102.md) | **全市场 5,215 股「日线盲点 #1 + #2 + #3」及 310 列 `b4060_v2` 归档**（紧凑 JSON [result](daily_blindspot_5215_20270102_result.json)，`3.10 GB` 原始产物已删）：真 VWAP/涨跌停/路径 45 列、`rank:ndcg` 与 Top-10% 重排、同业分桶/Beta/残差/特质波 77 列 + 交互 18 列；全 14 折真实回测 `radar_mean` 无一胜 `base_only`（`10.75/14, +24.3%, Sh +1.23` vs `b20_raw +14.9%`, `b20_all_d5 +13.2%`, `v2_only +23.0%`；`parity=0.0, stale=0`），`F11` 4 袋对齐 Pearson `0.99664`；判定**证伪放弃**。 |
| [dual_radar_fusion_20261227.md](dual_radar_fusion_20261227.md) | 无前视双雷达控仓融合（`xgb_d2_def_es × C_attn_lam050 ± gru_l60_2l_h64`，4 格 × 3 档 × 14 折）：`cautious_min` 12 格均 `7.58/10`、`F2..F10` `7.17/9`、`MDD 6.9%`（`q20→0%` `3.7%`）、`F7 +10.4%`、`F13_POST +3.3%`；`r2_c_attn @ q60→0%` 达 4 格均 `8.25/10`。 |
| [substrategy_lowcorr_20261227.md](substrategy_lowcorr_20261227.md) | 低相关指数/红利/低波副策略（10 只红利低波指数月度调仓，EW / 前 2 风险调整动量 / MA200 趋势过滤；价格指数口径）：与 `B4060_robust_v2` 全 14 折日收益池化 Pearson `0.088–0.369`、Spearman `0.183–0.369`（目标 `<0.4` 达成），但 70/80/90% 固定比例组合未改善 Sharpe/回撤、公平现金对照不劣，判定 `证伪放弃`；基线 112 条真实回测曲线逐位校验 `max_diff=0.0`。 |
| [selection_multihorizon_20261227.md](selection_multihorizon_20261227.md) | 多周期选股融合（`H20 cap=2000, 3 seeds` 与 `H10 10-seed` 按 `0.5/0.5` 融合 `fd_h10h20`）：`F1/F7/F10` 三折离线早停门未过（`F1` ΔIC `−0.0006`、`F10` ΔIC `−0.00245`，换手三折均值 `−13.2%`、相关度 `0.974`），判定**证伪放弃**，未进入真实回测。 |
| [cash_deep_gpu_20261227.md](cash_deep_gpu_20261227.md) | 控仓组 GPU 深树（`d2..d8` + `lossguide`）与深度时序网络（`ResMLP/GRU/TCN/Transformer/MultiTask`）全 14 折评估：`xgb_d2_def_es`（早停 + 净化 5 折 OOF 分位）12 格均值 `F13_POST −1.4%`、`F7 +9.1%`、年化 `+29.7%`；`gru_l60_2l_h64` `F11 +15.8%`。 |
| [cash_joint_rank_20261227.md](cash_joint_rank_20261227.md) | 现金（`[CASH]`，1.1% 逆回购）联合排序（Pointwise / Pairwise LTR / 截面自注意力 token）：单模型未胜解耦控仓；`C_attn_lam050` 在 1,505 日上呈三档单调风险信号（`−0.058% / +0.653% / +2.428%`）。 |
| [b4060_robust_upgrade_20261226.md](b4060_robust_upgrade_20261226.md) | 10 种子固定树数 `exp_fix100+hy_fix60`（`depth=5/6 mcw=150 reg_lambda=30`）与 `P_style_idx` 平滑软控仓底线阶梯评估（`50% → 0%`）。 |
| [walkforward_b4060_pit_5215_20261226.md](walkforward_b4060_pit_5215_20261226.md) | 5,215 股 170 维 T+1 PIT 面板构造、合并累计 YTD 财务特征口径与相对流动性过滤回测对照。 |
| [hparam_validation_b4060_20261226.md](hparam_validation_b4060_20261226.md) | 选股树超参数与排序标签稳健性校验（超额为宽高原，3 种子方差大，`mcw=150` 均衡）。 |
| [cash_policy_evaluation_b4060_20261226.md](cash_policy_evaluation_b4060_20261226.md) | 仓位控制规则与 `Z:/prd/` 外生源择时评估（`style_idx × 波动/回撤` 浅层树 13/13 折正 IC）。 |
| [NEXT_EXPERIMENT_PLAN.md](NEXT_EXPERIMENT_PLAN.md) | 学习型仓位动作研究优先级与正式验收前置条件；末尾折叠原 D0 冻结设计。 |
| [p4_gates_boundary_20261227.md](p4_gates_boundary_20261227.md) | P4 门禁闭合与边界核验：持股期差别化股息税数据缺口、F12 `open=0.0` 单行停牌异常、`#8` 阈值稳定性诊断、快照限价 400 股抽样/全市场交叉核验与 18 条 touch 核验、外生源盘点；唯一判定 `数据或环境阻塞`。 |
| [p3_f6_backtest_speedup_20261227.md](p3_f6_backtest_speedup_20261227.md) | `4–9 月` 除权季回测提速（零语义缓存 raw execution states / 公司行动按日预索引）：F6 全 124 臂 17.77 分钟（约 4.0×），全 14 折方案 A 224 臂逐字段 `max_diff=0.0`、`stale=0`；判定 `晋级可合并`。 |
| [p0_radar2_train_oof_20261227.md](p0_radar2_train_oof_20261227.md) | 雷达 2 `C_attn_lam050` 训练期扩窗 OOF 分位（10 块 2017–2026、2,235 天，候选 manifest `artifacts/candidates/b4060_robust_v2_oof/`）：消除测试折分布依赖，默认档 `q20→0%` 均仓 `23.5%`、MDD `2.7%`、`F13_POST +0.9%`，均衡档 `8.25/10`；判定 `保留作对照`（生产基线未改）。 |
| [p1_shadow_inference_ledger_20261227.md](p1_shadow_inference_ledger_20261227.md) | `B4060_robust_v2` 日度前瞻影子推理与台账脚本：29 项 SHA-256 一键校验、`2026-12-18` 自检复现 `0.9684/1.0/0.9842`、前 10 候选/双雷达/影子 GRU 台账与幂等 fail-closed；判定 `晋级可合并`（无 2026-12-18 后真前瞻数据）。 |
| [p2_hard_risk_closeout_20261227.md](p2_hard_risk_closeout_20261227.md) | 账户级最大回撤熔断对照（`dd08_cd20_half_reset` 全 14×4×3）：默认档 F7/F12 MDD 降 `6.3/8.7pp` 但 F8 反弹踏空 `18.5pp`、均衡档通过降 1 折且 F13_POST 转负；判定 `保留作对照` 未晋级。 |
| [def_corr_cluster_20261227.md](def_corr_cluster_20261227.md) | 无前视过去 60/120 日收益相关性平均连接聚类同簇持仓上限（cap `2/3`，阈值 `0.45`）14 折快筛：F7 MDD 最多降 `4.9pp`、F8 反弹踏空 `20–26pp`、年化降 `5.6–9.8pp` 且 1 臂 `stale=1`；判定 `证伪放弃`。 |
| [snapshot_probe_500_20261227.md](snapshot_probe_500_20261227.md) | `Z:\dev\snapshot` 400 股五档日频聚合探针（F8–OOD_1M）：close-to-close 过门特征在可执行 open-to-open 口径失效（`close_auction_obi H1_cc 0.02854` vs `H1_oo 0.00666`），不启动全市场 400GB；附全市场 5,291 股限价列与 `history_status` 交叉核验；判定 `证伪放弃`。 |
| [selection_hetero_fusion_20261227.md](selection_hetero_fusion_20261227.md) | 干净 170 维 PIT 面板 PyTorch ResMLP 与 XGBoost 选股融合（相关度 `0.689`，全 14 折 RankIC `w20 0.13482` vs `0.13204`）：F12 MDD 降 `6.8pp`、OOD_1M `+17.1%`，但 C 晋级门 `0/4` 硬指标通过且 F7/F13 尾部恶化；判定 `保留作对照`。 |
| [b4060_parallel_closeout_20261227.md](b4060_parallel_closeout_20261227.md) | 并行支线收尾汇总：11 条支线唯一判定、关键数字、报告与集成 commit 总表，及统一未解除门禁/校验。 |
| [b4060_failed_tracks_archive_20261227.md](b4060_failed_tracks_archive_20261227.md) | 非晋级/证伪/阻塞支线存档：关键结论、中间过程（预注册门槛、初筛、早停、对账数字）、归档文件索引与日志清理说明。 |
| [capacity_execution_20261227.md](capacity_execution_20261227.md) | 容量/执行成本/空仓 1.1% 逆回购/温和波动率倒数加权（全 14 折×4 格；基线 224 臂 `max_diff=4.44e-16`）：低仓档计息 `+0.868pp` vs 均衡 `+0.579pp`；加权 `7.58→7.42` 证伪；5M 可接受、20M 原生开始失守、`p_cap≤2%`/T+2/往返滑点 0.5% 显著侵蚀、最坏组合基本失效；极端 `p_cap1%` 3 臂 `stale=1` 披露；整体 `保留作对照`。 |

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
| 参数与网格稳定性 | [grid18_param_stability_20261111.md](grid18_param_stability_20261111.md)（v2 扩展 18 点最高 `6/10`） · [grid1_stability_prereg_20261111.md](grid1_stability_prereg_20261111.md) · [grid1_stability_results_20261111.md](grid1_stability_results_20261111.md)（F1/F10 种子与 dropout 六扰动，两项翻号） |
| 种子 | [seed_top10_overlap_20261111.md](seed_top10_overlap_20261111.md)（F10 候选重合度低） |
| 税务、占用与归因 | [tax_upper_bound_20261111.md](tax_upper_bound_20261111.md)（固定路径静态扣 20% 股息税判定不变） · [c3_occupancy_union_20261111.md](c3_occupancy_union_20261111.md)（旧 expanding F10 单折占用复核） · [failure_mode_split_20261111.md](failure_mode_split_20261111.md)（区分绝对亏损与跑输基准） |
| 残差与防御 | [e_residual_feasibility_20261111.md](e_residual_feasibility_20261111.md)（`TOT_SHARE` 日级一致性核验） · [e_residual_signal_diagnostic_20261111.md](e_residual_signal_diagnostic_20261111.md)（规模+流动性残差化 IC 0.0885→0.0529/0.0653，描述性负向） · [e1_defensive_filter_signal_diagnostic_20261111.md](e1_defensive_filter_signal_diagnostic_20261111.md)（U0/UD 防御子集信号混合） |
| 阴性对照 | [beta_labelmode_diag_prereg_20261110.md](beta_labelmode_diag_prereg_20261110.md) · [beta_labelmode_diag_results_20261111.md](beta_labelmode_diag_results_20261111.md)（低 beta 假设未获支持，均 `0/3`） · [vol_target_20261104.md](vol_target_20261104.md)（波动率目标仓位已证伪） |
| 门禁与性能 | [state_gate_20261105.md](state_gate_20261105.md)（稀疏 `history_status` 门禁） · [industry_pit_audit_20261105.md](industry_pit_audit_20261105.md)（申万 2021 回填至 1999） · [perf_profile_20261104.md](perf_profile_20261104.md)（批量 1024 / 4 workers 吞吐 3.4×） |

## 4. D0 历史八折核心留档（2026-11-01 ~ 11-08）

| 主题 | 报告与摘要 |
|---|---|
| 总览与协议 | [FINAL_STATUS_20261108.md](FINAL_STATUS_20261108.md)（历史状态与阴性对照汇总） · [EXPERIMENTS_OVERVIEW.md](EXPERIMENTS_OVERVIEW.md)（早期八折代理口径总览） · [walkforward_prereg_20261101.md](walkforward_prereg_20261101.md)（门槛 `7/8`） · [data_boundary_20261101.md](data_boundary_20261101.md)（`26c3db036a26` 边界） · [walkforward_t1_20261104.md](walkforward_t1_20261104.md) |
| 基线与门禁 | [d0_halfyear_20261106.md](d0_halfyear_20261106.md)（半年训练基线，含 F6 三口径分解） · [d0_gate_table_20261106.md](d0_gate_table_20261106.md)（六项门禁表） |
| 单折与置换 | [f1_execution_attribution_20261106.md](f1_execution_attribution_20261106.md)（原价/费率/清算三组对照） · [f6_window_gap_20261106.md](f6_window_gap_20261106.md)（缺口段沪深300 `+26.10%`） · [d0_permutation_formal_20261107.md](d0_permutation_formal_20261107.md)（80 条置换：真实 `+6.27%` vs 置换 `+2.44%`） |

## 5. 工作树整合与早期归档（2026-10 ~ 11-24）

- 2026-11-24 多工作树整合（29 树）：[20261124_worktree_research.md](20261124_worktree_research.md)（交付导航） · [20261124_worktree_research_digest.md](20261124_worktree_research_digest.md)（结论摘要） · [逐文件清单](20261124_worktree_research_manifest.csv)
- 2026-10 交付与邻域：[final_delivery_20261030.md](final_delivery_20261030.md) · [neighborhood_validation_20261031.md](neighborhood_validation_20261031.md)（旧 F60 历史参照）
