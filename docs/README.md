# docs/ 文档索引与阅读顺序

项目目标、基线策略、收益范围和正式验收状态集中在根 README。[策略现状](../README.md#策略现状) · [当前实验计划](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划) · [研究脚本](../scripts/research/README.md)

用[研究口径与验收导航](evidence_guide.md)查 D0、v2 两种训练窗和固定分批的关系，以及费用和门禁。用[输入维度](per_code_normalization_spec.md#输入维度)查默认特征、显式配置与旧 schema。

## 阅读顺序建议

| 要做什么 | 从这里开始 |
|---|---|
| 了解项目和结果 | [策略现状](../README.md#策略现状) → [半年逐折结果](research/walkforward_v2_halfyear_results_20261112.md) |
| 查仓位学习结论 | [0017 全候选回放](archive/f3_0017_full_candidate.md) · [独立七股对照](archive/f3_seven_stock_learned_actions.md) · [F3 当前进度](research/NEXT_EXPERIMENT_PLAN.md#v2-f3-已完成到哪里) |
| 运行或开发 | [运行契约](../AGENTS.md) → [归一化规范](per_code_normalization_spec.md) · [工程总图](ENGINE_MAP_2026.md) |
| 核查已知实现问题 | [实现差异与已知限制](implementation_issues.md) |
| 准备新实验 | [当前计划与依赖](research/NEXT_EXPERIMENT_PLAN.md#运行依赖与并行工作) → [脚本入口](../scripts/research/README.md#按任务选择入口) · [验收口径](evidence_guide.md) |

## 附录：文件索引

<details>
<summary>展开专题、研究报告与历史档案</summary>

## 根级文档

| 文件 | 作用 | 维护状态 |
|---|---|---|
| [AGENTS.md](../AGENTS.md) | 命令、架构与数据契约 | 当前 |
| [README.md](../README.md) | 项目目标与策略状态 | 当前 |
| [训练链路快照](../README_TRAINING_CHAIN.md) | 旧数据路径、命令和冒烟记录 | 历史参照，首次运行见 [AGENTS.md](../AGENTS.md#首次检出) |
| [docs/AGENTS.md](AGENTS.md) | 文档维护约定 | 当前 |

## `docs/research/` — 研究结论

2026-11-24 多 worktree 探索研究的交付导航与采集时 SHA-256 清单见[研究索引](research/20261124_worktree_research.md)和[逐文件清单](research/20261124_worktree_research_manifest.csv)；研究产物保留在各原 worktree 的 ignored `tmp` 目录。

v2 F1 固定样本选行通过限定核查，测试窗为 2020-10 至 2021-03。[证据与范围](agent/note/implemented/testing/2026-11-15-real-selection-audit.md)

band10四臂的单折泛化、固定十折计划及只读40格汇总见[逐折执行决策](agent/note/implemented/feature/2026-11-14-four-arm-folds.md)。

动态仓位 K3 已退役，三格经济通过一格。[政策设计](agent/note/implemented/feature/2026-11-14-dynamic-position-management.md) · [历史接口](research/dynamic_position_study.md) · [结果](research/halfyear_four_arm_band10_results_20261114.md#动态k3前缀的当前结果)

D0 旧分批已退役，主参数账面通过 5/8。半年退化门使用 `batched_v2`。[D0 分批结果](research/walkforward_validation_20261102.md) · [半年退化门](research/halfyear_gate1_f1_20261113.md)

half_year 多 seed 准备协议见 [Agent Note](agent/note/proposed/process/2026-11-13-halfyear-seed-study.md)：
固定三 seed 与十折，计划与集成工具可用，研究任务未执行，多父账户消费门尚未完成。

过程性审计与计划文档已于 2026-10-31 精简删除，结论并入本节所列文件。

### 当前计划与基线证据

| 文件 | 内容 |
|---|---|
| [当前策略研究计划](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划) | 学习型仓位动作与正式验收前置条件。原 D0 设计折叠保存在文件末尾。 |
| [半年滚动结果](research/walkforward_v2_halfyear_results_20261112.md) | 历史基线证据，含十折账面结果和正式验收限制。 |

### 历史结果与专题诊断

| 文件 | 内容 |
|---|---|
| [历史状态快照](research/FINAL_STATUS_20261108.md) | 2026-11-08 至 11-12 的历史状态与失败变体。[持仓口径](evidence_guide.md#主窗与验收计数) · [数据代际](evidence_guide.md#三代-f60-文件) |
| [多年扩展训练结果](research/walkforward_v2_results_20261110.md) | v2 十折账面回测与五年跨折连续账户，含估值限制和基准对齐 |
| [半年 F1 退化门](research/halfyear_gate1_f1_20261113.md) | 单折通过，固定 `target` 与退化配置的逐日净值、成交和意图一致。 |
| [v2 半年 F1 固定分批](research/halfyear_four_arm_f1_band10_20261114.md) | 2020-10 至 2021-03 测试。四臂依次为固定策略、只分买、只分卖、双侧分批。 |
| [固定分批对照导读](evidence_guide.md#固定分批结果导读) | 先看策略差异、账面收益判据与工程审查范围，再读原报告。 |
| [低 beta 诊断协议](research/beta_labelmode_diag_prereg_20261110.md) | 事后三折对照，预设绝对与超额收益标签的比较条件。 |
| [低 beta 诊断结果](research/beta_labelmode_diag_results_20261111.md) | 假设未获支持，两种标签均通过 0/3。 |
| [动态仓位 K3](research/dynamic_position_study.md) | 已退役，保留历史协议和证据索引。 |
| [排名头部诊断](research/head_diagnosis_20261108.md) | 八折验证集头部信号未达启动对照训练的门槛。 |
| [面值过滤](research/par_value_filter_20261108.md) | 已退役，四种口径均通过 5/8。 |
| [权重漂移](research/weight_drift_20261108.md) | 历史诊断，偏离主要在建仓时形成。 |
| [固定 NAV 建仓预算](research/entry_budget_fixed_nav_20261108.md) | 已退役，联合通过数与基线相同，均为 5/8。 |
| [训练性能剖析](research/perf_profile_20261104.md) | 该环境下，批量 1024、4 个 worker 的吞吐为原配置的 3.4 倍。 |
| [D0 八折参数网格](research/grid_stability_20261108.md) | 历史汇总，18 点最高通过 6/8。 |
| [v2 扩展训练参数网格](research/grid18_param_stability_20261111.md) | 18 点账面最高通过 6/10。 |
| [旧 expanding F10 占用复核](research/c3_occupancy_union_20261111.md) | 2026-11-11 的单折报告。其余九折无流水的说明限于当时冻结的 expanding 产物。后续半年协议主档有单独的[十折观测账本](research/walkforward_v2_halfyear_results_20261112.md#45-判据-3-的占用并集实测half_year-十折)，全程占用覆盖仍待验证。 |
| [未通过折与标签缺失](research/failure_mode_split_20261111.md) | 描述性诊断，区分绝对亏损与跑输基准。 |
| [股息税静态敏感性](research/tax_upper_bound_20261111.md) | 固定交易路径补扣股息税后，账面判定未变。 |
| [跨种子 Top10 重合度](research/seed_top10_overlap_20261111.md) | 信号层诊断，F10 的候选重合度低。 |
| [D0 F1/F5 种子敏感性](research/seed_robustness_20261108.md) | 每折比较两个种子，Top10 重合度低。 |
| [D0 八折 E 组对照](research/e_group_results_20261107.md) | 四组股票池与评分规则均未晋级。 |
| [行业时点可得性审计](research/industry_pit_audit_20261105.md) | 申万 2021 版新增行业存在历史回填，行业门未通过。 |
| [e_residual_feasibility_20261111.md](research/e_residual_feasibility_20261111.md) | **E组前置可行性记录**：修复后TOT_SHARE日级known口径与生产9,753,626行一致（差异0），只属单字段/日级证据，不解除完整源PIT或盘中可得性；原probe脚本/JSON已丢失、未归档。B1协变量口径、B3缓存起点与B4折集阻塞按报告范围保留，不能把信号层诊断当新账户矩阵完成 |
| `e_residual_signal_diagnostic_20261111.md` | **E2（规模+流动性残差化）信号层预诊断**：同一份 v2 十折预测，只换排序键。**描述性负向**：IC 折均 0.0885 → 0.0529（当日 `amount`）/ 0.0653（20 日中位数），10 折里 9 折低于 B0（唯一例外 F3：ΔIC +0.0105 / +0.0169）；top-10 超额折均 −0.78pp / −0.93pp（折级 6/10 与 5/10 为正）；候选替换日均 J=0.1909（平均交集 2.90 / 替换 7.10 只）。不含统计检验与机制结论，据此**暂缓 E2 账户层回测**；**未评估账户层**（持仓约束/现金/费用/退出规则） |
| [E1 防御买入信号诊断](research/e1_defensive_filter_signal_diagnostic_20261111.md) | U0 是共同候选池，UD 是其中允许新买入的防御子集。排序键不变，信号结果混合，未完成账户验证或晋级。 |
| [EXPERIMENTS_OVERVIEW.md](research/EXPERIMENTS_OVERVIEW.md) | 2026-10-09 至 11-04 的历史实验总览，主要为早期 D0 八折代理口径 |
| [早期 D0 滚动实验审查](research/walkforward_review_20261104.md) | 截至 2026-11-04 的 T1/D0 八折结果、置换和协议偏差 |
| [D0 F1 执行归因](research/f1_execution_attribution_20261106.md) | 测试窗为 2021-10 至 2022-03。各组改变成交价格、费用或期末清算，采用同一份预测。 |
| [早期滚动验证证据索引](research/walkforward_evidence_20261104.md) | 截至 2026-11-04 的三轮数据、结果字段和产物位置。 |
| [2026-10-30 策略交付](research/final_delivery_20261030.md) | 历史探索结论、数据边界和当时的验收状态。 |
| [五个问题白话回答](research/review_20261030/00-必读/五个问题白话回答.md) | 2026-10-30 的历史交接，含 W2 机械回放及当时的证据与下一步 |

### 滚动协议与审计

| 文件 | 内容 |
|---|---|
| [D0 预注册](research/walkforward_prereg_20261101.md) | 历史八折方案，门槛 7/8。 |
| [v2 预注册](research/walkforward_prereg_v2_20261109.md) | 冻结十折规则与 8/10 门槛。实跑偏离见原报告。 |
| [v2 半年可运行性预检](research/v2_halfyear_protocol_plan_20261111.md) | 比较两套训练窗并记录首末折样本量。 |
| [v2 扩展训练 F1/F10 网格 1 协议](research/grid1_stability_prereg_20261111.md) | 事前规定种子与 dropout 的六项扰动。 |
| [v2 扩展训练 F1/F10 网格 1 结果](research/grid1_stability_results_20261111.md) | 六项完成，两项发生超额翻号。 |
| [D0 因果审计](research/causality_audit_20261101.md) | 核对数据集链路，源因子计算在审计范围外。旧财务列曾经 `a47e233` 修订，现行 `990e3d03e1f9` 又确认公告日前视，仍待重建。[旧修订](research/EXPERIMENTS_OVERVIEW.md) · [当前状态](evidence_guide.md#数据交易费用与收益边界) |
| [v2 因果审计](research/causality_audit_v2_20261109.md) | 通过所列链路检查，源数据时点可得性未核实。 |
| [v2 半年因果审计](research/causality_audit_half_year_20261112.md) | 核对半年折切分和窗口身份，源数据与运行时读取另待验证。 |
| [合成因果边界探针](research/causal_boundary_probe.md) | F80 合成探针通过，范围见报告。 |
| `neighborhood_validation_20261031.md` | 2025 参数邻域验证实测：`target` 高原全正但单点排名不稳、`rolling` 全负；复现脚本在 `scripts/research/`（数据为旧 F60，仅历史参照） |
| [旧 F60 数据边界](research/data_boundary_20261101.md) | `26c3db036a26` 数据至 2026-08-31，H10 标签至 08-14。[后续两代与引用边界](evidence_guide.md#三代-f60-文件) |

**v2 协议工具链**：全流程编排脚本 `scripts/research/v2_pipeline.py`（子命令 `status` / `select-cap` / `train` / `infer` / `backtest` / `continuous` / `neighborhood` / `summary` / `all`；`select-cap` 只读 F1 val、禁止读 test 窗产物，`summary` 以 10 折邻域齐备为硬门禁）。配套 `scripts/research/walkforward_folds_v2.py`（v2 折定义）、`scripts/research/run_fingerprint.py`（源文件 + 环境指纹快照）、`backtest/cnn_adapter/st_filter.py`（策略层 ST 过滤诊断臂，不进入主档）；四个 walkforward 脚本均支持 `--fold-set {d0,v2}`（默认 `d0`）。工具说明见 `scripts/research/README.md`。

### D0 完整日历账户诊断（2026-11-06/07）

| 文件 | 内容 |
|---|---|
| `d0_halfyear_20261106.md` | **D0 半年训练基线**：协议实现、八折训练/回测指标、产物根 `logs/walkforward_d0_peakfix/`；含 F6 声明窗与实际窗的三口径闭合分解 |
| `d0_gate_table_20261106.md` | **D0 门禁表**：启动完整 D 前六项门禁状态、股本/宇宙/预测名单因果性、公司行动隔离事件核查、val RankIC 与 test 表现反向 |
| `d0_fullcalendar_20261106.md` | **D0 完整日历口径权威结果**：与标签耦合口径（`d0_halfyear_20261106.md`）并列；声明窗基准相同，差异只在策略可参与交易日范围（每折 +11 日）；产物 `logs/walkforward_d0_fullcalendar*/` |
| `isolated_equity_exposure_20261106.md` | 隔离权益冲突的全生命周期持仓暴露核查：八折 58 条 `no_entitlement_generated` 事件，在旧 D0 主档账户与已核查日期假设下未发现持仓暴露 |
| `f6_identity_check_20261106.md` | F6 身份与窗口一致性核查：折名/训练窗/验证窗/test 窗/协议/seed 指纹全部一致，F6 异常不是错配 |
| `f6_window_gap_20261106.md` | F6 窗口覆盖缺口只读取证：实际信号止于 2024-09-11（声明窗止于 09-30），缺口段沪深300 +26.10% 未参与；三口径累计收益闭合 |
| `d0_account_diagnosis_20261106.md` | **D0 账户诊断主文档**：三只退市股终值敏感性、分段收益与两套超额口径、执行拖累、行业暴露、八折终值扫描、三只退市股时间线、信号 IC 诊断（8/8 折为正、Top10 5/8）、组合桥接、利润桥接、置换试运行 |
| `d0_daily_exposure_20261106.md` | 连续账户日度暴露三分拆：`tradable + stale + cash + unlisted = NAV` 逐日闭合；全期 85.99%/8.29%/5.72% |
| `d0_portfolio_bridge_20261106.md` | 信号到实际组合的排名分布桥接：八折 577 笔买入 rank 全 ≤10；持仓区间分布；卖出互斥分类 |
| `d0_f8_residual_20261106.md` | F8 归因残差两层判定：NAV 逐日闭合无误；单笔 301255.SZ 除权日=卖出日导致成本重复结转 |
| `d0_pnl_bridge_20261106.md` | 八折利润桥接统一闭合：`resid_A + buy_fees − cost_timing = 0`，未解释 0.00 |
| `d0_targetsize_verify_20261106.md` | `target_size` 实测：规则层买入输出与 `target_size` 恒等，网格差异全部来自退出阈值 |
| `d0_permutation_pilot_20261107.md` | 固定全局置换试运行（F1/F7 × 3 种子）：F1 真实低于全部置换、F7 高于全部；跨折方向不一致 |
| `d0_permutation_formal_20261107.md` | **正式置换批次（F1–F8 × 种子 1001–1010 = 80 条）**：八折等权真实 +6.27% vs 置换 +2.44%，真实−组均值全为正（+0.41~+8.53pp）；含跨 backtest-core 0.1.1/0.1.2 版本溯源与不能证明的范围 |
| `d0_f56_rootcause_20261107.md` | **F5/F6 失败根因诊断（描述性）**：F5 的头部不利 + 科创板超配（44.8% vs 11.2%）+ 小盘熊市三重叠加；F6 的退市股占仓与剩余资金效率；含头部区间 IC 的解释边界（截断收缩、Top10%≠前10只、F7 反例），明确不推断能力来源 |

### 工作包与历史诊断（2026-11-04/05）

| 文件 | 内容 |
|---|---|
| `asset_inventory_20261105.md` | **A 工作包**：实验输入资产盘点 |
| `source_causality_audit_20261105.md` | **B 工作包**：源数据因果性审计 |
| `account_audit_20261105.md` | **C 工作包**：真实账户验收（记账闭合、force ≠ 清仓证明、D1–D8 缺陷清单） |
| `state_gate_20261105.md` | 交易状态门禁：`history_status` 供应方契约与 2013–2020 缺失影响；`roster` 降级为显式假设 |
| `walkforward_t1_20261104.md` | T+1 数据滚动验证：补齐、汇总与置换检验 |
| `seed_robustness_20261104.md` | 种子稳健性检验与训练动态异常（只覆盖 F5/F8，**不能代表八折**） |
| `stability_and_loss_20261104.md` | 参数稳定性判据适配性与 F1/F5 亏损归因 |
| `vol_target_20261104.md` | 波动率目标仓位能否救活 F1/F5（**已证伪**） |

### 历史对照（已作废，不得作验收依据）

| 文件 | 状态 |
|---|---|
| `walkforward_validation_20261102.md` | 旧 F60（含财务前视）+ 修正前基准口径（实际窗，少计折间 77 天指数收益）下的 8 折结果；保留仅供对照，结论作废 |

### `review_20261030/` — 本轮工程整理的结论

**入口 = `review_20261030/README.md`**

| 文件 | 回答 |
|---|---|
| [2026-10-30 实验事故与检查清单](research/review_20261030/00-必读/下一次实验必读.md) | 历史交接。现行准备要求见[当前计划与依赖](research/NEXT_EXPERIMENT_PLAN.md#运行依赖与并行工作)。 |
| [五个问题白话回答](research/review_20261030/00-必读/五个问题白话回答.md) | 2026-10-30 历史交接。 |
| `20-专项审计/fill_gap_analysis_20261030.md` | 八项不可复现能否补（3 不能 / 5 部分 / 1 推翻原判） |
| `20-专项审计/quant_source_audit_20261030.md` | quant 源头历史缺口可解性（停牌/上市前/unknown/限价/公司行动/退市） |
| `20-专项审计/train_data_stock_audit_20261030.md` | 训练数据侧问题股票排查 |
| `30-清理与退役/recovered_w1_20261030/REPORT.md` | 18 文件恢复方法学与逐文件校验结论 |
| `30-清理与退役/worktree_retirement_20261030/REPORT.md` | 四棵工作树退役记录 |
| `90-评审记录/review-round{1,2,3}.md` | 三轮可读性评审答卷（7.5 / 7.5 / 8.0） |

### `20261026/` — 三天工程的过程文档

保留文档：`f4_signal_delivery.md`（F4 信号交付）、`ENGINEERING_STATUS.md`（工程状态）、`corporate_action_tax_tdd_plan.md`、`staged_order_strategy_delivery.md`、`state_acquisition_request_v2.md`、`z_corporate_actions_audit.md/.json`。

`20261026/source_drafts/` 收 33 份原存于 Temp 的 `three_day_*.md` / `*_handoff*.md` / `*_qa_*.md` 过程草稿。草稿不具权威性，结论已并入 `final_delivery_20261030.md`；仅对无正式版的主题（candidate_registry、asset_inventory、training_queue 等）作为执行细节参考。

### `worktree_consolidation_20261030/` — 工作树整合索引

CA 整合树的可审代码与材料索引；"已永久丢失"一节写于 18 文件恢复之前，需与 `review_20261030/` 交叉阅读。

## `docs/` 顶层专题文档

| 文件 | 内容 | 状态 |
|---|---|---|
| `per_code_normalization_spec.md` | **归一化决策唯一事实源**（P/R/N/G 分组 + relative/asinh/clip/robust/winsor/mask），与 `data/schema.py`、`data/scaler.py` 一一对应 | 活文档，改分组先改此表 |
| `prediction_target_and_tree_2026.md` | 预测目标与树模型收口结论（2026-10） | 稳定结论 |
| `ENGINE_MAP_2026.md` | 引擎模块地图 | 稳定 |
| `lambda_ablation_20260906.md` | λ 消融实验（**已证伪**，见 `review_20261030/00-必读/五个问题白话回答.md` 第 3 节） | 历史 |
| `loss_ablation_20260905.md` | 损失函数消融（**旧口径已作废**） | 历史 |
| `retail_winrate_research_summary_20260920.md` | 单票胜率研究（**已证伪，数学不可达**） | 历史 |
| `full_train_todo.md` | 全量训练待办（**未启动**） | 待定 |

## `docs/archive/` — 冻结归档

`paper_jkx_2024-2026_seven_routes.md`（JKX 七路，全灭）、`main_2015-2026_prereg_A.md`（冻结 A，预注册 REJECT）、`logs_manifest.csv`（logs 编目）、`000_INDEX.md`（归档总入口，含双轨地图与 `F53/H10` 口径注记）、`data_contract_F53_H10_adapter.md`（冻结时点的数据契约裁决）、`temp_reports_20261031/`（2026-10-31 从 Temp 迁入的过程报告合集，按主题分目录）。**只读，不修改。**

- [F3 0017 全候选回放](archive/f3_0017_full_candidate.md)记录 A/C 的收益、成交和占用峰值，以及财务前视和税务覆盖边界。
- [F3 七股价量实验](archive/f3_seven_stock_learned_actions.md)记录独立七股实验的三臂结果和价格损益归因。
- [双弱退出消融](archive/double_weak_exit_prefix.md)记录三折配对结果和停止范围。

## `docs/agent/` — 任务执行记录

### `docs/agent/note/` — Agent Note（决策理由）

已退役动态仓位入口的[类型边界验收](agent/note/implemented/bug-fix/2026-11-15-dynamic-type-boundaries.md)记录 `d90` 的 115 项定向工程验收，以及同源码的 37 文件静态检查和 55 项选行验证。

架构/技术决策的**唯一归属地**：记录「为什么这样做、放弃了什么备选」。
普通文档只写当前状态，理由链接到对应 note。

路径 `note/{lifecycle}/{class}/yyyy-mm-dd-topic.md`；lifecycle ∈ `proposed|implemented|rejected|archived`，
class ∈ `feature|bug-fix|simplification|architecture|process|testing`。规范见 `note/README.md`。

| 当前 note | 内容 |
|---|---|
| `proposed/process/2026-11-09-d0-retrain-protocol.md` | 下一代训练协议：起点 2015-07-01 / 10 折 / bs1024 / 两类网格 / R 组不加 mask 的理由 |
| `implemented/feature/2026-11-09-st-buy-eligibility-filter.md` | ST/退市风险新买入资格：为什么用 10 自然日距离窗口而非永久判定；为何只接策略层 `buy_eligible_lookup`；`是否退市风险警示` 列在本库实为分红除权日 |
| `implemented/bug-fix/2026-11-10-retract-unverified-beta-attribution.md` | 撤回五条未证实的 beta/风格强断言（标签去均值不改排序、`slope≡beta−1` 恒等、22pp 反例、失败折集合、干净样本起算日），结论降级为待验证假设 |
| `implemented/process/2026-11-10-beta-labelmode-diagnostic-scope.md` | 低 beta 诊断实验的范围与隔离：为什么只取事后选中的 F3/F8/F10、为什么先复现 excess 基线、产物与 v2 主档/冻结预注册如何隔离；无中介证据时只写处理效应 |
| `implemented/process/2026-11-11-grid1-stability-variant-selection.md` | 网格 1 变体选择与预算：F1 为何不可被失败折替代、模型扰动为何选 `dropout` 而非 `d_model`/`layers`、耗时为何按 76–135 min 区间估、判定为何改三标签计数分解 |
| `implemented/process/2026-11-11-gate1-resource-gate.md` | 第一门资源门的决策理由：为何内存要连续 3 次采样取最小值、为何 GPU 判据不看 `utilization_pct`、为何未知一律 fail-closed（`--allow-unknown-gpu` 已删除）、为何连续采样不构成并发保护 |
| [implemented/process/2026-11-13-halfyear-frozen-npz-cpu-contract.md](agent/note/implemented/process/2026-11-13-halfyear-frozen-npz-cpu-contract.md) | 固定 NPZ 的 CPU 回放资源契约与适用范围：F1/band10 真实退化门已 PASS，锁内消费限本次空 WAL；不覆盖 band100/其他折、正式 PIT 或税后预算，结果见 [F1 报告](research/halfyear_gate1_f1_20261113.md) |
| [implemented/process/2026-11-15-qg-readonly-resource-budget.md](agent/note/implemented/process/2026-11-15-qg-readonly-resource-budget.md) | QG只读1GiB RSS/3GiB启动profile首次真实双阶段完成，限定输入技术验收PASS/READY；采样非硬quota、计划余量不保证未来资源。仅限QG，不适用于账户/训练/复制/context生成，READY不等于账户授权、PIT/税后或收益通过 |
| [implemented/process/2026-11-15-f3-account-resource-budget.md](agent/note/implemented/process/2026-11-15-f3-account-resource-budget.md) | F3-only外部1920MiB RSS/3968MiB启动预算，producer内部4096MiB原门不变；真实执行/消费与金融产物审查完成、经济FAIL，采样非硬quota，不扩展至QG或后27节点 |
| `implemented/feature/2026-11-10-batched-v2-orders-generator.md` | 分批 orders 生成器：状态机为何由成交回报驱动、幂等键如何设计、carry 持仓与 episode 生命周期如何收口 |
| `implemented/bug-fix/2026-11-10-batched-order-id-cross-instance.md` | 分批 order_id 跨策略实例碰撞：为何 `_next_episode_id` 只查当前打开的 episode 不够、cycle_counter 如何进入身份原语 |
| `implemented/bug-fix/2026-11-10-v2-tied-rank-spearman.md` | v2 判据 #8 改用平均秩 Spearman：`np.argsort` 序位秩把同值拆成互不相同的名次且依赖枚举顺序，为何改 `_average_rank` / `_spearman_average_rank` |
| `implemented/bug-fix/2026-11-12-protocol-identity-fail-open-guard.md` | 训练协议身份原语的两处 fail-open 收口：显式 `train_protocol` 分支为何必须交叉校验顶层 `train_window`、`is_known_historical_expanding_path` 由前缀匹配收紧为 `LEGACY_EXPANDING_ROOTS` 精确白名单 |
| `proposed/feature/2026-11-09-batched-entry-exit-plan.md` | 分批买入/分批卖出的建模与排期提案（v2 主档口径）：现有两套 staged 实现为何不满足、状态机与幂等键设计、四臂（A/B/C/D）实验安排；**proposed，未冻结** |
| `proposed/feature/2026-11-13-failure-threshold-structure.md` | half_year 十折 #1/#2 门槛与改善量、现金代数参照及既有网格读数的证据边界 |
| [implemented/feature/2026-11-13-four-arm-band10-run.md](agent/note/implemented/feature/2026-11-13-four-arm-band10-run.md) | 固定F1/band10的执行决策与身份绑定：四臂已完成，采集完整与D负超额、G-C未验证分别陈述；不扩展至band100或其他折 |
| [proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md](agent/note/proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md) | band100/扩折仍proposed；固定F1/band10四臂已完成，G-C未观测，未来政策须重新评估覆盖 |
| [proposed/feature/2026-11-13-batched-implementation-identity.md](agent/note/proposed/feature/2026-11-13-batched-implementation-identity.md) | 旧 §8 与 batched_v2 的身份分界、expanding F10 与 half_year F1 两份退化证据各自归属及限制 |

### 交接文档（`docs/agent/handoff-*.md`）

四份内容不等价，引用时须写明是哪一份，不得用一份的更新冒称另一份。

| 文件 | 定位 |
|---|---|
| [2026-10-31 实验交接](agent/handoff-cnn-experiment-20261031.md) | 历史仓库、测试与数据记录。[数据引用说明](evidence_guide.md#三代-f60-文件) |
| [2026-11-08 D0 策略交接](agent/handoff-cnn-d0-strategy-20261108.md) | 历史 D0 评估与缺口。 |
| [2026-11-11 v2 F10 退化门](agent/gate1-f10-pending-start-20261111.md) | 历史单折执行与一致性结果。 |
| [D0 汇总文件覆盖事故](agent/incident-d0-summary-overwrite-20261109.md) | 原始字节不可恢复，记录重建与写保护。 |
| [工程整理交接](agent/handoff-cnn-engineering-consolidation-20261030.md) · [3070 训练交接](agent/handoff-3070-training.md) | 历史环境和工作范围。 |
| [2026-11-27 纯 F71 交接](agent/handoff-exp-xgb-cnn-blend-20261127.md) | worktree `exp-xgb-cnn-blend` 的断点续跑状态。 |
| [2026-11-28 纯 F71 对账报告](agent/f71-pastonly-verification-report-20261128.md) | 纯 F71 + `past_only_v1` 的真实逐笔回测完整结论：优胜 `seed_ens_3` 7/10 pass、宽域平原、7 点邻域与 C3 审计、诚实边界。 |
| [2026-12-01 纯 F71 独立复现](agent/f71-repro-official-window-20261201.md) | 官方 2015-07 窗复现到 7/10（折组成不同、F8 stale=1）；2016 放大窗降到 6/10，阈值平原不稳健；仍未达 8/10。 |
| [2026-12-15 v1.4 产物复现 7/10](agent/f71-repro-v14-panel-20261215.md) | 用新 schema v1.4（含 28 预计算面板列）重建 F71 cache；`seed_ens_3` 在 thr810–1200 复现 7/10、stale=0，thr900 中位指标与原报告接近；thr800 退化为 5/10。 |

### 问题跟踪（`docs/agent/issue/`）

| 文件 | 定位 |
|---|---|
| `issue/20260908_rolling-normalization-export/issue.md` | CNN rolling 归一化实验与后续回迁 quant 的 P1 问题记录：背景、当前 Dataset 内 per-code/frozen 归一化差异、导出 pipeline 待解问题 |

### 历史任务记录

历史任务目录（`task/YYYYMMDD_HHMM_<名称>/`，含 `PLAN.md` / `REVIEW_CHECKLIST.md` / `HARNESS_PROGRESS.md`）已于 2026-10-31 精简：已完结的过程记录全部删除，独有结论集中到 `task/agent_task_conclusions.md`（E0–E5 对照、费用模型与退出规则、强买门槛、换手/行业归因、checkpoint NumPy 兼容）。过程细节可查 git 历史。

仅保留 3 个已归档任务目录（`_archive` 后缀，过程记录只读）：

| 目录 | 状态 |
|---|---|
| `task/20261027_staged-order-strategy_archive/` | scope B（生产放行）仍 pending，是当前口径边界 |
| `task/20261030_2200_workspace-consolidation_archive/` | 审计报告要求改写后再处理，当前保持原状 |
| `task/20261031_1700_test-baseline-drift_archive/` | 测试基线漂移修正的 REPORT（含遗留风险清单，见 `handoff-cnn-experiment-20261031.md` §5.7） |

补充索引。[预注册判据](research/walkforward_prereg_v2_20261109.md) · [扩展训练与连续账户](research/walkforward_v2_results_20261110.md) · [失败变体](research/FINAL_STATUS_20261108.md#3-已尝试且未晋级的策略变体) · [历史复现线索](research/review_20261030/00-必读/五个问题白话回答.md#8-最危险的三件事丢了就永远没了) · [术语](../README.md#术语说明)

</details>

## 已知的文档债务

1. `review_20261030/` 与 `20261026/source_drafts/` 内文件正文引用的绝对路径多为搬迁前的 Temp 位置，未改写（保留原始记录，映射到本目录即可）。
2. `worktree_consolidation_20261030/README.md` 的"已永久丢失"一节写于 18 文件恢复之前，需与 `review_20261030/` 交叉阅读。
3. `docs/` 顶层 `lambda_ablation_20260906.md`、`loss_ablation_20260905.md`、`retail_winrate_research_summary_20260920.md` 均属已证伪研究，保留仅为结论留档，不要据此重启实验。
