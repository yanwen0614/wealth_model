# CNN 股票策略研究

本项目用排序模型（CNN-Transformer 及全市场 PIT XGBoost 对照）为 A 股选股，再通过 `backtest-core` 真实账户回测检验收益。

**目前尚无策略通过正式验收。** 正式验收须只用决策时已知信息，扣除交易成本、滑点与完整税后股息税，主窗收益非负且严格跑赢沪深300，通过半年滚动与参数稳定性验证，且持仓、锁定、未上市权益与活跃买单去重后任意时刻 ≤ 10 只。

- **数据现状**：历史 v2 CNN 基线截至 `2026-09-30`；`2026-12-26` 已接入 `Z:/prd/` 最新数据至 `2026-12-18`（含 1 个月留出窗 `2026-11-19..2026-12-18`）。正式执行门禁（ST 封闭名册、完整持股期差别化股息税账本）仍未解除。
- **导航**：运行与开发契约见 [AGENTS.md](AGENTS.md) · 文档总导航见 [docs/README.md](docs/README.md) · 口径与门禁见 [evidence_guide.md](docs/evidence_guide.md) · 研究报告总目录（AI/详表）见 [docs/research/AGENTS.md](docs/research/AGENTS.md)。

## 策略现状

| 方案（数据 / 税口径） | F1–F10 | 关键指标 | 新数据 / OOD | 状态 |
|---|---:|---|---|---|
| **`B4060_robust` (`f100_f60` 10 种子 + 软控仓)** | **8/10** | 3 种子极差 `−62%`（`24.3→9.2pp`）、5 种子双 `8/10`、`#9` 窄 `5.58pp`；叠加 `soft_style_ramp` 后 `MDD 8.7%` | `F11 +13.5–15.8%` · `F12 +4.7–6.6%`* · `F13 −14.2~−17.0%`（软控仓 `−9.3%`）· **`OOD_1M +13.0–13.7%`** | 最新稳健版（`#8`/ST/税务未解）[报告](docs/research/b4060_robust_upgrade_20261226.md) · [脚本](scripts/research/walkforward_b4060_robust.py) |
| `B4060_p10_t1000`（3 种子参照，20% 股息税压力） | 8/10 | `pos=9/10`、中位年化 `+35.92%`、超额 `+26.43pp`、MDD `11.09%`、`C3` 10/10 | `F11 +9.63%` · `F12 +1.37%`* · `F13_POST +1.75%` · `OOD_1M +9.14%` | 初版参照（3 种子偏右上尾）[主报告](docs/research/walkforward_b4060_pit_5215_20261226.md) · [超参](docs/research/hparam_validation_b4060_20261226.md) · [空仓](docs/research/cash_policy_evaluation_b4060_20261226.md) |
| `B4060_p10_t1200` / `p08_t1000`（同上） | 8/10 / **9/10** | `t1200`: `pos=10/10`；`p08`: 中位超额 `+28.68pp`、MDD `10.66%` | `t1200`: `F13_POST +2.37%`, `OOD +4.37%`；`p08`: `F13_POST −0.18%`, `OOD +9.14%` | 邻域对照（见上报告） |
| `v2 half_year` CNN `target(100,500)`（截至 2026-09-30，税前） | 6/10（归零 5/10） | 中位累计 `+13.17%`、#7 `8/10`、#8 `−0.066`；事后 `(100,0)` `7/10`（归零 `6/10`） | 仅截至 2025-09-30 | 历史基线（含财务前视）[报告](docs/research/walkforward_v2_halfyear_results_20261112.md) · [预注册](docs/research/walkforward_prereg_v2_20261109.md) |
| `v2 expanding` CNN `target(100,500)`（截至 2026-09-30，税前） | 6/10 | 五年连续账户 `+89.20%`（含 27.6 万元陈旧估值） | 仅截至 2025-09-30 | 历史对照 [报告 §2.2](docs/research/walkforward_v2_results_20261110.md#22-连续账户跨折不重置资金) |
| `0017` v2 F3 联合仓位学习（单折税前） | 单折 | 联合 `−15.04%` vs 零更新 `−25.98%` vs 沪深300 `−14.35%` | — | 探索未过 [回放](docs/archive/f3_0017_full_candidate.md) · [计划](docs/research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划) |

*\* `F12` 因原始库存在 `open=0.0` 异常走 `adjusted_fallback`。*

- **`B4060_p10` 要点与 2026-12-26 验证结论**：修复 `v14_panel_latest` 财报列空值缺陷并重建严格 T+1 合并累计 YTD 财务特征后，以 `40% expanding + 60% half_year` GPU XGBoost 融合叠加相对流动性过滤（剔除当日 20 日均成交额底 `10%`、`raw_price >= 2.0 元`，仅限新买入），无主动空仓；配套回测提速已合入 `main`（`60c7b7b`，单折热缓存约 `60×`）。[主脚本](scripts/research/walkforward_b4060_pit.py)
  - **超参与排序稳健性**（[报告](docs/research/hparam_validation_b4060_20261226.md)）：20 个非基线训练扰动臂在 `F11` 与 `OOD_1M` 上 **20/20 全正**（中位超额 `+22.0pp`），确认超额 Alpha 属宽高原；但 3 种子 `8/10` / `+35.92%` / `F13 +1.75%` 偏右上尾（独立种子组 `(7,99,777)` 年化跌至 `+11.66%`、`E6_pit_hy` 早停中位仅 10 棵树；`mcw=150` 最均衡；日内排序标签不可替换）。
  - **空仓与择时验证**（[报告](docs/research/cash_policy_evaluation_b4060_20261226.md)，累计 3,290 次真实回测）：纯规则、个股绝对胜率过滤与硬清仓开关均暂不替换默认满仓；`Tier 2E` 接入 `Z:/prd/` 外生源后发现 **「风格剪刀差 × 波动/回撤」浅层树（`XGB5` 预测逆回购 `cash_rank_t`）** 在严格非重叠 10 日检验下 **13/13 折正 IC**、五分位单调（`+5.08% → −0.77%`），温和停买 `q80_pause` 将年化由 `+35.9%` 提至 `+37.3%`、MDD 由 `11.1%` 降至 `9.8%`。
  - **稳健升级与最终打包已完成**（[报告](docs/research/b4060_robust_upgrade_20261226.md)）：`exp_fix100 + hy_fix60`（10 种子、交替 `depth=5/6`、`mcw=150`、`reg_lambda=30`）将 3 种子年化极差从 `24.3pp` 降至 `9.2pp`（`-62%`），两个互不重叠 5 种子集成均 `8/10`；叠加 `Tier 2E` 平滑软控仓后，`q60→q90→0%`（允许全空仓，均仓 68%）在 `w40_t1000/t1200` 双双 `8/10`（`+42.3%/+33.1%`，`w50_t1200` `9/10`），`q20→q90→50%..0%` 可进一步压低回撤至 `5.3%`。最终 25 模型打包（`logs/final_model_b4060_robust_20261226/`，`6.18 MB`，`guard=11`）已落盘并通过 `2026-12-18` 重载自检（[训练脚本](scripts/research/train_final_b4060_robust.py)）。
- **历史 CNN 变体对照**：固定分批「买三卖一 / 买一卖二 / 买三卖二」账面分别 `6/10、5/10、5/10`；滚动 Top10 为 `2/10`；早期树模型对照见 [prediction_target_and_tree_2026.md](docs/prediction_target_and_tree_2026.md)。[固定分批](docs/research/halfyear_four_arm_band10_results_20261114.md) · [滚动 Top10](docs/research/walkforward_v2_halfyear_results_20261112.md#42-rollingtop_n-变体)
- **未解除门禁（诚实披露）**：`st_verification="unverifiable"`（`history_status` 稀疏异常事件表）、申万 2021 行业回填、默认旧 Parquet `990e3d03e1f9` 的 `000004.SZ` 财务公告日前视、完整持股期差别化股息税账本尚未跑全 10 折，以及 `B4060_p10` 的 `#8` 因 F9/F10 七点零方差记 `undefined`。细节见 [证据与门禁总表](docs/evidence_guide.md#工程检查与正式验收)。

### 术语说明

- **折（F1–F10）**：互不重叠的半年测试窗（F1 `2020-10..2021-03`，F10 `2025-04..2025-09`）；`B4060` 另扩展至 `F11`（`25Q4–26Q1`）、`F12`（`26Q2–26Q3`）、`F13_POST`（`26.10–12`）与 `OOD_1M`（`26.11.19–12.18`）。
- **排名带策略 `target(target_size, sell_buffer)`**：从前 `target_size` 名为最多 10 个槽位补仓，跌出 `target_size + sell_buffer` 卖出。
- **H10 / `expanding` / `half_year`**：H10 为 `open[t+11]/open[t+1]-1`；`expanding` 从 `2015-07` 逐折延长训练窗，`half_year` 训练恰半年。
- **七点稳定性（#7/#8/#9）**：在主退出阈值邻域 7 点回测；#7 检查内侧五点超额同号，#8 检查留一法 Spearman（均值 ≥ 0.5 且 10/10 有定义），#9 检查平台极差（≤ 15pp）。
- **PIT / ST / #3**：PIT 指仅用决策时已知信息；ST 为特别处理股票；#3 冻结判据统计持仓、锁定与未上市权益并集 ≤ 10（现行目标另计活跃买单）。[完整口径](docs/evidence_guide.md#主窗与验收计数)
- **0017 / U0 / UD / E0**：0017 为 F3 仓位学习运行号；E0 为 `relative` 归一化对照；U0/UD 为旧 D0 候选池与防御子集。[原 D0 设计](docs/research/NEXT_EXPERIMENT_PLAN.md#原-d0-冻结设计)

## 默认训练与数据契约（速览）

详细命令、归一化分组与测试基线以 [AGENTS.md](AGENTS.md) 和 [per_code_normalization_spec.md](docs/per_code_normalization_spec.md) 为准（不在此重复展开）：

- **默认数据**：`train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`（Windows 根 `Z:/dev/train_data_t1_v2/`，过滤 `is_trading=False`，旧财务列待正式重建）；`26c3db036a26` 为历史复现文件。
- **默认特征与标签**：`relative` 归一化，`F=80`（52 原始 + 1 共享掩码 + 16 截面排名 + 11 市场因子），`T=60`，`H10`，52 类（51 边界 `linspace(-0.38,0.38,51)`）；默认切分 `2013-01-01~2025-06-30` / `2025-07-01~2025-12-31` / `2026-01-01~`。
- **历史成员与回测**：按折训练可选 `--context-membership past_only_v1`（见 [AGENTS.md](AGENTS.md#历史成员选择)）；回测统一走 `backtest/cnn_adapter/`（基准 `000300.SH`，费用口径见 [evidence_guide.md](docs/evidence_guide.md#数据交易费用与收益边界)）。
- **冻结快照**：`scripts/frozen/*` 只读归档（禁生产 import）；[README_TRAINING_CHAIN.md](README_TRAINING_CHAIN.md) 仅为 2026-09-01 历史交付快照。
