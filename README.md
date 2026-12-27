# CNN 股票策略研究

本项目用排序模型（CNN-Transformer 及全市场 PIT XGBoost 对照）为 A 股选股，再通过 `backtest-core` 真实账户回测检验收益。

**目前尚无策略通过正式验收。** 正式验收须只用决策时已知信息，扣除交易成本、滑点与完整税后股息税，主窗收益非负且严格跑赢沪深300，通过半年滚动与参数稳定性验证，且持仓、锁定、未上市权益与活跃买单去重后任意时刻 ≤ 10 只。

- **数据现状**：历史 v2 CNN 基线截至 `2026-09-30`；`2026-12-26` 已接入 `Z:/prd/` 最新数据至 `2026-12-18`（含 1 个月留出窗 `2026-11-19..2026-12-18`）。正式执行门禁（ST 封闭名册、完整持股期差别化股息税账本）仍未解除。
- **导航**：运行与开发契约见 [AGENTS.md](AGENTS.md) · 文档总导航见 [docs/README.md](docs/README.md) · 口径与门禁见 [evidence_guide.md](docs/evidence_guide.md) · 研究报告总目录（AI/详表）见 [docs/research/AGENTS.md](docs/research/AGENTS.md)。

## 策略现状

| 方案（数据 / 税口径） | F1–F10 | 关键指标 | 新数据 / OOD | 状态 |
|---|---:|---|---|---|
| **`B4060_robust` (`f100_f60` 10 种子 + 软控仓)** | **8/10** | 3 种子极差 `−62%`（`24.3→9.2pp`）、5 种子双 `8/10`、`#9` 窄 `5.58pp`；`q60→q90→0%` `+42.3%` / `MDD 9.0%`（`q20→q90→0%` `9/10` / `MDD 5.3%`） | `F11 +7.4–15.8%` · `F12 +4.7–6.6%`* · `F13 −14.2~−17.0%`（`q60→0%` `−15.5%` / `q20→0%` `−6.4%`）· **`OOD_1M +13.0–13.8%`** | 最新稳健版（`#8`/ST/税务未解）[报告](docs/research/b4060_robust_upgrade_20261226.md) · [脚本](scripts/research/walkforward_b4060_robust.py) |
| `B4060_p10_t1000`（3 种子参照，20% 股息税压力） | 8/10 | `pos=9/10`、中位年化 `+35.92%`、超额 `+26.43pp`、MDD `11.09%`、`C3` 10/10 | `F11 +9.63%` · `F12 +1.37%`* · `F13_POST +1.75%` · `OOD_1M +9.14%` | 初版参照（3 种子偏右上尾）[主报告](docs/research/walkforward_b4060_pit_5215_20261226.md) · [超参](docs/research/hparam_validation_b4060_20261226.md) · [空仓](docs/research/cash_policy_evaluation_b4060_20261226.md) |
| `B4060_p10_t1200` / `p08_t1000`（同上） | 8/10 / **9/10** | `t1200`: `pos=10/10`；`p08`: 中位超额 `+28.68pp`、MDD `10.66%` | `t1200`: `F13_POST +2.37%`, `OOD +4.37%`；`p08`: `F13_POST −0.18%`, `OOD +9.14%` | 邻域对照（见上报告） |
| `v2 half_year` CNN `target(100,500)`（截至 2026-09-30，税前） | 6/10（归零 5/10） | 中位累计 `+13.17%`、#7 `8/10`、#8 `−0.066`；事后 `(100,0)` `7/10`（归零 `6/10`） | 仅截至 2025-09-30 | 历史基线（含财务前视）[报告](docs/research/walkforward_v2_halfyear_results_20261112.md) · [预注册](docs/research/walkforward_prereg_v2_20261109.md) |
| `v2 expanding` CNN `target(100,500)`（截至 2026-09-30，税前） | 6/10 | 五年连续账户 `+89.20%`（含 27.6 万元陈旧估值） | 仅截至 2025-09-30 | 历史对照 [报告 §2.2](docs/research/walkforward_v2_results_20261110.md#22-连续账户跨折不重置资金) |
| `0017` v2 F3 联合仓位学习（单折税前） | 单折 | 联合 `−15.04%` vs 零更新 `−25.98%` vs 沪深300 `−14.35%` | — | 探索未过 [回放](docs/archive/f3_0017_full_candidate.md) · [计划](docs/research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划) |

*\* `F12` 因原始库存在 `open=0.0` 异常走 `adjusted_fallback`。*

- **演进与验证要点（2026-12-26）**：
  - **初版 `B4060_p10`**（[主报告](docs/research/walkforward_b4060_pit_5215_20261226.md) · [脚本](scripts/research/walkforward_b4060_pit.py)）：修复 `v14_panel_latest` 财报列空值缺陷并重建严格 T+1 合并累计 YTD 财务特征（5,215 股 170 维），`40% expanding + 60% half_year` 叠加相对流动性过滤（剔除当日 20 日均成交额底 `10%`、`raw_price >= 2.0 元`）；配套回测热缓存提速已合入 `main`（`60c7b7b`，约 `60×`）。
  - **超参校验**（[报告](docs/research/hparam_validation_b4060_20261226.md)）：20 个扰动臂在 `F11`、`OOD_1M` 上 **20/20 全正**（超额宽高原），但 3 种子偏右上尾（独立种子组 `−24.3pp`、`E6` 早停中位 10 棵树、`mcw=150` 最均衡、排序标签不可替换）。
  - **空仓与择时**（[报告](docs/research/cash_policy_evaluation_b4060_20261226.md)，累计 3,290 次回测）：纯规则/个股头/硬开关不替换默认满仓；`Tier 2E` 发现「风格剪刀差 × 波动/回撤」`XGB5`（预测逆回购 `cash_rank_t`）**13/13 折正 IC**、五分位单调（`+5.08% → −0.77%`）。
  - **稳健升级与打包**（[报告](docs/research/b4060_robust_upgrade_20261226.md) · [训练](scripts/research/train_final_b4060_robust.py)）：改为 10 种子固定轮数 `100 + 60`（交替 `depth=5/6`、`mcw=150`、`reg_lambda=30`）后，3 种子年化极差由 `24.3pp` 降至 `9.2pp`（`−62%`），5 种子对半双 `8/10`；叠加 `q60→q90→0%` 平滑软控仓（允许全空仓，均仓 68%），`w40_t1000/t1200` 双 `8/10`（`+42.3%/+33.1%`、`F13 −15.5%`、`OOD_1M +13.7%`）。最终 25 模型打包（`logs/final_model_b4060_robust_20261226/`，`6.18 MB`，`guard=11`）已通过 `2026-12-18` 重载自检。
  - **控仓升级与现金联合实验（2026-12-27，已合入 `main`）**：
    - [控仓 GPU 深模型](docs/research/cash_deep_gpu_20261227.md)：加深树/深度网络未胜 `d=2` 离线预测力，但 **`xgb_d2_def_es`（早停 `~28` 树 + 净化 5 折 OOF 分位）** 消除样本内分位虚高盲点，12 格均值 `F13_POST` **`−10.5% → −1.4%`**（`q60→0%` 转正 `+0.9%`）、`F7 +1.3% → +9.1%`、年化 `+25.7% → +29.7%`。
    - [现金联合排序](docs/research/cash_joint_rank_20261227.md)：单模型未打赢解耦控仓，但 **`C_attn_lam050`** 截面自注意力 `[CASH]` 节点在 1,505 日上呈完美三档单调区分（`−0.058% / +0.653% / +2.428%`）。
    - [双雷达融合](docs/research/dual_radar_fusion_20261227.md)（`112/112` 对齐 `max_diff=0.0`）：简单 50/50 平均不如单用 `r1_def_es`；**`exp_min = min(exp_r1, exp_r2)`** 拿下全场最低 `MDD 6.9%`（`q20→0%` **`3.7%`**）、最高 `F7 +10.4%` 与唯一正 `F13_POST +3.3%`（`q60→0%` 四格全正）；单独平滑化 `r2_c_attn @ q60→0%` 达 4 格均 **`8.25/10`**、`+30.3%`。
- **历史 CNN 变体对照**：固定分批「买三卖一 / 买一卖二 / 买三卖二」账面分别 `6/10、5/10、5/10`；滚动 Top10 为 `2/10`；早期树模型对照见 [prediction_target_and_tree_2026.md](docs/prediction_target_and_tree_2026.md)。[固定分批](docs/research/halfyear_four_arm_band10_results_20261114.md) · [滚动 Top10](docs/research/walkforward_v2_halfyear_results_20261112.md#42-rollingtop_n-变体)
- **未解除门禁（诚实披露）**：`st_verification="unverifiable"`（`history_status` 稀疏异常事件表）、申万 2021 行业回填、默认旧 Parquet `990e3d03e1f9` 的 `000004.SZ` 财务公告日前视、完整持股期差别化股息税账本尚未跑全 10 折，以及 `#8` 稳定性未达 `0.50`、`F12` 走 `adjusted_fallback`。细节见 [证据与门禁总表](docs/evidence_guide.md#工程检查与正式验收)。

### 当前策略决策流转（`B4060_robust`）

每天收盘（T 日）按下图生成买卖意图，次日开盘（T+1）按真实市场规则撮合：

```mermaid
flowchart TD
    subgraph S1["1. 原始输入（全部只用 T 日收盘前已知数据）"]
        A1["个股行情与技术量价（过滤停牌合成行）"]
        A2["财报库（合并累计 YTD，严格公告日后 T+1 生效）"]
        A3["宽基与风格指数（大小盘 / 红利-创业板 / 价值-成长）"]
        A4["全市场统计（波动 / 广度 / 回撤 / 成交）"]
    end

    subgraph S2["2. 特征加工（当日收盘截面）"]
        B1["基础 71 列 + 扩展 64 列（含 20日成交额分位 & 真实股价）"]
        B2["严格 PIT 财务与估值 35 列（ROE/现金流/EP/BM/同比改善）"]
        B3["合计 170 维股票特征"]
        B4["风格与市场 46 维特征（剪刀差 × 波动/回撤）"]
        A1 --> B1
        A2 --> B2
        B1 --> B3
        B2 --> B3
        A3 --> B4
        A4 --> B4
    end

    subgraph S3["3. 双路模型打分（25 个已打包 .ubj 模型）"]
        C1["长周期组：10 个 GPU 树模型（固定 100 轮，深度 5/6）"]
        C2["半年组：10 个 GPU 树模型（固定 60 轮，深度 5/6）"]
        C3["各自转为当日排名后加权：40% 长周期 + 60% 半年"]
        C4["最终全市场股票排名（1 到 ~5,177 名）"]
        C5["控仓组：5 个 CPU 浅层模型（深度 2，预测未来10日跑输逆回购占比）"]
        C6["按训练分位线映射（<=0.5241 满仓，0.5241~0.5911 线性降仓，>=0.5911 空仓）"]
        B3 --> C1
        B3 --> C2
        C1 --> C3
        C2 --> C3
        C3 --> C4
        B4 --> C5
        C5 --> C6
    end

    subgraph S4["4. 买卖决策规则（最多 10 只，无影子账户）"]
        D1["目标总仓位 = 0% ？"]
        D2["清仓卖单：卖出全部持仓"]
        D3["常规卖出：已有持仓跌出前 1,000 名 -> 卖出"]
        D4["超仓减仓：总市值 > 目标仓位 x 1.05 -> 按比例减至目标（100股取整）"]
        D5["买入候选：取全市场前 100 名"]
        D6["过滤：剔除已持有 + 20日均成交额底 10% + 股价低于 2.0 元"]
        D7["补足空槽（总持仓 <= 10 只），单只金额受目标仓位/10 与可用现金封顶"]
        C6 --> D1
        D1 -- "是" --> D2
        D1 -- "否" --> D3
        C4 --> D3
        D3 --> D4
        C4 --> D5
        C6 --> D7
        D5 --> D6
        D6 --> D7
    end

    subgraph S5["5. 次日开盘执行（T+1 backtest-core）"]
        E1["真实未复权开盘价撮合：涨停买不进 / 跌停卖不出 / T+1 锁定 / 100股整手"]
        E2["扣除历史印花税 / 过户费 / 佣金 / 股息税压力"]
        E3["更新现金、持仓与净值 -> 次日继续"]
        D2 --> E1
        D4 --> E1
        D7 --> E1
        E1 --> E2
        E2 --> E3
    end
```

`2026-12-18` 自检示例：`5,177` 只在交易股 → 过滤底 `10%` 成交额与 `< 2.0 元` 后剩 `4,557` 只（前 18 名冷门股被挡掉）；风险分 `0.4774 < 0.5241` → 目标仓位 `100%`。代码实现：[train_final_b4060_robust.py](scripts/research/train_final_b4060_robust.py) · [eval_cash_policy_b4060.py](scripts/research/eval_cash_policy_b4060.py) · [target_strategy.py](backtest/cnn_adapter/target_strategy.py)。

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
