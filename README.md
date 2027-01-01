# CNN 股票策略研究

本项目用排序模型（CNN-Transformer 及全市场 PIT XGBoost 对照）为 A 股选股，再通过 `backtest-core` 真实账户回测检验收益。

**目前尚无策略通过正式验收。** 正式验收须只用决策时已知信息，扣除交易成本、滑点与完整税后股息税，主窗收益非负且严格跑赢沪深300，通过半年滚动与参数稳定性验证，且持仓、锁定、未上市权益与活跃买单去重后任意时刻 ≤ 10 只。

- **数据现状**：历史 v2 CNN 基线截至 `2026-09-30`；`2026-12-26` 已接入 `Z:/prd/` 最新数据至 `2026-12-18`（含 1 个月留出窗 `2026-11-19..2026-12-18`）。正式执行门禁（ST 封闭名册、完整持股期差别化股息税账本）仍未解除。
- **导航**：运行与开发契约见 [AGENTS.md](AGENTS.md) · 文档总导航见 [docs/README.md](docs/README.md) · 口径与门禁见 [evidence_guide.md](docs/evidence_guide.md) · 研究报告总目录（AI/详表）见 [docs/research/AGENTS.md](docs/research/AGENTS.md)。

## 策略现状

| 方案（数据 / 税口径） | F1–F10 | 关键指标 | 新数据 / OOD | 状态 |
|---|---:|---|---|---|
| **`B4060_robust_v2`（10 种子选股 + 双雷达谨慎控仓）** | **`7.58`**（12格均） / **`8.00`**（`q60→0%`） | `F2..F10` `7.17/9`；`q20→0%` 中位 `MDD 3.8%`、`F7` 峰值回撤 `21.0%`、最惨单折 `−0.1%`（4格均 `MDD 3.7%`）；`q60→0%` 均仓 `59.2%` | `F11 +3.8–9.0%` · `F12 −4.6~+1.9%`* · `F13 +5.1~+11.0%` · `OOD_1M +13.0–14.0%` | 当前全历史主基线（28 模型 `6.86 MB`）[总表](docs/research/b4060_robust_v2_baseline_20261227.md) · [融合报告](docs/research/dual_radar_fusion_20261227.md) |
| **`B4060_robust_v2 + F1_rg_fs_v1`（`F9+` 最小列快照 Ridge + 滚动联合回归动态配权）** | 仅 `F9+`（`2024+`） | `radar_mean12`（`F9..OOD_1M`）：`w30` `4.75/6`、`pe 5.67`、年化中位 `+32.9%`（基线 `+32.6%`）、夏普 `+1.54`（基线 `+1.70`）、回撤 `7.2%`（基线 `8.2%`）、最差折 `−0.8%`（基线 `−4.3%`）、`F12m 13.3%`（基线 `21.0%`）、离线 T10 IC `+0.0439` | `F9..F13` 非重叠 `w30` `+22.4%`、`mddM 6.4%`、`worst −0.8%`；`q20→0%` `w60` `5.00/6`、`mddM 3.9%`、`F12m 10.7%` | `F9+` 快照增强冻结候选（`artifacts/candidates/f1_rg_fs_v1/`，待 `2026-12-18` 后真前瞻）[归档报告](docs/research/snap_f1_full_5206_20270101.md) |
| `v2 half_year` CNN `target(100,500)`（截至 2026-09-30，税前） | 6/10（归零 5/10） | 中位累计 `+13.17%`、#7 `8/10`、#8 `−0.066`；`(100,0)` `7/10`（归零 `6/10`） | 仅截至 2025-09-30 | 历史基线对照 [报告](docs/research/walkforward_v2_halfyear_results_20261112.md) · [预注册](docs/research/walkforward_prereg_v2_20261109.md) |
| `v2 expanding` CNN `target(100,500)`（截至 2026-09-30，税前） | 6/10 | 五年连续账户 `+89.20%`（含 27.6 万元陈旧估值） | 仅截至 2025-09-30 | 历史对照 [报告 §2.2](docs/research/walkforward_v2_results_20261110.md#22-连续账户跨折不重置资金) |
| `0017` v2 F3 联合仓位学习（单折税前） | 单折 | 联合 `−15.04%` vs 零更新 `−25.98%` vs 沪深300 `−14.35%` | — | 探索对照 [回放](docs/archive/f3_0017_full_candidate.md) · [计划](docs/research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划) |

*\* `F12` 因原始库存在 `open=0.0` 异常走 `adjusted_fallback`。*

- **当前主基线配置（`B4060_robust_v2`，28 个模型）**：
  - **选股器**：5,215 股 170 维 T+1 PIT 面板（基础量价、相对流动性/股价与合并累计 YTD 财务估值），`40% exp_fix100`（10 个固定 100 轮 GPU 树）+ `60% hy_fix60`（10 个固定 60 轮 GPU 树），`depth=5/6`、`mcw=150`、`reg_lambda=30`；买入带前 `100` 名，剔除当日 20 日均成交额底 `10%` 与 `raw_vwap < 2.0 元`，跌出前 `1,000` 名卖出，最多 `10` 只。
  - **控仓器（双雷达谨慎法 `min(雷达1, 雷达2)`）**：雷达 1 为 5 个深度 2 早停控仓树（`xgb_d2_def_es`，净化 5 折 OOF 分位），雷达 2 为 3 个截面自注意力 `[CASH]` 节点模型（`C_attn_lam050`，连续分差 `c_z_top100`）；默认档 `q20→q90→0%`（同时存盘 `balanced q60→0%`、`soft_floor_50` 预设）。本地封包位于 `artifacts/baseline/b4060_robust_v2/`（`30` 文件、`6.86 MB`，已入库）。[总表](docs/research/b4060_robust_v2_baseline_20261227.md) · [打包脚本](scripts/research/train_final_b4060_robust_v2.py)
  - **`F9+` 快照增强候选（`F1_rg_fs_v1`，不覆盖主基线）**：基于全市场 5,206 股最小 21 列 L2 快照提取的 85 维 `F1_no_chip_vp` 特征（剔除 `chip/vp`）+ `Ridge(alpha=5e4)`，并冻结**自由尺度全市场滚动联合回归**（`y_r ~ b1*rb + b2*rr; w_t = clip(b2/(b1+b2), 0, 0.35)`，`guard=11`，主档 `w30`、伴随档 `w60`）。封包位于 `artifacts/candidates/f1_rg_fs_v1/`（等待 `2026-12-18` 后真前瞻验真）。[归档报告](docs/research/snap_f1_full_5206_20270101.md) · [打包脚本](scripts/research/pack_f1_rg_fs_v1.py)
- **其他研究对照**：固定分批「买三卖一 / 买一卖二 / 买三卖二」账面分别 `6/10、5/10、5/10`；滚动 Top10 为 `2/10`；树与目标对照见 [prediction_target_and_tree_2026.md](docs/prediction_target_and_tree_2026.md)，其余研究报告见 [研究报告总目录](docs/research/AGENTS.md)。[固定分批](docs/research/halfyear_four_arm_band10_results_20261114.md) · [滚动 Top10](docs/research/walkforward_v2_halfyear_results_20261112.md#42-rollingtop_n-变体)
- **未解除门禁与当前局限**：`st_verification="unverifiable"`（`history_status` 为稀疏异常事件表）、申万 2021 行业回填、默认旧 Parquet `990e3d03e1f9` 的 `000004.SZ` 财务公告日前视、静态 `20%` 现金股息预扣压力口径（完整持股期差别化股息税账本待补全）、`#8` 稳定性未达 `0.50`、`F12` 走 `adjusted_fallback`、雷达 2 分位线目前取自非重叠测试折 `F1..F13_POST`（`1,505` 日）而非训练期 OOF，以及尚无 `2026-12-18` 之后未参与选参的新数据。细节见 [证据与门禁总表](docs/evidence_guide.md#工程检查与正式验收)。

### 当前策略决策流转（`B4060_robust_v2`）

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

    subgraph S3["3. 选股 + 双雷达控仓（28 个已封包模型）"]
        C1["长周期组：10 个 GPU 树模型（固定 100 轮，深度 5/6）"]
        C2["半年组：10 个 GPU 树模型（固定 60 轮，深度 5/6）"]
        C3["各自转为当日排名后加权：40% 长周期 + 60% 半年"]
        C4["最终全市场股票排名（1 到 ~5,177 名）"]
        C5["雷达 1：5 个控仓小树（深度 2，早停 + 样本外分位线）"]
        C6["雷达 2：3 个截面自注意力现金雷达（算现金相对前100名分差）"]
        C7["谨慎法：各自按 q20→q90→0% 线性映射后取较低仓位 min(雷达1, 雷达2)"]
        B3 --> C1
        B3 --> C2
        C1 --> C3
        C2 --> C3
        C3 --> C4
        B4 --> C5
        B3 --> C6
        B4 --> C6
        C5 --> C7
        C6 --> C7
    end

    subgraph S4["4. 买卖决策规则（最多 10 只，无影子账户）"]
        D1["目标总仓位 = 0% ？"]
        D2["清仓卖单：卖出全部持仓"]
        D3["常规卖出：已有持仓跌出前 1,000 名 -> 卖出"]
        D4["超仓减仓：总市值 > 目标仓位 x 1.05 -> 按比例减至目标（100股取整）"]
        D5["买入候选：取全市场前 100 名"]
        D6["过滤：剔除已持有 + 20日均成交额底 10% + 股价低于 2.0 元"]
        D7["补足空槽（总持仓 <= 10 只），单只金额受目标仓位/10 与可用现金封顶"]
        C7 --> D1
        D1 -- "是" --> D2
        D1 -- "否" --> D3
        C4 --> D3
        D3 --> D4
        C4 --> D5
        C7 --> D7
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

`2026-12-18` 自检示例（`28` 模型 SHA-256 全验）：`5,177` 只在交易股 → 过滤底 `10%` 成交额与 `< 2.0 元` 后剩 `4,557` 只；雷达 1 风险分 `0.4865`（`q20=0.4839` → `96.8%`）、雷达 2 分差 `-4.313`（`<< q20=-3.510` → `100%`）→ 谨慎法推荐 **`96.8%`**（切 `q60→0%` 均衡档为 `100%`）。代码实现：[train_final_b4060_robust_v2.py](scripts/research/train_final_b4060_robust_v2.py) · [eval_dual_radar_fusion.py](scripts/research/eval_dual_radar_fusion.py) · [target_strategy.py](backtest/cnn_adapter/target_strategy.py)。

**每日策略产出入口**（CNN 侧仅做推理）：`scripts/b4060_daily_strategy.py` 读取 quant-dev `scripts/export_b4060_panel.py` 导出的 `train_data_b4060/`（优先 `daily/<YYYY-MM-DD>/` 快照，缺则回退 `panel/` + `p_style_idx.parquet`），完成 29 文件 SHA-256 校验与 28 模型推理，写入按日幂等的 `logs/b4060_daily_strategy/ledger.json`（含 `candidates_top10` / `radar` / `target_exposure`）。

```bash
# 默认导出根 = <QUANT_DATA_ROOT or ~/code/quant-data>/<env>/train_data_b4060
.venv/bin/python scripts/b4060_daily_strategy.py --env prd --date 2026-12-31
```

### 术语说明

- **折（F1–F10）**：互不重叠的半年测试窗（F1 `2020-10..2021-03`，F10 `2025-04..2025-09`）；`B4060` 另扩展至 `F11`（`25Q4–26Q1`）、`F12`（`26Q2–26Q3`）、`F13_POST`（`26.10–12`）与 `OOD_1M`（`26.11.19–12.18`）。
- **排名带策略 `target(target_size, sell_buffer)`**：从前 `target_size` 名为最多 10 个槽位补仓，跌出 `target_size + sell_buffer` 卖出。
- **H10 / `expanding` / `half_year`**：H10 为 `open[t+11]/open[t+1]-1`；`expanding` 从 `2015-07` 逐折延长训练窗，`half_year` 训练恰半年。
- **七点稳定性（#7/#8/#9）**：在主退出阈值邻域 7 点回测；#7 检查内侧五点超额同号，#8 检查留一法 Spearman（均值 ≥ 0.5 且 10/10 有定义），#9 检查平台极差（≤ 15pp）。
- **PIT / ST / #3**：PIT 指仅用决策时已知信息；ST 为特别处理股票；#3 冻结判据统计持仓、锁定与未上市权益并集 ≤ 10（现行目标另计活跃买单）。[完整口径](docs/evidence_guide.md#主窗与验收计数)
- **0017 / U0 / UD / E0**：0017 为 F3 仓位学习运行号；E0 为 `relative` 归一化对照；U0/UD 为旧 D0 候选池与防御子集。[原 D0 设计](docs/research/NEXT_EXPERIMENT_PLAN.md#原-d0-冻结设计)

## 默认训练与数据契约（速览）

详细命令、归一化分组与测试基线以 [AGENTS.md](AGENTS.md) 和 [per_code_normalization_spec.md](docs/per_code_normalization_spec.md) 为准（不在此重复展开）：

- **默认数据**：由 `config/paths.py` 跨平台解析（Windows 根 `Z:`，Linux 根 `~/code/quant-data`），优先 `v14_panel/...2fb22cbff370.parquet`（存在时），否则回退 `990e3d03e1f9.parquet`（过滤 `is_trading=False`，旧财务列有公告日前视）；`26c3db036a26` 为历史复现文件。
- **默认特征与标签**：`relative` 归一化，`F=80`（52 原始 + 1 共享掩码 + 16 截面排名 + 11 市场因子），`T=60`，`H10`，52 类（51 边界 `linspace(-0.38,0.38,51)`）；默认切分 `2013-01-01~2025-06-30` / `2025-07-01~2025-12-31` / `2026-01-01~`。
- **历史成员与回测**：按折训练可选 `--context-membership past_only_v1`（见 [AGENTS.md](AGENTS.md#历史成员选择)）；回测统一走 `backtest/cnn_adapter/`（基准 `000300.SH`，费用口径见 [evidence_guide.md](docs/evidence_guide.md#数据交易费用与收益边界)）。
- **冻结快照**：`scripts/frozen/*` 只读归档（禁生产 import）；[README_TRAINING_CHAIN.md](README_TRAINING_CHAIN.md) 仅为 2026-09-01 历史交付快照。
