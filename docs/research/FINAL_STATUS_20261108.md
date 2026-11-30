# 项目历史状态快照（2026-11-08 至 2026-11-12）

> **读表提示。** §1.3 的「预注册 expanding、实跑 half_year」指旧 D0 八折。§10.9 和 §10.10 分别记录后来的 v2 expanding 与 v2 half_year，两条十折线均已实跑。[协议与折集对照](../evidence_guide.md#折集训练窗与策略)

> 当前进展与后续工作见 [实验计划](NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划)。
> 所有数字均从 `logs/` 下现存产物读取，未重跑任何实验。
> 需要机制细节时按下文表格跳到对应专题报告。
>
> **11 月 11 日的状态见 §10，11 月 12 日的半年十折补充见 §10.10。** 11 月 11 日的 v2 联合通过数为 6/10，18 点网格已汇总、
> 网格 1 已完成 3/6；第一门 F10 单折 PASS；E1/E2 信号层诊断完成（无晋级依据）、
> E3 未测；beta 诊断 H1 不成立；三项门禁仍未解除。§1–§9 为历史章节，未改写。

---

## 1. 验收目标对照

| 验收要求 | 当前状态 | 证据 |
|---|---|---|
| 扣除交易成本后收益非负 | **6/8 折**（需 7/8） | F1 `−13.13%`、F5 `−15.89%` 为负 |
| 严格跑赢同期沪深300 | **6/8 折**（需 7/8） | F5、F6 跑输；F1 收益为负但超额为正 |
| 收益非负 **且** 跑赢（联合） | **5/8 折**（需 7/8） | F1、F5、F6 未通过 |
| 实际持仓始终 ≤10 只 | ✅ 八折峰值均 10 | `ExecutionOccupancy` code 并集口径（持仓 ∪ 冻结 ∪ 未上市送转权益）；`summary.json` `per_fold.*.peak_holdings = 10` |
| 数据截至 2026-09-30 | ✅ | parquet footer `end_date=20260930`，`rows=12,404,539`，`cols=70` |
| 无未来函数 / 特征泄漏 | **部分验证，仍有未解除项** | 见 §1.1 |
| 滚动验证（半年训练 + 半年测试） | ✅ 已做，但**协议偏离预注册** | F1–F8 实跑 `train_protocol=half_year`；预注册写的是 `expanding`，见 §1.3 |
| 参数稳定性 | ❌ | §5 判据 #7 / #8 / #9 未通过（见 §2） |

### 1.1 「无未来函数」的逐项证据状态

**已验证（有可复核产物或代码契约）**

| 项目 | 结论 | 证据 |
|---|---|---|
| dataset 管线不变量 + 17 项探针 | 无泄漏 | `causality_audit_20261101.md` |
| 推理名单不依赖未来标签 | 成立 | `require_labels=False`，长度门槛改为只需 `seq_len`（commit `8896234`） |
| 股本 `TOT_SHARE` 时点 | 按 `max(公告日, 变动日)` 可知，首条记录前 NaN（不 bfill） | PIT 修复版 parquet（`990e3d03e1f9`）；单位万股 |
| 财务因子 | 逐版本 as-of + 公告日 T+1 | quant `a47e233`（修复财务 PIT 前视） |
| 训练/验证/测试窗口 | 半年训练窗由 `walkforward_folds.py` 单点派生 | `fold_for_protocol(fold, "half_year")` |

**未解除（明确仍是缺口）**

| 项目 | 现状 | 影响 |
|---|---|---|
| 执行状态门禁 | `formal_execution_gate_passed = false`；`st_verification = "unverifiable"`；八折全部 `unverifiable` | ST / 停牌稀疏表覆盖不足，无法证实买入日真实交易状态 |
| 行业 PIT 前视 | 申万 2021 版新增行业（煤炭/石油石化/环保/美容护理）被回溯到 1999 年且未在改版日剔除 | `industry_pit_audit_20261105.md`；因此任何「行业中性化」结论都不能声称 PIT 合规 |
| 税务 | `dividend_tax_status = "pretax"`；`cash_tax_is_actual = false` | 税后口径未达成；`walkforward_continuous.py` 显式标注 `pretax_dividends_raw_plus_historical_fees_NOT_complete_after_tax` |

### 1.2 八折主档明细（完整日历口径，seed=42）

| 折 | 累计收益 | 年化 | 年化超额 | 峰值持仓 | 收益非负 | 超额为正 | 联合 |
|---|---:|---:|---:|---:|---|---|---|
| F1 | −13.13% | −25.08% | +2.13pp | 10 | ✗ | ✓ | ✗ |
| F2 | +2.65% | +5.29% | +25.81pp | 10 | ✓ | ✓ | ✓ |
| F3 | +17.93% | +40.25% | +21.21pp | 10 | ✓ | ✓ | ✓ |
| F4 | +2.54% | +5.09% | +23.60pp | 10 | ✓ | ✓ | ✓ |
| F5 | −15.89% | −30.09% | −22.00pp | 10 | ✗ | ✗ | ✗ |
| F6 | +0.08% | +0.16% | −24.48pp | 10 | ✓ | ✗ | ✗ |
| F7 | +35.52% | +87.53% | +104.62pp | 10 | ✓ | ✓ | ✓ |
| F8 | +20.48% | +43.44% | +2.55pp | 10 | ✓ | ✓ | ✓ |

计数：**收益非负 6/8、超额为正 6/8、联合通过 5/8**。

读法：F1 的收益为负但超额为正（基准跌得更多）；F6 收益微正但大幅跑输基准。

### 1.3 训练窗口：实跑 half_year，预注册是 expanding

**主链路实际训练窗**（`logs/walkforward_d0/F{1..8}/run_s42/run_identity.json`，8/8 一致）：

| 折 | `train_protocol` | 训练窗 | `n_train` |
|---|---|---|---:|
| F1 | `half_year` | 2020-10-01 ~ 2021-03-31 | 407,764 |
| F2 | `half_year` | 2021-04-01 ~ 2021-09-30 | 457,593 |
| F3 | `half_year` | 2021-10-01 ~ 2022-03-31 | 465,234 |
| F4 | `half_year` | 2022-04-01 ~ 2022-09-30 | 508,591 |
| F5 | `half_year` | 2022-10-01 ~ 2023-03-31 | 505,310 |
| F6 | `half_year` | 2023-04-01 ~ 2023-09-30 | 539,868 |
| F7 | `half_year` | 2023-10-01 ~ 2024-03-31 | 531,390 |
| F8 | `half_year` | 2024-04-01 ~ 2024-09-30 | 562,461 |

每折训练窗 = `train_end` 往前 **6 个完整日历月**；`val` / `test` 与折表逐位相同。
这些身份记录与 `logs/walkforward_d0_fullcalendar/manifest.json` 的
`train_identity_sha256` 逐字节绑定（实测 8/8 的 `run_identity.json` 原始字节 SHA256
与该字段完全一致），因此预测确实来自上述 checkpoint。

**协议偏离**：预注册 `walkforward_prereg_20261101.md:20-22` 规定的是
`expanding window`（`train` 从 2013-01-01 起膨胀），全文无 `half_year` 字样。
`half_year` 的授权来自 `docs/research/NEXT_EXPERIMENT_PLAN.md` §8.1（「用户要求的主训练方案」），
属**已记录的协议偏离**，说明见 `d0_halfyear_20261106.md`。

由此产生一条事实边界：**「预注册 expanding + 当前 D0 数据」这个组合从未执行**。
现存 expanding 产物在 `logs/walkforward/`，其 `run_identity.json` 指向旧 parquet
`train_data_v1_F60_20130101-20260831_26c3db036a26.parquet`（含前视问题、已停用），
`n_train` F1 = 921,965 / F8 = 1,246,292，**与当前 D0 不可对比**。
half_year 相对该旧运行的样本量缩水 **55.8% / 54.9%**（F1 407,764 vs 921,965；F8 562,461 vs 1,246,292）。

> **误导字段警示**：`logs/walkforward_d0_fullcalendar_bt/F*/backtest.json` 的
> `fold.train_start` 恒为 `2013-01-01`。它来自 `fold.as_dict()` 的默认折对象，
> **不参与任何取数或回测决策**（回测只消费 preds），也不反映实际训练窗。
> 真实训练窗只能从 `logs/walkforward_d0/<F>/run_s42/run_identity.json` 读取。

### 1.4 训练起点的数据可用性约束

训练窗能往前推多远，受因子非空率限制。实测（`is_trading=True` 行，按年）：

| 因子组 | 2013 | 2014 | 2015 | 2016+ |
|---|---:|---:|---:|---:|
| R 组 `roe` / `net_margin` / `roa` | **0%** | 0%→68% | 99% | 99%+ |
| R 组 `gross_margin` | **0%** | 66% | 96% | 97%+ |
| R 组 `debt_to_equity` | 0%→69% | 99% | 100% | 100% |
| N 组两融（12 列） | 9–22% | 22–31% | 29% | 25%→66%（长期稀疏） |

`roe` / `net_margin` / `roa` 的转折点在 **2014-05**（14% → 99%）。2015-07-01 起，
R 组 5 个财务因子的整体非空率为 **97.0%~99.8%**（`gross_margin` 最差 97.01%），逐年稳定。

因此 **2015-07-01 是当前数据下可用的最早训练起点**：再往前会把"财务因子全为 0"
的伪信号喂进模型（缺失由 `transform_kernel.py:61` 统一填 0）。

**剩余缺失是结构性的，不是随机采样失败。** 2015-07~2024-12 实测，R 组缺失主要来自
"整只股票全期 100% 缺失"：

| 因子 | 100% 缺失的代码数 | 占行数 |
|---|---:|---:|
| `gross_margin` | **123** | **2.55%** |
| `roe` / `roa` | 10 | 0.19% |
| `net_margin` | 9 | 0.17% |
| `debt_to_equity` | 10 | 0.19% |

典型如 000001.SZ（平安银行）、600999.SH（招商证券）等金融股——**不披露毛利率**。
因此 `gross_margin` 的"缺失填 0"实际编码的是"该股属于不披露毛利的行业"，
而非数据采集缺口。这一点使"加 mask 恢复信息"的价值进一步降低。

> **`g9_observed_mask` 的实际覆盖**：源列 `G9_OBSERVATION_SOURCE`
> （`data/schema.py:107-116`）共 18 列 = **N 组 12 列 + G 组 6 列**，实测 R 组命中 0/16。
> 但 **G 组 6 列与 N 组前 6 列是同一底层序列的不同表示**（`*_raw` vs rank/ts），
> 实测 8,619,962 行 finite 逐位相同 → **G 组对 mask 的边际贡献为 0，18 列实际只有 12 个独立缺失模式**。
> 另外 mask 是逐行 OR：mask=1 不代表该行所有 N 列都有值
> （2015-07~2024-12 实测 mask=1 的行中有 4.6% 至少一列 N 缺失）。
> R 组财务因子的"缺失填 0"对模型完全不可见；在 3% 量级下这被视为可接受。
> 若要处理，正确做法是扩大观测源或单独加 mask（会使 F 80→81，
> 并连带影响模型首层、缓存 key、scaler 持久化与 `DEFAULT_CS_RANK_FEATURES`）。

**N 组两融的真实形态**（2015-07~2024-12，按代码）：

| 类别 | 代码数 | 占行数 |
|---|---:|---:|
| 全期 100% 缺失 | **1,661** | **35.14%** |
| 全期 100% 有值 | 603 | 15.88% |
| 部分有值 | 2,833 | 48.98% |

即两融数据的"缺失"很大程度是**该股票不是两融标的**，同样是结构性而非随机。

### 1.5 标签构造与离散化

| 项 | 口径 | 代码 |
|---|---|---|
| 未来收益 | `future_ret[t] = open[t+1+10] / open[t+1] − 1`（两个开盘价，horizon=10） | `data/labels.py:6-19` |
| 截面均值 | 按 `kline_time` 逐日、对数据集内**全部 code** 各自未减均值的 `future_ret` 求算术平均，仅纳入 finite 值；**不是**用指数收益代替 | `data/labels.py:118-148`、`data/dataset.py:277-298` |
| 标签模式 | `LABEL_MODE=excess`（`future_ret − 当日截面均值`） | `data/dataset.py` `_apply_excess_labels` |
| 离散化 | `np.digitize` 分 52 类；`DEFAULT_BINS = np.linspace(-38,38,51)/100`（范围 ±0.38） | `config/defaults.py:31` |
| 类中心 | 由 BINS 派生 52 个中心，两尾各外推半步（`bins_to_centers`） | `config/defaults.py:34-59` |
| 损失 | `EMDLoss`，`p=2`、`label_smoothing=True`、`smooth_eps=0.1` | `criterion/emd_loss.py:117-159`、`config/defaults.py:96` |

---

## 2. §5 十条判据的当前状态

来源：`logs/walkforward_d0_fullcalendar_bt/summary.json` → `criteria.target`。
分母为 8 个验收折 F1–F8。

| 判据 | 当前值 | 门槛 | 通过 |
|---|---|---|---|
| #1–#3 单折三条件（收益非负 / 超额为正 / 持仓 ≤10） | F2/F3/F4/F7/F8 全通过；F1（收益负）、F5（收益负 + 超额负）、F6（超额负）失败 | 逐折 | 5/8 折全通过 |
| #4 联合通过折数 | **5/8** | ≥7 | ❌ |
| #5 负超额折数 | **2**（F5、F6） | ≤3 | ✅ |
| #6 均超额（去最好折） | **+0.0412**（+4.12pp，**均值口径**） | >0 | ✅ |
| #7 邻域同号 | **false** | true | ❌ |
| #8 排名 Spearman（均值） | **0.3916** | ≥0.5 | ❌ |
| #9 平台极差（最大） | **0.2426** | ≤0.15 | ❌ |
| #10 因果性 | 见 `tests/`（本脚本不判定），§1.1 | — | 部分 |

**#6 的统计口径（已裁决）**：判据本体固定为**「剔除最好折后的算术平均」**
（`walkforward_eval.py:1200`，`np.mean(ordered[1:])`），**不改为中位数**。
中位数仅作并列报告字段，不参与通过判定。

F1–F8 主档（100/500）的两种口径并列：

| 统计量 | 年化超额 | 累计超额 |
|---|---:|---:|
| 均值 | **+16.68pp** | **+7.25pp** |
| 中位数 | +11.88pp | +5.14pp |
| #6 本体（去最好折均值） | **+4.12pp** | — |

（去最好折后的中位数口径为 +2.55pp，**仅供参考，不是判据**。）

补充读数：

- #8 逐折 Spearman：F1 −0.263、F2 +0.156、F3 +0.503、F4 +0.756、F5 +0.447、F6 +0.802、F7 +0.781、F8 −0.049
- #7 邻域为 6 点网格 `{80,100,120} × {200,500}`，映射退出阈值 `{280,300,320,580,600,620}`
- **#7 失败仅由 F1 一折驱动**：其余 7 折邻域内超额符号与主参数一致。F1 主参数超额 +2.13pp，
  邻域内 (80,500) 为 −1.97pp、邻域跨度 [−1.97pp, +10.45pp] → 主参数恰好落在零附近。
- **#9 失败由 3 折驱动**：邻域极差超 0.15 的是 F2 (0.1705)、F6 (0.2426)、F7 (0.1734)；
  其余 5 折在门槛内（F1 0.1242、F3 0.1352、F4 0.0666、F5 0.1070、F8 0.0773）。
- **`sell_buffer` 方向在折间分化**：target=100 时 buffer=0 相对 buffer=500 的超额差，
  F1 +20.24pp / F2 +15.00pp / F8 +13.28pp 为正，F7 −71.01pp / F6 −20.32pp / F5 −13.59pp 为负。
  全八折平均超额 buffer=0 为 +8.06pp、buffer=200 为 +17.18pp、buffer=500 为 +18.83pp
  → **不能用单折（如 F1）推断「buffer=0 更优」**。

### 2.1 全 18 点参数网格：没有点达到 7/8

**网格的真实结构**：这 18 个点是**同一策略的 18 个退出阈值**，不是 18 个独立策略。
退出条件只有一条 `rank > target_size + sell_buffer`（`target_strategy.py:352`），
所以 `target_size` 与 `sell_buffer` 只通过**它们的和**影响结果：

| 阈值 (`target_size + sell_buffer`) | 点 | joint | nonneg | 八折平均年化超额 |
|---:|---|---:|---:|---:|
| 60 | (60,0) | 2 | 3 | +2.22pp |
| 80 | (80,0) | 3 | 4 | +4.72pp |
| 100 | (100,0) | 4 | 4 | +8.88pp |
| 120 | (120,0) | 5 | 5 | +7.82pp |
| 150 | (150,0) | 5 | 5 | +11.73pp |
| 200 | (200,0) | 5 | 5 | +12.97pp |
| 260 | (60,200) | 4 | 4 | +12.23pp |
| 280 | (80,200) | 4 | 4 | +17.89pp |
| 300 | (100,200) | 5 | 5 | +18.55pp |
| 320 | (120,200) | 5 | 5 | +18.54pp |
| 350 | (150,200) | 5 | 5 | +17.11pp |
| **400** | **(200,200)** | **6** | **6** | **+18.75pp** |
| 560 | (60,500) | 5 | 6 | +17.05pp |
| 580 | (80,500) | 5 | 6 | +19.05pp |
| **600** | **(100,500)**（主参数） | **5** | **6** | +16.68pp |
| 620 | (120,500) | 5 | 6 | +20.30pp |
| 650 | (150,500) | 4 | 6 | +18.76pp |
| 700 | (200,500) | 5 | 6 | +21.13pp |

- **已测阈值区间 60 ~ 700，18 个互异取值（无重复）**；**700 以上从未测过，60 以下也从未测过**。
- 唯一 6/8 点在**阈值 400**（`(200,200)`），主参数 `(100,500)` 的阈值是 600、joint = 5。
- 阈值与 joint 的关系**非单调**：400 达 6/8，650 掉到 4/8，700 又回到 5/8。
- `nonneg` 在阈值 ≥ 560 的 6 个点**全部为 6/8**；阈值 ≤ 400 的 12 个点分布在 3~6（多数 4~5）。

| 指标 | 最大值 | 达到该值的点 |
|---|---:|---|
| 联合通过折数 | **6/8** | `(200,200)`（阈值 400），**唯一** |
| 收益非负折数 | **6/8** | 阈值 ∈ {400, 560, 580, 600, 620, 650, 700} 共 7 点 |
| 达到 7/8 的点 | **0 / 18** | — |

联合通过分布：6/8 有 1 点、5/8 有 11 点、4/8 有 4 点、3/8 有 1 点、2/8 有 1 点。

**`target_size` 单独不改变买入集合**：D0 下 504 笔 filled 买入的当日预测名次为
中位 2、最大 10、最小 1，**没有一笔落在 11–100 名**。原因是 `_buy_orders` 先跳过已占用 code
再取 `candidates[:slots]`，`slots = 10 − 已占用数`，而 `buy_band` 长度（60–200）远超空槽数
（`target_strategy.py:463-465`）。因此 `target_size` 在这组网格内的唯一可观测作用是
**改变退出阈值**（`target_size + sell_buffer`），不是改变持仓规模或买入范围。

**含义（限定范围）**：主参数 (100,500) 的 5/8 在这组**预先定义的离散网格**内不是孤立点
（5/8 有 11 个点并列），且网格内**没有任何参数点**达到验收门槛 7/8。

本结果只能说：**该预注册网格未找到达标点**。它**不能**推出「任何参数都不可能达标」
（阈值 >700 与 <60 均未验证），也**不是**「参数稳定性证明表现不依赖偶然取值」——
#7/#8/#9 三条判据实际仍全部失败（见上表）。未测阈值属于 §5.1 第 3 项的
「未做实验」，不再是禁止项。

**逐折 × 18 点的通过率揭示瓶颈位置**：

| 折 | 联合通过 | 收益非负 | 超额为正 |
|---|---:|---:|---:|
| F1 | 1/18 | 1/18 | 16/18 |
| F2 | 15/18 | 15/18 | 18/18 |
| F3 | **18/18** | 18/18 | 18/18 |
| F4 | 15/18 | 15/18 | 18/18 |
| F5 | **0/18** | **0/18** | **0/18** |
| F6 | **0/18** | 6/18 | **0/18** |
| F7 | **18/18** | 18/18 | 18/18 |
| F8 | 15/18 | 18/18 | 15/18 |

**F5 在全部 18 个参数点上收益与超额同时为负；F6 在全部 18 个点上超额为负。**
相反 F3、F7 在全部 18 个点上通过。

在这组网格内，「收益非负 6/8」的上限由 F1/F5/F6 三折决定：要跨到 7/8，
须让 F5 或 F6 中至少一折在某个参数点转为达标，而本网格内**不存在**这样的点
（F5 最好点收益 −12.00% / 年化超额 −15.14pp；F6 最好点收益 +5.88% / 年化超额 −12.64pp）。
- `rolling` 主档：联合通过 2/8、负超额 4 折、#6 为 −0.1148、#8 均值 0.775、#9 极差 0.0778 —— 该档同样未通过 #4/#5/#6

### 2.2 两类稳定性网格（网格 2 已落成 v2 代码，网格 1 未实施）

现有 18 点是**单一维度上的大间隔扫描**，无法回答"参数面是否连续"。验证稳定性需要两类互补的网格：

| | 网格 1 | 网格 2 |
|---|---|---|
| 对象 | 模型层参（`d_model`/`nhead`/`layers`/`kernels`/`dropout`/`seq_len`）+ 训练随机数（seed） | 交易参数（准入 + 退出） |
| 是否需要重训 | **是** | 否（复用同一批 preds） |
| 目的 | 换模型/换种子后结论是否同号 | 参数面是否有平台、是否为噪声拟合 |
| 现状证据 | 71 个历史 run 的六项结构超参 **100% 一致**，无第二组取值（§5.1 第 2 项） | D0 的 18 点覆盖阈值 60~700；v2 已落成显式阈值网格 `{590,595,598,600,602,605,610}`（`v2_pipeline.py` `NEIGHBORHOOD_THRESHOLDS`，band=5，主阈值 600），尚未跑 |

**网格 2 的设计要点**：局部邻域小步长（如 step 2/5），而非继续扩大现有 18 点网格。
原因：现有间隔 20~160 个名次已改变策略口径，扩大它不能证明平滑性。
v2 通过 `walkforward_eval.py --thresholds` 固定 `target_size=100` 后逐阈值回测
（`walkforward_eval.py:746-763`），每个阈值只跑一次。

**执行前必须接受的事实**：主参数 600 附近持仓日 rank 分布极稀——
600±2 仅 7 个持仓日（0.08%）、600±5 仅 13 个（0.15%）、600±20 仅 62 个（0.74%）
（样本 8,397 个持仓日）。这只说明**基线路径上微扰触发面窄**，
**不能推出"结果不变"**：任一次卖出时点变化都会改变回款日 → 买入预算 → 后续持仓集合
→ 后续 rank 判定，路径依赖可发散。真实差异必须实际回测。

**判据缺口**：现有 `#7` 的"邻域"定义（`walkforward_eval.py:1076-1106`）取
`target_size ∈ {80,100,120}` × `sell_buffer ∈ {200,500}`，相对主参数 (100,500)
等于阈值 `{280,300,320,580,600,620}`——把 ±20 的局部带与 −320 的远端混在一起算同号，
**语义混杂**。v2 已改为显式阈值局部带（`{595,598,600,602,605}`，`neighborhood_band=5`），
见 §9；**D0 的原判据、原邻域、原结果保持不变**。

### 2.3 下一代训练协议与折排期（已落成 v2 代码，见 §9）

| 项 | 值 | 状态 |
|---|---|---|
| batch / lr | **bs1024 + lr 1.2e-3**（预注册 workers=4；实际运行 worker=2，见 §9.1） | 已落成，训练进行中 |
| 训练起点 | **2015-07-01**（expanding） | 已落成 `walkforward_folds_v2.py` 常量 |
| 折数 | **10** | 已落成；独立折集，D0 折表未改 |
| 下采样上限 cap | **已定选 `None`（不截断）** | 已定选，依据见 §9 |

**10 折排期 = 保留现有 F1–F8 的 val/test 边界不动，向前补 2 折**：

| 新折 | train | val | test | 对应现有 D0 |
|---|---|---|---|---|
| F1 | 2015-07-01~2020-03-31 | 2020-04~09 | 2020-10~2021-03 | — |
| F2 | 2015-07-01~2020-09-30 | 2020-10~2021-03 | 2021-04~09 | — |
| F3 | 2015-07-01~2021-03-31 | 2021-04~09 | 2021-10~2022-03 | **F1** |
| F4 | 2015-07-01~2021-09-30 | 2021-10~2022-03 | 2022-04~09 | **F2** |
| F5 | 2015-07-01~2022-03-31 | 2022-04~09 | 2022-10~2023-03 | F3 |
| F6 | 2015-07-01~2022-09-30 | 2022-10~2023-03 | 2023-04~09 | F4 |
| F7 | 2015-07-01~2023-03-31 | 2023-04~09 | 2023-10~2024-03 | F5 |
| F8 | 2015-07-01~2023-09-30 | 2023-10~2024-03 | 2024-04~09 | F6 |
| F9 | 2015-07-01~2024-03-31 | 2024-04~09 | 2024-10~2025-03 | F7 |
| F10 | 2015-07-01~2024-09-30 | 2024-10~2025-03 | 2025-04~09 | F8 |

- test 覆盖 **2020-10-01 ~ 2025-09-30**，全部早于烧样本红线 2026-01-01 → **10 折全部为验收折**。
- **各折训练窗长度不同**（`train_start` 固定 2015-07-01，expanding）：
  全 10 折 **4.75 ~ 9.25 年**，其中与 D0 配对的 F3–F10 为 **5.75 ~ 9.25 年**。
  **F1 最短（4.75 年）、F10 最长（9.25 年）**。
- **新 F3–F10 与 D0 F1–F8 的 val/test 边界逐位相同** → 可做**同一 test 窗下两套协议整体表现**的
  配对比较。这是选此排期的唯一理由。**该比较不隔离训练长度**：新旧同时差在
  batch（256→1024）、lr（3e-4→1.2e-3）、cap 是否生效与训练窗长度，**不可归因为延长训练窗的单因素效果**。
- 代码落点：**独立折集模块** `scripts/research/walkforward_folds_v2.py`（`FOLDS_V2` / `TRAIN_START_V2=2015-07-01` / `COVERAGE_START_V2=2020-10-01` / `COVERAGE_END_V2=2025-09-30` / `MIN_PASS_FOLDS_V2=8` / `D0_TO_V2`），只复用 `Fold` dataclass。
  **`walkforward_folds.py`（D0 折集）的常量与折表不变**；脚本通过 `--fold-set d0|v2`（默认 `d0`）选择折集。
- 判据分母：v2 折数为 10 后，阈值取 **`MIN_PASS_FOLDS_V2=8`**（即 **8/10 = 80%**，
  比 D0 的 7/8 = 87.5% 略宽）；`MIN_PASS_FOLDS_BY_FOLD_SET` 分档承载，v2 负超额折上限仍为 3。
  **现有 D0 的判定仍按 7/8 不变**——它是 8 折口径的既有结论。

**cap 的必要性**：`data/reader.py:598-602` 在每股可用窗口超过 `max_windows_per_code`
时用 `np.linspace` 均匀抽样，`walkforward_train.py:101` 的默认值为 **250**
（`DEFAULT_MAX_WINDOWS_PER_CODE`），但 `--max_windows_per_code` 可显式覆盖。

现有 half_year 下 cap=250 **不触发**：训练保留最多 **59 行 context**（`reader.py:271-301`，
`context_limit = max(seq_len-1, 1)`），实际每股窗口数由**有效标签日**及缺失/上市/停牌条件决定
（`reader.py:586-593` 过滤 context 标签日与 NaN 标签）。半年窗内的有效标签日数上界
**小于 250**，故 cap 从未截断。**冻结 `n_train` 仍以 `run_identity.json` 为准**
（F1 407,764 / F8 562,461 等），不由估算替代。
（补充扫描：F1 窗口按每股最多 59 行 context 重算得 mean 104 / max 107 / sum 407,499，
与冻结 407,764 差 265（约 0.065%），差异未闭合，**不作为精确复现依据**。）

训练窗改到 2015-07 起后 cap 首次实际生效，三档已在 F1/F10 实测（§9）：F1 `n_train`
250→858,750 / 500→1,684,952 / None→3,286,831；F10 250→1,250,292 / 500→2,435,056 / None→8,104,687。

---

## 3. 已尝试且未晋级的策略变体

| 变体 | 结果 | 报告 |
|---|---|---|
| **E 组四组**（U0/UD × 原分数/残差 SR） | 联合通过 B0 **5/8**、E1 **2/8**、E2 **4/8**、E3 **4/8**；`promoted_group = None` | `e_group_results_20261107.md` |
| **PV 面值退市过滤**（4 口径） | 联合通过 raw / PV_allow / PV_deny / PV_ownrows_allow **均 5/8**；`promoted = None` | `par_value_filter_20261108.md` |
| **G 训练对照** | **未启动**：val 前置诊断三项预注册判据全部不成立 → `no_training_contrast_supported`；未做任何训练 | `head_diagnosis_20261108.md` |
| **建仓预算 fixed_nav** | **未晋级**：`min(nav/10, available_cash/slots)` vs `available_cash/len(candidates)`；八折基线逐位复现冻结 D0（8/8 `frozen_match`）；联合通过 **5/8 = 基线**，收益非负 **6/8→5/8**；F1 +2.98pp/F5 +0.43pp 改善被 F7 −2.99pp 抵消 | `entry_budget_fixed_nav_20261108.md` |
| **W1/W2 仓位设计** | **未启动**：`fixed_nav`（建仓预算）已测且未晋级，但 W1 是持有期 ±3pp 再平衡、机制不同；**未模拟 W1 路径，不给收益判定** | `weight_drift_20261108.md` |
| **种子敏感性 F1/F5** | **局部诊断（非矩阵）**：完整日历同口径下 F1 −13.13%→−9.50%、F5 −15.89%→−21.86%；periods 与冻结 D0 一致；全市场排序相关 0.58 但 Top10 重合 7.8%/8.6%；**不构成稳健性结论** | `seed_robustness_20261108.md` |
| **波动率目标** | 已证伪（历史结论） | `vol_target_20261104.md` |

### 3.1 E 组连续账户（单账户跨八折，端点 2025-09-30，periods 970）

| 组 | 端点 NAV | 总收益 |
|---|---:|---:|
| B0 | 1,364,164.85 | **+36.42%** |
| E1 | 1,319,130.65 | +31.91% |
| E2 | 2,262,037.59 | +126.20% |
| E3 | 1,769,681.38 | +76.97% |

同窗沪深300 **−4.64%**。B0 / E2 期末含三只退市股陈旧 mark（17.81% / 11.58% NAV）；
归零后 B0 **+12.12%**、E2 **+100.01%**。

### 3.2 PV 连续账户（同端点与期数）

| 组 | 端点 NAV | 总收益 | 归零陈旧后 | 期末陈旧占比 |
|---|---:|---:|---:|---:|
| raw | 1,332,454.98 | **+33.25%** | +6.57% | 20.02% |
| PV_allow | 1,456,420.75 | **+45.64%** | +24.78% | 14.32% |
| PV_deny | 1,671,634.92 | **+67.16%** | +67.16% | 0.00% |
| PV_ownrows_allow | 1,510,522.32 | **+51.05%** | +41.48% | 6.33% |

组间差异由**不同因素**驱动，不能合并成「不可判定政策的功效」：

- **raw → PV_allow**：低价资格干预。PV_allow 在 `at_risk` 下拒买 000982，账户路径随之改变。
  两组期末共同持有 002089(113,376) 与 600766(95,214) 且金额相同，raw 另多持有
  000982(58,122)，故差距不是「共同保留的退市资产」造成的。
- **PV_allow → PV_deny**：unknown 政策干预。002089/600766 在信号日 `unverifiable`
  （市场窗口仅 5 个有效观测），PV_allow 放行、PV_deny 禁买。

`+67.16%` 是 **PV_deny 的连续账户收益**（单账户跨八折、periods 970），**不是八折等权**。
归零陈旧后仍是条件敏感性，不是组合可兑现下界。八折层面四组联合通过均为 5/8，无晋级。

---

## 4. 关键诊断结论（数据事实）

### 4.1 信号

- 全截面 RankIC **8/8 折为正**，均值 **+0.0754**（F1 +0.0193 最低，F3 +0.1367 最高）。
- **Top10 相对全市场收益仅 5/8 折为正**（F1 −0.98pp、F2 +1.49pp、F3 +0.37pp、F4 +0.66pp、
  F5 −1.02pp、F6 +0.19pp、F7 +1.34pp、F8 −0.18pp）。
- **头部区间（Top10% 子集内）IC**：F1 −0.0211、F5 −0.0461、F6 +0.0207、F7 +0.0010
  —— 接近或低于零，而全窗 IC 全为正。
- **不能据此推断能力来源**：区间内秩相关会因截断而自然收缩；Top10% 是约 500 只，
  与实际买入 rank 1–10 差两个数量级；F7 头部区间 IC 近零却 10/10 全胜，该因果链在 F7
  直接断裂；val 诊断（`head_diagnosis_20261108.md`）未达预注册门槛。
  **当前证据只支持「头部效用不稳定」这一描述，不支持任何机制结论。**

### 4.2 退市股

- 三只退市股：**002089.SZ**（重大违法强制退市，决定日 2024-03-18）、
  **600766.SH**（财务类退市，决定日 2024-05-28）、**000982.SZ**（面值退市；连续 20 日收盘 <1 元为 2024-05-20~06-17，K 线最后交易日 2024-06-21，摘牌 2024-08-12）。
  前两只买入时已在退市整理期；000982 属交易类退市，不进入整理期。
- **这是真实的不可执行性缺陷**：策略买入后标的退市，退市后永久锁仓无法卖出；
  持有期排名从未越过 600，触发卖出 0 次。
- 影响仅限 F6：期末三只市值 **270,072 元 = 26.99% NAV**；归零后 F6 从 **+0.08% → −26.93%**
  （增量影响 −27.01pp）。八折其余七折 stale 计数为 0。
- **F6 的退市股证据是静态估值敏感性，不是已模拟的执行路径**：五种替代价值情形
  （账面 +0.08% / 归零 −26.93% / 成本价收回 +0.58% / 可交易部分内部收益率 +4.71% /
  基准收益率 +3.80%）**全部不改动新买入与补仓执行路径**，只替换期末三只的估值。
  因此**不能**表述为「已模拟修掉退市股后的组合表现」。
- 其中「可交易部分内部收益率 +4.71%」与「基准 +3.80%」使用的是**不同分母**
  （前者为可交易持仓成本基准，后者为账户累计），**不可直接当同一账户收益比较**。
- 需要区分两类证据：**静态估值情景**（本项，条件敏感性）与
  **实际资格干预**（PV 实验，真实改变新买入资格）。PV 四组也只有所测规则均未晋级，
  不能据此断言「已解决退市股问题」。

### 4.3 置换诊断

- 正式批次 80 条（F1–F8 × 种子 1001–1010）：八折等权真实 **+6.2725%** vs 置换均值 **+2.4405%**，
  `真实 − 组均值 = +3.832pp`；10 个种子组全部为正（+0.410 ~ +8.531pp）。
- **优势高度集中于 F7 一折**：F7 单折贡献 **3.8275pp**（合计 30.66pp / 8），
  几乎等于八折均值优势。
- 结论限于 80 条固定路径的**描述性比较**；不称零假设被拒绝或统计显著
  （每折 10 条置换的秩分辨率仅 1/11）。

### 4.4 F5 / F6 的失败构成（描述性）

- **F5**：全窗 IC +0.0475 为正，但 Top10 相对全市场 −1.02pp；Top10 科创板占比 **44.8%**
  （全市场 11.2%），最差时段升至 **80.5%**；窗口内等权全市场 −9.14%、小盘 −14.74%、大盘 −3.85%。
  板块中性化后头部仍为 −0.88pp。不是单票主导（最差单只占总亏损 31.8%，低于 F1 的 45.5%）。
- **F6**：退市股占仓 + 剩余资金效率不足两者叠加，见 §4.2。

### 4.5 持仓权重漂移与集中度（机制诊断，不给 W1 收益判定）

报告 `weight_drift_20261108.md`；产物 `logs/weight_drift/*_d0.*`。只读分析，不重跑回测。
**数据源统一为 D0 raw 单账户**：逐日持仓 `logs/daily_exposure/daily_positions.parquet`，
日度现金 `logs/daily_exposure/daily_exposure.parquet`，成交用
`logs/parvalue_v2/continuous/continuous_raw/trades.parquet`（**终值与 D0 逐位一致，差 0.0**，
periods 均为 970）。

- **漂移分布（仅 tradable，NAV 分母，n=8,198）**：均值 +0.16pp、p50 +0.07pp、
  p90 +2.43pp、std **1.87pp**；**超 ±3pp 的持仓日 865 = 10.55%**。
  按「当日 tradable 市值合计」作分母则为 **31.39%**（分母选择显著改变读数，两口径都记录；
  均值由 +0.16pp 变为 +1.82pp）。
- **±3pp 只是 1.61 个标准差**：同标准差正态在 ±3pp 的处理论占比 10.78%，
  观测 10.55%——触发频率几乎完全由分布宽度决定，不是特别异常的门槛。
- **偏离水平主要与初始分配有关**：方差分解 **入场偏移 85.6% / 持有期内 14.5%**，
  片段内权重极差中位 **0.80pp**。建仓首日权重中位 **10.17%**（std 1.61pp），
  整体分配是准的，离散在尾部。
- **但不可据此说「W1 只能覆盖 0.5% 持仓日」**：真·入场当天仅 506 个持仓日，
  其中 |drift|>3pp 仅 37 天（7.31%）；然而**首日超阈值的 37 个片段覆盖 850 个
  持仓日、其中 665 天持续超阈值**——入场偏离在整段延续，W1 后续每天都会命中。
  「入场偏移 9.2%（整段重复计数）」与「持有期内新增 0.5%」**不是互斥事件，不可相减**。
- **集中度**：单股最大权重均值 13.11%、p90 15.19%、峰值 **20.99%**；
  单股 >15% 共 **120/969 日（12.4%）**；前三大合计均值 35.5%、峰值 45.2%。
  120 个「单股 >15%」日**与** max drift >5pp 的 120 天**完全同一集合**，
  **不是两条独立证据**。
- **静态调仓机会不是成交额也不是成本**：触发 865 个持仓日中，方向感知涨跌停阻断 3、
  不足一手 52 → 静态可执行 **810（93.6%）**，分布 562 个交易日；
  买入方向 340 个中仅 **119 个当日现金充足**。`|Δmv|` 逐日累加 **4,115 万元**，
  但同一持续偏离**重复累加 13.59 倍**；**按片段去重后仅 303 万元
  （实际已成交额 1.116 亿的 2.71%）**。第一次真实再平衡即改变后续状态，
  静态额**不是 W1 实际新增成交额**，不能把 36.5% 一类比值写成「成本」。
- **可成交性未建模**：T 日收盘触发须 T+1 执行，快照有报价 ≠ 下一开盘可成交；
  涨跌停按当日收盘判定；ST 历史不可得（主板 ST 为 5% 档，可能低估）。
  93.6% 只能称**静态筛查机会**。
- **本文不给 W1 的收益判定**（未模拟 W1 执行路径）。描述性分组显示大幅漂移日
  后续 10 日 NAV +1.27% vs 其余 +0.36%，但那是**同期共变**（权重被涨幅推高），
  不是预测关系，未做显著性检验。
- **建仓偏移机制已定位到代码**：`backtest/cnn_adapter/target_strategy.py` 的
  `_buy_orders`，默认 `buy_budget_denominator="actual"` 时
  `budget = usable / len(candidates)`（`usable = account.available_cash`）——
  建仓预算不是 `10% × NAV`，而是「全部可用现金 ÷ 当日候选数」。故
  `单笔占NAV ≈ 前一日现金 / (候选数 × 前一日NAV)`，实测 **corr 0.8965、残差中位
  0.00064**；同日各笔占 NAV 极差中位 0（共用同一 budget）。现金充裕时超配、紧张时低配。
  三档口径：`actual`（默认）、`pre_filter`（分母取股票池过滤前槽位数）、
  `fixed_nav`（`budget = min(nav / max_holdings, available_cash / slots)`）。
- **已否证的替代解释**：同日多笔等分剩余现金（2 笔日每笔中位 9.89%，非 5%）、
  现金不足（corr 0.013，因用的是当日收盘后现金）、整手（corr 0.149）、scale 缩放、T−1 NAV 分母。
- **该假设已登记并跑完八折，未晋级**：处理组 `fixed_nav`
  （`budget = min(nav/10, available_cash/slots)`）对照现行
  `available_cash / len(candidates)`，详见 §3「建仓预算 fixed_nav」与
  `entry_budget_fixed_nav_20261108.md`。结果为联合通过 **5/8 = 基线**、
  收益非负 **6/8→5/8**，命中预注册停止规则，不扩预算网格。
  机制读数：该公式同时决定闲置现金利用率，改成固定 10% NAV 后
  现金占比 8/8 折上升（7.30%→9.52%），但累计收益仅 2/8 折上升。
- **仍不给 W1 收益判定**：W1 是持有期 `|权重−10%|>3pp` 再平衡，
  与建仓预算分母是两个机制；`fixed_nav` 未晋级**不能**推出 W1 结论。

### 4.6 执行逻辑事实（代码核实）

**卖出规则只有一条启用**：`rank > target_size + sell_buffer`（`target_strategy.py:352`）。
其余退出/择时开关默认全关（`runner.py:189-202`）：
`exit_on_nonpositive=False`、`exit_threshold=0.0`、`strong_buy_threshold=0.0`、
`min_edge=0.0`、`stop_half=None`、`stop_full=None`、`ic_gate_window=None`、`ic_gate_min_ic=None`。
`walkforward_eval.py:766-771` 只传 `target_size` / `sell_buffer`，因此 D0 主档
**只按排名退出**，没有任何止损、强买或 IC 门槛参与。

**`stop_half` / `stop_full` 的语义（当前未启用，此处仅记录实现）**：浮亏比例
`price / pos.cost − 1`，基准是**每股均价成本**（不是持仓期最高价），用当日**收盘价**判定、
T+1 开盘执行，可卖量 = `shares − locked`。

**持仓上限 10 的实现位置**：`target_strategy.py:78` `_MAX_HOLDINGS = 10`；
占用集 = 正持仓 ∪ T+1 锁定 ∪ 未上市送转权益（`occupancy.py:29-34`）。
`slots = max(10 − len(occupied), 0)`（`target_strategy.py:463`）。
`PortfolioConfig(top_n=100)` 在订单路径**不参与撮合**——`runner.py:341` 把 `portfolio_top_n`
设为 `target_size` 只用于引擎的 `validate_terminal_execution` 与元数据，实际下单由
`CnnTargetOrderStrategy` 的 `_MAX_HOLDINGS` 约束。

**`target_size` 的真实作用**：买入带名次带宽（`buy_band = order_list[:target_size]`，
`target_strategy.py:329`），**不是目标持仓数**。D0 全网格 `target_size ∈ {60..200}`
均不改变买入集合（504 笔买入名次中位 2、最大 10，无一来自 11–100 名），
唯一可观测作用是改变退出阈值。详见 §2.1。

---

## 5. 未修复的缺陷

| 缺陷 | 现状 |
|---|---|
| 税务完整性 | `dividend_tax_status = "pretax"`；未实现股息红利差别化个税；税后口径未达成 |
| 稀疏状态表 | `formal_execution_gate_passed = false`；ST/停牌覆盖不足，八折全部 `unverifiable`。**实证**：`history_status` 是**事件表**（5,415 股 / 703,606 行，median 18 行/股）；002089.SZ 全部 1,435 条记录止于 **2024-03-26**，其后**没有任何记录**（2024-04-01 之后 0 行），而买入日 **2024-04-02** 正在此区间 → **缺行不能推断为非 ST**，故「禁止买入 ST」过滤器在当前数据上不可实现 |
| 行业 PIT 前视 | 申万 2021 版新增行业被回溯到 1999 年；行业中性化结论不能称 PIT 合规 |
| 退市股陈旧估值与不可执行性 | 三只退市股按最后报价 mark 并永久占名额；F6 期末 26.99% NAV。**preds 消失日实测**：002089.SZ 最后 2024-04-17、600766.SH 2024-06-26、000982.SZ 2024-06-21；消失后 `rank=0` → 主档按缺预测继续持有，不复核、不退出（详见 §5.1 第 7 项） |
| `realized_pnl` 成本时点 | 取「卖出日之前快照」成本，除权日=卖出日时重复结转；**仅影响归因，NAV 无误** |
| 买入费用未计入 `cost` | 引擎 `cost = amount/shares`；佣金+过户费从现金流出但不进 cost（当前实现口径） |
| 独立折未落逐笔/日度 | 八折 32 格的「主窗成本」与「日均有效报价暴露」为**未取**；连续账户才有逐笔拆分 |
| 逐股分红归属不可得 | `account_semantics` 只有账户级 `gross_cash_dividends_paid`，逐股利润桥接无法闭合 |

### 5.1 核查暴露的事实缺口

本清单按**类型**区分三类，不得混读：`已知缺陷` = 代码或产物确有缺陷、需要修；
`未做实验` = 根本没跑过，不能表述为失败或已证伪；`认知纠偏` = 事实与原表述不符，需更正理解。

| # | 缺口 | 类型 | 证据要点 |
|---|---|---|---|
| 1 | **预注册写 expanding，实跑 half_year**；「预注册 expanding + 当前 D0 数据」从未执行 | `未做实验`（含已记录的协议偏离） | `walkforward_prereg_20261101.md:20-22` 规定 expanding；`logs/walkforward_d0/F*/run_s42/run_identity.json` 8/8 为 `half_year`（见 §1.3）。旧 expanding 产物 `logs/walkforward/` 用的是含前视的旧 parquet `...26c3db036a26`，**不可与当前 D0 对比** |
| 2 | **模型结构超参无搜索/敏感性证据**（`d_model` / `nhead` / `num_encoder_layers` / `cnn_kernel_sizes` / `dropout_rate` / `seq_len` 无第二组取值） | `未做实验` | `logs/**/config.json` 71 个配置中 `CNNTransformerConfig` 六项取值 **100% 一致**（256 / 8 / 4 / [1,3,5,7,10] / 0.3 / 60）。无 HPO 框架（`data/ training/ backtest/ config/ scripts/ models/ criterion/` 内 grep `optuna\|ray.tune\|hyperopt` = 0 命中）；无 `seq_len` / `dropout` 敏感性实验；无主链路 LSTM/GRU/TCN 对照（`models/` 仅 `cnn_transformer` 与同骨架 `retail_friendly`；`logs/m_research/REPORT.md` 的 LSTM/GRU/TCN 是**市场方向任务**且源码不在仓库）。**学习率有 1 组单折对照**（历史 expanding 口径，早于 D0）：`logs/seed_robust/F5/run_s42/`（lr 3e-4，best val RankIC **0.1012**，epoch 1）vs `logs/seed_robust_lr/F5/run_s42_lr1e4/`（lr 1e-4，**0.1470**，epoch 2）。配套 `logs/seed_robust_lr/eval_s42/F5/F5/backtest.json` 为 −12.60% / 超额 −18.38%，但该回测是**标签耦合窗（107 日）**、非完整日历，**无八折**。注意 D0 的 F5（half_year，`n_train=505,310`）best val RankIC 是 **0.0807**，与前两者训练集不同，**三条不可直接并列比较**。预注册主参数仍 3e-4 |
| 3 | **退出阈值只测过 60~700**；700 以上、60 以下从未测过 | `未做实验` | `walkforward_eval.py:138-139`：`TARGET_SIZE_GRID=(60,80,100,120,150,200)`、`SELL_BUFFER_GRID=(0,200,500)` → 18 个点的阈值为 60/80/100/120/150/200/260/280/300/320/350/400/560/580/600/620/650/700，**全部互异**。见 §2.1 |
| 4 | **18 点网格实为 1 维退出阈值扫描**，不是 2 维策略网格；`target_size` 不改变买入集合 | `认知纠偏` | 卖出条件只有 `rank > target_size + sell_buffer`（`target_strategy.py:352`），两参数只以**和**起作用。实测 504 笔 filled 买入的当日预测名次：中位 2、最大 10、最小 1，**无一落在 11–100 名**（`buy_band = order_list[:target_size]`，`target_strategy.py:329`；买入名额 `target_strategy.py:463-465`） |
| 5 | **无空仓 / 降仓 / 择时能力**（仓位逻辑写死为尽量满仓） | `已知缺陷`（结构性） | `runner.py:189-202` 的 `exit_on_nonpositive` / `strong_buy_threshold` / `min_edge` / `stop_half` / `stop_full` / `ic_gate_*` 默认全关；`walkforward_eval.py:766-771` 只传 `target_size` / `sell_buffer`。`logs/daily_exposure/daily_exposure.parquet` 971 个日度快照（2021-09-30~2025-09-30，对应 970 个收益区间）中，100% 现金仅 **2 天**（2021-09-30、2021-10-08，均在首笔成交前）；最高现金 80.48%（2022-04-06）是**卖出回款 T+1 到账 vs 买入预算取信号时点现金**的机械滞后，不是风控动作 |
| 6 | **无分批买入 / 加仓**（`BatchedOrderStrategy` 已实现但未接入主链路） | `已知缺陷`（结构性） | `target_strategy.py:444-448` 对已占用 code 直接 `continue`。成交级实测（`logs/parvalue_v2/continuous/continuous_raw/trades.parquet`）：504 笔 filled 买入中「前一交易日已持有同代码」的加仓 = **0 笔**；同代码出现 2 次买入的 30 例，**30/30 都有一次中间 filled 卖单**（卖光后重买），无一是在持仓中加仓。`BatchedOrderStrategy` 仅被 `scripts/research/staged_policy_sweep.py:136` 使用，D0 链路未加载 |
| 7 | **缺预测 = 永远持有**（`rank=0` 永不触发 `> target_size+sell_buffer`，退市股永久占名额） | `已知缺陷` | `target_strategy.py:352` 用 `rank_map.get(code, 0) > target_size + sell_buffer`，缺预测时 rank=0 恒不满足。F6 三只退市股占期末 **26.99% NAV**（另见 §5 原条目与 §4.2） |
| 8 | **c6 判据用均值，产物无 median 口径**（现仅 `logs/parvalue_v2/summary.json` 有 `median_cumulative_excess_pp`） | `已知缺陷`（口径缺失）；**用户已裁决保留均值，不改中位数** | `walkforward_eval.py:1200` `drop_best_mean = float(np.mean(ordered[1:]))`，`c6_ok = drop_best_mean > 0`。判据本体不动；中位数只作并列报告（见 §2 表） |
| 9 | **D0 的 `backtest.json` 中 `fold.train_start` 恒为 `2013-01-01` 是误导字段** | `已知缺陷`（产物误导） | 该字段来自 `fold.as_dict()` 默认折对象，不参与取数或回测决策；D0 真实训练窗见 `run_identity.json`（v2 的 `fold` 段写的是 v2 折定义，`train_start=2015-07-01`）。`d0_fullcalendar_20261106.md:157-160` 亦有说明（另见 §1.3 警示框） |
| 10 | **`backtest.json` 不落盘策略配置**（`stop_half` / `stop_full` / `exit_on_nonpositive` / `buy_budget_denominator` / `config_hash` 全部缺失） | `已知缺陷`（可复现性） | 实测 `primary.target` 的 35 个键中上述字段全部 absent（只有 `target_size` / `sell_buffer`）。`walkforward_eval.py:821-855` 的 payload 未含 `config_hash`；`runner.py:469` 内部算了 `_config_hash` 但未外传到 `backtest.json`。故 D0 的执行参数只能靠调用点 + 默认值反推 |

**边界声明**：本清单只记录**当前事实缺口**，不构成本轮任何新实验结论；
不因清单存在而改变「正式验收未通过」的既有判定；也对任何未做实验**不预设方向或预期结果**。
表中第 5–7 项属结构性能力缺失，是否需要补做属于研究决策，本文件不作建议。

**执行状态（2026-11-09）**：「不重训」「不扩参数矩阵」两条约束已解除，
第 1、2、3 项从「禁止执行」转为「可按新预注册执行」。策略层面约束
「不改候选顺序」「不增加补位带策略」仍有效。缺口存在本身不因解禁而消失——
解禁只表示允许开跑，不代表已跑、也不代表会得到预期结果。

---

## 6. 已知的研究局限

1. **D0 基线仅 seed=42**：八折主结果为单次运行，**未做 8 折 × N seed 矩阵**。
   现有种子证据分两层，均不能代表矩阵：
   - **当前局部诊断**（2026-11-08）：F1 与 F5 × seed42/123，完整日历同口径，
     见 §3 与 `seed_robustness_20261108.md`。
   - **更早的历史种子实验**：只覆盖 F5 与 F8，且为标签耦合口径，
     不适用于完整日历主口径。
   两者都只是局部观察，**不构成种子稳健性结论**。
2. **8 折已参与多轮研发**：是开发证据，不是干净样本外验证。E 组、PV 组均在同一批折上评估，
   存在多重比较与选择效应。
3. **2026-01~08 是烧样本**（已反复用于探索与选参），不得用于新规则验收。
4. **干净考试窗口需 2026-10-01 之后的新数据**；当前 parquet 止于 2026-09-30，
   因此无法在当前数据上完成干净验收。
5. **基准口径**：完整日历推理走 `require_labels=False`，**声明窗与实际窗完全相同**
   （八折 `benchmark_declared` 与 `benchmark_actual` 的起止日、`n_days`、`n_periods`
   逐位一致），折与折之间无空档交易日。故 `excess` / `excess_align` / `excess_actual`
   三者相等，均以 `benchmark_declared` 计算。年化期数统一 `len(nav)-1`。
   （「每折被标签截断约 11 个交易日、八折间空档 77 天」属**标签耦合推理口径**的历史行为，
   不适用于完整日历产物。）
6. **`tradable` 的含义**是「当日有效报价资产」，不保证可卖出；`cash` 含应收，
   不等于 `available_cash`。
7. **600766.SH 数据情况**：价格序列 2024-04-29 收盘 9.84 元，下一行 2024-06-05 收盘
   0.35 元，中间 23 个市场交易日无 K 线；2024-06-05 为退市整理期首日（当日无涨跌幅限制，
   已知事实），断点成因未证实。`amount` 磁盘原值为 int64 正常数值
   （2024-06-07 = 415,900,138,000）；工具输出层的 `{{BANK_CARD_...}}` 是显示层脱敏模板，
   非磁盘损坏。

---

## 7. 产物索引

| 类别 | 路径 | 内容 |
|---|---|---|
| **基线（权威）** | `logs/walkforward_d0_fullcalendar/` | 八折预测 `preds.npz`（完整日历口径） |
| | `logs/walkforward_d0_fullcalendar_bt/` | 八折回测 `backtest.json` + `summary.json`（§5 判据） |
| | `logs/walkforward_continuous_fullcalendar/` | 连续账户（端点 2025-09-30，periods 970） |
| **E 组** | `logs/egroup8_actual/` | 四组八折 json / summary / matrix / `continuous_<G>/` |
| | `logs/egroup8/` | 预算分母 `pre_filter` 敏感性 32 格 |
| **PV** | `logs/parvalue_v2/` | 四组八折 json / `matrix.csv` / `summary.json` / `continuous_<G>/` |
| **权重漂移诊断** | `logs/weight_drift/` | `diagnosis_d0.json`、`per_day_d0.parquet`、`episodes_d0.parquet`、`static_opportunities_d0.parquet`、`entry_mechanism_d0.json` |
| **参数网格稳定性** | `logs/grid_stability/` | 18 点 × 8 折联合通过/非负/超额统计 |
| **种子诊断** | `logs/walkforward_seed123_fullcalendar/` | seed=123 F1/F5 完整日历 preds + backtest |
| **建仓预算实验** | `logs/entry_budget/` | `F1..F8.json`（两组 + 冻结 D0 逐位核对）、`matrix.csv`、`summary.json` |
| **G 前置诊断** | `logs/head_diagnosis/` | `val_preds/`、`val_group_returns.csv`、`verdict.json`、实际持仓与退出机会 |
| **信号诊断** | `logs/signal_ic_diagnosis/` | 日度 RankIC、分组收益、标签验证、换手代理 |
| | `logs/portfolio_bridge/` | 逐折 `trades.parquet` / `daily_positions.parquet` / `realized_sells.parquet` |
| | `logs/daily_exposure/` | 连续账户日度暴露三分拆 |
| | `logs/final_value_scan/` | 八折终值风险与陈旧资产扫描 |
| | `logs/f8_residual/` | F8 归因残差两层判定 |
| | `logs/pnl_bridge/` | 八折利润桥接统一闭合 |
| | `logs/permutation_formal/` | 80 条置换（`F*_real` / `F*_seed1001..1010`） |
| **相关报告** | `docs/research/d0_fullcalendar_20261106.md` | 完整日历口径权威结果 |
| | `docs/research/d0_halfyear_20261106.md` | 半年训练基线（标签耦合口径） |
| | `docs/research/d0_gate_table_20261106.md` | 门禁表与因果性核查 |
| | `docs/research/d0_account_diagnosis_20261106.md` | 账户诊断主文档 |
| | `docs/research/d0_f56_rootcause_20261107.md` | F5/F6 失败根因（描述性） |
| | `docs/research/e_group_results_20261107.md` | E 组四组对照 |
| | `docs/research/par_value_filter_20261108.md` | PV 面值退市过滤 |
| | `docs/research/head_diagnosis_20261108.md` | G 前置诊断（未训练） |
| | `docs/research/weight_drift_20261108.md` | W1 前置机制诊断（权重漂移/集中度/可执行性） |
| | `docs/research/entry_budget_fixed_nav_20261108.md` | 建仓预算分母单因素实验（预注册 + 未晋级结果） |
| | `docs/research/seed_robustness_20261108.md` | 种子敏感性局部诊断（F1/F5 完整日历同口径） |
| | `docs/research/grid_stability_20261108.md` | 参数稳定性 18 点 × 8 折全量统计 |
| **v2 协议（§9）** | `logs/cap_probe/` | cap_probe 三档 × F1/F10 共 6 个 run（`run_identity.json` / `epoch_metrics.json` / `training.log`） |
| | `logs/v2_cap_selection.json` | cap 定选结果（`decided=true`、`selected_cap_label="None"`） |
| | `logs/walkforward_v2/` | v2 逐折训练（`source_fingerprint.json` + `F{k}/run_s{seed}/`）；当前仅 F1 训练中 |
| | `logs/walkforward_v2_fullcalendar/`、`logs/walkforward_v2_fullcalendar_bt/`、`logs/walkforward_v2_continuous_fullcalendar/`、`logs/walkforward_v2_neighborhood/` | v2 推理/回测/连续账户/邻域产物（**尚未生成**） |
| **决策理由** | `docs/agent/note/proposed/process/2026-11-09-d0-retrain-protocol.md` | 下一代训练协议（2015-07 / 10 折 / bs1024 / 两类网格 / R 组不加 mask）的备选与落败原因 |

---

## 8. 一句话状态

D0 完整日历基线**未通过正式验收**：收益非负 6/8、超额为正 6/8、**联合通过 5/8**（需 7/8），
参数稳定性三条判据全部未过；E 组、PV 组各四组均未晋级；G 阶段未做训练；
建仓预算 `fixed_nav` 已测且未晋级（联合 5/8 = 基线）；权重漂移诊断不构成 W1 收益结论；
种子敏感性只有 F1/F5 × seed42/123 的**局部诊断**（完整日历同口径），不是 8 折 × 3 seed 矩阵。
训练窗实跑 `half_year`，与预注册的 `expanding` 协议不同，**「预注册 expanding + 当前 D0 数据」从未执行**（§1.3）。
执行状态门禁、行业 PIT、税务三项仍未解除。
**部分因果审计（`#10`）不等于整个正式门禁通过。** 干净验收需要 2026-10-01 之后的新数据。
结构与实验覆盖的完整缺口清单见 §5.1（含 3 类：已知缺陷 / 未做实验 / 认知纠偏）。

**重训协议（v2）已落成代码、训练进行中**：bs1024 + 训练起点 2015-07-01 + 10 折（test 覆盖
2020-10~2025-09，各折训练窗 4.75~9.25 年不等）+ 两类网格（§2.2）；cap 已定选 `None`。
新协议与现有 D0 属**不同协议**，指标不可混用；但同 test 窗下可做两套协议**整体表现**的
配对比较（不隔离单因素）。**v2 尚未产出任何 test 结果，当前不构成任何验收结论**（§9）。
决策理由见 `docs/agent/note/proposed/process/2026-11-09-d0-retrain-protocol.md`。

---

## 9. v2 协议（下一代滚动验证）

本节只描述 v2 协议的当前定义、进度与口径边界；v2 的判据数值在 10 折回测产出后另立结果报告
（`docs/research/walkforward_v2_results_<date>.md`）。**预注册原文**见
`docs/research/walkforward_prereg_v2_20261109.md`（冻结，逐条判据以此为准）。

### 9.1 协议定义

- **10 折、全部为验收折**：`test` 窗拼接覆盖 **2020-10-01 ~ 2025-09-30**，两两不重叠、首尾相接，
  全部 `test_end` 早于烧样本红线（2026-01-01），无诊断折。
- **训练窗**：`train_start` 恒为 **2015-07-01**，从该日起 **expanding** 到 `train_end`；
  `val` 与 `test` 各半年，`train < val < test` 且不重叠。全 10 折训练窗 **4.75~9.25 年**
  （F1 最短、F10 最长）。
- **训练超参（预注册冻结值）**：bs1024 / workers 4 / lr 1.2e-3（linear scaling 自 3e-4 放大 4×），
  早停 = val RankIC（patience 5，max_epochs 50），seed 42。
  **实际运行的 `logs/walkforward_v2/F1/run_s42/config.json` 记录 `NUM_WORKERS=2`**
  （`v2_pipeline.py` `run_train` 默认 `num_workers=2`），与预注册 §3 冻结的 `workers=4` 不一致；
  batch=1024 / lr=1.2e-3 / epochs=50 / patience=5 / `TRAIN_START=2015-07-01` / `MAX_WINDOWS_PER_CODE=null`
  与预注册一致。DataLoader worker 数不改变模型与损失语义，但该偏离须在 v2 结果报告中如实单列，
  不得静默按 4 记录。
- **验收阈值**：**8/10（80%）**，代码常量 `MIN_PASS_FOLDS_V2=8`
  （`scripts/research/walkforward_folds_v2.py`）、`MIN_PASS_FOLDS_BY_FOLD_SET["v2"]=8`
  （`scripts/research/walkforward_eval.py`）；负超额折上限仍为 **3**。
  #7 只在局部带 `{595,598,600,602,605}`（band=5，主阈值 600）内判同号；
  网格 2 的阈值集合为 `{590,595,598,600,602,605,610}`。
- **独立产物根**：`logs/walkforward_v2/`（训练）、`logs/walkforward_v2_fullcalendar/`（推理）、
  `logs/walkforward_v2_fullcalendar_bt/`（回测）、`logs/walkforward_v2_continuous_fullcalendar/`、
  `logs/walkforward_v2_neighborhood/`；**禁止写 `logs/walkforward_d0*`**。
  注意 `walkforward_eval.py` 的 `DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"]` 只到 `logs/walkforward_v2`，
  上述回测/邻域目录由 `v2_pipeline.py` 显式传 `--out-root` 指定。
- **折集选择**：`walkforward_train.py` / `walkforward_eval.py` / `walkforward_fullcalendar.py` /
  `walkforward_sample_counts.py` 均支持 `--fold-set {d0,v2}`，**默认 `d0`**（既有行为不变）。
  D0 折表模块 `walkforward_folds.py` 的常量与折定义**未改**；v2 折定义在独立模块
  `walkforward_folds_v2.py`（`TRAIN_START_V2="2015-07-01"`、`COVERAGE_START_V2="2020-10-01"`、
  `COVERAGE_END_V2="2025-09-30"`、`MIN_PASS_FOLDS_V2=8`、`D0_TO_V2={F1..F8→F3..F10}`）。

### 9.2 与 D0 的关系

- **不同协议，指标不可混用、不可换算**：折数分母（8 vs 10）、训练窗（half_year vs
  expanding-from-2015-07）、batch/lr（256/3e-4 vs 1024/1.2e-3）、cap 是否生效均不同。
- **D0 的既有结论不变**：判据分母仍是 8 个验收折、阈值仍是 **7/8**；联合通过 **5/8**、
  `#8 c8_spearman_mean=0.391641`、`#9 c9_plateau_range_max=0.242634` 等全部保持原值，
  不因 v2 的引入而改判。两套分母（7/8 与 8/10）**不可换算**。
- **同 test 窗配对比较**：v2 的 **F3–F10** 与 D0 的 **F1–F8** 的 val/test 窗**逐位相同**
  （`D0_TO_V2`），这是选此排期的唯一理由，可做「同一 test 窗下两套协议整体表现」的配对比较。
  **该比较不隔离训练长度**：新旧同时差 batch、lr、cap 与训练窗长度，不可归因为单因素效果。

### 9.3 当前进度

> 以下为 **2026-11-09 18:10** 的产物快照。训练持续推进，引用前请以各
> `logs/walkforward_v2/F{k}/run_s42/run_identity.json` 的齐备情况为准。

- **cap 已定选**：`logs/v2_cap_selection.json` `decided=true`、`selected_cap=null`、
  `selected_cap_label="None"`、`selection_basis="F1_val_rank_ic"`、
  `cross_window_generalization_verified=false`。选定依据：三档均为 `feasibility_evidence="measured"`、
  `feasible=true`（F10 实测外推总耗时 cap250 3.11h / cap500 5.14h / None 13.03h，均 ≤ 24h），
  在可行档中 **F1 val RankIC 最高者为 None（0.106013）**，其余 250=0.099923、500=0.094369。
  并列规则：`None > 500 > 250`（本次未触发）。
  同目录另存 `logs/v2_cap_selection.pending.json`（`decided=false`，早期未定选快照）；
  **以 `v2_cap_selection.json` 为准**，`v2_pipeline.py status` 也只读它。
- **10 折训练进行中**：`logs/walkforward_v2/source_fingerprint.json` 已落盘
  （`fingerprint_version="v1"`、`git_head=32052bf…`、`git_dirty=true`、22 个源文件全部存在且无缺失，
  `extra.stage="train"`、`extra.cap="None"`、`extra.folds=F1..F10`）。
  该快照是**训练启动时**的覆盖范围（22 项）；后续 `run_fingerprint` 已扩到 29 项
  （新增 `train.py`/`data/cs_mkt.py`/`training/batch.py`/`training/checkpoint.py` 及 3 个评估链文件），
  **不回填旧快照**，启动快照的 4 项历史覆盖缺口由 `diff_fingerprint()` 按链分组披露。
  训练依赖链实测零漂移（23 项训练依赖全部与启动 hash 一致），F1–F10 使用同一份训练源码；
  评估链漂移（`walkforward_eval.py`、`v2_pipeline.py`）不影响训练产物有效性。
  已完成折：F1（best_epoch=6, val RankIC 0.106013）、F2（5, 0.096440）、F3（8, 0.064244），
  F4 训练中，F5–F10 未开始。
  下表 `cap_probe` 记录与本次正式训练是两次独立运行。
- **cap_probe 三档 × F1/F10 共 6 个 run 已完成**（6 个目录均有 `run_identity.json` / `epoch_metrics.json`；
  `logs/cap_probe_status.json` 只登记其中 **5** 条，缺 `F1_cap250`，但该目录产物齐全）：
  `n_train` / `best_epoch` / `best_score`（val RankIC）如下。

| 档位 | 折 | `n_train` | `best_epoch` | `best_score`（val RankIC） |
|---|---|---:|---:|---:|
| cap=250 | F1 | 858,750 | 3 | 0.099923 |
| cap=250 | F10 | 1,250,292 | 1 | 0.121312 |
| cap=500 | F1 | 1,684,952 | 3 | 0.094369 |
| cap=500 | F10 | 2,435,056 | 4 | 0.104538 |
| cap=None | F1 | 3,286,831 | 6 | 0.106013 |
| cap=None | F10 | 8,104,687 | 1 | 0.097498 |

- **v2 尚未产出任何 test 结果**：没有 `logs/walkforward_v2_fullcalendar/`、没有
  `logs/walkforward_v2_fullcalendar_bt/backtest.json`、没有 `verdict.json`。
  **当前状态不构成任何验收结论**，也不能表述为「v2 通过/未通过」。

### 9.4 cap 选择的口径边界

- **只用 F1 val（严格 pre-test）**：F1 val（2020-04-01~2020-09-30）严格早于最早 test
  （2020-10-01），是唯一可用于全局选参的折；F2–F10 的 val 均与他折 test 同窗。
- **F10 仅作算力/样本量诊断**：F10 val 就是 F9 test，其 RankIC **不参与**全局选参；
  F10 只提供 `n_train` 与单 epoch 实测耗时用于外推可行性。
- **可行性门槛为冻结常量**：`CAP_BUDGET_HOURS=24.0`（10 折外推总耗时上限）、
  `CAP_EPOCH_BUDGET=10`（外推所用 epoch 预算，依据实测早停 `best_epoch` 集中在 1–12）、
  `CAP_MAX_EPOCHS_UPPER_BOUND=50`（训练脚本 `max_epochs` 默认值，仅披露、不参与判不可行）；
  三值在 `v2_pipeline.py` 内与实际选参前逐值校验，不得因候选分数调整。
- **不构成跨窗最优 cap**：F1 是最短训练窗，cap 在更长训练窗下的最优值未经验证；
  `cross_window_generalization_verified=false` 即此含义。该选择是**开发期决策**。
- 选择完成后不得以 test 表现反推重选。

### 9.5 #8 判据的分支口径

- **v2 用留一法**（`_leave_one_out_spearman`，`c8_method="leave_one_out"`）：窗口 B 为
  **其余 9 折**同参数均值（不含本折），避免自包含。
- **v2 要求 10 折齐备**：`c8_required_folds=10`；任一折 Spearman 未定义即 `c8_status="undefined"`、
  `c8_ok=false`；有效折数不足 10 不得判通过（`walkforward_eval.py:1231-1252`）。
- **D0 保持原算法**（`c8_method="cross_fold_mean_inclusive"`）：跨折均值**含本折**，
  冻结值 `c8_spearman_mean=0.391641`、`c8_ok=false` 不变；D0 的留一法结果只作
  独立诊断字段 `c8_loo_diagnostic`（`not_used_for_judgement=true`）。
- `c8_required_folds` / `c8_status` / `c8_detail.undefined_folds` 三个字段在代码的两条分支上都会写出
  （`walkforward_eval.py:1272-1291`）。注意冻结产物 `logs/walkforward_d0_fullcalendar_bt/summary.json`
  由更早版本代码生成，**`c8_method` / `c8_required_folds` / `c8_status` / `c8_detail` 均不存在**
  （只有 `c8_spearman_by_fold` / `c8_spearman_mean=0.391640866873065` / `c8_ok=false`）；
  重跑 `summarize` 才会补出，**不得据冻结文件缺字段推断 D0 走了 v2 分支**。

### 9.6 ST 过滤的定位（不进入主档）

- **主档（验收口径）不启用任何策略层新买入资格过滤**；`v2_pipeline.py` 的 `backtest` 默认不开
  `--st-filter`，全部判据只在主档判定。
- **ST 过滤是独立策略诊断臂**：`--with-st-filter` 的结果写
  `logs/walkforward_v2_fullcalendar_bt_stfilter/`，与主档目录永不混放，不参与判据。
- 实现 `backtest/cnn_adapter/st_filter.py`：`StFilterConfig` 默认
  `lookback_days=10`（自然日闭区间窗口）、`block_st=True`、`block_pause=True`、
  `block_suspended_same_day=True`、**`block_delist_risk=False`**。
- **只过滤新买入候选**：经 `buy_eligible_lookup` 注入 `CnnTargetOrderStrategy`，
  不强制卖出已有持仓、不改排名与退出判定；窗口内无任何记录时**放行**（缺行不推断）。
- 与执行层 `st_policy`（`roster`/`strict`，作用于成交拒单）是两套不同机制，互不替代。
- **`是否退市风险警示` 列实测为分红除权日语义**（28,828/28,892 = 99.78% 与 `dividend.除权除息日`
  同码同日匹配），故该列默认关闭；开启等于在分红季误拦正常蓝筹。
- **ST 过滤≠ST 门禁解除**：执行状态门禁 `formal_execution_gate_passed` 恒 False，
  窗口规则是代理、缺行放行与执行层 `strict` 的 fail-closed 相反；拦住 2 只退市股不构成完备风控。

### 9.7 开发期已知消费（如实披露）

- **F10 val 已被读取**：cap 对比实验在协议修订前已训练并读取 F10 的 val RankIC
  （cap250 0.121312、cap500 0.104538）。
- **协议在 F1 分数已知后修订**：预注册两次修订（15:00 修订 §4.2–§4.5 与 §5.2；
  16:20 新增 §5.2.1/§5.2.2）均发生在 F1 三档 val RankIC 已知
  （0.099923/0.094369/0.106013）之后，且两次修订均在任何 v2 test 开跑之前。
- 因此**不得声称全历史数据从未参与开发**；v2 的 #1–#9 属**假设性机制回测**，
  正式验收需 **2026-09-30 之后的新数据**另行验证。

### 9.8 未解除门禁（与 D0 相同，v2 不改变）

- **执行状态门禁**：`formal_execution_gate_passed=False`、`st_verification="unverifiable"`。
- **行业 PIT 前视**：申万 2021 版新增行业被回溯到 1999 年。
- **税务**：`dividend_tax_status="pretax"`，税后口径未达成。
  账面 NAV 收益不等于真实税后收益，以上三项解除前不得声称「正式执行通过」。

### 9.9 v2 工具链

| 脚本 | 作用 |
|---|---|
| `scripts/research/walkforward_folds_v2.py` | v2 折定义与一致性校验（10 折、`TRAIN_START_V2`、覆盖区间、`D0_TO_V2`）；只定义不训练 |
| `scripts/research/v2_pipeline.py` | 全流程编排，子命令 `status` / `select-cap` / `train` / `infer` / `backtest` / `continuous` / `neighborhood` / `summary` / `all`；每阶段幂等，`select-cap` 禁止读 test 窗产物，`summary` 以邻域齐备为硬门禁 |
| `scripts/research/run_fingerprint.py` | 源文件 + 环境指纹快照（`FINGERPRINT_VERSION="v1"`、`SOURCE_FILES` 共 **29** 个文件，分 `TRAIN_DEPENDENCY_FILES` 23 项 / `EVAL_DEPENDENCY_FILES` 6 项）；各阶段开始落 `source_fingerprint.json`，`diff_fingerprint()` 按链分组报告漂移 |
| `backtest/cnn_adapter/st_filter.py` | 策略层「新买入资格」过滤（诊断臂专用）；`StFilterConfig` 见 §9.6 |
| 其他 | `walkforward_train.py` / `walkforward_eval.py` / `walkforward_fullcalendar.py` / `walkforward_sample_counts.py` / `walkforward_continuous.py` 均带 `--fold-set {d0,v2}`（默认 `d0`） |

### 9.10 因果性审计的覆盖边界

v2 的因果性审计见 `causality_audit_v2_20261109.md`：**19 项检查覆盖代码路径与只读探针，未发现未来函数或特征泄漏**。

该结论的范围必须按以下边界理解，不得扩大为「整体无未来函数」或「#10 正式通过」：

- **未覆盖源数据层 PIT**：R 组财务因子（`roe`/`roa`/`net_margin`/`gross_margin`）的 as-of 正确性属 quant 源层审计；本仓的截断不变性测试只覆盖 reader 侧变换后的前缀一致性，**不能替代**源层回溯核验。
- **未做运行时 IO 追踪**：「训练期间从未物理读取 test 窗」是代码路径（`TEST_*=None`）+ `run_identity.test_window.read=false` 的双重静态/元数据证据，非 syscall 级实证。
- **未逐折核实全部 10 折**：审计时仅 F1/F2 完成训练，A3/D13/F19 的逐折数值未核实，只核实折定义与代码路径。
- **v2 尚无完整日历推理/回测产物**：D12/D14/E15/E16 仅核实代码，未对产物实测。
- 审计自身记录的**输入一致性观察**（非泄漏）：warmup context 行的截面特征在不完整股票池日期上重算，声明窗内差异为 0；`_apply_excess_labels` 的截面均值按各数据集自身帧计算，train/val 帧口径略有差异。
- 该审计**不解除** §9.8 的任何门禁（执行状态 / 行业 PIT / 税务）。

### 9.11 训练可复现性护栏与已知缺口

**源码指纹的分层覆盖**

- `scripts/research/run_fingerprint.py`（`FINGERPRINT_VERSION="v1"`）的 `SOURCE_FILES` 共 **29** 项，
  分 `TRAIN_DEPENDENCY_FILES`（**23** 项）与 `EVAL_DEPENDENCY_FILES`（**6** 项），两组无交集、
  训练链在前。
- `diff_fingerprint()` 按训练链 / 评估链分组返回 `train_drift` / `eval_drift` / `missing` 与
  `train_clean` / `eval_clean`；`v2_pipeline status` 分列「训练链 / 评估链」漂移标签。
- 目的：训练期间评估链代码改动不再被误报为训练产物失效。

**训练启动快照的历史覆盖缺口（不回填）**

- `logs/walkforward_v2/source_fingerprint.json` 记录于 **2026-11-09T09:36:31+00:00**
  （`git_head=32052bf005a24…`、`git_dirty=true`、`extra.stage="train"`、`extra.cap="None"`），
  覆盖 **22** 项，即当时的清单（19 项训练 + 3 项评估）。
- 清单现为 29 项；新增的 **7** 项不在启动快照内：训练链 `train.py`、`data/cs_mkt.py`、
  `training/batch.py`、`training/checkpoint.py`（4 项），评估链 `walkforward_continuous.py`、
  `run_fingerprint.py`、`backtest/cnn_adapter/st_filter.py`（3 项）。
- **不回填旧快照**：缺口由 `diff_fingerprint()` 按链分组披露。实测当前比对结果为
  `train_clean=true`（训练链零漂移）、`eval_drift=["scripts/research/v2_pipeline.py",
  "scripts/research/walkforward_eval.py"]`、`missing=[]`。因此旧快照记录的 22 项**并非全部**
  与当前文件一致；成立的说法是「训练链零漂移」，不成立的说法是「启动时已覆盖 29 项」。

**workers 运行偏离**

- 预注册冻结 `workers=4`；实际全部 v2 折为 `NUM_WORKERS=2`（F1–F4 的 `config.json` 实测均为
  `NUM_WORKERS=2`、`BATCH_SIZE=1024`）。
- 原因：本机 16GB 物理内存（`bs1024 + workers4` 时可用内存降至 35~42MB）。
- **仅作为已披露的资源偏离**：不得据此声称「数据加载随机性契约完全等价」——worker 数变化对
  DataLoader 随机性契约的影响**未做专门验证**。结果报告必须按实际配置（2）书写。

**训练守护（tmux 托管）**

- `tmp/v2_train_guard.py`（未入库，`tmp/` 被 gitignore）识别**调度器**（`v2_pipeline train` /
  `v2_pipeline all`）与**训练子进程**（`walkforward_train --fold-set v2`）两类进程，任一存活即
  视为在跑；两类均须同时命中本仓库路径与本任务标记。
- probe 查询失败 / 超时**绝不当 dead**：`ProbeResult.ok=False` 时只记录并跳过启动。
- 启动前 `acquire_owner()` 以 `O_EXCL` 原子获取 `logs/v2_train_owner.json`，拿不到即拒绝；
  owner PID 死亡才可接管（`<owner>.takeover` 互斥 + 接管后二次校验）。
- 启动前二次 probe（间隔 `--grace-seconds`，默认 ≥5s）且两次均 `ok=True` 且 `pids=[]` 才 `Popen`。
- 当前状态（`logs/v2_train_guard.json`）：`action="skipped"`、`probe_ok=true`、
  `scheduler_pids=[13760]`、`worker_pids=[13020]`、`owner_pid=null`，未重复启动。

**D0 冻结产物事故（保留缺口）**

- 见 `docs/agent/incident-d0-summary-overwrite-20261109.md`。
- 原始字节 SHA256 `05DCB321…` **未恢复**；当前 `logs/walkforward_d0_fullcalendar_bt/summary.json`
  （SHA256 `DC5082A6…`）为用 32052bf 原始源码在 8 折副本上重算重建，字节数 **19642** 与原始一致、
  结构一致（7 个顶层键，无 `fold_set` / `c8_method`）、判据值逐位一致
  （`c4=5`、`c8=0.391640866873065`、`c9=0.242634247383077`）。
- 已加写保护：`run_fingerprint.assert_writable()` + `walkforward_eval --allow-frozen-write`（默认关闭）。

**因果性审计的覆盖边界**

- 19 项检查覆盖代码路径与只读探针，**未发现**未来函数或特征泄漏（见
  `causality_audit_v2_20261109.md`）。
- 未覆盖：源数据层 PIT、运行时 IO 追踪、全 10 折逐折数值、v2 完整日历 / 回测产物。
- 因此**不得**表述为「整体无未来函数」或「#10 正式通过」，也**不解除** §9.8 的任何门禁。

---

## 10. 2026-11-11 状态更新

> 本节只追加当前状态；**§1–§9 的历史章节与数字一字未改**。v2 的判据数值以
> `walkforward_v2_results_20261110.md` 为准，其 §9 收口了本节各项的数值细节。

### 10.1 验收判定：不变

- **v2 联合通过仍为 6/10**（账面代理口径：年化收益 ≥ 0 **且** 年化超额 > 0；
  F3/F6 收益为负、F8/F10 跑输基准），阈值 8/10，**未通过**。
- #2（超额为正 8/10）、#4 仍不满足；#5、#6 满足（账面）；**#1 税后与 #3 并集口径仍未测量**；
  #7（10/10 同号）、#9（最大极差 14.69pp）不变；#8 正式十折均值仍为 `null`
  （F8 常数窗口），9 折诊断均值 −0.238252 不变；#10 证据范围不变。
- 十折 `formal_acceptance` 仍为 `hypothesis_only`，`formal_execution_gate_passed` 恒 `False`。

### 10.2 参数稳定性

| 项 | 当前状态 | 证据 |
|---|---|---|
| 18 点交易参数网格 | **已汇总**：180 点中 134 点 `excess>0`；逐折 F1/F2/F4/F5/F7/F9=18/18、F6=16/18、F3=8/18、F8=2/18、F10=0/18；折内极差 17.9955pp（F6）～202.6901pp（F1）；按冻结 #4 逐点重算最高 6/10 | `docs/research/grid18_param_stability_20261111.md` |
| 网格 1（模型层参 + 训练随机数） | **3/6 完成**（S10-123、S10-2024、S01-123）；计数 `n=3`、`stable_same_sign=0`、`drifted_same_sign=2`、`sign_flipped=1`；F1 端点 range 30.8160pp、F10 端点 range 58.0121pp；`S01-2024` 训练中，`M10-D50` / `M01-D50` 未跑 → **§6.2 未完整覆盖** | `docs/research/grid1_stability_prereg_20261111.md`（预注册）；数值见 `walkforward_v2_results_20261110.md` §9.2 |

两套网格都只是描述性数值：18 点同时改变买入带宽与退出阈值、不可分离；网格 1 只覆盖 2 个折、
每变体一个点，**均不构成「稳定 / 不稳定」的定性判定，也不构成任何晋级**。

### 10.3 第一门（退化逐日逐笔复现）

- **F10 单折 PASS**：`verdict=PASS`、`arm_identity_ok=true`；NAV 126/126 日位模式相等、
  成交 162/162 十五字段多重集相等、意图 64 日 0 mismatch、`band_equivalence` 126/126 日
  `missing_days=[]`、A 臂与冻结产物 0 差异。记录提交 `419a97b`（已合入 main），
  产物在 `D:\code\cnn_wt_batch\logs\gate1\`。
- **只覆盖 F10 单折**：不代表十折、不代表跨 fold 状态交接、不代表四臂（A/B/C/D）同口径；
  C 臂与 D 臂尚未运行。合成夹具 `SMOKE_NOT_GATE` 不计入。

### 10.4 E 组（信号层）

- **E1（UD 防御买入集合过滤）**：信号层**无差异/混合**——UD 子集 IC 折均 0.0842 vs U0 全集
  0.0885（Δ −0.0043，3/10 折为正）、top-10 超额折均 −0.28pp、日中位 0.00pp；
  被 UD 排除的股票 `true_ret` 折均反更高（+0.591pp vs 保留 −0.157pp，9/10 折同向）。
  **账户层未评估**。
- **E2（规模 + 流动性残差化）**：信号层**描述性负向**——IC 折均 0.0885 → 0.0529（当日 amount）
  / 0.0653（20 日中位数），9/10 折低于 B0（唯一例外 F3，ΔIC +0.0105 / +0.0169）；
  top-10 超额折均 −0.78pp / −0.93pp。据此**暂缓 E2 的账户层回测**。
- **E3（UD + 残差排序）**：**完全未测**。
- **E 组未晋级**：E1/E2 只到信号层、E3 未测，账户层与 `MIN_PASS_FOLDS_V2=8` 判定均未执行。
  前置可行性已通过（`TOT_SHARE` 9,753,626 行逐位一致、U0 覆盖 99.41%）。
- 文档：`e_residual_feasibility_20261111.md`、`e_residual_signal_diagnostic_20261111.md`、
  `e1_defensive_filter_signal_diagnostic_20261111.md`。

### 10.5 beta 诊断

- **H1 不成立**：`Δexcess` F3 −3.32pp / F8 −43.12pp / F10 +30.53pp，F8 与 F10 超额均未转正，
  联合通过 A 0/3、B 0/3（n=3）。机制未验证（无逐日 NAV）。已合入 main（`d272abe`）。
  详见 `beta_labelmode_diag_results_20261111.md`。

### 10.6 未解除门禁：不变

- **执行状态门禁**：`formal_execution_gate_passed=False`、`st_verification="unverifiable"`。
- **行业 PIT 前视**：申万 2021 版新增行业仍被回溯到 1999 年。
- **税务**：`dividend_tax_status="pretax"`，税后口径未达成。
- 第一门通过、E 信号层诊断、18 点网格、网格 1 部分结果、beta 诊断**均不解除**以上任何一项；
  账面 NAV 收益不等于真实税后收益。

### 10.7 代码指纹漂移现状（2026-11-11 核对）

- `diff_fingerprint` 比对 core013 bt 快照（`git_head=10c57e7`、`git_dirty=true`）与当前 main
  `ffe5371`：内容级漂移 3 个文件——训练链 `walkforward_train.py`，评估链 `walkforward_eval.py`、
  `v2_pipeline.py`；`missing` 为空。
- 其中 `walkforward_train.py` 新增参数默认值为 `excess` / `None`，`excess` 默认路径未变有三折既有证据
  （`beta_labelmode_diag_results_20261111.md` §3：preds SHA256 逐字节相同、backtest 与逐 epoch 0 ULP）。
- **未做整链重跑**，故不主张当前 main 能逐位复现 v2 产物，也不主张漂移无害；快照内
  `walkforward_eval.py` 的 hash 不对应任何已提交 blob，该文件快照内容不可复原。
- 详见 `walkforward_v2_results_20261110.md` §8.1。本节不改动 §1–§9 与 10.1–10.6 的任何数值。

### 10.8 判据 #3 并集与 #1 税后上界、未通过折分类（2026-11-11）

- **#3 并集**：仅 F10 单折有逐笔 ledger（`D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\ledger.jsonl`，744 事件）。
  实测并集峰值 10、超限 0，且 **`union == positions` 在 1,488/1,488 个状态成立**
  （`locked ⊆ positions` 零例外；`unlisted` 正股数条目全指向已持有 `603737.SH`）。
  **不主张十折 #3 PASS**——其余九折无逐笔流水，`peak_holdings` 只是 positions-only 代理。
  详见 `docs/research/c3_occupancy_union_20261111.md`。
- **#1 税后上界**：固定原始路径、20% 红利税静态扣款（累计税负占初始 NAV，再按 `242/periods` 年化）。
  上界下 #1 仍 8/10（F3 0.000pp、F6 0.348pp 远小于亏损）、#2 仍 8/10，联合账面 6/10 不变。
  **不是真实税后收益**：整手约束、延迟税追扣、现金税改变买入路径均未建模。详见 `docs/research/tax_upper_bound_20261111.md`。
- **未通过折分类**：四个未通过折为描述性两向——#1 败于基准下跌半年（F3/F6，均跑赢但绝对亏）、
  #2 败于基准强涨半年（F8/F10）。**从 6/10 到 8/10 任意 2 折翻转即达标**，不存在「必须双向修补」约束。
  F8 的 169 个 top-10 NaN slot = 尾窗 110（11 零标签日 × 10，机械常数）+ 有标签日 59
  （6 只 code 自身 kline 在 11 交易日内终止，标签窗口越界；**NaN ≠ 停牌/退市**）。
  详见 `docs/research/failure_mode_split_20261111.md`。

### 10.9 v2 十折的训练协议与 objective 半年要求的差距（2026-11-11）

- objective 验收标准第 3 条要求滚动验证的训练窗为**半年**。v2 十折实跑 `train_protocol="expanding"`
  （`train_window` 从 `2015-07-01` 膨胀到各折 `train_end`，长度 4.75~9.25 年），**不满足**该条。
- 代码层固定：`walkforward_train.py:385-390` 对 `fold_set=v2` 且协议非 `expanding` 直接 `raise`；
  `walkforward_folds_v2.py:47` 亦注明 v2 不接受 `half_year` 派生。
- **不改变 6/10 的数值**，但改变其作为「满足验收标准第 3 条」证据的资格：6/10 只适用于 `expanding` 协议。
  D0 的 5/8 是 `half_year` 但仅 8 折，不是 v2 十折结果，两套不可换算。
- 详见 `walkforward_v2_results_20261110.md` §8.2。本节不改动 §1–§9 与 10.1–10.8 的任何数值。



### 10.10 v2 折集 × half_year 训练协议十折已跑完（2026-11-12）

- objective 验收标准第 3 条要求的「半年训练 + early stop + 半年测试」协议**已实际跑完十折**：
  训练窗逐折恰 6 个月（`half_year_train_start(train_end)` 派生，`half_year_ok=10/10`），
  产物根 `logs/walkforward_v2_halfyear/`（训练 + 回测）与 `logs/walkforward_v2_halfyear_fullcalendar/`（推理）；
  判据 #3 的占用并集用 `logs/walkforward_v2_halfyear_ledger/`（主档参数 `--thresholds 600 --write-ledger`
  逐折重跑回测，十折 `ledger.jsonl`）。
- **账面代理口径联合通过 6/10，未达 8/10 → 该条未通过**。`missing_folds=[]`、`complete=true`、
  `c4_pass_folds=6`、`c4_ok=false`；未通过折为 **F3/F6/F7/F10**（expanding 为 F3/F6/F8/F10）。
- 逐折账面年化 / 年化超额：F1 +39.2162% / +22.3094pp、F2 +69.7466% / +78.9372pp、
  F3 −27.5734% / −0.3607pp、F4 +16.0297% / +36.5557pp、F5 +101.1153% / +82.0787pp、
  F6 −24.2084% / −5.6989pp、F7 −45.5783% / −37.4893pp、F8 +36.5034% / +11.8673pp、
  F9 +20.5803% / +37.6749pp、F10 +35.2497% / −5.6346pp。
- 判据实测（target 口径）：#4 **6/10** 不满足；#5 负超额 **4 折**（门槛 ≤3）不满足；
  #6 剔除最佳折后均值 **+0.153512** 满足；**#3 并集口径已用十折逐笔 ledger 实测：并集峰值 10、
  超限状态 0**（`logs/walkforward_v2_halfyear_ledger/F1..F10/ledger.jsonl`，主档参数
  `--thresholds 600 --write-ledger`；F4 有 6 个 `union≠positions` 状态，`unlisted_entitlements`
  非零即 `300861.SZ 240 股`，故并集未退化为 positions 口径）。
  边界：`validity="ok"` 只证明该份 ledger 结构完整，**不**证明覆盖全部交易日/事件；
  「决策状态数 ≥ 期数」只是弱覆盖代理。详见结果文档 §4.5。
- **#7/#8/#9 已用预注册七点阈值输入实测**（`logs/walkforward_v2_halfyear_7thr/F1..F10/backtest.json`，
  `--thresholds 590 595 598 600 602 605 610`、固定 `target_size=100`，只回测不重训，`preds` 与主档同源）：
  - **#7 邻域同号（局部带 `{595,598,600,602,605}`）不满足：8/10 折带内同号**，不同号折 = **F3、F10**
    （F3：595 为 +0.1857pp 而 600 为 −0.3607pp；F10：595/598 为 +0.3252pp 而 600 为 −5.6346pp）。
  - **#8 排名 Spearman 不满足：−0.066005**（留一法 + 平均秩，`c8_n_folds_used=10`、无未定义折、`c8_status="fail"`）。
  - **#9 平台极差满足：最大 9.4503pp（F1）≤ 15pp**（`c9_plateau_range_max=0.09450257405344553`）。
  - 主参数点一致性：十折 `primary.target`（`threshold=600`）的 `annual`/`excess` 与
    `logs/walkforward_v2_halfyear/<F>/backtest.json` **逐位相同**（差值 0.0）。
  - **与 18 点粗网格诊断的对比**：#7 由「4 折不同号（F3/F6/F8/F10）」变为「2 折不同号（F3/F10）」，
    判定不变；#8 由 −0.116303（18 参数输入）变为 −0.066005（7 阈值输入），判定不变（均 fail）；
    **#9 在预注册输入下为 9.4503pp（满足）**，而 18 点粗网格的 66.7654pp 属另一输入集、
    从未被承认为 #9 的判定输入，**不得**把两者写成「同一判据的翻转」。
  - **读法边界**：#9 是「此前未按冻结输入测 → 现按冻结输入测且满足」，**不是**同一判据在策略上的改善，
    也不是「18 格诊断错了」；两份产物消费同一批预测，差异只来自被比较的参数点集合。
    三项均为**预注册输入口径的实测值**，**不等于**正式执行门禁通过（`formal_execution_gate_passed=false` 不变）。
  - 原 `summary.json`（`logs/walkforward_v2_halfyear/summary.json`）里的
    `c7_neighborhood_all_same_sign=false`、`c8_spearman_mean=−0.116303`、`c9_plateau_range_max=66.7654pp`
    仍是 **18 点粗网格诊断**，保留原样不再作为 #7/#9 的判定输入。另注 `c7_*` 语义是「带内符号与主参数一致」，
    不是「邻域全正」。
- **双口径进度**：账面 **6/10**；退市股归零敏感性 **5/10**（F8 `002089.SZ` 陈旧估值归零后
  年化超额 +11.8673pp → −13.3037pp、累计超额 +5.2428pp → −6.1812pp，#1 不翻、#2 翻负）。
- 与 expanding 十折对照：联合通过数同为 6/10，但训练窗 4.75~9.25 年 vs 恰半年，两套不可互换；
  half_year 侧 #8 在同一套 7 阈值输入上为 −0.066005（10/10 折有定义），expanding 侧为 `null`
  （其 F8 在 7 阈值网格上为常数窗口）—— 一边是数值、一边未定义，仍**不可横比**。
- **边界不变**：`#1` 仍为账面代理口径；#1 税后（20% 毛股息静态上界下仍 7/10）未测；
  `st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`；
  ST / 行业 PIT / 税务门禁未解除；F8 依赖退市股陈旧估值，可执行性未证实。
  `#3` 并集已完成十折实测（超限 0），但不改变 #4 = 6/10 与联合验收结论。
  `#10` 因果性仍未正式宣告。
- **台账真实性**：F1 的 `bt` 在 `halfyear_ledger.tsv` 中只有 `exit=1`（首轮 `preds_meta` 缺陷），
  修复后手工重跑成功但未补写台账；F1 结果按产物证据采信，不倒写 `exit=0`。
- 本节不改动 §1–§9 与 10.1–10.9 的任何数值。详见 `docs/research/walkforward_v2_halfyear_results_20261112.md`；
  证据归档 `D:\code\cnn_evidence\halfyear_10fold_20261112\`（完整副本，含十折权重 / preds / config /
  epoch_metrics / preds_meta / 启动器 / 台账，源产物未删除）。
- **half_year 协议已单独做因果性审计**，见 `docs/research/causality_audit_half_year_20261112.md`
  （十折全产物 + 只读缓存实测；未解除 ST / 行业 PIT / 税务门禁，不改变本节判定）。
