# v2 折集 × half_year 训练协议：十折完整日历结果（2026-11-12）

> 产物根：`logs/walkforward_v2_halfyear/`（训练 + 回测）、`logs/walkforward_v2_halfyear_fullcalendar/`（推理）、
> `logs/walkforward_v2_halfyear_7thr/`（预注册七点阈值回测，只回测不重训）、
> `logs/walkforward_v2_halfyear_ledger/`（判据 #3 的逐笔 ledger，主档参数重跑回测）
> 判据来源：`docs/research/walkforward_prereg_v2_20261109.md`（§5 十条判据，折集 `v2`）
> 证据归档：`D:\code\cnn_evidence\halfyear_10fold_20261112\`（十折训练/推理/回测全量，含 `MANIFEST.md`、`SHA256SUMS.csv`）、
> `D:\code\cnn_evidence\halfyear_7thr_20261112\`（七点阈值回测，含 `input_identity.csv`、`MANIFEST.md`、`SHA256SUMS.csv`）
>
> **#1 仍是账面代理口径**（账面 NAV 收益），**不是**正式 #1（税后真实资金预算）；
> **#3 的 `ExecutionOccupancy` 占用并集已在 half_year 十折上实测**（§4.5，逐折 `ledger.jsonl`，
> 并集峰值 10、超限状态 0），但 `validity="ok"` 只证明该份 ledger 自身结构完整，
> **不**证明它覆盖了全部交易日/全部策略事件。逐条边界见 §7。
>
> **#7 / #8 / #9 的输入口径**：三项在预注册里绑定冻结的局部阈值输入
> （#7/#9 = 局部带 `{595,598,600,602,605}`；#8 = 7 阈值 `{590,595,598,600,602,605,610}`）。
> 该输入已由 `logs/walkforward_v2_halfyear_7thr/` 补齐，三项均为**预注册口径实测值**：
> **#7 = 8/10（不满足）**、**#9 = 满足（最大极差 9.4503pp）**、**#8 = −0.066005（不满足，10/10 折有定义）**。
> 详见 §4.1.1。

---

## 1. 结论摘要

**half_year 十折联合通过 6/10，低于预注册门槛 8/10 → objective 验收标准第 3 条
（滚动验证：半年训练 + early stop + 半年测试）在本轮既定配置下未通过。**

| 项 | 值 |
|---|---|
| 折集 / 训练协议 | `fold_set=v2` / `train_protocol=half_year`（逐折训练窗恰半年，实测 `half_year_ok=是` 10/10） |
| 折数完整性 | `missing_folds=[]`、`folds_present` = F1–F10、`criteria.target.complete=true` |
| 账面联合通过 | **6/10**（F1/F2/F4/F5/F8/F9；未过 F3/F6/F7/F10）；`c4_pass_folds=6`、`c4_ok=false` |
| 退市股归零敏感性通过 | **5/10**（F8 的 #2 由正转负） |
| 门槛 | `min_pass_folds=8`、`max_negative_excess_folds=3` |
| #3 占用并集（十折 ledger） | **并集峰值 10/10 折 = 10、超限状态 10/10 折 = 0**（见 §4.5；F4 有 6 个 `union≠positions`，权益确非零） |
| 执行门禁 | `st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`、`formal_execution_gate_passed=false`（10/10 折） |
| #7 邻域同号 | **不满足**：预注册七点输入实测 **8/10** 折带内同号；不同号折 = **F3、F10** |
| #8 排名 Spearman | **不满足**：预注册七点输入（留一法 + 平均秩）十折均值 **−0.066005**（门槛 ≥0.5；10/10 折有定义、无未定义折） |
| #9 平台极差 | **满足**：最大极差 **9.4503pp**（F1，门槛 ≤15pp） |
| #10 | **未正式宣告**（`c10_causality="见 tests（本脚本不判定）"`） |

与 `expanding` 协议（`logs/walkforward_v2_core013_fullcalendar_bt/`）的联合通过数同为 6/10，
但**训练窗长度不同**：expanding 训练窗 4.75~9.25 年，half_year 恰半年。两套协议结论不可互换。

在退市股归零敏感性口径下，half_year 为 **5/10**；expanding 在该口径下的等价重算未在本文给出，
故**不得**把两个 6/10 之外的第二口径做跨协议比较。

> **#7/#8/#9 的读法**：三项是**预注册输入口径的实测值**（七点阈值 `590/595/598/600/602/605/610`，
> 固定 `target_size=100`），**不等于**正式执行门禁通过——十折 `formal_execution_gate_passed=false`
> 不变，ST / 行业 PIT / 税务门禁均未解除。#9 的「满足」只是把此前「未按冻结输入测」补齐，
> 不是同一判据在策略上的改善。核心结论 **#4 = 6/10 未通过** 不受这三项影响。

---

## 2. 协议与产物身份

| 项 | 值 |
|---|---|
| 训练窗口 | 逐折 `half_year_train_start(train_end)` 派生，恰 6 个月（见 §3 表列） |
| `run_identity.json` `train_protocol` | `half_year`（10/10 折） |
| seed / 模型覆盖 | `seed=42` / `model_overrides={}`（10/10 折） |
| 训练超参 | `bs1024`、`lr 1.2e-3`、`epochs 50`、`patience 5`、`num_workers 2` |
| 数据 | `train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`（`row_count=12,404,539`，`size=4,668,433,077`） |
| 归一化 / 特征 | `normalize=relative`、`seq_len=60`、`featurenum=80`、`label_mode=excess` |
| 回测 | `price_basis="raw"`、`fee_mode="historical"`、`threshold=600`、`st_filter={"enabled": false}` |
| 基准 | `000300.SH`，`benchmark.declared`（判据主比较期） |
| 训练脚本 SHA256 | `140727272bf97bd1e44c0c50f4ba904558a9ca86a8f668d09df50e0dfebd950b`（10/10 折相同） |
| 逐折 `git_head`（训练启动时） | F1 `959f35cf`、F2 `29ac544e`、F3 `525272c6`、F4 `ca56f38c`、F5/F6 `bb8e398a`、F7 `ff70f023`、F8 `ba8c5984`、F9 `68728b83`、F10 `535064b1` |

逐折全链路退出码（`tmp/halfyear_ledger.tsv`）：F2–F10 的 `train`/`infer`/`bt` 三行均 `exit=0`。
**F1 的 `bt` 行仍是首次失败的 `exit=1` 记录**（`preds_meta` 溯源缺陷 `2a2c177` 修复后手工重跑成功，未补写台账）；
台账里不存在 F1 的 `exit=0` `bt` 行，本文不据此声称启动器对 F1 返回过 0。

---

## 3. 十折逐折结果（`primary.target`，账面代理口径）

| 折 | 训练窗（恰半年） | test 窗（实际） | 期数 | 策略年化 | 账面累计 | 基准累计 | 基准年化(声明) | 年化超额(pp) | Sharpe | 最大回撤 | peak | stale | 账面判定 | 归零敏感性判定 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| F1 | 2019-10-01~2020-03-31 | 2020-10-09~2021-03-31 | 117 | +39.2162% | +17.3464% | +7.8447% | +16.9068% | **+22.3094** | 1.2149 | 14.9929% | 10 | 0 | 通过 | 通过 |
| F2 | 2020-04-01~2020-09-30 | 2021-04-01~2021-09-30 | 123 | +69.7466% | +30.8578% | −4.7819% | −9.1906% | **+78.9372** | 2.2842 | 9.0427% | 10 | 0 | 通过 | 通过 |
| F3 | 2020-10-01~2021-03-31 | 2021-10-08~2022-03-31 | 118 | −27.5734% | −14.5552% | −14.3479% | −27.2127% | **−0.3607** | −1.1460 | 26.4108% | 10 | 0 | 不通过 | 不通过 |
| F4 | 2021-04-01~2021-09-30 | 2022-04-01~2022-09-30 | 123 | +16.0297% | +7.8495% | −11.0209% | −20.5260% | **+36.5557** | 0.5408 | 24.7137% | 10 | 0 | 通过 | 通过 |
| F5 | 2021-10-01~2022-03-31 | 2022-10-10~2023-03-31 | 118 | +101.1153% | +40.5921% | +8.8684% | +19.0366% | **+82.0787** | 3.1840 | 7.7917% | 10 | 0 | 通过 | 通过 |
| F6 | 2022-04-01~2022-09-30 | 2023-04-03~2023-09-28 | 122 | −24.2084% | −13.0413% | −9.8043% | −18.5096% | **−5.6989** | −1.6409 | 15.8114% | 10 | 0 | 不通过 | 不通过 |
| F7 | 2022-10-01~2023-03-31 | 2023-10-09~2024-03-29 | 117 | −45.5783% | −25.4833% | −3.9960% | −8.0890% | **−37.4893** | −1.3809 | 45.1593% | 10 | 0 | 不通过 | 不通过 |
| F8 | 2023-04-01~2023-09-30 | 2024-04-01~2024-09-30 | 122 | +36.5034% | +16.9850% | +11.7422% | +24.6361% | **+11.8673** | 1.0158 | 15.1279% | 10 | **1** | 通过 | **不通过** |
| F9 | 2023-10-01~2024-03-31 | 2024-10-08~2025-03-31 | 117 | +20.5803% | +9.4699% | −8.6650% | −17.0946% | **+37.6749** | 0.9551 | 13.1346% | 10 | 0 | 通过 | 通过 |
| F10 | 2024-04-01~2024-09-30 | 2025-04-01~2025-09-30 | 125 | +35.2497% | +16.8788% | +19.3691% | +40.8843% | **−5.6346** | 1.2046 | 12.4807% | 10 | 0 | 不通过 | 不通过 |

- 年化口径 `len(nav)-1` 期、`days_per_year=242`；基准按声明窗计息（十折 `benchmark.declared == benchmark.actual`）。
- `stale` 列为 `stale_mark_count`；F1–F7、F9、F10 为 0，F8 为 1。
- 全部十折 `delisted_or_suspended_count` = `stale_mark_count`（F8 为 1，其余 0）。
- `fill_audit.illegal_fills` 十折均 0（成交笔数 F1 116 / F2 108 / F3 158 / F4 149 / F5 152 / F6 130 / F7 78 / F8 191 / F9 150 / F10 136）。

### 3.1 失败折的身份与形态（仅描述数值）

| 折 | 未满足的条件 | 具体数值 |
|---|---|---|
| F3 | #1 与 #2 同时未过 | 年化 −27.5734%（<0）、超额 −0.3607pp（≤0）；基准同期 −14.3479% |
| F6 | #1 与 #2 同时未过 | 年化 −24.2084%（<0）、超额 −5.6989pp（≤0）；基准同期 −9.8043% |
| F7 | #1 与 #2 同时未过 | 年化 −45.5783%（<0）、超额 −37.4893pp（≤0）；基准同期 −3.9960% |
| F10 | 仅 #2 未过 | 年化 +35.2497%（≥0）、超额 −5.6346pp（≤0）；基准同期 +19.3691% |
| F8 | 账面 #1/#2 均过，归零敏感性 #2 未过 | 见 §3.2 |

### 3.2 F8 退市股归零敏感性（独立重算）

- `account_semantics.stale_marks` 唯一项：`002089.SZ`，`price_used=0.24`、`price_date=2024-04-17`、
  `days_stale=112`、`market_value=114,240.00`（`nav_baseline=1,000,000` → 占 **11.4240%** 初始 NAV，
  占期末 NAV 9.7654%）。同一项也计入 `delisted_or_suspended_count=1`（`reason="price_fallback"`）。
- 归零口径：`total_return' = total_return − stale_market_value / nav_baseline`，再按 `(1+r)^(242/periods) − 1` 年化。

| 口径 | 累计收益 | 年化收益 | 基准累计 | 基准年化 | 累计超额 | 年化超额 | #1 | #2 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 账面 | +16.9850% | +36.5034% | +11.7422% | +24.6361% | +5.2428pp | +11.8673pp | 是 | 是 |
| 归零 | **+5.5610%** | **+11.3325%** | +11.7422% | +24.6361% | **−6.1812pp** | **−13.3037pp** | **是** | **否** |

- **#1 不翻**（+11.3325% 仍 ≥0）；**#2 翻为否**（年化超额 +11.8673pp → −13.3037pp）。
- 累计与年化两个口径分别列出，**不得**跨口径配对（如把 +11.8673 与 −6.1812 直接并列）。
- 该敏感性只用「期末 stale 市值归零」这一静态情景；**未**用独立可执行路径（真实清算价/无法成交）
  核实，「可执行性未证实」。

---

## 4. §5 判据表（分母固定 10 折；target 与 rolling 两个口径分列）

判据阈值来自 `scripts/research/walkforward_eval.py`：`MIN_PASS_FOLDS_V2=8`、`MAX_NEGATIVE_EXCESS_FOLDS_BY_FOLD_SET["v2"]=3`、
`MIN_RANK_SPEARMAN=0.5`、`NEIGHBORHOOD_MAX_EXCESS_RANGE=0.15`。

> **#7 / #8 / #9 已用预注册冻结输入实测**（`logs/walkforward_v2_halfyear_7thr/`，固定
> `target_size=100`、7 阈值 `{590,595,598,600,602,605,610}`）。下表三项为**预注册口径正式值**；
> 18 点粗网格诊断值只在 §4.1.1 作对照保留。

### 4.1 target（主档 `target_size=100, sell_buffer=500 → threshold=600`）

| # | 判据 | 门槛 | 实测 | 结果 |
|---|---|---|---|---|
| 1 | 单折税后收益 ≥ 0 | 10/10 | 账面收益非负 **7/10**（F3 −27.5734%、F6 −24.2084%、F7 −45.5783%）；20% 毛股息静态上界下仍 7/10 | **不满足**（账面代理已 7/10；税后路径未重跑） |
| 2 | 单折超额 > 0 | 10/10 | **6/10**（F3/F6/F7/F10 为负） | **不满足** |
| 3 | 单折并集峰值持仓 ≤ 10 | 10/10 | 十折逐笔 `ledger.jsonl` 重建 `ExecutionOccupancy` 并集：并集峰值 **10/10 折 = 10**、超限状态 **10/10 折 = 0**（详见 §4.5）；`peak_holdings` positions 计数同为 10 | **并集口径实测满足**（覆盖完整性仍为弱代理，见 §4.5） |
| 4 | 联合通过折数 ≥ 8 | ≥8 | **6/10**（`c4_pass_folds=6`、`c4_ok=false`） | **不满足** |
| 5 | 负超额折数 ≤ 3 | ≤3 | **4 折**（F3/F6/F7/F10；`c5_negative_excess_folds=4`） | **不满足** |
| 6 | 剔除最高超额折后均值 > 0 | >0 | **+0.153512**（剔除 F5 的 +82.0787pp 后 9 折算术均值） | 满足（`c6_ok=true`，基于账面超额） |
| 7 | 邻域同号（局部带 `{595,598,600,602,605}`） | 10/10 折带内同号 | **8/10** 折带内同号；不同号折 = **F3**（595 为 +0.1857pp、主参数 600 为 −0.3607pp）、**F10**（595/598 为 +0.3252pp、600 为 −5.6346pp、602 −2.8885pp、605 −2.6315pp） | **不满足** |
| 8 | 排名 Spearman ≥ 0.5（网格 2 的 7 阈值点） | ≥0.5，有效折 10 | **−0.066005**（`c8_method="leave_one_out_average_rank"`、`c8_n_folds_used=10`、`c8_undefined_folds=[]`、`c8_status="fail"`）；逐折 F1 −0.505225 / F2 −0.510252 / F3 −0.267261 / F4 −0.256136 / F5 +0.139443 / F6 +0.054554 / F7 −0.288675 / F8 +0.801784 / F9 +0.801784 / F10 −0.630062 | **不满足** |
| 9 | 平台极差 ≤ 15pp（同 #7 局部带） | ≤15pp | **9.4503pp**（F1；`c9_plateau_range_max=0.09450257405344553`、`c9_plateau_range_ok=true`） | **满足** |
| 10 | 因果性 | 通过 | 本脚本不判定（`c10_causality="见 tests（本脚本不判定）"`） | **未正式宣告** |

#### 4.1.1 #7/#8/#9 的预注册输入（七点阈值重跑）与实测结果

`docs/research/walkforward_prereg_v2_20261109.md` 对这三项的输入有冻结要求：

| 判据 | 预注册要求的输入 | 本次实际使用的输入 |
|---|---|---|
| #7 | §5.1 局部带 `{595,598,600,602,605}`（固定 `target_size=100`，7 阈值重跑中的 5 点） | **七点阈值回测** `logs/walkforward_v2_halfyear_7thr/` |
| #8 | §6.1 网格 2 的 7 个阈值点 `{590,595,598,600,602,605,610}` | 同上（`grid.target` 恰 7 行） |
| #9 | 同 #7 局部带 | 同上 |

**产物与命令**：`logs/walkforward_v2_halfyear_7thr/F1..F10/backtest.json`，由

```powershell
# 逐折（十折串行，台账 tmp/halfyear7_ledger.tsv）
D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe -m scripts.research.walkforward_eval `
    --fold <F1..F10> --backtest --preds logs/walkforward_v2_halfyear_fullcalendar/<F>/preds.npz `
    --fold-set v2 --train_protocol half_year --out-root logs/walkforward_v2_halfyear_7thr `
    --thresholds 590 595 598 600 602 605 610
```

生成。每折 `thresholds == [590,595,598,600,602,605,610]`、`primary_threshold == 600`、
`grid.target` 恰 7 行（`target_size=100` 固定，`sell_buffer = 阈值 − 100`），十折均满足。
**只回测、不重训**：`preds.npz` 与 half_year 十折主档同一份。

**主档一致性**：`primary.target`（`threshold=600`）的 `annual` 与 `excess` 与
`logs/walkforward_v2_halfyear/<F>/backtest.json` 的 `primary.target` **十折逐位相同**
（差值 0.0，非 ULP 级）。即七点重跑没有改变主参数点，只补充了邻域点。

target 口径逐折逐阈值年化超额（`excess`，单位 pp；`target_size=100` 固定）：

| 折 | 590 | 595 | 598 | **600（主）** | 602 | 605 | 610 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | +18.3831 | +18.3831 | +22.3094 | **+22.3094** | +22.3094 | +27.8334 | +28.9469 |
| F2 | +81.4260 | +81.4260 | +78.9372 | **+78.9372** | +76.0361 | +76.0361 | +76.0361 |
| F3 | +2.7485 | +0.1857 | −0.3607 | **−0.3607** | −0.3607 | −0.3607 | −0.3607 |
| F4 | +28.8038 | +34.3190 | +31.0266 | **+36.5557** | +36.5557 | +36.5557 | +36.5557 |
| F5 | +81.5455 | +82.0787 | +82.0787 | **+82.0787** | +82.0787 | +80.0197 | +80.0197 |
| F6 | −6.1777 | −6.1777 | −6.1620 | **−5.6989** | −5.2542 | −5.2542 | −5.8408 |
| F7 | −35.9023 | −35.9023 | −35.9023 | **−37.4893** | −37.4893 | −37.4893 | −37.4893 |
| F8 | +7.7223 | +11.8673 | +11.8673 | **+11.8673** | +11.8673 | +11.8673 | +11.4912 |
| F9 | +30.6358 | +37.6749 | +37.6749 | **+37.6749** | +37.6749 | +37.6749 | +36.7947 |
| F10 | +0.3252 | +0.3252 | +0.3252 | **−5.6346** | −2.8885 | −2.6315 | −9.9698 |

对应年化收益（`annual`，单位 %）：

| 折 | 590 | 595 | 598 | **600（主）** | 602 | 605 | 610 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | +35.2900 | +35.2900 | +39.2162 | **+39.2162** | +39.2162 | +44.7402 | +45.8537 |
| F2 | +72.2354 | +72.2354 | +69.7466 | **+69.7466** | +66.8455 | +66.8455 | +66.8455 |
| F3 | −24.4642 | −27.0270 | −27.5734 | **−27.5734** | −27.5734 | −27.5734 | −27.5734 |
| F4 | +8.2778 | +13.7930 | +10.5006 | **+16.0297** | +16.0297 | +16.0297 | +16.0297 |
| F5 | +100.5821 | +101.1153 | +101.1153 | **+101.1153** | +101.1153 | +99.0563 | +99.0563 |
| F6 | −24.6872 | −24.6872 | −24.6716 | **−24.2084** | −23.7638 | −23.7638 | −24.3504 |
| F7 | −43.9914 | −43.9914 | −43.9914 | **−45.5783** | −45.5783 | −45.5783 | −45.5783 |
| F8 | +32.3584 | +36.5034 | +36.5034 | **+36.5034** | +36.5034 | +36.5034 | +36.1274 |
| F9 | +13.5413 | +20.5803 | +20.5803 | **+20.5803** | +20.5803 | +20.5803 | +19.7001 |
| F10 | +41.2095 | +41.2095 | +41.2095 | **+35.2497** | +37.9959 | +38.2528 | +30.9145 |

**#7 邻域同号（局部带 `{595,598,600,602,605}`，判定「带内每点符号与主参数 600 一致」）**：
**8/10 折同号**，不同号折 = **F3、F10**。

- F3：主参数 600 为 −0.3607pp（负），带内 595 为 **+0.1857pp**（正）→ 不同号。
- F10：主参数 600 为 −5.6346pp（负），带内 **595/598 均为 +0.3252pp**（正），602 −2.8885pp、605 −2.6315pp 为负 → 不同号。
- 其余 8 折（F1/F2/F4/F5/F6/F7/F8/F9）带内 5 点符号全部与主参数一致。

**#9 平台极差（同带内年化超额极差 ≤ 15pp）**：**满足**，最大极差 **9.4503pp**（F1）。

| 折 | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 带内极差（pp） | **9.4503** | 5.3899 | 0.5464 | 5.5291 | 2.0590 | 0.9234 | 1.5870 | 0.0000 | 0.0000 | 5.9598 |

`c9_plateau_range_max = 0.09450257405344553`、`c9_plateau_range_ok = true`。

**#8 排名 Spearman（留一法 + 平均秩，7 阈值输入）**：**−0.066005**，不满足（门槛 ≥0.5）。

- 用 `scripts/research/walkforward_eval.py --summary --fold-set v2 --train_protocol half_year`
  在**独立 out-root**（`tmp/sum7/`，内含七点产物的副本）上计算，**未覆盖**
  `logs/walkforward_v2_halfyear/summary.json`。
- `c8_method="leave_one_out_average_rank"`、`c8_n_folds_used=10`、`c8_required_folds=10`、
  `c8_undefined_folds=[]`、`c8_detail.undefined_reasons={}`、`c8_status="fail"`、`c8_ok=false`。
- 逐折：F1 −0.505225 / F2 −0.510252 / F3 −0.267261 / F4 −0.256136 / F5 +0.139443 /
  F6 +0.054554 / F7 −0.288675 / F8 +0.801784 / F9 +0.801784 / F10 −0.630062。
- 独立复算（不经 `walkforward_eval`，直接读 `grid.target` 的 7 个 `excess` 做留一法平均秩
  Spearman）得同一均值 −0.0660045757；若改用序位秩则为 −0.100000，符号与结论不变。

**与 18 点粗网格诊断的对比（关键）**：

| 判据 | 18 点粗网格诊断（旧，非冻结输入） | 七点预注册输入（本结果） | 变化性质 |
|---|---|---|---|
| #7 | `false`，**4 折**不同号（F3/F6/F8/F10） | `false`，**2 折**不同号（F3/F10） | 判定不变；不同号折集合随输入集收紧而变小 |
| #8 | −0.116303（18 参数输入） | **−0.066005**（7 阈值输入，10/10 折有定义） | 判定不变（均 fail）；数值更新为预注册输入下的正式值 |
| #9 | 66.7654pp（该输入下超 15pp） | **9.4503pp（满足）** | **不是同一判据的翻转**：18 点从未被承认为 #9 的判定输入；#9 此前是「未按冻结输入测」，现补齐后满足 |

→ 此前「不能用 18 点粗网格宣告 #9 正式失败」的判断成立：粗网格把 `target_size` 与
`sell_buffer` 同时变动（`threshold = target_size + sell_buffer` 非单一变量），极差被放大到
66.7654pp；固定 `target_size=100`、只动阈值 ±5 后极差为 9.4503pp。

**读法边界（不得误读为策略改善或判据翻转）**：上表是**同一冻结 preds 在两种不同参数输入集上的两个数**。
#9 是「此前未按冻结输入测 → 现按冻结输入测且满足」，**不是**同一判据在策略上的改善，
也**不是**「18 格诊断错了、策略变好了」，更**不得**写成「66.77pp → 9.45pp 的翻转」。
两份产物（18 格与七点）都只读同一批预测，差异仅来自被比较的参数点集合。同理 #7 的
「4 折不同号 → 2 折不同号」只是输入集收紧后的数值变化，结论始终是「不满足」。
三项均为**预注册输入口径的实测值**，**不等于**正式执行门禁通过
（十折 `formal_execution_gate_passed=false` 不变）。

同时注意字段语义：`c7_neighborhood_all_same_sign` 是「带内每点超额**符号与主参数一致**」，
**不是**「邻域内超额全为正」。打印行 `#7 邻域全正` 是脚本文案，判定逻辑见
`walkforward_eval.py` `_neighborhood_pass`（显式阈值分支：
`consistent = all(sign == (primary_excess > 0.0) for sign in signs)`）。

**18 点粗网格诊断值（保留作对照，不再是 #7/#9 的判定输入）**：

target 口径 #8 粗网格诊断的逐折 Spearman（留一法 + 平均秩，`c8_method="leave_one_out_average_rank"`，
输入为 18 个 `(target_size, sell_buffer)` 点）：

| F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 | 均值（诊断） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| +0.041301 | −0.405573 | −0.678019 | +0.403509 | −0.358101 | +0.001032 | −0.475748 | +0.256966 | +0.188854 | −0.137255 | **−0.116303** |

target 口径 #7 粗网格诊断逐折（邻域 = `target_size∈{80,100,120}` × `sell_buffer∈{200,500}`，每折 6 点）：

| 折 | 主参数超额 | 带内同号 | 带内极差 |
|---|---:|---|---:|
| F1 | +22.3094pp | 是 | 20.9038pp |
| F2 | +78.9372pp | 是 | 66.7654pp |
| F3 | −0.3607pp | **否** | 16.0208pp |
| F4 | +36.5557pp | 是 | 33.9187pp |
| F5 | +82.0787pp | 是 | 6.3174pp |
| F6 | −5.6989pp | **否** | 14.0248pp |
| F7 | −37.4893pp | 是 | 9.2670pp |
| F8 | +11.8673pp | **否** | 27.6493pp |
| F9 | +37.6749pp | 是 | 16.3716pp |
| F10 | −5.6346pp | **否** | 17.4451pp |

> 这 6 点邻域里 `target_size` 与 `sell_buffer` 同时变化，退出阈值
> `threshold = target_size + sell_buffer` 因而非单一变量；它不是 §5.1 要求的「固定
> `target_size=100`、只动阈值 600 附近 ±2/±5」的局部带。

**rolling 口径不受七点重跑影响**：`--thresholds` 只作用于 target 网格，`grid.rolling`
仍是 `top_n` 5 点（8/9/10/11/12）。`tmp/sum7/summary.json` 的 rolling 侧与
`logs/walkforward_v2_halfyear/summary.json` 完全一致（`c7=false`、`c8=+0.53`、`c9=0.090725`），
故 §4.2 的 rolling #7/#8/#9 仍标注为「非 §5.1/§6.1 冻结输入」。

### 4.2 rolling（`top_n` 变体）

| # | 判据 | 门槛 | 实测 | 结果 |
|---|---|---|---|---|
| 1 | 单折税后收益 ≥ 0 | 10/10 | 账面非负 **4/10**（F1/F2/F5/F10 为正，其余 6 折为负） | 不满足 |
| 2 | 单折超额 > 0 | 10/10 | **5/10**（F1/F6/F7/F8/F10 为负） | 不满足 |
| 3 | 单折并集峰值持仓 ≤ 10 | 10/10 | `peak_holdings` 10/10 ≤ 10 | 代理满足；**rolling 变体无逐笔 ledger，并集未测**（`--write-ledger` 只在 primary 主档落盘） |
| 4 | 联合通过折数 ≥ 8 | ≥8 | **2/10**（F2/F5；`c4_pass_folds=2`） | 不满足 |
| 5 | 负超额折数 ≤ 3 | ≤3 | **5**（`c5_negative_excess_folds=5`） | 不满足 |
| 6 | 剔除最高超额折后均值 > 0 | >0 | **−0.074040** | 不满足 |
| 7 | 邻域同号 | 10/10 | **false**（F3/F6 不同号）；输入为 `top_n` 网格 5 点 | 预注册未为 rolling 定义冻结输入，仅诊断 |
| 8 | 排名 Spearman ≥ 0.5 | ≥0.5 | **+0.53**（`c8_status="pass"`，有效折 10/10；输入为 `top_n` 5 点） | 同上 |
| 9 | 平台极差 ≤ 15pp | ≤15pp | **0.090725**（9.0725pp）；输入同上 | 同上 |
| 10 | 因果性 | 通过 | 本脚本不判定 | 未正式宣告 |

rolling 口径逐折（`primary.rolling`，`top_n=10`）：

| 折 | 年化 | 累计 | 超额(pp) | peak |
|---|---:|---:|---:|---:|
| F1 | +8.3891% | +3.9716% | −8.5177 | 10 |
| F2 | +2.8665% | +1.4468% | +12.0571 | 10 |
| F3 | −22.4655% | −11.6681% | +4.7472 | 10 |
| F4 | −9.1675% | −4.7696% | +11.3586 | 10 |
| F5 | +25.7738% | +11.8306% | +6.7372 | 10 |
| F6 | −21.1559% | −11.2930% | −2.6463 | 10 |
| F7 | −29.7488% | −15.6934% | −21.6598 | 10 |
| F8 | −15.1616% | −7.9548% | −39.7977 | 10 |
| F9 | −4.9212% | −2.4103% | +12.1733 | 10 |
| F10 | +11.9696% | +6.0136% | −28.9147 | 10 |

> `primary.rolling` 指的是**交易策略的持仓数变体**（`walkforward_eval.py` 的 `PRIMARY_TOPN=10` 网格），
> 与训练归一化 `NORMALIZE=rolling` **无关**。本文两个只读口径并列，rolling 不作为主判据。
> rolling 口径的 #7/#8/#9 来自 `top_n` 共 5 个取值（默认 8/9/10/11/12）。预注册 §5.1/§6.1 只对
> target 的退出阈值定义了冻结输入，**未**为 rolling 定义对应输入；故这三项在 rolling 上只作诊断记录，
> 不按预注册判据宣告。七点阈值重跑（`--thresholds`）只作用于 target 网格，rolling 侧与
> `logs/walkforward_v2_halfyear/summary.json` 逐字段相同。

### 4.3 复核方式

判据与逐折数值由 `scripts/research/halfyear_preflight.py`（只读扫描 `F*/backtest.json`）
与独立 Python 重算两条路径交叉核对：

- `halfyear_preflight`：账面通过 **6**（`F1 F2 F4 F5 F8 F9`）、归零敏感性通过 **5**
  （`F1 F2 F4 F5 F9`）、`乐观上界 6/10`、结论 `账面代理不通过：6/10`。原始输出见归档 `preflight.txt`。
- 独立重算 `summary.json` 的 `c4/c5/c6`（6 / 4 / 0.1535122204）与 `c8`（逐折 10 个 Spearman +
  均值 −0.1163033379 + rolling 0.53），与文件字段逐位一致。
- 七点阈值产物（`logs/walkforward_v2_halfyear_7thr/`）的 #7/#8/#9 由两条路径交叉核对：
  `walkforward_eval --summary`（独立 out-root `tmp/sum7/`）与独立 Python 重算
  （直接读 `grid.target` 的 7 个 `excess`，自行做留一法平均秩 Spearman）。
  #8 均值两侧同为 −0.0660045757；#9 最大极差同为 0.09450257405344553；
  #7 不同号折两侧同为 F3/F10。主参数点 `annual`/`excess` 与 half_year 主档十折逐位相同。
- #3 并集（§4.5）由两条路径交叉核对：本会话对十折逐折重跑
  `scripts.research.c3_union_from_ledger`，与各折目录内 `ledger.jsonl.c3.json` 的
  `validity` / `event_count` / 三口径 `n_states` / `peak_union` /
  `n_union_gt_max_holdings` / `n_union_ne_positions` **逐字段相同**（10 折）。

### 4.4 `#1` 税后上界（20% 毛股息静态扣款情景，不改账面数值）

`after_tax_total = total_return − 0.20·gross_cash_dividends_paid/nav_baseline`、
`after_tax_annual = (1+after_tax_total)^(242/periods) − 1`；`nav_baseline=1,000,000`（10/10 折）。

| 折 | 账面累计 | 毛股息 | 税后累计 | 税后年化 | 税后 ≥0 |
|---|---:|---:|---:|---:|---|
| F1 | +17.3464% | 440.00 | +17.3376% | +39.1947% | 是 |
| F2 | +30.8578% | 23,287.00 | +30.3921% | +68.5600% | 是 |
| F3 | −14.5552% | 0.00 | −14.5552% | −27.5734% | 否 |
| F4 | +7.8495% | 9,632.90 | +7.6569% | +15.6222% | 是 |
| F5 | +40.5921% | 0.00 | +40.5921% | +101.1153% | 是 |
| F6 | −13.0413% | 8,698.70 | −13.2153% | −24.5089% | 否 |
| F7 | −25.4833% | 0.00 | −25.4833% | −45.5783% | 否 |
| F8 | +16.9850% | 7,665.48 | +16.8317% | +36.1488% | 是 |
| F9 | +9.4699% | 2,751.00 | +9.4149% | +20.4550% | 是 |
| F10 | +16.8788% | 1,350.00 | +16.8518% | +35.1892% | 是 |

该上界下 `#1` 仍为 **7/10**（F3/F6/F7 为负），`#2` 仍为 6/10，联合仍为 6/10。
这只能表述为「该静态上界不改变账面代理判决」，**不是**税后路径重跑。

### 4.5 判据 #3 的占用并集实测（half_year 十折）

**产物与命令**：`logs/walkforward_v2_halfyear_ledger/F1..F10/`，由

```powershell
$env:PYTHONPATH='.'
$py = 'D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe'
foreach ($f in 'F1'..'F10') {
    & $py -B -m scripts.research.walkforward_eval --fold $f --backtest `
        --preds "logs/walkforward_v2_halfyear_fullcalendar/$f/preds.npz" `
        --fold-set v2 --train_protocol half_year `
        --out-root logs/walkforward_v2_halfyear_ledger `
        --thresholds 600 --write-ledger
}
```

生成，台账 `tmp/halfyear_ledger_run.tsv`（十折 `bt` 行 **全部 `exit=0`**，F10 12:05:32 完成）。
**这是一份新台账**，与原 18 点主链路的 `tmp/halfyear_ledger.tsv` 不同文件；后者 F1 的 `bt`
仍是 `exit=1`（见 §7 边界 7 / 边界 11），本次**不补写、不改写**那行。
`--write-ledger` **只对 primary 主档**落 `ledger.jsonl`；`thresholds == [600]`、
`primary_threshold == 600`（`target_size=100`、`sell_buffer=500`），即主档参数。
每折目录另有 `backtest.json` 与 `ledger.jsonl.c3.json`（`c3_union_from_ledger` 的 JSON 输出）。

占用定义与 `backtest/cnn_adapter/occupancy.py` `ExecutionOccupancy` 一致：

```
occupied = {code : positions[code] > 0} ∪ {code : locked[code] > 0}
         ∪ {instrument_id : unlisted_entitlements[*].shares > 0}
```

三个口径分别统计（`row_post_state` = 逐事件 `post_state`；`all_states_pre_post` = 展开 `pre_state`；
`daily_decision` = 当日最后一条非 snapshot 事件的 `post_state`，当日无订单时退回首条 snapshot）。

**十折结果**（行口径为主，与 `ledger.jsonl.c3.json` 逐字段核对一致）：

| 折 | validity | 事件 | 决策状态 | 期数 | 并集峰值（三口径） | 超限状态（三口径） | union≠positions（row / pre+post / daily） |
|---|---|---:|---:|---:|---|---|---|
| F1 | ok | 594 | 122 | 117 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |
| F2 | ok | 582 | 128 | 123 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |
| F3 | ok | 720 | 123 | 118 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |
| **F4** | ok | 703 | 128 | 123 | 10 / 10 / 10 | 0 / 0 / 0 | **6 / 12 / 1** |
| F5 | ok | 702 | 123 | 118 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |
| F6 | ok | 650 | 127 | 122 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |
| F7 | ok | 478 | 122 | 117 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |
| F8 | ok | 833 | 127 | 122 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |
| F9 | ok | 704 | 122 | 117 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |
| F10 | ok | 680 | 130 | 125 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 |

**F4 的 6 个 `union≠positions` 状态**（全部集中在 2022-07-07 的 `row[381]`–`row[386]` 的 `post_state`）：

| label | positions | locked | entitlements | union |
|---|---:|---:|---:|---:|
| row[381] | 8 | 0 | 1 | 9 |
| row[382] | 8 | 0 | 1 | 9 |
| row[383] | 7 | 0 | 1 | 8 |
| row[384] | 7 | 0 | 1 | 8 |
| row[385] | 8 | 1 | 1 | 9 |
| row[386] | 8 | 1 | 1 | 9 |

明细：`unlisted_entitlements` 中 `shares>0` 的唯一项是
`walkforward-F4:dividend:20618:share-ex:2022-07-07` → `instrument_id=300861.SZ, shares=240.0`
（未上市送转权益，不在 `positions` 也不在 `locked`）。因此该权益使并集比 positions 多 1 只，
**并集口径确实未退化为 positions 口径**；计入后峰值仍为 10、超限状态 0。
（`row[385]/row[386]` 的 `locked` 非零项为 `603612.SH 3400.0`，但它同时也在 `positions` 中，
所以 union 只比 positions 多出权益那 1 只。）

**主档行为一致性**：十折 `logs/walkforward_v2_halfyear_ledger/F<n>/backtest.json` 的
`primary.target` 与 `logs/walkforward_v2_halfyear/F<n>/backtest.json` 的 `primary.target`
**逐折 36 个 key 全部相等**（10/10，零差异）——加 `--write-ledger` 未改变回测行为。

**覆盖代理**（弱证据，不是完整覆盖证明）：

| 折 | ledger 日历日 | 声明窗内 ledger 日 | 声明 test 窗 `n_days` | 决策状态数 | 回测 `periods` |
|---|---:|---:|---:|---:|---:|
| F1 | 122 | 118 | 118 | 122 | 117 |
| F2 | 128 | 124 | 124 | 128 | 123 |
| F3 | 123 | 119 | 119 | 123 | 118 |
| F4 | 128 | 124 | 124 | 128 | 123 |
| F5 | 123 | 119 | 119 | 123 | 118 |
| F6 | 127 | 123 | 123 | 127 | 122 |
| F7 | 122 | 118 | 118 | 122 | 117 |
| F8 | 127 | 123 | 123 | 127 | 122 |
| F9 | 122 | 118 | 118 | 122 | 117 |
| F10 | 130 | 126 | 126 | 130 | 125 |

每折 ledger 覆盖的交易日 = 声明窗 `n_days` **+ 4**：多出 **1 个 test 窗前一交易日**
（如 F1 的 2020-09-30，作决策上下文）与 **3 个 test 窗后的结算缓冲交易日**
（如 F1 的 2021-04-01/04-02/04-06）。逐折实测：`[start, end]` 内的 ledger 日历日数
**恰等于** `test_window_actual.n_days`（10/10 折），即声明窗内每个交易日都有 ledger 记录。
决策状态数等于 ledger 覆盖的日历日数，且均 ≥ 回测 `periods`（`periods = n_days − 1`）。

**边界（逐条）**：

- `validity="ok"` 只证明**该份 ledger 自身结构完整**（三 bucket 齐备、`shares` 有限非负），
  **不**证明 ledger 覆盖了全部交易日 / 全部策略事件；峰值只是**给定该覆盖范围**的条件性统计。
- 「声明窗内 ledger 日历日数 == `n_days`」与「决策状态数 ≥ 回测期数」都只是**弱覆盖代理**，
  不是完整覆盖证明：前者只核对日期集合，不能证明某个交易日内的事件（提交/成交/拒单等）
  被完整记录，也不能证明窗口外不存在被漏记的策略事件。
- **峰值恰为 10 不构成通过**；判据 #3 要求的是**超限状态数 = 0**（本表中三口径均 0）。
- 本节 #3 结论**仅覆盖 half_year 十折、主档参数 `threshold=600`、`target_size=100`、
  `sell_buffer=500`**；rolling（`top_n`）变体不落 ledger，不在本节范围内。
- 本节**不改变 #4 = 6/10**：联合通过数由 #1/#2 的账面代理口径决定，不依赖 #3 的并集口径。

**结论**：这解除了此前「#3 并集口径在 half_year 十折上结构性不可重建」的缺口 ——
十折并集峰值均为 10、超限状态均为 0，且 F4 提供了权益非零、并集真正大于 positions 的非退化证据。
但**不等于**正式验收通过：`#4` 仍为 6/10（门槛 8/10），正式 #1（税后真实资金预算）、
`#10` 因果性、ST / 行业 PIT / 税务门禁均未解除，覆盖完整性仍只是弱代理。

---

## 5. 双口径进度

| 口径 | 通过折数 | 通过折 | 说明 |
|---|---:|---|---|
| 账面代理 | **6/10** | F1 F2 F4 F5 F8 F9 | 非正式判据（#1 账面；#3 已用十折 ledger 实测并集，见 §4.5） |
| 退市股归零敏感性 | **5/10** | F1 F2 F4 F5 F9 | F8 的年化超额由 +11.8673pp 转 −13.3037pp（#2 翻负），#1 仍为正 |

两个口径都**不是**正式判据：正式 #1（税后真实资金预算）仍**未测**；正式 #3 已用 half_year 十折逐笔
`ledger.jsonl` 重建（§4.5，超限状态 0），但该节的覆盖完整性仍是弱代理（见 §4.5 与 §7 边界 4）。
「归零敏感性」只改变期末一期 stale 持仓的估值取值方式，不是可执行路径重跑。

---

## 6. 与 expanding 十折的对照

两份产物 test 窗逐折相同（基准累计逐折相同），但**训练窗与训练规模不同**；
此外 early-stop 选中的 `best_epoch`、优化轨迹与逐折 `git_head` 也都不同
（`best_epoch` half_year F1..F10 = 8/6/14/15/1/1/1/3/9/9 vs expanding = 6/5/8/11/2/3/9/8/4/1；
`git_head` half_year 跨 9 个提交）。
因此本文**不作单因解释**：不把 Δ 归因于训练窗长度（或样本量、或 epoch 数）中的任何单一因素。

| 折 | half_year 年化 | half_year 超额 | expanding 年化 | expanding 超额 | Δ年化(pp) | Δ超额(pp) | n_train half_year | n_train expanding | 比例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | +39.2162% | +22.3094 | +140.5724% | +123.6655 | −101.36 | −101.36 | 375,645 | 3,286,831 | 1:8.75 |
| F2 | +69.7466% | +78.9372 | +1.4279% | +10.6185 | +68.32 | +68.32 | 410,120 | 3,736,029 | 1:9.11 |
| F3 | −27.5734% | −0.3607 | −20.9666% | +6.2461 | −6.61 | −6.61 | 407,764 | 4,184,249 | 1:10.26 |
| F4 | +16.0297% | +36.5557 | +13.3781% | +33.9042 | +2.65 | +2.65 | 457,593 | 4,685,139 | 1:10.24 |
| F5 | +101.1153% | +82.0787 | +25.2204% | +6.1839 | +75.89 | +75.89 | 465,234 | 5,196,520 | 1:11.17 |
| F6 | −24.2084% | −5.6989 | −12.1706% | +6.3390 | −12.04 | −12.04 | 508,591 | 5,753,756 | 1:11.31 |
| F7 | −45.5783% | −37.4893 | +13.6383% | +21.7273 | −59.22 | −59.22 | 505,310 | 6,309,509 | 1:12.49 |
| F8 | +36.5034% | +11.8673 | +14.2040% | −10.4321 | +22.30 | +22.30 | 539,868 | 6,901,827 | 1:12.78 |
| F9 | +20.5803% | +37.6749 | +36.6027% | +53.6972 | −16.02 | −16.02 | 531,390 | 7,487,161 | 1:14.09 |
| F10 | +35.2497% | −5.6346 | +9.8111% | −31.0732 | +25.44 | +25.44 | 562,461 | 8,104,687 | 1:14.41 |

- 两套协议的联合通过数同为 **6/10**，但**失败折身份不同**：
  half_year 未过 F3/F6/F7/F10；expanding 未过 F3/F6/F8/F10。
- Δ年化与 Δ超额逐折数值相同（基准相同、`excess = annual − benchmark_declared_annual`）。
- 差值方向不一致（**5 折** half_year 更低：F1/F3/F6/F7/F9；**5 折**更高：F2/F4/F5/F8/F10）；本文**不**据此给出训练窗长度的因果解释。
- expanding 侧 #8 正式均值为 `null`（F8 在 7 阈值网格上为常数窗口）；half_year 侧 #8 在**同一套
  7 阈值输入**上为 **−0.066005**（10/10 折有定义）。两侧输入集已对齐，但 expanding 侧因 F8
  未定义而无正式均值，故仍**不可横比**（一边是 `null`，一边是数值）。
- expanding 侧参考值（冻结）：联合 **6/10**、`c8_spearman_mean=null`、9 折诊断均值 **−0.238252**、
  D0 `#8` 冻结值 **0.391641**（序位秩、`cross_fold_mean_inclusive`）—— 本文不改动这些数值。

---

## 7. 边界声明（逐条）

1. **`#1` 仍是账面代理口径**：用的是账面 NAV 收益（`dividend_tax_status="pretax"`），
   正式 `#1`（税后真实资金预算）**未测量**。`#3` 的并集口径已在十折实测（§4.5），
   但其覆盖完整性未证明（见边界 4）。
2. **税后年化只是 20% 毛股息上界静态情景**，不是税后路径重跑。换算式
   `after_tax_total = total_return − 0.20·gross_cash_dividends_paid/nav_baseline`、
   `after_tax_annual = (1+after_tax_total)^(242/periods) − 1`。该上界下 #1 仍为 7/10，不改变本文任何判定。
   未建模：整手约束、延迟税追扣、现金税改变买入路径、差异化税率。
3. **门禁未解除**：十折 `st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`、
   `formal_execution_gate_passed=false`。ST / 行业 PIT / 税务门禁**未解除**。
   `st_filter={"enabled": false}`（策略层 ST 过滤未启用）。
4. **`#3` 的并集口径已在 half_year 十折实测，但覆盖完整性未证明**：十折
   `logs/walkforward_v2_halfyear_ledger/F<n>/ledger.jsonl` 经 `scripts.research.c3_union_from_ledger`
   重建的 `ExecutionOccupancy` 并集峰值为 10、超限状态 0（§4.5）。这解除了此前「十折无逐笔 ledger、
   并集口径结构性不可重建」的缺口，但 `validity="ok"` 只证明**该份 ledger 自身结构完整**，
   **不**证明它覆盖了全部交易日/全部策略事件；「决策状态数 ≥ 回测期数」只是弱覆盖代理。
   rolling 变体（`top_n`）不落 ledger，其 #3 仍只有 `peak_holdings`。
5. **`#10` 因果性未正式宣告**：`summary.json` 只写 `c10_causality="见 tests（本脚本不判定）"`。
   本文不声称因果性通过。
6. **F8 依赖退市股陈旧估值**：`002089.SZ` 476,000 股 @ 0.24 = 114,240 元（期末 NAV 的 9.7654%）
   按 `stale_mark` 计价，最后有效价日期 2024-04-17（112 天陈旧）。该持仓的**可执行性未证实**；
   归零口径下 #2 转负（§3.2）。
7. **台账不完全对称（原 18 点主链路）**：`tmp/halfyear_ledger.tsv` 中 F1 的 `bt` 只有 `exit=1`
   （首轮 `preds_meta` 契约缺陷），修复后手工重跑成功但未补写台账；F2–F10 的
   `train`/`infer`/`bt` 均有 `exit=0` 记录。**七点回测是另一份台账** `tmp/halfyear7_ledger.tsv`，
   十折 `bt` 全部 `exit=0`（F1 08:59:37→09:02:05 … F10 10:08:06→10:19:00），无重试、无补写。
   该 `exit=0` 只覆盖**七点回测阶段**，不改写原 18 点主链路 F1 的 `exit=1` 记录。
8. **F1–F10 训练启动时 `git_head` 不同**（10 折共 9 个不同提交），且属于同一条协议实现演进路径；
   本文不主张十折在逐位相同的代码快照上训练。
9. **#7/#9 的判定输入已对齐预注册**：两项取自 `logs/walkforward_v2_halfyear_7thr/` 的
   七点阈值回测（固定 `target_size=100`、阈值 `590/595/598/600/602/605/610`，#7/#9 用局部带
   `{595,598,600,602,605}`），是独立回测产物，**只回测不重训**（`preds.npz` 与主档同源）。
   原 18 点笛卡尔邻域（`target_size∈{60,80,100,120,150,200}` × `sell_buffer∈{0,200,500}`）
   只作对照保留在 §4.1.1，**不再是 #7/#9 的判定输入**。两项均为预注册输入口径的实测值，
   但**不等于**正式执行门禁通过（`formal_execution_gate_passed=false`）。
   **#9 的变化是「从未按冻结输入测」补齐为「按冻结输入测且满足」，不是同一判据在策略上的改善**；
   18 点粗网格的 66.7654pp 与七点的 9.4503pp 是不同输入集上的两个数，不得当作同一判据的前后对比。
10. **18 点交易参数网格只有 summary 级数值**（`backtest.json` 的 `grid.target`，每折 18 点），
    本文不做定性归类，也不给出超出本表数值范围的推断，
    只陈述本次既定配置（`threshold=600`、18 点网格、seed=42、`bs1024/lr1.2e-3`）的实测结果。
11. **F1 的 `bt` 没有真实 `exit=0` 台账记录（原 18 点主链路）**：台账 `halfyear_ledger.tsv` 中 F1 的 `bt` 行为
    `exit=1`（2026-11-11 21:56:11→21:56:41），修复 `preds_meta` 溯源缺陷（`2a2c177`）后
    手工重跑成功，产物存在且可复核，但**未补写台账**。本文按产物证据采信 F1 回测结果，
    **不倒写**一个不存在的 `exit=0`。七点回测的 `exit=0` 是另一阶段（见边界 7），不得用来
    补写或替换该行。

---

## 8. 复现命令

```powershell
# 只读预检（不改任何产物）
$env:PYTHONPATH='.'
D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe -m scripts.research.halfyear_preflight `
    --out-root logs/walkforward_v2_halfyear --train-protocol half_year
```

训练/推理/回测启动器为 `tmp/halfyear_run.ps1`（train → infer → bt，严格退出码，台账 `tmp/halfyear_ledger.tsv`），
逐折串行参数 `--seed 42 --batch_size 1024 --lr 1.2e-3 --num_workers 2`。

七点阈值回测（**只回测不重训**，复用 half_year 十折 `preds.npz`）由 `tmp/hy7_all.ps1` 驱动，
台账 `tmp/halfyear7_ledger.tsv`（十折 `bt` 行全 `exit=0`）：

```powershell
$env:PYTHONPATH='.'
$py = 'D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe'
foreach ($f in 'F1','F2','F3','F4','F5','F6','F7','F8','F9','F10') {
    & $py -B -m scripts.research.walkforward_eval --fold $f --backtest `
        --preds "logs/walkforward_v2_halfyear_fullcalendar/$f/preds.npz" `
        --fold-set v2 --train_protocol half_year `
        --out-root logs/walkforward_v2_halfyear_7thr `
        --thresholds 590 595 598 600 602 605 610
}
# 判据汇总（独立 out-root，不覆盖 logs/walkforward_v2_halfyear/summary.json）
& $py -m scripts.research.walkforward_eval --summary --fold-set v2 --train_protocol half_year `
    --out-root <独立 out-root，内含 F1..F10/backtest.json 副本>
```

判据 #3 的逐笔 ledger（**只回测不重训**，主档参数）由 `tmp/ledger_all.ps1` 驱动，
台账 `tmp/halfyear_ledger_run.tsv`：

```powershell
$env:PYTHONPATH='.'
$py = 'D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe'
foreach ($f in 'F1','F2','F3','F4','F5','F6','F7','F8','F9','F10') {
    & $py -B -m scripts.research.walkforward_eval --fold $f --backtest `
        --preds "logs/walkforward_v2_halfyear_fullcalendar/$f/preds.npz" `
        --fold-set v2 --train_protocol half_year `
        --out-root logs/walkforward_v2_halfyear_ledger `
        --thresholds 600 --write-ledger
}
# 逐折并集校验（只读 ledger）
foreach ($f in 'F1'..'F10') {
    & $py -B -m scripts.research.c3_union_from_ledger `
        --ledger "logs/walkforward_v2_halfyear_ledger/$f/ledger.jsonl"
}
```

---

## 9. 证据归档

`D:\code\cnn_evidence\halfyear_10fold_20261112\`（**完整副本**，源产物未删除）

| 内容 | 文件 | 份数 |
|---|---|---:|
| 判据汇总 | `summary.json` | 1 |
| 十折回测 | `F1..F10/backtest.json` | 10 |
| 十折训练身份 | `F1..F10/run_identity.json` | 10 |
| 十折模型权重 | `F1..F10/best_model.pth`（45,108,497 / 45,109,585 B） | 10 |
| 十折训练配置 | `F1..F10/config.json` | 10 |
| 十折逐 epoch 指标 | `F1..F10/epoch_metrics.json` | 10 |
| 十折训练日志 | `F1..F10/training.log` | 10 |
| 十折预测矩阵 | `F1..F10/preds.npz` | 10 |
| 十折预测元数据 | `F1..F10/preds_meta.json` | 10 |
| 推理清单 | `preds_manifest.json` | 1 |
| 全链路台账 | `halfyear_ledger.tsv` | 1 |
| 启动器 | `halfyear_run.ps1`、`halfyear_all.ps1` | 2 |
| 预检输出 | `preflight.txt` | 1 |
| 模型身份清单 | `best_models.sha256`（fold / sha256 / bytes / 归档路径 / 源路径） | 1 |
| 校验和 | `SHA256SUMS.csv`（`sha256,bytes,relpath`） | 1 |
| 清单 | `MANIFEST.md` | 1 |

体积约 **757 MiB**（模型权重 430.2 MiB + `preds.npz` 321.7 MiB + 其余约 5 MiB）。
复制后逐文件与源 SHA256 比对：8 类 × 10 折 = 80 个文件 **0 不符**。
权重与预测本体**已实际复制**，源目录同时保留；`best_model.pth` 与 `preds.npz` 的逐位重训可复原性**未验证**
（F1–F10 训练启动时 `git_head` 共 9 个不同提交，CUDA/硬件非确定性未排除）。

### 9.1 七点阈值回测归档

`D:\code\cnn_evidence\halfyear_7thr_20261112\`（**完整副本**，源产物未删除，**不覆盖**原 18 点产物）

| 内容 | 文件 | 份数 |
|---|---|---:|
| 七点回测 | `logs/walkforward_v2_halfyear_7thr/F1..F10/backtest.json` | 10 |
| 判据汇总 | `logs/walkforward_v2_halfyear_7thr/summary.json`（`out_root` 指向该七点根） | 1 |
| 台账 | `tmp/halfyear7_ledger.tsv`（十折 `bt` 全 `exit=0`） | 1 |
| 启动器 | `tmp/hy7_all.ps1`、`tmp/hy7_f1.ps1` | 2 |
| 逐折日志 | `tmp/hy7_F1..F10.out.log` / `.err.log` | 20 |
| #7/#9 计算脚本 | `tmp/band_check.py` | 1 |
| **输入身份清单** | `input_identity.csv`（10 行，逐折钉 preds/权重/`preds_meta`/`run_identity` 的 SHA256 与归档路径） | 1 |
| 复核脚本与输出 | `verify/`（6 脚本 + 4 输出） | 10 |
| 校验和 / 清单 | `SHA256SUMS.csv`（46 行）、`MANIFEST.md` | 2 |

- 体积约 **3.54 MiB**（48 文件 / 3,716,162 B；其中 `logs/` + `tmp/` 35 文件 / 3,654,925 B，
  `input_identity.csv` + `verify/` 11 文件 / 40,284 B，清单文件 2 个）。
- 双向核对：清单→磁盘 **46/46**、磁盘→清单未登记 0、归档→源目录 **35/35** 逐位相同。
- **不重复归档权重与 `preds.npz`**：同一批预测已在 `halfyear_10fold_20261112/`。`input_identity.csv`
  逐折记录 `preds_sha256`/`preds_bytes`/`checkpoint_sha256` 及其归档路径，并与
  `halfyear_10fold_20261112/SHA256SUMS.csv` 与 `best_models.sha256` 交叉核对（5 项 × 10 折全部通过）。
- 七点产物与原 18 点产物的 `primary.target`（`threshold=600`）**逐 key 相等**（10/10，每折 36 个 key）；
  两份 `backtest.json` 的字节哈希不同（`grid.target` 由 18 行变 7 行），原 18 点产物与
  `logs/walkforward_v2_halfyear/summary.json` **未被覆盖或改写**。

### 9.2 判据 #3 的十折 ledger 产物（未归档）

`logs/walkforward_v2_halfyear_ledger/F1..F10/`，每折三件：

| 内容 | 文件 | 份数 | 说明 |
|---|---|---:|---|
| 逐笔事件流水 | `ledger.jsonl` | 10 | 1.26–6.14 MB/折；事件 478–833 条 |
| 回测报告 | `backtest.json` | 10 | `primary.target` 与主档逐 key 相等（10/10，每折 36 key） |
| #3 校验输出 | `ledger.jsonl.c3.json` | 10 | `c3_union_from_ledger` 的 JSON 报告 |

台账 `tmp/halfyear_ledger_run.tsv`（十折 `bt` 行全 `exit=0`，F1 11:13:09 → F10 12:05:32）。
**该目录尚未复制到 `D:\code\cnn_evidence\` 归档**；源产物在 `logs/` 下完整保留，
`ledger.jsonl` 由 `preds.npz` + 主档参数可重新生成。
