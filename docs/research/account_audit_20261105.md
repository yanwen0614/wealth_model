# C 工作包：真实账户验收（2026-11-05）

> 审计结论来自只读复现，脚本与原始产物在 `tmp/c/`，机读结论在
> `tmp/c/account_reconciliation.json`。随后的口径纠偏落在
> `backtest/cnn_adapter/account_semantics.py`（收益分项）、`runner.py`（`end_state` /
> `account_semantics` 接线）与 `scripts/research/walkforward_actions.py`（公司行动隔离与
> 税务声明）；`data/`、`training/`、`config/` 未被触碰。

## 0. 结论先行

| # | 核验项 | 结论 | 关键数字 |
|---|---|---|---|
| 1 | 现金闭合 | **通过** | 8 折逐日最大绝对差 `2.9e-10` 元，超容差天数 0 |
| 2 | 股数闭合 + 整手 | **通过（引擎口径）** | 快照股数不符天数 0；买入 100 整数倍违规 0；清仓零股例外成立 |
| 3 | 权益闭合 | **通过** | `NAV = cash + 应收 + Σ(股数×mark) + 未上市权益`，最大误差 `4.7e-10` 元 |
| 4 | 费用闭合 | **失败** | 引擎内部自洽；但费率**未按执行日解析**，F1–F4 每笔成交都错，最大少计 0.356pp |
| 5 | 停牌/涨跌停估值 | **失败** | 停牌沿用 last mark 正确；但涨停判定用后复权价 → F5/F3 各有 1 笔 ST 涨停买入被放行；ST 名单默认空 |
| 6 | 期末余仓 | **口径已澄清** | 余仓没有被当现金，NAV 估值正确；F1/F2/F4 的 10.9/12.1/12.1pp 是**账面 NAV 与纯现金口径的差额**（非虚增收益）。跨折独立回测不携带余仓，连续账户实测全期 **+119.64%/年化 +21.96%**（另见 §2.6） |

**总判定：记账闭合成立；账面 NAV 收益口径正确，纯现金口径只作差额对照。** 余仓与陈旧估值必须分项披露；跨折独立回测的净值连乘不能当作连续账户全期收益（见 §2.6）。

## 1. 夹具声明（必读）

| 项 | 内容 |
|---|---|
| 预测缓存 | `logs/walkforward/F1..F8/preds.npz`（**旧 F60 轮**，含财务前视偏差） |
| 引擎实际用的价格 | `Z:/dev/train_data_t1/train_data_v1_F60-...a47e233c2120.parquet`（**后复权**） |
| 本审计用的原始价 | `Z:/dev/kline/day/{code}.parquet`（未复权；只被 `tmp/c/` 脚本消费） |
| 状态源 | `Z:/dev/quant_data_dev.db` `history_status` / `dividend` |

**所有收益数字仅用于机制验证，不得作为策略收益验收依据。** F60 轮数据本身已因财务前视被弃用；本文引用其 NAV 只为证明账户记账是否闭合，不评价策略。

另需注意 `history_status` 不是逐日全市场表：F5 窗口 107 个交易日 × 4,993 只 = 534,251 个 code-day，表内仅 9,091 行（1.7%）；单日横截面只有 118–130 行，且 90% 以上被标 `是否ST=1`。它更像 ST/停牌/触板事件子集，不是完整状态面板。这决定了「unknown 显式传递」在本项目目前**不可实现**。

## 2. 逐项验证方法与实测

### 2.1 现金闭合 — 通过

方法：从 `initial_capital` 出发，按 `execution_time` 日期顺序重放全部 `filled/forced_exit` 事件：

```
cash += 卖出 amount − (commission + stamp_tax + transfer_fee)
cash -= 买入 amount + (commission + stamp_tax + transfer_fee)
```

逐日与 `AccountSnapshot.cash` 对比。容差取 `max(0.01 元, 1e-9×NAV)`（计划 §4.2 要求）。

| 折 | 最大绝对差(元) | 超容差天数 |
|---|---|---|
| F1 | 2.04e-10 | 0 |
| F2 | 5.82e-11 | 0 |
| F3 | 5.82e-11 | 0 |
| F4 | 1.46e-10 | 0 |
| F5 | 2.91e-11 | 0 |
| F6 | 1.46e-11 | 0 |
| F7 | 2.33e-10 | 0 |
| F8 | 7.28e-11 | 0 |

残差全部来自 double 加法顺序，无系统性缺口。产物：`tmp/c/cash_daily_F*.jsonl`。

### 2.2 股数闭合 + 整手 — 通过（附价格基准警告）

方法：同一重放维护 `shares[code]`，逐日与快照 `positions[code].shares` 比对；买入检查 `shares % 100 == 0`；清仓检查零股例外。

- 8 折快照股数不符天数 **0**。
- 8 折买入整手违规（引擎股数）**0**。
- 零股清仓：`QuantityRule.validate(SELL, 137, available=137)` 通过，`available=500` 时正确拒绝（`tmp/c/fixtures_result.json` → `2b_odd_lot_close`）。
- 最低佣金：请求 250 股、价 10.01 → 成交 200 股，佣金 5.00（`2_lot_min_commission`）。

**但整手作用在后复权价上**：把引擎股数换算回真实股数（× 当日复权因子）后，F1 121 笔中 93 笔不是 100 的整数倍，F4 179 笔中 173 笔，且 F1/F2/F4/F5 全部成交都出现小数股（F5 50/50）。真实账户无法下这样的单。见缺陷 D1。

### 2.3 权益闭合 — 通过

方法：`NAV ?= cash + receivables_value + Σ(shares×resolved_mark) + Σ(unlisted market_value)`，容差同上；另外逐仓核对 `shares×price == market_value`。

| 折 | 最大 NAV 恒等误差(元) | 超容差天数 | 最大仓位市值误差 |
|---|---|---|---|
| F1–F8 | ≤ 4.66e-10 | 0 | **0.0** |

`execution_audit._snapshot_mark`（`backtest/cnn_adapter/execution_audit.py:129-176`）做同一恒等式断言，实测不触发。

### 2.4 费用闭合 — 失败（费率未按执行日解析）

两层要分开：

**(a) 引擎内部自洽 — 通过。** 对每笔成交用同一天同方向的 `CostConfig` 调 `calculate_historical_costs` 复算，F5–F8 全 0 差异。

**(b) 费率日期 — 失败。** `scripts/research/neighborhood_validation.py:36-37` 把 `stamp_tax_rate=0.0005`、`transfer_fee_rate=0.00001` 硬编码进 `FEES`，`runner.py:247-259` 只接受静态覆盖，**从不传 `cost_config_resolver`**。于是 2023-08-28 前印花税应为 0.001、2022-04-29 前过户费应为 0.00002 的历史区间全部按最新值计。

| 折 | 错价成交笔数 | 少计费用(元) | 占初始资金 |
|---|---|---|---|
| F1 | 121 / 121 | 2,946.03 | **0.295pp** |
| F2 | 42 / 63 | 1,651.76 | 0.165pp |
| F3 | 37 / 74 | 2,190.56 | 0.219pp |
| F4 | 70 / 179 | 3,563.93 | **0.356pp** |
| F5 | 0 / 50 | 0 | 0（窗口全在 2023-08-28 后） |

反事实（保持成交路径不变、只换费率）：F1 NAV 847,325.27 → 844,379.24（**−2,946**）；但启用 resolver 重跑整条策略后 F1 NAV 变为 850,052.44（**+2,727**）——因为费用变高会减少买入预算，路径随之改变。所以该缺陷**不是单向高估收益**，必须显式报告而不是简单扣减。

### 2.5 停牌 / 涨跌停 — 失败

**(a) 停牌估值 — 正确。** 合成夹具（`5a_suspension_valuation`）：停牌日无 bar，快照 `price=10.0`、`market_value=1000`、`NAV = cash + 1000`，未出现 0/NaN。

**(b) 无 close 且无 last mark — 不安全。** 夹具 `5b_no_mark_dropped`：持仓 100 股仍在 `positions`，但 `price=None`、`market_value=None`、NAV 少算 1000 元，仅追加 warning。对应 `backtest_core/engine/account_runner.py:564-571` 的 `continue`。

**(c) 真实陈旧 mark。** F2 的 `600146.SH` 在 2022-06-23 之后 train parquet 全是 `is_trading=False`（原始价文件止于 2022-06-23），引擎用 2022-06-23 收盘 0.2904 连续 **59 个交易日**计价，期末 121,271.04 元（10.73% NAV）挂在账上。`history_status` 显示 2022-06-24 起 `是否停牌=1`（共 4 天记录后整个退市）。

**(d) 涨停不能买 / 跌停不能卖 — 合成夹具正确，真实数据被绕过。**
- 夹具：涨停买入 → `skipped/limit_up`；跌停卖出 → `locked/limit_down`（`fixtures_result.json::5c`、`limit_down_result.json`）。
- 真实链路：`_derive_limits`（`backtest/cnn_adapter/market.py:318-345`）把**后复权**前收与开盘价代入按 0.01 元量化的原始价网格。F5 窗口 528,454 个 code-day 中 **357 个方向判定不一致（0.068%）**，其中 **356 个是「原始价已封板但引擎放行」**。
- 实证违法成交：`600589.SH @ 2023-10-10` 买入 4,300 股（原始 open 5.41 / 前收 5.15 = +5.05%，ST 5% 涨停）被放行；F3 同类 1 笔 `600666.SH @ 2023-02-28`。F1/F4 无此类。

**(e) ST 名单默认空。** `market.py:237-238` 的 `st_codes=None → frozenset()`，`runner.py:244` 直通该默认，历史 ST 全部按 10%/20%/30% 带判定。F3/F4/F5 有 **20.2% / 20.97% / 28.45%** 成交额发生在 ST 股上。注入窗口内真实 ST 名单后：F5 NAV 1,014,854.08 → 1,011,086.51（**−3,767.56 元 / −0.38pp**，多 1 笔 `limit_up` 拒单）；F1 无 ST 成交，delta = 0。

### 2.6 期末余仓 — 记账正确，收益口径为账面 NAV（余仓不是虚增）

**记账层正确**：余仓留在 `positions`，NAV 用 mark 计值，`cash` 单独披露，`cash ≠ nav`。夹具 `6d_force_locked_residual` 证明 force + 锁定仓时 `nav=99,990 / cash=89,990`，余仓 10,000 元明确计在市值里，没有变成现金。

**收益口径也正确**：`total_return` 用含持仓的 NAV 计算，是标准**账面总收益**口径。NAV 与现金的差额**不是虚增收益**，把未出售股票全部当作零也不是正确估值。真正需要警惕的是两件事，都与「NAV 本身是否算错」无关：

1. 把账面 NAV 解释成「已全部兑现」；
2. 在跨折重置时把余仓当成下一折的现金。

| 折 | 余仓 | 余仓市值 | 占 NAV | 账面 NAV 收益 | 纯现金口径收益 | 账面 − 纯现金 |
|---|---|---|---|---|---|---|
| F1 | 688408.SH 1,200 股 | 108,733.75 | 12.83% | −15.27% | −26.14% | **+10.87pp** |
| F2 | 600146.SH 417,600 股 | 121,271.04 | 10.73% | +13.03% | +0.91% | **+12.13pp** |
| F4 | 600365.SH 11,600 股 | 121,051.19 | 11.41% | +6.06% | −6.04% | **+12.11pp** |
| F3/F5/F6/F7/F8 | 无 | 0 | — | — | — | 0 |

「纯现金口径」只用来量化余仓对收益的贡献，**不是**统一修复口径；正确做法是保留 NAV，并把余仓、现金、已实现损益、陈旧估值、退市/停牌资产分别报告（见 §3 的 `account_semantics`）。

余仓成因：F1/F4 是**尾日（E 日）信号买入 → 当天开盘成交 → T+1 锁定 → force 卖不出**（`account_runner.py:1796-1804` + `1323`）；F2 是**退市停牌**。

**force ≠ 清仓证明**：
- 夹具 `terminal_all_limit_down`：buffer 3 天全跌停，`audit_execution` 报 `cleared=False`，余仓按最后 mark 计入 buffer 收益（账面 −1.00%，现金只卖了 0）。
- force 用 **T+1 open** 而非 close，尾日 open→close 的波动被吃掉：F5 force − mark = **+12,518 元**，F1 **+4,656 元**（方向随当日走势）。

**跨折重置（已修）**：以前 `walkforward_period` 把各折 `total_return` 连乘，等价于把余仓按市值零成本折成下一折现金。现在：
- 逐折独立回测仍保留，但输出显式标注 `strategy_basis="fold_nav_compounded_residual_valued_at_mark"`，不称可部署全期收益；
- 新增 `scripts/research/walkforward_continuous.py`：**一次引擎调用**跑完整段，折边界只切换 `preds.npz` 日期来源，账户状态（现金/持仓/冻结/成本）全程连续，折间不重新注资、不把余仓当现金；
- 每次回测的 `CnnBacktestOutcome` 新增 `end_state`（余仓按代码保留，`carry_policy="carried_positions_not_converted_to_cash"`）与 `account_semantics`。

**连续账户实测（F1–F8 全量，原始价链路，锚点 2021-09-30 / 首个信号日 2021-10-08 ~ 2025-09-15）**：单次引擎调用、960 个快照，
`nav_total_return` **+119.64%**、年化 **+21.96%**（959 期）；结算缓冲期（E 日之后只卖不买）
单独计 **−0.0149%**，不与主段混算。折间持仓连续（`carried_in_positions` 非空 7 段、
`residual_carried_into_next_fold_as_cash=false`），实测逐折 NAV 收益：

| 折 | 区间 | 段内 NAV 收益 | 携带进入持仓 | 段末余仓 |
|---|---|---|---|---|
| F1 | 2021-10-08 ~ 2022-03-31 | −20.83% | 0 | 7 |
| F2 | 2022-04-01 ~ 2022-09-30 | +11.42% | 7 | 10 |
| F3 | 2022-10-10 ~ 2023-03-31 | +13.53% | 10 | 9 |
| F4 | 2023-04-03 ~ 2023-09-28 | +8.73% | 9 | 8 |
| F5 | 2023-10-09 ~ 2024-03-29 | −11.47% | 8 | 10 |
| F6 | 2024-04-01 ~ 2024-09-30 | +22.15% | 10 | 9 |
| F7 | 2024-10-08 ~ 2025-03-31 | +35.94% | 9 | 10 |
| F8 | 2025-04-01 ~ 2025-09-15 | +37.20% | 10 | 10 |

段内收益不能直接与逐折独立回测的 `total_return` 相比：独立回测每折从 `initial_capital` 重开，
连续账户每折起点是上一折末 NAV（含当时持仓）。该口径是唯一可用于全期比较的策略侧数字。

**基准口径提醒**：策略侧账户从锚点日 2021-09-30（只有初始资金、无信号）计 959 期，
与 `benchmark_strategy_span`（2021-09-30 ~ 2025-09-15，959 期）**同日对齐**：沪深 300
累计 **−6.85%** / 年化 **−1.77%**，策略年化 +21.96% ⇒ 同期超额 **+23.73pp**。
`benchmark_declared_span`（到 2025-09-30，969 期，−5.87%）只作声明窗参考，
不能与策略侧直接相减。

## 3. 缺陷清单

| ID | 严重度 | 位置 | 影响 |
|---|---|---|---|
| **D1** 全链路后复权价 | high | `backtest/cnn_adapter/market.py:228-345`、`runner.py:244` | 成交价/市值/整手/限价网格都不是真实价。F5 复权因子中位 1.98、最大 14.98、52% 成交 >1.5×；真实价重建 F5 收益差 −2.44pp |
| **D2** 费率未按日解析 | high | `scripts/research/neighborhood_validation.py:36-37` → `runner.py:247-259` | F1–F4 少计 0.165–0.356pp；`resolve_historical_costs` 已存在但无人调用 |
| **D3** 跨折独立回测不携带余仓 | medium | `walkforward_period.py`（净值连乘）、`walkforward_continuous.py`（连续账户） | 逐折 `total_return` 连乘等价于余仓按市值零成本折现：F1/F2/F4 账面−纯现金差 10.87/12.13/12.11pp。已标注口径并提供连续账户 |
| **D4** 陈旧 mark / 静默剔除 | medium | `account_runner.py:555-576` | 停牌股无限期沿用最后价（F2 59 天）；无 mark 时持仓从 NAV 消失仅留 warning。`account_semantics` 现按持仓列出 `stale_marks` / `delisted_or_suspended` / `missing_marks` |
| **D5** 限价带基准错配 | medium | `market.py:318-345` | F5 356 个 code-day 本应封板却放行；2 笔 ST 涨停买入错放行 |
| **D6** ST 名单默认空 | medium | `market.py:237-238`、`runner.py:244` | 20–28% 成交额按错误带宽判定；F5 修正后 −0.38pp |
| **D7** 分红/送转权益与税务口径 | medium | `scripts/research/walkforward_actions.py` | 表内比例与复权跳变冲突时**只隔离不反推**（旧实现会生成权益）；比例量化误差 0.005/股 ⇒ 100 股最多 **0.5 股**；现金分红**税前**入账，未实现差别化个税，`raw + 历史费用 ≠ 完整税后` |
| **D8** TerminalPlan 清仓依赖 3 天 buffer | low | `execution_audit.py:65-95` | 全跌停时 `cleared=False`，fail-closed 但不可作清仓证明 |

最小复现：`tmp/c/repro_fixtures.py`（停牌估值、无 mark 剔除、涨跌停、整手、跨费率日、尾日 force）、`tmp/c/repro_terminal.py`（TerminalPlan 余仓）、`tmp/c/terminal_limits_lots.py`（全跌停清不掉 + 真实整手）、`tmp/c/repro_raw_price_account.py`（原始价重建）。

## 4. 门禁判定

**是否改变训练输入：否。**

D1–D8 全部位于回测/撮合/估值层（`backtest/cnn_adapter` + installed `backtest_core` 的账户与可交易性策略）。训练输入由 `data/reader.py` + `data/scaler.py` + 后复权 parquet 决定；本次未触碰 `data/`、`training/`、`config/`，回测层改动无法反向影响特征或标签。

但需登记一个事实：**模型在同一后复权序列上训练**，因此「特征口径」与「执行口径」同源。修 D1（切原始价）会改变回测收入，不会改变训练输入。

**是否阻塞 D/E：是。**

- **D** 的完成门槛要求「逐折与连续账户均可复算」。当前 (a) 逐折净值连乘不携带余仓（D3），(b) F1–F4 费率少计 0.165–0.356pp（D2），(c) 成交价与股数不可执行（D1）。三者叠加使 D 的基线与真实账户不可比。
- **E** 依赖 D 的基线做四组配对比较，故一并阻塞。

**最小解除条件**：
1. 执行层切原始价 OHLC（含 100 股整数倍、原始价限价网格、原始价整手）；
2. 费用按执行日解析（把 `resolve_historical_costs` 接进 `cost_config_resolver`）；
3. 主比较改用连续账户（`walkforward_continuous.py`：余仓不折现、折间不重新注资），每折同时输出账面 NAV / 纯现金 / 已实现 / 未实现 / 陈旧估值 / 退市停牌分项。

**降级选项**：若只为 D 产「机制基线」，可在现有口径下运行，但每折必须同时输出 `account_semantics.cash_only_total_return`、`residual_positions`、`stale_marks`、`delisted_or_suspended`；不得据逐折连乘的 `total_return` 与沪深 300 比较，也不得称其为可部署全期收益。

## 5. 遗留问题

1. `history_status` 覆盖仅 1.7%，无法支撑「unknown 显式传给 core」（计划 §4.2 第 3 条）。需要完整逐日全市场状态表，或明确接受「已知子集 + 其余按板块默认带」的降级。
2. `execution_audit.audit_execution` 在真实折上从未被调用（`grep` 无生产调用方），只有单测。它的严格断言（同日 close 必须存在、NAV 恒等）在 F2 的退市股上会直接抛 `missing or invalid same-day close`，说明该审计目前**跑不通真实数据**。
3. `dividend` 表「每股派息税后」字段大量为空，无法直接做税后现金分红；现金分红目前按**税前**入账，股息红利差别化个税（持股 >1 年免税、1 月–1 年 10%、<1 月 20%）未实现，因此 `raw + 历史交易费用 ≠ 完整税后`。输出以 `dividend_tax_status="pretax"` / `tax_completeness="raw_plus_historical_fees_is_not_complete_after_tax"` 显式标注。
4. `walkforward_actions` 的表内比例与复权跳变冲突事件现在**隔离**（`isolated_events`）而非反推；隔离行不产生现金或股份权益。F1–F8 全量实测隔离 **58 条**（`重整管理人` 25 / `普通股股东` 33），F5 单折 5 条。其中 49 条含送转比例、29 条含现金分红、20 条二者兼有；`普通股股东` 里 9 条是纯现金行，复权跳变明显大于现金分红应有幅度（如 `002352.SZ` 2024-11-07：表内 0.4 元 / 前收 45.65 ⇒ 应跳 1.0088，实测 1.0314），说明源数据本身还有未解释的权益变动，隔离是保守选择。隔离行需人工复核受益范围后才能入账，不得自动改写成因子反推值。
5. 原始价 `Z:/dev/kline/day` 与 train parquet 的股票池不完全重合；`raw_vs_adj_F5.json` 的 raw 重跑出现 4 次 missing bar、18 次 limit_unknown，需在切原始价前先做池对齐。
6. `tmp/c/basis_F5.json` 中 `max_abs_daily_gap=626,156` 是把「后复权股数 × 原始价」混算的产物，**不是**有效重建口径；有效对照应看 `raw_vs_adj_F5.json`（端到端重跑，gap −2.44pp）。
7. 送转比例量化到 0.01 的误差是 0.005/股，即 **100 股最多 0.5 股**（旧注释误写 0.005 股）。另外 float64 下 `0.17 × 300 = 51.00000000000001`，core 在红股上市日要求 `shares × shares_per_share` **精确为整数**（`is_integer()`），否则抛 `noninteger_or_unrepresentable_share_quantity`。F1–F8 全量 1,625 个送转事件中有 **28 个**量化比例在 100 股整数倍扫描下不精确（如 `0.35 × 700`、`0.7 × 700`、`0.69 × 300`），首个失败手数由 `ratio_float_exactness` 逐事件登记。本次全量回测未触发该抛错（实际登记股数未落在失败手数上），但属于**潜在**中断风险：入账前应按登记持仓重算合法股数 `floor(登记持仓 × 表内比例)`，而不是依赖浮点乘积。该修复需改 core，未在本次范围内。

## 6. 产物

```
tmp/c/account_reconciliation.json      六项判定 + 缺陷 + 门禁（机读主产物）
tmp/c/reconcile_F1..F8.json            逐折六项对账原始数字
tmp/c/cash_daily_F1.jsonl, F5.jsonl    逐日现金重放
tmp/c/fold_residual_summary.json       8 折余仓/纯现金收益/最后一日事件
tmp/c/fees_st_F1..F5.json              静态 vs 历史费率 + ST 成交占比
tmp/c/st_corrected_F1/F5.json          ST 注入重跑
tmp/c/st_mainboard_F2..F5.json         主板 ST 5% 带违规
tmp/c/illegal_fills_F1/F4/F5.json      raw 网格下的违法成交
tmp/c/limit_basis_F5.json              528,454 code-day 方向判定差异
tmp/c/stale_mark_F1/F2/F4.json         陈旧 mark 实例
tmp/c/dividend_tax_gap.json            8 折红利税缺口
tmp/c/terminal_result.json             TerminalPlan 余仓三类夹具
tmp/c/terminal_limits_lots.json        全跌停清不掉 + 真实整手违规
tmp/c/terminal_div_exdate.json         force/mark 差、除权日限价扭曲
tmp/c/raw_vs_adj_F5.json               原始价端到端重建 vs 后复权引擎
tmp/c/fixtures_result.json             六项最小夹具
tmp/c/*.py                             全部复现脚本（只读）
```
