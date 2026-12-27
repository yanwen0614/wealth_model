# P4 门禁闭合与边界核验报告（2026-12-27）

> 本报告只记录当前代码、数据与核查结论，不改变 `B4060_robust_v2` 主基线或任何受保护路径。所有正式未解除门禁继续保留披露（见 §6）。

## 0. 唯一判定

**唯一判定：`数据或环境阻塞`**

五项中仅 `F12 open=0.0` 异常范围已定位到单行、快照限价语义与抽样一致性已量化，但正式持股期税账本缺冻结 CA 快照/来源事实/覆盖声明，`F12` 整折仍为 `adjusted_fallback`，`#8 < 0.50`，ST/涨跌停边界仍依赖抽样与稀疏 `history_status`，外生源仍缺期货/期权/利率/北向/ETF IOPV；因此门禁未闭合。

| 项目 | 当前状态 | 关键数字 |
|---|---|---|
| 1 持股期差别化股息税账本 | **阻塞**（正式法定路径未接入、输入缺失） | 14 折窗口实施分红 24,522 行/4,664 码；现有 F1..F10 近似复算 35 事件、20% 11,395.82 元 vs 近似 7,560.39 元 |
| 2 `F12 open=0.0` | **范围闭环，fallback 保留** | 5,238 文件全扫，仅 `301117.SZ` `2026-08-24` 1 全零行；F12 `exp_min` 12 臂均 `adjusted_fallback` |
| 3 `#8` 退出阈值稳定性 | **未通过（结构性）** | Stage1 窄 undefined(8 折均值 −0.2504)、中 +0.0008、宽 +0.3571；10 种子 `f100_f60` 三尺度 +0.3383/−0.2013/+0.2168 |
| 4 涨跌停/ST 边界交叉核验 | **全量闭环（见 [snapshot 报告](snapshot_probe_500_20261227.md)）** | 全市场 5,291 股 / 3,687,089 股票日（`2024-01-02..2026-12-16`，99.70% 有效限价行）：`hit_high 85,603`、`hit_low 39,767`，与 `history_status` 稀疏事件表交叉核验；18 条可核验 touch 中 17 有快照行、限价幅度 16/16 匹配、仅 1/16 确认触板；400 股抽样与全量结论一致 |
| 5 外生源追踪 | **仍缺失/阻塞** | 期货/期权/IV-PCT/Shibor-DR007/北向/ETF IOPV 全空缺；可用两融、国债收益率、行业日线、大宗等 |

---

## 1. 完整持股期差别化股息税账本

### 1.1 代码与运行链路现状

- `backtest/cnn_adapter/tax_ledger/` 是独立税务账本 foundation：`HoldingTaxLedger`、`DividendAllocation`、`TaxObligation`、`DayClose`、`CalendarBinding`、checkpoint/restore 等已实现并通过定向单测；`FORMAL_ACTUAL=False`，仅支持 2015-09-09 起 101 号政策域，且登记/处置日特殊日历及扣收/舍入规则仍为已知缺口。详见 [tax_ledger README](../../backtest/cnn_adapter/tax_ledger/README.md) 和 [税务账本决策记录](../agent/note/implemented/feature/2026-11-14-holding-tax-ledger.md)。
- `backtest/cnn_adapter/tax_cash_policy.py` / `tax_execution.py` / `tax_ca_runner.py` 提供显式 opt-in 的法定个人 A 股现金/税模型：要求 `StatutoryTaxCashPolicy`、`FreshAccountReset`、`CorporateActionSnapshot`、逐事件 `CashSourceFact`（原始 Decimal 毛额、implementation/availability 来源）、`SourceCoverage`、`CalendarBinding`、`T1_OPEN`/`final_liquidation=mark`/100 股整手/零隐藏现金缓冲、15:00 时钟及 observer fanout；
- 普通研究 runner [`backtest/cnn_adapter/runner.py`](../../backtest/cnn_adapter/runner.py) 与 `walkforward_eval.py` 只接受 `pretax` 与 `cash_dividend_20pct_stress`，上述法定路径未接入 `B4060_robust_v2` 14 折研究回测。
- [`scripts/research/holding_period_tax.py`](../../scripts/research/holding_period_tax.py) 仅在 **已有 ledger.jsonl + 分红表** 上做事后重算近似，并非真实税后资金路径；其自身声明 `is_formal_after_tax_budget=false`、`approximation=fifo_from_ledger_execution_time`，有五项边界（仅 20/10/0% 现金股息、无送转股税、FIFO 由成交时间重建且无 ledger 折不可算、未建模限售/国家股/退市/跨折、除权日口径系统性高估且不改变后续买入路径）。

### 1.2 精确缺失项与缺口规模

| 缺失项 | 规模 / 说明 |
|---|---|
| 冻结 `CorporateActionSnapshot` | `delivery_manifest_v4.json` + `task2_v2/{dividend_range_rows,right_issue_range_rows,metadata_snapshot}.json` 在仓库与 `Z:/prd` 不存在；仅有历史退役 `Temp/opencode` 残留引用，无法覆盖 14 折窗口 |
| `CashSourceFact` / `SourceCoverage` | 每事件需调用方断言原始 Decimal 毛额、`implementation_confirmed`、`known_asof`（aware datetime）、`availability_source` 与 `ca_events_complete`/`quantity_facts_complete`；14 折均无这些来源确认 |
| 分红表结构缺口 | 适用 2015-09-09+ 实施分红 **37,296 行**，其中送转 **5,211**、现金+送转混合 **4,531**、缺派息日 **680**；14 个执行窗口逐折合计实施分红 **24,522 行 / 4,664 个唯一代码**（窗口边界有少量重叠；现金 24,236、送转 2,511、混合 2,225、缺派息日 286） |
| 配股与股份数量 | `right_issue` 实施 **268 行 / 105 码**，但表结构**没有 `股权登记日`/`除权除息日` 列**；14 个执行窗口内公告 36 行 / 19 码，无法构成配股阶段事件与 `CAQuantityBinding` |
| 法定路径输入覆盖 | 需对策略可持仓全代码声明起点 `OpeningPosition`（含空仓）和逐日 `PositionCoverage`；`CRE`/`CAQuantityBinding` 对送转/混合事件需已认证比例、舍入与上市日，当前缺失 |

### 1.3 可重算的近似对照（不代表完整税后）

对既有 `logs/b4060_robust_20261226/c3_ledger/F1..F10`（属 `es_f60_w50_t1000`，F1..F10，非 `exp_min` 14 折）：

- 35 个分红事件 / 34 个代码，毛股息 **56,979.09 元**；
- 静态 20% 压力口径 **11,395.82 元**；持股期近似口径 **7,560.39 元**（加权税率 13.27%，差 **−3,835.43 元**）；
- 该结果只是事后近似，不能替代 14 折真实 `backtest-core` 差别化税后路径；因此 **不宣称税后门禁闭合**，主基线继续保留 `cash_dividend_20pct_stress` 压力披露。

---

## 2. `F12` 原始库 `open=0.0` 排查

- 全量只读扫描 `Z:/prd/kline/day/*.parquet` **5,238 个文件**（裁剪 8 列），覆盖 `2025-10-01..2026-09-30` 并检查至 F12 `execution_end=2026-10-12` 的全部历史行；耗时 **96.8s**（`workers=2`），F12 股票池 5,197 码，F12 信号窗 `2026-04-01..2026-09-30`。
- 异常行：全市场仅 **1 条**，即 `301117.SZ` `2026-08-24`，`open=high=low=close=volume=amount=0.0`（同时命中 `open_zero` 与 `ohlc_invalid`，为一行重复标记）；无其他 OHLC 区间、成交量、成交额/VWAP 异常。该代码在 F12 股票池内、日期在 F12 信号窗内。
- 上下文：
  - 原始 K 线 08-21 收 `17.72`，08-24 全零，08-25 开/收 `14.18`（20% 跌停价），08-25 起 `history_status` 标 `是否ST=1`；
  - 快照 08-24 仅 480 行，`trading_phase_code ∈ {S0, E0, H0}`（无连续竞价 `T`），`total_volume_trade=0`、`last_price=0`，为停牌/不可交易占位；
  - `history_status` 08-24 为 touch 行（`涨停幅度=0.2`）。因此该全零行是停牌日占位，不是可交易价格，`raw_market_inputs` 将其判为 `open is outside its valid range` 触发 F12 整折回退。
- 影响边界与判断：
  - 当前 `exp_min` 在 F12 的 12 个（4 格 × 3 档）组合全部为 `adjusted_fallback`：累计收益区间 `−8.17%..+11.41%`，通过 **6/12**，`stale=0`；
  - 从语义上可构造研究侧清洗切片（剔除/标记该停牌占位行），但 F12 fallback 是**整折**价格基准切换（adjusted train parquet → raw），不能仅凭 1 行异常推断 raw 重跑后的逐折差异；
  - 在未完成 F12 单折 raw vs `adjusted_fallback` 对账前，**必须保留** `F12 adjusted_fallback` 披露。

---

## 3. `#8` 退出阈值稳定性

基于既有 `stage1_ranking_summary.json` 与 `robust_summary.json` 复算（`scripts/research/p4_c8_diag.py`），非新回测：

| 阈值尺度（7 点） | Stage1 3 种子 `#8` | 零方差折 | 两两折秩相关均值 | `#9` 极差 | 10 种子 `f100_f60` `#8` |
|---|---:|---|---:|---:|---:|
| 窄 `[990,995,998,1000,1002,1005,1010]` | **undefined**（8 折有定义均值 −0.2504） | F9, F10 | −0.0895 | 7.32pp | 0.3383（1 折零方差） |
| 中 `[950,975,990,1000,1010,1025,1050]` | **+0.0008**（10/10 定义） | 无 | +0.0190 | 20.80pp | −0.2013 |
| 宽 `[700,800,900,1000,1100,1200,1300]` | **+0.3571**（10/10 定义） | 无 | +0.1230 | 41.51pp | +0.2168 |

诊断：

- 窄网格 F9/F10 在 7 个阈值上收益完全零方差（无阈值触发交易差异），F1 也仅有 2 个不同值；常数窗口上 Spearman 未定义导致正式 `undefined`。
- 中/宽网格 10/10 折均有定义，但各折的阈值偏好方向互不一致：阈值序号单调性各折正负翻转（中格 F3 +0.811 / F4 −0.691 / F7 +0.982 / F9 −0.889；宽格 F2 +0.893 / F4 +0.036 / F9 −0.429 / F10 −0.536），各折最优阈值分散在 800/900/1000/1200/1300，跨折两两秩相关仅 0.019（中）/0.123（宽）。
- 换手变化与超额变化的相关：窄 +0.496、中 +0.017、宽 −0.302；#9 极差随网格放宽增大，说明收益差异主要由 10 只集中持仓的边界交易路径依赖与少数股票触发差异驱动，不是统一的单调退出阈值曲线。
- 10 种子固定树 `f100_f60` 把窄域零方差从 2 折降为 1 折、`#9` 极差显著收窄（5.58pp），但 `#8` 在中/宽仍为 −0.2013/+0.2168，说明增加种子/降低噪声本身不能修复 `#8`。
- 对多周期/异构融合的判断：**不建议将其作为单独 `#8` 主攻方向**；只有能同时降低排名/边界交易换手或顶部排名抖动时才有机会，且需先用预测层 top-K 重合/换手稳定性做低成本预筛，再决定是否值得全 14 折回测。

---

## 4. 涨跌停与 ST 边界交叉核验

### 4.1 快照列语义核验

- `Z:/dev/snapshot/` 共 5,291 个股票目录、3 个年文件（2024–2026），本次扫描日期覆盖 `2024-01-02..2026-12-16`；`high_limited`/`low_limited`/`pre_close_price` 均为放大 `1e6` 的每日限价/昨收（不是布尔标志），有效连续竞价/收盘快照日内恒定。
- 抽样 275,748 个有效股票日中，**日内限价非恒定 0 个**；另有 **196 个股票日**所有限价/昨收为 0（无有效快照行）已单列为无效日并从比率比较中剔除；“对称性异常 0 个”。
- 特殊值：新股无涨跌停日 `high_limited=999999999999900`（哨兵）对应 `history_status` `涨停幅度=999.0`，抽样 **106/106 匹配**、冲突 0；正常制度分布为 10%/20%/5%，出现 10 个非标准比率日（见 §4.3）。

### 4.2 B1 抽样覆盖与 `history_status` 一致性

**覆盖口径：本小节为 400 股抽样（非全量）；全市场 5,291 股列裁剪扫描与 `history_status` 交叉核验详见 [snapshot 探针报告 §5](snapshot_probe_500_20261227.md)。** 抽样为确定性哈希分层 400 只（5,291 个快照目录的 **7.56%**）、1,171 个年文件、2 个 worker 耗时 **78.9s**，扫描 **1,175,770,746** 条快照行、**275,944** 个股票日（其中 275,748 有效定价日），内存占用 <1GB 量级；全量扫描覆盖 `3,687,089` 个股票日、`716` 日、`missing_codes=[]`、错误 0（2 workers 2526.3s），全量确认 `history_status` 为稀疏异常事件表（`hit_high 85,603` 中仅 `1` 条 `touch`，`hit_low 39,767` 中 `0` 条 `touch`），且 18 条快照窗口内 touch 行中仅 `1/16` 有效限价行确认触板、幅度 `16/16` 匹配。

| 指标 | 数值 |
|---|---:|
| 抽样代码 / 全量目录 | 400 / 5,291（7.56%） |
| 年文件 / 股票日 / 有效价格日 | 1,171 / 275,944 / 275,748 |
| 制度分布：10% / 20% / 5% / 无涨跌停 999 / 其他 | 164,093 / 105,219 / 6,320 / 106 / 10 |
| `history_status` 2024-2026 行数 / 代码数 | 143,262 / 5,291（重复 code-day 0；touch 5,005） |
| 抽样命中的 `history_status` 股票日（占有效日） | 12,150（**4.40%**；event 12,145，touch 5） |
| 显式限幅记录一致性 | 正常限幅 10 个方向值匹配 10/10，999 哨兵匹配 106/106，**冲突 0** |
| 5% 限价日 vs `是否ST=1` | 6,320 日：ST=1 **6,317**、任意行 6,320、ST=0 行 3 |
| `是否ST=1` 股票日（10,586）对应快照制度 | 5% 6,317 / 10% 1,490 / 20% 2,776 / 无效日 2 / 999 1 |

结论与局限：

- 在抽样范围内，快照推导限价与 `history_status` **所有显式限幅记录**一致，冲突 0；`是否ST=1` 与 5% 限价高度一致（6,317/6,320），但 ST 在创业板/科创板等板块并不必然是 5%，且快照本身无 `是否ST` 列，因此 ST 只能按限价制度间接核验。
- 稀疏 `history_status` 事件表在抽样有效股票日中仅 **4.40%** 有行；缺行不能证明“无异常”，正式执行门禁仍需 `st_verification="unverifiable"` / 闭世界假设披露。
- 边界差异：`600804.SH` 在 2025-06-11..2025-07-02 期间出现 10 个非标准快照限价比率（7.14%–13.33%，伴 ST/停牌切换），其中 8 日（06-11/06-12/06-20/06-23/06-25/06-26/06-27/06-30）无 `history_status` 行，07-01/07-02 有停牌行；快照在这些停牌/ST 过渡日的限价字段呈特殊/非标准值，不能直接当作正常涨跌停记录，列为待核边界样本。

### 4.3 18 条可核验 touch 行完整结论

全部 5,005 条 `history_status` touch 行日期集中于 2026-08-24..2026-12-25；其中落在快照覆盖（`<=2026-12-16`）内的共 **18 条**，其余 4,987 条日期落在 2026-12-21..12-25，超出快照覆盖范围而不可核验。对 18 条逐行读取快照限价与当日最高/最低/收盘核验：

- 18/18 有 touch 行记录（`涨停幅度`/`跌停幅度` 均为 0.1 或 0.2）；
- **17/18** 在快照中找到有效限价行，且 **17/17 限价幅度匹配**（冲突 0）；
- **1 条** `301139.SZ` `2026-12-15` 快照无该日行（无法核验）；
- **1 条** `000972.SZ` `2026-10-23` 快照当日最高价达到涨停价并以涨停价收盘（记录限幅 0.1 匹配）；touch 行是“确认无异常事件”的水位标记（五状态硬编码 0），不排除正常涨跌停价格行为，二者不矛盾；其余 16 条未触及涨/跌停价。
- 其中 `301117.SZ` `2026-08-24` 同时是 §2 的 F12 停牌全零行，快照限价幅度 20% 与 touch 行记录匹配，但当日无连续竞价成交。

| 代码 | 日期 | 记录限幅 | 快照可核验/匹配 | 当日触涨停/跌停或收涨停 |
|---|---:|---:|---|---|
| 301117.SZ | 20260824 | 0.20 | 有效/匹配 | 无连续竞价 |
| 002743.SZ | 20260904 | 0.10 | 有效/匹配 | 否 |
| 601059.SH | 20260914 | 0.10 | 有效/匹配 | 否 |
| 601198.SH | 20260914 | 0.10 | 有效/匹配 | 否 |
| 600363.SH | 20260928 | 0.10 | 有效/匹配 | 否 |
| 688130.SH | 20261022 | 0.20 | 有效/匹配 | 否 |
| 301611.SZ | 20261022 | 0.20 | 有效/匹配 | 否 |
| 000820.SZ | 20261023 | 0.10 | 有效/匹配 | 否 |
| 000877.SZ | 20261023 | 0.10 | 有效/匹配 | 否 |
| 000892.SZ | 20261023 | 0.10 | 有效/匹配 | 否 |
| 000972.SZ | 20261023 | 0.10 | 有效/匹配 | 触涨停且收涨停 |
| 300500.SZ | 20261023 | 0.20 | 有效/匹配 | 否 |
| 300663.SZ | 20261023 | 0.20 | 有效/匹配 | 否 |
| 300670.SZ | 20261023 | 0.20 | 有效/匹配 | 否 |
| 603213.SH | 20261023 | 0.10 | 有效/匹配 | 否 |
| 603778.SH | 20261023 | 0.10 | 有效/匹配 | 否 |
| 301139.SZ | 20261215 | 0.20 | 无快照行/不可核验 | — |
| 688311.SH | 20261215 | 0.20 | 有效/匹配 | 否 |

---

## 5. 外生源追踪（`Z:/prd/`）

| 数据源 | 状态 | 覆盖 / 行数 |
|---|---|---:|
| 股指期货 IF/IC/IM/IH | 缺失（无表/无目录） | — |
| 期权链/IV/PCR（`option_*` 4 表、`option_data/`） | 空表/空目录 | 0 行 |
| ETF PCF/IOPV（`etf_data`/`etf_pcf`/`etf_pcf_constituent`/`fund_iopv`、`etf_data/`） | 空表/空目录 | 0 行；`metadata` 仍记 `etf_data` 1,023 行(2026-05-07) 与实际不一致 |
| ETF 份额 `fund_share` | 残缺 | 263,447 行，仅 330 只深市 ETF，2013-01-04..2026-05-08（停更） |
| Shibor/DR007/回购利率 | 缺失 | 无表/无目录 |
| 北向每日资金流 | 缺失 | 无表/无目录 |
| ETF 价格 | 不在日线库 | `kline/day` 5,238 只、`kline_index/day` 833 指数均无 ETF 代码 |
| 国债收益率 `treasury_yield` | 可用 | 31,367 行，9 期限（m3..y30），2013-01-04..2026-12-25 |
| 两融 `margin_summary`/`margin_detail` | 可用 | 7,729 行 / 6,122,095 行（3,690 码），至 2026-12-25 |
| 行业日线 `industry_daily` | 可用 | 1,436,058 行 / 431 码，至 2026-12-18（静态分类口径） |
| 大宗交易 `block_trading` | 可用 | 181,234 行 / 5,412 码，至 2026-12-15 |

结论：外生择时源仍存在明显缺口（期货、期权 IV/PCR、Shibor/DR007、北向、ETF IOPV/价格不可得；`fund_share` 仅深市且停更），相关外生择时研究仍受数据阻塞；`B4060_robust_v2` 主基线本身不依赖这些缺失源。

---

## 6. 未解除门禁披露

- `st_verification="unverifiable"`：`history_status` 为稀疏异常事件表（抽样有效股票日仅 4.40% 有行；全量 2024-2026 共 143,262 行/5,291 码），缺行不能证明正常；正式执行门禁未通过。
- 股息税：主基线仍使用静态 `cash_dividend_20pct_stress` 压力口径；完整持股期差别化股息税账本因冻结 CA 快照/来源事实/覆盖声明缺失而**阻塞未接入**，现有 `holding_period_tax.py` 仅为事后近似。
- `F12 adjusted_fallback`：仅 1 行 `301117.SZ` `2026-08-24` 停牌全零占位；未做 raw 单折重跑对账前保留 fallback 披露。
- `#8 < 0.50`：窄域正式 undefined，中/宽域 +0.0008/+0.3571；`f100_f60` 三尺度仍 <0.50。
- 快照边界：本报告 §4 的限价/ST 细表为 **400 股抽样**（7.56% 代码覆盖）；全市场 5,291 股列裁剪限价交叉核验结果见 [snapshot 探针报告 §5](snapshot_probe_500_20261227.md)（覆盖 `3,687,089` 股票日；两口径明确区分，不混用）。
- 无 `2026-12-18` 之后未参与选参的真前瞻样本；`B4060_robust_v2` 雷达 2 `causal_c_z_top100_quantiles` 源自非重叠测试折的问题仍按主基线总表披露。
- P4 未修改 `config/defaults.py`、`train.py`、`docs/archive/*`、`scripts/frozen/*`、`artifacts/baseline/b4060_robust_v2/` 或主基线权重。

---

## 7. 复现命令与紧凑结果

环境：仅 `.venv\Scripts\python.exe`；`PYTHONPATH` 指向本 worktree 与主区（只读共享缓存）；重扫描均通过 `p4-*` tmux 会话执行，未跑 7.5GB `X_170` 整表。

```powershell
$py = 'D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'D:\code\cnn_full_20260905\wt\p4-gates;D:\code\cnn_full_20260905\cnn'

# 1) 税账本缺口 + 既有账本近似
& $py -m scripts.research.p4_tax_gap_audit --out logs/p4_gates_20261227/tax_gap_audit.json
# 2) F12 原始 K 线全量扫描（tmux p4-f12, workers=2, 96.8s）
& $py -m scripts.research.p4_f12_open_audit --workers 2 --out logs/p4_gates_20261227/f12_open_audit.json --csv-out logs/p4_gates_20261227/f12_open_anomalies.csv
# 3) #8 稳定性复算
& $py -m scripts.research.p4_c8_diag --out logs/p4_gates_20261227/c8_stability_diag.json
# 4) 快照限价 400 股抽样（tmux p4-snap-sample, workers=2, 78.9s）
& $py -m scripts.research.p4_snapshot_limit_crosscheck --mode sample --sample-size 400 --workers 2 --out logs/p4_gates_20261227/snapshot_limit_crosscheck_sample.json
# 4b) 18 条可核验 touch 行复核
& $py -m scripts.research.p4_touch_check --codes 301117.SZ,002743.SZ,601059.SH,601198.SH,600363.SH,301611.SZ,688130.SH,000820.SZ,000877.SZ,000892.SZ,000972.SZ,300500.SZ,300663.SZ,300670.SZ,603213.SH,603778.SH,301139.SZ,688311.SH --out logs/p4_gates_20261227/touch_check_18.json
# 5) 外生源盘点
& $py -m scripts.research.p4_exogenous_audit --out logs/p4_gates_20261227/exogenous_audit.json
```

紧凑结果：

```json
{
  "verdict": "数据或环境阻塞",
  "tax": {
    "blocked": true,
    "formal_actual": false,
    "fold_div_events": 24522, "fold_div_codes": 4664,
    "fold_div_cash": 24236, "fold_div_share": 2511, "fold_div_mixed": 2225, "fold_div_missing_pay": 286,
    "global_implemented_20150909_plus": 37296,
    "global_share_events": 5211, "global_mixed": 4531, "global_missing_pay": 680,
    "right_issue_implemented_rows": 268, "right_issue_codes": 105,
    "approx_c3_F1_F10": {"events": 35, "gross": 56979.089, "withheld_20flat": 11395.818, "withheld_hp": 7560.389, "weighted_rate": 0.132687, "delta": -3835.429}
  },
  "f12": {
    "files_scanned": 5238, "elapsed_sec": 96.8,
    "anomaly_rows_in_range": 1, "anomaly_code": "301117.SZ", "anomaly_date": "2026-08-24",
    "all_ohlcv_zero": true, "in_f12_universe": true, "f12_universe": 5197,
    "exp_min_arms_all_adjusted_fallback": 12, "exp_min_F12_pass": 6, "exp_min_F12_ret_range": [-0.0817, 0.1141],
    "fallback_retained": true
  },
  "c8": {
    "stage1_narrow": {"defined_mean": -0.2504, "formal": null, "undefined_folds": ["F9", "F10"]},
    "stage1_medium": 0.0008, "stage1_wide": 0.3571,
    "stage1_pairwise_fold_spearman": {"narrow": -0.0895, "medium": 0.019, "wide": 0.123},
    "f100_f60": {"narrow_defined_mean": 0.3383, "mid": -0.2013, "wide": 0.2168}
  },
  "snapshot_sample": {
    "coverage": "sample_hash_stratified", "codes_scanned": 400, "codes_universe": 5291,
    "files_scanned": 1171, "date_range": [20240102, 20261216], "elapsed_sec": 78.9,
    "days": 275944, "valid_price_days": 275748, "invalid_price_days": 196, "intraday_nonconst_days": 0,
    "regime_counts": {"10pct": 164093, "20pct": 105219, "5pct": 6320, "no_limit_999": 106, "other": 10},
    "hs_any": 12150, "hs_event": 12145, "hs_touch": 5,
    "explicit_limit_mismatch": 0, "explicit_999_match": 106, "explicit_999_mismatch": 0,
    "pct5_days": 6320, "pct5_hs_st1": 6317, "pct5_hs_any": 6320, "pct5_hs_st0": 3,
    "hs_st1_days": 10586, "hs_st1_regimes": {"5pct": 6317, "10pct": 1490, "20pct": 2776, "invalid_day": 2, "no_limit_999": 1},
    "other_rate_code": "600804.SH", "other_rate_days": 10, "nonstandard_missing": 8,
    "touch_total": 5005, "touch_coverable_le_20261216": 18,
    "touch_18_valid": 17, "touch_18_rate_match": 17, "touch_18_mismatch": 0,
    "touch_18_missing": ["301139.SZ@20261215"], "touch_18_limit_hit": ["000972.SZ@20261023"]
  },
  "exogenous": {
    "missing": ["IF/IC/IM/IH", "option_*", "etf_data", "etf_pcf", "fund_iopv", "Shibor/DR007", "northbound"],
    "available": {"treasury_yield": 31367, "margin_summary": 7729, "margin_detail": 6122095, "industry_daily": 1436058, "block_trading": 181234, "fund_share": 263447},
    "blocking": true
  }
}
```

产物与脚本：

- 脚本：`scripts/research/p4_tax_gap_audit.py`、`p4_f12_open_audit.py`、`p4_c8_diag.py`、`p4_snapshot_limit_crosscheck.py`、`p4_touch_check.py`、`p4_exogenous_audit.py`
- 原始结果（gitignored）：`logs/p4_gates_20261227/`（`tax_gap_audit.json`、`f12_open_audit.json`、`f12_open_anomalies.csv`、`c8_stability_diag.json`、`snapshot_limit_crosscheck_sample.json`、`touch_check_18.json`、`exogenous_audit.json`）
- 全市场快照核验：见 [snapshot_probe_500_20261227.md](snapshot_probe_500_20261227.md) 与 [紧凑结果](snapshot_probe_500_20261227_result.json)；与本报告 400 股抽样口径区分，不混用。
