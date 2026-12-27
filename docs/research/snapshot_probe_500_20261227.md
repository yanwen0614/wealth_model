# `Z:\dev\snapshot` 五档盘口日频聚合探针与涨跌停交叉核验报告（2026-12-27）

> **证据边界。** 本报告包含两部分独立工作：  
> (1) **400 股分层样本**的五档盘口日频聚合与增量 IC 快筛探针，特征检验范围严格限定在 **F8–OOD_1M（2024-04-01..2026-12-18）**，未扩展全市场 `~400GB` 快照，也未训练/回测新模型；  
> (2) **全市场 5,291 股**快照限制价字段 (`high_limited/low_limited`) 列裁剪扫描与 `history_status` 交叉核验（独立于探针通过与否）。  
> 配套紧凑结果：[snapshot_probe_500_20261227_result.json](snapshot_probe_500_20261227_result.json)；主基线见 [b4060_robust_v2_baseline_20261227.md](b4060_robust_v2_baseline_20261227.md)，验收标准见 [acceptance-b4060-robust-v2-parallel-20261227.md](../agent/acceptance-b4060-robust-v2-parallel-20261227.md)。

## 0. 唯一判定

**判定：`证伪放弃`（微结构特征增强 `hy_fix60` 方向；P4 涨跌停交叉核验独立保留）**

3 行根因：
1. 预注册快筛门仅在 **close-to-close** (`H1_cc–H10_cc`) 通过；原过门特征 `close_auction_obi` / `auction_ret` / `obi_l5_last` 在可执行 **open-to-open / open-to-close** 口径均未通过门。
2. `close_auction_obi` 信号集中于 t 收盘到 t+1 收盘的 **隔夜跳空段**：`H1_cc` partial IC `0.02854 (t=11.02)`，而可执行 `H1_oo` 仅 `0.00666 (t=2.65)`、`H10_oo 0.00039 (t=0.17)`、`H5_oo` P1 为负；可执行口径失效。
3. 全 34 特征 × 10 可执行周期仅 `1/340` 边界命中（`auction_vol_share` `H1_oc`: full `0.01030 (t=2.97)`，raw IC `0.00302 (t=0.87)`，P3 `n=20, t=0.60`），多重检验下不足以晋级；不启动全市场 `~400GB` 微结构批处理。

---

## 1. 样本、冻结范围与快照口径

- **样本范围**：从 `tmp/new_data_20261226/panel_cache`（5,215 股，`2015-07-01..2026-12-18`）与 `Z:\dev\snapshot` 快照目录的交集 `5,206` 只中抽取 **400 只**（SH `172`、SZ `228`）。
- **分层规则**：按 `F8–OOD_1M` 期间 `log_mktcap` 与 `log_amt_20d` 中位数做市值三分位 × 流动性三分位，9 层各 `44–45` 只，固定 `seed=20261227`（脚本：`scripts/research/snapshot_probe_sample.py`）。样本清单与分层边界见 `logs/snapshot_probe_20261227/sample_codes.csv`、`sample_meta.json`。
- **快照物理口径**（实测校验）：
  - 价格整数单位为 `×1e-6` 元（例如 `pre_close=9390000 → 9.39` 元）；`total_value_trade × 1e-5 → 元`，`total_volume_trade / 100 → 股`。
  - 深市 phase：`S0/O0/B0/T0/C0/E0`；沪市 phase：`S 10/C111/T111/U111/E110`。沪市无 `B0`，集合竞价 matched 价/量出现在 `T111` `09:25:03` 首行；`T111` 含 `09:25` 盘前与午休行，聚合时统一限定连续交易时段 `09:30–11:30` 与 `13:00–14:57`。
  - 集合竞价：深市 `B0` `09:25:00` 首行，沪市 `T111` `09:25:03` 首行；尾盘：连续快照 `>=14:50` + 收盘集合竞价 `C0/U111`；最终收盘/高/低取 `E0/E110` 末行。
  - `high_limited/low_limited` 是**每日涨跌停价（整数价格，不是布尔标记）**；`hit_high = day_high >= high_limited`，`hit_low = day_low <= low_limited`。
- **因果时点**：所有日频特征均来自 t 日 `09:25` 集合竞价、`09:30–11:30` / `13:00–14:57` 连续竞价、`14:50–14:57` 尾盘、`14:57–15:00` 收盘集合竞价与 `15:00` 后终值，**t 日收盘后可得**；不含 t 日之后信息。用于 t 收盘信号 / t+1 开盘执行，IC 检查不含交易费用。

---

## 2. 400 股日频聚合覆盖、缺失与错误

产物：`logs/snapshot_probe_20261227/snap_daily_400.parquet`（82.2 MB，`281,794` 行 × `51` 列，其中 `34` 个特征）、`snap_daily_400_meta.json`、`by_code/`（400 个逐股文件）。

| 项目 | 数值 |
|---|---|
| 样本代码 | `400/400`（SH `172`、SZ `228`） |
| 缺失股票 / 错误 | `0` / `0` |
| 日期范围 / 交易日数 | `2024-01-02 .. 2026-12-16` / `716` |
| 总行数 | `281,794` |
| 每股票行数（中位/最大/最小） | `716 / 716 / 147` |
| 不完整股票 | `14` 只：`000982.SZ` 结束于 `2024-08-09`；其余 13 只为 2024H2–2026 新上市/较晚有快照（如 `688712.SH` 208 日、`688818.SH` 205 日） |
| `n_T0==0` 行 | `481` 行（`0.171%`，停牌/无连续竞价快照日） |
| `n_T0` 中位数 / 最大 | `4,058` / `4,741`（SH 4,741、SZ 4,740） |

**特征缺失率（34 特征中 27 个基础特征 = `0.171%`，即 `n_T0==0` 行）**：

| 特征 | 缺失率 | 说明 |
|---|---:|---|
| `spread_mean/std/max/preclose_mean` | `0.354%` | 无有效买卖盘口（如锁死涨跌停） |
| `spread_last` | `2.078%` | 末快照盘口缺失/锁死 |
| `spread_tail` (`tail_spread_mean`) | `0.191%` | 尾盘无有效盘口 |
| `auction_ret` / `auction_trade_amount_log` | `1.611%` | 无 09:25 matched 行 |
| `auction_spread` | `0.488%` | 竞价盘口无效 |
| `close_auction_obi/spread` | `0.216%` | 收盘竞价无有效盘口 |
| `close_auction_vol_share` | `0.171%` | `n_T0==0` 行 |
| 其余 24 个特征 | `0.171%` | 仅停牌/无连续竞价日 |

**34 个日频特征清单（脚本 `scripts/research/snapshot_probe_aggregate.py`）：**

1. 盘口失衡：`obi_l1_mean`、`obi_l5_mean`、`obi_l5_last`、`obi_l5_std`、`obi_val1_mean`
2. 价差/深度：`spread_mean`、`spread_last`、`spread_std`、`spread_max`、`spread_preclose_mean`、`depth_log_mean`、`depth_churn`
3. 成交结构：`avg_trade_amount_log`、`avg_trade_volume_log`、`amount_log`、`trade_count_log`
4. 日内波动/方向：`rv3s`、`skew_intraday`、`updown_vol_ratio`、`signed_vol_ratio`
5. 尾盘：`tail_ret`、`tail_vol_share`、`tail_obi_mean`、`tail_spread_mean`、`rv_tail`
6. 收盘集合竞价：`close_auction_obi`、`close_auction_vol_share`、`close_auction_spread`
7. 开盘集合竞价：`auction_ret`、`auction_obi`、`auction_spread`、`auction_vol_share`、`auction_trade_amount_log`、`auction_num_trades_log`

聚合脚本支持逐股原子落盘与断点续跑（`by_code/{code}.parquet`，`--no-resume` 可强制重算）。2 workers 全量 400 股从零聚合实测 `784.9s`；利用 `by_code` 缓存汇总（172 只 SH 重算 + 228 只 SZ 命中缓存）耗时 `481.8s`。

---

## 3. 增量 IC 探针（范围：F8–OOD_1M，2024-04-01..2026-12-18）

脚本：`scripts/research/snapshot_probe_ic.py`；结果：`logs/snapshot_probe_20261227/ic_probe_result.json`。

- 样本合并：`281,794` 快照日行 → 与 panel_cache 标签及基线预测合并后 `258,679` 行 / `400` 股 / `658` 个有效交易日；`missing_base=0`。
- 基线选股分为 `B4060_robust_v2` 的 `exp_fix100` + `hy_fix60` 各 10 种子平均，`0.4/0.6` 加权后在探针 400 股池内按日 rank。
- 标签定义：
  - `H*_cc`：`close[t+h]/close[t]-1`（含 t→t+1 隔夜段）；
  - `H*_oo`：`open[t+1+h]/open[t+1]-1`（t+1 开盘买入，t+1+h 开盘卖出；`H5_y/H10_y` 与 panel `y5/y10` 一致）；
  - `H*_oc`：`close[t+h]/open[t+1]-1`（t+1 开盘买入，t+h 收盘卖出）。
- 快筛门（预注册）：任一特征 × `{H1_cc,H3_cc,H5_cc,H10_cc,H5_y,H10_y}` 满足全期 partial IC `>= +0.010`、`t >= 2.5`、且 `F8–F10 / F11–F13_POST / OOD_1M` 三段均 `> 0`。

### 3.1 基线 RankIC 参考（全期 F8–OOD_1M）

| 周期 | 基线 RankIC | t | n_days |
|---|---:|---:|---:|
| H1_cc | 0.08167 | 10.72 | 658 |
| H3_cc | 0.10400 | 14.51 | 657 |
| H5_cc | 0.12313 | 17.71 | 655 |
| H10_cc | 0.13793 | 19.79 | 650 |
| H5_oo | 0.11863 | 16.97 | 654 |
| H10_oo | 0.13178 | 18.75 | 649 |

子段交易日数：Full `658`（H1）/ `657`（H3）/ `655`（H5）/ `650`（H10_cc）；P1 F8–F10 `367`；P2 F11–F13_POST `291/290/288/283`；P3 OOD_1M `20/19/17/12`（panel 标签截至 `2026-12-18`，尾部自然截断；OOD 段样本少，统计不稳定性高）。

### 3.2 预注册快筛门结果：`PASS_FEATURE_SIGNAL`（6 个组合）

| 特征 | 周期 | 全期 partial IC | 全期 t | P1 F8–F10 | P2 F11–F13_POST | P3 OOD_1M |
|---|---|---:|---:|---:|---:|---:|
| `close_auction_obi` | H1_cc | 0.02854 | 11.02 | 0.02970 | 0.02708 | 0.04904 |
| `close_auction_obi` | H3_cc | 0.02055 | 8.29 | 0.01790 | 0.02389 | 0.04012 |
| `close_auction_obi` | H5_cc | 0.01664 | 6.86 | 0.01389 | 0.02015 | 0.02578 |
| `close_auction_obi` | H10_cc | 0.01023 | 4.29 | 0.00891 | 0.01194 | 0.00583 |
| `auction_ret` | H3_cc | 0.01305 | 2.81 | 0.01101 | 0.01563 | 0.01779 |
| `obi_l5_last` | H1_cc | 0.01287 | 4.14 | 0.02017 | 0.00365 | 0.03861 |

### 3.3 可执行口径检查（open-to-open / open-to-close，费用前）

定义：信号 t 日收盘可得，**t+1 开盘买入**；`oo` 在 `t+1+h` 开盘卖出，`oc` 在 `t+h` 收盘卖出；不计 t→t+1 隔夜段（与 `H*_cc` 的关键差别）。阈值沿用预注册门（full partial `>= 0.010`、`t >= 2.5`、三段 `> 0`）。

**原过门三特征的全部可执行口径均未通过门：**

| 特征 | 可执行口径 | 全期 partial IC | t | P1 / P2 / P3 |
|---|---|---:|---:|---|
| `close_auction_obi` | H1_oo | 0.00666 | 2.65 | 0.00445 / 0.00946 / 0.03561 |
| `close_auction_obi` | H3_oo | 0.00501 | 2.05 | 0.00128 / 0.00974 / 0.02838 |
| `close_auction_obi` | H5_oo | 0.00436 | 1.83 | **-0.00024** / 0.01023 / 0.01267 |
| `close_auction_obi` | H10_oo | 0.00039 | 0.17 | **-0.00159** / 0.00297 / -0.01792 |
| `close_auction_obi` | H1_oc | 0.00213 | 0.85 | 0.00094 / 0.00363 / 0.01990 |
| `close_auction_obi` | H3_oc | 0.00586 | 2.43 | 0.00190 / 0.01087 / 0.02626 |
| `close_auction_obi` | H5_oc | 0.00467 | 1.98 | 0.00053 / 0.00993 / 0.01405 |
| `close_auction_obi` | H10_oc | 0.00042 | 0.18 | **-0.00216** / 0.00376 / -0.00833 |
| `obi_l5_last` | H1_oo / H3_oo / H5_oo / H10_oo | -0.00135 / -0.00497 / -0.00825 / -0.00625 | -0.46 / -1.68 / -2.88 / -2.23 | P1/P2 多为负 |
| `obi_l5_last` | H1_oc / H3_oc / H5_oc / H10_oc | -0.00322 / -0.00261 / -0.00686 / -0.00609 | -1.07 / -0.88 / -2.38 / -2.17 | P1/P2 多为负 |
| `auction_ret` | H3_oo | 0.01087 | 2.37 | 0.00396 / 0.01963 / 0.05133（t 不足 2.5） |
| `auction_ret` | H1_oo / H5_oo / H10_oo | 0.00551 / 0.00300 / 0.00380 | 1.16 / 0.66 / 0.88 | 不通过 |
| `auction_ret` | H1_oc / H3_oc / H5_oc / H10_oc | -0.00639 / 0.00448 / 0.00110 / 0.00196 | -1.38 / 0.98 / 0.24 / 0.45 | 不通过 |

**全 34 特征 × 10 可执行周期扫描**：`1/340` 个组合命中预注册阈值：
- `auction_vol_share` `H1_oc`：full partial IC `0.01030 (t=2.97)`，raw IC `0.00302 (t=0.87)`，`P1/P2/P3 = 0.01092 / 0.00953 / 0.01503`（P2 t=1.89，P3 `n=20` t=0.60）；该特征其余 9 个可执行周期全为负（如 `H3_oo -0.01181`、`H5_oo -0.01375`、`H10_oo -0.01912`、`H3_oc -0.00501`、`H5_oc -0.00990`、`H10_oc -0.01691`）。属于多重检验下的边界命中，不作为晋级依据。

---

## 4. 同尺对比表（显式范围：快照探针仅 **F8–OOD_1M**）

| 对比项 | `B4060_robust_v2` 默认档 `cautious_min @ q20→q90→0%`（全 14 折回测参考） | `Z:\dev\snapshot` 微结构探针（**仅 F8–OOD_1M 离线快筛**） |
|---|---|---|
| 覆盖范围 | `F1–F13_POST + OOD_1M` 全 14 折 | **仅 2024-04-01..2026-12-18（F8–OOD_1M）**；两列口径不同，禁止混排 |
| 4 格均通过数 | `7.50/10`（4 格 `7/7/8/8`） | N/A（未训练新模型，未跑回测） |
| 年化 | `+27.2%` | N/A |
| 夏普 | `+1.45` | N/A |
| 均仓 | `34.5%` | N/A |
| 最惨折 | `−0.14%`（4 格最惨 `−6.2%`） | N/A |
| `F7` 峰值 MDD | `21.0%` | N/A |
| `F12` 峰值 MDD | `16.9%` | N/A |
| `F13_POST` | `+11.0%` | N/A |
| `OOD_1M` | `+14.0%` | N/A |
| `#8` | 未达 `0.50`（部分折 `undefined`） | N/A |
| 换手 | 见基线报告 | N/A |
| `stale` | `0` | N/A |

基线参考与口径见 [b4060_robust_v2_baseline_20261227.md](b4060_robust_v2_baseline_20261227.md) 与 [dual_radar_fusion_20261227.md](dual_radar_fusion_20261227.md)。本支线因可执行口径快筛未通过而早停，**无新策略回测指标可与基线并排**；仅在 F8–OOD_1M 范围内给出特征对基线打分的 partial RankIC 作为增量证据（见 §3）。

---

## 5. P4 涨跌停真实字段全量交叉核验（独立子项）

脚本：`scripts/research/snapshot_probe_limits.py`；产物：`logs/snapshot_probe_20261227/snap_limits_daily.parquet`、`snap_limits_scan_meta.json`、`limit_crosscheck_result.json`。全市场列裁剪扫描耗时 `2,526.3s`（2 workers，5,291 股，逐股缓存落盘；`missing_codes=[]`，无错误）。

### 5.1 快照限制价字段覆盖与触板度量
- 覆盖 `5,291` 股、`716` 日（`20240102..20261216`）、`3,687,089` 个股日（2024 `1,236,280` / 2025 `1,251,439` / 2026 `1,199,370`）；有效限价行 `3,675,970`（`99.70%`）。
- 快照隐含涨跌停幅度分布（有效行，涨/跌）：
  - `<=5.5%`：`69,805 / 69,860`；`(5.5%,10.5%]`：`2,202,747 / 2,202,797`；`(10.5%,20.5%]`：`1,402,333 / 1,402,228`；`(20.5%,31%]`：`58 / 58`；跌停 `>50%`：`1,027`（与 DB `999.0` 标记行同源异常/无限制占位）。
- 全市场快照触板事件：
  - `hit_high`（日内最高触及涨停价）`85,603` 次（2024 `32,525`、2025 `26,688`、2026 `26,390`）；其中收盘封板 `close_at_high` `57,967` 次。
  - `hit_low`（日内最低触及跌停价）`39,767` 次（2024 `17,700`、2025 `11,258`、2026 `10,809`）；收盘封死 `close_at_low` `24,282` 次。

### 5.2 `history_status` 2024–2026 表况（稀疏异常事件表）
- 总行数 `143,262`，覆盖 `5,291` 股；按年 `2024 37,963 / 2025 46,995 / 2026 58,304`。
- `记录类型`：`NULL 138,257`、`touch 5,005`；`touch` 全在 **2026 年**（日期范围 `2026-08-24..2026-12-25`）。
- 非空涨跌停幅度共 `6,033` 行：`0.1` `3,050`、`0.2` `1,955`、`999.0` `1,028`（全部 `touch` 行为 `0.1/0.2`；`999.0` 无 `记录类型`）。
- 其他状态：`是否ST=1` `118,592` 行、`是否停牌=1` `8,841` 行、`是否除权除息=1` `13,685` 行。

### 5.3 快照触板事件 vs `history_status`
- `hit_high 85,603` 次：有任意 `history_status` 行 `12,888` 次（其中 ST 行 `12,709`）；有 `touch` 行仅 `1` 次；有非空涨跌停幅度 `1` 次；有停牌行 `0`。
- `hit_low 39,767` 次：有任意行 `12,458` 次（其中 ST 行 `12,411`）；有 `touch` 行 `0` 次；有非空幅度 `0` 次。
- 结论：`history_status` 是稀疏异常事件表，**不能把“无 touch”当作“无涨停/无跌停/无事件”**；按快照全日高低价口径，2024–2026 全市场存在 `85,603 / 39,767` 次触板，而 `history_status` 仅覆盖其中极小部分（`touch` 仅 2026 年近期且绝大多数在快照结束日之后）。

### 5.4 `touch` 18 条核验（快照可核验窗口 `<=20261216`）
- `history_status` `touch` 总 `5,005` 行，其中 `4,988` 行落在快照覆盖终点 `2026-12-16` 之后（无法用快照核验）。
- 日期上位于快照窗口内的 `18` 行：`17` 行有对应快照日行，`1` 行 `301139.SZ 20261215` 无快照日行；有有效限价行 `16` 行（`301117.SZ 20260824` 快照日 `high=low=0`）。
- 16 行有效限价行中：
  - 快照全日 `hit_high` 或 `hit_low` **确认 `1/16`**（`000972.SZ 20261023`：`high=4.06 == high_limit` 且收盘封涨停）；
  - 未确认 `15/16`（典型：`002743.SZ 20260904` DB `touch` 幅度 `0.1`，快照 `high=5.01 < high_limit=5.41`、`low=4.80 > low_limit=4.43`；另见 `601198.SH 20260914` 等）；
  - 涨跌停幅度一致性：`16/16` 与快照隐含幅度在 `0.006` 容差内一致（`0` 条不一致）。

### 5.5 ST 与 `999.0` 异常记录
- DB `是否ST=1` 行 `118,592`（2024 `31,818` / 2025 `39,675` / 2026 `45,945` 含快照外日期）；与快照日表匹配 `117,438` 行，其中有效限价 `113,623` 行。
- 这些 ST 行对应的快照隐含涨跌停幅度：`5pct 69,160 (60.9%)`、`20pct 28,317 (24.9%)`、`10pct 16,072 (14.1%)`、`other 74 (0.07%)`——**历史 ST 标记与快照实际涨跌停幅度并非一一对应**，不能简单按 `是否ST` 推 5% 限价。
- DB `999.0` 行 `1,028` 条（2024–2026 均有，如 `001390.SZ 2025-05-29..06-05`）；与快照日表匹配 `1,027` 行，全部落在标准 5/10/20/30% 幅度之外（`other`），快照口径未检出触板；属无涨跌停限制/异常占位，不能作为真实涨跌停幅度使用。

### 5.6 典型样本与局限
- 快照触涨停但 DB 无 `touch`：`000005.SZ 20240102`、`000416.SZ 20240102`、`000595.SZ 20240102`（均为 `hit_high=1`，DB 无 `touch` 行）。
- 快照触跌停但 DB 无 `touch`：`000564.SZ 20240102`、`000620.SZ 20240102`（`hit_low=1`）。
- 局限：快照 2026 年数据截止 `2026-12-16`，DB `history_status` 至 `2026-12-25`；`touch` 记录集中在 `2026-08-24` 之后且 4,988/5,005 行在快照窗口外，交叉核验样本极小；`history_status` 非全量每日名册，缺失不代表无事件；`high_limited/low_limited` 为交易所每日限价字段，已按最终 E0/E110 全日高低价核验。

---

## 6. 流动性预警特征（仅描述性 sample proxy，未扩展全市场）

脚本：`scripts/research/snapshot_probe_liquidity.py`；结果：`logs/snapshot_probe_20261227/liquidity_sample_proxy.json`（每日序列 `liquidity_sample_daily.csv`）。**仅使用 400 股样本，不是全市场代理**；因微结构方向早停，未扩展到全市场。

- 样本日频代理（716 日）与**次日样本等权收益**的 Spearman 相关均很弱：
  - `sealed_down_ratio 0.0156`、`broken_up_ratio 0.0557`、`limit_up_touch_ratio 0.0305`、`spread_mean 0.0198`、`spread_shock_ratio -0.0403`、`rv_mean 0.0619`、`obi_l5_mean -0.0456`。
- 段内极值描述（样本代理）：
  - **F7（快照覆盖部分 `2024-01-02..2024-03-29`，58 日）**：平均封死跌停比例 `0.969%`，最大 `25.26%`（`2024-02-05`，价差骤扩 `1.52×`，次日样本均值 `+2.59%`）；最大炸板比例 `4.12%`（`2024-02-08`）。
  - **F12（`2026-04-01..2026-09-30`，125 日）**：平均封死跌停 `0.532%`，最大 `3.76%`（`2026-07-20`，价差 `1.19×`）；最大炸板 `2.26%`（`2026-07-31`）。
  - **F8–OOD_1M（658 日）**：段内最大封死跌停 `53.71%`（`2025-04-07`，超出 F7/F12），最大炸板 `36.86%`（`2024-10-08`）。
- 结论：样本代理的日度拥挤/价差骤扩对次日样本收益无稳定领先关系，且未全市场验证；按早停纪律记 `未扩展/证伪阻塞`。

---

## 7. 未解除门禁披露

- `#8` 留一法 Spearman 稳定性未达 `>=0.50`（本支线未改变）。
- `st_verification="unverifiable"`：`history_status` 为稀疏异常事件表，非全量 ST 名册；本报告 §5 进一步量化其覆盖缺口。
- 现金股息税仍为静态 `20%` 历史压力口径；`F12` 原始行情库 `open=0.0` 仍走 `adjusted_fallback`；雷达 2 `causal_c_z_top100_quantiles` 取自非重叠测试折 `F1..F13_POST`；尚无 `2026-12-18` 之后未参与选参的真前瞻数据。
- 本支线额外边界：仅 400 股快照样本、仅 F8–OOD_1M 离线 IC、快照 2026 覆盖至 `2026-12-16`（panel 标签至 `2026-12-18`，OOD 段标签尾部截断）、IC 为费用前口径、partial RankIC 仅在 400 股探针池内控制基线 rank；未做端到端真实回测。

---

## 8. 复现命令与产物

```powershell
$env:PYTHONPATH="D:\code\cnn_full_20260905\wt\snapshot-probe;D:\code\cnn_full_20260905\cnn"

# 1) 固定 seed 分层抽样（400 股）
& "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe" scripts\research\snapshot_probe_sample.py

# 2) 400 股日频聚合（2 workers，tmux 会话 snap-agg；支持逐股断点续跑）
tmux new-session -d -s snap-agg "pwsh -NoProfile -ExecutionPolicy Bypass -File D:\code\cnn_full_20260905\wt\snapshot-probe\tmp\snap_probe\run_agg.ps1"
# 等价命令：
& "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe" scripts\research\snapshot_probe_aggregate.py --workers 2 --name snap_daily_400

# 3) 增量 IC 探针（F8–OOD_1M；含先验门与可执行口径检查；单进程 <1.5GB）
& "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe" scripts\research\snapshot_probe_ic.py

# 4) 全市场 5,291 股限制价列裁剪扫描 + history_status 交叉核验（2 workers，tmux snap-limits）
tmux new-session -d -s snap-limits "pwsh -NoProfile -ExecutionPolicy Bypass -File D:\code\cnn_full_20260905\wt\snapshot-probe\tmp\snap_probe\run_limits.ps1"
& "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe" scripts\research\snapshot_probe_limits.py --workers 2

# 5) 流动性描述性 sample proxy（不读原始快照）
& "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe" scripts\research\snapshot_probe_liquidity.py
```

**脚本与产物路径**：
- 脚本：`scripts/research/snapshot_probe_sample.py`、`snapshot_probe_aggregate.py`、`snapshot_probe_ic.py`、`snapshot_probe_limits.py`、`snapshot_probe_liquidity.py`
- 产物：`logs/snapshot_probe_20261227/{snap_daily_400.parquet, snap_daily_400_meta.json, by_code/, ic_probe_result.json, snap_limits_daily.parquet, snap_limits_scan_meta.json, limit_crosscheck_result.json, liquidity_sample_proxy.json}`
- 紧凑结果：`docs/research/snapshot_probe_500_20261227_result.json`
- 实测耗时：400 股全量聚合 2 workers `784.9s`（`by_code` 缓存复跑 `481.8s`）；IC 探针单进程约 `1–2` 分钟；全市场限价扫描 2 workers `2,526.3s`（约 `42.1` 分钟，Z: 冷读 I/O 波动）；流动性 proxy 约 `2s`。

### 紧凑结果 JSON（核心字段；完整文件见 `docs/research/snapshot_probe_500_20261227_result.json`）

```json
{
  "verdict": "证伪放弃",
  "scope": {"sample": 400, "ic_range": "F8-OOD_1M (2024-04-01..2026-12-18)", "snapshot_dates": ["2024-01-02", "2026-12-16"]},
  "aggregation": {"codes": 400, "rows": 281794, "dates": 716, "missing_codes": 0, "errors": 0, "n_T0_zero_frac": 0.00171, "features": 34},
  "ic_gate": {"verdict": "PASS_FEATURE_SIGNAL", "n_passed": 6, "close_auction_obi_H1_cc_partial": 0.02854, "close_auction_obi_H10_cc_partial": 0.01023},
  "executable_check": {"verdict": "PASS_EXECUTABLE", "n_passed": 1, "n_tests": 340, "close_auction_obi_H10_oo_partial": 0.00039, "auction_vol_share_H1_oc_partial": 0.01030, "note": "1/340 borderline; not robust"},
  "limits_crosscheck": {"codes": 5291, "stock_days": 3687089, "hit_high": 85603, "hit_low": 39767, "db_rows": 143262, "db_touch": 5005, "touch_in_snapshot_range": 17, "touch_confirmed": 1, "st_rows": 118592},
  "liquidity_proxy": {"scope": "400-code sample only", "sealed_down_vs_next_day_spearman": 0.0156}
}
```
