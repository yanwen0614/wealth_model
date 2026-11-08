# Project Memory

## Architecture & Decisions

### 整体目标与验收标准（2026-10-31 修订）
- 利用现有数据、自主探索并验证一套可执行的股票策略，使组合在扣除交易成本后收益非负，且严格跑赢同一时期的大盘（沪深300），同时实际持仓始终不超过10只股票。
- "可执行"指策略可通过真实税后回测管线完整运行，不依赖合成数据或规避真实市场约束。
- **验收标准**：数据到 2026-09-30；验证无未来函数/特征泄漏；参数用滚动验证（半年训练+early stop+半年测试）+ 参数稳定性分析；并行修改用 git worktree。
- 2026-01~08 为烧样本，不得用于新规则验收；干净考试起算日应为 2026-10-01 后。

### 验收判据口径（2026-11-01 裁决）
- 判据 4–6 的分母是 **8 个验收折 F1–F8**（不是 10 折）；`MIN_PASS_FOLDS=7` 即 7/8（87.5%）。
- F9/F10 是诊断折，只打印不参与 §5 判据。

### 基准口径：声明窗 vs 实际窗（2026-11-02，commit c64b50c；[2026-11-08 17:15] 修正过时描述）
- **基准必须按声明窗**完整计息；每折 `backtest.json` 同时落 `benchmark.declared`（判据主比较期）与 `benchmark.actual`（诊断）。
- 年化期数统一 `len(nav)-1`；策略侧不能用 engine `annualized_return`。
- **推理模式 `require_labels=False` 下实际窗=声明窗**：F1–F8 验证 `periods` 与 `n_periods` 逐位一致。旧描述"约 11 个交易日截断"是标签耦合口径的残留，已过时。

### 完整日历是 D0 主评估口径（2026-11-07 定稿）
- 完整日历是 **推理与回测的主评估口径**，覆盖声明交易窗，预测名单不依赖未来标签（`require_labels=False`）。旧路径因缺未来标签删除日期/个股属**评估缺陷**，修复它不由新增日期的表现好坏决定。
- 主口径下信号效用、组合表现、终值可靠性**分别接受验证**；正式验收仍未通过。
- **不因尾部 IC 正负对主口径设额外门槛**。

### 交易状态门禁：roster 降级为显式假设（2026-11-05，commit 099d587）
- `st_policy="roster"` 输出 `state_coverage="assumed_closed_world"` / `st_verification="unverifiable"` / `formal_acceptance="hypothesis_only"`、`blocking=True`；`strict` 保留 unknown 传递。**两者都不解除正式执行门禁**。
- `summary.json` 顶层 `execution_gate.formal_execution_gate_passed` 恒 False。

### 主档行为的准确描述（2026-11-07 代码核实）
> 主档按当日预测排名优先补足空缺，实际新买入来自前十名；持仓达到排名退出条件后卖出，当前退出阈值为 600。买入时将可用现金在本批候选间等分，已有持仓不每日重新等权；实际持仓及未上市权益占用始终不超过十只。

- **不是**「每日 Top10 等权」，**也不是**「前 100 名分散化」。
- `_buy_orders` 先 `if code in occupied: continue` 跳过已持有，再 `candidates[:slots]`。**「跳过已持有继续向后取」已实现**。
- 已占用 `h` 只时前 10 名中至少 `10−h` 只未占用，必然够填空槽 → **算术必然，与换手率无关**。八折 577 笔买入 rank 全 ≤10。
- `target_size` 不影响买入标的集合，唯一作用是退出阈值 `target_size + sell_buffer`。

### 判据 #7「邻域」的经济含义（2026-11-07 裁决）
- 保留**原判据、原邻域、原结果**（未通过不变）。主参数 (100,500) 邻域 6 点映射 6 个退出阈值 `{280,300,320,580,600,620}`。
- 经济含义是「**原参数网格所采样的退出阈值敏感性**」；实现检查「每折邻域超额符号与主参数一致」。

### B0 可交易持仓权重漂移诊断（[2026-11-08 17:15] 统一 D0 账户后的修正口径）
- **数据源全部统一到 D0 raw 单账户**（PV raw 终值与 D0 逐位一致 diff=0.0，970 periods 一致）。
- 仅 tradable、NAV 分母下超 ±3pp 持仓日 = **865/8198 = 10.55%**。但 **9.22% 与 0.50% 不是互斥事件**：入场偏离在整段延续，首日超阈值的 37 个片段覆盖 850 个持仓日、665 天持续超阈值。因此**不能称 W1 只能覆盖 0.5%**。
- 85% 方差来自入场分配，但入场权重本身很准（中位 10.17%，±3pp 约为 1.61σ 尾部，正态预测 10.78%、观测 10.55%）。真正极端偏离来自少数集中事件。
- **片段规则**：用连续交易日持仓存在性识别，卖光后重买算新片段（504 vs 旧规则 499 段，差异来自间隔≤20日合并）。
- **静态名义额不可当成本引用**：逐日累加 4,115 万元但同一持续偏离被重复累加 13.59 倍；去重后仅 303 万元（实际成交额 2.71%）。已改称"静态筛查机会"，T+1 执行/开盘可成交性/ST 档位均未建模。
- **不给出 W1 收益判定**（证据不足，需多 seed 验证）。
- 产物：`logs/weight_drift/`，报告 `docs/research/weight_drift_20261108.md`。

### 建仓预算机制定位：`target_strategy.py` `_buy_orders`（[2026-11-08 17:15] 代码级定位）
- `backtest/cnn_adapter/target_strategy.py` `_buy_orders`：`budget = available_cash / len(candidates)`（模块 docstring 与 486–487 行）。
- 建仓预算不是 `10% × NAV`，而是**"全部可用现金 ÷ 当日候选数"**。因此：
  - 单笔投入占 NAV ≈ 前一日现金 / (候选数 × 前一日 NAV)，复算 **corr 0.8965、残差中位 0.00064**（占比 std 0.01758）。
  - 同日各笔占 NAV 极差中位 **0.0000**（共用同一 budget），与代码一致。现金充裕时超配、紧张时低配。
- 否证 4 个替代解释：同日等分剩余现金（2 笔日每笔中位 9.89% 非 5%）、现金不足（corr 0.013）、整手（corr 0.149）、scale 缩放。
- **不推论改掉它能改善收益**：该公式同时决定闲置现金利用率，改成固定 10% NAV 可能降低资金利用。

### 回测引擎三线修复（2026-11-05）
- **D1（停牌/涨跌停）**：`CnnRawMarketDataProvider` 已接入主评估链路。
- **D2（历史费率）**：`resolve_historical_costs` 已接入，每折按执行日解析。
- **D3（原始价）**：原始价链路为默认执行路径。
- **rolling 持仓硬上限 P0 修复**：`rolling` 模式补齐 `_MAX_HOLDINGS=10` 槽位限制。

### 送转权益占名额修复（2026-11-06，commit 6e467d2）
- 根因：除权日送转权益在上市前只在 core `unlisted_entitlements`，`AccountView.positions` 看不到。
- 修复：新增 `backtest/cnn_adapter/occupancy.py` `ExecutionOccupancy`（core observer，持仓 ∪ 冻结 ∪ 未上市送转权益）。**峰值占用必须用该 code 并集口径**；用 `n_held + n_unlisted` 相加会重复计数（送转权益标的通常就是已持仓股）。

### 预测名单因果性：require_labels 开关（2026-11-06，commit 8896234）
- 旧路径建窗要求 `T+H` 标签才能入选，导致决策日T整日消失。
- 修复：`ParquetDataConfig.require_labels: bool = True`，推理模式 `require_labels=False`：长度门槛改为只需 `seq_len`；`max_s = n - seq_len + 1`。缓存 key 含 `require_labels` 隔离。
- **推理模式下实际窗=声明窗**，因预测不依赖未来标签。

### 账户语义修复（2026-11-06）
- `backtest/cnn_adapter/account_semantics.py`：输出拆为 `nav_total_return` / `cash_only_total_return` / `book_vs_cash_gap_pp` / `realized_pnl` / `cash_balance` / `unrealized_market_value` / `stale_marks` / `delisted_or_suspended_count`。
- 跨折重置改为 `carry_policy="carried_positions_not_converted_to_cash"`。

### backtest-core 送转权益浮点缺陷修复（2026-11-07）
- **缺陷**：`backtest_core/engine/account.py` `CreateShareEntitlement` 分支计算 `records × shares_per_share`，二进制浮点引入 1 ulp 误差，`is_integer()` 误判。
- **修复**（`e71fabd`，0.1.1→0.1.2）：按 `abs_tol=1e-9` 归整；真正非整数仍拒绝。720 tests OK、ruff/pyright 0。
- 消费仓升级 `a7678fd`。**主档真实路径结果不变**（八折逐位一致，差 0.0）。

### 利润归因口径（2026-11-07 定稿，八折全部闭合）
恒等式：`resid_A + buy_fees − cost_timing = 0`（八折残差 ≤1e-10）。
- **`buy_fee_not_in_cost`（八折合计 −12,903.64）**：引擎 `cost = amount/shares`，佣金+过户费从现金流出但不进 cost。**当前实现口径**，桥接中独立列示。
- **`cost_timing`（仅 F8 +24,154.29）**：`realized_pnl_from_trades` 取卖出日前一快照成本。301255.SZ 除权日=卖出日，已卖部分按旧成本全额结转 + 剩余保留摊薄 → 重复结转。正确基准是「完成当日公司行动处理后、该笔成交发生前」的实际成本。
- **NAV 无误**（L1 逐日残差 ≤2.33e-10）。

### 固定全局置换诊断方法（2026-11-07 定稿）
- `fixed_global_permutation_restricted_to_daily_universe`（`tmp/perm_restricted.py`）。
- 全局一一映射 π → 每日限制到当天名单 `S_t`（沿置换环跳过不在 `S_t` 的节点）→ 完整双射。
- 零假设边界：**条件于已记录证券集合及当日预测名单的随机化诊断**。

## 关键数据事实

### D0 数据版本（2026-11-06）
- `DEFAULT_PARQUET` = `Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`（12,404,539 行 × 70 列，股本 as-of 修复版）。

### 特征维数
- 默认 **F=80** = 52 raw（P18+R16+N12+G6）+ 1 共享 `g9_observed_mask` + 16 `cs_*` + 11 `mkt_*`

### 三只退市股（2026-11-08 核实修正）
- **002089.SZ 新海宜**：重大违法强制退市。决定日 2024-03-18，整理期 2024-03-26~04-18。买入时（2024-04-02）已在整理期。
- **600766.SH 园城黄金**：财务类退市。决定日 2024-05-28，整理期 2024-06-05~07-03。买入时（2024-06-13）已在整理期。
- **000982.SZ 中银绒业**：面值退市（2024-05-20~06-17 连续 20 日 <1 元，交易类不进入整理期）。摘牌 2024-08-12。
- **买入时 rank 1/1/4**，持有期从未越过 600 退出线 → 策略持续选择。
- 退市后从 preds 消失 → `rank=0` → 按缺预测继续持有锁仓至期末。**不可执行性**的直接实证。
- **八折终值扫描**：仅 F6 受影响（3 只、270,072 元、26.99% NAV）。
- **600766 价格断点**：2024-04-29(9.84) → 2024-06-05(0.35)，中间 23 个交易日无数据。6/5 为退市整理期首日、无涨跌幅限制，跨停牌巨幅下跌是真实市场价格变化。`amount` dtype=int64 正常值（此前显示层脱敏被误读为占位符）。**不修改价格或回填**。

### 信号日三只退市股的面值判定（2026-11-08 实测）
| 股票 | 信号日 | 买入价 | 自身20行<1 | 市场窗口有效行 | 市场窗口<1 | market | own_rows |
|---|---:|---:|---:|---:|---:|---|---|
| 002089.SZ | 2024-04-01 | 0.20 | 16/20 | 5/20 | 5 | unverifiable | at_risk |
| 600766.SH | 2024-06-12 | 0.37 | 5/20 | 5/20 | 5 | unverifiable | ok |
| 000982.SZ | 2024-06-14 | 0.26 | 15/20 | 20/20 | 15 | at_risk | at_risk |

- 阈值 15 下 own_rows 拦 002089+000982、放行 600766（符合财务类退市事实）。market 下 002089/600766 只有 5 个有效观测 → unverifiable。

### 日度暴露三分拆（连续账户，`logs/daily_exposure/`）
- 恒等式 `tradable + stale + cash + unlisted = NAV` 逐日残差 ≤2.22e-16。
- 全期：tradable **85.99%** / stale **8.29%** / cash **5.72%**。

### 滚动验证产物位置
- **D0 完整日历（权威）**：`logs/walkforward_d0_fullcalendar/`（预测）+ `logs/walkforward_d0_fullcalendar_bt/`（八折回测）+ `logs/walkforward_continuous_fullcalendar/`（连续账户）
- **E 组**：`logs/egroup8_actual/`、`logs/egroup8/`
- **PV 组**：`logs/parvalue_v2/`
- **G 前置诊断**：`logs/head_diagnosis/`
- **参数网格 / 建仓预算 / 种子诊断**：`logs/grid_stability/`、`logs/entry_budget/`、`logs/walkforward_seed123_fullcalendar/`
- **诊断**：`logs/signal_ic_diagnosis/`、`logs/portfolio_bridge/`、`logs/daily_exposure/`、`logs/weight_drift/`、`logs/permutation_formal/`

## 滚动验证实验结论

### D0 完整日历基线（2026-11-06，seed=42，权威，§5 未通过）
- 训练半年协议，`--batch_size 256 --num_workers 2 --lr 3e-4 --patience 5 --epochs 50`；八折日志内训练时段合计约 **232 分钟**（含折间空档墙钟约 6.9h）。连续账户 +33.25%（`strategy_span` 970 periods，2025-09-30 端点；同 span 基准 −4.64%；`benchmark_declared_span` 为 969 periods / −5.87%）。
- 主档年化/超额：F1 −25.08%/+2.13pp、F2 +5.29%/+25.81pp、F3 +40.25%/+21.21pp、F4 +5.09%/+23.60pp、F5 −30.09%/−22.00pp、F6 +0.16%/−24.48pp、F7 +87.53%/+104.62pp、F8 +43.44%/+2.55pp。
- §5：`#4=5/8` ❌、`#5=2` ✅、`#6=+4.12pp` ✅、`#7=False` ❌、`#8=0.39164` ❌、`#9=0.24263` ❌ → **未通过**。
- **D0 raw 9/30 NAV = 1,332,454.975716；E B0 9/30 NAV = 1,364,164.848556（来源不同路径，不可混用）**。
- **单折明细**见 "D0 基线八折明细" 表。

### D0 基线八折明细（2026-11-08 核实）
| 折 | 收益 | 基准 | 累计超额 | 收益非负 | 跑赢 | 联合 |
|---|---:|---:|---:|---|---|---|
| F1 | −13.13% | −14.35% | +1.22pp | ✗ | ✓ | ✗ |
| F2 | +2.65% | −11.02% | +13.68pp | ✓ | ✓ | ✓ |
| F3 | +17.93% | +8.87% | +9.06pp | ✓ | ✓ | ✓ |
| F4 | +2.54% | −9.80% | +12.34pp | ✓ | ✓ | ✓ |
| F5 | −15.89% | −4.00% | −11.90pp | ✗ | ✗ | ✗ |
| F6 | +0.08% | +11.74% | −11.66pp | ✓ | ✗ | ✗ |
| F7 | +35.52% | −8.66% | +44.19pp | ✓ | ✓ | ✓ |
| F8 | +20.48% | +19.37% | +1.11pp | ✓ | ✓ | ✓ |

**收益非负 6/8、超额为正 6/8、联合通过 5/8**（需 7/8）。上表「超额」为**累计**口径（收益 − 基准累计）；判据 `#6=+0.0412` 是**年化**口径。F1/F5 收益为负；F6 收益正但跑输。

### PV 面值退市风险过滤：四组均未晋级（2026-11-08，commit adc58c2，巡检收口修正）
- **定位**：新策略风控代理，**不是**执行缺陷修复。
- **冻结规则**（`backtest/cnn_adapter/par_value_filter.py`）：20 个市场交易日窗口内原始收盘价 <1.0 元天数 ≥15 → 禁止新买入；有效观测 <15 → `unverifiable`。
- **不可判定两政策单列**：`allow`（放行，主口径 A）与 `deny`（保守/禁止，主口径 B）。两种窗口口径：`market`（主）vs `own_rows`。
- **八折 raw/PV_allow/PV_deny/PV_ownrows_allow 联合通过均 5/8**，`promoted=None`。
- **连续账户**（端点 2025-09-30，`benchmark_strategy_span` 970 periods）：raw **+33.25%**、PV_allow **+45.64%**、PV_deny **+67.16%**、PV_ownrows_allow **+51.05%**；同 span 沪深300 **−4.64%**（`benchmark_declared_span` 另为 969 periods / −5.87%）。归零陈旧后 +6.57% / +24.78% / +67.16% / +41.48%。
- 报告 `docs/research/par_value_filter_20261108.md`；单测 30 项。

### E 组四组实验：四组均未晋级（2026-11-08 定稿）
- 四组 B0/E1/E2/E3，联合通过 5/8/2/4/4，`promoted_group=None`。
- 核心模块 `backtest/cnn_adapter/residual_scoring.py`；锁定参数 8 项。
- 连续账户（970 日，端点 2025-09-30）：B0 +36.42%（1,364,164.85）、E1 +31.91%、E2 +126.20%、E3 +76.97%；同 `benchmark_strategy_span` 基准 −4.64%。陈旧归零后 B0 +12.12%、E2 +100.01%。
- 报告 `docs/research/e_group_results_20261107.md`。

### G 阶段前置诊断：无训练对照证据（2026-11-08，commit 872b430）
- 三项预注册严格判据**全部不成立** → `decision = no_training_contrast_supported`，不登记任何训练对照。
- G 阶段未做任何训练；不能说 G 方案已被否证。
- 报告 `docs/research/head_diagnosis_20261108.md`。

### fixed_nav 单因素实验：未晋级（[2026-11-08 17:15] commit 332dd18 / 40812ee）
- **处理组**：`buy_budget_denominator="fixed_nav"`，`budget = min(nav/max_holdings, available_cash/slots)`。基线为 `budget = available_cash / len(candidates)`（`target_strategy.py` `_buy_orders`）。
- **预注册先行**：处理组、冻结项、判据、停止规则均事前写入。
- **基线逐位复现冻结 D0**：8/8 折 `frozen_match=True`，`abs(diff) < 1e-12`。
- **结果**：联合通过 5/8（=基线），`promoted=False`。改善在 F1 +2.98pp、F5 +0.43pp；代价在 F7 −2.99pp、F2 −0.74pp、F8 −0.49pp。买入笔数八折相同，费用仅小幅下降 → 差异来自资金配置比例。
- **停止**：按照预注册规则（联合通过未改善），不扩预算参数网格。
- **超额已拆两口径**（`error_fixed`）：`exc_cumulative = R − benchmark_cumulative`、`exc_annual = (1+R)^(242/periods)−1 − benchmark_annual`；旧版把两者相加已废弃，引擎未重跑。累计均值 7.25→7.04pp、年化均值 16.68→15.82%。
- 产物：`logs/entry_budget/`；报告 `docs/research/entry_budget_fixed_nav_20261108.md`；3 项单测。

### 种子敏感性局部诊断：F1/F5 × seed42/123（完整日历同口径，2026-11-08）
- **已完成完整日历重推理**：`logs/walkforward_seed123_fullcalendar/{F1,F5}/`，periods 与冻结 D0 一致（F1 118、F5 117）。
- F1 −13.13%→**−9.50%**（累计超额 +1.22pp→**+4.85pp**）；F5 −15.89%→**−21.86%**（累计超额 −11.90pp→**−17.86pp**）。
- 结构事实：全市场逐日排序相关 0.582/0.591，但 **Top10 重合仅 7.8%/8.6%、无一天相同**；IC 只能算在有标签日（F1 108/119、F5 107/118）。
- **不是 8 折 × 3 seed 矩阵**，不构成种子稳健性结论；已撤回「名单不重叠⇒噪声」「近似收益⇒beta 非 alpha」等因果推论（未做风险归因）。
- 旧标签耦合产物（`logs/walkforward_seed123/{F1,F5}/preds.npz`，108/107 天）仅供对照，**不可与 D0 比较**。

### F5/F6 失败根因（2026-11-07）
- **F5**：全窗 IC +0.0475 为正，Top10% 区间内 IC −0.0461；科创板占比 44.8%（全市场 11.2%）。不是单票主导。
- **F6 反事实**：五种退市股替代价值情形**全部跑输**。不能用"修掉退市股"作为 F6 达标充分条件。
- **边界（2026-11-08 收窄）**：区间内 IC 因截断自然收缩，不能与全窗直接比较；Top10%（约 500 只）≠ 实际前 10 只。**只支持「头部效用不稳定」，不支持任何关于能力来源的机制结论**。

### 固定置换正式批次（2026-11-07，80 条，`logs/permutation_formal/`）
- 真实八折等权 +6.2725% vs 80 条置换均值 +2.4405%；10 个种子组 `真实−组均值` 全部为正。
- 优势几乎全部来自 F7（贡献 ≈3.827pp / 总 3.832pp）。F6 归零后优势降至 ≈0.560pp。
- **结论限于 80 条固定路径的描述性比较**：不称零假设被拒绝或统计显著（每折 10 条秩分辨率仅 1/11）。

## 测试与工程基线
- cnn 全量 unittest：**1356 tests，0F / 10E / 40S**（2026-11-08 实测，Temp 4 个证据目录就位；`AGENTS.md` 与 `docs/agent/handoff-cnn-experiment-20261031.md` 的旧数字 1100/1112 已过时）；torch 2.12.0+cu130；RTX 3070 8GB / 15.9GB RAM
- backtest-core 全量 unittest：**720 tests OK**；ruff/pyright 0
- `tests/unit/backtest` 仍有 `test_prefix_attestor` / `test_prefix_ledger_verifier` 两项 SHA pin 不符（**故意保留，禁止修绿**）

## 已修复的缺陷
- **fixed_nav 实验统计单位混用**（[2026-11-08 17:15] 巡检发现）：summary.json 把累计口径与年化口径相加，须分别按 `R−benchmark_cumulative` 和 `(1+R)^(242/冻结periods)−1` 重算。
- **seed123 完整日历已补齐**（[2026-11-08 17:15] 巡检发现，已修复）：原 `logs/walkforward_seed123/` 是 `require_labels=True` 产物（test_days=108）；完整日历版在 `logs/walkforward_seed123_fullcalendar/`，periods 与冻结 D0 一致。
- **PV 报告 §6 归因错误**（[2026-11-08 17:15] 巡检收口）：raw/PV_allow 共同持有 002089/600766 且金额相同，不能以此解释 +12.40pp。已拆为两个配对。
- **D0 raw 与 E B0 NAV 串组**（[2026-11-08 17:15] 巡检收口）：1,364,164.85 为 E B0 值，非 D0。D0 raw 9/30 NAV=1,332,454.98。
- **B0 权重漂移报告口径缺陷**（[2026-11-08 17:15] 巡检收口）：D0/B0 混合使用、episode 规则误差、静态名义额重复累加 13.6 倍、9.22%/0.50% 误为互斥事件。全部已修正。
- **600766 价格断点猜测**（[2026-11-08 17:15] 巡检收口）：删除"疑缩股/重整"无公告支持的机制猜测。
- **送转权益浮点**（2026-11-07，backtest-core `e71fabd`）
- **require_labels 因果性**（8896234）、**送转权益占名额**（6e467d2）、**账户语义**（2026-11-06）、**交易状态门禁**（099d587）、**回测引擎三线修复**（2026-11-05）、**股本 PIT 前视**（quant）、**财务因子前视**（quant）、**RollingIcGate 前视**（abaea5b）、**walkforward 基准口径**（c64b50c）

## 未修复的缺陷
- **税务完整性**：`dividend_tax_status="pretax"`，税后口径未达成
- **稀疏状态表未通过门禁**：见「交易状态门禁」。实证：`history_status` 是事件表（5,415 股 / 703,606 行，median 18 行/股）；002089.SZ 全部 1,435 条记录止于 2024-03-26、之后 0 行，而买入日 2024-04-02 在此区间 → **缺行不能推断为非 ST，ST 过滤器在当前数据不可实现**
- **行业 PIT 前视**（quant）：申万 2021 版新增行业被回溯到 1999 年
- **退市股陈旧估值与不可执行性**：三只退市资产持续占用名额与账面值，退市后无法卖出
- **`realized_pnl` 成本时点**（2026-11-07）：送转除权日=卖出日时重复结转，仅影响归因
- **买入费用未计入 `cost` 的归因影响**：桥接已单列，不影响 NAV

## 待办与已知缺口
- **D0 为研究基线，正式验收未通过**：完整日历后仍 **5/8**；主结果仅 seed=42。
- **E 组四组、PV 四组、fixed_nav 均未晋级**；按预注册停止，不扩各自网格。
- **G 阶段不登记训练对照**：三项判据全部不成立。
- **seed 矩阵未做**：24 次训练（8 折 × 3 seed）已完成 10 次（seed42 全 8 折 + seed123 的 F1/F5），**还差 14 次**；现有 seed123 为局部诊断，不构成稳健性结论。
- **不改候选顺序、不增加补位带策略、不扩参数矩阵、不重训**（截至 2026-11-08 巡检立约）。
