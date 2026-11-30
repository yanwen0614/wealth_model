# Agent Note: 分批买入 / 分批卖出（v2 主档口径）的建模与排期提案

Status: proposed — 尚未冻结；本提案未修改任何代码，结论来自只读审计与逐条 A/B 推演

## Problem

仓库里有两套「分批」实现，但都不构成本提案所需的能力：

1. `backtest/cnn_adapter/staged_order_strategy.py`（+ `staged_allocation.py` /
   `staged_candidate_runner.py`）是 W1/W2 单窗链路：五槽预算（`staged_allocation.py:141-145`
   的 `initial_cash / 5`）、买入带硬编码 `rank ≤ 5`、退出 `rank ≥ 11`
   （`staged_order_strategy.py:27-28`）、批次日程硬编码 0/3/6 交易日（`:383-395`）、
   **退出不能分批**（`_exit_sell_orders` 一次卖全部可卖量）。其中 14 个文件被
   `backtest/cnn_adapter/w1_prefix/prefix_attestor.py:26-31` 的源码 SHA pin 覆盖
   （故意保留的红项）：除 staged 三件套外，`historical_costs.py`、`quantity_rules.py`、
   `ca/raw_market_provider.py`、`staged_execution_bridge.py` 也在清单内。
   **pin 禁止的是「修改」，不是「调用」。**

2. `backtest/cnn_adapter/batched_order_strategy.py` 能发 N 批买单与最多 2 批卖单，
   但它是 D0 口径：`CnnMarketDataProvider`（后复权）+ `final_liquidation="force"`
   + D0 8 折 + 标签耦合 preds（`scripts/research/staged_policy_sweep.py:64`、
   `:209-213`、`:135`、`:142`）。

v2 主档（`docs/research/walkforward_prereg_v2_20261109.md`）是原始价 + 公司行动 +
未上市送转权益占位 + `final_liquidation="mark"` + 完整日历推理（`require_labels=False`）。

**因此结论是「没有现成的策略实现能在 v2 口径下做分批」，而不是「执行链路不可复用」。**
执行链路（raw 行情、公司行动账务、历史费率、core 订单引擎、终端协议）应当原样复用；
真实缺口只有两处注入点：`runner.py:308` 只接受 `mode ∈ {rolling, target}`（策略硬构造于
`:327-352`），以及 `runner.py:387` 把唯一的 observer 槽给了 `occupancy`。

### 审计发现（组件 → 当前行为 → 与 v2 主档的差异）

| # | 组件 | 当前行为（文件:行号） | 与 v2 主档的差异 / 本提案的处置 |
|---|---|---|---|
| 1 | 状态载体 | 每 code 一个 `_EpisodeState`：`next_tranche`/`last_issue_index`/`exiting`/`exit_start_index`/`first_exit_done`（`batched_order_strategy.py:124-134`） | v2 的 `CnnTargetOrderStrategy` 无状态（`target_strategy.py:60`）。本提案保留 episode 状态，但**只作为「计划 + 回执」的投影**，不是成交真相 |
| 2 | 推进时机 | `next_tranche += 1` 与 `first_exit_done = True` 都在**发单时**执行（`:224-226`、`:343`） | 记的是「发过单」不是「成交过」。改为由 core 的 `SUBMITTED`/`FILL`/`TERMINAL` 驱动（见 A 节） |
| 3 | 批次日程 | `index == start_index + next_tranche*interval`（`:217-218`），`index` 是 `available_dates` 序号 | 等值判断 → 缺日永久丢批（已实测）。改为「到达或越过预定索引即发」并计数 |
| 4 | 缺日实测 | 跳过 index=3 后 2/3 批再未发出，`next_tranche` 停在 1 | 同日 3 的缺陷；v2 主档无此概念 |
| 5 | 预算公式 | 腿预算 = `NAV/max_holdings × w_i`（`:298-312`），再按 `可用现金×(1−cash_reserve)` 整体缩放（`:314-317`） | v2 是 `budget = available_cash / len(candidates)`（`target_strategy.py:485-489`）。本提案改为「episode 目标在开仓日冻结，首腿用 v2 同一公式」，见 A.5 |
| 6 | 买入带 | `entry_band ≤ max_holdings` 构造期强制（`:99-100`）；`entry_band=100` 实测 `ValueError` | **仅对新建 episode 的首腿**与前 100 名等价（A.6 给证明与适用边界）；**对续建腿不等价** |
| 7 | 退出阈值 | `exit_rank` 默认 20（`:81`） | v2 是 600（`target_strategy.py:352`）。设 600 可对齐 |
| 8 | 卖单覆盖 | 只遍历 `self._episodes`（`:204`） | v2 遍历 `account.positions`（`:347`）。必须补「无 episode 持仓」分支，否则跨折携带/连续账户不可对齐 |
| 9 | 名额占用 | `occupied = 持仓 ∪ locked ∪ episodes`（`:268-272`）；**无 `occupancy` 实参**（`inspect.signature` 实测） | 缺未上市送转权益。必须注入 `ExecutionOccupancy.occupied_codes`（`occupancy.py:19-35`，已含 locked 与 unlisted） |
| 10 | 预算分母 | 与候选家数无关 | 与 v2 `actual` 口径不同，见 A.5 |
| 11 | 最低佣金 | core `max(amount×rate, min_commission)`（`policies/cost.py:28`），默认 5 元（`contracts/config.py:160`） | 与 v2 同源，**不是差异**。绑定门槛随费率与下限变化，不是常数 |
| 12 | 部分成交/涨跌停/停牌/零手 | 全由 core 裁决（`account_runner.py:715-833`、`:610-707`、`:334-350`） | 与 v2 同源；策略只发 `cash_amount` |
| 13 | 卖出被 T+1 锁定 | 卖单按 `held` 全量发；`apply_sell` 在 `shares > sellable` 时整单拒绝（`account.py:461-472`） | 与 v2 同源。原实现的 `first_exit_done` 发单即置位 → 「被拒也算已卖一半」是错的（见 A.6 #8） |
| 14 | 失败后重开 | `abandoned` 进占用集（`:282`），须跌出带才解除（`:276-280`） | v2 无冷却、无状态（拒单次日自然重试）。本提案**删除 `abandoned`**（见 A.6 #1） |
| 15 | 旧 sweep 折表 | `walkforward_folds.get_fold`（D0 8 折，`staged_policy_sweep.py:64`） | v2 是 10 折（`walkforward_folds_v2.py:53-64`） |
| 16 | 旧 sweep 价格/清算 | `CnnMarketDataProvider` + `force`（`:135`、`:142`） | v2 是 raw + mark + 3 日 buffer（`walkforward_eval.py:468`、`:616-629`） |
| 17 | 旧 sweep 输入 | `logs/walkforward/{fold}/preds.npz`（标签耦合，F1 实测 108 天） | v2 是 `logs/walkforward_v2_fullcalendar/{fold}/preds.npz`（完整日历，F1 声明窗 119 天）。npz 实测：108 vs 119 |
| 18 | 回报 API | `OrderIntent` 有 `order_id`/`episode_id`（`contracts/order.py:47-48`）；`OrderResult.filled_shares`（`:104`）；`ExecutionUpdate.trade`（FILL）/`order_status`+`reason`（TERMINAL）/`active_orders`（`execution_feedback.py:58-64`） | **无需改 core**。`ExecutionUpdate` 没有直接 `filled_shares` 字段，取 `trade.shares`，用 `fill_id` 幂等 |
| 19 | 回报时序 | 开盘先执行已排程订单（`account_runner.py:1746-1750`），再回调策略（`:1754-1765`） | T+1 开盘的成交回报**早于**当日收盘决策，状态可当日前更新 |
| 20 | 尾窗覆盖 | `ExitOnlyStrategy` 在 E 日调 inner 只为记录并**丢弃**其单，随后返回全量卖单；E 之后不再调 inner（`execution_audit.py:65-96`） | 终端协议优先。被吞掉的意图不产生 `SUBMITTED`，因此不得进入任何成交状态 |
| 21 | 证据落盘 | `io/store.py:35-53` 的 `trades.parquet` schema **不含** `order_id`/`episode_id`/`fill_id`（`events.py:55-58` 有该字段但落盘丢弃） | 逐笔状态对账必须另存 `SUBMITTED`/`FILL`/`TERMINAL` 与 `OrderResult` 证据 |

## Proposal

### A. 三条互相独立的进度轴（取代原单一状态机）

原设计把「计划第几批」「单子发没发」「成交多少」压进一个 `next_tranche` 字段，因此出现
自相矛盾的转移。本提案拆成三条轴，状态是它们的**派生投影**。

**A.1 计划轴（`plan`）**：开 episode 时一次性冻结
`legs = [(0, D), (1, D+k), …]`，每条腿有 `leg_id`、预定信号索引、权重 `w_i`；
退出另冻结 `exit_leg_a_target_shares`。计划轴只由策略自身推进，且只被「终止条件」截断。

**A.2 订单轴（`orders`）**：每次真正交给引擎的意图生成**全 run 唯一** `order_id`，
并记 `leg_id`（同一逻辑腿的多次尝试共用一个 `leg_id`，`order_id` 每次重试都不同）。
**必须区分三件事**，不能靠「有没有 `SUBMITTED`」二分：

| 事实 | 从哪里得到 | 时点 | 说明 |
|---|---|---|---|
| `QUEUED` | T 收盘 SNAPSHOT 的 `active_orders`（`account_runner.py:1812-1817` → `_active_pending`，`:175-180`） | T 收盘 | 策略已返回该意图、core 已放进 `pending[execution_date]`（`:1795`）。**此时还没有 `SUBMITTED`** |
| `SUBMITTED` | `_execute_scheduled_orders` 的 SUBMITTED phase（`:1346-1352`） | T+1 开盘 | 该 `order_id` 进入执行 |
| `FILL` / `TERMINAL` | `:1362-1371` / `:1372-1378` | T+1 开盘 | 成交 / 结案 |

因此「T 收盘发出、T+1 才执行」的订单在 T 收盘是 `QUEUED` 而非「未发出」。
**`QUEUED` 与 `LEG_SUPPRESSED` 必须靠 wrapper 的显式回报区分**（见 F.5），
不能靠「没有 `SUBMITTED`」推断——那样会把所有排队中的订单误判为被压制。

**A.3 事件去重（幂等键）**：core 每次回调递增一个全局序号并据此生成唯一
`event_id = f"{run_id}:execution:{sequence_no}"`（`account_runner.py:183-190`）。
因此：

- **全事件去重键 = `event_id`**（等价于 `run_id + sequence_no`）。
- **不能用 `(order_id, fill_id, phase)`**：所有 `SNAPSHOT` 的
  `order_id`/`fill_id` 都是 `None`（`:1742-1743`、`:1814-1815`），
  且每个交易日有**两次** SNAPSHOT（开盘前 `:1740-1745`、收盘后 `:1812-1817`），
  用该三元组会把同日所有快照压成一条，`occupancy` 将漏掉送转权益变化。
- **FILL 的经济累计额外按 `fill_id` 去重**（`fill_id` 在 `:1364` 生成，单次成交唯一），
  这是第二层键，不是全事件键。

**A.4 成交账本（`fills`）与持仓事实的分工**：成交账本只做**净成交对账**，
**不得当作持仓真相**：

- 账本记 `leg_filled_shares[leg_id]`、`leg_filled_cash[leg_id]`（买入侧记
  `-cash_delta`，含费用）、以及按 `fill_id` 去重的集合。用途是核对「该腿实际成交了多少」。
- **持仓事实一律取自权威 `update.post_state` / `AccountView` / `occupancy`**，
  不维护影子持仓。三条理由都是实测的：
  ① 卖出后累计买入量仍 > 0，`episode_filled > 0` 无法表达「已空仓」；
  ② 公司行动可在**没有任何买入 FILL** 时增加持仓——`ListShareEntitlement`
  在收盘前直接改 `positions`（`account_runner.py:1806-1808` →
  `account.apply_account_actions`），送转权益上市同理
  （`_build_account_view` 把 `unlisted_entitlements` 计入 NAV，`:1158-1172`）；
  ③ 只有 `post_state` 能同时反映锁定、费用、以及公司行动的净效果。
- 因此术语改为：`leg_filled_shares` 是**该腿成交股数**，`hold_shares` 是
  **权威持仓**（来自 `post_state.positions`）。两者不相等是正常现象
  （公司行动、跨折携带、手工调整），必须分别断言。

**A.4 状态 = 三轴派生**（不引入第四条真相）

状态**不是互斥的单一枚举**：持仓事实与「某腿有在途订单」可以同时成立。
且**持仓事实一律来自权威 `post_state`/`AccountView`/`occupancy`，不来自成交账本**
（A.3：卖出后累计买入仍 > 0；公司行动可无买入 FILL 增加持仓）。

**持仓层（`hold_state`）**：唯一输入是

- `held_from_state = int(post_state.positions.get(code, 0))` —— **`AccountState.positions`
  是 `Mapping[str, float]`（整数股数），不是 `PositionView` 对象**
  （`contracts/account.py:100`；写入侧 `_build_account_view` 也是
  `quantity = int(state.positions[instrument_id])`，`account_runner.py:1143`）。
  写成 `.shares` 会 `AttributeError`。
- `held_from_view = int(account.positions[code].shares)` —— 只有
  **`AccountView.positions`** 才是 `Mapping[str, PositionView]`
  （`contracts/protocols.py:139`），取 `.shares`（`PositionSnapshot.shares: int`，
  `contracts/account.py:184`）。
- 两者数值必须一致（view 由 state 构造，`account_runner.py:1143-1151`）；
  策略回调里只有 `AccountView`，观察者回调里只有 `post_state`。
- `occ = code ∈ ExecutionOccupancy.occupied_codes`。

**判定按顺序短路（第一命中即终止），避免 `PLANNED`/`CLOSED` 重叠**：

| 序 | 值 | 判定（按序短路） |
|---|---|---|
| 1 | `CLOSED` | **`ever_held`（本 episode 曾出现过 `held > 0`，含跨折携带）** 且 `held == 0 and not occ` 且无未 `TERMINAL` 的 `order_id` 且无 `QUEUED` → episode 立即删除 |
| 2 | `EXIT_WAIT_ENTITLEMENT` | `held == 0 and occ`（送转权益未上市） |
| 3 | `PARTIAL_EXIT` | 已进入退出 且 A 腿已达标 且 `held > 0` |
| 4 | `EXIT_PENDING` | 已进入退出 且 A 腿未达标 |
| 5 | `HELD` | `held > 0`，未进入退出 |
| 6 | `BUILDING` | `held == 0 and not occ`，但有 `QUEUED`/`SUBMITTED` 未终结的买单 |
| 7 | `PLANNED` | `held == 0 and not occ`，`ever_held == False`，且无任何未终结买单 |

`ever_held` 是**单调置位**的 episode 字段（出现 `held > 0` 即 True，跨折携带也置 True），
它把「还没建仓的空 episode」与「已建过仓且现在空了」区分开：
前者是 `PLANNED`（#7），后者是 `CLOSED`（#1）。没有它，`PLANNED` 与 `CLOSED`
的输入条件完全相同，新建 episode 会被立刻销毁。
`exit_tranches=1` 时第 3/4 条永不成立（见 A.6 #6）。

**腿层（每腿独立）**：

| 值 | 判定 |
|---|---|
| `LEG_PLANNED` | 预定索引未到；或已到但该腿未产生任何意图 |
| `LEG_QUEUED` | 已产生 `OrderIntent` 并出现在 SNAPSHOT 的 `active_orders` 中（T 收盘，`account_runner.py:175-180`、`:1812-1817`） |
| `LEG_INFLIGHT` | 该 `leg_id` 的某个 `order_id` 收到 `SUBMITTED` 且未 `TERMINAL`（T+1 开盘，`:1346-1352`） |
| `LEG_SETTLED` | 该 `leg_id` 的最后一个 `order_id` 已 `TERMINAL`（`FILLED`/`PARTIAL`/`REJECTED`） |
| `LEG_CANCELLED` | 尚未产生任何意图，且已被终止条件取消 |
| `LEG_SUPPRESSED` | wrapper 显式回报该意图被丢弃（**不是**「缺 `SUBMITTED`」推断） |

`LEG_QUEUED → LEG_INFLIGHT` 只在真正 `SUBMITTED` 时发生；`LEG_PLANNED` 不等于
`LEG_INFLIGHT`。队列中的订单在 T 收盘已存在，只是还没执行。

**转移表（条件 → 目标）**：

| 从 | 条件 | 到 | 规则来源 |
|---|---|---|---|
| `PLANNED` | 首腿意图出现在 SNAPSHOT `active_orders` | `BUILDING`（腿 `LEG_QUEUED`） | A.2 |
| `PLANNED`/`BUILDING` | `post_state.positions` 出现 `held > 0` | `HELD` | 权威持仓 |
| `BUILDING` | 首腿 `TERMINAL=REJECTED` 且 `held == 0 and not occ` | `CLOSED`（episode 删除） | A.6 #1 |
| `PLANNED`/`BUILDING`/`HELD` | 腿 `i≥1` 到预定索引且 `rank ≤ entry_band` | 该腿 `LEG_QUEUED`（`hold_state` 不变） | A.6 #3/#4 |
| `PLANNED`/`BUILDING`/`HELD` | 腿 `i≥1` 到预定索引但 `rank > entry_band` 或缺预测 | 未产生的剩余腿 `LEG_CANCELLED`；`hold_state` 保持 | A.6 #5 |
| `HELD` | `exit_tranches=1` 且 `rank > exit_rank` | **不进入任何退出状态**：当日直接按 `held` 发全量卖单；次日重新按 rank 判定 | A.6 #6 |
| `HELD` | `exit_tranches=2` 且 `rank > exit_rank` | `EXIT_PENDING`（冻结 A 腿目标） | A.6 #7 |
| `EXIT_PENDING` | A 腿被拒（零成交） | 保持 `EXIT_PENDING`（同 `leg_id` 次日重试） | A.6 #8 |
| `EXIT_PENDING` | A 腿累计达到 target | `PARTIAL_EXIT`（记录 `leg_a_completed_index`） | A.6 #9 |
| `PARTIAL_EXIT` | 索引 ≥ `leg_a_completed_index + k_exit` 且 B 腿卖空 | `EXIT_WAIT_ENTITLEMENT` 或 `CLOSED` | A.6 #10/#11 |
| `EXIT_WAIT_ENTITLEMENT` | 权益转为持仓且重新走退出流程至空仓 | `CLOSED` | A.6 #11 |
| 任意 | wrapper 显式回报被丢弃 | 该腿 `LEG_SUPPRESSED`，`hold_state` 不变 | A.6 #12 |

**A.5 资金：目标冻结 + 腿预算上限 + 不可预留**

1. **episode 首次总预算（`episode_target`）**：开箱日 D 的信号时点，
   取 `avail_D = account.available_cash`（与 v2 同源，`target_strategy.py:468`）
   与当日**截断到空槽后**的新候选数 `n_new`（v2 为 `candidates[:slots]`，
   `:465`、`:486`），冻结 `episode_target = avail_D / n_new`。
   这是**开仓日一次冻结**的账面额度，不是现金占用。
   `tranches=1` 时它恰好等于 v2 的单笔预算；`tranches>1` 时它是**分批版新增的
   总量约定**，不可宣称「沿用主档预算」。
2. **每条腿的目标与剩余额度**：`leg_target_i = episode_target × w_i`（`Σw_i = 1`），
   这是该腿的**目标金额**，也是**上限**。剩余额度
   `remaining_i = max(0, episode_target − Σ_{j<i} spent_cash_j)`，
   **`spent_cash` 必须按实际现金支出计**，即该批次 BUY `FILL` 的
   `-cash_delta`（成交额 + 佣金 + 过户费），**不得用成交名义额**
   （`cash_amount` 是含费预算，`account_runner.py:447-455` 用它反解整手；
   `cash_delta` 才是实际扣款，`account.py:376-379`）。
   混用会让 `remaining_i` 系统性偏大（少算了费用）。
   `remaining_i` 只用于**审计与报告**：它不构成任何可用现金，也不被预留。
   腿预算取 `min(leg_target_i, remaining_i, 该腿信号日的 available_cash)`。
3. **后续追加的资金来源**：**只来自该腿信号日的实际 `available_cash`**，
   不来自 `episode_target` 的剩余额度。若现金不足，该腿按比例缩减甚至整单被拒
   （core 逐单校验 `available_cash`，`account.py:365-366`），不向未来腿借、
   不向其他 episode 借。**这正是「冻结的是额度意图，不是现金」的含义。**
4. **两个时点必须分开**（这是 v2 主档的既有语义，也是本提案必须遵守的）：
   - **signal-time 预算层**：策略在 T 收盘只能读 T 日收盘 `AccountView`
     （`account_runner.py:1759` 用 `_build_account_view(state, market, trading_date)`）。
     此刻 T 日的卖单尚未执行（其执行日是 T+1 开盘，`:1784-1795` 排程、`:1747-1750` 执行），
     因此**策略不可能在 T 收盘预支 T+1 的卖出回款**。
   - **execute-time 账户层**：T+1 开盘先执行排程订单（`:1746-1750`），
     卖出回款此时才进入 `cash`/`available_cash`（`account.py:496-497`）。
     「先卖后买」是 core 在**执行时**的顺序（`:1339`），不是策略在 T 收盘能看到的现金。
   - 结论：A.5 的预算一律按 signal-time 的 `available_cash` 计算；
     不得写「卖出回款可当日用于新 episode」这类暗示策略可见未来的表述。
5. **同日多 episode 的优先级**：同一天可能同时有「续建腿」与「新建 episode 首腿」。
   core 按 `(*sells, *buys)` 的元组顺序逐单执行（`account_runner.py:1339-1356`）。
   分配规则两步，必须写死为：
   - **第一步（比例）**：对当日全部拟投金额 `total` 与 `avail` 比较，
     若 `total > avail` 则对**所有腿**乘同一 `scale = avail / total`
     （沿用 `batched_order_strategy.py:314-320` 的 `scale` 思路），
     保证不会「先到先得」挤掉后腿；记 `scaled_budget_ratio` 与 `scaled_episode_ids`。
   - **第二步（顺序）**：缩放后若因费用/整手/滑点仍使某单超支，core 逐单拒绝；
     此时元组顺序决定**谁被拒**：续建腿排在新建首腿之前。
   - 该两步规则是**新增的分配规则**（v2 无此问题），报告中必须单列
     缩放次数与因顺序被拒的次数。
6. **费用与整手余量**：`cash_amount` 是含费上限，core 用 `_budget_shares`
   反解整手（`account_runner.py:447-456`）。余量自然留在现金，
   **不回补上一腿、不转给其他 episode、不计入 `remaining_i` 的可用部分**。
7. **拒单 / 取消 / 退出时的释放**：不存在要释放的现金占用——只有成交才扣现金
   （`account.py:376-379`），被拒/未发/取消的腿不产生任何现金变化，
   后续腿仍从**当日实际** `available_cash` 取。因此「释放」在实现上是空操作；
   文档、日志与证据中**不得出现「已预留 X 元」**这种伪造。
8. **tranches=1**：无续建腿，也无同日多 episode 竞争（`n_new` 即全部候选），
   `episode_target` = 唯一一腿预算 = `avail_D / n_new` = v2 原式，逐日逐笔对齐
   （见 E 节第 1 条）。

**A.6 冻结的判定规则（每条一条，不再互相覆盖）**

| # | 场景 | 规则 |
|---|---|---|
| 1 | 首腿（i=0）`TERMINAL` 且 `REJECTED` | **取消全部剩余腿，删除 episode**，该 code 当日起可再次成为候选（= v2 次日自然重试）。**不设冷却、不设 `abandoned`** |
| 2 | 首腿 `PARTIAL`（filled>0） | 视为该腿结束；剩余腿照计划发出；`episode_target` 不补足 |
| 3 | 第 i≥1 腿 `REJECTED` | 不重试该腿，按计划推进下一腿；已建仓位保留 |
| 4 | 第 i≥1 腿 `PARTIAL` | 视为该腿结束，不补足、不重试 |
| 5 | 建仓期间 `rank > entry_band` 或缺预测 | 取消**尚未产生意图**的剩余腿（已 `LEG_QUEUED` 的订单不可撤，core 无撤单接口），保留已建仓位，按退出规则处理 |
| 6 | 退出触发 | **`exit_tranches=1`（退化臂）：严格等于 v2 的逐日重判——每个信号日重新看 `rank > exit_rank`，成立则发 `shares = int(account.positions[code].shares)`（**全部 held，不扣 `locked`**）；不冻结目标、不锁存、不记忆**。见下方 R3 |
| 7 | 退出触发（`exit_tranches=2`，**分批退出政策**） | 触发当日冻结 `exit_leg_a_target_shares`，定义见下方「50% 的定义」；该冻结是**新增政策**，不是 v2 语义 |
| 8 | 退出 A 腿 `REJECTED`（T+1 locked / 跌停 / 停牌） | 仅 `exit_tranches=2` 适用：同 `leg_id` 次日重试，`order_id` 重新生成；请求量按下方「唯一请求公式」重算 |
| 9 | 退出 A 腿 `filled_a ≥ target_total` | 记 `leg_a_completed_index`（**达到该条件的信号日索引**），B 腿最早索引 = `leg_a_completed_index + k_exit`。`target_total == 0` 时**不设该索引**，当日直接进 B 腿 |
| 10 | 退出 B 腿 | 卖 `min(held − locked, 全部剩余)`；被拒次日重试直到 `held == 0 and not occ` |
| 11 | `held == 0` 但 code 仍在占用集（送转权益未上市） | 不发票，进入 `EXIT_WAIT_ENTITLEMENT`；权益转为持仓后重新进入退出流程（重新判断 A/B，不复用旧 target） |
| 12 | E 日（终端协议接管） | 见 F.5：由 wrapper 显式回报哪些意图被接受/排队/压制，**不靠缺 `SUBMITTED` 推断** |
| 13 | 已排程但未成交的订单 | core 无撤单接口（`account_runner.py` 全文无 cancel）。「取消」只能理解为**不再产生后续腿的意图** |

**R3：单批退出必须严格沿原排名条件（这是退化门的一部分）**

v2 基线**没有任何退出状态**：`target_strategy.py:346-353` 每个信号日遍历
`account.positions`，当日 `rank > target_size + sell_buffer` 就发
`shares = int(account.positions[code].shares)`（`:363`、`:374`）——**是全部 `held`，
不是 `held − locked`**，可卖性交给 core 裁决（`apply_sell` 在
`shares > sellable` 时整单 `rejected(LOCKED_POSITION)`，`account.py:460-472`）。
次日若 rank 回到带内就不再卖。因此：

- `exit_tranches=1` 必须**逐日重判、无锁存、无记忆**，且**请求股数 = 全部 `held`**。
  两个反例都必须能被这条覆盖：
  1. **锁存反例**：T 日 rank=601 → 发全卖；T+1 该单因 T+1 锁定或跌停被拒；
     T+1 rank 回到 100。基线在 T+1 **不再卖**（rank 未超阈值），
     若新策略因「已进入 EXIT_PENDING」继续卖，退化失败。
  2. **股数反例**：`held=1500, locked=500`。基线发 1500 → core 整单拒绝
     （`1500 > sellable=1000`）。若新策略改发 `held − locked = 1000`，
     **会成交**，与基线行为不同 → 退化失败。
- 因此 `EXIT_PENDING` 这个状态**只在 `exit_tranches=2` 时存在**。
  `exit_tranches=1` 时退出不是状态，而是每日条件判断的结果。
- 「按可卖量截断」只属于 `exit_tranches=2` 的**新增退出政策**（见下），
  不能回灌到退化臂。

**（`exit_tranches=2`）50% 的定义与请求量刷新规则**（全部为新增政策，待冻结）：

记三个量，**单位一律是「股」**：

- `target_total` = 触发日冻结的 A 腿**目标股数**（写入账本，不再自 `held` 反推）；
- `filled_a` = A 腿**累计已成交股数**（`Σ FILL.trade.shares`，按 `fill_id` 去重）；
- `held` = 当日 `int(account.positions[code].shares)`（已上市持仓，不含未上市权益）。

**唯一请求公式**：`request = ((target_total − filled_a) // lot) * lot`，
再与当日可卖量封顶：`request = min(request, held − locked)`，且 `request > 0` 才发单。
**`remaining` 是 `target_total − filled_a`，不是 `min(target_total, held)`**——
后者漏扣已售：初始 `held=1500, target_total=700`，已 partial 卖 300（`filled_a=300`），
当日 `held=1200`，正确剩余 `700−300=400`；`min(700,1200)=700` 会**重复卖 300 股**。

- **判定分支顺序（`exit_tranches=2`，短路）**：
  1. `target_total == 0` → **不留 A 腿**，当日直接进 B 腿（见下方「不足两手」）；
  2. `filled_a ≥ target_total` → **A 腿完成**，记 `leg_a_completed_index`
     （达到该条件的信号日索引），B 腿最早索引 = `leg_a_completed_index + k_exit`；
  3. 否则（未达标）按唯一请求公式算 `request`：
     - `request > 0` → 发单，`hold_state` 保持 `EXIT_PENDING`；
     - `request == 0`（当日全部 locked / 不足一手）→ **不发单**，
       `hold_state` 保持 `EXIT_PENDING`，次日按同一公式重算
       （不记为 REJECTED、不推进任何索引）。
  即「已达标」与「未达标但不可卖」是**不同分支**，前者进 `PARTIAL_EXIT`，
  后者留在 `EXIT_PENDING`。

- **定义时点与基准**：触发日 T 的信号时点，`target_total = ((held // 2) // lot) * lot`，
  其中 `held` 是**当日已上市持仓**。**未上市送转权益不计入 `held`、不可当可卖量**
  （它不在 `positions` 里，只在 `unlisted_entitlements`）。
  该式是「触发日的一半」，**不是「实际始终卖出一半」**：后续 CA 会改变总股数，
  而 `target_total` 保持冻结。
- **CA 后的单位解释（单值规则）**：`target_total` 与 `filled_a` 冻结在
  **触发日的股份口径**上。若之后发生送转/缩股，**不按比例调整这两个数**，
  只让 `request` 受当日 `held − locked` 封顶。后果是「政策在 CA 后可能卖多于或少于
  新总股数的一半」——这是**显式接受的局限**，必须在报告里标注
  `target_stale_after_ca` 计数，不得宣称它是精确一半。
- **不足两手（单值方案）**：`target_total == 0` 时**在触发当日直接执行 B 腿**
  （请求 `held − locked` 的全量可卖），**不写 `B 腿最早索引`、不设
  `leg_a_completed_index`、不等待**。即「A 腿不存在」等价于 `k_exit` 被跳过。
  （`k_exit` 只在 A 腿真实有成交时才起算。）
- **部分成交**：core 无续撮机制，`PARTIAL` 的剩余部分不自动成交。
  A 腿的每次重试都按上面的**唯一请求公式**重算；`filled_a` 是累计值，
  所以重试天然只补差额，不会重复卖。
- **B 腿请求量**：`min(held − locked, 剩余全部)`；被拒次日重试，
  在 `held == 0 and not occ` 时终止。

### B. 与 v2 主档的兼容性

v2 主档事实：候选带前 100 名（`target_strategy.py:329`）、退出阈值
`target_size + sell_buffer` = 600（`:352`）、预算 `available_cash / len(candidates)`
（`:485-489`）、持仓 ≤ 10（`:78`、`:463`），且**只会新建持仓、从不给已有持仓加仓**
（`:446-449` 直接跳过 occupied）。

**B.1 必须分开的两件事**

| 维度 | 首腿 / 新建 episode | 续建腿（i ≥ 1） |
|---|---|---|
| 准入 | 与前 100 名等价（见 B.2 证明） | **基线不存在此概念**；本提案新增 `rank ≤ entry_band` 复核 |
| 预算 | `avail_D / n_new`（= v2 原式） | `episode_target × w_i`（冻结上限） |
| 等价性 | tranches=1 时完全退化 | 无法与基线比较，只能作为新自由度单独归因 |

因此 C 节**不能**写「候选带 10 全部继承 A」，只能写「新建 episode 的准入语义沿用
前 100 名（在默认无额外过滤下与前 10 名未占用集合相同）」；续建腿的资格复核是
**新增规则**，其对差异的贡献必须单列（统计 `cancelled_continuation_count`）。

**B.1b 分批臂是「政策包」，不是单一参数 N**

`tranches: 1 → 2` 同时引入**五项**已明确的新增规则，不能把结果归因于「批次数量」：

1. `episode_target` 的**开仓日冻结**（A.5 #1，v2 每日重算）；
2. 续建腿的 **`rank ≤ entry_band` 复核**（A.6 #5，v2 无续建）；
3. **同日多 episode 的现金竞争**与两步分配（A.5 #5，v2 无此竞争）；
4. 首腿被拒后的 **episode 删除**（A.6 #1，与 v2 次日自然重试等价，但仍需证明）；
5. `exit_tranches=2` 时的**退出锁存与目标冻结**（A.6 #7，v2 逐日重判）。

因此报告只能写「入场政策 / 退出政策 / 组合政策」的对照，并逐项列出上述
五个因素的触发计数；**不得**写成「N=2 的效应」。反过来说，只要 `tranches=1`
能与基线逐日逐笔对齐（E 第 1 门），就能证明这五项规则在该配置下**全部退化为
基线行为**——这仍然是必要的准入证据，只是不能用于把 `tranches=2` 的差异
单独归因于批次数。

**B.2 首腿等价证明（仅限新建）**

设占用数 `o`、空槽 `s = 10 − o`。v2 取「前 100 名中未占用的前 `s` 个」；
本提案取「前 10 名中未占用的全部」。设前 10 名中已占用 `h` 个，则前 10 名可选
`10 − h` 个。因 `o ≥ h`，故 `s = 10 − o ≤ 10 − h`，前 10 名的可选数恒 ≥ 空槽数，
两者都是「未占用名次最小的 s 个」→ 集合相同。

**前提（缺一失效）**：`strong_buy_threshold=0`、`min_edge=0`、
`buy_eligible_lookup=None`、`rank_universe_lookup=None`（`target_strategy.py:130-136`
默认值），且**占用集定义逐项一致**（含 `occupancy`）。任一过滤开启时，v2 的候选集被削减，
而 band=10 不带这些门槛，等价立即失效；此时本提案必须同步注入同样的过滤。

退化门里用**运行期断言**验证这条，而不是只靠推导：
逐日断言 `candidates_from_100[:slots] == candidates_from_10[:slots]`。

**B.3 退化配置（tranches=1）逐日逐笔复现 v2 主档的条件清单**

1. `tranches=1`、`exit_tranches=1`、`w=(1.0,)`。
2. `entry_band=10`（首腿）、`exit_rank=600`。
3. 策略自身的 `cash_reserve=0.0`（v2 无 reserve，`PortfolioConfig` 默认 0.0）。
4. 预算 = `available_cash / len(new_candidates)`，且 `new_candidates` 必须取**截断到空槽之后**的集合（v2 是 `candidates[:slots]` 再取 `len`，`target_strategy.py:465`、`:486`）；直接用未截断候选数会让分母偏大、单笔偏小。
5. 注入 `occupancy`：`occupied = positions ∪ occupancy.occupied_codes`。
6. 「无 episode 持仓」卖出分支：对 `account.positions` 中无 episode 的 code，
   按 `rank > exit_rank` 发全量卖单（跨折携带必需）。
7. 同一 `preds.npz`（`require_labels=False`）、同一 `CnnRawMarketDataProvider`、
   同一 `execution_calendar`/`evaluation_end`/`anchor_date`、
   同一 `cost_config_resolver`、`ExecutionConfig(final_liquidation="mark")`、同一 `ExitOnlyStrategy` 包裹。
8. 同一折表：`walkforward_folds_v2` 的 10 折。
9. **无冷却、无 `abandoned`**；首腿全拒 → 删 episode → 次日可重试。
10. 订单顺序：卖单按 code 升序、买单按名次升序（与 `target_strategy.py:362`、`:446` 一致）。
11. **退出必须逐日重判、无锁存**（A.6 #6）：每个信号日独立判断
    `rank > exit_rank`，成立则按当日 `held` 发全量卖单；**不得**因前一日发过卖单
    而在当日 rank 已回到带内时继续卖。`EXIT_PENDING` 状态在
    `exit_tranches=1` 下**不存在**。
12. **首腿 `episode_target` 必须等于 v2 当日单笔预算**：v2 每日重算
    `available_cash / len(candidates)`，而 A.5 #1 冻结开仓日的值。tranches=1 时
    冻结值只用于唯一一腿、且该腿就在开仓当日发出，所以两者相等；**但若首腿
    因故延后到次日发出（不应发生，须断言），冻结值将不等于 v2 当日预算**。
    退化门必须显式断言「首腿意图在开仓当日产生且 `LEG_QUEUED`」。
13. 状态由 `event_id` 幂等 + 权威 `post_state` 推导（A.2/A.3/A.4）。

任一条不满足时，差异必须归因到具体条款，不能记为「分批的效应」。

### C. 四臂实验设计（参数待冻结）

| 臂 | 名称 | 配置 | 对照的政策包 |
|---|---|---|---|
| A | `baseline_v2` | v2 主档原样（`CnnTargetOrderStrategy`） | 唯一基线 |
| B | `buy_policy` | `tranches=2, w=(0.5,0.5), k=3`，`exit_tranches=1`（逐日重判）、`exit_rank=600` | 入场政策（B.1b 的 1–4 项） |
| C | `sell_policy` | `tranches=1`，`exit_tranches=2, k_exit=3`、`exit_rank=600` | 退出政策（B.1b 的第 5 项） |
| D | `combined_policy` | `tranches=2, k=3` + `exit_tranches=2, k_exit=3` | 组合政策 |

**命名与归因纪律**：三臂各自是**一个政策包**，不是「N 从 1 变成 2」。
B 臂同时包含「`episode_target` 开仓日冻结 + 续建 rank 复核 + 同日现金竞争 +
首腿拒单删 episode」四项新增规则；C 臂包含「退出目标冻结 + 锁存 + 请求量刷新」。
报告必须按 B.1b 的五项逐项给出触发计数，**不得**写「批次数的效应」。
这与「`tranches=1` 必须退化」并不矛盾：退化门证明的是这些规则在 N=1 时
不产生行为差异，而不是证明 N=2 的差异只来自批次数。

**首轮候选值（明确标注待冻结，不是既定参数）：**

- 两批、等权 50/50。理由：三批在 `episode_target` 偏小时更容易被最低佣金下限绑定；
  等权避免 `front/back` 引入「信号衰减方向」这一未验证假设。
- `k=3` 交易日。理由：与 H=10 的标签窗同量级，且不越过信号有效期；
  这是**先验选择**，不是从收益反推。
- `exit k=3`，同上。
- 新建 episode 的准入沿用 A 臂语义（前 100 名；实现上用 band=10 作等价代理，
  见 B.2 及其前提）；退出 600、上限 10、`cash_reserve=0` 同 A 臂。
  **续建腿（i≥1）的 `rank ≤ entry_band` 复核是新增规则，不是继承**，
  其触发次数（`cancelled_continuation_count`）必须单列。

**明确不做**：不扩网格；不混入择时/止损/改退出阈值；不改候选顺序；不做补位带。

**必须澄清的一条历史混淆**：`staged_policy_sweep.build_grid()`（`staged_policy_sweep.py:74-87`）
的 16 档是 `N × k × weight`；被「重新解释为 1 维退出阈值扫描」的是另一套
`TARGET_SIZE_GRID × SELL_BUFFER_GRID` = 6×3 = 18 点（`walkforward_eval.py:139-140`）
的 `target_size × sell_buffer` 网格。两者不是同一个东西，不能拿后者的结论否定前者。

**选参纪律（区分「预先固定的比较」与「事后择优」）**：

- **预先固定四臂参数并同时报告全部四臂，本身不是 test 上的选择行为**。
  选择行为是：看到结果后挑策略、改参数、或按结果决定是否继续。
  本提案要求的是前者，因此不需要为「公平性」额外保留一个未消费窗口。
- 需要额外披露的是**重复开发**：v2 的 10 个 test 窗已经用于 v2 验收，
  在同一批窗口上再比较策略臂，构成对同一数据的多次使用；
  结论必须标为**机制探索**，不进入验收判据，也不声称「样本外」。
- 若必须做参数选择（而不是固定比较）：唯一严格早于最早 test 的窗口是
  F1 val（2020-04-01~2020-09-30）；但 v2 预注册已披露其被 cap 选择消费过
  （`walkforward_prereg_v2_20261109.md` §「开发期已知消费」），二次消费必须同时披露。
- 后折 val 用于早期 test 的全局选参一律禁止（除 F1 外，各折 val 与更早折 test 逐位相同）。

### D. 排期与依赖

| 阶段 | 内容 | 依赖 | 并行边界 | 估算 |
|---|---|---|---|---|
| 0 | 设计审计 + 本 note | — | — | 已完成 |
| 1 | 策略实现：三轴状态（计划/订单/成交）+ 权威持仓推导 + 预算冻结 + `occupancy` 注入 + 无 episode 卖出分支 + 跨折进度保留 | 0 | 可与 v2 训练并行（纯代码） | 待估（约 2 天量级，不为承诺） |
| 2 | 注入点：`runner.py` 增加策略工厂与 observer **扇出**（`runner.py:308/327-352`、`:387`），并把 wrapper 的 accept/queue/suppress 显式回报 | 0 | 可与训练并行 | 半天量级 |
| 3 | 证据落盘：`ExecutionUpdate` 原样（含 `event_id`/`sequence_no`/`active_orders`）+ `OrderResult`；按 `(order_id, side, instrument_id)` 建对账索引（`trades.parquet` 无 id，`io/store.py:35-53`） | 2 | 可并行 | 半天量级 |
| 4 | 单测：三轴推进 / 拒单 / partial / 退出重试 / 10 槽 / occupancy / 终端覆盖 | 1、2 | 可并行（CPU，无大文件） | 半天量级 |
| 5 | **第一门**：退化逐日逐笔复现（单折） | 3、4 | **需独占资源**（判据见下） | 待首个端点实测后给预算 |
| 6 | 四臂 × 10 折 | 5 | 串行 | **待测**：目前只有后复权 + 标签耦合 16 档共 83 s 的实测（`logs/walkforward/F1/staged_backtest.json` 的 `elapsed_seconds`），raw+CA 口径无依据 |
| 7 | 四臂 × 连续账户 | 6 | 串行 | 待测 |
| 8 | 报告（逐折列示） | 6、7 | — | 半天量级 |

**资源门（不以「GPU 空闲」为准）**：

- 回测是 CPU/内存任务，GPU 是否空闲不是充分条件。判据是：可用物理内存 ≥ 4 GB
  且无其他 parquet 重读进程；启动前记录采样值。
- 实测 2026-11-09 23:00 可用内存 1.47 GB（v2 训练在跑 F5）。该状态下不得启动任何回测。
- 产物写独立目录（如 `logs/batched_v2/`）。注意 `FROZEN_PATH_PREFIXES` 当前只覆盖
  `logs/walkforward_d0*`、`logs/KEEP`（`run_fingerprint.py:65-71`），
  **`walkforward_v2*` 不在保护名单内**，因此「不写 v2 目录」必须靠实现自律 +
  输出根显式断言，不能假定有写保护兜底。

### E. 验收门（分阶段）

1. **第一门（退化复现）**：`tranches=1`、`exit_tranches=1` 在同一折、同一 preds、
   同一执行上下文下，与 A 臂**逐日 NAV 逐位一致**、
   **逐笔成交（instrument/side/shares/price/fee）一致**；
   逐日断言 B.2 的候选集等价；逐日断言退出判定等价（同一天是否发卖单、股数相同）。
   偏差必须先归因到 B.3 的某一条。
2. **第二门（同口径四臂）**：同 preds、同窗口、同费用 resolver、同基准
   （`000300.SH`，242 天口径，`walkforward_eval.py:166`、`:172`）。
   逐折给出 annualized / excess / peak_holdings / turnover /
   买入笔数 / 卖出笔数，以及 B.1b 五项规则的触发计数
   （`frozen_target_days`、`cancelled_continuation_count`、`scaled_budget_ratio`、
   `episode_deleted_after_reject`、`exit_lock_days`）。
3. **第三门（占用并集）**：全程 `ExecutionOccupancy.occupied_codes` 的并集 ≤ 10
   （不是 `n_held + n_unlisted` 相加）。逐日复核，任一交易日 > 10 即 FAIL 并列日期。
   必须覆盖：跨折携带的遗留持仓、E 日期末、buffer 期。
4. **第四门（成本单列）**：买入笔数 / 卖出笔数 / 佣金合计 / 最低佣金绑定笔数
   （`amount × rate < min_commission`）/ 换手。**不得先验断言「安全」**——
   绑定笔数只能实测。
5. **第五门（证据对账，两层，禁止跨层推断身份）**：

   `trades.parquet` 不含 `order_id`/`episode_id`/`fill_id`（`io/store.py:35-53`），
   因此**不可能从 parquet 还原订单映射**，也不能声称做到了。对账必须分两层：

   **层 1（有 ID，一对一对账）**：旁路 ledger（`ExecutionUpdate` + `OrderResult`）
   内部自洽：
   - 每个 `order_id` 在**已有 `OrderResult`** 时，去重后**恰好一条 `TERMINAL`**
     （`event_id`/`sequence_no` 去重）。「至多一条」过松，会放过「TERMINAL 全部丢失」；
   - **只有明确列在 `result_provenance["pending_orders"]` 且尚无 `OrderResult` 的订单**
     允许 0 条 `TERMINAL`（窗口截断，`account_runner.py:1821-1830`）；
   - **不要求每个 `TERMINAL` 之前都有 `SUBMITTED`**：尾日订单可只发
     `TERMINAL(rejected, no_next_trading_day)`（`account_runner.py:1410-1436`）；
   - 同一 `(order_id, side, instrument_id)` 下
     `Σ FILL.trade.shares`（按 `fill_id` 去重）= `OrderResult.filled_shares`；
   - 买入侧 `Σ -cash_delta` = 该订单的成交额 + 佣金 + 过户费；卖出侧 `Σ cash_delta` 同构。

   **层 2（无 ID，多重集计数）**：把旁路 ledger 记录**投影**为
   `trades.parquet` 的字段元组（`signal_time, execution_time, instrument_id, side,
   shares, base_price, execution_price, amount, commission, stamp_tax, transfer_fee,
   slippage_cost, participation, status, reason`），然后按**完整记录的多重集
   （含重复计数）** 与 parquet 全量逐条核对：多重集必须**完全相等**。
   - **证据来源必须是 core 结果里的原始 `TradeEvent` 全记录**：仅靠
     `ExecutionUpdate.FILL` 与 `OrderResult` **无法恢复未成交事件的 15 个字段**
     （`SKIPPED` / `LOCKED` / `REJECTED` / `ZERO_LOT` 等只存在于 `result.trades`，
     `account_runner.py:757-764`、`:986-1001`、`:1406-1407`）。
     因此实现必须**采集 `result.trades` 的原始 `TradeEvent`**（可与 observer 输出
     交叉校验），再**按 `status` 分层**（成交类 vs 跳过/锁定类）各自投影成多重集
     与 parquet 同 status 分层比对。
   - **不能用 `(side, instrument_id, execution_time)` 唯一化的方式匹配**：
     同一码同方向同开盘可以有多张订单（分批、同日多 episode），该键不唯一；
   - 层 2 只验证「字段级事件一致」，**不声称**能还原哪个 parquet 行属于哪个 `order_id`。

   **自动卖出**：`ExitOnlyStrategy` 生成的 SELL 与终端清算
   `{run_id}:liquidation:*`（`account_runner.py:949`、`:993`）在层 1 里由
   **observer/wrapper 来源**识别（它们有 `order_id` 但 `episode_id=None`），
   归入「系统自动卖出」分类，**不得记入任何 episode 腿**；这一识别发生在层 1，
   不依赖 parquet（parquet 无 ID，无法用于此判断）。
6. **门禁不解除**：`dividend_tax_status="pretax"`、
   `formal_execution_gate_passed=False`、`st_verification="unverifiable"`
   三条不因分批解除（`walkforward_prereg_v2_20261109.md` §7.2）。
7. **五条契约测试（尚未实现、尚未执行，仅作为验收前置要求记录）**。
   以下五条各对应一次已确认的设计错误，实现后必须逐条通过，
   **未执行前不得写成「已验证」**：
   - **C1 类型契约**：策略回调内 `account.positions[code].shares` 可用；
     观察者回调内 `post_state.positions[code]` 是数值，写成 `.shares` 必须
     在测试中触发 `AttributeError`（证明该路径被覆盖），实现侧用 `int(...)`。
   - **C2 单批卖股数**：`held=1500, locked=500`、`rank>exit_rank`，
     `exit_tranches=1` 时请求必须为 **1500**（整单被 core 拒 `LOCKED_POSITION`），
     **不是** 1000；同一场景下基线 A 臂的成交/NAV 逐位一致。
   - **C3 剩余目标扣减**：`held=1500`、`target_total=700`、已成交 300、
     当日 `held=1200` 时，A 腿下一次请求必须为 **400**（不是 700），
     且多次重试后 `filled_a` 不超过 `target_total`；`target_total==0` 时
     当日直接进 B 腿且不存在 `leg_a_completed_index`。
   - **C4 证据对账**：构造「同码同方向同开盘多张订单」的场景，
     层 1 按 `order_id` 一对一对账通过；层 2 以完整字段记录的多重集相等通过
     （不允许用 `(side, code, execution_time)` 唯一化匹配）；
     再构造「故意丢失一条 TERMINAL」，层 1 必须 FAIL。
     另构造 `pending` 中无 `OrderResult` 的订单，允许 0 条 TERMINAL 且不 FAIL。
   - **C5 层 2 证据来源**：确认旁路采集的是 `result.trades` 的**原始 `TradeEvent`
     全记录**（含 `SKIPPED`/`LOCKED`/`REJECTED` 等非成交事件），
     并验证「仅用 FILL + OrderResult」在该场景下**无法**通过层 2
     （即测试必须先证明数据源不足会失败，再接上 `result.trades` 通过）；
     比对时按 `status` 分层投影多重集，与 parquet 同 status 分层比对。

### F. 风险与已知陷阱

1. **发单 ≠ 成交**（最高优先）。旧实现两处都在发单时推进（`:226`、`:343`）。
   改为回报驱动后，`PARTIAL` 不等于「完成腿目标」，`REJECTED` 等于零成交。
2. **`ExecutionUpdate` 没有 `filled_shares`**：FILL 阶段取 `trade.shares`，
   以 `fill_id` 幂等；TERMINAL 只带 `order_status`/`reason`。
   **不能断言「每个 TERMINAL 之前必有 SUBMITTED」**：尾日订单在
   `_emit_no_next_day_orders`（`account_runner.py:1410-1436`）只发
   `TERMINAL(rejected, no_next_trading_day)`，没有 SUBMITTED，这是合法路径。
   正确断言（与 E 第 5 门层 1 一致）：**已有 `OrderResult` 的订单去重后恰好一条
   `TERMINAL`；只有列在 `pending_orders` 且无 `OrderResult` 的订单允许 0 条**；
   `SUBMITTED` 一旦出现必在同 `order_id` 的 `TERMINAL` 之前。
   写成「至多一条」会放过 TERMINAL 全丢的情况。
3. **core 无撤单接口**（`account_runner.py` 全文无 cancel）。已排程订单不能取消；
   「取消」只能是不产生后续腿的意图。跨信号日的 pending 订单会照常执行。
4. **同日多单的现金竞争**：每笔买入独立按 `available_cash` 校验
   （`account.py:365-366`），超支整单拒绝。策略必须靠元组顺序 + 比例缩放，
   不能声称已预留。
5. **终端协议优先，且必须显式上报**：`ExitOnlyStrategy`
   （`execution_audit.py:65-96`）在 E 日**不仅丢弃 inner 的 BUY，还用
   `OrderIntent(code, SELL, shares=position.shares)` 替换整个 inner 输出**
   （`:84-85`），E 之后不再调 inner。因此：

   - **不能靠「没有 `SUBMITTED`」推断被压制**：T 收盘产生、T+1 才执行的订单
     在 T 收盘是 `LEG_QUEUED`（SNAPSHOT 的 `active_orders` 可见，
     `account_runner.py:175-180`、`:1812-1817`），与「被 wrapper 丢弃」在
     观察面上无法区分。新增 wrapper 必须在**调用 inner 的同一次回调里**
     显式报告：哪些 inner 意图被 accept（→ 排队）、哪些被 suppressed（→ 丢弃）、
     哪些被替换（→ 终端全卖）。
   - **终端系统自动卖出的 `order_id` 是未知的**：`{run_id}:liquidation:*`
     （`:949`、`:993`）与 `ExitOnlyStrategy` 生成的 SELL 都不属于任何 episode 腿，
     必须路由到「系统自动卖出」分类，**不得**记入原腿成交，也不得忽略其真实卖出。
   - buffer 期卖出不由分批逻辑产生，主比较期与 buffer 收益必须分开
     （runner 已有 `buffer_evaluation`，`runner.py:394-416`）。
   - **不得为「做完批次」而延长 test 窗**。
6. **observer 扇出与幂等键**：`runner.py:387` 当前只传一个 observer
   （`occupancy`，`:326`）。分批需要同时消费成交回报，必须改成扇出：
   - **顺序**：`occupancy.on_update` 先于分批状态 `on_update`；占用集决定
     当日候选资格，且它只读 `post_state`（`occupancy.py:29-35`）。
   - **幂等键是全事件 `event_id` / `sequence_no`**（`account_runner.py:183-190`
     每次回调都递增并生成唯一 `event_id`）。
     **不能按 `(order_id, fill_id, phase)` 去重**：所有 SNAPSHOT 的
     `order_id`/`fill_id` 都是 `None`（`:1742-1743`、`:1814-1815`），且每个交易日
     有两次 SNAPSHOT（开盘前 `:1740-1745`、收盘后 `:1812-1817`）；
     用该三元组会把同日快照全部压成一条，`occupancy` 将**漏掉送转权益变化**。
   - **`occupancy` 不额外加去重**：它是 `post_state` 的纯投影，需要看到每一个
     不同的 SNAPSHOT；给它加会跳过状态更新的规则是错的。
   - **FILL 的经济累计另按 `fill_id` 去重**（第二层键，不是全事件键）。
   - **失败隔离**：分批观察者抛错必须向上传播（不得吞掉），否则状态与成交脱钩。
   - **旁路证据**：观察者收到的 `ExecutionUpdate` 原样落盘（含 `event_id`、
     `sequence_no`、`active_orders`），便于事后重放与对账。
   这是 `runner.py` 的**新增注入点**，不改 core、不改 pinned 文件；A 臂（v2 主档）
   仍走单 observer 路径，行为不变。
7. **最低佣金**：`max(amount×rate, min_commission)`（`policies/cost.py:28`）。
   在「佣金万2 + 最低 5 元」假设下，单笔成交额低于 25,000 元即被下限绑定；
   该门槛随费率与下限变化，不是常数。`actual` 口径的预算不是恒定 `NAV/10`，
   所以不能凭「100 万本金」先验断言每笔金额安全。
8. **写成「分批必然增加笔数/换手」是不成立的**：拒单与取消都可能使实际成交笔数
   少于基线；把一笔拆成两笔也不改变总名义成交额。只有「佣金下限被绑定」与
   「滑点/容量分笔」才可能让费用方向确定变差。
9. **「收益改善 < 1 pp 就归为成本噪声」不是证据**：那是 D0 预注册 §10 的机制判读
   （`walkforward_prereg_20261101.md:336-337`），预先写入的启发式；v2 不继承该阈值，
   引用时必须标为判读而非实证。
10. **旧 D0 分批结果只能作存在性证据**：`logs/walkforward/staged_summary.json` 的
    邻域判据最大极差 15.87 pp（> 15 pp），且来自标签耦合窗口，与 v2 完整日历不可比。
11. **不是「执行链路一条都不能复用」**：应复用 raw provider、公司行动账务、
    历史费率、`quantity_rules`、core、终端协议；pinned 只禁改不禁用。
    唯一需新增的是策略注入点与 observer 组合。
12. **跨折携带必须保留进度，而不只是「无 episode 卖出分支」**：连续账户会把
    持仓带入下一折；若只补卖出分支，续建腿与半退出进度会丢失，表现为
    「凭空清仓」或「重新从 0 建仓」。因此跨折时必须保留（或按显式规则重建）
    `legs`/`ledger`/`episode_target`/`leg_id` 与幂等键；重建规则必须写入证据，
    不允许默认重置。

## Alternatives considered

| 备选 | 落败原因 |
|---|---|
| **直接复用 `staged_order_strategy` 三件套** | 它们的窗口/信号契约是「带文件 SHA 的 signal Parquet + 五槽 + `rank≤5`/`rank≥11` + 硬编码 0/3/6」（`prereg_20261101.md` §8.1），`preds.npz` 喂不进去；且修改这些文件会破坏 `prefix_attestor.py:26-31` 的 pin。**调用其思想可以，复用其实现不行** |
| **直接复用 `batched_order_strategy.py` 原样** | 缺 `occupancy`、缺 `actual` 口径、卖出只覆盖有 episode 的持仓、状态在发单时推进、`abandoned` 占名额。五项都会让退化门失败 |
| **在 `target_strategy.py` 里加 `tranches`** | v2 主档是验收基线；该文件以「禁影子账户、无状态」为设计口径（`:60`）。加状态等于改架构，并让已冻结的 v2 产物不可对照 |
| **新写独立策略文件** | 与「在原文件补能力」相比会重复权重/日程逻辑；**但原文件同时服务 D0 语义**（`staged_policy_sweep.py` 的 16 档产物），改动它会破坏 D0 分批产物的可复现性。取舍见 Consequences：本提案把落点判为工程决策，约束只有「D0 产物必须仍可复现」与「v2 主档默认行为不变」 |
| **每日按权重定投加仓** | 引入「持有越久仓位越重」，与 v2 等权目标持仓语义冲突 |
| **把退出阈值也一起调** | 与「分批」耦合，无法归因；阈值已由 v2 邻域判据单独覆盖（§6.1） |
| **扩成 16 档 `N×k×weight` 网格** | 与本次要回答的问题无关，且四臂已足够分离「只买/只卖/都分」；不是因为它「已被证伪」——被重解释的是另一套 18 点 `target_size×sell_buffer` 网格 |
| **用 F2–F10 的 val 选参数** | 除 F1 外各折 val 与更早折 test 逐位相同（v2 §4.2 已裁定），属 test 数据进入选参 |
| **用后复权 + `force` 链路跑四臂** | 同时改变价格基准与终值口径，与 `raw + mark` 不同源，四臂会在两个维度同时失配 |
| **无成交回报时降级为「发单即推进」** | 回报 API 已经存在（`order.py:47-48`、`execution_feedback.py:58-64`），唯一缺口是 `runner.py` 的策略工厂与 observer 组合。把可修的工程缺口写成业务降级，会让状态与成交脱钩 |

## Consequences

- 三轴（计划 / 订单 / 成交）+ 权威 `post_state` 把原设计的两个内部冲突消掉：
  ① 预算不再同时依赖 NAV 与 `available_cash`（A.5 改为 signal-time 单层）；
  ② 持仓不再由发单计数或成交账本推断（A.3/A.4）。
- `tranches=1, exit_tranches=1` 通过 B.3 的 13 条可在逐日 NAV、逐笔成交与
  逐日退出判定上复现 v2 主档；这是四臂的准入条件。**但退化成立不等于
  「N=2 的差异只来自批次数」**：分批臂是政策包（B.1b 五项），必须逐项报计数。
- 四臂比较是**机制探索**，不是样本外结论：v2 的 10 个 test 窗已用于验收，
  在同一批窗口上再比较策略臂构成重复使用。正式验收只能等 2026-09-30 之后的新数据。
- 「预先固定四臂并全部报告」不等于「在 test 上选择」；选择行为是事后挑策略、
  改参数或按结果决定去留。本提案只做前者。
- 续建腿、同日现金竞争、退出锁存都是**基线不存在的新自由度**，报告中必须逐项单列。
- `abandoned` 与冷却被删除，会改变「全被拒」场景的行为（重新尝试新标的）；
  该变更是**为了与基线一致**，必须由退化门证明，而不是靠论证。
- **逐笔对账证据不是可选项**：`trades.parquet` 无 `order_id`/`episode_id`/`fill_id`
  （`io/store.py:35-53`），不保留旁路证据就无法证明状态与成交一致。
  这是实现的正确性要求，格式由工程负责人在既定授权内决定，不需要用户批准。
- 实现落点、observer 扇出细节、证据格式属工程决策，由工程负责人在既定授权内收敛；
  不再作为「待用户裁决」项罗列。
- 排期中的时间估算除「设计审计已完成」外均标为待测：目前唯一的耗时证据是后复权
  标签耦合 16 档共 83 s（`logs/walkforward/F1/staged_backtest.json`），raw + CA
  口径没有实测，不做承诺。

## Open questions（仅列需要用户裁决的点）

1. **是否启动该实验**，并接受它的定位是「机制探索、不进入验收判据」（在 2026-09-30
   之后的新数据可用前）。
2. **是否允许把 F1 val 二次消费**用于策略层选参（v2 已用它选过 cap）；
   默认答案是不允许，四臂参数直接冻结。

（原先列出的「是否接受旁路证据产物」已撤销：既然 `trades.parquet` 默认不带订单标识，
可对账证据是合格实现的必要条件，不是可选项；其格式由工程负责人决定。）
