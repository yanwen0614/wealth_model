# Agent Note: 分批买入 / 分批卖出（v2 主档口径）的建模与排期提案

Status: proposed — 尚未冻结，需用户裁决后才能实施；本提案未修改任何代码，结论全部来自只读审计

## Problem

仓库里已经有两套「分批」实现，但它们都不能直接用于当前 v2 主档：

1. `backtest/cnn_adapter/staged_order_strategy.py`（+ `staged_allocation.py` /
   `staged_candidate_runner.py`）是 W1/W2 单窗链路，五槽预算、买入带硬编码
   `rank ≤ 5`、退出 `rank ≥ 11`、批次日程硬编码 0/3/6 交易日
   （`staged_order_strategy.py:27-28`、`:383-395`；`staged_allocation.py:141-145`
   的 `initial_cash / 5`）。**退出不能分批**（`_exit_sell_orders` 一次卖全部可卖量）。
   更关键的是其中 14 个文件被 `backtest/cnn_adapter/w1_prefix/prefix_attestor.py:26-31`
   的源码 SHA pin 覆盖（故意保留的红项），**不可修改**：除 staged 三件套外，
   `historical_costs.py`、`quantity_rules.py`、`ca/raw_market_provider.py`、
   `staged_execution_bridge.py` 等也在清单内。这意味着**费用解析器与原始价提供者也
   不能动**，分批实现只能新增策略层文件。`batched_order_strategy.py` 不在该清单内。

2. `backtest/cnn_adapter/batched_order_strategy.py` 是 2026-11-01 为 D0 预注册 §8
   写的并行实现（`docs/research/walkforward_prereg_20261101.md` §8），它能做 N 批买入
   与最多 2 批卖出，但**口径是 D0 的旧链路**：走 `CnnMarketDataProvider`（后复权价）、
   `final_liquidation="force"`、D0 折表、以及 **`require_labels=True` 的标签耦合 preds**
   （`scripts/research/staged_policy_sweep.py:64`、`:209-213`、`:135`、`:142`）。

当前 v2 主档（`docs/research/walkforward_prereg_v2_20261109.md`）是另一套东西：
原始价 + 公司行动 + 未上市送转权益占位 + `final_liquidation="mark"` + 完整日历推理
（`require_labels=False`）。因此**旧分批产物与 v2 主档不可比**，且没有任何一条现成
代码路径能在 v2 口径下做分批。

本提案要回答的是：**如何在不动 v2 主档、不改 pinned 文件、不重训模型的前提下，
把分批买入/卖出做成可执行、可退化复现、可四臂比较的一个受控实验。**

### 审计发现（组件 → 当前行为 → 与 v2 主档的差异）

| # | 组件 | 当前行为（文件:行号） | 与 v2 主档的差异 |
|---|---|---|---|
| 1 | `BatchedOrderStrategy` 状态 | 每个 code 一个 `_EpisodeState`：`next_tranche` / `last_issue_index` / `exiting` / `exit_start_index` / `first_exit_done`（`batched_order_strategy.py:124-134`） | v2 的 `CnnTargetOrderStrategy` **无任何状态**，持仓/现金只读 `AccountView`（`target_strategy.py:60` 口径声明） |
| 2 | 批次推进时机 | `episode.next_tranche += 1` 在**发出订单时**执行（`:224-226`）；`episode.first_exit_done = True` 也在**发单时**置位（`:343`）。成交与否由 core 事后裁决 | **这是本提案审查的关键点**：状态机记的是「发过单」而不是「成交过」 |
| 3 | 批次日程 | `index == start_index + next_tranche * interval`（`:217-218`），`index` 是 **`available_dates` 排名序号**，不是自然交易日 | 完整日历下两者等价；标签耦合 preds 有缺日（实测 F1：108 天 vs 完整日历 119 天）时 `interval` 会漂移 |
| 4 | 缺日处理 | 若策略在预定的 `index` 未被调用，条件不成立，**该批次永久丢失且无补发**（已实测：跳过 index=3 后 1/3 批次再未发出，`next_tranche` 停在 1） | 引擎按 `rebalance_frequency=1` 每个信号日都回调（`backtest_core/engine/account_runner.py:1754-1765`），当前不触发；但 `maintenance_dates` / 频率>1 会触发 |
| 5 | 预算公式 | 第 i 批 = `NAV / max_holdings × w_i`（`:298-312`），再按 `可用现金 × (1 − cash_reserve)` 整体缩放（`:314-317`），`cash_reserve` 默认 0.005 | v2 默认 `budget = available_cash / len(candidates)`（`target_strategy.py:486-489`）。两者在满仓现金紧张时差异最大：前者给 `NAV/10` 封顶 `cash×0.995`，后者给 `cash/slots` |
| 6 | 买入带 | `entry_band` 默认 10，且构造期强制 `entry_band ≤ max_holdings`（`:99-100`），`entry_band=100` 直接 `ValueError`（已实测） | v2 买入带是前 **100** 名（`target_strategy.py:329` `order_list[:target_size]`）。数值上两者买到的集合相同（见 B 节推导），但构造期会拒绝 100 这个值 |
| 7 | 退出阈值 | `exit_rank` 默认 20（`batched_order_strategy.py:81`） | v2 是 `rank > target_size + sell_buffer = 600`（`target_strategy.py:352`）。`exit_rank=600` 可通过校验（已实测） |
| 8 | 卖单覆盖范围 | 只遍历 `self._episodes`（`:204`），**没有 episode 的持仓永远不会被这份策略卖出** | v2 的 `_sell_orders` 遍历 `account.positions`（`target_strategy.py:347`），对任何持仓都生效。跨折携带 / 连续账户会直接暴露该差异 |
| 9 | 名额占用 | `occupied = 正持仓 ∪ locked ∪ self._episodes`（`:268-272`），**不含未上市送转权益**；构造函数没有 `occupancy` 参数（已实测 `inspect.signature`） | v2 通过 `ExecutionOccupancy`（`occupancy.py:19-35`）把 `unlisted_entitlements` 并进名额（`runner.py:326`、`target_strategy.py:407-418`）。这是 F8 实测 11 只持仓的直接成因，不补回会重犯 |
| 10 | 预算分母 | 与候选家数无关（`NAV/10 × w`） | v2 `actual` 口径下被门槛/股票池跳过的槽位份额会分摊给实际成交者（`target_strategy.py:446-465`、`:485-489`） |
| 11 | 最低佣金 | 由 core 计：`max(amount × rate, min_commission)`（`backtest_core/policies/cost.py:28`），`min_commission=5.0`（`config.py:160`） | 与 v2 同源，**不是差异**；但多批小单会把 5 元从「不绑定」推到「绑定」（实测阈值 ≈ 25,000 元/笔，见 F 节） |
| 12 | 部分成交 / 涨跌停 / 停牌 / 零手 | 全部由 core 裁决：零手 `SKIPPED(ZERO_LOT)`、涨停 `SKIPPED/LOCKED(LIMIT_UP)`、容量 `PARTIAL(CAPACITY_EXCEEDED)`（`account_runner.py:715-833`、`:334-350`），策略侧只发 `cash_amount` 预算 | 与 v2 同源（`target_strategy.py:56-59` 口径声明） |
| 13 | 卖出被 T+1 锁定 | 卖单以 `held` 全量发出；`apply_sell` 在 `shares > sellable` 时**整单拒绝**（`backtest_core/engine/account.py:461-472`） | 与 v2 同源；但分批卖出的 `first_exit_done` 已在发单时置位 → 首个半仓单被拒后不会重试半仓，而是到 `exit_interval` 后直接全卖 |
| 14 | 失败后重开 | 全部批次发完仍无持仓 → `abandoned`，且 **abandoned 代码继续占用名额**（`:282`），必须先跌出 `entry_band` 才释放（`:277-280`） | v2 无此概念。已实测：10 只全被拒时 `occupied` 长期维持 10，策略完全停止买入 |
| 15 | 旧 sweep 折表 | `staged_policy_sweep.py:64` 用 `walkforward_folds.get_fold`（**D0 8 折**） | v2 是 `walkforward_folds_v2` 10 折（`walkforward_folds_v2.py:53-64`） |
| 16 | 旧 sweep 价格/清算 | `CnnMarketDataProvider` + `final_liquidation="force"`（`staged_policy_sweep.py:135`、`:142`） | v2 是 `CnnRawMarketDataProvider` + `final_liquidation="mark"` + 3 日 buffer（`walkforward_eval.py:468`、`:616-629`） |
| 17 | 旧 sweep 输入 | 读 `logs/walkforward/{fold}/preds.npz`（标签耦合，F1 108 天） | v2 读 `logs/walkforward_v2_fullcalendar/{fold}/preds.npz`（`require_labels=False`，F1 声明窗 119 天） |
| 18 | staged 三件套的窗口约束 | `WindowDefinition` 要求 `evaluation_end` 之后**恰好 3 个** buffer 交易日（`staged_candidate_runner.py:212-213`），`ExecutionConfig(final_liquidation="mark")`（`:740`），`PortfolioConfig(top_n=10)`（`:752`） | 与 v2 的终值口径接近，但**信号源必须是带文件 SHA pin 的 Parquet**（`staged_order_strategy.py` 需 `status`/`buy_eligible`），`preds.npz` 喂不进去 |

结论：**能复用的只有「分批语义」本身**（权重表、批次调度、退出分批的思想），
**执行链路一条都不能复用**。`batched_order_strategy.py` 是最接近的骨架，但它缺
3 件 v2 必需能力：`occupancy` 注入、`actual` 预算口径、无 episode 持仓的卖出覆盖。

## Proposal

### A. 单证券持仓 episode 状态机（本提案的核心定义）

一个 code 从「首次买入」到「清仓后重新买入」是一个 episode。状态必须区分
**发单（ISSUED）** 与 **成交（HELD）**——这是现有实现最大的语义缺口（发现 #2）。

```mermaid
stateDiagram-v2
    [*] --> CANDIDATE: rank ≤ entry_band 且不在占用集
    CANDIDATE --> ISSUED_T0: 发第 0 批买单（T 日收盘）
    ISSUED_T0 --> HELD: T+1 开盘成交（filled_shares > 0）
    ISSUED_T0 --> ABANDONED: T+1 全拒（零手/涨停/停牌/现金不足）
    HELD --> ISSUED_T1: D+k 且 rank 仍 ≤ entry_band
    ISSUED_T1 --> HELD: 成交 → 批次数 +1
    ISSUED_T1 --> HELD: 拒单 → 不重试，按计划推进批次序号
    HELD --> EXIT_PENDING: rank > exit_rank
    ISSUED_T1 --> EXIT_PENDING: 建仓期间 rank 掉出 → 取消剩余批次
    EXIT_PENDING --> HELD: 全卖被拒（T+1 locked / 跌停）→ 次日重试
    EXIT_PENDING --> PARTIAL_EXIT: 半仓成交（exit_tranches=2）
    PARTIAL_EXIT --> FLAT: D + exit_interval 卖剩余
    HELD --> FLAT: 全卖成交（exit_tranches=1）
    FLAT --> CANDIDATE: 允许立即重新入选（需先跌出 band 才清除冷却，见下）
    ABANDONED --> CANDIDATE: 必须先跌出 entry_band
```

| 状态 | 判定条件 | 说明 |
|---|---|---|
| `CANDIDATE` | 当日 `rank ≤ entry_band`、不在占用集（持仓 ∪ 冻结 ∪ 未上市送转权益 ∪ 其他 episode） | 同日按名次升序取，直到占用数 = `max_holdings` |
| `ISSUED_Ti` | 第 i 批在 `D + i×k` 的**信号索引**上生成 `OrderIntent` | **必须新增 `order_id` 记录**，好让成交回报能回写 |
| `HELD` | core 回报 `filled_shares > 0`（成交） | 只有到这里才允许进入下一批资格复核 |
| `ABANDONED` | 全部批次都已发出且次一信号日收盘仍无持仓 | 与现状一致（`batched_order_strategy.py:256-259`），但要**修掉「继续占名额」** |
| `EXIT_PENDING` | 任一日 `rank > exit_rank`（缺预测**不**触发退出，与 v2 同口径） | 单向不可撤销 |
| `PARTIAL_EXIT` | 第一笔半仓卖单**成交**后 | 现状是发单即置位（`:343`），提案改为成交驱动 |
| `FLAT` | `positions[code]` 消失或 shares=0 | 清仓后 episode 立即删除 |

**待冻结的具体语义（逐条需要裁决，见末节）：**

1. **推进时机**：`next_tranche` 与 `first_exit_done` 改为「成交后推进」，另设
   `pending_tranche` / `pending_exit` 表示已发单未回报。若成交回报不可用，
   退化为「发单后推进 + 记录 `unfilled_tranche_count` 供审计」——**这是必须显式
   声明的降级口径，不能默认沉默**。现状是后者。
2. **资金预留**：未成交的批次预算不预留（core 的 `cash_amount` 在成交时才扣现金，
   `account_runner.py:752-754`），因此同日多笔按 `可用现金` 整体缩放已经足够；
   但**下一批**的预算必须重新按决策日 NAV 计算，不做跨批累计承诺。
3. **交易日间隔**：`k` 定义为**信号索引差**并显式要求「信号日历 = 交易日历」；
   不满足时拒绝运行（fail-fast），不做静默漂移。
4. **资格复核**：第 i 批发出前复核 `rank ≤ entry_band`（缺预测视为不合格）；
   不满足则取消该 code **全部剩余批次**并保留已建仓位，进入正常退出流程。
   （对应 `continuity` 语义，但提案要求它对**每一批**生效，而现状只在 `continuity=True`
   时生效。）
5. **取消条件**：三选一——① 排名掉出 `entry_band`；② 进入退出；③ 账户已满 10 只
   （不禁，只影响新 episode）。
6. **首次退出 / 剩余退出**：`exit_tranches=2` 时先卖 `held // 2` 向下整手；
   `exit_interval` 个信号日后卖剩余。**半仓单被拒不影响「已退出一半」的事实**：
   状态必须由成交股数决定，而不能由发单决定。若要保底，可在 `PARTIAL_EXIT`
   加「允许最多 1 次重试」。
7. **清仓后重开**：清仓当日起可重新进入 `CANDIDATE`（不做冷却期），理由：
   v2 主档本身就是「当日 rank 只要在带内就买」，加冷却期会引入主档没有的新自由度。
   但 `ABANDONED` 的重开必须保留「先跌出 band」这条（防止拒单日复一日重试，
   `batched_order_strategy.py:276-280` 的既有设计）。

### B. 与 v2 主档的兼容性分析

v2 主档的四个参数事实：候选带 = 前 100 名（`target_strategy.py:329`）、退出阈值 =
`target_size + sell_buffer` = 600（`:352`）、预算 = `可用现金 ÷ 当日实际候选数`
（`:486-489`）、持仓 ≤ 10（`:78`、`:463`）。

**逐点差异（分批版 vs v2 主档）：**

| 维度 | v2 主档 | 分批版（现状） | 是否可对齐 |
|---|---|---|---|
| 买入带 | 前 100 名 | `entry_band ≤ 10` | **数值等价**（见下推导），无需放宽 `entry_band` 校验 |
| 批次 | 1 次全额 | N 批 × 权重 | 差异本体 |
| 单笔预算 | `available_cash / slots` | `NAV/10 × w`，再按 `cash×0.995` 缩放 | 需新增 `budget_mode="actual"` |
| 现金缓冲 | 无 | `cash_reserve=0.005` | 设 0.0 可对齐 |
| 退出阈值 | 600 | 默认 20 | 设 600 可对齐 |
| 退出批次 | 1 | 1 或 2 | `exit_tranches=1` 可对齐 |
| 名额占用 | 持仓 ∪ 冻结 ∪ 未上市送益 | 持仓 ∪ 冻结 ∪ episode | **必须补 `occupancy`** |
| 卖单覆盖 | 全部 `positions` | 仅 `episodes` | **必须补「无 episode 持仓」分支** |
| 价格/清算 | 原始价 + mark + 3 日 buffer | 后复权 + force | **必须换执行链路** |
| 折表 / preds | v2 10 折 + 完整日历 | D0 8 折 + 标签耦合 | **必须换** |

**「entry_band=10 等价于前 100 名」的推导**（这是唯一一个可以不改的差异）：
设占用数 `o`，空槽 `s = 10 − o`。v2 取「前 100 名中未占用的前 `s` 个」
（`target_strategy.py:446-465`，`candidates[:slots]`）；分批版取「前 10 名中未占用的
全部」。设前 10 名中有 `h` 个已被占用，则前 10 名里可选 `10 − h` 个。
因为 `o ≥ h`，所以 `s = 10 − o ≤ 10 − h`，即**前 10 名里的可选数永远 ≥ 空槽数**，
两者都取「未占用名次最小的 s 个」，集合完全相同。所以 `entry_band=10` 是精确等价，
**但 `BatchedPolicy` 目前会拒绝 `entry_band>10`（`:99-100`）——这条校验不必放宽，
需要改的是「分批版必须允许带值 = 10 而 v2 语义等价」这件事被写进验收**。

该等价**只在 v2 主档默认过滤下成立**：`strong_buy_threshold=0`、`min_edge=0`、
`buy_eligible_lookup=None`（`target_strategy.py:130-136` 默认值）。任一过滤开启，
v2 的候选集会被门槛/股票池削减，而分批版的 `entry_band=10` 不带这些门槛，
等价性立即失效——此时分批版必须同步注入同样的门槛，否则第二门不成立。

**退化配置（分批数=1）逐日逐笔复现 v2 主档的条件清单：**

1. `tranches=1`（权重任意，`tranche_weights(1, *)` 恒为 `(1.0,)`，`:48/51/54`）。
2. `exit_rank = target_size + sell_buffer = 600`；`entry_band = 10`；`exit_tranches=1`。
3. `cash_reserve = 0.0`（去掉 0.995 折扣）。
4. **新增** `budget_mode="actual"`：`budget = available_cash / len(candidates)`，
   `candidates` = 当日通过占用过滤且名次 ≤ `entry_band` 的 code（等价于 v2 的 `slots`）。
5. **新增** `occupancy` 注入：`occupied = positions ∪ occupancy.occupied_codes`
   （`occupancy.py:26` 已含 `locked` 与 `unlisted_entitlements`）。
6. **新增** 「无 episode 持仓」卖出分支：对 `account.positions` 里没有 episode 的
   code，按 `rank > exit_rank` 同样发全量卖单（否则跨折/连续账户不可对齐）。
7. 同一个 `preds.npz`（必须 `require_labels=False` 完整日历）、同一个
   `CnnRawMarketDataProvider`、同一个 `execution_calendar` / `evaluation_end` /
   `anchor_date`、同一个 `cost_config_resolver`、`ExecutionConfig(final_liquidation="mark")`。
8. **同一个折表**：`walkforward_folds_v2` 的 10 折，不是 `walkforward_folds` 的 8 折。

只有 1–8 全部满足，才能声称「分批数=1 复现主档」。任一条不满足时，
差异必须归因到具体条款，而不是「分批的效应」。

### C. 四臂实验设计（待冻结）

| 臂 | 名称 | 配置 | 目的 |
|---|---|---|---|
| A | `baseline_v2` | v2 主档原样（`target_strategy`，candidates 前 100 / exit 600 / `actual` 预算 / 10 槽） | 唯一基线 |
| B | `buy_only` | `tranches=2, weights=(0.5,0.5), interval=3`，`exit_tranches=1`、`exit_rank=600` | 只分离「入场分批」 |
| C | `sell_only` | `tranches=1`，`exit_tranches=2, exit_interval=3`、`exit_rank=600` | 只分离「退出分批」 |
| D | `both` | `tranches=2, interval=3` + `exit_tranches=2, exit_interval=3` | 交互项 |

**首轮取值与理由（全部标注「待冻结」）：**

- **两批、等权 50/50**。理由：三批以上会让单笔金额跌到最低佣金绑定区（见 F 节，
  1,000,000 本金下 `1/10/3 ≈ 33,333` 元尚安全，但若 NAV 缩水或权重后置就会穿透
  25,000 元阈值）；等权避免 `front/back` 引入「信号衰减方向」这个未经验证的假设。
- **间隔 k=3 交易日**。理由：与 D0 预注册 §8.2 的既有先例同值（`prereg_20261101.md`
  §8.2 维度表：3 与 H=10 同量级，避免批次跨出信号有效期），且不与 v2 的 H=10
  标签竞争。**k=1 作为第二档只在 D 臂内部做一次敏感性，不扩成网格。**
- **退出间隔 = 3**，同上。
- **候选带 10 / 退出阈值 600 / 持仓上限 10 / 预算 `actual` / `cash_reserve=0`**，
  全部继承 A 臂，**不引入任何新的准入退出参数**。
- **明确不做的事**：不扩旧 16/20 组大网格（`staged_policy_sweep.build_grid()` 的
  16 档已被证伪为「只在大间隔上扫排名阈值」）；不混入择时/止损/改退出阈值；
  不改候选顺序；不做补位带。

**选参纪律（关键）：**

- **四臂参数在本提案中一次性冻结，不在任何 test 窗上择优**。理由：v2 的 10 个
  test 窗已经全部是验收窗，在其上比较四个策略臂就是「在 test 上做选择」。
  本提案把四臂定位为**机制探索**，与 D0 §8 的分批族同一定位，不能作为正式验收。
- 若将来必须选参：唯一未被 test 污染的窗口是 **F1 的 val（2020-04-01~2020-09-30，
  严格早于最早 test 2020-10-01）**；但 v2 预注册 §4 已披露 F1 val 被用于 cap 选择
  （`walkforward_prereg_v2_20261109.md` §「开发期已知消费」），**再用于策略层选参
  属于二次消费，必须在报告里同时披露**，且不得把 F2–F10 的 val 用作选参
  （除 F1 外各折 val 与更早折 test 逐位相同，§4.2 已裁定）。
- 后折 val 用于早期 test 的全局选参**一律禁止**。

### D. 排期与依赖

| 阶段 | 内容 | 依赖 | 可并行性 | 估算 |
|---|---|---|---|---|
| 0 | 设计审计（本 note） | — | — | 已完成 |
| 1 | 状态机 + 预算口径 + occupancy 注入 + 无 episode 卖出分支的**实现**（改 `batched_order_strategy.py` 或新开 `batched_order_strategy_v2.py`） | 0 | 可与 v2 训练并行（纯代码） | 1~1.5 天 |
| 2 | 单元测试：权重表 / 日程 / 成交驱动推进 / 拒单 / 部分成交 / 10 槽 / occupancy | 1 | 可与训练并行（CPU、无 GPU、无大文件） | 0.5 天 |
| 3 | **第一门**：退化配置逐日逐笔复现 v2 主档（单折，用已有完整日历 preds） | 1、2 | **必须等 GPU 空闲**（读 preds + raw provider，约 1~2 GB 内存） | 0.5 天 |
| 4 | 四臂 × 10 折回测（不重训，复用 v2 完整日历 preds） | 3 | 串行跑，每折约 10~30 s/臂 | 10~25 分钟 |
| 5 | 四臂 × 连续账户 | 4 | 串行 | 5~10 分钟 |
| 6 | 报告（逐折列示，不给全样本均值） | 4、5 | — | 0.5 天 |

**与当前 v2 训练的并行边界：**

- **可并行**：阶段 1、2（纯代码 + 单测，不读 parquet、不碰 `logs/`）。
- **必须等待**：阶段 3–5。实测当前可用物理内存约 **1.47 GB**（2026-11-09 23:00
  采样），v2 训练仍在跑 F5（`logs/walkforward_v2/train_progress.json`，F1–F4 已完成）。
  回测单进程峰值约 1~2 GB（preds npz ~30 MB + per-code 原始行情懒加载），
  与训练叠加会 OOM。
- 所有新产物必须写独立目录（如 `logs/batched_v2/`），**不得写 `logs/walkforward_v2*`**，
  沿用 `v2_pipeline._assert_not_d0` 的写保护思路。

**内存约束（本机 16 GB）：** 训练期间禁止跑任何回测；四臂回测必须在训练全部 10 折
结束、且可用内存 ≥ 4 GB 时启动。

### E. 验收门（分阶段）

1. **第一门（退化复现）**：`tranches=1` 配置在同一折、同一 preds、同一执行上下文下，
   与 v2 主档**逐日 NAV 逐位一致**、**逐笔成交（instrument/side/shares/price/fee）一致**。
   任何偏差必须先归因到 B 节 1–8 的某一条，修完再继续。
2. **第二门（同口径四臂）**：四臂使用**同一份 preds、同一窗口、同一费用 resolver、
   同一基准**（`000300.SH`，242 天口径，`walkforward_eval.py:166`、`:172`）。
   逐折给出 annualized / excess / peak_holdings / turnover / 买入笔数 / 卖出笔数 /
   取消批次数 / 废弃 episode 数。
3. **第三门（占用并集）**：全程 `occupied = 持仓 ∪ 冻结 ∪ 未上市送转权益` 的
   **并集** ≤ 10（不是 `n_held + n_unlisted` 相加，见项目记忆「送转权益占名额修复」）。
   逐日快照复核，任一交易日 > 10 即该折 FAIL 并列出日期。
4. **第四门（换手与最低佣金单列）**：分批必然增加笔数，必须单列
   「买入笔数 / 卖出笔数 / 佣金合计 / 其中最低佣金绑定笔数 / 换手率」，
   不允许只报净收益。最低佣金绑定笔数的定义：`amount × 0.0002 < 5.0`。
5. **门禁不解除**：税务 `dividend_tax_status="pretax"`、执行状态门禁
   `formal_execution_gate_passed=False`、`st_verification="unverifiable"` 三条
   **不因分批而解除**（`walkforward_prereg_v2_20261109.md` §7.2）。分批族不得用来
   声称「正式执行通过」。

### F. 风险与已知陷阱

1. **发单时推进的语义风险（最高优先）**
   - `next_tranche` 在发单时 +1（`:226`）。若该批被拒，后续批次照常发出，最终
     全部发出后无持仓 → `abandoned`。这在「一次性全拒」时是合理的，但在
     「只成交了 1/3、后续 2/3 被拒」时会得出「已建满」的错误印象。
   - `first_exit_done` 在发单时置位（`:343`）。若首个半仓卖单因 T+1 锁定被整单拒绝
     （`account.py:461-472`），契约上「已卖一半」是假的：剩余仓位要等到
     `exit_interval` 之后才被**全量**卖出，等价于「退出被推迟 k 天」，而不是
     「退出分两批」。
   - 提案要求：状态由成交回报驱动，或在无法获得回报时**显式降级并计数**。
2. **部分成交**
   - core 对买入的容量截断会产生 `PARTIAL(CAPACITY_EXCEEDED)`
     （`account_runner.py:815-825`）。分批版按 `cash_amount` 下单，整手向下本身就会
     产生「请求 1 万、成交 9,900」的情况，不能把「未成交满」当作异常。
3. **最低佣金（5 元）对多批小单的影响（实测量化）**
   - 单笔成交额 < 25,000 元时 `amount × 0.0002 < 5`，佣金被下限绑定。
   - 实测：10,000 元 → 买 5.10 / 卖 10.10 元；20,000 元 → 5.20 / 15.20；
     25,000 元 → 5.25 / 17.75（刚脱离绑定）；33,333 元 → 7.00 / 23.67。
   - 1,000,000 本金、10 槽、2 批等权时每批 50,000 元，安全；但**若 NAV 下跌到
     500,000 或权重后置**，单批会进入绑定区。分批的隐性成本必须与收益同时报告。
4. **`abandoned` 继续占名额**
   - 已实测：14 只标的都在带内、10 只全被拒 → 10 个 code 进入 `abandoned`，
     `_new_episode_codes` 把 `abandoned` 并进占用集（`:282` `occupied.update(self._abandoned)`），
     有效占用仍为 10，此后 10 个交易日**一笔买单都不发**。
   - 提案要求：`abandoned` 不应计入名额占用（它没有持仓、没有冻结、没有权益），
     只需保留「必须先跌出 band 才能重开」这一条即可。这一条必须与
     「拒单不重试」的既有设计一起审查，不能单独改动。
5. **缺日导致批次永久丢失**
   - `index == start_index + next_tranche*interval` 是**等值**判断，不是
     `>=`（`:217-218`）。策略若在预定索引未被调用，该批永不补发，且
     `next_tranche` 停在原值 → episode 永远无法走到 `abandoned` 条件，
     成为一个「半建仓且不退出」的僵尸 episode。
   - 提案要求：改为「到达或越过预定索引即发」，并对「越界补发」显式计数。
6. **旧 `staged_policy_sweep` 不可直接复用的三个硬原因**
   - ① 它 import `walkforward_folds.get_fold`（D0 8 折），v2 是 10 折；
   - ② 它用 `CnnMarketDataProvider` + `final_liquidation="force"`，v2 是原始价 + mark；
   - ③ 它读标签耦合 preds（F1 实测 108 天 vs 完整日历 119 天），v2 主档口径是完整日历。
     直接复用会把「分批效应」与「折表/价格/截断」三个差异混在一起。
7. **既有 D0 分批结果不能作为本提案的先验**
   - `logs/walkforward/staged_summary.json` 的 §8.4 第 13 条：8 折邻域超额全部同号，
     但最大极差 **15.87 pp > 15 pp 阈值** → 该条判据本身未通过。
   - 而且这批数字来自 C 臂 `C_batch1_n1` / `A_N3_k3_equal` 的**标签耦合窗口**，
     与 v2 完整日历不可比。**只能作为「分批确实改变路径」的存在性证据，
     不能作为任何方向性结论。**

## Alternatives considered

| 备选 | 落败原因 |
|---|---|
| **直接复用 `staged_order_strategy` 三件套** | 14 个文件被 `w1_prefix` 源码 SHA pin 覆盖（`prefix_attestor.py:26-31`），刻意保留为红项；且它要求信号 Parquet 带 `status`/`buy_eligible` 与文件 SHA，`preds.npz` 喂不进去（`prereg_20261101.md` §8.1） |
| **直接复用 `batched_order_strategy.py` 原样** | 缺 occupancy（无未上市送转权益）、缺 `actual` 预算口径、卖出只覆盖有 episode 的持仓、且状态在发单时推进。四项都会让「退化复现」失败 |
| **在 `target_strategy.py` 里加 `tranches` 参数** | v2 主档是验收基线，改动它会让全部已冻结的 v2 产物失去可比性；且 `target_strategy` 明确以「禁影子账户、无状态」为设计口径（`:60`），加状态等于改架构 |
| **新写一个完全独立的 `batched_order_strategy_v2.py`** | 与「在现有文件上补四项能力」相比，重复实现权重表/日程/配额逻辑，两份实现会漂移；**但若四项改动会让现有文件的 D0 语义变化**，则必须走独立文件。这一点留作实施时裁决（见末节） |
| **改成「每日按权重定投加仓」** | 会引入「持有越久仓位越重」的路径，与 v2 的等权目标持仓语义冲突，且不满足「持仓 ≤10 且每只权重可控」 |
| **把退出阈值也一起调（如分批配 300）** | 会把「分批」与「退出阈值」两个因素耦合，无法归因；v2 的邻域判据已单独覆盖阈值（§6.1） |
| **扩成 D0 §8 的 16 档网格（N×k×weight）** | D0 预注册 §8.2 的大间隔网格已被重新解释为「1 维阈值扫描」，且其邻域判据（第 13 条）本身未通过（极差 15.87 pp > 15 pp）；在 v2 上重跑同规模网格只是重复同一缺陷 |
| **用 F2–F10 的 val 选分批参数** | 除 F1 外，各折 val 与更早折 test 逐位相同（v2 预注册 §4.2 已裁定），属于把 test 数据用于选参 |
| **复用 `CnnMarketDataProvider` + `final_liquidation="force"`** | 会同时改变价格基准与终值口径，与 v2 主档的 `raw + mark` 不同源，四臂比较会在两个维度上同时失配 |

## Consequences

- 若按 B 节 8 条对齐，`tranches=1` 可以在逐日 NAV 与逐笔成交上复现 v2 主档；这是
  后续任何分批结论的**唯一准入条件**。做不到就不能开始四臂。
- 四臂比较仍属**机制探索**：v2 的 10 个 test 窗已经全部用于 v2 验收，在它们上面
  比较四个策略臂是「在已消费数据上做选择」。正式验收只能等 2026-09-30 之后的新数据。
- 分批必然提高笔数与换手；在 1,000,000 本金、10 槽、2 批等权下最低佣金不绑定，
  但 NAV 缩水或权重后置会进入绑定区，收益改善 < 1 pp 时应优先怀疑成本噪声。
- 状态机改成「成交驱动」后，若成交回报链路不可用，必须显式降级并计数，
  不能静默退回「发单即推进」。
- `abandoned` 不再占名额是一个**行为变更**，会让「全被拒」场景重新尝试新标的，
  必须单独测试，不能与分批逻辑混在一个提交里。
- 与 v2 训练的并行边界只有代码与单测；任何回测都必须在训练结束后、可用内存
  ≥ 4 GB 时启动，产物写独立目录。

## Open questions（需要用户裁决）

1. **实现落点**：在 `batched_order_strategy.py` 上补四项能力（改动小、但会让该文件
   同时服务 D0 语义与 v2 语义），还是新开 `batched_order_strategy_v2.py`
   （隔离干净、但要维护两份权重/日程逻辑）？
2. **推进时机**：接受「发单即推进 + 计数降级」，还是投入成本拿 core 的
   `ExecutionUpdate` 做成交回写？（后者需要把 `order_id` 稳定地映射回 tranche，
   且 observer 已在 `runner.py:387` 接入，成本可控但不为零。）
3. **`abandoned` 是否释放名额**：释放（更接近「不占坑」的直觉）还是保持现状
   （更保守，防止同一批被拒标的当天被反复重试）？
4. **四臂参数是否冻结**：按本提案一次性冻结（2 批 / 50:50 / k=3 / exit k=3），
   不做任何选参？还是允许在 F1 val 上做一次二次消费（须同时披露 cap 选择已消费过它）？
5. **batch=2 还是 3**：本提案取 2 批以避免最低佣金绑定；若要覆盖三批，是否接受
   「NAV 缩水时单批进入 5 元下限」这一成本？
6. **是否需要在四臂之外保留 `C_batch1_n1` 式对照**：本提案的 A 臂（v2 主档）已承担
   该角色，但是否还需要一个「v2 主档 + 紧退出」的对照来分离「分批」与「退出阈值」
   的历史混杂（D0 §8 当初正是为此加了 `C_batch1_n1`）？
7. **正式验收时间窗**：四臂结论在 2026-09-30 之后新数据可用前，是否只作为诊断
   存档、不进入任何验收判据？
