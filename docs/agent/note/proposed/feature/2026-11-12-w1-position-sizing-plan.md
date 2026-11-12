# Agent Note: W1/W2 显式仓位设计在 v2 half_year 十折上的开发性对照

Status: proposed — 仅冻结方案与判据；W1 的 ±3pp 再平衡尚未实现，本 note 不产生任何回测结果

## Problem

v2 折集 × `half_year` 十折的账面代理联合通过为 **6/10**，低于 `MIN_PASS_FOLDS_BY_FOLD_SET["v2"]=8`
（`scripts/research/walkforward_eval.py:170`）。十折结果见
`docs/research/walkforward_v2_halfyear_results_20261112.md`。

现行执行规则（`backtest/cnn_adapter/target_strategy.py`）只在新买入侧分配预算，
**持有期内不再平衡**：

- 卖出仅由名次驱动：`rank > target_size + sell_buffer` 才整仓卖出
  （`target_strategy.py:352`，`_sell_orders` 见 `:340-377`），没有任何按权重偏离触发的意图。
- 买入跳过所有已占用代码（`target_strategy.py:446-448`），空槽数
  `slots = max(_MAX_HOLDINGS - len(occupied), 0)`（`:463`）。因此**已持有标的永不增持**，
  权重漂移只能靠价格被动变化。
- 默认预算分母为 `available_cash / len(candidates)`（`target_strategy.py:485-489`），
  即「全部可用现金 ÷ 当日候选家数」，与 10% NAV 无关。

现有机制证据（`docs/research/weight_drift_20261108.md`）只做了静态描述，**未模拟任何
再平衡执行路径**，因此不能回答「按 10% 目标再平衡能否改善联合判定」。

### 能力边界（必须先说清，避免把已有能力当已实现）

1. **`fixed_nav` 建仓预算已实现且 runner 支持**：`target_strategy.py:474-484` 的
   `budget = min(nav / _MAX_HOLDINGS, usable / slots)`；`_BUY_BUDGET_DENOMINATORS` 三档
   在 `:100`；`CnnTargetOrderStrategy.__init__` 收 `buy_budget_denominator`
   （`:136`，校验 `:179-183`）；`runner.run_cnn_backtest` 同名参数在
   `backtest/cnn_adapter/runner.py:307`，经 `StrategyBuildRequest`（`:108`）透传到
   `:463`/`:484`，非默认值才进 `config_hash`（`:613-614`）。
2. **但 `walkforward_eval.py` 没有暴露该开关**：`_build_parser`（
   `scripts/research/walkforward_eval.py:1701-1765`）无 `--buy-budget-denominator`；
   已有的是 `--price-basis`（`:1719`）、`--dividend-tax-policy`（`:1731-1735`）、
   `--train_protocol`（`:1738-1741`）、`--thresholds`（`:1742-1744`）、
   `--write-ledger`（`:1751-1753`）。现存的注入方式都绕开 CLI，走
   `strategy_factory` 或直接调 `run_cnn_backtest`：`scripts/research/egroup8_actual.py:75`
   把它塞进 kwargs、`:208` 用 `kwargs.setdefault` 覆盖连续账户路径。
3. **`fixed_nav` 只是「下单那一刻的预算上限」，不是持有期风险上限。** 它只管新买入金额，
   成交后权重照旧随价格漂移，也不会回补。**不得**把 `:474-484` 当作「再平衡已实现」。
4. **±3pp 触发再平衡的逻辑完全未实现**：`backtest/cnn_adapter` 下除
   `execution_audit.py:132-133` 的 `rebalance_frequency != 1 → raise` 外，
   检索不到任何 `rebalance`/`drift` 相关实现；核心 `PortfolioConfig`
   （由 `runner.py:524` 以 `PortfolioConfig(top_n=portfolio_top_n)` 构造）只用到
   `top_n`/`sell_buffer`/`cash_reserve_ratio`/`lot_size`，`weight_rule` 默认为
   `equal_weight` 且订单路径未消费。

### 已测但未通关的替代方向（列出，不作排除）

| 方向 | 口径 | 实测 | 说明 |
|---|---|---|---|
| 18 点交易参数网格 | **expanding** v2 十折 | 最高 **6/10** | `docs/research/grid18_param_stability_20261111.md` §3 |
| 同上 | **half_year** v2 十折 | 最高 **7/10**（`(target_size=100, sell_buffer=0)`） | 独立 JSON 重算：唯一 7/10 点为 `(100,0)`；分布 7/10×1、6/10×8、5/10×6、4/10×3。**一致性自检**：`(100,500)` 得 6/10，与 `summary.json` `c4_pass_folds=6` 逐值相同 |
| rolling（`top_n` 变体） | expanding | 联合 **4/10** | half_year 为 **2/10**（两处均取 `summary.json` `criteria.rolling.c4_pass_folds`） |
| `fixed_nav` 建仓预算 | D0 八折 | 联合 5/8 = 基线；收益非负 6/8→5/8，未晋级 | `docs/research/entry_budget_fixed_nav_20261108.md` |
| 改标签 absolute（H1） | 三折 A/B | H1 不成立 | `docs/research/beta_labelmode_diag_results_20261111.md` |
| E 组四组 | D0 八折 | `promoted_group=None`（E2 4/8 < B0 5/8） | `docs/research/e_group_results_20261107.md` |

以上都不构成「只剩仓位设计可试」的证明；它们只说明**这些具体输入集**没有跨过门槛。

**关于 half_year `(100,0)` = 7/10 的三条硬边界**：

- 它是**同一 W0 机制**下只改 `sell_buffer`（500→0）的既有产物读数，**不是**再平衡、
  也**不是**本 note 的新结果；本 note 未运行任何回测。
- 该 7/10 的通过折为 F1/F2/F4/F5/F8/F9/F10，其中 **F8 的 `stale_mark_count=1`、
  `delisted_or_suspended_count=1`**（`002089.SZ` 陈旧估值 114,240 元）。
  按退市股归零口径（分母 `nav_baseline=1,000,000`）实测：
  年化 **+30.29% → +5.724934%**（#1 仍为正）、年化超额 **+5.66pp → −18.911198pp**
  （#2 翻负）→ **该配置归零口径为 6/10，不是 7/10**。
  故 `(100,0)` 的 7/10 是**账面代理口径**，其中含一折条件性通过。
- 它仍 **< 8/10**，且**不允许**据此把 W1 的 `target_size`/`sell_buffer` 改成 `(100,0)`
  ——那属于事后按结果改锁定参数（`NEXT_EXPERIMENT_PLAN.md` §7）。本 note 的 W0/W1/W2
  一律固定在 `(100,500)` / 阈值 600。

## Proposal

### 1. 臂定义（**实际 2 条有差异的臂 + 1 条退化断言**）

W0/W1 共用同一 `preds.npz`、同一 test 窗、同一费用/价格基准/ST 政策/执行日历，
**只改仓位构建**。W2 不构成第三条处理臂（下文代数证明它在冻结域内恒等于 W1）。

| 臂 | `buy_budget_denominator` | 持有期再平衡 | 单股上限 | 状态 |
|---|---|---|---|---|
| **W0** | `actual`（现行） | 无 | 无（仅 `_MAX_HOLDINGS=10` 家数上限） | 现成，即基线产物 |
| **W1** | `fixed_nav`（每笔 `min(nav/10, usable/slots)`，**不是**无条件 `nav/10`） | 权重偏离目标 >±3pp 发调整意图 | 无 | 预算现成；再平衡**需新写** |
| **W2** | `fixed_nav` | 同 W1 | 单股 15% NAV 决策预算上限（**在 10% 目标 + ±3pp 带下代数恒不触发**，见下文；行业 35% **暂停**：`industry_constituent` 含 2021 年后纳入/剔除日期，PIT 未通过） | 同一份代码，参数位；只作**退化一致性断言**，不提供新信息 |

#### W0（现行基线）

- 订单生成：`CnnTargetOrderStrategy.orders_for`（`target_strategy.py:304-338`）。
- 买入条件：`rank ≤ 100` 且不在占用集（`:446-448`）。
- 预算：`available_cash / len(candidates)`（`:485-489`）。
- 现金不足：core 按 `cash_amount` 折整手，`_budget_shares` 保证不超预算
  （`backtest_core/engine/account_runner.py:447-455`）；仍不足则整单
  `rejected(insufficient_cash)`（`account.py:394-395`），**不借款**。
- 不可卖超目标仓位：W0 无此概念。

#### W1（目标等权 + 带状再平衡）

- **目标权重**：`w_target = 1/10`（`_MAX_HOLDINGS`）。
- **当前权重**：`w = position.market_value / account.nav`。**分母必须是 NAV**，
  取 `position.market_value` 与 `account.nav`（`backtest_core/contracts/protocols.py:117,147`）。
  理由：`weight_drift_20261108.md` §2.2 三个口径触发率差 3 倍
  （全持仓/NAV 13.97%、tradable/NAV **10.55%**、tradable/`tradable_mv` **31.39%**），
  不冻结分母等于让阈值含义浮动。
- **触发**：`|w − 0.10| > 0.03`（严格大于）。
- **超配**（`w > 0.13`）：发**部分卖出** `shares = floor((w − 0.10) * nav / price)`，
  向下取整手；可卖量受 `account.locked` 限制，`sellable = held − locked`，
  `sellable <= 0` 时**不发单并记阻塞**。
- **低配**（`w < 0.07`）：发买入，**名义需求**为 `(0.10 − w) · nav`；实际金额由下文
  「订单合并与资金分配」的**共用一次现金分配**给出，不单独再按候选家数分摊。
  10% 只是**税费前名义上限**，实际预算还要受 `available_cash` 约束
  （`AccountView.available_cash` 已排除 `pending_cash` 与 T+1 锁定，
  `backtest_core/engine/account_runner.py:1759` 构造视图、`:1732-1733` 每日释放）。
  现金不足时按分配顺序缩单或**不发单（持现金）**，**不做跨日预支**、
  **不预支当日卖单回款**、**不借款**。
- **现金口径：这是「保守预算规则」，不是引擎或市场的物理限制。** 三件事必须分开：
  1. 引擎**不冻结**卖出回款：`apply_sell` 成交时同时增加 `cash` 与 `available_cash`
     （`backtest_core/engine/account.py:525-526`）。
  2. 同一批订单**固定先卖后买**（`account_runner.py:1337-1339` 的
     `ordered = (*sells, *buys)`），因此**同日已成交卖单的回款在同批买单中可用**。
  3. W1 之所以不花这笔钱，纯粹因为**预算在 T 日收盘（signal 时点）就已固定**：
     策略拿到的 `AccountView` 是 T 收盘快照，T+1 开盘卖出是否成交、成交多少此时未知。
     **本方案冻结「不预支当日卖单回款」**——不依赖尚未成交的卖单（可能被拒、部分成交、
     跌停锁定），属于**刻意保守**；换成预支（按预估成交额抬预算）是另一条设计，
     会改变订单流，**不在本实验内**。
  - 直接后果：某标的被减仓释放的现金，最早在**次日**的信号预算中可用。
  - `AccountView.available_cash` 只排除 `pending_cash`（公司行动待入账）与 T+1 锁定，
    **不排除**当日已成交卖单回款——所以「不预支」是本策略自己的纪律，不是引擎行为。
- **缺口（gap）处理**：T+1 open 成交（`backtest_core/contracts/policy.py:19` 默认
  `T1_OPEN`，`execution_audit.py:128-129` 强制必须为 `t1_open`）意味着信号日与执行日
  相隔一个交易日，**信号日收盘与执行日开盘之间的价格跳空不入预算计算**：
  预算按 T 收盘的市值与 NAV 算，成交价由 T+1 开盘决定，`_budget_shares`
  （`account_runner.py:447-455`）按成交价重算整手数，因此**实际成交额可能小于预算**。
  剩余现金留到次日；本方案**不做当日二次迭代、不补单**。
- **同日同标的买卖**：同一标的既超配又要补仓在数学上互斥（`w>0.13` 与 `w<0.07`），
  但仍显式约定：若出现（例如计算口径不一致），**只发减仓单**，当日不对其发买单
  （避免自相矛盾意图）。
- **不可卖但超配**：保留仓位且**不再增持**（与 `NEXT_EXPERIMENT_PLAN.md` §7 一致）。
- **缺价**（`market_value is None`）：该标的权重不可定义 → 不发该标的的再平衡意图，
  计入 `skipped_undefined_weight` 计数。
- **新增持仓名额**：再平衡只作用于已持有标的，不改变 `_MAX_HOLDINGS` 名额语义；
  新买入仍走 W1 的 `fixed_nav` 预算分支。

#### W2（W1 + 单股 15% 上限）——**在该冻结域内代数上恒不触发**

15% 上限有三种互不相同的实现。本方案**冻结为 (b)**，并据此得出一个**可以代数证明的结论**：

| 实现 | 约束对象 | 在目标 10% / 带 ±3pp / 上限 15% 下是否触发 | 处理 |
|---|---|---|---|
| (a) 单笔下单预算 ≤ 15% NAV | 订单 `cash_amount` | 恒不触发：`fixed_nav` 单笔 `budget = min(nav/10, usable/slots)`（`target_strategy.py:477-479`）已 ≤ 10% NAV | 不采用（纯冗余） |
| **(b) 买入意图不得使成交后目标权重 > 15% NAV** | 下单前的目标权重 | **恒不触发（代数恒等）**，见下 | **采用**，但仅作退化一致性断言 |
| (c) 每日持续持仓 ≤ 15% NAV 硬保证 | 逐日实际权重 | 会被 T+1 冻结、停牌、跌停不可卖、缺价打破 | 不采用为硬保证；只记录实际越限与是否被缓解 |

**(b) 的代数证明**（令 `mv` = 当前市值、`nav` = 当日 NAV、`w = mv/nav`）：

- 新买入（无持仓，`mv = 0`）：预算 `B ≤ 0.10·nav`；钳制上界 `0.15·nav − 0 = 0.15·nav`。
  `B ≤ 0.10·nav < 0.15·nav` → **钳制恒不生效**。
- 低配补仓（`w < 0.07`）：预算 `B ≤ (0.10 − w)·nav`；钳制上界 `(0.15 − w)·nav`。
  因 `0.10 − w < 0.15 − w` → **钳制恒不生效**。

钳制作用在**下单前的预算**上，而上述两个不等式只涉及预算法定义，与 T+1 跳空、整手取整、
滑点都无关；成交后权重另行漂移，不回头修改预算。因此**在本冻结域内
`max_single_weight_bind_count ≡ 0` 是可证的，不需要靠回测去"发现"是否生效**。

- 因此**本实验实际只有两条处理臂 W0、W1**；W2 不提供新信息，只作为
  **退化一致性断言**（`bind_count == 0`，且 W2 与 W1 产物逐位相同）。
  若实现后出现 `bind_count > 0`，那是**实现与本文代数不一致的缺陷**，必须先修实现，
  而不是把差异当结果解释。
- **不得**为了让 W2 产生差异去调低 15%、改成 12%/8%、把语义改成 (c)、或加行业约束。
  W2 的"相同"是设计属性，不是失败。
- 若将来要检验单股上限本身的有效性，需要 `target_weight > 0.15`（例如 20% 目标 + 15% 上限）
  或不同的臂定义，那是**另一个需要独立预注册的假设**，不在本 note 内。
- 被动涨价导致 `w > 15%` 且**不可卖**（T+1 锁定 `locked>0` 且 `sellable<=0`、停牌缺 bar、
  跌停/涨停不可成交、`price is None`）：如实记录 `unsellable_overweight` 计数与当日
  最大越限幅度，**不声称有绝对权重硬保证**（与 `NEXT_EXPERIMENT_PLAN.md` §7
  「不能声称成交受限时仍有绝对权重硬保证」一致）。**注意**：这属于"实际持仓越限记录"，
  与 (b) 的"下单预算钳制恒不生效"不矛盾——(b) 不承诺成交后权重。
- **缺口/停牌处理（W1、W2 同规则）**：
  - `position.price is None` 或 `market_value is None` → 权重不可定义，
    不发该标的的再平衡意图，计入 `skipped_undefined_weight`；
    新买入侧仍按 W0 原有 `exp_ret` 排名与门槛处理，不受影响。
  - 当日停牌（无 bar）→ 引擎 `suspension_policy="skip"` 会拒单；本方案不额外发特殊单，
    由引擎裁决，事件照常落 `skipped`。
  - 当日涨跌停 → 引擎 `limit_up_policy="skip"` / `limit_down_policy="lock"` 裁决，
    交易层 `audit_raw_limit_fills` 统计 `illegal_fills`。
  - **缺预测**（`rank_map` 无该 code）→ 沿用 W0 语义「继续持有、不卖」
    （`target_strategy.py:352` 的 `rank_map.get(code, 0) > ...`），
    再平衡意图同样**不因缺预测而强制卖出**。
- 行业 35% 上限：**本实验不启用**，也不作为 W2 的差异来源。

#### 订单合并与资金分配（W1/W2 共用，必须冻结）

W1 一天可能同时产生**四类**意图，若各自独立按 `available_cash` 算预算就会**重复花同一笔钱**
（例：两个候选各算「现金/2」但实际现金只够一个）。因此冻结如下**单次预算分配**流程，
每次 `orders_for` 调用只跑一遍：

1. **先算卖单全集（只算一次）**
   - 来源 A：`_sell_orders` 的 rank/exit 全仓卖出（`target_strategy.py:340-377`，
     条件 `rank > target_size + sell_buffer`，`:352`）。
   - 来源 B：再平衡减仓的部分卖出（`w > 0.13`）。
   - **合并规则**：按代码取并集；**同 code 同时命中 A 与 B 时，取「全仓卖出」**
     （A 优先，因为它代表策略已决定退出该标的；再平衡的减仓目标无意义）。
     绝不对同一 code 发两张卖单（core 无撤单/无同标的同向合并语义，重复卖单会
     触发 oversell 或 locked_position 拒绝）。
   - 卖单**不参与当日买入预算**（见 W1「保守预算规则」）。
2. **再算买单原额需求（只算一次，不写单）**
   - 来源 C：W0 原有新买入（`rank ≤ target_size` 且不在占用集）。
   - 来源 D：再平衡低配补仓（`w < 0.07`，仅已持有标的）。
   - **互斥**：C 与 D 的代码集天然不交（C 排除占用集，`target_strategy.py:446-448`；
     D 只对已持有标的）。
   - 各来源先按**名义公式**算未受现金约束的金额：
     C 用 `fixed_nav` 名义额 `min(nav/10, ...)`；D 用 `(0.10 − w)·nav`。
3. **共用一次现金分配（唯一花钱的地方）**
   - 可用总额 `U = account.available_cash`（T 收盘快照，不含当日卖单回款）。
   - **优先顺序**：**先 D（补仓）后 C（新买入）**。理由：D 是对既有持仓的权重修正，
     若被 C 抢占现金，则「再平衡」这一处理会被新买入系统性稀释，臂间差异不可归因。
     D 内部按 `|w − 0.10|` 降序（偏离越大越优先）；C 内部按 `exp_ret` 排名。
   - 逐个标的分配：`granted_i = min(需求_i, 剩余_U)`，`剩余_U -= granted_i`。
     **不做按比例的二次均摊**（保持可复现、可审计）。
   - 现金耗尽后，**剩余需求直接不发单**（不缩到 0 张空单、不留补单队列）。
     这自然产生「部分标的当日不补仓」的结果，**不视为失败**。
4. **发单顺序**：卖单（按代码升序）→ 买单（先 D 后 C，各自内部按上述排序）。
   core 侧仍会**再按先卖后买**重排一次（`account_runner.py:1337-1339`），
   本策略的发单顺序只影响 `order_results` 的稳定顺序，不影响成交经济性。
5. **可成交性由引擎裁决，且「现金不足」不是部分成交**：
   - 现金不足 = **整单 rejected**（`apply_buy`：`total > state.available_cash` →
     `ReasonCode.INSUFFICIENT_CASH`，`account.py:394-395`），**不会**按剩余现金缩量成交。
   - **部分成交只来自容量截断**（`p_cap × adv20`，`account_runner.py:334-348`，
     记 `partial(capacity_exceeded)`），与现金无关。
   - 预算内整手折算 `_budget_shares`（`account_runner.py:447-455`）在**下单时**保证
     `amount + 费用 ≤ budget`；但滑点使成交价高于基准时，`_plan_order` 会按成交价
     重算整手数（`:400-411`），仍不超预算。
   - 因此本策略侧的正确表述是：**按分配额发单，能成交多少由引擎定；
     现金不足会导致整单被拒、当日持现金，次日按同一规则重判**。策略不预判、不重试。

> **为什么写死这个顺序而不是「按候选总名单统一分配」**：后者会让 C 与 D 争夺同一份现金，
> 且分配比例随当日新买入数量波动，导致 W1−W0 的差异混入「新买入被挤出」这一副作用。
> 本 note 冻结「D 优先」是为了让再平衡按设计发生；**这是策略取舍，不是唯一正确做法**。

### 2. 已存在 vs 需要新写（逐项，含 file:line）

**已存在**

| 能力 | 位置 |
|---|---|
| `fixed_nav` 预算分支 | `backtest/cnn_adapter/target_strategy.py:474-484` |
| 预算分母合法值 + 校验 | `target_strategy.py:100`、`:179-183` |
| runner 参数与透传 | `backtest/cnn_adapter/runner.py:307`、`:463`、`:484`；请求对象字段 `:108` |
| 预算模式进 `config_hash`（仅非默认） | `runner.py:613-614` |
| 每日调仓回调（再平衡可挂在策略层，无需改引擎） | `backtest_core/engine/account_runner.py:1754-1765`；`runner.py:524` 只传 `top_n`，`rebalance_frequency` 取 `PortfolioConfig` 默认值 1（`backtest_core/contracts/config.py:128`），而 `execution_audit.py:132-133` 强制必须为 1 |
| 先卖后买 | `account_runner.py:1337-1339` |
| 名额占用集（positions ∪ locked ∪ 未上市权益） | `backtest/cnn_adapter/occupancy.py:26-33`；`runner.py:450`；`target_strategy.py:407-418` |
| 部分卖出（`shares` 语义） | `backtest_core/contracts/order.py:78-82`；`engine/account.py:471-506` |
| `_MAX_HOLDINGS=10` 硬约束（三处一致） | `target_strategy.py:78`；`walkforward_eval.py:189`；`execution_audit.py:181-182` |
| 单点回测 kwargs 透传（`**params` 直达 `run_cnn_backtest`） | `walkforward_eval.py:693-727`；target 网格调用点 `:978-984` | 新增 kwarg 需要在这两处接线，但不必改 `runner` 的既有签名语义 |
| `--thresholds` 固定 `target_size=100`、`sell_buffer=t−100` | `walkforward_eval.py:953-968` |
| 折窗身份与协议守卫 | `protocol_identity.py:645-673`、`:676-707`；`walkforward_eval.py:857-874` |
| 十折折表（half_year 派生） | `scripts/research/walkforward_folds.py:65`、`:119`；`walkforward_folds_v2.py:66-75`、`:138-140` |

**需要新写**

| 能力 | 落点（建议） | 说明 |
|---|---|---|
| 再平衡意图生成 | `target_strategy.py` 新 `_rebalance_orders`，挂在 `orders_for`（`:304-338`）内、`_sell_orders` 之后 | 目标权重、±3pp 带、减仓股数、缺价/锁定阻塞计数 |
| W2 单股上限钳制 | 同上，参数 `max_single_weight=0.15` | 语义按 §1 (b)；默认 `None` = 关闭 |
| 新策略参数 | `target_strategy.__init__`（`:128-136`）新增 `rebalance_drift`/`target_weight`/`max_single_weight` | 默认全 `None`/`0.0` = 关闭，保证零漂移 |
| 请求对象与 runner 透传 | `runner.py:86-114`（`StrategyBuildRequest`）、`:284-323`（签名）、`:455-466`（装配） | |
| `config_hash` 记录新参数 | `runner.py:605-618` | 默认值不进哈希，保持历史哈希逐位不变 |
| CLI 开关 | `walkforward_eval.py:_build_parser`（`:1701-1765`）+ `backtest_fold`（`:779-793`） | 新增 `--buy-budget-denominator`、`--rebalance-drift`、`--target-weight`、`--max-single-weight` |
| **产物身份字段** | `walkforward_eval.py:1034-1082`（payload 组装） | 现在 `backtest.json` 顶层**没有** `config_hash`，也没有预算/再平衡字段（实测键集：`fold/fold_set/preds/price_basis/fee_mode/test_days/formal_acceptance/state_coverage/st_verification/test_window_actual/benchmark/execution/primary/grid/st_filter/train_protocol`）。不加字段则 W1 产物与 W0 **文件级不可区分** |
| **写入保护** | 新增独立守卫 | 实测两条都不拦：① `assert_out_root_writable('logs/walkforward_v2_halfyear', 'half_year', expanding_root='logs/walkforward_v2')` **不 raise**（`protocol_identity.py:645-673` 对「目录名含 half_year」直接放行）；② `assert_fold_artifact_protocol('logs/walkforward_v2_halfyear/F1/backtest.json', 'half_year', fold_set='v2')` **不 raise**（`protocol_identity.py:676-708` 只比对协议，不比策略参数）。因此仅靠现有守卫，W1 可以静默覆写 W0 基线目录 |
| 零漂移单测 | `tests/unit/backtest/test_cnn_adapter_target_semantics.py`（现有 `TestBuyBudgetDenominator` 在该文件 `:549-597`） | 默认参数下 `backtest.json` 与基线逐位相同 |

## Alternatives considered

1. **只用 `fixed_nav` 不写再平衡（即只做 W1 的预算半边）** — 本轮不纳入，**但不是因为「已测过所以无新信息」**。
   D0 八折已测过该处理（`entry_budget_fixed_nav_20261108.md`：联合 5/8 = 基线、收益非负 6/8→5/8，未晋级），
   但那是 **D0 折集**、**bs256 历史协议**下的结果，**不能**据此断言它在 half_year 十折上也无效——
   两套折集/训练协议/预测都不同。本轮不纳入的**唯一理由是把臂数控制在最小**
   （W0 vs W1 两条真正有差异的臂），避免额外一臂的算力。
   **归因缺口如实保留**：W1 相对 W0 **同时**改了
   两件事（预算分母 `actual→fixed_nav` 和新增再平衡意图），
   因此 **W1−W0 的差异无法单独归因于再平衡**。
   若需要分离，必须另立 note 预注册「`fixed_nav` + 无再平衡」臂。
2. **把 `rebalance_frequency > 1` 当作再平衡开关** — 落败：语义不同（它只是「隔 N 个
   信号日才调仓」），且 `execution_audit.py:132-133` 明确 `!= 1 → raise`，
   改动会与终端审计口径冲突。
3. **用 `PortfolioConfig.weight_rule="target_weight"` 让引擎按目标权重下单** — 落败：
   `weight_rule` 只在 `contracts/config.py:130` 声明，订单主路径
   （`run_account_backtest_from_orders`）未消费它；改造引擎超出本实验范围，
   也会让 W0 基线失去可比性。
4. **W2 采用「单笔预算 15%」或「每日硬 15% 保证」** — 落败：前者在目标 10% 下是
   纯冗余（见 §1 表 (a)），后者无法在 T+1/停牌/跌停/缺价下成立，会写成虚假声明。
   冻结为 (b) 后它本身也**代数恒不触发**，因此 W2 只保留为退化断言，不投入十折算力。
5. **完全删掉 W2、只留 W0/W1** — 曾考虑，落败：保留 W2 的参数位成本极低（同一份代码，
   只是 `max_single_weight=0.15`），而它能**把「15% 上限冗余」变成可执行断言**
   （`bind_count == 0` + 产物逐位等于 W1）；删掉后这一结论只剩纸面推导，无法回归保护。
   但**不因此**给它十折算力（只跑 F1/F10）。
5. **W2 同时加行业 35%** — 落败：`industry_constituent` 的 2021 版行业序列被反填到
   1999 年，按 `纳入<=t<剔除` 查询在 2013 年就会命中 2021 年才定义的分类，属真实前视
   （`NEXT_EXPERIMENT_PLAN.md` §6.0）。行业 PIT 未通过，故本轮只保留单股约束。
6. **在 expanding 折集上跑 W1/W2** — 未采用：half_year 是 objective 要求的训练协议，
   且两套协议结论不可互换；混表会制造不可解释的差异。本 note 只锁 half_year。
7. **预支当日卖单回款以抬高买入预算** — 未采用：引擎本身支持（先卖后买、`apply_sell`
   立即加 `available_cash`），但**信号时点无法知道卖单是否成交/成交多少**；
   预支要用预估额，会引入一次额外的设计选择（预估口径、失败回滚），并使订单流不可
   与 W0 单因素对照。本 note 冻结「不预支」，把该变体留给独立提案。

## 冻结规则（跑前锁定，不看结果改）

| 项 | 值 | 依据 |
|---|---|---|
| `target_size` | 100 | `walkforward_eval.py:157` `PRIMARY_TARGET` |
| `sell_buffer` | 500 | 同上 |
| `primary_threshold` | 600 | `walkforward_eval.py:161` `DEFAULT_PRIMARY_THRESHOLD` |
| `price_basis` | `raw` | `walkforward_eval.py:1719` 默认 |
| `fee_mode` | `historical` | `walkforward_eval.py:1728` 默认 |
| `dividend_tax_policy` | `pretax` | `walkforward_eval.py:150`/`:1731` 默认 |
| `st_policy` | `roster`（执行层）；`--st-filter` 关闭 | 基线 `F*/backtest.json` `st_filter={"enabled": false}` |
| `seed` | 42 | `walkforward_prereg_v2_20261109.md` §主 seed |
| `MAX_HOLDINGS` | 10 | `target_strategy.py:78` |
| W1 目标权重 | 0.10 | `NEXT_EXPERIMENT_PLAN.md` §7 |
| W1 漂移带 | ±3pp | 同上 |
| W1 权重分母 | `position.market_value / account.nav` | 见 §1 |
| W2 单股上限 | 0.15（语义 (b)） | 同上 |
| 行业上限 | 不启用 | PIT 未通过 |

**±3pp 的来源与风险（必须随结果一起报告）**：该阈值在 D0 单账户实测是
**1.61 个标准差**（观测触发占比 10.55% vs 同 σ 正态 10.78%），
且**固定阈值在不同时段的触发频率相差约 170 倍**（F6 0.11% vs F7 18.90%，
`docs/research/weight_drift_20261108.md` §0 第 3 条、§2.3）。因此：

- **不得看过结果后改 ±3pp**（`NEXT_EXPERIMENT_PLAN.md` §7「首次主跑后不按 F1/F5 收益
  改成更合适阈值」）。
- 也不得改用自适应/波动率归一化阈值——那是另一个需要独立预注册的假设。
- 该阈值的触发率在不同折之间天然不均，**不得**把「某折触发少所以结果接近 W0」
  解读为「策略不需要再平衡」。

## 十折身份与对比基线

- `fold_set=v2`、`train_protocol=half_year`、折名 `F1..F10`
  （`ACCEPTANCE_FOLD_NAMES_V2`，实测 `('F1'..'F10')`）。
- **逐折窗口必须与 `logs/walkforward_v2_halfyear/F*/backtest.json` 的 `fold` 段逐字段相同**。
  已实测（十折全查，`train_protocol=half_year`、`fold_set=v2`、`primary.target.threshold=600`、
  十折 `primary.target.peak_holdings` 均为 10）：

```
F1  train 2019-10-01~2020-03-31  val 2020-04-01~2020-09-30  test 2020-10-01~2021-03-31
F2  train 2020-04-01~2020-09-30  val 2020-10-01~2021-03-31  test 2021-04-01~2021-09-30
F3  train 2020-10-01~2021-03-31  val 2021-04-01~2021-09-30  test 2021-10-01~2022-03-31
F4  train 2021-04-01~2021-09-30  val 2021-10-01~2022-03-31  test 2022-04-01~2022-09-30
F5  train 2021-10-01~2022-03-31  val 2022-04-01~2022-09-30  test 2022-10-01~2023-03-31
F6  train 2022-04-01~2022-09-30  val 2022-10-01~2023-03-31  test 2023-04-01~2023-09-30
F7  train 2022-10-01~2023-03-31  val 2023-04-01~2023-09-30  test 2023-10-01~2024-03-31
F8  train 2023-04-01~2023-09-30  val 2023-10-01~2024-03-31  test 2024-04-01~2024-09-30
F9  train 2023-10-01~2024-03-31  val 2024-04-01~2024-09-30  test 2024-10-01~2025-03-31
F10 train 2024-04-01~2024-09-30  val 2024-10-01~2025-03-31  test 2025-04-01~2025-09-30
```

- **preds 来源**：`logs/walkforward_v2_halfyear_fullcalendar/F*/preds.npz`（十折均存在，
  27.1–38.5 MB；`preds_meta.json` 记录 `train_protocol=half_year`、
  `train_identity.train_protocol=half_year`、`label_mode=excess`、`horizon=10`）。
  **同一份 preds，不重训**。
- **基线**：`logs/walkforward_v2_halfyear/F*/backtest.json`（即 W0 产物本身）。
- **产物根（建议）**：`logs/walkforward_v2_halfyear_w1/`、`logs/walkforward_v2_halfyear_w2/`。
  **禁止写 `logs/walkforward_v2_halfyear/`**。
- **判定口径（与基线同口径）**：`annual`（`primary.target.annual`）、
  `primary.target.excess`（**年化**超额 = `annual − benchmark_declared.annual`，
  `walkforward_eval.py:666`；**不是**累计超额）、`peak_holdings`、
  `stale_mark_count`、`delisted_or_suspended_count`、`turnover`、
  `account_semantics.trade_fees`。
- **明确不在本实验范围**：#1 税后真实预算、#3 覆盖完整性（`ledger` 并集，需要
  `--write-ledger` 且只覆盖 primary，本实验不以此为判据）、#10 因果性宣告。
  W0/W1 比较**不**宣称任何一条正式验收判据通过；W2 只作退化断言。
- **同税/同 preds/同折配对**：W0/W1/W2 全部使用 `pretax`。仓库里正在跑的
  `logs/walkforward_v2_halfyear_taxstress/`（`--dividend-tax-policy
  cash_dividend_20pct_stress`）是**另一条口径**，**不得**混入本对照、也不得拿它当 W0 基线。
  配对必须同折、同 preds SHA、同税口径。

## 资源与耗时（不承诺总时长）

- 这些回测是 `preds.npz` → CPU/IO 密集（逐码读原始价 parquet + 公司行动 + 引擎），
  **不是 GPU 训练**；`--thresholds 600` 单折只跑 1 个 target 点 + 5 个 rolling 点，
  仍要构建完整原始价执行上下文。
- 已有实测（同折、同 `--thresholds 600`、20% stress 口径的
  `tmp/halfyear_taxstress_ledger.tsv`，`bt` 行；**仅作数量级参考，不是 pretax 计时**）：

| 折 | 耗时 |
|---|---|
| F1 | 1 分 45 秒 |
| F2 | 8 分 17 秒 |
| F3 | 2 分 23 秒 |
| F4 | 8 分 53 秒 |
| F5 | 2 分 28 秒 |
| F6 | 9 分 53 秒 |
| F7 | 2 分 3 秒 |

  逐折差异达 5 倍以上（原始价上下文构建与逐码 parquet 读取量不同）。
- **不给总时长承诺**：先跑 F1 单折计时再估算；估算值只作排期参考。
- **实际跑量（因为 W2 可证恒等，不需要十折重跑）**：
  - **W0**：已有产物即基线（`logs/walkforward_v2_halfyear/F*/backtest.json`），
    **不重跑**；只在实现 PR 的零漂移单测里重跑 F1 一次做逐位比对。
  - **W1**：**10 折**（唯一的处理臂）。
  - **W2**：**1–2 折**（建议 F1 + F10，端点覆盖）作为退化一致性断言；
    `bind_count == 0` 与产物逐位等于 W1 即可，不需要十折。
  - 因此总量约为 **W1×10 + W2×2 + 单测×1 ≈ 13 次单折回测**，不是 30 次。
    若负责人要求 W2 也跑满十折，那是冗余验证，需单独批准。
- **并发纪律**：**串行**，一次只跑一臂一折。主执行另有 taxstress 十折在跑，本实验不得与之并行读同一批 parquet。

## 开发性对照声明（必须显式）

- 这 10 折**已被反复使用**：expanding 6/10、half_year 6/10、18 点网格、7 阈值邻域、
  ledger 并集、E 组、网格 1、seed 集成等。**它不是新的干净考试。**
- 本实验是**开发性对照**。任何臂「通过 8/10」都**不构成**项目验收通过，也不解除
  ST / 行业 PIT / 税务门禁（`formal_execution_gate_passed=false` 不变）。
- 2026-01~08 属烧掉样本，不得用于验收；2026-09 不可验收。
- 任何通过都只能写「在本 10 个已用历史窗口上的开发性结果」。

## 边界与不能下的结论

- **既有文档给出的建议是「不启动 W1/W2」**：`docs/research/weight_drift_20261108.md`
  §0 / §8 结论段明确写「当前建议：不启动 W1/W2，也不扩自适应阈值」，理由是
  **未模拟执行路径、收益方向未知**。本 note 不推翻该建议，只把「若要测，应怎样冻结」
  写成可评审的提案；**未获批准前不启动**。若要启动，必须先接受
  「该建议基于静态诊断而非收益证据」这一前提，并承担 §资源 与 §开发性对照声明 的代价。
- **不得**说「W1 是唯一有依据的方向」。18 点网格、rolling、E 组、标签口径都只是
  在本输入集上未通关，不排除它们在其他参数/时段有效。
- **不得**说「满仓导致失败」或「beta≈1 是原因」。F10 的 beta/alpha 估计在不同
  估计方式下符号相反（全样本 OLS beta 1.1306 / alpha 负；滚动 20 日均值 beta 0.6679 /
  alpha 正），只可记「估计不一致」，不可作机制解释。
- **不得**把 W0/W1 结果与 expanding 协议结果混表；两套协议训练窗长度不同
  （expanding 4.75–9.25 年 vs half_year 恰半年），结论不可互换。
- **不得**把 `fixed_nav` 的已实现分支当成「持有期风险已受控」。
- **不得**把 W1−W0 的差异说成「再平衡的效果」：W1 同时改了预算分母，两个处理共变
  （见 `## Alternatives considered` 第 1 条）。
- **不得**在结果出来后调 ±3pp、15%、或新增行业约束来「救」某一臂。
- **不得**把原 18 点网格产物（`logs/walkforward_v2_halfyear/F*/backtest.json` 的
  `grid.target` 18 行）或 7 点阈值产物（`logs/walkforward_v2_halfyear_7thr/`）里的
  #7/#9 诊断值当作本实验的判据输入。**注意区分**：
  - `--thresholds 600` **只产生 1 个 target 点**（`:953-965` 走显式阈值分支）
    加上 `TOPN_GRID` 的 5 个 rolling 点（`:155`、`:1005`），**不会**产生 18 点粗网格；
    18 点来自 `--thresholds` 缺省时的 `TARGET_SIZE_GRID × SELL_BUFFER_GRID`
    （`:153-154`、`:966-968`），是**主档既有产物自带的** `grid.target`。
  本实验固定 `--thresholds 600`，因此**其产物里不会有 18 点网格**；
  需要 18 点读数时只能引用既有主档产物，不得混为一谈。

## Plan（执行顺序，本 note 不启动）

1. **先实现，独立 PR**：
   - `target_strategy` 新增 `rebalance_drift` / `target_weight` / `max_single_weight`
     与 `_rebalance_orders`；默认全部关闭。
   - `runner` 参数与 `StrategyBuildRequest` 透传；`config_hash` 记录非默认值。
   - `walkforward_eval` 新增 `--buy-budget-denominator` / `--rebalance-drift` /
     `--target-weight` / `--max-single-weight`，并把实际策略参数写入 `backtest.json`
     （否则产物不可区分）。
   - **写入保护**：新增守卫，拒写 `logs/walkforward_v2_halfyear`（实测现有
     `assert_out_root_writable` 与 `assert_fold_artifact_protocol` 都不拦该路径）。
   - **零漂移单测**：
     (i) 默认参数（`actual`、无再平衡）下重跑 F1，`backtest.json` 与
     `logs/walkforward_v2_halfyear/F1/backtest.json` 逐位相同；
     (ii) `target_weight=0.10 + max_single_weight=0.15` 在构造的各场景下
     `max_single_weight_bind_count == 0`（该条作为「允许两臂相同」的断言）。
   - **归因分离（可选，需另立 note）**：若要求 W1 的效应可归因到再平衡，需要额外
     一条「`fixed_nav` + 无再平衡」臂。**本 note 不纳入**，只记录这一归因缺口。
2. **F1 单折冒烟**：W1 与 W2 各一次（W0 用基线），记录耗时、成交笔数、`turnover`、
   `trade_fees`、减仓触发次数、`max_single_weight_bind_count`、缺价/锁定阻塞计数。
3. 冒烟通过后**串行**跑 **W1 × 10 折**；**W2 只跑 F1 + F10** 做退化断言
   （若负责人要求满十折，需单独批准）。
4. 汇总：与 W0 **按折配对**比较 `annual`、`excess`、`peak_holdings`、`stale_mark_count`、
   `delisted_or_suspended_count`、`turnover`、`trade_fees`，并同时报告
   ±3pp 在各折的实际触发率（用于说明阈值不均，不用于改阈值）。

## 验收清单（本实验范围内的自检，不是项目验收）

- [ ] 实现 PR 的零漂移单测：默认参数重跑 F1，`backtest.json` 与
      `logs/walkforward_v2_halfyear/F1/backtest.json` 逐位相同（**只 F1，不重跑十折**）
- [ ] W1/W2 产物根与基线根物理隔离，且被写入保护拒绝覆写基线根
- [ ] W1/W2 产物含可区分的策略参数记录（预算模式、目标权重、漂移带、单股上限）
- [ ] 同折、同 preds SHA、同 `pretax`；未混入 `*_taxstress`
- [ ] `max_single_weight_bind_count == 0`（W1 十折 + W2 两折）；W2(F1/F10) 的
      `backtest.json` 与同折 W1 **逐位相同**；不等则先修实现，不解释为结果
- [ ] 报告 W1 与 W0 的**逐笔证据差异**（`turnover`/`trade_fees`/`filled`/
      `realized_sells_resolved`/`end_state.positions`），不以「收益相同」代替
- [ ] 所有结论标注「开发性对照，10 折已反复使用，不构成验收」

## Consequences

- 若 W1 在 10 折上仍 ≤6/10，只说明「按 10% 目标 + ±3pp 带再平衡」这一组合无效，
  不说明仓位设计整体无效，也不说明信号层无改进空间。
- 若 W1/W2 逐折**收益数值**与 W0 相同，**只说明账面收益相同，不推出交易路径相同**。
  收益相同也可能来自「不同的成交集合恰好同收益」。要判断路径是否一致必须比对
  逐笔证据：`ledger.jsonl`（`--write-ledger`，只对 primary 落盘）、
  `fill_audit`（`filled`/`illegal_fills`）、`turnover`、`trade_fees`、
  `realized_sells_resolved`、`end_state.positions`。
  **不得**用「收益相同」当「无行为差异」的证据（与此前 ledger / 7 点审查的契约一致）。
- 引入再平衡会提高 `turnover` 与 `trade_fees`；**只有联合判定改善且风险指标不变差**
  才谈得上晋级，不得以「回撤变小」单独宣告成功。
- 本 note 冻结后，阈值、臂定义、产物根、判据口径均不可看结果后更改；任何偏离按
  `NEXT_EXPERIMENT_PLAN.md` §7 的记录要求单列。

## 交叉引用

- 分批买入/卖出是**另一条**提案：`docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md`
  —— 它改的是「一次买入/卖出拆成多批」的成交节奏，本 note 改的是「持有期权重目标」，
  两者机制不同，不可互相替代，也不合并实验矩阵。
- `fixed_nav` 建仓预算的结果与边界：`docs/research/entry_budget_fixed_nav_20261108.md`。
- 权重漂移的静态证据：`docs/research/weight_drift_20261108.md`。
- 十折结果：`docs/research/walkforward_v2_halfyear_results_20261112.md`。

## 附：half_year 18 点网格的 7/10（本 note 冻结时新发现）

本节只补一条**事实与边界**，**不修改**上文任何既有结论、臂定义、冻结规则与验收清单。

### 事实

- half_year v2 十折的 18 点交易参数网格中，`(target_size=100, sell_buffer=0)`
  （`threshold=100`）的联合通过数（`annual >= 0` 且年化 `excess > 0`）为 **7/10**，
  未通过折 = **F3、F6、F7**；主档 `(target_size=100, sell_buffer=500)`（`threshold=600`）
  为 **6/10**，未通过折 = F3、F6、F7、F10。
- 18 点分布：7/10 = 1 点、6/10 = 8 点、5/10 = 6 点、4/10 = 3 点。
- 逐点明细、逐折数值与全部边界声明见
  `docs/research/walkforward_v2_halfyear_results_20261112.md` §4.1.2（本文档权威处）。

### 对本 note 的影响（三条，均为限定而非放宽）

1. **不推翻「W0 基线 = 主档 `(100,500)` / `threshold=600`」这一选择。** 主档是预注册事前
   指定参数；本 note 的 W0/W1/W2 一律固定在 `(100,500)` / 600，**不因事后看到 7/10 而改为
   `(100,0)`**。事后按结果替换锁定参数属于预注册禁止的操作（`NEXT_EXPERIMENT_PLAN.md` §7）。
2. **必须记录「无需再平衡也可能到 7/10」这一事实。** 它意味着 W1/W2 的结果必须与
   **主档 6/10** 对比（同折、同 preds、同 `pretax`），**不得**声称「仓位设计是唯一可能改善的路径」，
   也不得把 W1/W2 相对主档的差异当作「唯一可动维度」的证据。上文「不得说 W1 是唯一有依据的方向」
   与本节一致。
3. **`(100,0)` 与主档不是同一执行规则，两者不可直接比较优劣。** `sell_buffer=0` 使
   `threshold = target_size + sell_buffer = 100`，与主档 600 相差 500；18 个 threshold
   互不重复，`target_size` 与 `sell_buffer` 对 threshold 不可分离，因此 7/10 不能归因于
   「买入带宽」或「退出阈值」任一单独机制。

### 附加边界（与 §4.1.2 同口径，此处复述以免误用）

- 7/10 **仍 < 8/10 门槛**，**不构成验收通过**；`#4 = 6/10` 的主结论与所有门禁状态不变。
- `(100,0)` 的 7/10 是**账面代理口径**；其 F8 为 `stale_mark_count=1`
  （`002089.SZ` 476,000 股 @ 0.24 = 114,240 元，占期末 NAV 9.9974%）。按期末 stale 市值归零
  静态情景重算，F8 年化 +30.29% → +5.72%（#1 仍过）、年化超额 +5.66pp → −18.91pp（#2 翻负），
  即 **`(100,0)` 在归零敏感性口径下为 6/10**。
- 18 点网格**无逐笔 ledger**（`--write-ledger` 只对 primary 主档落盘），该 7/10 只覆盖
  #1+#2 的账面联合定义，**不覆盖 #3 占用并集**。
- expanding 折集同一 18 点网格最高为 **6/10**（`docs/research/grid18_param_stability_20261111.md`
  §3/§7），两套协议训练窗不同，**7/10 与 6/10 不可横向比较**。
