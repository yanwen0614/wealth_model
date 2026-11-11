# Agent Note: 分批 v2 下单生成器（成交驱动 + 双轨进度）

Status: implemented — `batched_v2.orders_for` 已落地，C1–C5 契约以真实 core 夹具通过

## Problem

旧 `batched_order_strategy.BatchedOrderStrategy` 有三处已确认的语义缺陷：

1. `next_tranche += 1` 发生在**发单时**，于是「发过」被当成「已持有」：首个半仓卖单被 T+1
   锁定整单拒绝后，状态机仍记为该批已完成。
2. `first_exit_done = True` 同样在发单时置位，退出分片的第二段与「实际卖出多少」脱钩。
3. 构造期 `entry_band > max_holdings -> ValueError` 把候选带名次与槽位数混为一谈。

同时新实现需要**只靠 `AccountView` 读持仓**：观察者路径的 `AccountState.positions[code]`
是 `float`，策略路径才是 `PositionSnapshot`。若实现里混用，写成 `.shares` 会在观察者
路径 `AttributeError`，或更糟：用 `int(...)` 静默吞掉形状错误。

## Decision

### 1. 三轨进度，只有一轨由成交推进

`EpisodeState` 同时维护：

| 字段 | 由谁推进 | 语义 |
|---|---|---|
| `tranches_issued` | `note_issue` | 发过几腿（含在途） |
| `tranches_settled` | `on_terminal`（首次） | 几腿**已结束**（成交/拒绝/部分成交都算结束） |
| `tranches_filled` / `filled_shares` / `spent_cash` | `on_fill` | 实际成交证据 |

日程只看 `tranches_settled`：「下一腿到点」= 上一腿 TERMINAL。持仓与达标只看
`filled_shares` + `hold_state`。`tranches_issued > tranches_settled` 表示有在途腿，此时
`orders_for` 不得下发下一腿（core 无撤单接口，note F.3）。

「结束」与「持有」分开是必要的：`PARTIAL` 之后该腿按 note A.6 #2/#4 不再补足，但它已经
确实持有部分仓位；`REJECTED` 之后该腿结束但持有为零。两者共用「腿结束」这一事件，却
对持仓给出相反结论。

### 2. 退出同样成交驱动

`begin_exit` 在触发日冻结 A 腿目标（`(held // 2) // lot * lot`），`on_exit_fill` 累加
`exit_filled_shares`，B 腿最早索引 = `exit_leg_a_completed_index + k_exit`。该索引取
**首次观测到达标的信号日索引**，由观察者 FILL 更新（执行日开盘、当日信号之前）写入；
不在 `orders_for` 里根据「当日 filled 已够」二次推断。

`exit_tranches == 1` 不落任何状态：逐日重判 `rank > exit_rank`，请求 `held` 全量、不扣
`locked`（note A.6 #6 / R3），不设 `leg_a_completed_index`。

### 3. `entry_band` 是名次上限，不是槽位数

`BatchedPolicyV2` **不校验** `entry_band <= max_holdings`：冻结 note 的取值是 100（候选
带），名额由 `max_holdings` 单独约束。首腿按候选带取前 `entry_band` 名中未占用者、
截断到空槽；续建腿只按 `rank <= entry_band` 复核，不复用槽位数，因此 rank 11–100 的
续建资格不会被打掉。

### 4. 25,000 元只是成本分界

「佣金万2 + 最低 5 元」下，单笔成交额低于 25,000 元即被佣金下限绑定——这是成本归因与
笔数统计的分界。实现不据此抬高 `cash_amount`、不做小单过滤、不设预算下限。建仓预算
只有 `episode_target × w_i` 与当日 `available_cash` 两个输入。

### 5. 证据契约用真实 core 验证

C1–C5 不以替身断言通过：C1 用真实引擎同时捕获策略侧 `AccountView` 与观察者侧
`post_state`；C2 用真实策略 `orders_for` 取回 1500 并交给 `apply_sell` 验证整单
`LOCKED_POSITION`；C3 在真实 `orders_for` 上取回 400；C4/C5 用 `ResultStore` +
`ExecutionLedgerObserver` 跑真实引擎，并构造「丢 TERMINAL」「仅 FILL 事件」两个反事实
负例，断言对账必须失败。

### 6. 生命周期：关闭条件两侧都是硬边界

`_reconcile` 关闭 episode 需要**同时**满足：快照已知且平仓、该 code 不在
`occupancy.occupied_codes`（未上市送转权益仍占名额，保留 episode 与退出进度）、无在途
建仓腿、无在途退出腿，且「不会再有新事件」——`settled >= tranches`、`abandoned`、
`carry`、首腿零成交、或已进入退出，任一成立即可。

必须显式认 `abandoned` 与 `carry`：它们的剩余建仓腿**永远不会结束**，只等
`settled >= tranches` 会让 episode 永久占槽，`max_holdings` 满额后新候选无法买入。
反向也不能统一删除：`occupancy` 仍有该 code 时必须保留，否则权益上市当日退出进度丢失。

### 7. 全事件幂等：先丢弃重复事件，再改状态与快照

`on_update` 在任何状态推进与 `on_snapshot` 之前按 `(event_id, sequence_no)` 去重，
并对快照额外做 `sequence_no` 单调守卫。只按 `fill_id` 去重不够：它保住了
`filled_shares`，却挡不住旧事件的 `post_state` 覆盖当前快照，形成「计数对、持仓错」的
静默漂移。SNAPSHOT 阶段的 `order_id`/`fill_id` 都是 `None`，只有全事件键能覆盖。
同一 `event_id` 配不同 `sequence_no` 属身份矛盾，显式失败而非静默接受。

### 8. carry 持仓走同一退出状态机

无 episode 但账户有持仓（跨折携带 / 送转上市）时，`orders_for` 先为该 code 建立
`carry=True` 的 episode（`tranches_issued=0`，不产生任何建仓腿），再走与普通持仓完全
相同的退出判定。这样 `exit_tranches=2` 在 carry 场景同样生效（1500 → A 腿 700），
不会静默降级为整仓 1500。carry episode 的 `episode_id` 由 book 级分配器给出，不复用
已关闭 episode 的 id（见
`implemented/bug-fix/2026-11-10-batched-order-id-cross-instance.md`）。

## Alternatives considered

| 备选 | 落败原因 |
|---|---|
| 只删 `skip` 与 `self.fail(...)` | 原测试不含真实策略调用与核心夹具（C2 从未调 `orders_for`、C5 只做字符串自等），删标记得到的是假绿 |
| 保留旧 `BatchedOrderStrategy` 并改其推进点 | 该文件服务 D0 旧链路（后复权 + force 清算 + 标签耦合 preds），改它会破坏 D0 产物可复现性；且它无 `occupancy`、无「无 episode 卖出分支」 |
| 用 `tranches_filled` 同时承担「腿结束」与「有成交」 | `PARTIAL` 腿会重复触发下一腿（该腿已结束但 `tranches_filled` 未反映后续）；`REJECTED` 腿则永不到点 |
| 沿用 `entry_band <= max_holdings` 不变量 | 与冻结 note 的 `entry_band=100` 直接冲突，且会把 rank 11–100 的续建资格一刀切掉 |
| 用 25,000 元做最小下单额 / 小单过滤 | note 表项 11 与 §7 明确它只是佣金下限绑定分界；据此改预算等于未经授权新增交易规则 |
| 在 `orders_for` 里用「当日 filled 已够」推断 `leg_a_completed_index` | 该推断依赖策略回调时机，观察者路径拿不到同日信号索引；改由 FILL 更新写入才两路径一致 |
| 用 `(side, instrument_id, execution_time)` 唯一化做层 2 匹配 | 同码同向同开盘可有多张订单（分批、同日多 episode），该键不唯一 |
| 只按 `fill_id` 去重而不做全事件去重 | `filled_shares` 正确但旧 `post_state` 覆盖新快照，持仓回退且无告警 |
| carry 持仓直接整仓卖出并声明「不支持分批退出」 | 会让 `exit_tranches=2` 在 carry 场景静默等价于 `1`；同一 policy 在不同持仓来源下语义不一致 |
| `_reconcile` 统一保留或统一删除 | 两方向各有硬边界：`occupancy` 占位必须保留，`abandoned` 平仓必须关闭；统一规则必然错一侧 |

## Consequences

- `tranches_issued > tranches_settled` 成为「有在途腿」的唯一判据，`abandoned` 也不再
  由「全部批次已发出」单独置位，而由「续建腿资格复核失败」置位（note A.6 #5）。
- 首腿被拒（零成交 + 快照空仓）即删 episode 并允许当日重试，不设冷却（note A.6 #1）。
  身份由 book 级分配器保证不复用（`episode_id` 与 `order_id` 同属一个账本），因此同一
  code 的多次重建、以及「同一 book 上换策略实例」都不会撞 id；作用域与跨进程边界见
  `implemented/bug-fix/2026-11-10-batched-order-id-cross-instance.md`。
- `_reconcile` 认 `abandoned` 关闭后，`max_holdings` 名额当日释放；被关闭 code 若仍在
  `entry_band` 内会被当日重新开箱（新 `episode_id`），与「不设冷却」一致。
- 观察者路径新增两个计数器：`duplicate_event_count`（重复投递）、
  `stale_snapshot_count`（序号更早的晚到快照），均为可观测信号而非静默丢弃。
- 尚未做：第一门（`tranches=1, exit_tranches=1` 与 v2 主档逐日逐笔等价）、四臂回测、
  `runner.py` 的策略工厂接线、`occupancy` 扇出顺序的端到端验证。本 note 只覆盖
  下单生成器与 C1–C5 契约，不代表四臂已冻结或已验收。
- 已知缺口：`EpisodeState.note_issue` 只做 bookkeeping，日程纪律由策略层强制；若有人
  绕过 `orders_for` 手工发单，`tranches_issued` 会偏离实际订单流。
- 已知缺口：carry episode 只有退出腿，`episode_target`/建仓腿恒为 0；若后续要报告
  carry 的建仓归因，需要另行从历史折带入，本层不推断。

