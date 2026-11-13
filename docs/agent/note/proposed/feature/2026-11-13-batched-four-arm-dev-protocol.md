# Agent Note: 分批四臂（A/B/C/D）开发性对照协议

Status: proposed — band100及跨折提案仍未执行；固定F1/band10四臂已完成，结果不覆盖§8旧族或未来band100政策

## Problem

需要回答「只分批买 / 只分批卖 / 两者同时」相对不分批基线的增量效果。仓库里存在两套分批实现（见[身份 note](2026-11-13-batched-implementation-identity.md)），必须先写清本实验用哪套、固定什么、变什么，否则产出不可解释。

本 note 的共同band100提案尚未运行；固定F1/band10的开发四臂已真实完成，见[四臂结果](../../../../research/halfyear_four_arm_f1_band10_20261114.md)。已闭G-A仍见[退化门报告](../../../../research/halfyear_gate1_f1_20261113.md)。两者均不是预注册§8旧族复现，不修改其16+3网格。

固定 F1/band10 的执行范围与身份绑定见[band10 执行 note](../../implemented/feature/2026-11-13-four-arm-band10-run.md)；本 note 的 band100 提案仍不继承其覆盖。

## Proposal

### 实现：`batched_v2.BatchedOrdersStrategy` + `BatchedPolicyV2`

- `filled` / `settled` 分别由成交及终态回报更新；发单记账、资格取消等状态变化另按各自路径发生（`batched_v2.py:180-196,203-273,374-376,1065-1068,1227-1247`）。持仓事实只取自 core，支持占用并集（`batched_v2.py:1077`）。
- `run_cnn_backtest` 支持 `strategy_factory(request)` 注入：参数是 `StrategyBuildRequest`，返回策略对象或 `StrategyBuildResult(strategy, portfolio_top_n=100)`（`runner.py:322,348-354,474-492`）。固定 F1 的 `halfyear_gate1_run.py` 已复用该能力。

与旧 §8 族的分界：预注册 §8.7 指定的是 `staged_policy_sweep.py` → `batched_order_strategy.BatchedOrderStrategy`（默认 `exit_rank=20`/`entry_band=10`/`cash_reserve=0.005`，并用 `BatchedPolicy.continuity`）。D0 旧族**已经跑过** 8 折 16+3（`logs/walkforward/F1..F8/staged_backtest.json` 存在），未跑的是 v2 / half_year 协议。旧类的身份本身是明确的，不存在「旧族不知道用哪个类」的问题。

`B_continuity` 只是旧类字段，**不是**本实验的阻塞项；只有当将来要把旧 16+3 网格迁移到 `batched_v2` 时，才需要它的映射方案。

### 未来开发四臂提案（共同固定，仅分批参数不同）

| 臂 | 入场 | 退出 | 说明 |
|---|---|---|---|
| A（比较基线） | 现有 target 策略，`strategy_factory=None`（`target_size=100, sell_buffer=500`） | 同左 | 不是分批实例 |
| B（只分批买） | `tranches=3, interval=3` | `exit_tranches=1` | |
| C（只分批卖） | `tranches=1` | `exit_tranches=2, exit_interval=3` | |
| D（两者） | `tranches=3, interval=3` | `exit_tranches=2, exit_interval=3` | |

**B/C/D 共同固定值（未来开发提案，不纳入已完成 F1 的执行轴）**：

```
weight_mode   = equal
entry_band    = 100        ← 分批臂的候选带与续建资格（非 §8 的 10）
exit_rank     = 600        ← 与主档 threshold=600 同口径（非 §8 网格的 20）
max_holdings  = 10
cash_reserve  = 0.0
lot_size      = 100
```

上述 policy 值适用于未来 B/C/D 提案；A 使用表中 target 构造路径，不把分批 policy 字段当成 A 的实参。已完成的 F1 退化门中，A_deg 显式 `entry_band=10, tranches=1, exit_tranches=1, interval=3, exit_interval=3, weight_mode="equal", exit_rank=600, cash_reserve=0.0, max_holdings=10, lot_size=100`，并显式 `portfolio_top_n=100`。历史名映射为 `A_baseline_v2` → A 的 target 角色、`B_degenerate_tranches1` → A_deg/G；历史实例只属于 expanding F10。

`entry_band=100` 既是 `BatchedPolicyV2` 的代码默认值，也是本组合引入的新自由度；**默认值相同不等于继承预注册**。当 `tranches>1` 时，`entry_band` 在实现里同时控制「续建资格」与「新候选」两件事（`batched_v2.py:1065-1072` 逐 code 复核 `rank > entry_band` 则取消剩余腿并 `mark_abandoned`；`batched_v2.py:1090-1097` 新候选按名次截断），因此它不等同于主档的 `target_size`。批数与间隔等参数粒度在旧 §8 有出处，不代表整个新组合已被预注册。

### 退化等价门（G-A 当前完成 F1/band10 1 折）

| 门 | 内容 | 当前状态 |
|---|---|---|
| G-A | F1 A_deg（`entry_band=10, tranches=1, exit_tranches=1`）与 A（target）在同一冻结快照、等同执行上下文下逐日逐笔等价 | **PASS，完成 1 折**；源执行 `6dbdf52`，不外推至 band100/其他折 |
| G-B | B/C/D 各臂逐日持仓并集 ≤ 10（三 scope） | F1/band10三scope观测峰10、超限0；不覆盖跨折carry/其他折 |
| G-C | C/D 分批退出在 T+1 锁定/跌停/停牌下的场景区分证据 | NOT_VERIFIED；观察接线已落盘但本折zero-request trace为空，不能由exit_retry计数推断场景通过 |

已完成的 G-A 仅是 **F1、A_deg entry_band=10** 的同快照、等同上下文比较。G-A驱动在同一child中顺序运行两臂，各自新建账户/策略并重建context；这是一种实现选择，不是等价证明的科学必要条件。`entry_band=100`只保留为未来提案，须重新评估覆盖；新四臂不自动扩成十折。

旧 `gate1_run.py` 仍是 expanding F10、产物限 `logs/gate1`，其 PASS 不转移至 half_year。当前独立驱动 `halfyear_gate1_run.py` 已实现并验证 F1/v2/half_year 身份与路径校验，默认 dry-run，真实执行须显式 `--execute`；产物固定在执行 tree 的 `tmp/halfyear_gate1/<generation>`，generation 独占且不复用。

执行 tree 须 clean，`--source-repo` 独立声明 checkpoint/训练身份根；固定 CPU frozen-NPZ 回放、无模型推理。状态 DB consumer 保留 Z: drive access locator，canonical 路径用于输入身份/锁并在消费前后校验映射。CLI 与 launcher 用法见[脚本 README](../../../../../scripts/research/README.md)。这不改变旧 sweep 的 `_staged` 写入规则。

### 门禁内容（F1 已实测，其他政策/场景仍需独立覆盖）

- 实例身份 + observer 接线：`orders_for` 使用的同一策略实例，其 `on_update` 必须实际收到每个应订阅事件。gate1 用迟绑定 `_DelegateObserver`（`gate1_run.py:377-390`）把事件转给工厂里构造的实例，这是现有接线方式之一。真实要求是 factory 与 extra observer 的初始化次序正确（runner 先调 `strategy_factory(request)`、后 `_assemble_observer`，`runner.py:489` vs `runner.py:540`）、不漏订阅、不接错实例、不重复投递，`on_update` 异常 fail-closed。
- 显式 `portfolio_top_n=100`（`gate1_run.py:419` 的写法可照抄）；`corporate_actions` 开启时传入同一 `ExecutionOccupancy`；observer 顺序固定 占用 → extra → ledger（`runner.py:256-281`）。
- F1退化门A_deg实测回调594次、duplicate/stale均0；新四臂B/C/D分别723/684/806次且duplicate/stale均0。各自证据只覆盖其固定政策，不是其他组合的既得结论。
- 原始成交 `trades_raw` ↔ `trades.parquet` 自检；同版本逐日 NAV 位模式、成交多重集、意图比较，另报 slots>0 且 candidate 非空的实际覆盖数，防止空覆盖通过。
- `config_hash` 跨臂**预期不同**，不得用相等做门禁；它只能标识输入组合，不标识实现类。
- 三 scope 持仓并集（`row_post_state` / `all_states_pre_post` / `daily_decision`）联合 ≤ 10；空槽/非空日数、缺日计入不完整。
- 声明窗与结算 buffer 窗分开统计；NAV 须由 `account_snapshots` 或显式含 unlisted 估值的口径重建，不得用 ledger 最后一行冒充声明末日。
- 历史 half_year 归档产物只能作诊断比较，不能当同版本逐位基线；`backtest.json` / `summary.json` 没有逐日 NAV 或逐笔成交数组，不能据此恢复逐位基线。

G-C当前实现为 `ZeroRequestKind.COMPLETE/WAIT` 两态及原因字段（`batched_v2.py:55-67,379-393`）。四臂驱动已逐事件观察并落盘，但本折zero-request trace为空，场景区分仍未验证；不得宣称三态已实现，也不能由exit_retry1推断T+1/跌停/停牌下的分类正确性。

### 证据引用与判据

引用退化证据时必须绑定：代码与文件哈希、policy/执行上下文、preds/checkpoint/数据、fold 与协议、以及 slots>0 的非空事件覆盖。任一实质变化都需重新评估覆盖，不能写成「对任何后续实验永久有效」。`tranches>1` 不能借退化的 PASS 宣称分批语义已通过。

判决沿用预注册判据，不新造：`#1` 单折年化 ≥ 0、`#2` 单折年化超额 > 0、`#3` 任意交易日持仓并集 ≤ 10、联合通过 ≥ 8/10。臂间只报完整政策绩效（`annual`/`excess`/`max_drawdown`/`turnover`），不把差异归因纯粹分批机制（C 改了退出节奏、D 两者都改）。

税务口径：当前只有 pretax 与独立的 20% 股息税压力代理，正式 #1（税后真实资金预算）未关闭；代理结果不得写成正式过门。

## Alternatives considered

- **沿用 `staged_policy_sweep.py` + `BatchedOrderStrategy` 跑本次四臂**：落败为主要路径。其默认 `exit_rank=20`/`entry_band=10`/`cash_reserve=0.005` 会替换主档退出与预算口径，差异混杂退出阈值效应；且它没有 half_year 退化证据。旧族本身的 16+3 已跑（D0），但那不是本次问题。
- **把 gate1 的 A_baseline_v2 直接当四臂的 A**：落败。A_baseline_v2 是 expanding F10 单折的 target 基线，而本次 A 必须在 F1 half_year 的等同上下文里现跑；且 A 与 A_deg 是两个不同角色，不能合并命名。
- **用 `exit_rank=20` 对齐 §8 以复用其判据**：落败。§8 判据问「分批族能否替代 §4 主参数」，本次问「主档加分批是否有增益」，混用会同时污染两个结论。
- **不跑 A 臂，直接用历史 `backtest.json` 作基线**：落败。A 必须与 A_deg 同批、同快照、同上下文产出，否则「等价」只是假设。

## Consequences

- 本实验结论不能用于宣告预注册 §8 分批族通过或失败；§8 网格在 D0 已跑、在 v2/half_year 未跑。
- G-A完成F1/band10 1折，固定F1/band10的B/C/D也已完成真实采集；G-C仍缺实际场景覆盖，其他政策/折不能继承。
- 未来 B/C/D 提案保留 `entry_band=100`/`exit_rank=600`/`cash_reserve=0.0`；F1 的 band10 结果不得自动继承至 band100。
- 现有退化与四臂驱动均支持固定F1；本份产物不覆盖十折、band100或跨折连续账户。
- [单折报告](../../../../research/halfyear_gate1_f1_20261113.md)不改变整体 half_year 十折账面 6/10、归零 5/10、正式税后 #1 未关闭及数据源 PIT 仍为假设边界的状态。
