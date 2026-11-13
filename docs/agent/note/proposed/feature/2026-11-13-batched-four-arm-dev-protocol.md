# Agent Note: 分批四臂（A/B/C/D）开发性对照协议

Status: proposed — 四臂定义已冻结（本 note），但 half_year 十折退化验证计划与开跑授权尚未完成；不冒称覆盖预注册 §8 旧策略族

## Problem

用户要求回答「只分批买 / 只分批卖 / 两者同时」相对不分批基线的增量效果。仓库里有两套分批实现（见 `2026-11-13-batched-implementation-identity.md`），必须先冻结本实验用哪套、固定什么、变什么，否则产出不可解释。

本 note 冻结的是一次**新的开发性对照实验**，不是预注册 §8 旧策略族的复现，也不修改其 16+3 网格。

## Decision

### 实现：`batched_v2.BatchedOrdersStrategy` + `BatchedPolicyV2`

选它的理由：
- 已有与 half_year 主档同源的退化证据（expanding F10，`plan.json` 实测 `exit_rank=600`）
- 成交驱动（推进只由 `on_fill`）、持仓事实只取自 core（`AccountState`/`AccountView`）、占用并集支持
- `run_cnn_backtest` 已支持 `strategy_factory` 注入（`gate1_run.py:510` 实测），无需改 runner

明确不选 `staged_policy_sweep.py` 的 `BatchedOrderStrategy`：本次四臂**不冒称覆盖**预注册 §8，因此 `B_continuity`（该实现独有字段）不阻塞本实验，也不得被悄悄算作已验证。

### 四臂定义（共同冻结，仅一处不同）

| 臂 | 入场 | 退出 |
|---|---|---|
| A（基线） | `tranches=1` | `exit_tranches=1` |
| B（只分批买） | `tranches=3, interval=3` | `exit_tranches=1` |
| C（只分批卖） | `tranches=1` | `exit_tranches=2, exit_interval=3` |
| D（两者） | `tranches=3, interval=3` | `exit_tranches=2, exit_interval=3` |

**四臂共同固定值（冻结，不分臂变化）**：

```
weight_mode   = equal
entry_band    = 100        ← 与 half_year 主档 target_size=100 同口径
exit_rank     = 600        ← 与主档 threshold=600 同口径（这是与 §8 网格 exit_rank=20 的关键差异）
max_holdings  = 10
cash_reserve  = 0.0
lot_size      = 100
```

**为什么 `exit_rank=600` 而不是 §8 的 20**：本实验要回答的是「在主档退出规则下，加分批是否有增益」。若用 `exit_rank=20`，退出规则本身被替换，差异会混杂退出阈值效应，无法归因于分批。这是本实验与 §8 网格的**有意偏离**。

**A 臂身份**：A 必须与 `run_cnn_backtest(mode="target", target_size=100, sell_buffer=500)` 逐日逐笔等价。这是四臂可解释性的前提。

### 退化验证计划（开跑前置，未完成）

已知：gate1 PASS 只覆盖 **expanding F10 单折**，且是 `BatchedPolicyV2(exit_rank=600)`。它证明的是 `tranches=1/exit_tranches=1` 与 target 基线等价，**不等于 half_year 十折退化验证已通过**。

开跑前必须补：

| 门 | 内容 | 覆盖 |
|---|---|---|
| G-A | A 臂 vs `mode="target"` 在 half_year 十折逐日逐笔等价 | 10/10 折 |
| G-B | B/C/D 各臂的 `peak_holdings ≤ 10` 且占用并集超限 = 0 | 10/10 折，逐日 |
| G-C | C/D 臂的分批退出在 T+1 锁定、跌停、停牌下的 `ZeroRequestKind` 三态自证 | 逐事件 |

G-A 未通过前，B/C/D 的任何差异都无法归因于分批。

### 判决口径（沿用预注册 #1/#2/#3，不新造判据）

| # | 判据 | 门槛 |
|---|---|---|
| 1 | 单折税后年化 ≥ 0 | 10/10 |
| 2 | 单折年化超额 > 0 | 10/10 |
| 3 | 任意交易日持仓并集 ≤ 10 | 10/10 |
| 4 | 联合通过折数 | ≥ 8/10 |

臂间比较只报完整政策绩效（`annual`/`excess`/`max_drawdown`/`turnover`），**不把差异归因纯分批机制**（C 臂还改了退出分批节奏，D 臂两者都改）。

## Alternatives considered

- **沿用 `staged_policy_sweep.py` + §8 网格（`exit_rank=20`）**：落败。`BatchedOrderStrategy` 无 half_year 退化证据，且 `exit_rank=20` 会替换主档退出规则，混入退出阈值效应；另外它的 gate1 等价证据不存在。
- **只跑 B 臂（只分批买）三点**：落败。无法分离「分批买」与「分批卖」的各自贡献，也无法验证两者是否互相抵消。
- **用 `exit_rank=20` 对齐 §8 以复用其判据**：落败。§8 判据是「分批族能否替代 §4 主参数」，与本次「主档加分批是否有增益」是不同问题；混用会同时污染两个结论。
- **不跑 A 臂，直接用历史 `backtest.json` 作基线**：落败。A 臂必须由同一 `strategy_factory` 路径产出，否则「等价」只是假设而非实测。

## Consequences

- 本实验的结论**不能**用于宣告预注册 §8 分批族通过或失败；§8 网格仍是未执行状态。
- 若 G-A（十折等价）不通过，四臂结果作废，需先修 `batched_v2` 与 target 的口径差异。
- `exit_rank=600` 是本实验的冻结选择；改成 20 是同一次运行的参数变化，属新实验。
- A 臂等价性一旦在十折确认，可作为后续任何 `batched_v2` 实验的基线引用。
