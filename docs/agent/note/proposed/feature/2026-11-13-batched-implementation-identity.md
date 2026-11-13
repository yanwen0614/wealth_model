# Agent Note: 分批四臂的实现身份与退化证据归属

Status: proposed — 预注册 §8.2 网格只有一套实现（`staged_policy_sweep.py` → `BatchedOrderStrategy`），而 gate1 退化证据来自另一套实现（`gate1_run.py` → `batched_v2.BatchedOrdersStrategy`）；四臂究竟落在哪套实现、沿用旧实现需补哪些证据，尚未裁决

## Problem

分批四臂（A/B/C/D）准备开跑前，必须先冻结「用哪个类」，因为仓库里存在**两套互不相同**的分批策略实现，且现有退化证据只覆盖其中一套。

### 两套实现的身份差异（源码实测，非文档转述）

| 项 | `batched_order_strategy.py` | `batched_v2.py` |
|---|---|---|
| 类名 | `BatchedOrderStrategy` | `BatchedOrdersStrategy`（多一个 s） |
| 策略参数类 | `BatchedPolicy` | `BatchedPolicyV2` |
| 文件大小 | 16,496 B | 69,269 B |
| 构造签名 | `(prediction_adapter, policy)` | `(prediction_adapter, policy, *, occupancy=None, book=None)` |
| `exit_rank` 默认 | **20** | **600** |
| `entry_band` 默认 | **10** | **100** |
| `cash_reserve` 默认 | **0.005** | **0.0** |
| `continuity` 字段 | 有 | 无 |
| 预算口径 | 十槽预算，**不预估当日卖出回款**（保守） | 纯状态机骨架，`note_issue` 只记账、推进只由 `on_fill` 驱动 |
| 持仓事实来源 | 策略侧 episode 记账 + `AccountView` | **只来自 core**（`AccountSnapshot`/`AccountView`），禁止用累计成交推断 |
| 零单语义 | 未区分 | `ZeroRequestKind` 三态（已达标/未达标/无资格）显式区分 |
| 服务链路 | 预注册 §8.7 指定的 `staged_policy_sweep.py` | half_year 主档链路（成交驱动、持仓取自 core、占用并集），已产出 expanding F10 退化证据 |

两者是**并列的独立实现**，`batched_v2.py` 自己的 docstring 明确写「为什么另开文件：`batched_order_strategy.py` 服务 D0 旧链路……语义已冻结；v2 主档需要『成交驱动、持仓取自 core、占用并集』的新骨架」。

### 证据归属断裂

`gate1_run.py`（`scripts/research/gate1_run.py`）：
- L38 `from backtest.cnn_adapter.batched_v2 import BatchedOrdersStrategy, BatchedPolicyV2`
- L400 `policy = BatchedPolicyV2(...)`
- L415 `strategy = BatchedOrdersStrategy(request.adapter, policy, occupancy=request.occupancy)`

`staged_policy_sweep.py`（预注册 §8.7 指定的唯一实现）：
- L35 `from backtest.cnn_adapter.batched_order_strategy import (..., BatchedOrderStrategy, BatchedPolicy, ...)`
- L136 `strategy = BatchedOrderStrategy(adapter, policy)`

**⟹ gate1 的退化等价性 PASS 证明的是 `batched_v2.BatchedOrdersStrategy` 在 `BatchedPolicyV2` 参数下的行为，不能转移到 `staged_policy_sweep.py` 使用的 `BatchedOrderStrategy`。** 两者名字近似但实现不同、默认参数不同（`exit_rank` 20 vs 600、`entry_band` 10 vs 100、`cash_reserve` 0.005 vs 0.0）。

### gate1 证据的实际位置与内容

`logs/gate1/` 在主工作区不存在，但**原始证据完整保存在 `D:\code\cnn_wt_batch\logs\gate1\`**（实测目录存在，非丢失）：

| 文件 | 字节 | 内容 |
|---|---:|---|
| `verdict.json` | 7,452 | `verdict="PASS"`、`arm_identity_ok=true`、`comparison.ok=true` |
| `comparison.json` | 2,561 | `band_equivalence.status="pass"`；`trades.left_count=162`、`right_count=162`、`left_only=0`、`right_only=0` |
| `plan.json` | 4,544 | `fold="F10"`；`arm_b_policy` 实测 `exit_rank=600`、`entry_band=10`、`cash_reserve=0.0`、`exit_tranches=1`、`tranches=1` |
| `A_baseline_v2/`、`B_degenerate_tranches1/` | 目录 | 两臂产物 |
| `ledger.tsv` | 4,092 | 逐笔台账 |
| `INVALID_run1_*` | 3 项 | 首轮无效运行，保留并隔离 |

`plan.json` 的 `arm_b_policy` 与构造代码共同构成身份证据（参数取值与默认值一致**只能作旁证**，不能独立证明用了哪个类）：`exit_rank=600` 与 `BatchedPolicyV2` 默认值一致，而 `BatchedPolicy`（旧实现）默认 `exit_rank=20` —— 证明 gate1 跑的是 `BatchedPolicyV2`。`frozen_backtest` 指向 `logs/walkforward_v2_core013_fullcalendar_bt/F10/backtest.json`，即 expanding 协议的 F10，非 half_year。

清 `cnn_wt_batch` 树前必须先把整份 `logs/gate1/` 归档到外部并记录 SHA；`INVALID_run1_*` 一并保留并标注隔离。**不得重建或冒充**，也不得因主仓无此相对路径就推翻已关闭的第一门。

## Proposal

四臂实验开跑前必须二选一并写清：

### 选项 1：沿用 `staged_policy_sweep.py`（§8.7 指定实现）

需承认：现有的 gate1 退化 PASS **不覆盖**这条路。开跑前必须为 `BatchedOrderStrategy` 单独做退化验证：
- 退化臂（`N=1, exit_tranches=1`）与 `CnnTargetOrderStrategy` 基线逐日逐笔等价
- 事件契约（T+1 锁定、零手、拒单、部分成交）在 `BatchedOrderStrategy` 下的行为自证
- 结果必须独立落盘，不得引用 `logs/gate1` 的 PASS

优点：与预注册 §8.7 字面一致；`build_grid()` 的 16 点 SHA 已冻结（`246fa5e8...`）。
缺点：需要新做退化验证；`BatchedOrderStrategy` 明确「不预估当日卖出回款」（保守口径），与 v2 主档的成交驱动语义不同。

### 选项 2：换接 `batched_v2.BatchedOrdersStrategy`

需承认：这会偏离 §8.7 的字面指定（§8.7 写的是 `staged_policy_sweep.py` ≠ `batched_v2`），且 `batched_v2` 的参数类**没有** `continuity` 字段 → B 档 `B_continuity` 需要一个映射方案（等价参数或显式声明该点不可用）。

需说明：`batched_v2` 的默认参数与 §8.2 冻结值不一致（`exit_rank` 600 vs 20、`entry_band` 100 vs 10、`cash_reserve` 0.0 vs 0.005），必须显式传参对齐，不得依赖默认值。

优点：可直接复用 gate1 退化证据（原件在 `cnn_wt_batch`，已归档 `cnn_evidence\gate1_f10_20261111\`，39 载荷/12,789,206 B，双向校验 0 不符；但该 PASS 只覆盖 **expanding F10 单折**，不等于 half_year 十折退化验证已通过）。
缺点：与预注册 §8.7 不一致，需另立 note 说明偏离；`B_continuity` 映射待定。

## Alternatives considered

- **认为两者是同义改名，直接沿用 gate1 PASS**：落败。实测类名不同（`BatchedOrderStrategy` vs `BatchedOrdersStrategy`）、文件不同、默认参数不同（`exit_rank` 20 vs 600 等 3 项）、`batched_v2` docstring 明确声明是「另开文件」的新骨架。这是不同实现，不是别名。
- **只跑外部对照 A（`target 100/500`）就宣称分批族有结论**：落败。预注册 §8.4 第 11 条要求分批族必须与 3 个外部对照 + `C_batch1_n1` **并列报告**；只跑 A 不构成分批证据。
- **用外部 A 的完整政策绩效与分批臂比较，把差异归因于「分批」**：落败。A（`exit_rank=600`）与分批族（`exit_rank=20`）在退出规则上就不同，差异混杂了退出阈值效应，不能归因纯分批。可以比较完整政策绩效（允许），不能把差异归因于分批机制本身。
- **认为 `419a97b` 需要重新合入**：落败。`git merge-base --is-ancestor 419a97b main` exit=0，已是 main 祖先，再 merge 是无操作。真正要防的是用旧树文件整段覆盖新 main，不是重复合并。

## Consequences

- 四臂开跑前必须先裁决实现身份（选项 1 或 2），裁决前不得产出任何「分批族结论」。
- 若选选项 1，需新增 `BatchedOrderStrategy` 的退化验证证据，且不得引用 `logs/gate1`。
- 若选选项 2，需另立 note 记录对 §8.7 的偏离，并解决 `B_continuity` 映射。
- `logs/gate1/` 主工作区无此目录，但原始证据完整保存在 `cnn_wt_batch` worktree；清理该 worktree 前必须先归档整份目录并记 SHA，`INVALID_run1_*` 一并保留隔离。任何引用 gate1 PASS 的论述必须限定为 `batched_v2.BatchedOrdersStrategy` + `BatchedPolicyV2`，且注明是 expanding F10。
- 两待合分支（`feat/staged-v2-param` @ `a0c0429`、`feat/holding-period-tax-v2` @ `58d789b`）与 main 的三方合并**无内容冲突**（`git merge-tree` 单行输出无冲突文件），合并会保留 main 的 memory 版本；memory 更正**不是**代码合入的技术前置。
