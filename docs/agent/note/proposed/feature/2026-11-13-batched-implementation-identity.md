# Agent Note: 分批四臂的实现身份与退化证据归属

Status: proposed — band100/扩折覆盖仍为提案；固定F1/band10四臂已用batched_v2真实完成，G-A仍限原退化证据范围

## Problem

分批四臂须明确「用哪个类」，因为仓库存在**两套互不相同**的实现，退化证据不能跨类转移。固定F1/band10已完成，band100及其他折的提案不能继承其覆盖。

### 两套实现的身份差异（源码实测，非文档转述）

| 项 | `batched_order_strategy.py` | `batched_v2.py` |
|---|---|---|
| 类名 | `BatchedOrderStrategy` | `BatchedOrdersStrategy`（多一个 s） |
| 策略参数类 | `BatchedPolicy` | `BatchedPolicyV2` |
| 文件字节（`git cat-file -s`，HEAD `242c97d`） | 16,496 | 67,932 |
| 构造签名 | `(prediction_adapter, policy)` | `(prediction_adapter, policy, *, occupancy=None, book=None)` |
| `exit_rank` 默认 | **20** | **600** |
| `entry_band` 默认 | **10** | **100** |
| `cash_reserve` 默认 | **0.005** | **0.0** |
| `continuity` 字段 | 有（`BatchedPolicy.continuity`） | 无 |
| 预算口径 | 十槽预算，**不预估当日卖出回款**（保守） | `filled` / `settled` 分别由成交及终态回报更新；发单记账、资格取消等状态变化另按各自路径发生（`batched_v2.py:180-196,203-273,374-376,1065-1068,1227-1247`） |
| 持仓事实来源 | 策略侧 episode 记账 + `AccountView` | **只来自 core**（`AccountSnapshot`/`AccountView`） |
| 零单语义 | 未区分 | 当前为 `ZeroRequestKind.COMPLETE/WAIT` 两态及原因字段；四臂观察已落盘但本折zero-request为空，场景仍NOT_VERIFIED |
| 服务链路 | 预注册 §8.7 指定的 `staged_policy_sweep.py` | 退化门与固定F1/band10开发四臂 |

两者是**并列的独立实现**，`batched_v2.py` docstring 明确写「另开文件：`batched_order_strategy.py` 服务 D0 旧链路……语义已冻结」。旧类的身份一直是明确的：`staged_policy_sweep.py:53` 导入 `BatchedOrderStrategy`，`:445` 构造 `BatchedOrderStrategy(adapter, policy)`；其 `policy` 侧的 `continuity` 键与默认值 `exit_rank=20`/`entry_band=10`/`cash_reserve=0.005` 共同构成旁证。D0 旧族**已经跑过** 8 折 16+3（`logs/walkforward/F1..F8/staged_backtest.json` 存在），未跑的是 v2 / half_year 协议。

`B_continuity` 是旧类独有字段，**不是**新四臂的阻塞项；只有当将来要把旧 16+3 网格迁移到 `batched_v2` 时，才需要它的映射方案。

### 证据归属分裂

- **gate1**（`scripts/research/gate1_run.py`）：L38 `from backtest.cnn_adapter.batched_v2 import BatchedOrdersStrategy, BatchedPolicyV2`；L400 构造 `BatchedPolicyV2`；L415 `BatchedOrdersStrategy(request.adapter, policy, occupancy=request.occupancy)`；L510-511 把工厂与 `_DelegateObserver` 分别接成 `strategy_factory` / `extra_observers`。
- **half_year F1**（`scripts/research/halfyear_gate1_run.py`）：A 走默认 target 工厂，A_deg 复用 `gate1_run` 的 batched 工厂；实际捕获 `batched_v2.BatchedOrdersStrategy`、`BatchedPolicyV2` 及同实例 occupancy/delegate 接线，证据见[单折报告](../../../../research/halfyear_gate1_f1_20261113.md)。
- **固定F1/band10四臂**（`scripts/research/four_arm_run.py`）：A默认target100/500，B/C/D实际捕获上述v2类与共享occupancy/delegate；原G-A绑定与逐位复核边界见[四臂报告](../../../../research/halfyear_four_arm_f1_band10_20261114.md)。
- **staged sweep**：`staged_policy_sweep.py:53` 导入旧类，`:445` 构造旧类。

**⟹ gate1 的退化等价性 PASS 证明的是 `batched_v2.BatchedOrdersStrategy` 在 `BatchedPolicyV2` 参数下的行为，不能转移到旧类。** 两者名字近似但实现不同、默认参数不同。

### 既有 expanding F10 gate1 证据

原件在主工作区无 `logs/gate1/`，完整副本在 `D:\code\cnn_wt_batch\logs\gate1\`，已归档 `D:\code\cnn_evidence\gate1_f10_20261111\`：

| 项 | 值 |
|---|---|
| 归档体积 | 现存 batch 树 39 载荷 / 12,789,206 B；归档清单 40 文件 / 12,793,419 B（含 `PENDING_START.md`、`SHA256SUMS.csv`） |
| `verdict.json` | `verdict="PASS"`、`arm_identity_ok=true`、`comparison.ok=true` |
| `comparison.json` | `band_equivalence.status="pass"`（`n_days_checked=126`，`n_mismatch=0`）；`trades.left_count=162`、`right_count=162`、`left_only=0`、`right_only=0`；`nav.n_nav_mismatch=0`；`intents.n_mismatch=0` |
| `plan.json` | `fold="F10"`；`arm_b_policy` 实测 `exit_rank=600`、`entry_band=10`、`cash_reserve=0.0`、`exit_tranches=1`、`tranches=1`、`lot_size=100`、`max_holdings=10`；`frozen_backtest` 指向 `logs/walkforward_v2_core013_fullcalendar_bt/F10/backtest.json`（expanding） |
| `run.json` | A 臂 `strategy_factory=null`、`policy=null`、`config_hash=05a0fba4…`；B 臂 `strategy_factory="batched_degenerate"`、`policy` 含 `tranches=1`、`policy_counters` 含 `duplicate_event_count=0`、`stale_snapshot_count=0`、`config_hash=de1b3a81…` |
| `INVALID_run1_*` | 4 项顶层条目（`INVALID_run1_comparison.json`、`INVALID_run1_verdict.json`、`INVALID_run1_A_baseline_v2/`、`INVALID_run1_B_degenerate_tranches1/`），首轮无效运行，保留并隔离 |

**实现类身份不能靠单一证据**：`exit_rank=600` 与 `BatchedPolicyV2` 默认值一致只是旁证（默认值可被显式传参覆盖）；缺少 `continuity` 也不能独立证明身份。联合证据包括：`BatchedOrdersStrategy.__init__` 显式拒绝非 `BatchedPolicyV2`（`batched_v2.py:823-824`）、其构造签名接收 `occupancy=`/`book=`（旧类不接收，误传会 `TypeError`）、`gate1_run.py:415` 的工厂构造，以及 `run.json` 的实例 `policy` 与 `policy_counters`（A 臂两者皆 `null`）。`config_hash` 两臂本就预期不同（`05a0…` vs `de1b…`），不能作为类身份判据。

### 证据的两处补充核验

- `cnn_evidence\gate1_f10_20261111\` 的 `SHA256SUMS.csv` 覆盖 39 个载荷；archive ↔ 现存 batch 源树逐项 SHA/字节一致，共 12,789,206 B。加清单本身为 40 文件 / 12,793,419 B。
- `cnn_evidence\holding_period_tax_20261113\` 27 文件 / 110,603 B、`cnn_evidence\staged_v2_param_20261113\` 8 文件 / 61,600 B——核验边界仅 archive → manifest，源树已删，不能声明完成源树双向比对。

清 `cnn_wt_batch` 树前必须先把整份 `logs/gate1/` 归档并记录 SHA；`INVALID_run1_*` 一并保留并标注隔离。**不得重建或冒充**，也不得因主仓无此相对路径就推翻已关闭的第一门。

## Proposal

固定F1/band10四臂**已使用** `batched_v2.BatchedOrdersStrategy` + `BatchedPolicyV2`；未来band100提案见[开发协议](2026-11-13-batched-four-arm-dev-protocol.md)。旧§8族仍走 `staged_policy_sweep.py`，新实验不覆盖其16+3网格。

各角色与归档原名的对应关系（避免沿用旧名造成混淆）：

| 角色 | 实现 | 归档/旧名 |
|---|---|---|
| A（比较基线） | 现有 target 策略，`strategy_factory=None`（`target_size=100, sell_buffer=500`） | 旧名 `A_baseline_v2`（expanding F10 的 target 基线，非本实验的 A） |
| A_deg / G（F1 已验证退化等价臂） | `BatchedPolicyV2(entry_band=10, tranches=1, exit_tranches=1, ...)`，完整显式参数见 protocol note | expanding F10 旧名 `B_degenerate_tranches1`；half_year 新臂名 `A_deg` |

### half_year F1 等价门（已完成 1 折）

- 工厂真实签名是 `strategy_factory(request)`（`StrategyBuildRequest`）；返回策略或 `StrategyBuildResult`。`orders_for` 使用的同一策略实例，其 `on_update` 必须实际收到每个应订阅事件。迟绑定 `_DelegateObserver`（`gate1_run.py:377-390`）是现有接线方式之一；要求是初始化次序正确（runner 先调工厂（`runner.py:489`）、后 `_assemble_observer`（`runner.py:540`））、不漏订阅、不接错实例、不重复投递。
- 显式 `portfolio_top_n=100`；公司行动开启时把同一 `ExecutionOccupancy` 传入；observer 顺序固定 占用 → extra → ledger（`runner.py:256-281`）；`on_update` 异常 fail-closed。
- F1 实测 A_deg `on_update_count=594`，`duplicate_event_count=0`、`stale_snapshot_count=0`；A 的 `strategy_factory=None` 只声明默认路径及源码身份，不冒称捕获其运行时类。
- 已完成 F1 的 A target vs A_deg（`entry_band=10`），源执行提交 `6dbdf52`、同一冻结输入及等同执行上下文；118 日 NAV 位模式、117 条 raw 事件及意图均相等。band100 仍是未来四臂提案，不能继承 band10 覆盖；其他折和 `tranches>1` 也未由此验证。

退化证据见[单折报告](../../../../research/halfyear_gate1_f1_20261113.md)，固定F1/band10开发四臂另见[结果报告](../../../../research/halfyear_four_arm_f1_band10_20261114.md)。驱动默认dry-run，真实执行须显式 `--execute`，见[脚本说明](../../../../../scripts/research/README.md)。band100提案仍为proposed。

引用退化证据必须绑定 code/file SHA、policy/执行上下文、preds/checkpoint/数据、fold/协议，以及 `slots>0` 且 candidate 非空的实际事件覆盖；实质变化需重新评估覆盖，而不是把证据一次判为永久有效或一律失效。`tranches>1` 不能借退化 PASS 宣称分批语义通过。逐日 NAV 位模式、成交多重集、意图、自检与三 scope 并集要求见 protocol note；历史 half_year `backtest.json` / `summary.json` 不含逐日 NAV 或逐笔成交数组，只能作诊断。

## Alternatives considered

- **认为两者是同义改名，直接沿用 gate1 PASS**：落败。实测类名不同、文件不同、默认参数不同（`exit_rank` 20 vs 600、`entry_band` 10 vs 100、`cash_reserve` 0.005 vs 0.0）、`batched_v2` docstring 明确声明是「另开文件」的新骨架。这是不同实现，不是别名。
- **新四臂沿用旧类 `BatchedOrderStrategy`（§8.7 字面实现）**：不作为本轮路径。需为旧类新做退化验证，且其默认 `exit_rank=20`/`entry_band=10`/`cash_reserve=0.005` 会替换主档退出与预算口径；旧族 16+3 在 D0 的既有产物不等于本次 half_year 证据。
- **把旧 16+3 网格整体迁移到 `batched_v2`**：不在本轮范围。该做法才需要 `B_continuity` 的映射方案与 grid SHA 重算，属独立任务。
- **只跑 A（`target 100/500`）就宣称分批族有结论**：落败。预注册 §8.4 第 11 条要求分批族与 3 个外部对照 + `C_batch1_n1` 并列报告；只跑 A 不构成分批证据。
- **认为 `419a97b` 需要重新合入**：落败。`git merge-base --is-ancestor 419a97b main` exit=0，已是 main 祖先，再 merge 是无操作。真正要防的是用旧树文件整段覆盖新 main。

## Consequences

- 两分支已合入 main：`feat/staged-v2-param` @ `a0c0429` → merge `9745dc8`；`feat/holding-period-tax-v2` @ `58d789b` → merge `3ad7ed5`（与当前 `feat/holding-period-tax` 分支不是同一条，不作清理判决）。
- half_year的G-A完成 **1折（F1/band10）**，同范围开发四臂已另行真实完成。G-C观察已落盘，但未出现zero-request场景，仍NOT_VERIFIED；不得宣称三态实现或用重试计数替代场景证据。
- pretax 与 20% stress 都是代理，不关闭正式 #1 的真实税后资金预算；真实目标门槛仍适用。
- 旧 gate1 PASS 限 expanding F10；新 half_year PASS 限 `6dbdf52` 的 F1/band10 A/A_deg。两者均只属于 `batched_v2.BatchedOrdersStrategy` + `BatchedPolicyV2`，不得转移至旧类或其他政策组合。
