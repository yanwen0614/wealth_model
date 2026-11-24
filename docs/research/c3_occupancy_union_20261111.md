# 判据 #3 并集口径：F10 单折单 ledger 实测（2026-11-11）

> **历史证据说明。** 下文的文件可用性记录的是 2026-11-11 的状态，旧 `D:/code/cnn_wt_batch` 账本路径目前已失效。单折证据与流水缺口对应当时的 expanding 产物。后续半年协议另有[十折占用实测](walkforward_v2_halfyear_results_20261112.md#45-判据-3-的占用并集实测half_year-十折)。

> **范围**：**仅 F10 一折、仅 A 臂重跑产出的单份 ledger**。本文不对十折下任何结论。
> 所有数字均为本机对落盘文件复算所得，未重跑训练、未重跑回测。

## 0. 证据可用性

| 项 | 状态 |
|---|---|
| `D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\ledger.jsonl` | ✅ 在（2,986,889 B，744 事件行），可复现 |
| `D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\nav.jsonl` | ✅ 在（126 行），可复现 |
| `D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\orders.jsonl` / `trades_raw.jsonl` | ✅ 在，未用于本文 |
| `logs/walkforward_v2_core013_fullcalendar_bt/F10/backtest.json` | ✅ 在（冻结产物），用于身份比对 |
| 其余九折逐笔 ledger | ❌ **不存在**。v2 十折冻结产物只有 `backtest.json`，无逐笔流水 |
| 占用计算代码 | `scripts/research/gate1_compare.py` `occupied_codes_at_decision`（L202–236）；`backtest/cnn_adapter/occupancy.py` `ExecutionOccupancy` |
| 临时复算脚本 | 仅在 `%TEMP%\opencode\c3diag\`，**不入库、已删除** |

## 1. A 臂身份确认（本 ledger 就是 v2 主档 F10 折的重跑）

与 `logs/walkforward_v2_core013_fullcalendar_bt/F10/backtest.json` 逐位比对（`==`，非近似）：

| 字段 | ledger 重跑 | 冻结 v2 F10 | 一致 |
|---|---|---|---|
| `annualized_return_engine` | 0.09729578268921402 | 0.09729578268921402 | ✅ |
| `total_return` | 0.04953032011599978 | 0.04953032011599978 | ✅ |
| `sharpe` | 0.42741062228884347 | 0.42741062228884347 | ✅ |
| `max_drawdown` | 0.1699541143460723 | 0.1699541143460723 | ✅ |
| `n_trades`（成交） | 162 | 162 | ✅ |
| `n_snapshots` | 260 | —（130 日 × 2） | ✅ |
| `n_nav_days` | 126 | `test_days=126` | ✅ |

事件构成：`snapshot 260` / `submitted 162` / `terminal 162` / `fill 160`，共 744 行。
全部事件行的 `pre_state` + `post_state` 合计 **1,488 个账户状态**。

## 2. 占用定义

与 `ExecutionOccupancy.on_update` 逐项一致（`backtest/cnn_adapter/occupancy.py` L29–35）：

```
occupied(day) = { code : positions[code] > 0 }
              ∪ { code : locked[code]    > 0 }
              ∪ { instrument_id : unlisted_entitlements[*].shares > 0 }
```

两种采样口径都做了，结论一致：

- **口径 A（日决策时）**：`occupied_codes_at_decision` 的语义——取当日**最后一条非 SNAPSHOT** 事件的 `post_state`；当日无订单执行时退回该日第一条 SNAPSHOT。对应 `gate1_compare.py` L202–236。
- **口径 B（全部观测状态）**：不采样，直接对 **1,488 个** `pre_state`/`post_state` 逐一计算占用集。这是比口径 A 更严的检查——能发现「当日中间某个成交回报瞬间」的超限，而口径 A 只看日末。

## 3. 实测结果

### 3.1 峰值与超限

| 指标 | 口径 A（130 日） | 口径 B（1,488 状态） |
|---|---:|---:|
| 观测单元数 | 130 日 | 1,488 状态 |
| **union 峰值** | **10** | **10** |
| **union > 10 的单元数** | **0** | **0** |
| 分量峰值 `positions` | 10 | 10 |
| 分量峰值 `locked` | 10 | 10 |
| 分量峰值 `unlisted`（正股数） | 1 | 1 |

按 phase 分组的峰值：`snapshot 10` / `submitted 10` / `fill 10` / `terminal 10`；非 SNAPSHOT 峰值 10、SNAPSHOT 状态峰值 10。

### 3.2 关键发现：本 ledger 上 `union == positions`，额外分量没有增加任何名额占用

这是本文最重要的实测结论，且与「额外分量非空」是两件不同的事：

| 检查 | 结果 |
|---|---|
| `locked ⊆ positions` 的状态数 | **1,488 / 1,488**（0 例外） |
| `union != positions` 的状态数 | **0 / 1,488** |
| `unlisted_entitlements` 条目总数（跨 1,488 状态求和） | 3,106（`pre_state` 侧累计 1,553 + `post_state` 侧累计 1,553） |
| 单状态 `unlisted_entitlements` 条目数范围 | **min=0，max=22** |
| 其中 `shares > 0` 的条目（跨 1,488 状态求和） | **12** |
| 这些正股数条目指向的 `instrument_id` | **全部为同一只 `603737.SH`** |
| 「有正股数且该 code 不在 `positions`」的状态数 | **0** |

即：

- `locked` 在本 ledger 上**永远是 `positions` 的子集**（冻结是已持有仓位的冻结部分，不产生新代码）；
- `unlisted_entitlements` 跨 1,488 状态求和共 3,106 条，其中 3,094 条是 `shares=0` 存根，剩余 12 条（全部指向 `603737.SH` 的同一份权益，每状态最多 1 条正股数条目）——该股当时已在 `positions` 中；
- 因此本 ledger 的并集口径与 positions 口径**逐状态完全等价**，`union > positions` 的单元数为 0。

示例（`2025-05-30`，唯一的 unlisted 交易日）：`positions` 8 只含 `603737.SH`，`unlisted` 正股数条目 `603737.SH` 840 股 → 并集仍 8 只。

示例（`2025-06-05`，`locked` 峰值日之一）：`positions` 10 只，`locked` 2 只（`000429.SZ`、`601728.SH`），二者都已在 positions → 并集 10 只。**这里的 `locked` 不是新增代码，是同一代码的冻结部分**。

### 3.3 口径 A 与口径 B 的差异（说明为什么必须两个都做）

有 **31 个交易日**「日内某些中间状态的最大并集」大于「日末采样并集」，最大差 10（`2025-10-09`：日末 0、日内峰值 10，属清算 buffer 日）。**但这 31 天里日内峰值本身全部 ≤ 10**，所以两种口径对「是否超限」的判定一致；差异只体现在取值上，不改变结论。

结论仍然只能表述为：**在这份 ledger 所记录的事件序列上，未观测到并集 > 10**；它不构成「任意时刻 ≤ 10」的一般证明（见 §5）。

### 3.4 与 nav.jsonl 的交叉核对

| 检查 | 结果 |
|---|---|
| `nav.jsonl` 行数 | 126（2025-04-01 … 2025-09-30） |
| 共同日里「ledger 并集集合」与「nav positions 集合」**完全相等**的天数 | 126 / 126（0 差异，集合级不是基数级） |
| 仅出现在 ledger 的日期 | `2025-03-31`（信号窗前的预热日）、`2025-10-09` / `2025-10-10` / `2025-10-13`（清算 buffer，`terminal_buffer_days=3`） |
| 仅出现在 nav 的日期 | 无 |

即 126 个信号日内，并集口径与持仓口径连**代码集合**都逐日相同，不只是数量相同。

## 4. 判据 #3 在该折上的状态

- **F10 单折、本 ledger、两种采样口径下：并集峰值 10，超限 0。**
- 这一结果与既有「十折 `peak_holdings` 全为 10」的 positions-only 代理**相容**，但没有提供超出 positions 口径的新信息——因为在本 ledger 上二者等价。

## 5. 边界（不得越过）

- **只有 F10 一折有逐笔 ledger。** v2 十折冻结产物只有 `backtest.json`，其余九折的并集口径**无法从现有产物重建**。
- 十折的 `peak_holdings` 字段（十折全为 10）是 **positions-only 代理**：`scripts/research/walkforward_eval.py` L371 `_peak_holdings` 只数 `snapshot.positions`。它不是并集。
- 要得到十折并集口径，必须重跑逐折回测（单折实测 4.8–26.4 min），本文未做。
- **字段语义完整性未独立证明**：本 ledger 的 `snapshot` 为日初 + 日终两条（130 × 2 = 260）。本文只证明了 `held`/`locked`/`unlisted` 这些字段**在该 ledger 上的取值**满足上述关系，**不能**证明这些字段本身是完整的占用真值（即不能排除「占用未被这三类字段完整表达」的可能）。
- 事件序列是离散采样：两次事件之间是否存在未被记录的占用状态，本文无法回答。`ExecutionOccupancy` 的设计意图是在每个 `ExecutionUpdate` 后更新，本文按此复核，但**不对未发出 update 的间隙作声明**。

## 6. 不主张清单

- **不主张**十折判据 #3 PASS。只有 F10 有 ledger，其余九折无逐笔流水，不可重建。
- **不主张**并集分量在 F10 上带来额外占用。实测 `union == positions`，1,488/1,488。
- **不主张**「任意时刻占用 ≤ 10」已获一般性证明。只主张「本 ledger 记录的 1,488 个状态中未观测到 > 10」。
- **不主张** `held`/`locked`/`unlisted` 字段语义完整。
- **不主张**该结论可迁移到 B/C/D 臂或跨 fold 状态交接场景。

## 7. 新折 ledger 的产出与复核入口

既有十折产物仍无逐笔流水（§0/§5 结论对其继续成立）。自本节起，`walkforward_eval`
可通过显式开关为**新跑**的折落 ledger：

- **落盘位置与命名**：`backtest_fold(..., write_ledger=True)` 或 CLI
  `--write-ledger` 时，只对 **primary target 主档**那一次回测写
  `<out_root>/<fold>/ledger.jsonl`（与 `backtest.json` 同目录）。网格其余 17 点不写。
- **默认关闭**：不传时 `backtest.json` 与旧路径逐字节相同（F1 全 18 点网格实测
  `--write-ledger` 与不开启的产物 sha256 相同，均为 345,132 B）。
- **复核入口**：`scripts/research/c3_union_from_ledger.py --ledger <path> [--json-out ...]`
  （只读、自包含，不 import `gate1_compare`）。输出三个口径的并集峰值、`union > 10`
  状态数、`union != positions` 状态数：
  - `scope_row_post_state`：逐事件 `post_state`；
  - `scope_all_states_pre_post`：pre+post 展开（对齐既有「2N 状态」记账口径）；
  - `scope_daily_decision`：逐日决策时状态（当日最后一条非 SNAPSHOT 的 `post_state`，
    当日无订单则退回该日第一条 SNAPSHOT；与 `gate1_compare.occupied_codes_at_decision`
    同语义）。

### 7.1 `validity` 语义（fail-closed：只有 `"ok"` 才能解读峰值）

脚本输出顶层 `validity` 字段，只有 `validity == "ok"` 时三个 scope 的 `peak_union`
才有意义；否则统计量一律为 `null`（**不是 0**），`states` 为空，CLI 退出码为 3。

| `validity` | 含义 | 统计量 |
|---|---|---|
| `ok` | 每个事件的 `pre_state`/`post_state` 均有三个 bucket（**允许空 `{}`**），所有 `shares` 为有限非负数 | `peak_union` / `n_union_gt_max_holdings` 有值 |
| `empty` | ledger 有 0 个事件 | `null`，`problems` 说明空证据不能读成并集 0 |
| `incomplete` | 缺必要 state/bucket、bucket 类型错误、`shares` 为字符串/NaN/inf/负数、正股权益缺 `instrument_id` 等 | `null`，`problems` 逐条给出行号与字段 |

- **区分「字段缺失」与「字段存在但为空」**：真实 ledger 的空 bucket `{}` 合法（代表无
  持仓/无锁定），不报错；只有 `positions`/`locked`/`unlisted_entitlements` 键本身不存在、
  或 `pre_state`/`post_state` 缺失才判 `incomplete`。
- 此前版本把缺失 state 当空 dict、把 `shares` 转换异常 `continue` 吞掉，会静默返回
  `union=0 / violations=0`——那等于用缺失证据得出「通过」，不能作为判据 #3 依据。
- **F1 smoke 实测（2026-11-12，half_year 折，half_year preds，原始价链路）**：594 事件
  （fill 116 / snapshot 244 / submitted 117 / terminal 117），`validity="ok"`，三个口径
  并集峰值均为 **10**、`union > 10` 为 **0**、`union != positions` 为 **0**。与既有 F10
  单折结论（§3.2 等价于 positions）同形。
- **边界（三重）**：
  1. `validity == "ok"` 只说明**这份 ledger 自身结构完整**，不涉及引擎语义；
  2. 峰值是**条件性统计**——它还要求 ledger 对该 fold / 日期范围 / 策略配置的**覆盖完整**，
     而覆盖完整性本脚本不检验，须另行证明；
  3. 上面 F1 的 10 是 **`tmp/` 下的一次冒烟**（`D:\code\cnn_wt_ledger\tmp\ledger_smoke\`），
     **不是正式归档证据**；其原始 ledger / 三份 `backtest.json` / 模型身份已复制到
     `D:\code\cnn_evidence\ledger_c3_20261112\`（`MANIFEST.md` 明写「冒烟证据，非正式归档」），
     该目录的 `validity="ok"` 同样只代表结构完整。§7 全部结论仍是「该 ledger 记录的事件序列上
     未观测到 > 10」，不构成任意时刻的一般性证明，也未覆盖其余未重跑的折。
