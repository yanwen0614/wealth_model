# Agent Note: 分批 v2 身份原语跨实例唯一（episode_id / order_id）

Status: implemented — `BatchedEpisodeBook` 持有身份分配器，跨策略实例共享 book 时不撞号

## Problem

`BatchedOrdersStrategy` 的 `_episode_cycle`（per-code 轮次）与 `_order_seq`（订单序号）
原本是**实例级**状态，`__init__` 里一律重置为空/0。`_next_episode_id` 只用
`self._book.episodes`（**当前仍打开**的 episode）去重，记不住已关闭的历史 id。

跨折 carry 的接口用法是「保留同一个 `BatchedEpisodeBook`，新建
`BatchedOrdersStrategy(..., book=book)`」。此时：

1. 新实例 `_episode_cycle={}`、`_order_seq=0`；
2. 同一 code 的第二次首腿重新生成 `{code}#1`（旧 episode 已关闭、不在 `episodes` 里）；
3. `order_id` = `f"{episode_id}:{side}:{tranche}:{seq}"` 由这两者组合而成，于是产生
   逐字节相同的 `order_id`。

实测（`tmp/verify_orderid_collision.py`，修复前）：

```
=== instance 2 (new strategy, same book) ===
  o2 order_id   : 'AAA#1:buy:0:1'
  --> COLLISION = True
```

危害不是「日志不好看」：`BatchedEpisodeBook.code_for_order` 是单值映射，
`execution_ledger` 层 1 对账按 `(order_id, side, instrument_id)` 唯一化。同一 run 内
`order_id` 重用会让两笔不同订单被当成同一笔，回报最终归属到错误 episode，且对账
`aligned` 计数静默偏小。

## Decision

### 1. 身份分配器归属 book，不归属策略实例

`BatchedEpisodeBook` 新增：

| 成员 | 语义 |
|---|---|
| `_episode_cycle: dict[str, int]` | 每 code 的单调轮次（book 级） |
| `_order_seq: int` | book 级订单序号计数器 |
| `_seen_episode_ids: set[str]` | 分配/打开过的全部 `episode_id`，关闭不清除 |
| `_seen_order_ids: set[str]` | 登记过的全部 `order_id`，关闭不清除 |
| `next_episode_id(code, *, start=1)` | 跳过 `seen_episode_ids` 后分配 |
| `next_order_id(episode_id, side, tranche)` | 递增 `_order_seq`，跳过着 `seen_order_ids` |
| `seen_episode_ids` / `seen_order_ids` / `order_seq` / `episode_cycle` | 只读快照 |
| `seed_identities(...)` | 反序列化/续用时把历史 id 交回来 |

`BatchedOrdersStrategy._next_episode_id` / `_next_order_id` 直接委托 book；实例上不再
持有任何身份状态（`_order_seq` / `_episode_cycle` 仅保留为指向 book 的只读属性，
供既有诊断读取）。

### 2. 两层都必须解，`order_id` 只是 `episode_id` 的下游

`order_id` 前缀就是 `episode_id`。只做 book 级 `_order_seq` 而不做 `episode_id` 去重，
仍会让两笔订单带上同一 episode 前缀，语义上把两轮持仓混成一轮（退出进度、批次计数
都会错归属）。因此 `episode_id` 与 `order_id` 都在 book 上分配，且
`open_episode(episode_id=...)` 显式传入已用过的 id 时**显式失败**，不再静默接受。

### 3. 历史集合只增不减，关闭不清除

`close_episode` 仍清理 `_order_to_code` 与 `_seeded_holds`（那些是「当前可解析」的
运行态），但**不动** `_seen_episode_ids` / `_seen_order_ids`。这两者是身份账本，
语义是「本 book 生命期内永不复用」。

### 4. 保留「跳过当前占用 id」语义并向历史扩展

原 `_next_episode_id` 的目的是「跳过已被占用（含外部 seed）的 id」。新实现把判断依据
从「当前打开的 episode」换成「book 的完整历史」，是同一语义的**扩大**，不是替换：
关闭过的 id 以前不算占用，正是缺陷本身。

`start` 参数保留策略侧的 `0`（`{code}#0` 起）与 `open_episode` 缺省的 `1`（`{code}#1`），
所以既有 `open_episode("AAA")` → `"AAA#1"` 的断言不变。

## 唯一性作用域（边界声明）

- **保证**：单个 `BatchedEpisodeBook` 实例的整个生命周期内，`episode_id` 与 `order_id`
  互不重复（含已关闭 episode、含换策略实例、含 carry episode 与建仓 episode 混用）。
- **不保证**：跨进程 / 跨 run 的唯一性。book 被重建（新进程、新 run、checkpoint 恢复）
  时计数器归零，`seen_*` 为空。此时**跨 run 需外部保证或前缀隔离**——调用方可
  `seed_identities(...)` 把上一段生命周期的 id 交回来，或给 `episode_id` 加 run 级前缀，
  或由引擎侧订单注册表做全局唯一性。
- **不宣称**跨 fold 完整支持：本次只修身份原语。跨 fold handoff 门（进度携带、退出
  进度跨 fold 一致性、`_reconcile` 在折边界的关闭时机）仍未实现。

## 格式与对账影响

`order_id` 格式**未改变**，仍是 `{episode_id}:{side}:{tranche}:{seq}`；变化只在取值：
`seq` 从「实例内自增」变成「book 内自增」。因此：

- 层 1 对账的键 `(order_id, side, instrument_id)` 语义不变，只是不再有跨实例撞号。
- 历史产物里的 `order_id`（若曾以单实例跑过）在新代码下**数值可能不同**（同一 run 内
  seq 起点一致，但 carry/重建路径的序号会继续累加）。跨版本比对回测产物时不得假设
  `order_id` 逐字节相同；对账应按 `(side, instrument_id, execution_time)` 多重集或
  重新生成证据，不可跨版本混用 ledger。

## Alternatives considered

| 备选 | 落败原因 |
|---|---|
| 只把 `_order_seq` 挪到 book，`episode_id` 仍按实例轮次生成 | 前缀仍会重复：同一 code 第二轮仍是 `{code}#1`，两轮持仓在证据层不可区分，退出进度可能跨轮串味 |
| 只在 `_next_episode_id` 里改成遍历 book 历史、不动 `_order_seq` | 解决不了同一 episode 内换实例后 seq 归零（`tranche 0` 重试路径会撞号） |
| 给 `order_id` 加实例随机前缀（uuid4） | 破坏 `order_id` 可读性与既有层 1 断言；且同一 run 内熵源不可复现，证据不可重放 |
| 把 `_seen_*` 放在策略实例但用 book id 做键 | 仍是实例级状态，新实例照样丢失；只是把 bug 藏得更深 |
| 在 `BatchedEpisodeBook` 外做全局注册表 / 单例计数器 | 引入进程级共享状态，测试互相污染、并行 run 无法隔离；book 已经是天然的作用域边界 |
| `open_episode` 显式传入已用 id 时静默接受（保持向后兼容） | 静默接受正是缺陷入口；显式失败把「复用历史 id」变成可检测错误 |
| 反序列化时自动从 `episodes` 重建历史 | `episodes` 只含仍打开的 episode，重建出的历史天然缺已关闭部分，等于假保证 |

## Consequences

- `BatchedOrdersStrategy` 不再持有身份状态；`_order_seq` / `_episode_cycle` 退化为
  book 的只读视图，外部诊断代码读取行为不变。
- `close_episode` 释放运行态但保留身份账本；`seen_*` 随 run 单调增长，长 run 内存
  为 O(订单数)，与既有 `_seen_events`（全事件幂等键）同量级。
- 新增 `seed_identities(...)` 使「重建 book 再续用」成为**显式**操作；不做则只能得到
  「本 book 内唯一」这一较弱保证，不得对外声称跨 run 唯一。
- 未做：跨 fold handoff 门、第一门（`tranches=1, exit_tranches=1` 逐日逐笔等价）、
  四臂回测。本次仅身份原语，不代表四臂已冻结或已验收。
