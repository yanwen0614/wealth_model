# Agent Note: 税账闭日 scope 局部索引

Status: implemented — 合成税账组件等价、有限微基准及 4057 scope 八日 prefix 验证通过

## Problem

`ledger._close` 对每个当日 coverage 线性查找 opening，并逆序查找同 scope 历史 coverage。
历史 restore 重放全部闭日，重复这些查找；完整零仓 scope 也属于真实输入，不能裁掉。

## Decision

每次 `_close` 构建局部 `opening_by_scope`，用 `setdefault` 保留原首个匹配。
历史 coverage 逆扫一次，只收集当日需要的 scope，全部找到后停止；每个 scope 保留逆序首项，
即原 tuple 中最后一项，不按日期重新排序。未找到历史项仍使用原 `_initial_coverage`。
缺失 opening 的私有输入仍落回原 `next` 查找及其 `StopIteration`。

scope 使用原 `key(record)=(account_id, code)`；`DayClose` 已以同一键做集合去重和排序，
公开闭日入口也以同一键做集合相等校验。索引不增加该入口的 hashability 前提。
局部索引不进入快照，不改字段、顺序、canonical 编码或持久化身份。
完整 restore/replay/canonical 校验和所有 opening/coverage 保留。

税账事实与恢复契约继续由[税账基础](../feature/2026-11-14-holding-tax-ledger.md)定义。
重放的初始 opening 批量校验见[重放初始化](2026-11-20-tax-replay-opening-batch.md)。

## Alternatives considered

- 只处理持仓 scope、删掉零仓 opening/coverage：改变明确覆盖契约，不采用。
- 为每个闭日完整索引累计历史：重复遍历全部 history；完整前日 coverage 时可在最后一批找到全部 scope。
- 跨 restore 缓存或跳过 replay/validator：扩大状态与验证契约，超出此局部查找优化。
- 改 public `seed_opening`：扩大公开 API 变更范围；保留其查找、排序和快照行为，批量初始化仅用于重放。

## Consequences

当所有所需 scope 在最后一批历史中出现时，查找部分只扫描 opening 和该批 coverage。
历史缺失时仍完整反扫并保留原初始覆盖语义；整个 `_close` 的其他扫描与快照复制仍存在。
新增定点测试覆盖部分/重复/缺失历史、first-match、跨账户代码与顺序，并比较完整 canonical。
冻结 ledger SHA256 `3c80fc156b6185709c843cc30f37ee4ea0fb8293f059a3266b9608d434ecbd49`
与批量重放初始化组合的独立验证范围及结果见[重放初始化](2026-11-20-tax-replay-opening-batch.md)。
合成税账组件验证不构成正式账户或经济验收；不据此推算正式账户瓶颈占比及加速幅度。
