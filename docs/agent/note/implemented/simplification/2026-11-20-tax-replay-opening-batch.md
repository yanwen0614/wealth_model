# Agent Note: 税账重放的初始 opening 批量校验

Status: implemented — 合成税账组件等价、有限微基准及 4057 scope 八日 prefix 验证通过

## Problem

完整 restore 逐项调用 public `seed_opening`，重复 scope 查找、全局 lot 查找、排序和 snapshot 重建。
4057 scope 的 profiled 组件证据显示，该初始化在每次历史重放中产生显著成本。
这属于纯税账组件证据，不代表市场账户耗时份额。

## Decision

`serialization._replay` 对所有集合为空的重建快照使用局部 scope/lot-ID 索引；
非 fresh 输入继续逐项调用 public `seed_opening`。public API 本身保持原规则。
原 `_decode` 与记录构造校验保留：source、取得日和历史覆盖未知仍允许进入既有覆盖判断。
初始 lots 只取自 `candidate.openings[*].lots`，绝不从候选当前 lots 反推。

逐 opening 保持 exact type、首个同 scope canonical 幂等/冲突、跨 opening lot-ID 唯一、
取得日不得晚于初始日期的检查顺序。所有 lot-ID 冲突检查优先于当前 opening 的未来日期检查。
验证完成后排序 opening/lot 并一次 `replace(initial, ...)`，保留 V1/V2 类型、日期与 calendar/schema 身份。
全部 facts、闭日、守恒及完整 canonical 重建比较继续执行。

公开 restore 只在整个校验成功后发布，失败 caller 的原快照保持不变。
fresh 重建对象的中间进展不作为对外契约；批量检查失败时不会发布 opening 前缀。
非 fresh 私有重放保留原逐项路径及其失败行为。

scope 闭日查找由[局部索引](2026-11-20-tax-close-scope-index.md)定义。

## Alternatives considered

- 改 public seed API 或引入跨 restore 缓存：扩大状态或公开行为范围，不采用。
- 从 candidate.lots 初始化、删空 opening 或跳过 canonical：破坏从初始事实独立重建的验证边界。
- 继续逐项 seed：保持语义但保留重复排序/重建；批量路径以相同检查和当前 public API 对照约束漂移。

## Consequences

重放初始化的查找与排序可按批处理；完整历史 replay 和 canonical 的成本仍在。
外部初次逐项 public seed 的成本不因此改变。
独立验证需同时固定旧 `_close` 与旧 `_replay`，防止 baseline 使用新初始化造成混合证据。
测试以当前 public seed 序列作 conformance 对照，另比较完整 canonical、错误类型/消息与首因。

## Verified scope

冻结 serialization SHA256 `672d6fac3162fa9c0d0d64c774eb66eec1c25831bb3dbc643c65f0a7e22e3868`
与 scope 索引组合的独立等价验证为 baseline/candidate 各 50 项通过，空/非平凡共八日完整 canonical 相等。
有限 paired benchmark 通过；N256/D8 median restore 为 baseline 1.7351s / candidate 0.9404s，
close 为 0.1593s / 0.0436s。4057 scope、八日 profiled prefix 完整返回，44 次 close 调用及八日完整
canonical 比较保留：wall 112.843s，外部初始 seed 36.369s、八次 restore 合计 53.292s、close 合计 2.721s。
actual、launcher 和外层 pane 退出码均为 0；观测 RSS 147,750,912 bytes。定向四文件 Ruff 通过，独立窄审无 mandatory 项。
这是纯合成税账组件证据，profiled 时间包含 profiler 成本，不构成 formal 经济验收或真实市场账户性能结论。
