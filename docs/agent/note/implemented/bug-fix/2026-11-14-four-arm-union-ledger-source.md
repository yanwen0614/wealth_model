# Agent Note: union 的 ledger 来源身份与路径拼写

Status: implemented — manifest 绑定实际来源后规范路径，保留其余字段的精确比较

## Problem

Windows producer 的 generation 根目录经 path_key 规范为小写盘符，union 保存该 ledger 路径。
引用消费者的 Path.resolve 恢复大写盘符；同一实盘文件的来源文本因此可能不同。
仅按整个 JSON 字典相等会拒绝这些证据；忽略来源字段则会接受另一文件。

## Decision

- 本规则约束 live 路径。已删原工作树的封存读取使用独立的[显式 archive consumer](../feature/2026-11-14-four-arm-archive-consumer.md)，不授权跨 H live G-A 复用。
- [逐折完整证明](../feature/2026-11-14-four-arm-folds.md)中的 union 核验先检查 manifest 对实际 ledger 和 union 文件的 SHA 绑定。
- 两份 union 的 ledger 字段必须是非空绝对路径，resolve 后指向该 ledger，且 samefile 确认相同文件身份。
  不接受同名、同内容的其他路径；POSIX 使用原生路径语义，不折叠大小写。
- 仅在来源验证后，用同一实际 ledger 路径构造比较副本；全部其他字段、状态、统计及 JSON 数值类型精确比较。
  原对象和已封存 JSON 均不改写。
- proof.py 属于 execution_files；G-A 复用要求源码、study plan、generation 和输入精确匹配。
  消费实现修订没有 F2 跨 H 豁免；执行使用新 H、新 study plan 和新 generation 重跑 G-A，再同 H 运行 B/C/D。

## Alternatives considered

- 删除 ledger 字段、仅比较 basename 或内容 SHA：不能证明统计来自 manifest 绑定的实际 ledger，不采用。
- lower 整份字典：会改变业务字段，且破坏 POSIX 大小写语义，不采用。
- 改写历史 union、manifest 或为旧 G-A 重签新身份：损坏 producer 身份，不采用。
- 将引用改成小写盘符：load_reference.resolve 会再次恢复盘符拼写，不能解决问题。
- 为复用旧 G-A 放松源码或计划匹配：现契约没有独立 consumer 豁免，不采用。

## Consequences

同一文件的 Windows 盘符拼写不会造成来源文本误拒；其他来源、缺失绑定或统计差异仍拒绝。
新执行可如实引用已识别的数据身份，运行时资源、内容锁和漂移守卫保持不变。
