# Agent Note: 四臂封存产物的独立只读消费者

Status: implemented — 显式封存映射绑定来源，消费者与原执行身份分别报告

## Problem

producer 的 union 保存原 ledger 绝对路径。原工作树删除后，完整封存副本仍有原始字节，
但 live 的 resolve/samefile 无法证明已不存在的原文件。路径门不能用内容相同的任意文件代替。

## Decision

`scripts.research.four_arm_archive` 是独立 consumer 入口，不加入原 producer 的 `CONSUMED_FILES`。
它只读原 plan、manifest 和报告，输出到当前树独占的新 `tmp/four_arm_archive/<generation>/summary.json`。
原有 [live 来源规则](../bug-fix/2026-11-14-four-arm-union-ledger-source.md)继续生效；
归档角色不改变 `bind_inputs`、`bind_reference` 或跨 H live G-A 复用规则。

输入 JSON 精确包含 `plan`、`plan_file_sha256`、`plan_sha256`、`references`、`archives`。
`references` 保留 `{"F2:A": {"root": "...", "manifest_sha256": "..."}}` 的对象结构；root 可为显式声明的原根或封存根。
`archives` 中每个 generation 精确声明：

- `archive_root`：完整封存副本的绝对根；`generation_relative`：其内 generation 的 POSIX 相对路径。
- `original_root`：producer 的原绝对 generation 根；`fold`：F1–F10；`role`：`gate1` 或 `four_arm`。
- `execution_head`、`manifest_sha256`：原 producer 身份。
- `catalog_sha256`、`source_map_sha256`：原 `SHA256SUMS.csv` 与 `provenance/source_map.json` 的精确 SHA。

解析器验证 catalog 对 source_map 的 bytes/SHA 绑定，再验证每个 producer manifest payload 的
原绝对来源、精确归档相对路径、bytes 和 SHA。拒绝重复映射、路径穿越、别名跳转、错折/臂/代次及未映射来源。
Windows 仅规范盘符与分隔符语法；POSIX 和 Windows 路径主体均不折叠大小写。

resolver 显式沿 report、A_reference、G-A、raw proof 传递。recomputed union 仍须 samefile 绑定当前归档臂 ledger；
只有 saved union 的原来源通过封存映射后，才在内存副本中规范 ledger 字段。其他值与 JSON 数值类型继续严格比较。
源码 Git blob、F1 专用 pin、原 study plan、ResultStore、NAV/trade/intent、费用、股息和基准的既有校验继续执行。
输出分别列 consumer H、已加载源码 SHA、resolver 版本、输入 pins 和各 producer H/manifest，不声称同执行快照。

consumer source 身份只采集模块静态属性中声明的绝对路径、实际位于本树的 Python 源文件 SHA。
静态属性读取不执行动态 `__getattr__`；外部相对路径在 resolve 之前排除，排除范围显式输出。
`scripts`/`backtest` 的注册名或模块名任一命中项目命名空间，都必须有本树绝对 Python 源文件；
相对路径、缺 source、错树均拒绝。其他模块的绝对本树 Python 文件仍完整纳入，实际本树文件缺失同样拒绝。
此清单不包含外部依赖锁定，`dependency_reproducibility_claimed=false`；proof 前后仍逐项核对已加载本树 SHA。

## Alternatives considered

- 重建旧目录或 junction 使 samefile 通过：不能证明原来源，拒绝。
- 删除 source 校验、用 basename/SHA 搜索任意 ledger：会丢失 generation/arm 来源角色，拒绝。
- 重签旧 manifest 或改旧 union：破坏原 producer 身份，拒绝。
- 放宽 live G-A 源码/plan 匹配：与只读封存角色无关，拒绝。
- 忽略全部 FileNotFound：会掩盖实际本树 source 缺失；仅排除静态来源不属于本树绝对 Python 文件的外部模块。

## Consequences

完整声明的封存副本可以迁移根目录，封存 source_map 与原 manifest 保持原字节。
小夹具只证明路径、绑定、递归进入点和缺证据仍不完整；不能替代真实全根金融 proof。
真实 F1 归档全根及最终 40 格 summary 尚未完成验收，状态为 UNVERIFIED；身份夹具不替代真实重算。
