# Agent Note: cached dividend 的 consumer 身份与独立原行证据

Status: implemented — 显式 cached view namespace；不认证来源完整性或真实账户

## Problem

规范化 cached 事件有原身份，但没有可直接冒作 exporter 的 row hash，且 share_ratio NULL 不证明原 T=0。
现金域的 T 是唯一总权益比例；原分项 NULL 不能填成0，原 JSON 数字也不能声称是 SQL 存前 Decimal。

## Decision

`cached_dividend_view_v1` 从调用者交付的 pinned JSON bytes 校验 SHA/pointer 和原六身份，
产生实际 view bytes/fileSHA 与明确为 consumer canonical rowSHA 的新行身份。
原 event/source_row/table/version/snapshot/code 不改写；原文件 bytes/SHA/pointer 保留引用。
descriptor 和 CashSourceFact 使用同一 view file/row 身份，重建经 loader 的同一封闭 namespace 分支。
现有 SQLite exporter 行仍走原哈希与语义路径；不能靠手填 _row_hash 替代 cached view 构造。

独立原行 evidence 来自各自 pinned JSON，以 `(id,code)` 校核连接；数组必须提供各自 pin 的真实列头引用。
旧 SQL_PARTIAL 使用实际列头严格 zip；新 records/k/v 使用26维 source_columns/REQUEST.columns，拒绝41维 protocol列。
新 chunk 要求 closed EOF 及同一记录的 role/flags/binary64_hex 引用；hex 以原 v 相对索引核验唯一 binary64 表示，整数不伪标 SQL-REAL。
旧 SQL_PARTIAL 没有 hex 就保留缺失。两个容器 namespace 不被强制当成相同 vendor版本，raw vendor版本保持 UNKNOWN_NOT_A_DB_COLUMN。
原 NULL、日期、进度和所有原标量保留在证据中；双方已知的金额、比例、日期冲突拒绝。
原行的明确值可以补充 cached 未知的派生经济字段；这属于有来源的视图，不改原 cached origin。
同一原 event 合并重复引用；相同原 row/code 不允许变成两个可执行 event，版本或经济冲突拒绝，不择新。

钱 C、总比例 T 和分项的 typed 证据来自独立 raw，不从 cached 值补缺 raw。
已知 cached 比例按原 producer 的既有规范化作机械一致性比较；不改变原 raw T 或创设量化规则。
只有独立 raw 明示有限非bool T=0、两个分项键存在且为 NULL/数值0、且没有来源冲突，
才使用 aggregate_total_zero_no_share_action 解除该股份未知项。
分项不填0；cached NULL、缺 raw 或缺 T 仍未决；C、实施、日期、availability 和实际现金核对仍独立校验。
金额按原 pinned raw JSON 的 parse_float=Decimal 取得，标为 cached_json_numeric_lexeme；
派生视图使用显式 Decimal 编码以支持普通 JSON freeze/rebuild，不依赖 default=str 静默转换。

## Alternatives considered

- 把 cached source_snapshot_hash 或 event_id 内摘要当 exporter row hash：角色不同，故使用独立 consumer namespace。
- 从 cached NULL 或分项推 T=0、给原分项填0：缺来源支持，故只接受独立 raw 的显式 T 和原值。
- 改原 event identity 或把139引用再拼一套 core事件：可能重复权益，故保持单原event/单apply并合并引用。
- 要求 SQL 存前 Decimal 或新增数据库读取：本边界的数字证据是已pin JSON原数字，故只声明该有限精度来源。

## Consequences

detached 重建只证明 consumer 视图内部一致；原 bytes/SHA/pointer 的校验由构造入口完成。
独立 native namespace 与新账户权利域见[原生 dividend/fresh reset](2026-11-20-native-dividend-fresh-reset.md)，不改变 cached 六身份规则。
partial 原行不升级全域覆盖，source completeness 仍不由视图断言。原来源真实性/PIT、正式税务与经济目标未关闭。
CA context 仍是唯一 core apply owner，既有 receipt/税账及 guard 时序沿用[接线决定](2026-11-17-tax-ca-context-integration.md)。
