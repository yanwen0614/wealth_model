# Agent Note: 公司行动到税声明的纯身份绑定

Status: implemented — 纯绑定接口存在；context 委托、观察者 fanout 与真实入口独立验收

## Problem

来源 descriptor、core 公司行动操作与税声明使用不同载体。
相似的 operation ID、浮点金额相等或一个可用现金片段，均不足以声明整事件已绑定。
本能力只绑定明确提供的输入，formal_actual 恒为 false。

## Decision

`ca/tax_binding.py` 接受 descriptor 序列（snapshot 调用方显式传 `.descriptors`）、
`BindingScope`、`CashSourceFact` 和 `ActionStream`。
scope 显式绑定证券账户、period、窗口和 provenance；core 操作本身没有证券账户字段，
因此 owner 是调用方的来源声明，并不由 operation ID 证明。

调用方提供原始 `Decimal`、其来源引用、实施确认及来源、可知门槛及来源。
规范事件的 float 只用于载荷一致性比较，不生成“原始十进制”。
金额不能无损对应现行机械载荷时明确拒绝，不 epsilon 修复。
税声明中的数值保持精确；原始 Decimal 表示还保存在绑定结果及声明来源中。

来源行通过已有 `descriptor_from_row` 复核 row hash、事件/代码及经济日期字段。
操作身份通过已有公开 `CorporateActionProvider.account_operations_for_day` 验证。
声明引用传入流中的真实 IDs；本模块不复制 provider/context 的私有 ID 拼接方式。
仅支持 pretax/full-cash 操作，不接纳 stress withholding 作为实际税款。

有证 timestamp 必须相等；日期级证据沿用现行 provider 的保守日期语义：
同一时刻以 Asia/Shanghai 规范呈现，保留时刻，不移动知识发生时间。
次一日 Asia/Shanghai 零点是可知门槛，并明确标为 date-only conservative gate，
不声称该时刻是公告发布时间，不增加交易日或税务月末算法。
可知门槛越过登记日时维持 unresolved，不追溯补造登记日前知识。

整事件必须为纯现金且三类股份来源分量明确为零。
混合送转、配股、缺实施/金额/可知证据、缺阶段或窗口不完整均保留 unresolved。
零现金单列 ZERO_CASH；公开 provider 不生成现金阶段时没有 DividendDeclaration，
不补造 RecordPosition/Receivable/Payment ID，也不把零现金解释为免税认定。

每个输入 descriptor 都保留结果、来源 unknown、原始行 JSON 与实际操作 IDs。
covered 表示提供的整事件落入纯现金身份绑定域，不是税额、到账、PIT 或完整性证明。
重复/冲突 source row、event、fact、operation ID 明确拒绝。
输入行与流防御复制，输出只持有冻结值、不可变 JSON、Decimal 和 canonical declaration。

## Alternatives considered

- 在税路径再拼接 operation ID：会与真实 CA provider 漂移，无法证明当前 period/policy 身份。
- 从 float 逆造原始 Decimal：不能恢复来源精度，故原始值必须由有来源输入另行提供。
- 仅绑定混合事件的现金片段并标整体 covered：隐藏股份/配股缺口，故整事件维持 unresolved。
- 在绑定时接管 context、观察者或 source IO：扩大事实与执行权限，故保留在独立接口任务。

## Consequences

绑定器无 source IO、账户变更、税款计提或税率计算。
已有 strict_tax、现金内核、税 calendar、quantity 和 formal guard 均由原模块保有。
结果不能证明没有遗漏公司行动，来源文档真实性和实施/可知声明仍由调用方负责。
真实 context 逐事件委托及税 wrapper 入口需要独立授权和验证。

相关基础：[持股税务账本](2026-11-14-holding-tax-ledger.md)。
