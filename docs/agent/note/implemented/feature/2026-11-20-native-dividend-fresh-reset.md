# Agent Note: 原生 dividend 身份与 fresh-reset 权利域

Status: implemented — 限定七方法合成验证通过，不构成正式账户/经济验收

## Problem

原生 dividend 行没有 cached 六身份。完整来源中的登记日早于新账户起点、在窗内或晚于窗口，
需要分别解释其权利归属；空账户声明本身也不能证明实际 core 与税账没有继承状态。

## Decision

`SourceNativeDividendReference` 以 authority URI 和 `CachedRawEvidence` 绑定已 pin 的26列原行。
`source_native_dividend_view_v1` 的 event ID 使用原 id/code，版本与行摘要明确属于 consumer。
`source_snapshot_hash` 表示 canonical view bytes 的 SHA；不嵌入被哈希 bytes，不冒充 vendor snapshot。
列头、EOF、role、flags、binary64 hex 和 NULL 仍是独立原证据；重复 typed 经济值或 authority 冲突拒绝。
cached 身份和来源规则继续由[既有 source view 决定](2026-11-20-cached-dividend-source-view.md)拥有。

`FreshAccountReset` 必须匹配账户、period 和窗口起点。仅已知登记日早于 reset 的事件排除出 live 权利域，
原 descriptors/events/facts 与 `prior_record_event_ids` 保留，不生成历史 processed-zero。
没有 reset 时不作该排除。未来登记日保留真实 guard record，窗内登记但窗外 ex/pay 的绑定保留终端权益。
实际存在 prior record、processed history、receivable 或 unlisted entitlement 时拒绝该排除。

runner 在 core 入口前核对实际 policy 税账、opening、lots、债务及事实历史；
reserve/shortfall 派生估计及诊断不单独证明历史债务，其未知值不被改写。
随后只接受首执行日首个 SNAPSHOT 的原始 `pre_state`，核现金、资产、权益、历史与现金账。
active orders 取同一真实 update；sequence 可以大于1。失败的首 snapshot 不能由后来 snapshot 替代。
fanout 保持 policy 第一、verifier 第二，私有 occupancy audit 保留即时反馈。
外部 observer 的早期现金反馈按原序暂存，验证后只交付一次；strategy/predecision/成功返回均要求 verified。
原 CA context 仍是唯一 apply owner；税法、core 和 CompositeObserver 接口没有新增能力。

## Alternatives considered

- 给43行编造 cached/exporter 身份：来源不支持，采用独立 consumer namespace。
- 用空账户声明或构造的替身状态代替实际 opening：不能排除继承资产与税账，必须核实际两个状态来源。
- 要求 SNAPSHOT 为 sequence1 或只看 post_state：早期合法现金操作会改变状态，采用原始首 snapshot pre_state。
- 新增 core hook 或回放 policy：既有 immutable opening snapshot 已提供观察点，回放可能重复税务现金反馈。
- 把窗外事件全部删除或登记日置空：会丢来源及跨窗终端权益，按实际登记日区分权利域。

## Consequences

接口遵循 `F3_CA_CALLER_SHARED_API_0002` version2，API JSON SHA 为
`a4f5bbfabadf3840680b5569c8c879aff914842d79ae26d83320deb19f6e5e5f`。
限定七方法合成验证通过（0F/0E），五生产文件与 fixture 的 Ruff、AST 通过，typecheck 未执行。
验证证据为 `SOURCE_NATIVE_DIVIDEND_RESET_AUTHOR_GREEN_FREEZE_0003`；独立增量复核 `SOURCE_NATIVE_RESET_STATIC_QG0002` 为 PASS_WITH_SCOPE，0 mandatory。
来源真实性、真实182事件、完整 PIT、正式税后账户与经济验收不由这些合成断言认证。
