# Agent Note: 权威 CA 数量到税 lot 的接线边界

Status: implemented — 显式可重放的权威 CA 数量接线

## Problem

snapshot restore 必须重放事实重建，不能只改派生 lots。CA 数量需要在普通成交净额之外保留事件和 parent-lot 归属。

当前 core runner 开盘前应用权益创建并发 snapshot，收盘后应用上市再发 snapshot；可保存同日创建后上市的实际 entitlement。此路径没有新增 core receipt 的已证必要性。

## Decision

contracts、ledger、serialization、tax_cash_policy、ca/tax_delegation、tax_ca_runner 共同接通显式数量绑定和 record/create/list 事实。

数量事实及 record-lot 快照进入不可变 snapshot 与重放校验。空 ca_facts 不写入现金-only canonical wire，保留默认身份；非空事实携带版本化数量绑定的来源、操作、规则和时钟。

policy 只读取成功 core 状态中的 operation、record、entitlement/listing 数量，并在真实回调中更新税状态。登记日普通 BUY 先由既有日终净额算法形成 lot，再保存与 core record 数量对齐的归属；不改 opening 或制造 CA Fill。

冻结 delegation plan 承载数量来源、规则和操作身份，正式 runner 显式传入。V1 支持显式确认实施的免税 share-premium capitalization、exempt_no_tax_basis、继承 parent age、single_parent_only 与 reject_noninteger。V1 多 parent、其他税类或未知规则硬停。来源真实性与 known_asof 仍为调用者声明。

上市 lot 继承登记 parent 的 acquisition date；effect/listing 日期保留在绑定和阶段事实中。收盘上市 lot 不进入同日开盘卖出的 FIFO 处置；实际数量只取成功 core entitlement，并验证上市操作已处理、权益已消费。preflight 仅读取并计算局部视图。

## Alternatives considered

- 只改派生 lots：restore 会重建失败，丢失 CA 来源与阶段幂等证据。
- 把 CA 当普通 Fill 或改 opening：破坏实际买入日期、日终净额和历史数量约定。
- 在 policy 上附加未进入冻结 plan 的数量操作：使来源/操作 hash 未覆盖实际执行。
- 只交孤立 bridge 让接口测试通过：当前正式 CA runner 仍拒绝正送转，不能称其已接通。

## Consequences

V1 不提供多 parent 分配、应税送股、新税基分摊或零碎股处理。显式 TEST_ONLY V2 的逐 parent 整数交付与收入归属由[混合收入 Note](2026-11-19-mixed-ca-income-allocation.md)拥有；没有真实 mixed 分配规则被认证。严格拒绝未知输入不能据此筛除经济池。合成接口验证不认证真实资料、税收类别、PIT 或经济结果，formal_actual 保持 false。

相关既有决定：[持股账本](2026-11-14-holding-tax-ledger.md)、[CA/tax context](2026-11-17-tax-ca-context-integration.md)。数量接线是显式扩展，普通成交、现金-only 和唯一 core apply 的归属保持有效。
