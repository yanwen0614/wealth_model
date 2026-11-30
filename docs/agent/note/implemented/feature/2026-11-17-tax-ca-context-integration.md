# Agent Note: 单一 CA context 与真实税现金执行接线

Status: implemented — opt-in 接口及合成验证存在；正式来源与经济目标仍需独立验收

## Problem

纯身份绑定不能自动证明分红已执行、税款已到账扣除或实际可用现金足额。
CA context 的零暴露登记探针也不能冒充有税务享权的分红声明。

## Decision

`run_statutory_ca_backtest` 直接组合现有税 wrapper 与公开 core 账户执行。
`CorporateActionContext` 是唯一 CA hook；纯现金阶段使用公开 provider 产生、binder 核验的原 operation IDs。
冻结计划防御复制来源行、事件和元数据，保持 account/period/窗口及来源身份一致。
逐事件委托检查真实登记 ID、processed 状态、来源身份、可知门槛及已附着 policy。
机械日期和数量检查仍由 context 执行。默认无委托的 strict context 仍拒绝正现金未知税务。

未知、混合送转及配股继续保留 descriptor 和登记暴露检查。
`GuardRecordMapping` 只允许相同账户/事件/计划/source 映射下，processed 登记的有效数值恰为 0，
且相关事件或代码没有正未上市权益、现金应收等既存权利，作为未暴露证据。
相同判定用于税 reserve、CA observer 和阶段操作的零数量 shortcut；登记为正或已到期却缺登记硬停。
登记日 core 在开盘订单后、BEFORE_DECISION 前登记。未来登记及同日登记前为 PENDING_RECORD，
不伪造零、不因尚未执行就 reserve 全部现金；BEFORE_DECISION、日终和次日仍无反馈为 UNKNOWN。
observer 使用绑定的实际截止时钟，登记日 15:00 起必须有权威记录；时钟真实性仍是 caller claim。
真实零登记后的新买入保留正常交易，不给该事件补造 CA 现金或税事实。
已知零现金没有伪造的 DividendDeclaration 或经济现金阶段。
登记后的部分或全部卖出不消灭历史享权；纯现金支付不要求当前持仓等于登记数量。
同日除息和派息时，付款检查允许本批已经排在付款之前、与 binder 声明匹配的应收阶段。
必须匹配 event、instrument、登记与应收 ID、原始每股金额、零预扣及同日 ex/pay 日期；未来或错配阶段不算前序应收。
已有应收则检查实际已处理 ID、金额及关联；已处理付款保留幂等性。
计划阶段不证明到账，core 仍实际执行 CA，policy 仍验证实际 receipt、税负债及最终 journal。
金额一致性由 `tax_execution.receipt_amount_matches_entitlement` 集中判定：允许原始 Decimal 精确总额，
或可精确转为 core 登记数量的整数与同原值十进制往返一致的每股 float 所产生的唯一有限 binary64 乘积。
实际金额必须精确等于该乘积的 `Decimal(str(...))`；不使用 epsilon、ULP 区间或把 actual 再转 float。
历史 receipt 的机械分支还要求唯一 event/account/code、来源及每股值一致、完整登记日覆盖与登记总量相等，
先合计 registered_shares 再作一次乘法；不使用出售后 remaining_shares 或逐 lot 浮点和。
缺证据保留 unknown；来源前缀不认证实际到账。数值一致性也不认证来源真实性或 PIT。
原始每股 Decimal 继续作为税基；实际 receipt 金额、来源和序列化载荷保持观察值，现金和税款不据此另行舍入。

透明 fanout 顺序为 policy、ExposureAudit、显式只读 observers、可选 dated quantity 叶子审计、context。
各成员获得同一个原始 update；异常直接传播，重复实例、嵌套 fanout、subdelegate 被拒绝。
占用审计覆盖每条 update 的 pre/post 正持仓、锁定、未上市权益及 active 买单代码并集，限制为 10。
卖出意图不给槽位信用，现金应收和税 reserve 不占股票槽位。

入口显式校验实际执行日历 hash、reset、来源覆盖声明和费用配置，拒绝额外 hook、隐式 buffer 及任意外传数量 resolver。
预决策使用 core 已扣 reserve 的真实 available_cash；卖后买使用 core 实际回款。
评价日可以早于已核验计划终点；未来付款不执行，E 日库存、现金应收和已发生未付税负债保留。

显式 `market_binding=BoundEpisodeMarket` 将已绑定的 dated market/quantity/fee 接入同一税 CA core 调用。
period、完整 main 日历/窗口、states 引用和规范 CA events 必须匹配；调用方不能再覆盖 market、身份、日历或 fee resolver。
该模式不挂 market binding 的 pretax action hook；context 仍是唯一 CA owner。
数量来源解析、前瞻执行日的原始申报校验、实际执行日的 core resolver 及成交后审计复用同一组既有实现；
fee resolver 保留 binding 中的同一对象。数量审计无 subdelegate，各原观察者的顺序和 update 身份保留。
只传递既有 fixed-share intent，不重新排序、归整持仓或重算 raw target delta；
`raw_order_integer_target_dated_delta_v1` 的决策仍由[dated projection note](2026-11-17-dated-quantity-raw-order-projection.md)拥有。
旧 market 入口仍走其 pretax 路径；未传 market_binding 的税入口保持原有语义。

calendar 默认沿用 legacy。显式 V2 仅接受已有注册 `CalendarBinding` exact 类型，
且必须与 `calendar_binding_for(policy.tax_state)` 返回的 V2 绑定相等。
V2 policy 缺调用方显式预期绑定、legacy policy 配 V2、绑定不匹配均拒绝。
此入口不定义新 profile，不改变 calendar 算法；配套控制只验证已接受公开契约的接线。

## Alternatives considered

- 同时挂 provider 和 context hook：可能重复发送 CA，故只由 context 发冻结操作。
- 为未知登记伪造税声明：混淆零暴露与免税，故保留独立 guard 映射。
- 以当前可卖量、当前空仓或 record=0 的单字段判定未暴露：会漏掉锁定股、历史登记权利及正未上市权益。
- 在同日第一个开盘 snapshot 就要求登记完成：早于 core 的登记阶段，会阻断正常 pending；故按真实阶段分辨等待与缺失。
- 复用会过滤重复 update 的研究观察者：无法验证完整权威反馈，故直接使用透明 CompositeObserver。
- 对所有新入口限制 legacy：稳定公开契约已支持显式 V2，故使用严格匹配而非额外限制。
- 将 source claim 或合成现金闭环当作正式税后证明：缺真实完整性与 PIT 证据，故 formal_actual 恒 false。
- 外传独立 quantity/fee/hook 覆盖：可能混用执行日规则或重复消费 CA，故组合只接受显式绑定并共享既有 resolver 与 context owner。

## Consequences

来源完整性、实施真实性、可知门槛及 phase clock 的真实性仍是有引用的 caller claims。
它们不会因 binder covered、未知 operation 未出现或 synthetic 通过而自动升级为已核实。
CA 与数量完整性分别进入 DayClose 的对应公开字段；未知不会写成已知零。
三个 `test_tax_ca_*` 套件覆盖默认拒绝、实际登记与身份、透明反馈、10/11 占用、
零/未知/混合/配股、晚知、99/100 历史收据、首笔旧买单 reserve、卖后买、E 日及显式 V2 接线。
实现仍要求现有 T1_OPEN/final mark、空实际期初持仓及默认 100-lot 配置；显式 market binding 在该配置上使用已校验的 dated core 数量规则。
没有真实 source IO、实盘账户、真实半年回测或最终经济目标通过的声明。

相关基础：[纯身份绑定](2026-11-17-ca-tax-identity-binding.md)、
[税 calendar](2026-11-17-tax-calendar-profile.md)、[持股税务账本](2026-11-14-holding-tax-ledger.md)。
来源的 cached namespace 与独立原行 T=0 窄域由[cached source view 决定](2026-11-20-cached-dividend-source-view.md)拥有；不改变唯一 core owner 或原 guard 时序。
