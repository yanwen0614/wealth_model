# Agent Note: 混合 CA 现金与应税收入的独立归属

Status: implemented — V2 机械能力仅显式 TEST_ONLY；真实 mixed 收入分配规则未认证

## Problem

实际派现 C、每登记旧股的应税收入 B 与股票取得成本是不同量。混合事件不能用 C 代替 B，
不能把 B 原样复制给 child，也不能无来源地把 child 视为没有该事件的收入义务。
真实 002846 的 C=B=0.149971、转增 0.6 不证明 parent/child 的收入分配法或 share-premium 来源。
600853 的 C=0.02 不证明其 B；实现不默认 B=0.02、0.07 或面值 1。

## Decision

`DividendEventV2`、`DividendAllocationV2` 与 `CAQuantityBindingV2` 独立记录 C、B、B 的来源/单位/规则，
以及税收入分配 rule/source/stage。数量 attribution 与 age inheritance 不充当税收入分配依据。
`TaxObligationV2` 记录已释放收入及精确税额的约分整数分子/分母。

唯一注册的分配规则为 `TEST_ONLY_proportional_at_create_v1`，来源必须显式为
`TEST_ONLY:proportional_income_oracle_v1`，生效阶段为 create，且 test_only=True。
每个登记 parent 的收入总额为 B×登记旧股；create 时其尚未释放的收入按当时剩余父股和该 parent
对应的新增股数比例分到 parent 与未上市 child。create 前处置按当时 parent 的敞口释放。
child 上市只增加可处置数量，不重复分配收入。原 FIFO、acquisition clock 和收盘上市排除同日开盘处置保持有效。

处置按该 lot 剩余收入×处置股数/剩余股数释放收入，即使税率为零也记录释放。
每个 event/account/code/record-parent 始终核对：B×登记旧股=累计释放+父及未上市/child 剩余收入。
完整份额、收入、税额以有理数计算；分组汇总后才按既有规则向上取分。非终止小数的
unrounded_tax Decimal 展示值为 None，精确金额保留在 obligation 的 rational 字段，确定税额仍给 payable_cents。
reserve 使用剩余 lot 收入的逐股税额向上取分上界；这是保守现金预算，不是先舍入实际税收入。
V2 reserve planner 的目标和操作差额使用整数分。实际 held/available 经 Decimal(str(actual)) 向下映射可用整分，
不把不足一分的 reserve 余额算作可覆盖的一整分，也不发送整分差为零的浮点尾差操作。
正一分差仍发出 0.01 的 reserve；不足一分的已有 reserve 保留原实际余额，现金资产、收入及税额不据此舍入。
这可能比目标多保留不足一分的预算，是保守现金约束；V1 的既有 reserve 路径保持原样。

登记时逐 parent 要求 100 股倍数、每个已明示送股/转增组件均为整数；组件之和须等于 core 实际 entitlement。
per_record_share 单位明确时，操作生成器使用分母 1 与 reject_noninteger；原来源事件不被改写成已认证规则。
record/create/list 仍由唯一原 CA context 发往 core apply。现金 receipt 仅观察 C×登记旧股，不造非现金 receipt。
checkpoint 泛型 decoder 复用注册类型，重放全部阶段、处置及派生值；重复阶段幂等，篡改归属/金额拒绝。

正式 runner 的 `allow_test_only_mixed` 默认 False；显式 True 才可重建 TEST_ONLY plan，且不得配 production market_binding。
结果 provenance 标 TEST_ONLY、formal_actual=false。真实分配规则缺失的事件保留 guard，不在全部 phase 起点拒绝；
其实际权益为正或到期未知时仍拒绝，零权益沿既有 guard 规则推进。没有真实六 case binding 被本实现认证。
V1 纯现金与既有免税资本转增的版本和语义保留，见[数量桥 Note](2026-11-19-ca-tax-lot-bridge.md)。

## Alternatives considered

- 把现金 C 当成应税收入 B：无法表达现金加应税送股，且会错误调整 core 实收。
- 每旧股 B 复制到所有新股：使事件应税总收入膨胀；只留父股则在原股卖尽而 child 仍持有时丢失归属。
- 以继承年龄或数量 parent attribution 代替税分配来源：两者不证明收入如何分摊，故使用独立规则和来源。
- 用 Decimal 预舍入每股或每 parent：对 0.3 等非终止分母产生累计偏差，故持久化有理数并在分组后计分。
- 直接用浮点 held-target 生成 reserve 差额：760 分目标与实际 held=7.6000000000000005 会生成
  8.881784197001252e-16 的 RELEASE，不能改变 core available_cash；故在既有税款整分预算单位比较，不放宽 core 校验或引入 epsilon。
- 把合成比例规则默认为真实合法规则：缺真实来源，故仅 TEST_ONLY 显式开关可用。

## Consequences

这是机械能力与合成 oracle，不能作为真实税务、真实来源/PIT、业务账户或经济成功证明。
未知 B/来源/单位、税分配规则、零碎股继续拒绝整个有权益事件；不降现金、不删股、不假定免税。
整分 reserve 映射不证明真实税务分配规则；不得据合成工程验证声称真实六 case 已可用。
