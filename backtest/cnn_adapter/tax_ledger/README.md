# 股息税务账本 foundation

回测 runner 在交易日历上把实际成交、公司行动和到账事实交给本包。本包生成日终净额数量、登记日享权及未舍入应税明细。`tax_ca_runner` 与 `tax_cash_policy` 将适用的分红及扣税现金操作交给 core，账户现金随执行更新。现有证据覆盖限定的合成与 CPU 路径。

v2 F3 的历史税后验证窗为 2021-04 至 09，测试窗为 2021-10 至 2022-03，均未运行税后账户（`FORMAL_ACTUAL=False`）。「现金 0004」和「配股排除 0032」是验证窗的离线来源核查批次。合成与 CPU 测试覆盖组件机制，实际账户仍需完整策略交付、公司行动与股份数量覆盖及期末权益对账。[F3 阶段](../../../docs/research/NEXT_EXPERIMENT_PLAN.md#v2-f3-已完成到哪里) · [输入缺口](../../../docs/evidence_guide.md#工程检查与正式验收)

## 输入与顺序

1. `HoldingTaxLedger(as_of_date)` 表示起点日终。对每个账户×代码 `seed_opening(OpeningPosition(...))`，包括空仓；所有 scope 须在第一条事实前声明。
2. 起点数量覆盖与 `tax_history_clean` 独立。可靠税明细要求明确干净税务起点及来源；本包不导入历史待处理权益。缺声明不视为零税。
3. `add_fill(FillFact(...))` 输入普通市场实成股数和交割日，不接拒单。一个开放交割日内可乱序；开启另一日之前须闭日。来源未知或非普通交易保留为事实并使数量核查不完整，不伪造普通买入。
4. `add_dividend(DividendEvent(...))` 必须在登记日闭日前提交；可预先提交未来登记事件。事件ID以账户×代码隔离。闭日后新历史事件拒绝，不追算。
5. `close_day(DayClose(...))` 必须给全部已声明scope的 `PositionCoverage`：权威日终股数、数量事实完整性、分红事件完整性与来源。调用方必须覆盖全部实际结算日，不能省略发生变化的中间日期；本包不推断交易日历或验证外部声明真实性。
6. 闭日依次执行净增开lot/净减FIFO/净零保持 → 关联各既有事件×lot处置 → 捕获当日登记日享权。所有计算在候选中完成，失败不发布。
7. `record_payment(DividendReceipt(...))` 仅接独立现金分红到账事实的实际日期、金额和来源；计划 `pay_date` 不等于到账。首版每个事件只接受一条实际到账事实，同ID重放除外；不支持拆分到账。

`TaxLot` 保留 admitted、remaining及取得日期。各 `DividendAllocation` 独立保持 registered=disposed+remaining；后买lot不继承旧分红。`TaxObligation` 只是处置×allocation税务明细候选，不代表 core 已确认负债或已付税款。

## 完整性与金额

- `CoverageResult.quantity_complete` 与 `tax_detail_complete` 分列。历史缺口保留，不因后续某一天完整而消失。未知税额为 `None`＋`UNRESOLVED`；已确认免税为明确Decimal零。
- 取得日期未知时不猜FIFO顺序；发生净减则数量状态不完整。日终持仓差异或未知送转/配股等保留事实，阻断可靠明细，不删除股票。
- 登记日2015-09-09起支持101号政策候选；更早日期未实现。默认`classify_holding`仅接取得/处置日1–28日且周年对应日存在的保守日历域；显式`CalendarBinding`的`classify_holding_for`另支持对应日/月末截断候选算法，均不以30/365替代自然月/年，也不构成官方日历规则认证。
- 金额接收有限非负Decimal或十进制字符串，拒绝float。规范系数最多128位、指数绝对值最多128；超域明确拒绝。计算/规范化/序列化使用整数系数与指数，不依赖外部Decimal context，无取分和金额汇总API。

## 重放与checkpoint

同种事实在账户×代码内同ID同载荷幂等、异载荷拒绝。派生ID使用命名空间及规范元组SHA256。闭日ID/日期重复必须载荷一致；原事实可跨闭日重放，新迟到事实或逆序日期拒绝。

`snapshot()` 返回嵌套不可变记录；`checkpoint(snapshot)` 返回独立JSON兼容树，调用方可选择保存。`restore(payload)` 只验证当前checkpoint自身的输入与派生结果：严格解析后在独立候选用同一账本转移重新推导，逐字段核对ID引用、账户代码、日期、守恒、完整性与明细；不一致拒绝，原ledger不变。无磁盘事务或历史源数据导入器。

## 验证入口

原独立运行代码 `52636b1ef36ea567f9ac009f9417eaa164394b3b` 的31项定向测试为0F/0E/0S，限定本包＋测试文件的basic Pyright为0 errors/0 warnings，独立源码审查及有限质量验收PASS。定向用例 `tests.unit.backtest.test_tax_ledger` 覆盖手算、净额、独立享权、未知信息、重放/恢复、登记日四项回归及敌对Decimal环境。

526该次使用namespace shells跳过父包门面，真实加载源码和测试文件，torch_loaded=false；该记录保留，不改称正常父包实测。

候选 `390c23487e2f7d20fc230ab49f694a7b9f419e29` 已通过70项定向组合回归（本包31＋因果9＋archive30），0F/0E/0S。`backtest`、`backtest.cnn_adapter`及本包正常父包均实载候选本树，`torch_loaded=true`；内层Popen child24372及外层held wrapper22972均真实exit0，20项加载源码身份匹配、运行前后稳定，独立QG为INTEGRATION_70_UNIT PASS。原9d的40项凭据另存，不由该结果重写原运行H。

[390永久补充manifest](D:/code/cnn_evidence/integration_components_9d386c2_20261115/supplements/integration_390c234_70/MANIFEST.json) SHA256为`9f09183be02785474dced29b5dc00a4554e8f3c1afabaf9a3571b73c61d82971`。其封存QG_PENDING不回写；QG会话`ses_e25845745ffeLGr4tFaYA1B5N2`正式消息`msg_1db7854e0001xol0EU0IfZk94Z`已确认有限组合回归PASS，补充绑定可另存。

当前runner/core cash/debit的限定合成/CPU工程链已接；CA税务delegation仅限来源绑定的纯现金事件，送转字段须显式为零，字段未知、mixed送转、非现金及配股不在该委托支持域。真实来源/PIT、委托消费及税款现金闭环仍待真实运行验证，formal_actual=false。上述31/70项保留原foundation运行身份，不覆盖后续工程链的全部验证，也不代表全仓或正式税后收益验收；390未重跑原29d金融账户。

决策依据见[Agent Note](../../../docs/agent/note/implemented/feature/2026-11-14-holding-tax-ledger.md)。
