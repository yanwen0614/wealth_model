# 股息税务账本 foundation

此包生成日终净额数量、登记日享权及未舍入应税明细，不接生产 runner、core 现金操作或真实扣税。`FORMAL_ACTUAL=False`；扣收/冻结时点、分分钱位舍入层级、特殊自然月末/闰年算法仍未完整确认。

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
- 仅支持101号政策，登记日2015-09-09起；9月8日及更早未实现。普通日历域为取得/处置日1–28日且周年对应日存在，边界当天属“以内”；特殊日期不回退30/365。
- 金额接收有限非负Decimal或十进制字符串，拒绝float。规范系数最多128位、指数绝对值最多128；超域明确拒绝。计算/规范化/序列化使用整数系数与指数，不依赖外部Decimal context，无取分和金额汇总API。

## 重放与checkpoint

同种事实在账户×代码内同ID同载荷幂等、异载荷拒绝。派生ID使用命名空间及规范元组SHA256。闭日ID/日期重复必须载荷一致；原事实可跨闭日重放，新迟到事实或逆序日期拒绝。

`snapshot()` 返回嵌套不可变记录；`checkpoint(snapshot)` 返回独立JSON兼容树，调用方可选择保存。`restore(payload)` 只验证当前checkpoint自身的输入与派生结果：严格解析后在独立候选用同一账本转移重新推导，逐字段核对ID引用、账户代码、日期、守恒、完整性与明细；不一致拒绝，原ledger不变。无磁盘事务或历史源数据导入器。

## 验证入口

运行代码 `52636b1ef36ea567f9ac009f9417eaa164394b3b` 的31项定向测试为0F/0E/0S，限定本包＋测试文件的basic Pyright为0 errors/0 warnings，独立源码审查及有限质量验收PASS。定向用例 `tests.unit.backtest.test_tax_ledger` 覆盖手算、净额、独立享权、未知信息、重放/恢复、登记日四项回归及敌对Decimal环境。

测试使用namespace shells跳过父包门面，真实加载本树源码和测试文件，torch_loaded=false；不代表父包门面正常导入、生产runner/core cash/debit集成或全仓通过。三项未确认税务规则保持开放，formal_actual=false。运行代码身份与仅更新说明的文档提交身份分列于证据补充收据。

决策依据见[Agent Note](../../../docs/agent/note/implemented/feature/2026-11-14-holding-tax-ledger.md)。
