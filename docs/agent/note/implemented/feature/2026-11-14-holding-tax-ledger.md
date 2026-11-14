# Agent Note: 日终净额股息税务账本基础

Status: implemented — foundation及390正常父包有限组合回归通过；生产接入及正式税后能力未验

## Problem

逐笔 FIFO 和 30/365 天近似不能作为正式税务账本；中性现金能力不提供税务事实。
目标是独立的数量、享权和未舍入应税明细基础，formal_actual 恒为 false。

## Evidence

- [财税〔2012〕85号](https://shanghai.chinatax.gov.cn/zcfw/zcfgk/grsds/201211/t400938.html)第三条：账户为单位、日终结算净增减、FIFO；第八条：自然年/月。
- [财税〔2015〕101号](https://www.mof.gov.cn/gkml/caizhengwengao/wg2015/201510wg/201602/t20160202_1662802.htm)第一至三条：20%/10%/0%、转让后计税、承接85号操作事项，2015-09-08施行。
- [官方答记者问第2问](https://shanghai.chinatax.gov.cn/zcfw/zcjd/201211/t400945.html)给普通同日端点及非闰年二月示例；例2年度文字不协调，不推导通用特殊日算法。
- [深圳证监局2022-08-18提示2](https://www.csrc.gov.cn/shenzhen/c105614/c2939669/content.shtml)确认次一交易日开市前发送应扣数据，不确认券商实际冻结/扣款顺序。
- 上述正文已 extract 核实。舍入层级、具体账户全窗扣收时钟、特殊日完整算法均未确认。

## Decision

模块位于 backtest/cnn_adapter/tax_ledger/{contracts,ledger,calendar,serialization}.py 及包入口；对应单元测试与当前接口说明独立存放。
不改现有包门面、生产 runner、旧研究脚本、core、wheel、依赖或四臂协议；不导入新 core 接口。

### 接口与数据

- frozen TaxLot：account_id/code/lot_id/acquired_settlement_date/admitted_shares/remaining_shares/source_id；admitted_shares 为账本内入账数量，股数为非负整数。
- frozen DividendAllocation：account_id/code/event_id/lot_id/record_date/registered_shares/disposed_shares/remaining_shares/gross_per_share/pay_date/source_id；每个事件×lot独立满足 registered=disposed+remaining，后买股份不继承旧享权。
- frozen TaxObligation：disposal_id/allocation_id/shares/acquired_date/disposal_date/rate/unrounded_tax/status/issues；它是税务明细候选，不自动构成 core 已确认负债。
- FillFact：稳定 fact_id、账户/代码、交割日、buy/sell、正整数实成股数、ordinary_market_trade 来源；拒绝单不作为成交输入。
- OpeningLot 明确取得日期/数量/来源；零持仓也须显式声明完整初始状态，缺失不等于零。
- 初始数量覆盖与历史税务覆盖独立声明：首版不导入历史享权，可靠应税明细仅支持有来源且显式声明无历史待处理享权/处置/追税事项的干净起点；缺声明/非干净时 tax_detail_complete=false，不将缺失税额视为零。
- HoldingTaxLedger：seed_opening、add_fill、add_dividend、record_payment、close_day、snapshot/restore；close_day 接收权威日终持仓与覆盖声明作对账。
- close_day 对账户×代码×日另接分红事件覆盖及来源声明，数量对账不能证明分红完整；缺覆盖使 tax_detail_complete=false，后续单日完整声明不能消除既有历史缺口。
- PositionCoverage 分列 quantity_facts_complete 与 dividend_events_complete；权威日终股数相等不能代替事实完整性声明，缺数量声明使数量核查不完整。
- add_dividend 必须在对应登记日闭日前提交；登记日已闭后新增历史事件拒绝，不追算；原事件同载荷重放仍幂等。
- record_payment 仅接独立到账fact（fact_id/event_id/实际日期/实际金额/来源），与计划 pay_date 分列，绝不表示税款支付；本包不生成 CashOperation。
- 派生ID为命名空间+SHA256(规范JSON元组)：净增lot=(账户,代码,交割日)，allocation=(事件,lot)，处置=(账户,代码,交割日,lot)，应税明细=(处置,allocation)；原始fact/event/opening ID由来源给定并核对载荷，缺失不自动补造。
- Decimal 仅接收有限非负十进制字符串/Decimal，禁止 float 转入。输入/结果规范系数至多128位、指数绝对值至多128，超出明确拒绝；此为实现支持域，不是税法精度。
- 用符号/整数系数/指数处理精确乘法及去尾零规范化，用Decimal元组构造与确定字符串序列化；不调用受ambient context影响的算术/normalize，不继承prec/Emax/Emin/traps，不quantize/取分；首版不提供金额汇总API。
- 结果单列 quantity_complete/tax_detail_complete/issues，税率/金额未知为 None + UNRESOLVED，已知零税率允许明确 Decimal('0')。
- frozen 记录内集合用tuple/不可变映射，构造防御复制；snapshot返回值与内部不得共享可变别名。

### 事件顺序与确定性

1. 明确账户起点及来源完整性；仅开放一个交割日，日内实成事实累积，不逐笔消耗 tax lot。
2. close_day 校验来源与日终对账；按账户×代码净买减卖：净增创建当日唯一稳定 lot，净减按取得日/稳定lot ID FIFO 消耗，净零保持 lot 不变。
3. 对已存在享权映射产出处置分配；随后捕获当日登记日收盘享权，不使已卖股份获得当日登记权利。
   同一次处置分别关联其lot已登记的各事件；各事件独立累计，不共用一份已处置计数；每个lot满足 admitted=remaining+账本内累计处置。
4. 派息事实独立引用事件；处置先于派息时保留处置与享权映射，不把未到账当已付、不猜扣收时钟。
5. 仅实现101号政策域，保守支持登记日2015-09-09起；9月8日及更早为UNRESOLVED，不解释旧制。普通日期分类仅支持取得/处置日均为1–28日且周年/月周年对应日存在的域；比较自然月/年周年日，等于边界仍属以内。其他输入 UNRESOLVED，不采用30/365。
6. 同 fact ID 同规范载荷幂等、不同载荷拒绝；日内输入可乱序但按稳定ID规范化；闭日后仅接受相同事实重放，新增迟到事实/逆序日期拒绝。
   闭日拒绝跨过账本已知登记日：若存在上一闭日/起点之后且本次闭日之前的已知登记事件，要求先关闭其登记日；拒绝保持原快照，restore候选重建执行同一约束。不引入交易日历或历史追算，不以完整性降级代替缺失享权。
7. close_day 原子发布；同闭日ID/输入摘要重放返回原结果，冲突拒绝。checkpoint 包括开放日、待处理事件、全部去重摘要、已闭日结果、lot与历史分配、issues及schema；恢复不丢未派息处置。
   restore严格解析schema/类型（整数拒bool）/有限Decimal及范围，在独立候选用同一状态转移重新推导checkpoint自身保存的事实，逐字段核对稳定ID及全部引用、账户代码、日期、非负数量、lot及allocation处置守恒、完整性与缺口，再整体发布；失败不改变旧账本。不涉及磁盘事务或外部历史导入。
8. 未知送转/配股/转托管或日终股数差异使相关账户×代码进入 UNRESOLVED，停止其可靠税额输出并保留事实；不删股票或伪造普通买入。

### 验证边界

手算：旧lot100+200，日内卖100买100保持原lot；次日净卖150消耗100+50。两次分红每股0.12345/0.06789，处置150股、普通日期10%时分别为1.85175/1.01835，不取分、不串事件。
多事件手算：持100→登记A100→卖40→登记B60→卖30，A累计处置70、B30、各余30；后买不继承A/B。
覆盖历史税务/每日事件覆盖缺失、迟到登记事件拒绝、实际到账与计划日分列、嵌套突变隔离、restore损坏类型/引用/守恒/完整性不发布、2015-09-08政策边界；另测部分卖、多账户、缺初始/来源/日期/金额、未知增减、重放/重启、月末/闰日、Decimal极低prec/窄Emax/Emin/不同traps下计算与序列化一致及超域拒绝。
原独立运行代码身份为 `52636b1ef36ea567f9ac009f9417eaa164394b3b`：31项定向测试0F/0E/0S（含四项登记日回归），限定新包和测试文件的basic Pyright为0 errors/0 warnings；源码审查及上述凭据获独立QG有限质量验收PASS。compile/ruff沿用该代码身份的已有结果，不冒充新增实测。
526原独立测试用namespace shells跳过父包门面，真实加载源码和测试文件，torch_loaded=false；当次证据不代表正常父包导入。扣收/冻结时点、分分钱舍入层级、月末/闰年三项法律缺口保持开放，formal_actual=false。
原始证据及旧失败分别保全于[永久manifest](D:/code/cnn_evidence/holding_tax_ledger_52636b1_20261114_0e69024821854453b937dd9353508a53/MANIFEST.json)，manifest SHA256为`311fdd5d566f341f916f9a6a3af98a2ea19a4462fa73c2f0db3ac77f211376be`。独立QG消息与运行代码、文档身份的绑定见[补充收据](D:/code/cnn_evidence/holding_tax_ledger_52636b1_20261114_0e69024821854453b937dd9353508a53/supplements/qg_final_52636b1/RECEIPT.json)；原seal不回写。

候选运行H `390c23487e2f7d20fc230ab49f694a7b9f419e29` 的70项定向组合回归为0F/0E/0S：本包31、因果9、archive30。正常父包`backtest`、`backtest.cnn_adapter`和本包均实载本树，torch_loaded=true；内层25992持child24372及外层28116持wrapper22972均真实exit0，20项源码身份匹配且稳定。父包正常导入门已通过；生产runner/core cash/debit集成、全仓及正式税后能力仍未验。

[390补充manifest](D:/code/cnn_evidence/integration_components_9d386c2_20261115/supplements/integration_390c234_70/MANIFEST.json) SHA256为`9f09183be02785474dced29b5dc00a4554e8f3c1afabaf9a3571b73c61d82971`，60 payload/411804 B，绑定原9d的40项证据manifest `9edbb1b1cc9ae4a004e2fce189759bf0d0b6d2b295410c067efbc517293c0de9`。原封存QG_PENDING保持不变；独立QG会话`ses_e25845745ffeLGr4tFaYA1B5N2`消息`msg_1db7854e0001xol0EU0IfZk94Z`正式结论为INTEGRATION_70_UNIT PASS。各运行H分列，不把526测试或29d金融运行改写为390运行；文档提交不生成新的运行证据。

## Alternatives considered

- 复用旧逐笔FIFO/30、365天近似：违反已确认日终净额与自然月/年规则。
- 将20%压力预留或中性core支付称为真实税后：缺金额/日历/扣收依据，且foundation无真实账户接线。
- 特殊日使用日期库自动截断、未知来源当普通买入：没有已确认业务依据，保留明确缺口。

## Consequences

可交付可恢复的税务事实与未舍入明细；正式付款金额、责任确认时点、预决策资金约束与生产接入仍独立待办。
