# Agent Note: 信号确认驱动的完整动态仓位政策

Status: implemented — 默认关闭的研究路径已随d90合main并获有限工程验收；30f三格经济1 PASS/2 FAIL，全部新账户停止

## Problem

策略需要依据后续可得信号与价格信息改变目标仓位，并区分目标、未决意图和真实成交。
研究对象是同时包含首入、确认升级、趋势退出与止盈的完整动态政策；结果不能归因为单一机制。
本 note 是该精确机制的唯一决策 owner；固定四臂及其原执行身份、计划和结果保持独立。

## Decision

### 完整政策与范围

| 项目 | primary 契约 |
|---|---|
| 首入 | 有效排名前10、趋势有效且不弱、新鲜T日定价；参考预算为事件时NAV的5% |
| 确认升级 | K=3个相邻市场交易日持续top10且趋势有效不弱，价格浮盈非负；预算升至事件时NAV的10% |
| 半退出 | 未半退出且价格浮盈≥10%，当日为有效弱趋势序列第1日；冻结保留股数并锁存禁加 |
| 完全退出 | 有效排名>600，或相邻2个市场交易日趋势有效且弱；零目标锁存至周期真正关闭 |
| 普通持有 | 无目标事件则不重新等权，不因偏离10%机械补仓或减仓 |
| 硬约束 | lot L=100；`portfolio_top_n=10`显式返回；占用并集最大10 |
| 邻域 | 仅K=2和K=4，其他政策完全相同；primary始终K=3 |

排序为原始`exp_ret`降序、code升序；有效排名缺失不等于排名>600。
研究矩阵定义primary与两个邻域各覆盖同一half_year十折，逐折独立初始化，不跨折择优或替换primary。
已有30f的K3前三格历史开发观察，经济1 PASS、2 FAIL，不构成完整矩阵效果或经济晋级；实现不自动启动账户、余27节点或重训。
流动性、盘势与真实冲击自适应不在该政策内，不新增行业、规模残差或指数择时门。

### 信息时点与有效性

- T日收盘后使用T日预测与权威`AccountView`，订单交core在下一市场交易日open裁决。
- 趋势仅使用截至T−1、按市场日历取出的最近20个交易日，每点必须有日期匹配、可交易、正有限raw close。
  缺任何一点即不可用，不向更早个股有效日期补齐20点；均线含T−1，`close[T−1] < mean20`为弱，等于为不弱。
- 20日窗口跨相关除权日，或T当日刚除权，当日趋势不可用。预热只读取历史行情，不推进持仓或确认计数。
- 浮盈和买入参考定价显式允许使用日期恰为T、可交易、正有限的fresh raw close。
  已持仓标的还须与当次`PositionView.price`数值一致；不一致属于接线错误并阻断。
  新候选没有position时不伪造view mark；仍必须有上述fresh raw定价。
- 缺fresh记录时禁止买入与浮盈驱动决策，不用`last_marks`或成本补作新鲜报价。
  `pnl_price=price/cost−1`要求账户cost正有限，只是价格浮盈，不含未来卖费或完整股息收益。
- 除fresh T日mark外的趋势辅助截止T−1；不得使用T+1 OHLC/量/成交价或未来预测。
  `true_ret`及未来标签不得进入策略决策；程序或数据矛盾不得降级成普通缺信号。

### 目标阶段与执行任务

| 目标阶段 | 目标意义与限制 |
|---|---|
| EMPTY | 无资产、占用、未终态订单或预留，才可建立新周期 |
| PROBE | 首入事件建立的5%参考预算股数目标；仅买正差额 |
| CONFIRMED | 唯一升级事件建立的10%参考预算股数目标；仅买正差额 |
| TRIM_LATCHED | 已锁存半退出和禁加；保留目标固定，不每天再取半 |
| EXIT_LATCHED | 零目标持续有效，优先于其他目标，直到权威占用真正清零 |
| FLAT_WAIT_RELEASE | 普通持仓为零但锁定、未上市权益、未终态订单或预留仍在，不关闭周期 |

目标有效性另存，不把CA失效或缺输入伪装成目标完成；保留阶段历史与失效原因。
意图簿仅保存目标版本、order_id、参考承诺、预留、事件与确认计数，不维护影子现金/股数账户。
返回意图前登记本地“已发待执行”；SUBMITTED发生在执行日，不作为开始预留的条件。
每代码最多一笔未终态订单，同向也不叠发；只更新最新期望目标，不能虚构撤单或完成。
core逐笔裁决后发TERMINAL，PARTIAL剩余量不自动跨日顺延；新重试必须使用新order_id。
FILL的`active_orders`即使已无该单，也必须等TERMINAL才结束该订单及其预留。
真实终态后仅在下一次策略回调按权威账户求差额；observer不自行下单。
重复反馈不重复记账，同日重复策略回调不重复计数或发单；矛盾身份或状态显式阻断。

### 确认、双弱与差额重试

K从首次正成交所在市场交易日的收盘开始，首入前历史不累计；当日合格可记第1日。
确认每天至多推进一次，要求相邻市场日均有有效top10排名及有效不弱趋势；缺失或不合格均归零。
计数达到K后，仍须当次浮盈有效且非负才允许升级；浮盈不是此前各日确认计数的输入。
双弱要求相邻市场日均有有效弱趋势；缺趋势或不弱归零，缺预测本身不打断有效弱趋势序列。
有正成交且旧单已终态后，部分首入允许直接触发一次确认升级；升级只锁存一次。
买入差额每次重试均重新检查top10、不弱趋势和fresh定价；CONFIRMED补买还要求有效非负浮盈。
失去资格只暂停未发差额，不重算或追加原参考预算，不自动降低目标；已发单继续等真实终态。
已锁存退出的重试不依赖买入资格；普通缺预测仍允许有效趋势退出及已有退出任务继续执行。

### 预算、取整与名额

5%/10%是事件时NAV的含预计买入费用参考预算；用fresh T日raw价及决策时已知的买入费用模型，
向下求可负担的整手股数并冻结参考预算、参考价、费用来源与股数，不按未来执行价精确配资。
升级目标为`max(actual_q, new_budget_q)`，只买正差额；差额为零也记录确认和无订单结果，消耗唯一升级。
当日现金不足可缩量，但不得凭空补预算、放宽候选或预支未成交卖款。
下一日跳空可能令支出偏离参考预算或被core现金拒单；不承诺实际权重或支出始终等于5%/10%。

半退出以触发时实际总持仓q计算`sell_goal=L*floor(q/(2L))`，冻结`retain=q−sell_goal`。
触发立即锁存禁加；`sell_goal=0`明确记录零手未执行，不称止盈成交或退出完成。
重试只卖`max(0, actual_q−retain)`，不反复重算一半；锁定量不改变retain。
下一执行日可卖量由core裁决；完全退出按实际全部股数请求，零股遵core规则，余仓如实保留。

每批买入按排名、code稳定顺序，使用权威`available_cash`扣除已发买单参考承诺及本轮预留。
承诺只用于避免重复分配，不回写账户；费用只计一次，滑点已经内嵌成交价，不再当现金费重复扣。
占用按代码取`positions ∪ locked ∪ unlisted_entitlements ∪ 已发新买代码预留`，逐笔预占且始终≤10。
发卖单、拒单或普通持仓为零均不独自释放名额；周期须在资产、锁定、权益、未终态单及预留全零后关闭。
未知外部BUY缺少可靠参考承诺时阻断新增风险；封闭研究入口不支持任意外部订单。
受同一协调器登记的terminal SELL可接收，其FILL/TERMINAL不能作为未知事件丢弃。

### 公司行动与资产事实

相关除权/送转生效时，旧PROBE、CONFIRMED和半退出的非零股数目标全部标失效，停止尚未发出的
补买和半退出差额；保留阶段历史，锁存本周期禁加，禁用所有浮盈驱动条件，包括非负浮盈升级。
已发单不能取消，等真实终态后接受账户结果；不按价格跳变或猜测比例改写目标。
完整退出零目标始终有效。未上市权益继续占槽、维持周期，权威上市入账后再卖。
趋势恢复有效后仍可双弱退出；有效排名退出始终可用。CA中止未完成半退出须单独计数。
CA只由截至本时点已生效事件与权威反馈识别；行情历史不得使用未来公司行动调整。

core的CashPayment/ListShareEntitlement在策略回调后处理，不预支尚未进入available_cash的现金，
不提前把未上市权益当可卖持仓；后续observer继续接收这些权威变化。
资产守恒由core拥有，NAV核验包含现金、净应收、普通持仓与未上市权益；送转入账不等于主动买入完成。

### 终端协调与八步事件顺序

新研究路径由同一目标/意图簿的终端协调器管理E/buffer：锁存已有周期零目标、禁止买入，
不产生普通首入、确认或止盈事件；旧单未终态则等待，终态后按真实持仓续发退出。
已有ExitOnlyStrategy在该显式新路径仅校验E/buffer限制，不额外生成第二套卖单或丢弃协调器卖单。
默认旧分支仍按原行为运行；禁止全局替换旧四臂终端逻辑或更改E、buffer与终值口径。

1. core处理开盘账户动作、旧单裁决与反馈；observer先更新occupancy，再更新精确策略实例的意图簿。
2. 策略回调核对日期、事件序号、权威持仓与全部已发订单；同日重复调用不重复推进计数或发单。
3. 应用截至本时点已生效的CA限制，不预支回调后的付款或权益上市。
4. E/buffer直接进入终端零目标协调，不进入普通买入事件。
5. 普通日更新排名/趋势计数；优先级为已锁存或新完全退出→首次半退出→唯一确认升级→新首入。
6. 每代码有未终态旧单时只更新期望目标，无旧单才依据权威账户求最新差额。
7. 买入按稳定顺序分配现有现金，扣除已发参考承诺和本轮预留，不预支卖款或重复计费。
8. 返回意图前登记order_id、目标版本和预留；真实反馈结束订单，全部占用清零后才关闭周期。

### 接线、身份与实现边界

`StrategyBuildResult.strategy_config_identity`是策略配置身份的唯一可选owner。
它只含规范JSON值，runner在构造后立即规范化、留存并进入config_hash；不接受非有限数或对象repr。
新策略必须提供政策版本、K、5%/10%、MA20、10%浮盈阈值、退出排名600、双弱计数、lot/半退出取整、
entry_rank=10、max_holdings=10、portfolio_top_n=10，以及fresh mark、CA、重试与终端语义版本。
代码H、预测、raw、日历与CA输入身份另列，不用参数哈希替代来源证据。
新主窗maintenance开关也进入配置哈希；identity=None且开关关闭的旧路径保留原哈希与行为。
新路径`portfolio_top_n`显式返回10，不依赖target_size提供cap10。

factory绑定的策略实例必须就是observer反馈接收实例，occupancy先更新；禁止构造策略但漏注册on_update。
研究开关开启时，主评估窗内缺信号的市场日加入maintenance，与buffer去重，不包含仅供预热的日期。
缺预测不伪造Prediction，不运行普通买入资格；有效趋势计数和已有退出任务仍按上述规则处理。
终端协调采用显式研究接线，默认旧包装器分支保持；接线事实与终端语义必须能由身份和trace核对。

| 文件范围 | 实现职责 |
|---|---|
| `backtest/cnn_adapter/dynamic_targets.py` | 纯目标、版本、意图承诺、预留与幂等簿 |
| `backtest/cnn_adapter/dynamic_inputs.py` | T−1市场日趋势、fresh T定价、CA有效性与可得时间记录 |
| `backtest/cnn_adapter/dynamic_position.py` | 动态政策、普通/终端协调、factory与同实例observer |
| `backtest/cnn_adapter/runner.py` | 可选配置身份、默认关闭主窗maintenance、显式终端接线 |
| `backtest/cnn_adapter/execution_audit.py` | 新路径只校验终端订单；旧默认分支保持 |
| `scripts/research/dynamic_position_run.py` | 独立研究入口与完整输入/策略/执行身份绑定 |
| `scripts/research/dynamic_position_study.py` | canonical30、prepared/训练链/来源契约与完整receipt汇总 |
| `scripts/research/dynamic_source_certify.py` | 显式一次fresh认证、精确独占副本与原子COMPLETE |
| `scripts/research/dynamic_position_artifacts.py` | 真实完整快照、订单、主窗/buffer与资产产物 |
| `scripts/research/dynamic_position_consume.py` | 不导动态策略的独立产物消费与最终本地内容核验 |
| `scripts/research/dynamic_account_checks.py` | raw四ID/经济payload、真实SUBMITTED/订单来源及snapshot-ledger桥接 |
| `scripts/research/dynamic_evidence_contracts.py` | 经审Git源码闭包、真实owner和report→receipt封存契约 |
| `scripts/research/dynamic_context_prepare.py` | 已认证本地父源上的真实context worker及Popen准备owner |
| `scripts/research/dynamic_old_a.py` | 旧A共享context独立重算，不调用账户或补造旧curve |
| `tests/unit/backtest/test_dynamic_*.py`及runner定向测试 | 状态、因果、占用、终端与默认关闭回归 |

core0.1.3、固定四臂代码与计划、模型、训练、输入信号、股票池及估值口径不在修改范围。
测试与研究执行仍需独立资源授权；不安装依赖或改共享环境，长程任务用tmux与既有venv，产物在树内tmp。

### 研究来源与证据

研究接口见[动态政策固定十折研究](../../../../research/dynamic_position_study.md)。固定30节点按K3十折、K2十折、K4十折顺序消费，
不按经济失败删格；技术失败保留新attempt。新研究接线以自己的冻结H执行，不借旧四臂H发布新语义。
prepared固定half_year三窗、完整主窗、anchor、3buffer和20市场日前史，绑定真实五文件链及状态/CA生成来源。
主窗研究收益基数使用NAV_E/initial−1，研究annual按242/(Nmain−1)，与旧A研究报告同口径。
core原指标独立使用[initial,*main_NAV]及242/Nmain并另列，不强等研究annual；HS300同窗首末close按242/(n−1)。

旧5144 registry具有SHA/路径而未提供可用的原认证stat，故单凭现在stat不能证明历史连续性。
恢复路径为显式一次fresh读取严格匹配旧expected SHA，streamcopy到独占staging，核源稳定性/目标完整性，再原子发布COMPLETE。
逐项记录原路径、实际读取身份及本地relative_path；本地副本不随原source改变。认证器只复制required源，先做磁盘/字节预算门，
不符保留差异而不升级数据版本；stat变化不自动盲重试。
父源复制后才能运行真实prepare worker，生成共享context及单列趋势前史，最后再发布完整认证closure。
原builder按anchor起点保持共享CA语义，历史record早于anchor的额外事件不反向注入共享actions。
生成器明确入口及完整必要源码由独立经审manifest固定，并与Git H实际blob、真实Popen argv及输出摘要关联。
原函数/类/常量以原源码AST复用，避免执行walkforward_eval顶层推理imports；不改变其业务逻辑。
各节点继承已认证本地字节、实际映射与发布stat，并持有拒写句柄；不隐式重建，不回退远端，也不每格扫描远端内容。
最终consumer实际核本地内容。只读属性/独占目录/句柄不构成OS沙箱；认证时间不证明历史发布可得性。
闭包中的新states/CA/裁剪文件独立SHA绑定父源与生成代码，checkpoint未fresh读取时只保留继承身份链说明。

真实账户返回、child exit、独立artifact PASS与经济结论各自留证。完整snapshots/orders先落盘；末buffer资产保留应收/未上市权益，
不由ledger摘要合成NAV。独立consumer复用通用ledger/fee/NAV/multiset/union核验，不导动态政策自证。
旧A的c5/7da与dynamic/consumer H分列；逐项内容匹配，新增趋势前史单列政策输入。
主窗states/CA或其他共享上下文改变时报告差异并暂停同口径对照，不能把额外改变默认为政策效果。
真实SUBMITTED与order_results、snapshot.active_orders联接intent，逐条raw FILL四ID及经济payload桥ledger；
ResultStore仍只核15经济字段多重集。部分订单使用OrderResult.partial，真实成交raw仍filled，状态域分别处理。
逐日snapshot与最后ledger post_state核现金、可用现金、实际股数、未上市权益及可核marks；锁定股按实际snapshot持股上界核验，
core Snapshot不导出独立locked字段，不虚构该字段或从ledger合成NAV。
消费report不可变，实际caller在consumer真exit0后另封owner和receipt；前驱/汇总共用严格receipt验证，不形成下一节点循环。

### 验证边界与研究解释

原分支的94项本地定向测试记录覆盖契约、有限因果扰动与真实core接口，0失败/0错误/0跳过；限定basic类型检查0错误/0告警，均保留原运行身份。已合main的d90本次实际115项有限工程验收通过；37文件静态与654选行55项为同源码信用，R5normal70另属原范围，详见[范围与永久证据](../bug-fix/2026-11-15-dynamic-type-boundaries.md#consequences)，不拼全仓测试数。
测试分为政策24项、core接口11项、来源/消费/准备契约41项及既有回归18项，均不加载Torch或真实生产数据。
小夹具不替代真实验收。30f历史来源/输入技术验收与三格真实执行及金融ARTIFACT审查已有证据；d90的有限工程PASS不继承这些真实输入审批或账户授权。

| 验证 | 资源预算，非实测结果 |
|---|---|
| 纯状态/因果探针 | ≤11虚构行情代码、60日合成日历、2000反馈；tmp≤8MiB，单进程CPU，≤128MiB/30秒 |
| core接口探针 | 12次顺序小调用，最多2个虚构代码；现金边界76执行日，其余≤10执行日，20日预热；≤100意图，≤512MiB/60秒 |
| 定向回归 | 新模块与runner/终端默认分支；无真实parquet、远端或Torch，与重型验收错开 |

覆盖首入前不计K、首次正成交日可计1、缺排名/趋势重置、缺预测不打断有效双弱、升级零差额，
以及partial+terminal新ID重试、观察者不发单、同向/反向在途互斥、零手半退出、CA目标失效、
未上市权益占槽、当日回调后现金/权益动作、E/buffer唯一订单owner及满10逐笔预占。
fresh T与view不一致须阻断；缺失报价不得补为有效。改变true_ret不改变目标/意图。
删除或扰动可得时点之后的预测/行情/标签，不得改变此前决策；独立oracle不复用生产判断作为期望值。

真实core测试代码还覆盖同日CashPayment：回调前现金不足一手，即使应收计入NAV也不买，
回调后付款增加cash并进入pending_cash，available_cash当日不变；下一交易日开盘前释放，后继既定资格回调才可使用。
不修改AccountView或注入影子现金；容量部分成交夹具按ADV金额上限设置行情，保证涨价/滑点后仍容纳一手。
上市边界记录上市当天回调持仓/订单、随后上市snapshot及下一callback；末buffer禁止发单导致的40股余仓保留。

默认路径parity仅覆盖普通target和小型raw/CA＋E/buffer两个夹具；比较交易、快照、订单、主窗/缓冲指标与
config_hash的稳定JSON字节，不比较全部manifest/provenance，也不证明固定四臂全部输出逐位稳定。
旧runner与旧execution_audit均从`8e7f92a9edc620b226be2a578f14e5fcc2f45d30`加载，
Git blob分别为`e7bc776379e7aeea55a41b127b7afb3e3d74ce71`与`02ad0ebf57b182a0965284cc40b0f6b5f3efe884`；
旧runner显式绑定旧wrapper，并校验两侧wrapper不是同一个类；两项有限parity夹具均已运行通过。

收益研究复用可追溯的half_year十折信号与同口径A对照，逐折独立账户、禁止跨折择优。
primary/邻域比较完整政策效果，只提供确认期局部敏感性，不证明单机制归因或全部参数稳定。
无干净半年留出窗；历史开发对照不能冒充新的样本外验收。

## Alternatives considered

- **固定四臂**：保留作已冻结基线，不由动态政策替换；结果见[逐折汇总](../../../../research/halfyear_four_arm_band10_results_20261114.md)。
- **只改固定拆单节奏**：不足以研究后续信息改变目标，不作为本政策的完整机制。
- **固定10%带状再平衡**：不采用；[W1/W2](../../proposed/feature/2026-11-12-w1-position-sizing-plan.md)研究权重偏离，本政策只按信息事件改变目标。
- **CA后按价格跳变换算旧目标**：不采用，不能据价格证明股份比例与可得时间；采用非零目标失效与周期禁加。
- **包装器与策略各自生成terminal卖单**：不采用，会形成两个订单owner；新路径统一目标/意图簿，旧默认分支保持。
- **缓存摘要代替真实执行或用邻域赢家替primary**：不采用，不能替代成交、费用、权益与来源核验。
- **把旧SHA加现在stat冒充原认证连续性**：不采用，不能填补原认证stat缺失；采用一次fresh匹配旧锚并建立新本地继承起点。
- **只凭相同SHA接受任意预测副本**：不采用；source-first以固定SHA的parent-stage绑定旧inventory原路径、角色及确定seed副本路径/actual SHA/stat，context必须引用同一stage。
  最终证书保留旧original_path及实际stream_source_path；直接closure入口继续要求旧原路径，避免路径身份在准备和最终消费之间丢失。
- **每格重新扫描远端内容**：不采用；认证来源字节、精确副本、节点锁/stat门及最终内容核验各自保留准确范围。
- **静默忽略空WAL或复用短诊断PASS**：不采用。只有绑定旧registry/DB/WAL pins及诊断引用的显式resolution，
  才可在实际DB streamcopy全程持双只读拒写/删除句柄、两端复验0B/EOF/empty SHA/stat后接受。
  `EMPTY_WAL_VALIDATED_NO_FRAMES`不是provider载荷；证书与继承校验保留resolution及DB来源/目标身份，required集合不变。
  不连接/修复源SQLite，不删除/截断/回退/immutable；其他sidecar保持默认拒绝。
  空WAL助手必须进入正式approval与execution_files闭包；独立generator_sources或测试指纹不能替代这两项身份。
- **非训练入口执行data包训练重导出**：不采用；schema由真实本树源码直接载入，避免引入Torch，源码同时进入审批及执行身份/读取锁清单。
- **同时加入流动性/盘势/真实冲击自适应**：延后，现有日线及core滑点不证明盘口流动性或真实冲击。

## Consequences

策略与独立入口已有实现并随d90合main，runner的主窗maintenance及同簿terminal开关默认False，该研究路径需显式factory、执行日历与评估末端；已完成的有限工程验收不产生新的账户授权。
历史来源认证、prepared/plan、独立输入验收及K3:F1/F2/F3执行和消费均绑定`30f6297ec26270107e9728579730051d6425e574`。三格金融ARTIFACT审查均PASS，经济仅F1 PASS、F2/F3 FAIL，已停止新账户、余27未授权；详细数值、F2账面贡献和F3口径见[当前结果](../../../../research/halfyear_four_arm_band10_results_20261114.md#动态k3前缀的当前结果)。这不是十折/稳定性/OOS或正式税后通过。
旧30f审批与三格receipt/plan不回写、不替换H。本版本`cnn_adapter`闭包包含已合税务源码，新执行须另行冻结H与完整闭包、审批及计划；不得为通过旧pin缩减闭包或修改合同。QG只读与F3-only资源预算分别由[QG note](../process/2026-11-15-qg-readonly-resource-budget.md)和[F3 note](../process/2026-11-15-f3-account-resource-budget.md)拥有，不合并scope或自动继承到新账户。
新增政策可能放大持续错误排名，也可能因等待确认错过上涨；不承诺改善固定政策的通过折数。
pretax或既定压力税不等于正式税后；源字段整体PIT、连续账户和正式税预算缺口继续保留。
保留拒单、锁仓、余仓、权益、缺输入、CA中止任务、费用和终值分项，不以账面PASS冒充可变现收益。
精确机制只由本note拥有，活动文档引用此处；不得并列创建拥有相同机制的第二份note。
