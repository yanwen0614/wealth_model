# Agent Note: band10 四臂的逐折身份与完整汇总

Status: implemented — 单折泛化、固定计划、引用及汇总代码具备；账户结论以各generation的完整证据为准

## Problem

[F1 band10 路径](2026-11-13-four-arm-band10-run.md)的退化证据仅属于 F1。
将其直接推广到其余折，会混用预测、训练窗口、行情代码集合和执行 context。
单折结果也不能代表十折完整表现或参数稳定性。

## Decision

- 固定 v2/half_year、seed42、H10/excess/open_open、core0.1.3、raw/historical/CA-on/pretax。
- F2–F10 各自先执行 A target100/500 与 A_deg1/1/band10/exit600/cash0；本折 G-A 不完整则不运行本折后臂。
- 通过后按 B3/1→C1/2→D3/2 串行；没有多折自动执行入口、band 参数或按结果选择折的接口。
- 冻结计划绑定十折完整科学配置、预处理列序、运行设置、每折五类源产物、core及执行文件身份、共享源内容清单、generation映射。
  配置的未知非操作键参加精确比较。checkpoint SHA 和训练提交逐折保留，不要求跨折相同。
- 默认只读复用本折 G-A 的 A：引用完整 NAV/ledger/trades/orders/ResultStore/snapshots/report，核验输入、policy、core、代码、context及manifest。
  不使用历史聚合 backtest.json 替代。九折最低45次账户运行；显式 replay 计划为54次，不静默降级。
- 各折引用共享的冻结源文件注册表，并核对自己的代码集合、精确文件子集和内容；沿用逐折内容锁和 access/canonical 绑定。
  源注册表从fixture或独立冻结材料输入，计划工具不扫描行情、不读取NPZ数组，不新增存储平台或active WAL支持。
- 汇总固定40格，缺失、错误及部分证据保留；经济标准与证据完整性分开，分母恒为10。
  每臂年化≥0、超额>0、三scope并集≤10，完整十折后才给联合≥8/10判定。
- 汇总要求generation plan、冻结study plan及本折成功G-A的完整manifest依赖链。
  执行文件集合精确匹配计划，逐文件核对记录提交中的源码；原始ResultStore三件套、NAV/snapshots、成交、意图、候选与union重新对账。
  成本按raw事件原顺序重算，股息按快照累计值差重算；报告中的PASS或哈希声明不能替代这些证明。
- 源码身份保留实际raw SHA；混合LF/CRLF只有在raw SHA等于记录/计划且逐字节CRLF→LF后等于Git规范内容时才有效。
  新generation的source_snapshot及source_identity由manifest覆盖，保存raw副本和规范关系。
  历史引用没有可核验raw副本时仅接受Git精确LF/CRLF已知SHA来源；当前源码不能替代不同SHA的历史副本。
- 收益、回撤与换手同时绑定主窗原始NAV/snapshots、真实ResultStore.account_metrics、run及report。
  重算复用core0.1.3 evaluate_account：`[initial_capital, *main_snapshots.nav]`，排除anchor与buffer快照，成交金额仅取主窗filled/partial。
  本路径ResultStore指标由account_runner的metric_end/anchor产生，属于main而非buffer/overall；报告年化继续使用原声明窗242/(信号日数−1)。
  有限浮点误差只用于同算法重算核对，缺指标拒绝；汇总经济判定使用重算值，同时保留原声明值。
- 每折000300.SH基准绑定study中的独立指数源SHA及逐字节一致的parquet冻结副本，不能以报告中的scalar或各臂相同代替。
  新generation封存benchmark_source副本和benchmark_reference；读取时核对plan/registry/实际副本SHA，按原benchmark_window重算声明test窗内全部指数交易日。
  基准首末close、完整date/close曲线、n−1期数及242年化随报告保留，anchor和buffer不改变声明窗门槛；缺少取值或引用明确拒绝。
  汇总核对benchmark全身份/数值和excess，并使用受信重算值。F1只在精确外部manifest/c5范围内从已封存A报告取得旧基准，不改旧包也不新增通用旧版豁免。
- union产物由ledger重算后独占写入；已有同名文件必须与重算对象相同才能复用，异值拒绝，禁止覆盖或仅因存在就跳过。
  消费核验先绑定实际来源，再仅规范ledger路径拼写；其余字段精确比较，见[来源身份规则](../bug-fix/2026-11-14-four-arm-union-ledger-source.md)。
- G-C关联要求同code、同日期且先发生的执行回报，以及真实捕获的episode/order/exit-leg映射。
  exit-leg来自实际方法调用上下文，不从ID字符串猜测；缺映射或关联不同腿的回报为UNKNOWN。
  quote和locked只作独立观测，不证明WAIT原因；没有lot/order锁定来源时T+1仍为UNKNOWN。
  COMPLETE/WAIT与reason分别保留；跨日、其他episode/order及未来回报均不借证据。
- F1沿用独立冻结运行的产物；汇总记录实际执行提交和文件覆盖差异，不宣称40格同执行快照。
  F1须在计划内显式pin原generation manifest及code_identity，且来源仅限c5提交、精确15文件集合及其实际内容。
  原策略/runner/occupancy/ledger五文件与新计划也须保持该来源内容；没有精确coverage pin则该格不完整，不泛化源码或AST豁免。
  泛化树的默认F1仍走原引用检查；新的消费文件漂移不会被自动豁免，原F1执行树不受影响。

## Alternatives considered

- 套用F1 G-A或workset/context：不采用，各折预测和源文件集合不同。
- 每折例行重跑第二份A：不作为默认，完整可绑定的G-A A已包含所需逐日逐笔证据；重放须在计划中显式记账。
- 扩大既有 AST 排除列表以吞掉任意代码漂移：不采用；固定的eval旧SHA绑定保持原范围，新折引用要求代码身份一致。
- 无条件扩充源码known-hash集合或以AST相似替代raw身份：不采用，混合换行须有实际raw字节和完整规范内容关系。
- 用report与run互证经济指标、或将含buffer的整段收益直接当main比较：不采用，原始主窗与core的metric_end/anchor是重算范围。
- 用同generation中新写的scalar作benchmark证明或比较各臂彼此一致：不采用，独立源内容身份和固定study引用才是基准来源。
- 等待consumer、正式税务或新存储平台后再准备：不采用，它们不是这条pretax开发路径的依赖。

## Consequences

本工具不证明源数据PIT、active WAL、跨折连续账户、正式税后预算或参数稳定性。
计划的声明身份不等于实际输入已验证；每折执行仍必须完成实时身份、CPU契约、资源、内容锁和漂移检查。
小fixture的分支覆盖不代表真实市场场景覆盖；producer PASS与完整引用消费通过分别核验。
