# Agent Note: 当前真实原始输入与历史训练缓存的独立选行抽样

Status: proposed — 设计已获独立 QG 接受；候选源码具备限定小夹具自检，待独立代码复验，完整真实执行仍需单独授权

## Problem

half_year 审计依赖训练缓存索引，未独立重选真实源行；9e52 探针只运行合成夹具。
历史 raw 缺可信内容绑定，新算 SHA 只能证明当前读取版本，不能倒证历史训练来源。
动态账户 context states 的认证对象不同，不属于训练 warmup、窗口或标签 purge 证据。

## Proposal

仅 F1 training=2019-10-01..2020-03-31、validation=2020-04-01..2020-09-30。
固定 relative、seq60、H10、require_labels=true、cap250；读取完整原训练 config 派生实际 cache key。
样本及 expected 不依赖 cache、生产 selector、预测、收益或核查结果。
只比原始行、时序、open 和窗口/标签价格依赖；不比 excess 数值、类别或 F80 features。
本批禁止生产 fullreader stage、模型、DataLoader、训练及动态账户 context 消费。

### 身份与状态

- 默认 current 模式：在同一拒写/拒删除句柄生命周期内，对当前 raw 完整流式 SHA、两遍窄列扫描。
- 记录规范 UNC、句柄 fileID/volume、size、mtime、footer/schema、前后 identity；manifest 只作声明。
- Windows CreateFileW 使用 GENERIC_READ、OPEN_EXISTING、仅 FILE_SHARE_READ；共享冲突即停止。
- 用该句柄建立只读 seek/read adapter，不以原路径另开 Arrow 文件；禁止 mmap 原 raw。
- 句柄同一性、metadata 前后稳定是必要条件，不能证明远端管理员或存储层永不可改。
- 当前 seal 下全声明且非空样本比对通过：PASS_CURRENT_SOURCE_SAMPLE_COMPARISON。
- 历史 claim 固定 historical_training_source_binding=false；不发布历史训练闭环 PASS。
- strict_historical 模式无外部可信、绑定历史训练及当前对象的 seal：BLOCKED_HISTORICAL_SOURCE_BINDING。
- strict_historical 首轮只实现无 seal 拒绝，不接受任意 JSON/SHA 自动升级；可信 seal 消费另审。
- 差异用 DIFFERENCE；必需类别缺失用 NOT_COVERED；配置/时间/重复键歧义用 BLOCKED_INPUT。
- 资源/IO/deadline/锁失败各留明确失败码；普通异常为 ERROR，不能算差异检测成功。
- strict IPO 无独立上市元数据时单列 NOT_COVERED；不参与三类 current 比较的通过分母。

### 两遍扫描与跑前固定选样

raw 路径固定为 Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet。
训练 metadata 使用主仓 logs/walkforward_v2_halfyear/F1/run_s42；缓存根 E:/cnn_cache。
首遍 columns=code/kline_time/is_trading，batch32768、Arrow 单线程，遍历全部 row group，不用生产下推界。
全 source 每 code 仅维护 last 精确 timestamp 强制严格递增；跨 row group/batch 逆序或重复即拒绝。
不保存全源 Python set，不排序修复，不选择重复记录；乱序支持不属于本轮。
必须验证非空合法 code、无时区日频午夜时间及非空布尔交易标记；不截日或隐式 truthy 转换。
每 role 只维护计数、最多59个前置有效行身份、最后 False 时间、窗内 False 连段及恢复标记。
原始物理行身份为 (current_sha256,row_group,row_index_in_group)，行号从过滤前累计，跨 batch 不重置。
另记global_row_number=sum(前置rowgroup行数)+row_index_in_group；不声称存在压缩文件内的逐行字节offset。
每 role 各选以下资格的字典序最小 code；规范 code 以原字符串为准，不去后缀/补零/合并。

| 类别 | 固定资格 |
|---|---|
| normal | 窗前 true>=59，窗内 true>=71；第59条 context 时间至 E 无显式 False |
| suspension | 窗前 true>=59，窗内 true>=71；[S,E] 内至少5条连续源记录 False，之后同窗恢复 True |
| history-short | 窗前 true 为0..58；窗内 true>=71；不把首个 raw 日期当上市日 |

连续 False 指该 code 连续源记录，不声称五交易日；恢复行及False段必须进入受检见证范围。
history-short 的窗前计数涵盖 S 前全部 raw 有效记录，不能局限于日历回看期。
先按绑定的排除名单去掉整 code（F1当前为空），再各类字典序选样；normal/suspension/history-short资格互斥。
三类可在两个 role 重复 code；同一 role 同码多类属于规则错误即BLOCKED，不按优先级偷偷去重。
类的输出顺序固定normal/suspension/history-short。不按 open 有效性重新选码。
缺类即 NOT_COVERED；已选 code 无有效窗口也不得换码，并报告非空覆盖失败。
首遍结束发布 sample_selection.json 后才打开 cache；不根据 cache 缺码/差异回退下一个 code。
第二遍 columns=code/kline_time/is_trading/open，同一原始句柄，遍历全部 row group。
仅保留固定 code 的必要历史与边界反证，跨 role 共用；首遍摘要与第二遍候选行统计必须一致。
context 前第60条、窗后首条、窗内最后11条及明确 False 行保存为边界见证。

### 独立 oracle 与实际 cache adapter

纯 oracle 不 import data.*、生产 context_limit/cutoff/timefilter/build_groups/valid_starts 或 cache expected。
select_rows(rows, start_ns, end_ns, context_count=59) 返回有窗内 true 的 code 的最后59条窗前 true 加窗内 true。
enumerate_dependencies(selected, seq_len=60, horizon=10, require_labels=True) 以非 context label 行 j 枚举。
完整输入为 j-59..j，价格依赖为 j+1 和 j+11；不存在即 purge，不从下个 role 借行。
记录有效窗口及 context label、历史不足、尾部价格不足、无效原价的拒绝集合。
端点存在性与窗口有效性分列；两行存在不能直接推出窗口必须保留，见下方标签事实边界。
cap250 必须核实未触发；触发则 BLOCKED_UNSUPPORTED_SAMPLING，不照搬 np.linspace 自证。
纯 compare_actual(expected, actual_rows, actual_windows) 返回全集合差异，不只比幸存交集。
cache adapter 仅标准库+NumPy，不导入 data 包或其helper（父包会带入Torch），不导入Torch。
完整 config/key 定位在同模块的纯JSON/hash构造器完成，单独重建身份、bins与relative规则摘要。
规则常量/分组以冻结源码的可审计literal快照为依据；对源码blob/schema固定，不exec或导入生产文件。
构造完整key payload保存，核config所有字段、版本/排除digest/UNC-stat/schema指纹，拒绝未知字段布局。
该定位构造器不供oracle调用；固定F1两个已知key只做测试golden，不能作为运行fallback或选码依据。
要求单一匹配 generation、.ok、meta/头部完整且 offset 无重叠越界；多 generation 不猜实际消费版本。
meta/.ok/四个消费数组先各自取得拒写删句柄，保持到比较和终核身份完成；锁失败无普通path fallback。
只读 mmap kline_time/open/window_starts/window_code_ids；同一已锁fd手动解析NPY头再建mmap+ndarray视图。
不使用不支持file-object mmap的np.load；拒绝object/pickle、结构dtype、非1维、非法order/shape/overflow/尾部长度。
不打开features、future_ret、discrete、close；锁句柄与mmap句柄绑定同一fileID，禁止路径重开竞态。
meta codes/offsets/n_per_code 仅寻址实际值；按 code/time 精确唯一映射 raw 物理行，并核 open。
raw 或 cache 重复时间即 BLOCKED_INPUT，即使价格相同也不取第一条或按价格猜 row-id。
比较各选中 code 的全部行/顺序和全部窗口60行及两价格依赖；禁止额外 label 或缺失预期窗口。
无任何有效窗口的 code 可能被生产 groups 丢弃，需报告该层未覆盖，不能冒称 cache 保存了选行中间帧。
cache 没有 context 标志；实际标志按时间与 S 关系核对，明确标为推导而非持久字段。

### 源码核实的标签事实与判定边界

data/labels.py:6-19 仅以端点非NaN、base>0算float64比值；target=0或负数并不自动拒绝。
data/reader.py:570-593 在excess变换之前建index，要求71行起、非context label且absolute future_ret非NaN。
因此独立检查端点NaN、base<=0，以及float64除法溢出/非有限；有限target无需额外强制正数。
inf端点或运算非有限报告LABEL_VALIDITY_NOT_COVERED，不猜测保留/丢弃，并使窗口有效性子项不通过。
有限端点且base>0、有限比值的label，其pre-excess索引有效性可独立判定；不调用生产标签函数。
float32落盘溢出单独记录为标签数值未覆盖，不把转float32后finite当作pre-excess index准则。
data/dataset.py:277-298 在已有index上替换ret/discrete，未重建或过滤index；全池均值不决定该阶段window保留。
data/labels.py:118-148 的均值仅纳入finite ret；少码无法核实际贡献池、excess数值或后续finite标签可用性。
data/dataset.py:375-391 的label_available是后续finite查询，不等同cache window数组；本工具不核训练消费掩码。
transform_kernel.py:43-62 只填特征缺失，不改变独立open价格数组或重建window；不以特征填0推定label有效。
comparison分别列selected_rows、dependency_existence、pre_excess_window_membership、excess_label_availability。
最后一项固定NOT_COVERED，不属于current限定PASS的声明范围；前三项均完整非空且三类覆盖才能限定PASS。
LABEL_VALIDITY_NOT_COVERED使第三项不完整，从而整体NOT_COVERED；选行子项仍可单独记录一致。
window差异只称当前源与cache不一致，原因未定，不自动归因selector bug。
无法解释的缺window保留差异和具体依赖，不能换码、忽略或用excess未核作通过理由。

### 独立资源 scope 与停止机制

本 profile 名为 real_selection_current_v1，不复用 QG-only、账户或合成 probe profile。
启动 Available>=3GiB，连续3次、间隔5秒；失败留证退出，不观察等待改善或自动重试。
计划系统余量2GiB；RSS停止阈值768MiB；1秒采样 worker 全后代，漏短峰风险保留，不是 OS quota。
owner 也记录自身 RSS；worker 不启动后代；monitor 一次失败、worker 消失、输出缺失均不得 PASS。
绝对 deadline 在 owner 入口固定为 min(request.deadline,入口时间+20min)，包含启动门和 seal，不按stage重置。
停止执行deadline比最终deadline提前15秒，预留终止/wait/失败封存；IO阻塞不能承诺总时长绝对保证。
单 child 顺序完成 seal/两遍扫描/cache比较；owner 真实持有进程句柄、超限终止并 wait 取退出码。
Windows现有venv的python.exe会另起底层Python；worker使用同一venv记录的_base_executable，以-I/-S隔离后恢复该venv的prefix和site-packages。
worker的executable明确是底层Python，prefix/base_prefix/版本及NumPy/PyArrow Python与native扩展路径必须与owner一致，否则拒绝。
environment_owner/worker.json记录PID、parent、原生创建时间、argv及包路径，不声称owner的venv shim不存在。
采样分别记录实际worker、owner、匹配的owner父venv启动器RSS及全启动链合计；768MiB门仍限定实际worker全树。
单个实际worker不启动后代；本地锁测试的预定child是owner持有的受检进程，不属于worker任意派生豁免。
适配不修改venv/依赖或全局环境；本地held-child实测核同一包来源、拒写删改名和真实wait。
8GiB读取预算、32MiB新产物预算；预留1MiB用于停止回执，写前检查剩余预算。
先只读小 metadata/footer，计算 full seal 字节+两遍目标 column chunks+footer重复读取+cache保守预算。
每个row group解码前记录目标列uncompressed bytes、行数、字符串/字典编码和预测展开内存。
预检查公式为当前workerRSS+8×目标列uncompressed bytes+128×row_group行数+64MiB缓冲余量。
预测>768MiB或footer缺必要大小/类型信息即停止，不能减收费或加额继续。
公式是保守工程估计而非形式内存上界；字典/字符串可能额外展开，1秒RSS门仍必需并保留漏峰限制。
batch32768、禁线程/原raw mmap、不将全batch转Python records，逐code状态计数也纳入RSS。
预测超过8GiB即停止，不做完整 seal；footer读取本身计入预算，不能为了估算提前扫描数据。
raw adapter 对每次 read/readinto 的请求和实际字节累计，重复 seek/read 全计；不得绕过 adapter。
cache mmap 内核物理预读不可精确观察：保守预扣四个消费数组的完整文件长度，另记访问切片/页区间。
预算口径为raw实际返回字节+cache保守扣额+metadata实际读字节，并预扣重复源码核验与最多32MiB新产物manifest读取。
这些保守扣额与raw实际计量分别记录，非网卡/内核物理IO保证。
每次 read 前核剩余额，SHA分块<=1MiB；Arrow同样受读前预算与deadline检查，监控负责阻塞IO终止。
估算采用 footer column-chunk compressed sizes；运行重复读可能超过预测，实际累计门仍生效。
raw句柄直至 worker 完成保持拒写/拒删除；异常/被终止后锁随进程回收，留下 owner 真实退出记录。
源码、request、manifest、config、cache meta/.ok 及选中切片在消费前后核身份；不重hash大 features。
existing cache所有消费对象持拒写删锁并终核fileID/stat；不能把当前锁及稳定stat表述为历史不可变证明。
tmux 仅由主会话在后续明确运行窗口启动；本提案不启动 tmux、真实扫描或环境修改。

### 最低产物与接口

request.json 固定mode、paths、deadline；CLI固定HEAD及独立审查的expected-source-sha256，源码常量固定两role/规则/预算。
source digest涵盖新模块，防止未提交候选在同HEAD下变化；不接受自定义fold或任意code。
SOURCE_BINDING_PATHS明确枚举27个文件：scripts两层父包入口、causal_probe的18份Python文件、7份直接参照的data源码。
该集合前后均核对；任一父包入口变化使原expected-source-sha256失效，不能仅凭HEAD或六个新模块接受。
PRODUCTION_BASELINE_PATHS单独固定为reader/labels/dataset/cached_dataset/feature_cache/schema/scaler/excluded_codes八份data文件，
必须与59f0abf代码相同；源码绑定集合不等于允许偏离生产基准的集合。
input_identity.json 记录当前 SHA、锁/UNC/fileID/stat/footer 与 manifest 声明和历史绑定 false。
sample_selection.json 记录每类资格计数、固定 code、无覆盖原因；不输出全市场逐行列表。
raw_rows.json 和 oracle_windows.json 保存固定样本完整行键、context标志、价格依赖和拒绝集合。
comparison.json 保存完整计数、缺失/多余/首差异及各类覆盖；差异列表须受产物预算，不静默截断。
dependency_existence检查全部结构候选（包括NaN/inf标签）与全部实际窗口的去重依赖，在expected/actual完整行键中分别查存在性。
expected/actual/checked数量与两边缺依赖数量独立记录，不以剔除未知标签后的window_match代替。
pre-excess成员未知时仍检查其60行及j+1/j+11结构依赖；存在性通过不升级标签有效性或总体covered门。
receipt.json、held_worker.json内1秒采样、IO摘要、日志和 MANIFEST.json 保留真实退出及源码身份。
结果各自固定 source_PIT_verified=false、historical_training_source_binding=false、bitwise_retraining_verified=false。
historical_tenfold_causality_verified=false；strict IPO未覆盖单列；全局结果不能用 plain PASS 替代限定状态。
只复用 causal_probe.contracts 的 require/ProbeViolation/write_json/output_path，和 provenance 的小源码核验方法。
原 oracle.day/expected_windows、observe_reader、datasets.build 不用于真实模式，避免截日/子池excess/16MiB假设。
原 synthetic 入口、16MiB夹具上限、9项测试和7 child阶段保持原样；真实工具采用同包内薄入口。

### 精确实现文件范围（QG设计通过后）

| 路径 | 职责 |
|---|---|
| scripts/research/causal_probe/real_selection.py | 薄CLI、request验证、单child编排、限定状态/receipt |
| scripts/research/causal_probe/real_source.py | 两遍窄列扫描、预选统计、计量seek/read adapter、current seal |
| scripts/research/causal_probe/row_oracle.py | 纯行结构、独立context/窗口/拒绝集合与比较 |
| scripts/research/causal_probe/real_cache.py | 无data导入的fullcfg/key构造、锁内四数组只读mmap、实际输出解码和唯一行映射 |
| scripts/research/causal_probe/windows_read_lock.py | 最小ctypes Win32锁/句柄身份与清理；可注入API测试 |
| scripts/research/causal_probe/real_resources.py | 预算、绝对deadline、1秒采样及held-child停止/wait |
| tests/unit/scripts/test_real_selection_oracle.py | 独立数学/样本规则/唯一映射向量 |
| tests/unit/scripts/test_real_selection_io.py | mini parquet/cache、锁、IO、预算、deadline、receipt故障 |
| docs/agent/note/proposed/testing/2026-11-15-real-selection-audit.md | 此设计提案 |
| docs/agent/note/implemented/testing/2026-11-14-causal-boundary-probe.md | 仅交叉链接，保留合成probe当前状态 |
| docs/README.md | 提案导航与当前未执行状态 |

不改 data/training/config/train.py、synthetic代码、SQLite helper、依赖/锁文件/虚拟环境。
新模块导入不得执行IO或导入data/torch；纯oracle及cache decoder通过import拒绝守卫验证隔离。
Arrow浮点open的null仅在窄列decoder规范为NaN；字符串、布尔等非法Arrow类型拒绝，不隐式转价格。
读取前核预算/时间，read已返回的字节先无条件记入账本，再报告迟到或额度越界；失败IO回执保留实际数。
owner入口立即固定起始时刻；启动门返回、Popen前、真实wait后、CPU比较前后及成功产物发布均核最早停止deadline。
迟到child即使真实exit0，owner仍失败且保留该0；迟到成功回执不能作为正式receipt发布。
末尾身份核验等统一异常路径必须返回非0；仅限定PASS状态可配exit0。
finalizer拒绝状态/退出码不一致并记录观察值，已有非0退出码保持非0，不因状态写着PASS改成0。
owner仅接受严格int的receipt退出码与真实wait相等且PASS恰配实际0；排除bool/字符串/缺失值，矛盾凭据拒绝而不改写held事实。

### 离线key兼容性输入

测试内冻结完整F1 config/run_identity、schema文本与scaler/schema字面量，独立断言training=3aaea9764aedd2b6、validation=3537ebe32eeb0226。
schema来自固定原文件的单次有界footer-only读取：头4字节、尾8字节、533365字节footer，共533377字节。
同一拒写删句柄前后身份相同；Arrow仅解析原样footer的内存封套，未解码列块；schema文本SHA为
dea24a3b3e00d59914e683254573eb1fc3f62aae187c054a77f07c6c00c4bb62，行数12404539、字段70。
该小元数据来源不提供raw完整内容seal；内容扫描、全文件hash与生产cache数组消费仍未执行，历史绑定仍false。
golden仅用于离线测试，不参与运行定位fallback，也不根据已知key反推schema。

### 必要测试向量

| 向量 | 必须结果 |
|---|---|
| 窗前58/59/60 true，窗内71 true | context恰58/59/59；少历史延迟首label；完整窗不含第60条前置行 |
| 60条输入+11条未来 vs 60+10 | 前者恰1窗口；后者0；末端j+11<=E，窗后补行仍不允许 |
| 5条False跨batch并恢复True | suspension资格成立；False不进入60条窗口或价格计数 |
| normal/short两候选反转物理code顺序 | 仍取字典序最小；cache缺码或差异不换码 |
| raw逆序/重复、cache重复且同价格 | 明确BLOCKED_INPUT；不同时间值相同仍按唯一时间绑定 |
| null flag/time/code、非午夜或tz时间 | BLOCKED_INPUT；不截日合并 |
| base NaN/0/负数，target NaN/0/负数，inf/溢出 | 前三种base及targetNaN拒绝；有限target0/负数可保留；inf/溢出未覆盖 |
| float64有限而float32溢出、不同全池excess贡献 | index准则不以float32或excessfinite替代；excess可用性固定未覆盖 |
| context58故障、额外窗后行、移label/price一行 | 指定row/window/dependency差异；普通异常不能计DETECTED |
| 任意cache index/offset越界/重叠、缺.ok、多generation | 拒绝；不降级猜版本或重建cache |
| features及future_ret路径装读拒绝桩 | 真实比较仍完成；证明不读F80或excess数组 |
| current无历史seal；strict无seal | current可限定PASS且historical=false；strict BLOCKED |
| Win32 API fake返回共享冲突/身份改变/异常 | 拒绝并精确close；正常共享仅READ，绝不WRITE/DELETE |
| 本地小文件持锁时另进程write/delete/rename | 后续获准测试时验证拒绝；关闭后恢复可写，不碰真实raw |
| raw/cache任一锁失败、路径替换、映射fileID不符 | BLOCKED，无path fallback；所有已持句柄精确关闭 |
| rowgroup预测展开越768MiB或缺footer大小 | 解码前停止；无大set、无全batch Python records |
| footer预测超8GiB、运行重复read越界、32MiB耗尽 | 数据read/写入前停止；预留失败receipt；不重试 |
| fakeclock等于/越过deadline、RSS超限、采样器失败 | 明确失败，held child terminate+wait，无经济/语义FAIL冒充 |
| 缺类、样本无窗口、strictIPO无listing | 覆盖明确，空比较不得PASS；IPO未覆盖不误称真实上市认证 |

## Alternatives considered

- 完全因历史seal缺失阻止真实核查：无法取得当前文件的有用抽样证据；分current/strict并保留false。
- 放宽原synthetic入口接受生产路径：破坏已验16MiB和固定阶段约束；采用同包薄入口和小工具复用。
- 原生产fullreader重放：1.5～3GiB预计超本profile，且不是本批必需；只比历史cache实际输出。
- 以动态states证书替代训练源认证，或用新SHA反证历史：对象/时间不匹配，禁止该推论。

## Consequences

与[合成probe决策](../../implemented/testing/2026-11-14-causal-boundary-probe.md)并存，互不替代。
即使限定PASS，也只覆盖F1两role固定样本的当前内容与指定cache比较；不关闭历史十折选行缺口。
不关闭运行时训练IO、整体源PIT、逐位可重训、正式税费或经济验收。无真实执行记录时不得宣告通过。
