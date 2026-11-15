# Agent Note: 当前真实原始输入与历史训练缓存的独立选行抽样

Status: implemented

## Problem

half_year 审计依赖训练缓存索引，未独立重选真实源行；9e52 探针只运行合成夹具。
历史 raw 缺可信内容绑定，新算 SHA 只能证明当前读取版本，不能倒证历史训练来源。
动态账户 context states 的认证对象不同，不属于训练 warmup、窗口或标签 purge 证据。

## Decision

实现源码固定为 `4b70169566df7389ef11e63efe85b426fe74dfbe`，入口为
[real_selection.py](../../../../../scripts/research/causal_probe/real_selection.py)。
27文件source摘要为 `3df1bf2ae29af133789a83ff2f05851b0d4e319383bbad116fe4c785422f21b3`。
当前F1固定source执行报告 `PASS_CURRENT_SOURCE_SAMPLE_COMPARISON`，独立QG结论为
`INDEPENDENT_CURRENT_SAMPLE_ARTIFACT_ACCEPTANCE PASS`。

永久证据根为 `D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115`：
[保全回执](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/PRESERVATION.json)、
[不可覆盖manifest](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/MANIFEST.json)、
[执行摘要](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/payload/tmp/real_selection_execution_F1_4b_a1/summary_0001.json)。
153个payload共6,738,132字节已逐文件copy/hash校验；32份源码快照覆盖27份runtime绑定与core其余5份文件。
[独立QG原文](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/supplements/qg_acceptance_0001/QG_MESSAGE.md)
及[消息引用](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/supplements/qg_acceptance_0001/REFERENCE.json)
绑定session `ses_e2581bce8ffe8HYkcsznb1e2GJ`、message `msg_1deb41d1e00186wwgZz0c3DPk6`。

| Role | normal / suspension / history-short | 完整匹配行 | 完整匹配窗口 |
|---|---|---:|---:|
| training | 000001.SZ / 000032.SZ / 002957.SZ | 511 | 301 |
| validation | 000001.SZ / 000039.SZ / 002971.SZ | 539 | 329 |

独立QG只读封存产物，重算13,386条保留raw行的身份、59context（history-short为46/51）、60输入、
t+1/t+11价格依赖及负集；两只停牌样本恢复见证为2020-01-22和2020-08-26。
实际cache消费与producer链由已审源码、固定输入身份及退出/比较凭据支持；QG没有重扫全源选码或重解码原cache。
这只接受当前source下六个role样本，不关闭历史训练来源、十折完整选行、训练运行时IO、整体PIT或逐位重训缺口。

仅 F1 training=2019-10-01..2020-03-31、validation=2020-04-01..2020-09-30。
固定 relative、seq60、H10、require_labels=true、cap250；读取完整原训练 config 派生实际 cache key。
样本及 expected 不依赖 cache、生产 selector、预测、收益或核查结果。
只比原始行、时序、open 和窗口/标签价格依赖；不比 excess 数值、类别或 F80 features。
当前工具不执行生产fullreader stage、模型、DataLoader、训练或动态账户context消费。

### 身份与状态

- 默认 current 模式：在同一拒写/拒删除句柄生命周期内，对当前 raw 完整流式 SHA、两遍窄列扫描。
- 记录规范 UNC、句柄 fileID/volume、size、mtime、footer/schema、前后 identity；manifest 只作声明。
- Windows CreateFileW 使用 GENERIC_READ、OPEN_EXISTING、仅 FILE_SHARE_READ；共享冲突即停止。
- 用该句柄建立只读 seek/read adapter，不以原路径另开 Arrow 文件；禁止 mmap 原 raw。
- 句柄同一性、metadata 前后稳定是必要条件，不能证明远端管理员或存储层永不可改。
- 当前 seal 下全声明且非空样本比对通过：PASS_CURRENT_SOURCE_SAMPLE_COMPARISON。
- 历史 claim 固定 historical_training_source_binding=false；不发布历史训练闭环 PASS。
- strict_historical 当前固定返回BLOCKED_HISTORICAL_SOURCE_BINDING；接口不消费外部历史seal。
- 任意JSON/SHA不能提升历史绑定；可信历史seal消费不属于当前接口。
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
每role只维护计数、最多59个前置有效时间、最后False时间、窗内False连段及恢复标记。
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
证据保留固定code的全源记录，跨role共用；oracle按各role的E截断，证据保留行不等于训练输入。
首遍摘要与第二遍候选行统计必须一致。
context 前第60条、窗后首条、窗内最后11条及明确 False 行保存为边界见证。

### 独立 oracle 与实际 cache adapter

纯 oracle 不 import data.*、生产 context_limit/cutoff/timefilter/build_groups/valid_starts 或 cache expected。
select_rows(rows, start_ns, end_ns, context_count=59) 返回有窗内 true 的 code 的最后59条窗前 true 加窗内 true。
enumerate_dependencies(selected, seq_len=60, horizon=10, require_labels=True) 以非 context label 行 j 枚举。
完整输入为 j-59..j，价格依赖为 j+1 和 j+11；不存在即 purge，不从下个 role 借行。
记录有效窗口及 context label、历史不足、尾部价格不足、无效原价的拒绝集合。
端点存在性与窗口有效性分列；两行存在不能直接推出窗口必须保留，见下方标签事实边界。
cap250 必须核实未触发；触发则 BLOCKED_UNSUPPORTED_SAMPLING，不照搬 np.linspace 自证。
纯compare_actual(expected, dependencies, actual)返回全集合差异，不只比幸存交集。
cache adapter 仅标准库+NumPy，不导入 data 包或其helper（父包会带入Torch），不导入Torch。
完整 config/key 定位在同模块的纯JSON/hash构造器完成，单独重建身份、bins与relative规则摘要。
规则常量/分组以冻结源码的可审计literal快照为依据；对源码blob/schema固定，不exec或导入生产文件。
保存完整key payload，以绑定的完整config重建所用身份/版本/排除名单/UNC-stat/schema指纹并核限定配置。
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
每个row group解码前使用目标列uncompressed bytes和行数预测展开内存。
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
源码digest前后核一致；request/config/manifest及cache消费文件在锁内核身份，不重hash大features。
existing cache所有消费对象持拒写删锁并终核fileID/stat；不能把当前锁及稳定stat表述为历史不可变证明。
真实运行只在主会话明确授权的独占窗口启动；F1执行已完成。
[关闭凭据](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/supplements/closure_0001/closure_receipt.json)
记录独占tmux $942的session/pane、全部已记录PID消失及共享锁不存在后，仅定向关闭该dead session。

### 产物与接口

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
真实链路由独立的小模块实现，不导入synthetic的contracts/provenance/owner执行链。
原oracle.day/expected_windows、observe_reader、datasets.build不用于真实模式，避免截日/子池excess/16MiB假设。
原 synthetic 入口、16MiB夹具上限、9项测试和7 child阶段保持原样；真实工具采用同包内薄入口。

### 模块与文档

| 路径 | 职责 |
|---|---|
| scripts/research/causal_probe/real_selection.py | 薄CLI、request验证、单child编排、限定状态/receipt |
| scripts/research/causal_probe/real_source.py | 两遍窄列扫描、预选统计、计量seek/read adapter、current seal |
| scripts/research/causal_probe/row_oracle.py | 纯行结构、独立context/窗口/拒绝集合与比较 |
| scripts/research/causal_probe/real_cache.py | 无data导入的fullcfg/key构造、锁内四数组只读mmap、实际输出解码和唯一行映射 |
| scripts/research/causal_probe/windows_read_lock.py | 最小ctypes Win32锁、句柄身份与清理 |
| scripts/research/causal_probe/real_resources.py | 预算、绝对deadline、1秒采样及held-child停止/wait |
| tests/unit/scripts/test_real_selection_oracle.py | 独立数学/样本规则/唯一映射向量 |
| tests/unit/scripts/test_real_selection_io.py | mini parquet/cache、锁、IO、预算、deadline、receipt故障 |
| docs/agent/note/implemented/testing/2026-11-15-real-selection-audit.md | 当前决策与有限证据边界 |
| docs/agent/note/implemented/testing/2026-11-14-causal-boundary-probe.md | 仅交叉链接，保留合成probe当前状态 |
| docs/README.md | 当前状态与证据导航 |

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
该golden元数据本身不提供raw完整内容seal；真实执行的独立full seal、窄列扫描与cache比较另见永久执行证据。
当前raw SHA为c46a86305e17c0b068a62a11d77ccf7e0d6de69da27e393f30c70c8cc09c007a，历史绑定仍false。
golden仅用于离线测试，不参与运行定位fallback，也不根据已知key反推schema。

### 验证覆盖

core的46项定向测试覆盖独立选行、horizon/缺失价格、严格时间与唯一键、锁内NPY解码、
预算/deadline、原生产key离线golden、导入隔离、真实本地拒写删改名及末尾身份/退出凭据配对。
[定向日志](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/supplements/verification/v3_green_0003.log)
和[原synthetic的9项回归](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/supplements/verification/v3_synthetic_0001.log)
保留真实退出；这些工程测试与独立真实产物验收分别报告。
launcher的[25个fake向量](/D:/code/cnn_evidence/real_selection_F1_current_4b70169_a0001_20261115/supplements/launcher_r2/green_0002.log)
验证清理失败不得返回0、owner实际退出不改写、非空held.failure保留lease、foreign锁不删除和kill后真实wait。
真实执行总时长254.31秒，六个退出观察均为0；计费IO为4,842,166,441字节，worker采样峰值118,349,824字节。

## Alternatives considered

- 完全因历史seal缺失阻止真实核查：无法取得当前文件的有用抽样证据；分current/strict并保留false。
- 放宽原synthetic入口接受生产路径：破坏已验16MiB和固定阶段约束；采用同包薄入口与独立小模块。
- 原生产fullreader重放：1.5～3GiB预计超本profile，且不是本批必需；只比历史cache实际输出。
- 以动态states证书替代训练源认证，或用新SHA反证历史：对象/时间不匹配，禁止该推论。

## Consequences

与[合成probe决策](2026-11-14-causal-boundary-probe.md)并存，互不替代。
当前独立验收只覆盖F1两role固定样本的当前内容与指定cache比较；不能迁移为历史十折选行认证。
历史训练源绑定、训练运行时IO、整体源PIT、逐位可重训仍未获认证；strict IPO和excess标签可用性仍NOT_COVERED。
当前完整SHA不能倒证历史版本，动态账户context states不能替代训练warmup选行，工程与数据证据也不等于经济验收。
