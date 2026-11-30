# 动态政策固定十折研究接口

> 历史参考。动态仓位 K3 研究接口已退役。下文描述当时的源码与操作契约，已完成账户的封存结果绑定 `30f6297ec26270107e9728579730051d6425e574`。

政策机制由[动态仓位 Agent Note](../agent/note/implemented/feature/2026-11-14-dynamic-position-management.md)拥有。
当前源码提供默认关闭的显式研究开关及准备/执行/消费接口。已合main的d90有限工程验收本次实际通过动态93项＋公共22项、默认/双False及Git新H正负例；37文件静态、654选行55项引用同源码信用，均非本次重跑，详见[验收范围与永久证据](../agent/note/implemented/bug-fix/2026-11-15-dynamic-type-boundaries.md#consequences)。原分支94项记录保留原身份，不与本次115项相加。
历史执行H为`30f6297ec26270107e9728579730051d6425e574`：来源认证、十折context/旧A共享身份及独立输入技术验收已完成，K3:F1/F2/F3实际执行、独立消费及金融ARTIFACT审查均通过，经济1 PASS、2 FAIL，详见[当前三格结果与限制](halfyear_four_arm_band10_results_20261114.md#动态k3前缀的当前结果)。三格后已停止新账户、后27未授权；不构成十折、邻域稳定性或经济晋级。

当前d90已获有限工程验收并合main，未获得新的真实账户授权。旧30f审批、plan、prepared及三格receipt保留原字节与H，不迁移到本版本。含税务foundation后的`cnn_adapter/**/*.py`闭包已扩大；若另行授权新执行，必须冻结新H、完整实际源码闭包及独立审批/计划，不能改旧pin来通过旧合同。此要求不授权新准备、大IO或账户。

## 固定研究与身份

`dynamic_position_study.py`生成canonical计划，固定顺序为K3 F1–F10、K2 F1–F10、K4 F1–F10。
K3为primary，K2/K4仅改变确认期，完整研究定义每组分母10，经济失败不得删格或替换primary；技术失败保留attempt，不计新增折。完整设计不等于执行授权：当前仅K3严格前缀F1→F2→F3已完成且暂停，其余27未授权，不能自动续跑。
下一节点需要前一节点独立消费receipt envelope，绑定不可变report、经审consumer manifest和真实consumer/producer owner及manifest。
消费report先落盘，持有Popen的caller在真实exit0后另出owner和receipt，不反写report，不等待下一producer。
只有30个节点均消费、最终实际输入内容核验成功，才可汇总完整技术结果；
旧A内容对照未完成时，`study_complete=false`，不发表政策归因结论。当前十折旧A共享context已有独立receipt，但只有三格账户完成、未作完整30格最终本地内容证明，仍不发布study complete或单规则因果结论。

每次执行H与完整消费代码、core0.1.3源码、政策/含费参考配置及每折prepared SHA绑定。30f实测、原390组合验证、R5normal70和d90有限115项分别属于原运行H；工程PASS不自动认证新的真实账户输入与执行。
非训练入口直接载入本树真实`data/schema.py`，不执行data包训练重导出；该源码进入审批、执行身份与读取锁清单。
训练输入固定seed42、half_year三窗、F80 relative、seq60、H10 excess/open_open、数据截止2026-09-30。
五文件链为NPZ、meta、checkpoint、config及run_identity；声明/哈希链不证明历史runtime IO、源PIT或逐位重训。

## 一次认证与恢复缺stat的输入门

旧prep5144 manifest与registry SHA是内容版本锚。缺认证时stat时，不能把现在stat称为过去的连续性证据。
`dynamic_source_certify.py`提供显式一次性fresh认证及独占本地副本模式，默认只打印规划。
实际认证需另外取得大IO窗口；未授权时不运行`--execute-materialize`。

1. 核对旧manifest→registry和50文件封存链。旧registry无size时，规划明确报告UNKNOWN及显式copy预算，
   不访问远端以补估算；执行模式才进行source metadata/disk预检。
2. 对required源逐文件打开拒写/拒删除的读取句柄，单次stream同时计算actual SHA与写独占staging副本，
   核对旧expected SHA、打开句柄身份、源before/after stat及字节数，再核本地目标SHA。
3. 精确副本记录original→relative_path/actualSHA/bytes及发布stat，不用链接或basename搜索。
   readonly属性与每节点拒写句柄是运行约束，不是OS沙箱。
4. 闭包还包含十折NPZ/meta/config/run_identity、实际states/CA/历史CA/context seal、精确日历及HS300。
   checkpoint仅作为身份链引用时不声称fresh读取；若它实际进入fresh清单则逐项记录。
5. 全部成功才原子发布generation及COMPLETE。SHA不符或stat变化时保留失败目录/诊断；新attempt显式重试，
   不更新旧expected SHA，不循环重试，不隐式重新认证。

仅复制required源。存在会影响数据库读取的旧WAL/journal时，需要先明确必要依赖，不能静默丢弃。
空WAL仅通过显式`inheritance.sqlite_sidecar_resolution={path,sha256}`接受，recipe的inheritance须同值。
schema=`dynamic_sqlite_empty_wal_resolution_v1`，含旧origin/registry SHA、database原路径/expected SHA、
wal原路径/expected empty SHA/size0、action=`VALIDATE_EMPTY_WAL_DURING_DATABASE_COPY`和diagnostic result/owner引用。
DB streamcopy全程持DB/WAL双只读拒写/删除句柄，两端核path/fstat身份及WAL0B/EOF/empty SHA；
源DB不经SQLite连接、不做checkpoint/recovery，不使用immutable绕过。其他present optional WAL/journal维持拒绝。
证书DB witness绑定现场`EMPTY_WAL_VALIDATED_NO_FRAMES`、非provider载荷、resolution及DB来源/目标hash/stat；
继承校验消费该证据，不再访问原WAL。短诊断不能代替复制窗口复验，required集合不变。
`dynamic_sqlite_sidecar.py`必须同时出现在正式审批源码闭包与plan的execution_files；
即使重封required_sources，遗漏该助手的审批清单仍被拒绝，执行文件闭包也不得遗漏。
新H使用新请求/recipe/审批及独占generation/owner/attempt并引用旧请求，不改写旧记录或沿用旧H批准。
`--prepare-recipe`先认证父源并产生受控本地staging，再以真实Popen串行运行十折`dynamic_context_prepare`，最后绑定完整closure原子发布。
source-first通过固定SHA的parent-stage逐角色核对旧inventory原路径/expected SHA、确定的seed目标路径及副本actual SHA/readonly stat。
prepared与context seal必须绑定同一stage；最终训练载荷同时保留旧`original_path`及实际`stream_source_path`，供发布后的原身份核验。
直接`--closure`仍要求训练载荷位于旧inventory原路径，不接受只有内容SHA相同的任意副本。
也可输入已完整封存的十折`dynamic_certification_closure_v1`；空closure不得发布COMPLETE。
新的states/CA或裁剪文件有独立SHA和父来源，不能沿用原文件SHA。

实际账户每格继承认证manifest与COMPLETE/真实owner receipt，检查本地provider精确映射、readonly/stat并持有拒写句柄。
缺文件、改变或映射不符时BLOCKED，不回退远端，不每格重hash5144远端文件。
独立最终消费通过`--verify-certified-content`实际重核本地认证输入内容；该大IO另需资源窗口。

## prepared与消费范围

prepared声明窗必须等于`get_fold_v2_for_protocol(fold, 'half_year')`，不可缩到首末成交日。
主窗市场日、20日趋势前史、前一交易日anchor及3个buffer由可信HS300日历交叉核对。
provider实际起点为首个主窗信号日、history_bars=20、末端为E+3；states覆盖前史及执行窗，历史CA单列。
趋势只消费截至T−1的20个市场日，定价仅fresh T；预热不推进账户或确认计数。
容器SHA可以涵盖窗外行，允许消费范围仍受T/T−1、折窗和2026-09-30截止约束。
认证时间不是历史发布时间，本地副本也不自动成为源PIT数据。

`publish_certified_plan`将精确副本重绑定到新prepared文件，记录父prepared SHA、认证引用和变换类型；
原meta内容不改写，新prepared使用自己的SHA。context生成器通过独立经审manifest固定H、明确`-m`入口、完整必要源码；
每个源码摘要核对应Git H实际blob与工作负载字节关系，真实prepare owner的argv/输出也必须匹配。
共享context复用原builder的anchor起点；20日前史另派生。按明确(code,date)取lazy states，不遍历LRU，code-major加本地scratch排序。
历史CA可包含record_date早于anchor的事件，不反向扩充共享actions；重叠执行日states保留原共享lookup。

## 账户与消费证据

账户函数返回后先导出完整真实`account_snapshots`和`order_results`，再写ResultStore与派生产物。
保存主窗/buffer NAV、raw trades、ledger、完整decision/feedback/intent trace、targets、三scope union、
实际状态/CA输入、resolved历史费用/滑点配置、策略身份、E日与真正末buffer完整资产、股息累计额差分及manifest。
NAV包含净应收与未上市权益，不从ledger摘要补造。函数返回、真实child exit、独立artifact消费及经济PASS/FAIL分列。

主窗研究收益基数为NAV_E/initial−1，研究年化242/(Nmain−1)，与旧A研究报告同口径；
core原指标仍按[initial,*main_NAV]独立重算并另列，其年化242/Nmain，不强等研究annual。HS300仍同窗首末close、242/(Nmain−1)。
buffer另列E日NAV至E+3，年化242/3；原core buffer指标另外保存，不混入主窗判定或替换E终值。

`dynamic_position_consume.py`只消费产物、通用ledger/费用代码和core契约，不导动态策略或调用账户。
核对manifest全载荷、真实Popen owner、provider mapping/输入身份、逐日资产/NAV、订单/FILL、交易多重集、
费用、observer/intent来源和三scope union；消费receipt写在producer封存目录之外。
intent按真实SUBMITTED/order_results及snapshot.active_orders联接；真实raw FILL逐条核episode/order/fill/sequence与经济payload，
ResultStore仍单独核15经济字段多重集，不假定其持久化ID。OrderResult.partial的成交raw仍为filled；拒单raw不伪造缺失ID。
各日真实snapshot与最终ledger post_state桥cash/available/持仓/未上市权益/可核marks，anchor核空资产与初始资金。
core Snapshot无独立locked字段，锁定量按ledger核非负整数且不超过实际snapshot持股；不虚构该字段，不从ledger合成NAV。
owner模板不是退出码证据，实际caller必须用持有的Popen对象写入真实exit、native创建时间、argv、parent和封存SHA。

## 旧A与解释边界

旧A标为`OBSERVED_POLICY_COMPARISON`，F1 H=c5bb8e3、F2–F10 H=7da3880；dynamic H与consumer H独立记录。
对照身份逐项匹配NPZ、raw内容版本、执行日历、主窗states/CA、费用/滑点、估值、税务与HS300曲线。
新增趋势前史和辅助历史CA属于额外政策输入，单列身份。主窗上下文改变时报告具体changed_fields并暂停同口径对照；
缺旧A封存身份时不声称匹配，不将全部差值归于政策。
旧A身份使用`dynamic_observed_A_identity_v1`，其独立消费receipt必须绑定已重算共享身份的摘要、封存证据摘要及旧producer H。
历史上下文重算不补成历史运行时IO追踪。30f已生成十折旧A共享context重算receipt并由v5独立技术验收核对50项精确引用；三格比较为`MATCHED`，但新增趋势/历史CA是额外政策输入，不作单规则归因。真实源PIT、科学oracle独立性、正式税后及干净OOS未关闭。
账面pretax不等于正式税后；历史开发窗不等于新留出样本，局部K邻域不证明全部参数稳定。

## 调用接口

以下参数中的JSON为经过封存的实际输入引用；路径示例不表示这些产物已生成。
Python使用主仓既有`.venv/Scripts/python.exe`，后台任务由持有Popen的launcher经tmux启动并留真实终态。

```powershell
# 只规划，读取已封存metadata，不打开远端source
python -m scripts.research.dynamic_source_certify --inheritance inheritance.json --closure closure.json --byte-budget BYTES
# 父源复制后运行已审真实prepare worker，避免closure与认证相互等待
python -m scripts.research.dynamic_source_certify --inheritance inheritance.json --prepare-recipe recipe.json --byte-budget BYTES --original-raw-root ORIGINAL_RAW_ROOT --generation NEW_LOCAL_GENERATION --execute-materialize
# 另授大IO窗口后的显式一次认证；generation必须不存在，失败staging保留
python -m scripts.research.dynamic_source_certify --inheritance inheritance.json --closure closure.json --byte-budget BYTES --original-raw-root ORIGINAL_RAW_ROOT --generation NEW_LOCAL_GENERATION --execute-materialize
# 实际owner exit0后，使用certification与owner的path/SHA引用发布新prepared/plan
python -m scripts.research.dynamic_position_study --descriptor prototype.json --certified-inheritance certified_inheritance.json --out NEW_PREPARED_DIRECTORY
# 默认PLAN_ONLY，不读取账户行情
python -m scripts.research.dynamic_position_run --plan PLAN --node K3:F1 --generation STUDY_K3_F1_attempt1
# 独立消费；其reviewed H可与producer H不同，不能省略真实owner引用
python -m scripts.research.dynamic_position_consume --root ACCOUNT_ROOT --manifest-sha SHA --owner-ref owner_ref.json --reviewed-consumer-sha CONSUMER_H --out NEW_REPORT --owned
```

账户执行额外使用`--execute --reviewed-code-sha EXECUTION_H`；除首节点外还须`--predecessor`引用前一独立消费receipt。
最后本地内容证明另加`--verify-certified-content`，需要大IO窗口，不在普通metadata规划或每格runtime中隐式触发。
`summarize_receipts(plan, thirty_receipt_refs, final_source_ref)`只接受完整固定30格与最终内容证明，不填补缺格。

prepared context seal使用`dynamic_prepared_context_v1`，包含generator_H/files、实际owner引用、源registry SHA、
states/actions/actions_history/benchmark_curve引用、provider_window、raw_codes、state_dates、ca_history和逐代码raw_prefix。
owner必须由真正持有child的准备launcher写入；context文件与owner/生成源码均进入认证闭包。
30f前置派生输入已实际准备：source认证SHA为`6295a8574cc456331aba18524b988606a498948d30dec228bf36d286776618ba`，原plan文件SHA为`2c30e8fb84f1219144f9bd004c59672aca8acd515bc712ea0f3db337432bed9d`、canonical SHA为`e771298d40ff2e5dbd6821b84369c79b381c7df78bf7079a3b0bda96f9d6a9c9`。这些是30f历史输入与执行身份，不是当前整合源码的可执行plan或授权；不改原expected或换绑H。

`dynamic_context_prepare --approval-candidate H --role context_generator|consumer --out FILE`仅生成UNREVIEWED_CANDIDATE源码表，
经独立CODE审查后固定CODE_REVIEWED manifest的path/SHA；它不等于执行或数据认证通过。
recipe包含inheritance、training_inventory、benchmark、context_generator、status_db_original，以及逐折old_A的root/manifest引用。
五文件实际引用由封存inventory自动展开。`dynamic_position_consume --recompute-old-a ... --owned`独立重算旧共享context并产生真实owner receipt；
它不调用账户、不把旧汇总收益补成curve。`dynamic_position_study --bootstrap CONFIG --out NEW_DIRECTORY`可从实际认证、recipe、
approved consumer与old_A refs自动装配当前冻结代码/core身份和政策身份，发布prepared/30计划；仍不是execution_ready或CODE PASS声明。
