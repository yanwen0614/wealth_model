# Project Memory

## Architecture & Decisions

### 目标、权限与协作
- 截至2026-09-30，真实税后主窗收益≥0且严格超同期HS300；实际持仓∪锁定∪未上市权益∪active买code任意时刻≤10；半年train/val/test滚动≥8/10及参数邻域稳定。整体未达，不择优主窗/buffer替代。模型学选股、建减仓、止盈、退出、现金、不交易；壳只法律/现金/fee/CA/数量/槽位，不藏alpha。
- 工程PASS非经济成功，负收益+正超额不达标。C不计T，同fold多版本非不同FAILfold，3个不同fold技术PASS经济FAIL才futility。2026Jan–Aug烧样本，clean自2026-10-01，无干净半年。
- 已授权自主接续、精准commit/main合并和治理并行，不反复请示。独立WT单writer、冻结版审、每patch≤100行。禁共享stash/reset/切branch/批量恢复/add-A/push/跳hooks；merge显式--no-autostash，不删未知index锁。共享venv只读，禁所有uv/sync/install/lock；main维护记忆。
- 长任务tmux/显式cwd/held actual+root/native。UNKNOWN不补0，foreign进程/锁/Apps/外部job不动；失败成本不退款不迁，新任务新预算，不auto retry。
- 经济和GPU学习优先，CA/容量/治理不前置共同init，不叠泛QG。复杂实现/架构/研究/重要独审指定Sol 6.2；有界机械核查用Luna。已验证Luna能启动并返回LUNA_OK。Astra（`magpie/codex/gpt-6.2-astra`）已启用并可用于研究子代理切换。
- 2026-11-24起，分发研究、复核和报告输出优先使用Sol 6.2。
- 用户明确「过度校验阻塞主实验」方向：不可因静态QG边角发现卡GO不发，bug修复+最小回归即应放行。
- 子代理须以首条执行回复或实际产物确认开工，仅有投递回执时及时接管或更换。

### 联合学习A/B/C（模型自学进场/加减仓/退出）
- **0016**（2026-11-21 phase_wall终止）：八账户全部返回，A组两次optimizer返回。controller 14,397.453s，owned峰值6,305,452,032B未超上限。B更新UNKNOWN，无TRAIN_RESULT或策略。冻结输入有已确认的财务前视。终局证据保留于CONTROL.json/ROOT_EXIT.json/OUTER_EXIT.json。
- **0017**（2026-11-22 phase_wall终止）：八账户全部返回，A组完成更新并保存policy-A.pth，B组在更新过程触及phase_wall。A组更新阶段从进入更新到首次Adam调用约7,250秒（121分钟），整个更新返回约2.1秒，权重保存约0.84秒。更新计时已合入main `2079d1f`（E1 execute_run_spec的phase_callback）；逐臂保存已通过CPU联测（A幸存B保存失败时A仍可恢复）。
- **0017 A/C全候选F3测试完成**（2021-10-08至2022-03-31）：完整候选池4,201–4,428只/日，累计4,431只。A −15.04%，C −25.98%，HS300 −14.35%。A领先C 10.95pp，跑输HS300 0.69pp。A：54开仓/29加仓/25减仓/53清仓，持仓峰值1只/占用峰值3。C：峰值持仓/占用均为10。已扣交易费用和滑点，股息税前，输入有已确认财务前视。未达经济目标。
- **七股price-only开发实验已收口**：三臂（A联合、B冻encoder、C零更新）在训练/验证/测试均落后C。费用和股息缩小差距，差额来自成交及持仓价格损益。结论：学习改变行为但未改善样本外收益。保留C及配对暴露/价格损益口径。

### CUDA合入与GPU验证（四项优化已合入main 71a0353）
- 四项优化合入 **71a0353**（0016冻结代码基线）；main已合期末评分修复 **5df0df7**，税后验证入口merge为8b4e320。
- **融合回放（`5b67704`）**：更新时同一决策的无梯度校验与梯度回放共享一次encoder输出。CPU 14项PASS；CUDA生产宽度N3946：基线/融合均native 0，stamp/更新/模型/Adam逐项一致。每臂encode_reference 16→8。
- **Actor gather（`c02cb73`）**：each nonempty token gather candidate rows once via `index_select`。CPU backward 13.5→4.05s；CUDA backward 14.43→11.21s。
- **收集减量+流式回执**（d82aab7、d29e351）：`retain_decision_inputs=False`保留sealed learning episode。峰值Py分配25.55MB→1.87MB。62 focused CPU PASS。
- **组合CPU 88项PASS**；短轨迹CUDA A/B（N3946×4slots/arm）四次Adam均返回，controller 608.139s。
- 0015与0016封包已接入控制器报告修正：保留原stop_reason，postexit/error_message/cleanup_kill记独立字段。

### B encoder缓存可行性
- B臂encoder冻结（`requires_grad=False`，eval模式，无优化器组），四账户可安全共享encoded latents，用窄batch范围cache。必须按`(encoder identity, source identity, window_digest)`为key。A臂必须保持per-record encode以保证VJP顺序一致性。

### 已接受共同接口、数据与初始化
- 正式`Z:/dev/train_data_t1_v2/...990e3d03e1f9.parquet`；F80=52raw+g9mask+16cs+11mkt，relative无fit/close[t-1]，T60/H10/52classes。
- F3=v2 train2020Oct..2021Mar/val2021Apr..Sep/test2021Oct..2022Mar。

### 财务因子PIT与可得性审计
- **000004.SZ反例**：净利率/ROE/ROA在2020-10-09/2021-01-04提前切换，精确吻合2020-10-30/2021-04-28披露的报表。两条见证行进入0016 A0的60/57个窗口；共同初始化有标签窗口60/47个，12 epoch共消费1,284次。VAL0001首两日输入含2021-01-04 warmup行。`tmp/F3_PIT_000004_PUBLIC_DISCLOSURE.json`
- **修复实施**：`b0a7c2d94dd0`已合入quant/main `1969625`（缺日期窄修+排除未知/非法公告日）。定向48项与独审通过。原生产数据未重建。
- **认证历史回放**：14码（51/77条异常）：训练期1,646、验证期1,730证券日上新版13列全部NaN。7码因归档利润表为空跳过。
- **F60父代核验**：53组12,404,539行，5,215码与冻结清单一致，键严格升序/唯一/非空，实际2013-01-04至2026-09-30。七只空利润表证券18,437行239,681单元格全部Arrow null，无旧有限值残留。
- **F60重建CLI+writer端到端通过**：两码6行微型联测，57继承列读回。零利润表分支（需维护方确认）已通过。正式交付缺同批五表及未复权close投影（5,215码/截至2026-09-30）。本地副本接入工具已补（内容SHA校验+footer+行组核验后生成本地键回执）。`tmp/F60_F3_MAINTAINER_HANDOFF.md`
- **后复权前缀小样**：历史因子不变时追加未来除权点不改写既有价格前缀。历史因子回写或价格/技术列混用版本时输入变化。生产父代是否发生此类变化仍缺同证券事件前后的两份因子快照。

### 原库异常表及历史价格规则
- `history_status`是逐日异常来源。标准率0.1/0.2/0.05 producer置NULL，非标准值保原样。
- `是否暂停上市`人工字段：存量NULL语义等同0；手动修复仅改event_resolver_v2.py的manual NULL→0。
- SH-ST/*ST历史法源已闭：五月42号§7一般ST5%；六月12日46号A前收`<=0.1`元为±0.01元；十二月31日103号§7同条件并废42/46。SH-ST修复已通过600084.SH真实报价回归。GEM-ST仍UNKNOWN。

### 经济、协议、资源
- expanding6/10、half_year6/10、归零5/10未达；0017 A全候选F3 −15.04%/超额−0.69pp经济FAIL。
- 固定F3 A联合encoder+actor、B同init冻encoder、C零更新，seed42/NAV1m/chunk128；train A4+B4，各臂一次update call/最多4actualsteps。
- 原12资源：whole14400s/firstA01800s、owned~6.5GB、actual~6.4GB、output~536MB。

### 已退休实验（代码已从main删除，结论归档）
- **D0旧分批扫参**：旧`staged_policy_sweep`+`BatchedOrderStrategy`已删，旧D0八折16+3网格结果不可与v2/half_year混用。`batched_v2.BatchedOrdersStrategy`是独立实现，仍被半年退化门使用。`docs/agent/note`中旧实现已标为历史/已退役。`823011d`。
- **波动率目标扫参**：`vol_target_sweep.py`已删。F1 0/48为正，24/24纯信号为负。报告`vol_target_20261104.md`。
- **固定NAV建仓预算**：`entry_budget_run.py`已删。联合通过5/8（同基线），收益非负由6/8降至5/8，命中预注册停止条件。报告`entry_budget_fixed_nav_20261108.md`。
- **面值过滤**：`par_value_filter.py`+`parvalue_v2.py`+`parvalue_continuous.py`+`parvalue_summary.py`+`build_close_cache.py`+专用测试共6文件已删。四组八折联合通过均为5/8，promoted=None。通用`buy_eligible_lookup`仍服务ST过滤与E组。报告`par_value_filter_20261108.md`。
- **D0 grid_stability**：`grid_stability.py`已删。18点最高6/8，零点7/8。报告`grid_stability_20261108.md`。
- **Beta标签口径**：`absolute`/`excess`诊断判定H1不成立（F8恶化43.12pp）。无tracked脚本可删。报告`beta_labelmode_diag_results_20261111.md`。
- **CUDA七文件历史补丁**：旧合成pilot的CUDA适配无需恢复至生产。合入实现已覆盖collector设备传递、CPU留驻、身份和验证边界。旧补丁仅作历史参考。
- **LGDW/double-weak/F8b**：均在未合并分支，无代码合入main。LGDW单F3税前−10.58%停止。double-weak C 1/3、T 2/3 PASS，仅F3/a0002经济失败−10.67%。F8b归零重算后5/10，已由main半年十折报告覆盖。

## 正式train attempts（经济仍6/10）
- 0001–0012：Torch linecache/grid/SourceReader/tax_ca_runner/Arrow/quantity resolver/CUDA装配/16/48回调/pretax preA0失败/market_state UNKNOWN等渐进失败。
- **0013**：600084.SH limit_state=UNKNOWN。worker 775.703s，无完整A0 RETURN。
- **0014**：首完整pretax CUDA train8。A4收集4/4。终局FAIL：controller finally覆盖为`postexit_resource_limit`，owned超上限23,445,504B。
- **0015**：controller 11,653.078s，`owned_commit_bound`。A4四账户返回。无A arm_returned/B进入/TRAIN_RESULT。
- **0016**（2026-11-21 phase_wall终止）：八账户全部返回，A组两次optimizer返回。controller 14,397.453s，owned峰值6,305,452,032B未超上限。B更新UNKNOWN，无TRAIN_RESULT或策略。冻结输入有已确认财务前视。
- **0017**（2026-11-22 phase_wall终止）：八账户全部返回，A组完成更新（两次optimizer返回）并保存policy-A.pth。B组更新过程超时。更新计时和逐臂保存已合入。A/C全候选F3测试：A −15.04%/C −25.98%/HS300 −14.35%。

### F3验证准备
- **真实税后验证入口**已合main `8b4e320`；13项针对性测试PASS。校验策略SHA、HS300日历、12独立税务时钟。未运行验证账户。
- **验证期行情与逐日状态**采集完成：4,330代码，617,879 code-date keys。23,191原始事件行、2,274未确定字段、388待核除权参考因子候选。
- **股息采集**：34批3,088行，3,010参考键匹配。71只301*.SZ创业板身份已核实。689009.SH CDR ±20%规则已核实。
- **规则包**：MappingQuantityRuleResolver 4,326条 + RuleBook 6,747条价格记录。
- **Past_only_v1截面成员规则**合入`871c77a`：`--context-membership past_only_v1 --no_cache`修复旧规则下早期窗口依赖后期证券问题。合成Parquet回归确认新旧规则差异。七股F71 VAL0001四个窗口核验通过：past_only_v1下逐位一致，旧规则每窗21列变化。主会话63项/独审45项通过。
- **F71无财报控制臂**合入`e8f3f1a`：`--no-financial-features`删5个raw+4个对应cs rank。172项通过/2跳过。
- **原始报价抽样**已确认：生产股票最晚到10月23日，沪深300最晚到10月19日（2026-11-25核查）。

#### 现金声明与配股排除
- **税后现金声明**：离线核验至**现金0004**共**2,621条唯一声明**。验证窗口守卫拒绝10/8操作，期末正数登记权益触发`terminal_pre_ex_cash_unreconciled`。
- **配股排除至0032**：与现金0004组合，通过巨潮公开公告核实，剩余**28组37条无登记日守卫**。已排除事项包括重置前已终止、批复到期失效、方案晚于验证后继日。守卫可在空仓首日BEFORE_OPEN_ORDERS阻断执行。CA与数量完整性仍UNKNOWN。

#### 验证仍阻断
- 配股无登记日守卫在空仓时也可停止；CA及CA数量覆盖未知独立阻断税额评分。28组37条首日守卫及CA/股份数量覆盖待核，14缺因子和38股息息源未决仍UNKNOWN。验证/测试账户均未运行。

### 滚动验证与参数稳定性
- 半年十折完整日历验证：10折覆盖2020-10-01至2025-09-30。**账面6/10**（F1/F2/F4/F5/F8/F9 PASS），**退市持仓归零后5/10**。参数邻域七点：同号8/10，留一折平均Spearman −0.066005 FAIL。`docs/research/walkforward_v2_halfyear_results_20261112.md`
- **F3/F7同日买入归因**：封存fixed-A独立复算。F3实际买入−0.6874pp vs同日等权Top10。F7−1.2208pp。F3全部信号日Top10均值−0.6497pp（选股缺乏优势）；F7买入日Top10为正(+0.4617pp)，经旧账户占用和槽位筛选后转负。
- **验证到测试交接草案**`tmp/F3_VALIDATION_TO_TEST_HANDOFF_DRAFT.md`。

### 文档治理
- 2026-11-20 audit已闭合（mandatory 0）。不构成主线GO门。
- 2026-11-24 研究工作树整合：29非main工作树交付物归集至主仓`tmp/worktree_research_20261124/`，7,518文件/8.88 GiB，含SHA-256清单。索引已提交`docs/research/20261124_worktree_research.md`，原工作树保留。

### 2026-11-24 Sol 6.2 + Astra 批量研究（无新数据源）
- **退出风险**：模型前十名确更常选中随后无法卖出的股票，但已有ST/退市警示已解释大部分差异（匹配警示后55 vs 46次，独立事件17 vs 18）。暂缓专用退出风险模型。
- **同伴补涨**：沪深主板1,571个信号日，次日开盘买入持有一天毛收益+0.114%，扣费滑点后−0.127%。十股账户全期累计−72.04%。无需投入。
- **多模型组别共识**：16份预测/14对种子覆盖4段日历。仅4/14对组别重合度高于随机对照。v2 F10三对种子在40/80组两种分法下均低于随机。不支撑两阶段选股。
- **指数跟踪后的主动换股**：后7个半年仅通过1/7，主动换股比持有平均少0.26pp。不支撑。
- **排名动量**（近期排名上升者）：十折5正5负，无一致方向。
- **低风险中期强势**：通过3/10折。
- **持续分红**：主十折5/10，早九折3/9，部分下跌窗口有保护作用但不足以独立晋级。
- **股东户数下降**：优势集中在个别窗口，年代切换后弱化。
- **单槽动量**：前7窗平均多赚1.76pp，后2半年输给固定仓。
- **指数调入效应**：沪深300+中证500新调入股，延迟至第4/6交易日开盘买入持有20日，落后留任股−2.44/−2.05pp。中证1000方向相同。但十股账户174次换入仅3次自然遇到调入股，全期收益变化−1.89/+0.20pp。可供模型参考，不宜写成禁买规则。
- **全市场微盘对照**：预设主种子42仅6/10折同时满足收益非负+跑赢HS300。100种子中15个达8/10。同档随机抽股亦有16个达8/10。65个调仓月有历史缺价缺股本问题。

### 微盘池内选股完备性检验（2026-11-24）
- **微盘定义**：沪深主板合格股票（上市满两年，非ST/停牌，收盘价≥2元，近20日中位数成交额≥1000万元）按总市值排序，取1%–5%分位（约100只/月）。每月末重新排名。
- **五日反转单独检验**：同板块/成交额/波动匹配条件下，微盘池反转比随机多赚：主十折+2.56pp（8/10），早九折+1.60pp（3/9），最近两折−9.71pp（0/2）。95%区间包含零。跨时期稳定性不足，不能把完整模型收益归因于反转。
- **特征删除实验**：保留其余四个量价特征但删除反转列重新训练，模型在早九折/主十折/最近两折收益均未下降（分别多0.71/0.51/1.16pp）。原来"反转是主要收益来源"的说法不成立。
- **换起点与成本压力**：半年起点从4/10月改为1/7月后，微盘反转主十折从9/10降至7/10；加一交易日延迟+单边0.5%滑点后降至6/10（与现金相同）。
- **给原CNN加一列市值百分位**没有改善。原CNN全市场微调后两组前十名平均9.62/10相同，微盘入选均为6/500，收益低0.76pp。原CNN学全市场排名，微盘模型学池内相对名次，两者任务不同。

### 同架构CNN去财报Astra实测
- **同架构CNNTransformer去财报对比**：训练24个紧凑CNN（非原生产256维）。主十折无财报版平均落后风格匹配账户1.88pp，有财报版落后1.80pp，差距仅0.08pp。紧凑架构未复现原生产CNN的稳定选股优势，原CNN的财报贡献仍未测定。

### 指数调入效应的实际账户覆盖
- 原策略684笔历史买入仅1笔命中指数调入事件。替换后十折平均收益提高0.014pp，通过折数不变。月度组合替换后收益略降。收益影响太小，不值得加入买入规则。

### 经营质量大中盘策略（2026-11-24/25探索）
- **质量+锁盈再入**：持有十只经营质量改善（利润率+经营现金流/资产比同时改善）大中盘股票，盈利达3pp后锁盈，指数回撤至接近锁盈收益时须连续三日确认再分批买回。
- 单边滑点0.10%下主十折平均半年+10.31%，**8/10**达标；0.25%/0.50%滑点均维持8/10。但早十折3/10，后续两折0/2。131个重叠半年通过58/131（现金61/131）。
- **脆弱点**：单边滑点0.05%→0.10%即改变F6再入日期，收益从+2.76%变−13.35%使主窗降为7/10。连续确认+分批买回修复此敏感性。
- **从未触发锁盈**：42个重叠半年从未达到锁盈条件、全部失败。其中23个现金即可通过；固定事前入场规则在其余19个中只抓到1个。
- **季报预警**：12次真实持仓命中预警并成功卖出，但未救回任何一折（全在已失败的窗口中）。
- **微盘+质量混合**：8只质量+2只微盘量价于同一十槽账户，收益从纯质量+11.08%提至+14.21%，但通过数仍是6/10。

### 持仓分散（相关性筛选，2026-11-24探索）
- 在微盘池内跳过与已选股票过去60日收益相关系数>0.65的候选：四因子模型主十折平均半年从19.41%升至20.67%，达标数7/10未变。
- 去掉改善最大的F5后其余九折平均-0.05pp。换成同排名范围随机替换对照后优势缩至+0.60pp。不足以认定稳定有效。

[2026-11-23 00:53] 0017恢复包（~16MB, 4文件）已验证A/C严格CUDA恢复身份匹配。B更新超时，完整训练交付仍缺失。
[2026-11-23 00:53] 多项失败实验代码从main `823011d`删除：旧D0分批扫参+旧分批策略、波动率目标扫参、固定NAV建仓预算、面值过滤全家桶（6文件）、D0 grid_stability。已验证失败依据已归档。
[2026-11-23 00:53] 所有worktree收敛至仅main（CNN/quant/backtest-core各仓）。旧源冻结目录清理，重绑材料（数量候选4056条+逐码价格规则+SH-ST规则）保留于`tmp/consolidated_20261122`。
[2026-11-23 00:53] 核清分批策略实现身份：旧`BatchedOrderStrategy`（D0 16+3网格）与`batched_v2.BatchedOrdersStrategy`（half_year gate1用）是不同的类和缺省值，退化证据不可互用。
[2026-11-24 23:09] 微盘池内量价选股模型主十折8/10但跨期不稳。给原CNN加市值百分位列未改善选股。同架构CNN去财报差距0.08pp。指数调入实际账户影响可忽略。`tmp/sol_research_20261124.md`
[2026-11-24 23:39] 29研究工作树整合完成至`tmp/worktree_research_20261124/`（7,518文件/8.88 GiB），含SHA-256清单，已提交docs索引`f7e349f`。
[2026-11-25 07:46] 微盘完备性检验：五日反转跨期不稳，删除反转后模型收益未降；换起点/加成本后反转优势降至同现金。给原CNN加市值排名微盘入选6/500未变。质量大中盘锁盈再入策略主十折8/10但跨年代未达8/10；42窗从未触发锁盈全部失败。季报预警12次命中未救回任何一折。持仓分散相关性筛选微幅改善但F5单折驱动。
[2026-12-26 11:50] 回测提速 `perf/backtest-speed`（`a01202e`）已合入 main `60c7b7b`（`bt_warm` `23.84s→0.391–0.399s` ~60×，F1/F7 逐位一致）。`Z:/prd/train_data/v14_panel_latest` 财报列在 `2024-01..2026-09` ~95.7% NaN、`2026-11` 突增至 95.3%；已从 `quant_data_prd.db` 提取 `报表类型==1` 合并累计 YTD 事件（`190,095` 条，`5,190` 股，严格 `trade_date > known_date`）重建 5,215 股 170 维因果面板。新候选 `B4060_p10`（40% `E3_pit_exp` + 60% `E6_pit_hy` 3-seed GPU XGBoost + `cs_log_amt_20d>=0.10` & `raw_price>=2.0`）在 20% 现金股息预扣压力、`stale=0` 下：`p10_t1000_main` `8/10`（`pos_exc=9/10`，med ann `+35.92%`，med exc `+26.43pp`，MDD `11.09%`，`F11 +9.63%`，`F12 +1.37%` [`adjusted_fallback`]，`F13_POST +1.75%`，`OOD_1M +9.14%`，`C3` 10/10 `union>10=0`）；`p10_t1200` `8/10`（`pos_exc=10/10`，`F13_POST +2.37%`，`OOD_1M +4.37%`）；`p08_t1000` `9/10`（`F13_POST -0.18%`，`OOD_1M +9.14%`）。正式门禁未解：`#8=undefined`（F9/F10 零方差）、`st_verification="unverifiable"`、完整持股期差别化股息税账本待补。脚本 `scripts/research/walkforward_b4060_pit.py`；报告 `docs/research/walkforward_b4060_pit_5215_20261226.md`。
[2026-12-26 19:10] 文档与分支收口：`perf-backtest-speed` 已删；18 个 2026-11 独立脚本 `git mv` 入 `scripts/research/archive_202611_xgb_blend/`（`5a9b7b7`）；活文档去重并确立双轨（`0a19bdb`、`999e5b3`）。`exp/cash-policy`（`2ff7cbf`，`5dd9540`）与 `exp/b4060-hparam`（`3879f1f`，`d9f6f7b`）已合并并删 worktree，紧凑摘要备份于 `logs/research_cache_20261226/`。要点：`hparam` 超额宽高原但 3 种子偏右上尾（`seeds_alt -24.3pp`、`E6` 早停中位 10 棵、`mcw=150` 最均衡）；`cash-policy`（3,290 次回测）`Tier 2E` `style_idx × vol/dd` `XGB5` 13/13 折正 IC、五分位 `+5.08%→-0.77%`。
[2026-12-26 22:00] `B4060_robust` 稳健升级完成（`scripts/research/walkforward_b4060_robust.py`，`docs/research/b4060_robust_upgrade_20261226.md`，14 折训练 `83.8m`、全回测 `2,837.9s`、C3 账本 10/10 `validity: ok` `union>10=0`）。核心证明：① 消除 `exp` 和 `hy` 的噪声早停（`exp_fix100+hy_fix60`, 10 种子交替 `depth=5/6`, `mcw=150`, `reg_lambda=30`）将预测唯一率提至 `99%`、3 种子年化极差由 `24.3pp → 9.2pp`（`-62%`，而保留 `exp` 早停的 `es_f60` 极差仍 `24.9pp`），5 种子对半双双 `8/10`，窄 `#9` 极差 `5.58pp`；`r_f100_hy_f60_w40_t1000` `8/10` (`+30.3%`, `+33.1pp`, `F11 +15.8%`, `F12 +4.7%`, `OOD +13.7%`)，`w50` `8/10` (`F12 +6.6%`, `OOD +13.0%`)。② 诚实确认旧 3 种子 `F13_POST +1.75%` 偏幸运，全部 10 种子稳健模型在 `F13_POST` 均 `-10%~-18%`。③ `Tier 2E` 平滑软控仓 `soft_style_ramp_q20_q90_f50`（基于 `es_f60`）将 `t1000/t1200` 双推 `8/10`、`MDD` `12.4%→8.7%` / `13.1%→9.6%`。门禁未解：`#8`、ST、完整税务、`F12 adjusted_fallback`。
[2026-12-27 00:08] `f100_f60` 控仓底线阶梯（`eval_robust_soft_floor.py`，840 次回测 `1,566.1s`）：`style_q20_q90` 最低 `50%→30%→20%→0%` 在 `w40_t1000` 均 `9/10`、`MDD` `8.0%→6.9%→5.9%→5.3%`、`F13` `-10.0%→-6.4%`、`OOD +13.8%`；`style_q60_q90_f00`（允许全空仓，均仓 68%）四格均值并列最高 `7.75/10`（`w40_t1000 8/10 +42.3%`、`w40_t1200 8/10 +33.1%`、`w50_t1200 9/10 10/10pe`）。已训练全量 25 模型打包（`train_final_b4060_robust.py` → `logs/final_model_b4060_robust_20261226/`，`26` 文件 `6.18 MB`，`2015-07-01..2026-12-03` `guard=11`）：`exp_fix100` 10 `.ubj` + `hy_fix60` 10 `.ubj` + `cash_rank_style_xgb5` 5 `.ubj` + `manifest.json`（含 SHA-256 及 `q20..q90`）；`2026-12-18` 重载自检 `n_stocks=5177, n_elig=4557, pred_cash_rank=0.4774 < q60(0.5241) → exp=1.0`。
[2026-12-27 19:55] `exp/cash-deep-gpu` (`84aa720`→`ba085f3`) 与 `exp/cash-joint-rank` (`6b90265`→`abb97fb`) 已合入 `main` 并清理工作树/分支（紧凑产物保存于 `logs/research_cache_20261227/` `64.56 MB`）。`Z:\prd\quant_data_prd.db` 于 `14:20` 损坏后修复并 `VACUUM`（`delete` 模式，`history_status=715,130`、`dividend=121,677`；`F13_POST`/`OOD_1M` 对 `.bak` `0/163` 变更）。核心结论：① 加深 GPU 树/深度网络未胜 `d=2` 离线预测，但 **`xgb_d2_def_es`（早停 + 净化 5 折 OOF 分位）** 将 12 格均值 `F13_POST −10.5%→−1.4%`、`F7 +1.3%→+9.1%`、年化 `+25.7%→+29.7%`；② 联合 `[CASH]` 单模型未胜解耦控仓，但 **`C_attn_lam050`** 呈 1,505 日完美三档单调（`−0.058%/+0.653%/+2.428%`）；③ 双雷达无前视融合（`eval_dual_radar_fusion.py`, `1b07d91`, `112/112` 对齐 `max_diff=0.0`）：简单 50/50 冲淡信号，**`cautious_min=min(exp_r1,exp_r2)`** 拿 `12` 格均 `7.58`、`F2..F10` `7.17/9` 第 1、`MDD 6.9%`（`q20→0%` `3.7%`、`F7` 峰值回撤 `43.3%→21.0%`、`F13 +11.0%`、`w40_t1000` 最惨 `-0.14%`）。已封包更新最新主基线 **`B4060_robust_v2`**（`train_final_b4060_robust_v2.py` → `logs/final_model_b4060_robust_v2_20261227/`，`30` 文件 `6.86 MB`，`29` 项 SHA-256 校验通过）：20 选股树复用 v1 + 5 `cash_rank_r1_def_es` + 3 `cash_radar_c_attn` + `norm_stats.npz`；`2026-12-18` 自检 `r1=0.48648, r2_c_z=-4.31254 → q20→0% exp=0.9684 / q60→0% exp=1.0`。总表 `docs/research/b4060_robust_v2_baseline_20261227.md`。未解门禁不变（`#8`/ST/税务/`F12 adj`/无 `2026-12-18` 后新数据/`c_attn` 历史分位源自测试折）。
[2026-12-27 22:10] 主基线封包已从 `logs/final_model_b4060_robust_v2_20261227/` 迁至独立受控目录 `artifacts/baseline/b4060_robust_v2/`（`5a971e5`，`29` 项 SHA-256 全验，`.gitignore` 恢复仅保留 `logs/KEEP/baseline/`）。
