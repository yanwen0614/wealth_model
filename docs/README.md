# docs/ 文档索引与阅读顺序

**本文件是文档导航的唯一入口。** 找东西先看这里，不要凭印象在目录里翻。

**本版本包含因果边界probe、真实选行工具、股息税务foundation、归档reader及默认关闭的动态研究开关。** 已合main的 `d90cf0d` 获有限工程验收：本次实际动态93项、公共22项均0F/0E/0S，默认开关与显式双False一致，真实core及旧blob parity、Git新H正负例通过，见[永久验收回执](/D:/code/cnn_evidence/clean_d90cf0d_115_attempt0001_20261115/PRESERVATION.json)。37文件type 0E/0W、compile与ruff为同raw静态信用；654选行55项为同源码组件信用，均未在本次重跑。工程验收不产生新账户授权。

normal70保留[R5原范围结果](/D:/code/cnn_evidence/integration_98d6a64_qa_r5_attempt0001_20261115/FINAL_SUMMARY.json)：因果9＋税务31＋archive30，70项0F/0E/0S；它与d90的115项属于不同运行身份，不拼成当前全仓测试计数。工程验收不涵盖生产税务接入或策略经济晋级。

股息税务账本[foundation源码](../backtest/cnn_adapter/tax_ledger/README.md)保留原验收证据身份。当前 core0.2.3、Calendar 及 CA 工程链提供来源绑定的 V1 纯现金、显式免税资本转增，以及默认关闭的 [TEST_ONLY mixed V2 现金/收入分离](agent/note/implemented/feature/2026-11-19-mixed-ca-income-allocation.md)。真实 mixed 的收入分配规则与配股不在已认证支持域。真实来源、完整 PIT 及实际税后全窗尚未验收，见 [NEXT](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划)；formal_actual=false。

有界股息来源读取采用 [validity CTE 物化](agent/note/implemented/bug-fix/2026-11-20-dividend-validity-materialization.md)，固定来源域已完成读取及原引用核对；未决事件、其他 CA 域、税务能力和策略验收仍分开保留。

## 根级文档

cached 现金来源接口见[cached dividend source view](agent/note/implemented/feature/2026-11-20-cached-dividend-source-view.md)：保留原身份/NULL，独立 raw 明示 T=0 才进入窄 cash 域；consumer rowSHA 不作 exporter 或完整性证明。

[原生 dividend 与 fresh-reset 接口](agent/note/implemented/feature/2026-11-20-native-dividend-fresh-reset.md)限定七方法合成验证通过，未获得正式账户/经济验收信用。

F3 的有界训练采用显式 pretax 口径，保留真实公司行动与交易费用，个人股息所得税未计算；执行口径见[pretax 训练决策](agent/note/implemented/process/2026-11-20-f3-pretax-training-priority.md)，活动 attempt 以其独立 GO、消费与终局回执为准。该口径不构成真实税后目标验收。

F3 [税后验证入口](../scripts/research/portfolio_f3_validation.py)读取训练交付的 A/B/C 完整策略，在同一半年市场、日历及沪深300基准上评估 12 个独立账户。验证仅评估固定策略。期末正数现金股息权益未与实际应收对账，或税额无法核定时，对应账户不发布收益和超额分数。真实验证和测试尚未执行。

F3 私有执行包的普通限价状态使用[具来源的历史板别与日期规则绑定](agent/note/implemented/process/2026-11-20-f3-dated-price-rule-binding.md)；域外或未证的特殊状态保持 UNKNOWN，不通过删除股票或放宽执行守卫处理。

| 文件 | 作用 | 维护状态 |
|---|---|---|
| `AGENTS.md` | 给 AI 代理的项目约定（命令、架构、数据契约、坑） | 活文档，改动前先读 |
| `README.md` | 项目对外介绍 | 活文档 |
| `README_TRAINING_CHAIN.md` | 历史训练链路交付快照，含旧数据/参数与冒烟记录 | 历史参照；当前契约见根README及AGENTS |
| `docs/AGENTS.md` | 归一化决策留档约定 | 稳定 |

## `docs/research/` — 研究结论

新的模型能力方向见[学习股票选择与完整仓位动作提案](agent/note/proposed/feature/2026-11-16-learned-position-actions.md)：完整半年学习尚未实现，评分加人工仓位配置不构成端到端；LGDW F3账面总收益−10.5775%、经济FAIL，结果为pretax=true/formal_actual=false，该配置已停止。当前能力与验收边界见[NEXT](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划)：LEARN、collector与显式`past_only_v1`均已合main并获各自限定工程验证；监督默认legacy context路径的因果风险仍保留。真实共同初始化0015已接收，包含12个完整epoch及选轮checkpoint/config；真实学习E1（F3开发窗）已完成A4账户收集，尚无已发布的更新完成或经济评分，半年学习与经济目标未达。合成GPU容量PASS不改变滚动6/10或产生真实税后/PIT信用。

真实训练选行工具及其F1当前固定样本核查已获有限独立产物验收；源码、永久证据与范围见[选行决策与证据](agent/note/implemented/testing/2026-11-15-real-selection-audit.md)。training 511行/301窗口、validation 539行/329窗口均匹配；历史训练源绑定、十折完整选行、整体PIT与逐位重训仍未获认证。

band10四臂的单折泛化、固定十折计划及只读40格汇总见[逐折执行决策](agent/note/implemented/feature/2026-11-14-four-arm-folds.md)。

固定政策的[当前结果索引](research/halfyear_four_arm_band10_results_20261114.md)分别列producer、逐折独审、29d金融归档消费及390组合验证。真实F1/full40金融proof已完成，独立FINANCIAL_ARTIFACT_REVIEW PASS；经济通过A/B各6/10、C/D各5/10，均未达8/10。产物审查未独立重算40账户，归档完整性不等于策略收益达标；正式税后、PIT、40格归零/稳定性、carry及场景边界仍保留。

当前源码提供[动态仓位政策](agent/note/implemented/feature/2026-11-14-dynamic-position-management.md)的显式研究开关，默认关闭；[固定十折研究接口](research/dynamic_position_study.md)提供canonical30、来源认证、prepared与独立消费契约。历史审批、输入验收及K3:F1/F2/F3执行/消费仍绑定30f，金融ARTIFACT审查均通过，经济1 PASS、2 FAIL，见[三格结果](research/halfyear_four_arm_band10_results_20261114.md#动态k3前缀的当前结果)。首轮到F3已暂停、全部新账户停止、后27未授权；已合main的d90有限工程验收不改变经济结论，不继承30f账户审批。固定40及PIT/正式税/稳定性边界不变。

双弱退出消融位于独立树 `feat/dynamic-exit-ablation` / `f426e2952bc494cb5701fc3619772236958c9e16`，未合main；[永久工程结果](/D:/code/cnn_evidence/dynamic_exit_ablation_commit_109_20261115_0001/ENGINEERING_RESULT.json)的109项实际0F/0E/0S获[原QG独验PASS](/D:/code/cnn_evidence/dynamic_exit_ablation_commit_109_20261115_0001/supplements/qg_engineering_acceptance_20261115_0001.json)，生产consumer code-only审批已为CODE_REVIEWED（非账户），正式20项plan已发布并获独立metadata产物验收PASS、20节点全NOT_EXECUTED、尚无C/T账户运行。account launcher r2已获TD独立CODE及11项actual-entry fake验收PASS；当前待实际输入验收、最终请求绑定与C前三复现，T前三未授权，不能作为新的真实账户或经济结果。

half_year 多 seed 准备协议见 [Agent Note](agent/note/proposed/process/2026-11-13-halfyear-seed-study.md)：
固定三 seed 与十折，计划与集成工具可用，研究任务未执行，多父账户消费门尚未完成。

过程性审计与计划文档已于 2026-10-31 精简删除，结论并入本节所列文件。

### 最新结果与总稿

| 文件 | 内容 |
|---|---|
| `FINAL_STATUS_20261108.md` | **当前项目状态的单一入口**：验收目标逐条对照、§5 十条判据当前值、已尝试且未晋级的策略变体清单、关键诊断数据事实、未修复缺陷、研究局限与产物索引；不重跑实验、不复述历史过程 |
| `walkforward_v2_results_20261110.md` | **v2 十折完整日历回测结果（backtest-core 0.1.3）**：**账面代理口径**联合通过 6/10，未达预注册 8/10（F3/F6 收益为负，F8/F10 跑输基准）；#2/#4 已确认不满足（分母与阈值明确、已复算），#5/#6 满足（账面超额），**#1 税后与 #3 并集口径未测量**，#7–#10 待测；0.1.2 vs 0.1.3 仅 `backtest.json` 全字段层可比（F1–F9 字节相同、F10 新增），逐日 NAV 与逐笔成交未落盘；F1 未桥接残差 −1,152.89 未归因。**§9（2026-11-11 补充）**登记后续实验数值：18 点网格（134/180）、网格 1（换 seed）3/6（`stable_same_sign=0`）、第一门 F10 单折 PASS、E 组三份诊断、beta 诊断 H1 不成立；**不改变 §1–§8 任何判定**（含 §8.2 训练协议与 objective 的差距） |
| [walkforward_v2_halfyear_results_20261112.md](research/walkforward_v2_halfyear_results_20261112.md) | **v2 折集 × half_year 十折结果**：训练窗逐折恰半年；账面代理联合 **6/10**（未达 8/10），退市股归零 **5/10**。七点 `{590,595,598,600,602,605,610}` 已测：#7 带内同号 8/10、不满足（F3/F10 不同号）；#8 = −0.066005、不满足；#9 最大极差 9.4503pp、满足。#3 十折 ledger 三 scope 的**观测状态**并集峰值 10、超限 0，完整覆盖未证；数据源 PIT 仍有边界。#1 真实税后资金预算与 #10 正式因果性宣告未关闭；其余判据、证据归档与覆盖限制见报告 §2、§4.5、§5，不把代理结果作正式验收通过 |
| [halfyear_gate1_f1_20261113.md](research/halfyear_gate1_f1_20261113.md) | **固定 F1/v2/half_year 退化门**：源执行 `6dbdf52`，A target vs A_deg/band10，child 0、PASS/COMPLETE；G-A 完成 1 折，118 日 NAV 位级及逐笔/意图一致，三 scope 峰值 10；归档与独立核验已完成。B/C/D、band100 和其他折不在覆盖内，不改变十折 6/10、归零 5/10或正式税后/PIT 门禁 |
| [halfyear_four_arm_f1_band10_20261114.md](research/halfyear_four_arm_f1_band10_20261114.md) | **固定F1/band10开发四臂**：执行c5bb8e3、真实child19752/exit0；A/B/C/D完整披露，年化超额+22.309410/+22.546810/+19.979114/−14.752187pp，D经济#2 FAIL。独立runtime QG核验65载荷及136,933项断言；三scope观测峰10、超限0。G-C未观测、band100/其他折/carry/稳定性/归零/正式税后/PIT仍未由本次关闭；整体6/10、归零5/10不变 |
| [halfyear_four_arm_band10_results_20261114.md](research/halfyear_four_arm_band10_results_20261114.md) | **固定四臂40格金融产物验收完成**：29d真实full40 child22472/exit0、40/40与19archives，独立产物审查PASS；A/B各6/10、C/D各5/10，经济均未达8/10。390另通过70项正常父包定向组合回归，不改写29d金融运行H。F8 stale、40格归零NOT_COMPUTED、稳定性/carry/PIT及F9 complete/unknown/null边界保留；旧失败不抹。分母10、pretax、formal_actual=false |
| `beta_labelmode_diag_prereg_20261110.md` | **低 beta 假设诊断预注册（label_mode: excess → absolute）**：事后选折（F3/F8/F10）的开发期诊断，非干净 OOS；H1 充要条件（F8/F10 `Δexcess` 均 >0 且均转正、F3 让出 ≤3.0pp）与 H0 对立假设；判定只用 `primary.target`，rolling 仅辅助；先复现 A 组（excess）与 v2 逐位一致，再跑 B 组；与 `walkforward_prereg_v2_20261109.md` 相互独立且不改其结论 |
| `beta_labelmode_diag_results_20261111.md` | **低 beta 诊断结果：H1 不成立**：`Δexcess` F3 −3.32pp / F8 −43.12pp / F10 +30.53pp，F8/F10 超额均未转正 → 联合通过 A 0/3、B 0/3（联合门 = 年化≥0 且超额>0；n=3，禁止拼成 x/10）；A 组基线复现全部 0 ULP（年化/超额/逐 epoch/preds SHA256），B 组 preds 全不同证明处理生效；**机制未验证**：无逐日 NAV，处理效应在 F10 为正、F8 为负方向不一致，不得写「学到市场方向」或「beta 是根因」；gitignored 产物已归档至 `D:\code\cnn_evidence\beta_diag_20261111\` |
| [NEXT_EXPERIMENT_PLAN.md](research/NEXT_EXPERIMENT_PLAN.md) | **当前范围与原D0设计**：含LEARN/collector/past-only已合的限定能力、共同初始化0015已接收及真实学习E1已完成A4收集、尚无已发布更新完成或经济评分的边界；两套v2十折仍6/10，LGDW F3为pretax账面结果、配置已停。固定方向停止推进，40格归零/稳定性/carry为未覆盖边界；动态历史三格1 PASS/2 FAIL且暂停。工程验收不替代经济、源PIT或正式税后验收 |
| [dynamic_position_study.md](research/dynamic_position_study.md) | 动态政策研究开关、canonical30、认证/准备/执行/独立消费契约；30f来源准备与三格实测已有封存证据，新版本闭包扩大后须自己的H与审批。当前三格后暂停，后27未授权，无新账户授权或经济晋级 |
| `head_diagnosis_20261108.md` | **G 阶段前置诊断（先不训练）**：由冻结 checkpoint 补做 8 个 val 窗前向推理；头部(1–10) 10 日相对 11–30 为 −0.16pp（4/8 折）、相对 31–100 为 +0.05pp（5/8 折），均未达预注册门槛（≥6/8 且 ≥0.50pp）；实际持仓入场 rank 全 ≤10、持有中位数 18.5 日、退出后该股 5/10/20 日持续跑输市场 → `decision = no_training_contrast_supported` |
| `par_value_filter_20261108.md` | **面值退市风险过滤（PV）八折与连续账户**：新策略风控代理（非执行缺陷修复）；冻结 20 个市场交易日中 ≥15 天收盘 <1 元 → 禁止新买入；不可判定分放行/禁止两种政策单列；八折联合通过四组均 5/8（未提升，`promoted=None`）；连续账户 endpoints raw +33.25% / PV_allow +45.64% / PV_deny +67.16% / PV_ownrows +51.05%，同窗沪深300 −4.64%；归零陈旧 mark 后 +6.57%/+24.78%/+67.16%/+41.48%；含三只退市股公告事实核对（仅 000982 为面值退市，002089/600766 买入时已在整理期） |
| `weight_drift_20261108.md` | **D0 raw 单账户权重漂移与静态调仓机会（只读诊断）**：方差 85.6% 来自入场偏移、片段内权重极差中位 0.80pp；±3pp≈1.61σ（观测 10.55% vs 正态 10.78%）；入场偏移整段延续（首日超阈值 37 片段覆盖 850 持仓日、665 天持续）；**建仓偏移已定位到 `target_strategy.py` `_buy_orders` 默认 `buy_budget_denominator="actual"` 的 `budget = usable / len(candidates)`**（复算 corr 0.8965、残差 0.00064；三档 `actual`/`pre_filter`/`fixed_nav`）；集中度单股均值 13.11%、>15% 120 天且与大幅漂移同一集合；静态调仓 810/865 可执行但逐日累加重复 13.59 倍、去重后仅占成交额 2.71%；**不给 W1 收益判定**；`diagnosis_d0.json` 的 `beyond_tradable_tradable_denom` 与 `n_positions_distribution` 两字段有缺陷，引用时以正文为准 |
| `entry_budget_fixed_nav_20261108.md` | **建仓预算分母（fixed_nav）单因素实验**：预注册 + 结果；`fixed_nav = min(nav/10, available_cash/slots)` vs 基线 `available_cash/len(candidates)`；八折基线逐位复现冻结 D0（8/8 `frozen_match`）；**未晋级**：联合通过 5/8 = 基线，收益非负 6/8→5/8；改善集中于 F1 +2.98pp / F5 +0.43pp，代价在 F7 −2.99pp；超额分累计(+7.25→+7.04pp)与年化(+16.68→+15.82%)两口径（旧版曾误相加，已复算，引擎未重跑）；命中预注册停止规则，不扩预算网格 |
| `perf_profile_20261104.md` | **训练态性能剖析**：GPU 38% 利用率根因为 bs256 launch-bound（每步约 990 个 CUDA kernel、cudaLaunchKernel 约 20ms 与计算同量级）；内存高来自页缓存/IDE 而非训练进程（真实私有约 2.3~2.6GB）；bs1024+w4 实测 3.4x 加速、util 36%→71%，对应 `--batch_size` / `--prefetch_factor` 开关（默认值不变） |
| `grid_stability_20261108.md` | **参数稳定性 18 点 × 8 折全量统计**：预注册网格内**无任何点达 7/8**（最高 6/8 仅 (200,200)）；**F5/F6 在全部 18 点上超额全负**、F3/F7 全部 18 点通过 → 5/8 不是参数选错而是结构上限；主参数 (100,500) 为预注册事前指定；F5 最好点超额 −15.14pp、F6 最好点收益 +5.88% 但超额 −12.64pp |
| `grid18_param_stability_20261111.md` | **v2 十折 18 点交易参数网格（只读数值汇总）**：`walkforward_v2_core013_fullcalendar_bt` 的 `grid.target`，180 点中 134 点 `excess>0`；逐折 18 点年化收益/超额/换手/峰值持仓全表、正点数、极差、主档平均秩名次；**18 组合同时改变买入带宽与退出阈值**（`target_size` 决定 `buy_band` 与 `threshold` 之和），18 个 threshold 互不重复故不可分离效应；6 折 18/18 全正（F1 极差仍 202.69pp）、F3 8/18、F6 16/18、F8 2/18、F10 0/18；不给定性归类，参数/阈值邻域(#7#9)/seed 三维度分开陈述，三 seed 的 F10 excess 极差 58.0121pp；**§7 联合通过结构**：按 #1∧#2∧`peak_holdings≤10`（账面 positions 代理）逐点重算，本 18 配置内最高 6/10（12 点 6/10、6 点 5/10），**F3/F6/F10 全 18 点 0/18**，**F8 仅 `(100,200)`/`(120,200)` 两点通过且与 F4 通过点交集为空**；未通过折身份随配置变化（如 `(100,500)`→F3/F6/F8/F10、`(100,200)`→F3/F4/F6/F10），合计通过数恒为 6/10 |
| `c3_occupancy_union_20261111.md` | **判据 #3 并集口径（仅 F10 单折、仅 A 臂单份 ledger）**：展开 `pre_state + post_state` 共 1,488 个账户状态，`union` 峰值 10、超限 0；关键否定事实：`locked` 恒为 `positions` 子集、`union != positions` 事件 0/1,488、`unlisted_entitlements` 中 `shares>0` 仅 12 条且均已在持仓 → **该 ledger 上并集口径等价于 positions 口径**；其余九折无逐笔流水，结构性不可重建 |
| `failure_mode_split_20261111.md` | **未通过折的描述性分类与 F8 标签缺失分解**：§1 四个未通过折按 #1/#2 分两个方向（F3/F6 基准下跌半年绝对亏损、F8/F10 基准强涨半年跑输基准）；§2 F8 分档（excess 刻度）与 §3 的 169 个 NaN slot 分解（尾窗 110 + 有标签日 59，59/59 均满足股价序列在 11 个交易日内终止）；§4 ST 过滤仅为信号层近似，不构成账户层结论 |
| `tax_upper_bound_20261111.md` | **判据 #1 税后上界（固定路径静态扣款情景）**：`after_tax_total = total_return − 0.20·gross_cash_dividends_paid/nav_baseline`、`after_tax_annual = (1+after_tax_total)^(242/periods) − 1`；十折税后年化逐折列出；**只说明该上界不改变账面代理判决，不是税后重跑**；未建模整手约束、延迟税追扣、现金税改变买入路径、差异化税率 |
| `seed_top10_overlap_20261111.md` | **跨 seed 选股重合度（F1/F10，信号层）**：只读 `preds.npz` 的 top-10 集合交集；F10 三对 seed 日均重合 0.0079/0.0952/0.2698 只、F1 两 seed 2.0678 只；**候选 top-10 ≠ 实际持仓，不涉及账户路径**，不改 v2 6/10 与网格 1 冻结分类 |
| `seed_robustness_20261108.md` | **种子敏感性局部诊断（F1/F5 × seed42/123，完整日历同口径）**：F1 −13.13%→−9.50%（累计超额 +1.22pp→+4.85pp）；F5 −15.89%→−21.86%（累计超额 −11.90pp→−17.86pp）；两折 periods 与冻结 D0 一致（118/117）；**全市场逐日排序相关 0.58 但 Top10 重合仅 7.8%/8.6%、无一天一致**；IC 仅能在有标签日算（F1 108/119 日 +0.0057/+0.0415）；**单折双 seed 不是多 seed 矩阵，不构成稳健性结论** |
| `e_group_results_20261107.md` | **E 组四组对照结论（B0/E1/E2/E3 × F1–F8）**：主口径 `actual` 预算分母；联合通过折数 B0 5/8、E1 2/8、E2 4/8、E3 4/8；连续账户 B0 +36.42%、E1 +31.91%、E2 +126.20%、E3 +76.97%（同窗沪深300 −4.64%；B0/E2 期末 2025-09-30 含 17.81%/11.58% 退市股陈旧 mark，归零后 +12.12%/+100.01%）；`promoted_group=None`，四组均未晋级；含日度暴露三分拆、账户级现金流桥接、F1 的 E1≡B0 自然结果实证与不能下的结论 |
| `industry_pit_audit_20261105.md` | **历史行业PIT审查**：2021版新增行业回溯至1999年等问题使行业PIT仍未通过。§6.1按变动日及首值bfill是修复前发现；quant990e3d0已采用双时间，不继续当当前实现。字段级重算记录及原probe丢失边界见下项，不能外推完整源PIT通过 |
| [e_residual_feasibility_20261111.md](research/e_residual_feasibility_20261111.md) | **E组前置可行性记录**：修复后TOT_SHARE日级known口径与生产9,753,626行一致（差异0），只属单字段/日级证据，不解除完整源PIT或盘中可得性；原probe脚本/JSON已丢失、未归档。B1协变量口径、B3缓存起点与B4折集阻塞按报告范围保留，不能把信号层诊断当新账户矩阵完成 |
| `e_residual_signal_diagnostic_20261111.md` | **E2（规模+流动性残差化）信号层预诊断**：同一份 v2 十折预测，只换排序键。**描述性负向**：IC 折均 0.0885 → 0.0529（当日 `amount`）/ 0.0653（20 日中位数），10 折里 9 折低于 B0（唯一例外 F3：ΔIC +0.0105 / +0.0169）；top-10 超额折均 −0.78pp / −0.93pp（折级 6/10 与 5/10 为正）；候选替换日均 J=0.1909（平均交集 2.90 / 替换 7.10 只）。不含统计检验与机制结论，据此**暂缓 E2 账户层回测**；**未评估账户层**（持仓约束/现金/费用/退出规则） |
| `e1_defensive_filter_signal_diagnostic_20261111.md` | **E1（UD 防御买入集合过滤）信号层诊断**：排序键不变、只收窄新买入可选集合。结论**「无差异/混合」**：UD 子集 IC 折均 0.0842 vs U0 全集 0.0885（Δ −0.0043、3/10 折为正、日级 46.2% 为正）；top-10 超额折均 −0.28pp、日中位 0.00pp、3/10 折为正；J 折均 0.685（交集 7.59 / 替换 2.41 只）。**过滤方向与防御预期相反**：被 UD 排除的股票 `true_ret` 折均 +0.591pp 高于保留 −0.157pp（9/10 折同向，全池均值口径，非选股增量）；**账户层未评估**，E1 未晋级 |
| `EXPERIMENTS_OVERVIEW.md` | **全部实验与尝试的单一入口**：四代数据演进（3 个真泄漏修复）、10 折滚动验证、5 类策略族结果、Null B 置换检验、§5 判据、亏损归因、8 条已证伪清单、文件索引 |
| `walkforward_review_20261104.md` | **当前滚动实验结果与独立审查**：区分F60/PIT/T1，T1主参数6/8、稳定性未通过、F7训练证据缺口、实际策略置换与协议偏差 |
| `f1_execution_attribution_20261106.md` | **F1 单折执行路径归因**：固定同一份预测，A/B/C（+D/E/H 正交格）分离价格基准/费用/清算三轴；结论 F1 的 10.34pp 超额变化来自模型/数据（+19.04pp），执行链是 −8.69pp 拖累；价格轴差异全部来自整手/`zero_lot` 而非复权会计 |
| `walkforward_evidence_20261104.md` | 对应会话的完整执行脉络、三轮数据/产物绝对路径、结果字段索引与未完成项（核查截至2026-11-04） |
| `final_delivery_20261030.md` | 策略探索最终交付说明：三年研究全部结论、有效性矩阵、数据边界、联合目标验收状态 |
| `review_20261030/00-必读/五个问题白话回答.md` | 五问白话版：①试了哪些路 ②当前有什么 ③能不能复现 ④卡在哪 ⑤下一步（原三天汇报已并入） |

### 当前活跃的五条线

| 文件 | 内容 |
|---|---|
| `walkforward_prereg_20261101.md` | **滚动验证预注册协议**（验收唯一判据来源）：折划分 F1–F10、§5 十条判据、§8 分批策略族、§6 输出物清单（`benchmark.declared`/`benchmark.actual`、`excess_align`、`period_summary.json`）；跑之前冻结、跑之后不得改 |
| [walkforward_prereg_v2_20261109.md](research/walkforward_prereg_v2_20261109.md) | **已实施v2的冻结预注册**：10折、expanding固定起点2015-07-01、cap已定None、bs1024/lr1.2e-3；冻结workers4、实际workers2偏离保留。十折结果见对应expanding及half_year报告，不再描述为训练进行中；D0的7/8与v2的8/10不混用，冻结规则不随结果修改 |
| `v2_halfyear_protocol_plan_20261111.md` | **v2 折集 × half_year 训练协议的可跑能力方案与 dry-run 证据**：缺口陈述（`FOLDS_V2` 固定 expanding）、逐折训练窗对照表（`half_year_train_start(train_end)` 派生，`val`/`test` 与 expanding 逐位相同）、F1/F10 dry-run 样本量原文、全路径身份一致性改造；只交付能力与证据，不含收益数值 |
| `grid1_stability_prereg_20261111.md` | **网格 1（§6.2 模型层参 + 训练随机数）预注册**：最低集 = F1/F10 两个端点 × seed{123,2024}（4 次训练，seed=42 引用冻结 v2）、模型层参扰动取 `dropout 0.3→0.5`、判定为 `sign_match`/`magnitude_band`/`classification` 三标签 + 计数分解、硬预算 12 次训练或 24 h；跑前冻结。**进度：§6.2 完整覆盖（6/6）**，结果见 `grid1_stability_results_20261111.md` |
| `grid1_stability_results_20261111.md` | **网格 1 结果（§6.2 完整覆盖 6 项）**：F1/F10 × seed{123,2024} + F1/F10 × `dropout 0.3→0.5`；按冻结三标签仅给计数分解 `n=6 / stable_same_sign=1 / drifted_same_sign=3 / sign_flipped=2`，全部变体 `peak_holdings=10`；六项覆盖完成不等于稳定性通过，不改变 v2 联合 `#4 = 6/10` 判决；证据归档 `D:\code\cnn_evidence\grid1_20261111\`（100 文件 / 448.73 MiB / SHA mismatch 0，含 6 份 `best_model.pth`） |
| `causality_audit_20261101.md` | 因果性与特征泄漏审计（验收条件第 2 条）：dataset 管线三条不变量 + 17 项探针实测（无泄漏）；§5 记录已发现并修复的**财务 PIT 前视偏差**（quant `a47e233`，影响 42.8% 股票、旧 8 折作废） |
| `causality_audit_v2_20261109.md` | **v2 协议因果性审计**：对 v2 链路的 19 项检查（A1–A3 / B4–B7 / C8–C11 / D12–D14 / E15–E16 / F17–F19）逐项核验未发现未来函数或特征泄漏；**局限写在 §5**：未覆盖源数据 PIT、运行时 IO 追踪、v2 全十折逐折数值；不得因测试通过解除 ST/行业 PIT/税务门禁 |
| `causality_audit_half_year_20261112.md` | **half_year 训练协议因果性审计**：v2 折集 × `train_protocol="half_year"`，六项风险点逐项核验（context 不作标签日 / 三窗有序不重叠 / 训练不读 test / 早停只看 val / 无未来折信息 / `folds_v2_for_protocol` 的 val-test 与 expanding 逐位相同），十折全产物 + `E:\cnn_cache` 只读实测（20 个帧 `ctx_labels=0`、F1/F3/F8/F10 窗内特征与标签与 expanding 逐位相同、10 折 val 缓存 8 数组 SHA 相同）；**覆盖边界**：未重跑链路、未做运行时 IO 追踪、未验证源数据 PIT、未验证逐位可重训；**不解除** ST / 行业 PIT / 税务门禁，不改变 `#4 = 6/10` |
| [causal_boundary_probe.md](research/causal_boundary_probe.md) | 冻结9e52acb的9unit/7child合成F80边界与故障灵敏度运行获独立RUNTIME_PROBE PASS，严格限PASS_SYNTHETIC_DATASET_AND_SENSITIVITY_ONLY。历史十折IO、完整源PIT、真实source→context/窗口独立闭环及逐位重训四项仍未关闭；390的有限组合回归不扩大该合成因果证明范围 |
| `neighborhood_validation_20261031.md` | 2025 参数邻域验证实测：`target` 高原全正但单点排名不稳、`rolling` 全负；复现脚本在 `scripts/research/`（数据为旧 F60，仅历史参照） |
| `data_boundary_20261101.md` | 训练数据可用边界实测（PIT 版）：数据止于 2026-09-30、可算标签日 2026-09-14、F10 test 窗 114/125 交易日、13 个财务列非空率 85–99% |

**v2 协议工具链**：全流程编排脚本 `scripts/research/v2_pipeline.py`（子命令 `status` / `select-cap` / `train` / `infer` / `backtest` / `continuous` / `neighborhood` / `summary` / `all`；`select-cap` 只读 F1 val、禁止读 test 窗产物，`summary` 以 10 折邻域齐备为硬门禁）。配套 `scripts/research/walkforward_folds_v2.py`（v2 折定义）、`scripts/research/run_fingerprint.py`（源文件 + 环境指纹快照）、`backtest/cnn_adapter/st_filter.py`（策略层 ST 过滤诊断臂，不进入主档）；四个 walkforward 脚本均支持 `--fold-set {d0,v2}`（默认 `d0`）。工具说明见 `scripts/research/README.md`。

### D0 完整日历账户诊断（2026-11-06/07）

| 文件 | 内容 |
|---|---|
| `d0_halfyear_20261106.md` | **D0 半年训练基线**：协议实现、八折训练/回测指标、产物根 `logs/walkforward_d0_peakfix/`；含 F6 声明窗与实际窗的三口径闭合分解 |
| `d0_gate_table_20261106.md` | **D0 门禁表**：启动完整 D 前六项门禁状态、股本/宇宙/预测名单因果性、公司行动隔离事件核查、val RankIC 与 test 表现反向 |
| `d0_fullcalendar_20261106.md` | **D0 完整日历口径权威结果**：与标签耦合口径（`d0_halfyear_20261106.md`）并列；声明窗基准相同，差异只在策略可参与交易日范围（每折 +11 日）；产物 `logs/walkforward_d0_fullcalendar*/` |
| `isolated_equity_exposure_20261106.md` | 隔离权益冲突的全生命周期持仓暴露核查：八折 58 条 `no_entitlement_generated` 事件，在旧 D0 主档账户与已核查日期假设下未发现持仓暴露 |
| `f6_identity_check_20261106.md` | F6 身份与窗口一致性核查：折名/训练窗/验证窗/test 窗/协议/seed 指纹全部一致，F6 异常不是错配 |
| `f6_window_gap_20261106.md` | F6 窗口覆盖缺口只读取证：实际信号止于 2024-09-11（声明窗止于 09-30），缺口段沪深300 +26.10% 未参与；三口径累计收益闭合 |
| `d0_account_diagnosis_20261106.md` | **D0 账户诊断主文档**：三只退市股终值敏感性、分段收益与两套超额口径、执行拖累、行业暴露、八折终值扫描、三只退市股时间线、信号 IC 诊断（8/8 折为正、Top10 5/8）、组合桥接、利润桥接、置换试运行 |
| `d0_daily_exposure_20261106.md` | 连续账户日度暴露三分拆：`tradable + stale + cash + unlisted = NAV` 逐日闭合；全期 85.99%/8.29%/5.72% |
| `d0_portfolio_bridge_20261106.md` | 信号到实际组合的排名分布桥接：八折 577 笔买入 rank 全 ≤10；持仓区间分布；卖出互斥分类 |
| `d0_f8_residual_20261106.md` | F8 归因残差两层判定：NAV 逐日闭合无误；单笔 301255.SZ 除权日=卖出日导致成本重复结转 |
| `d0_pnl_bridge_20261106.md` | 八折利润桥接统一闭合：`resid_A + buy_fees − cost_timing = 0`，未解释 0.00 |
| `d0_targetsize_verify_20261106.md` | `target_size` 实测：规则层买入输出与 `target_size` 恒等，网格差异全部来自退出阈值 |
| `d0_permutation_pilot_20261107.md` | 固定全局置换试运行（F1/F7 × 3 种子）：F1 真实低于全部置换、F7 高于全部；跨折方向不一致 |
| `d0_permutation_formal_20261107.md` | **正式置换批次（F1–F8 × 种子 1001–1010 = 80 条）**：八折等权真实 +6.27% vs 置换 +2.44%，真实−组均值全为正（+0.41~+8.53pp）；含跨 backtest-core 0.1.1/0.1.2 版本溯源与不能证明的范围 |
| `d0_f56_rootcause_20261107.md` | **F5/F6 失败根因诊断（描述性）**：F5 的头部不利 + 科创板超配（44.8% vs 11.2%）+ 小盘熊市三重叠加；F6 的退市股占仓与剩余资金效率；含头部区间 IC 的解释边界（截断收缩、Top10%≠前10只、F7 反例），明确不推断能力来源 |

### 工作包与历史诊断（2026-11-04/05）

| 文件 | 内容 |
|---|---|
| `asset_inventory_20261105.md` | **A 工作包**：实验输入资产盘点 |
| `source_causality_audit_20261105.md` | **B 工作包**：源数据因果性审计 |
| `account_audit_20261105.md` | **C 工作包**：真实账户验收（记账闭合、force ≠ 清仓证明、D1–D8 缺陷清单） |
| `state_gate_20261105.md` | 交易状态门禁：`history_status` 供应方契约与 2013–2020 缺失影响；`roster` 降级为显式假设 |
| `walkforward_t1_20261104.md` | T+1 数据滚动验证：补齐、汇总与置换检验 |
| `seed_robustness_20261104.md` | 种子稳健性检验与训练动态异常（只覆盖 F5/F8，**不能代表八折**） |
| `stability_and_loss_20261104.md` | 参数稳定性判据适配性与 F1/F5 亏损归因 |
| `vol_target_20261104.md` | 波动率目标仓位能否救活 F1/F5（**已证伪**） |

### 历史对照（已作废，不得作验收依据）

| 文件 | 状态 |
|---|---|
| `walkforward_validation_20261102.md` | 旧 F60（含财务前视）+ 修正前基准口径（实际窗，少计折间 77 天指数收益）下的 8 折结果；保留仅供对照，结论作废 |

### `review_20261030/` — 本轮工程整理的结论

**入口 = `review_20261030/README.md`**

| 文件 | 回答 |
|---|---|
| `00-必读/下一次实验必读.md` | **下次动手前必看**：四条真实事故 + 四条硬规范 + 检查清单 + 15 条教训 |
| `00-必读/五个问题白话回答.md` | 五问的人话版；原始探索报告 q1~q5 已删，结论已完整并入此文件 |
| `20-专项审计/fill_gap_analysis_20261030.md` | 八项不可复现能否补（3 不能 / 5 部分 / 1 推翻原判） |
| `20-专项审计/quant_source_audit_20261030.md` | quant 源头历史缺口可解性（停牌/上市前/unknown/限价/公司行动/退市） |
| `20-专项审计/train_data_stock_audit_20261030.md` | 训练数据侧问题股票排查 |
| `30-清理与退役/recovered_w1_20261030/REPORT.md` | 18 文件恢复方法学与逐文件校验结论 |
| `30-清理与退役/worktree_retirement_20261030/REPORT.md` | 四棵工作树退役记录 |
| `90-评审记录/review-round{1,2,3}.md` | 三轮可读性评审答卷（7.5 / 7.5 / 8.0） |

### `20261026/` — 三天工程的过程文档

保留文档：`f4_signal_delivery.md`（F4 信号交付）、`ENGINEERING_STATUS.md`（工程状态）、`corporate_action_tax_tdd_plan.md`、`staged_order_strategy_delivery.md`、`state_acquisition_request_v2.md`、`z_corporate_actions_audit.md/.json`。

`20261026/source_drafts/` 收 33 份原存于 Temp 的 `three_day_*.md` / `*_handoff*.md` / `*_qa_*.md` 过程草稿。草稿不具权威性，结论已并入 `final_delivery_20261030.md`；仅对无正式版的主题（candidate_registry、asset_inventory、training_queue 等）作为执行细节参考。

### `worktree_consolidation_20261030/` — 工作树整合索引

CA 整合树的可审代码与材料索引；"已永久丢失"一节写于 18 文件恢复之前，需与 `review_20261030/` 交叉阅读。

## `docs/` 顶层专题文档

| 文件 | 内容 | 状态 |
|---|---|---|
| `per_code_normalization_spec.md` | **归一化决策唯一事实源**（P/R/N/G 分组 + relative/asinh/clip/robust/winsor/mask），与 `data/schema.py`、`data/scaler.py` 一一对应 | 活文档，改分组先改此表 |
| `prediction_target_and_tree_2026.md` | 预测目标与树模型收口结论（2026-10） | 稳定结论 |
| `ENGINE_MAP_2026.md` | 引擎模块地图 | 稳定 |
| `lambda_ablation_20260906.md` | λ 消融实验（**已证伪**，见 `review_20261030/00-必读/五个问题白话回答.md` 第 3 节） | 历史 |
| `loss_ablation_20260905.md` | 损失函数消融（**旧口径已作废**） | 历史 |
| `retail_winrate_research_summary_20260920.md` | 单票胜率研究（**已证伪，数学不可达**） | 历史 |
| `full_train_todo.md` | 全量训练待办（**未启动**） | 待定 |

## `docs/archive/` — 冻结归档

`paper_jkx_2024-2026_seven_routes.md`（JKX 七路，全灭）、`main_2015-2026_prereg_A.md`（冻结 A，预注册 REJECT）、`logs_manifest.csv`（logs 编目）、`000_INDEX.md`（归档总入口，含双轨地图与 `F53/H10` 口径注记）、`data_contract_F53_H10_adapter.md`（冻结时点的数据契约裁决）、`temp_reports_20261031/`（2026-10-31 从 Temp 迁入的过程报告合集，按主题分目录）。**只读，不修改。**

## `docs/agent/` — 任务执行记录

### `docs/agent/note/` — Agent Note（决策理由）

动态研究入口的局部类型声明与行为边界见[类型边界决策](agent/note/implemented/bug-fix/2026-11-15-dynamic-type-boundaries.md)；已合main的d90实际115项有限工程验收通过，37文件静态与选行55项分别引用同源码信用。

架构/技术决策的**唯一归属地**：记录「为什么这样做、放弃了什么备选」。
普通文档只写当前状态，理由链接到对应 note。

路径 `note/{lifecycle}/{class}/yyyy-mm-dd-topic.md`；lifecycle ∈ `proposed|implemented|rejected|archived`，
class ∈ `feature|bug-fix|simplification|architecture|process|testing`。规范见 `note/README.md`。

| 当前 note | 内容 |
|---|---|
| `proposed/process/2026-11-09-d0-retrain-protocol.md` | 下一代训练协议：起点 2015-07-01 / 10 折 / bs1024 / 两类网格 / R 组不加 mask 的理由 |
| `implemented/feature/2026-11-09-st-buy-eligibility-filter.md` | ST/退市风险新买入资格：为什么用 10 自然日距离窗口而非永久判定；为何只接策略层 `buy_eligible_lookup`；`是否退市风险警示` 列在本库实为分红除权日 |
| `implemented/bug-fix/2026-11-10-retract-unverified-beta-attribution.md` | 撤回五条未证实的 beta/风格强断言（标签去均值不改排序、`slope≡beta−1` 恒等、22pp 反例、失败折集合、干净样本起算日），结论降级为待验证假设 |
| `implemented/process/2026-11-10-beta-labelmode-diagnostic-scope.md` | 低 beta 诊断实验的范围与隔离：为什么只取事后选中的 F3/F8/F10、为什么先复现 excess 基线、产物与 v2 主档/冻结预注册如何隔离；无中介证据时只写处理效应 |
| `implemented/process/2026-11-11-grid1-stability-variant-selection.md` | 网格 1 变体选择与预算：F1 为何不可被失败折替代、模型扰动为何选 `dropout` 而非 `d_model`/`layers`、耗时为何按 76–135 min 区间估、判定为何改三标签计数分解 |
| `implemented/process/2026-11-11-gate1-resource-gate.md` | 第一门资源门的决策理由：为何内存要连续 3 次采样取最小值、为何 GPU 判据不看 `utilization_pct`、为何未知一律 fail-closed（`--allow-unknown-gpu` 已删除）、为何连续采样不构成并发保护 |
| [implemented/process/2026-11-13-halfyear-frozen-npz-cpu-contract.md](agent/note/implemented/process/2026-11-13-halfyear-frozen-npz-cpu-contract.md) | 固定 NPZ 的 CPU 回放资源契约与适用范围：F1/band10 真实退化门已 PASS，锁内消费限本次空 WAL；不覆盖 band100/其他折、正式 PIT 或税后预算，结果见 [F1 报告](research/halfyear_gate1_f1_20261113.md) |
| [implemented/process/2026-11-15-qg-readonly-resource-budget.md](agent/note/implemented/process/2026-11-15-qg-readonly-resource-budget.md) | QG只读1GiB RSS/3GiB启动profile首次真实双阶段完成，限定输入技术验收PASS/READY；采样非硬quota、计划余量不保证未来资源。仅限QG，不适用于账户/训练/复制/context生成，READY不等于账户授权、PIT/税后或收益通过 |
| [implemented/process/2026-11-15-f3-account-resource-budget.md](agent/note/implemented/process/2026-11-15-f3-account-resource-budget.md) | F3-only外部1920MiB RSS/3968MiB启动预算，producer内部4096MiB原门不变；真实执行/消费与金融产物审查完成、经济FAIL，采样非硬quota，不扩展至QG或后27节点 |
| `implemented/feature/2026-11-10-batched-v2-orders-generator.md` | 分批 orders 生成器：状态机为何由成交回报驱动、幂等键如何设计、carry 持仓与 episode 生命周期如何收口 |
| `implemented/bug-fix/2026-11-10-batched-order-id-cross-instance.md` | 分批 order_id 跨策略实例碰撞：为何 `_next_episode_id` 只查当前打开的 episode 不够、cycle_counter 如何进入身份原语 |
| `implemented/bug-fix/2026-11-10-v2-tied-rank-spearman.md` | v2 判据 #8 改用平均秩 Spearman：`np.argsort` 序位秩把同值拆成互不相同的名次且依赖枚举顺序，为何改 `_average_rank` / `_spearman_average_rank` |
| `implemented/bug-fix/2026-11-12-protocol-identity-fail-open-guard.md` | 训练协议身份原语的两处 fail-open 收口：显式 `train_protocol` 分支为何必须交叉校验顶层 `train_window`、`is_known_historical_expanding_path` 由前缀匹配收紧为 `LEGACY_EXPANDING_ROOTS` 精确白名单 |
| `proposed/feature/2026-11-09-batched-entry-exit-plan.md` | 分批买入/分批卖出的建模与排期提案（v2 主档口径）：现有两套 staged 实现为何不满足、状态机与幂等键设计、四臂（A/B/C/D）实验安排；**proposed，未冻结** |
| `proposed/feature/2026-11-13-failure-threshold-structure.md` | half_year 十折 #1/#2 门槛与改善量、现金代数参照及既有网格读数的证据边界 |
| [implemented/feature/2026-11-13-four-arm-band10-run.md](agent/note/implemented/feature/2026-11-13-four-arm-band10-run.md) | 固定F1/band10的执行决策与身份绑定：四臂已完成，采集完整与D负超额、G-C未验证分别陈述；不扩展至band100或其他折 |
| [proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md](agent/note/proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md) | band100/扩折仍proposed；固定F1/band10四臂已完成，G-C未观测，未来政策须重新评估覆盖 |
| [proposed/feature/2026-11-13-batched-implementation-identity.md](agent/note/proposed/feature/2026-11-13-batched-implementation-identity.md) | 旧 §8 与 batched_v2 的身份分界、expanding F10 与 half_year F1 两份退化证据各自归属及限制 |

### 交接文档（`docs/agent/handoff-*.md`）

四份内容不等价，引用时须写明是哪一份，不得用一份的更新冒称另一份。

| 文件 | 定位 |
|---|---|
| `handoff-cnn-experiment-20261031.md` | **开工必读**：三个仓 / 数据资产 / 历史坑 / 红线 / 测试基线 |
| `handoff-cnn-d0-strategy-20261108.md` | **D0 策略现状与下一步**：验收对照、协议偏离、18 点网格结构、cap 推导、执行机制事实、10 项缺口清单 |
| `gate1-f10-pending-start-20261111.md` | **第一门真实 F10 重跑的权威执行清单**：资源门三条件（未知一律拒绝）、可照抄的 pwsh 命令全文、产物路径、通过判据、首次执行结果（F10 PASS，2026-11-11 06:45–06:50）与已知限制（只覆盖单折） |
| `incident-d0-summary-overwrite-20261109.md` | D0 `summary.json` 覆盖事故：原始字节哈希不可复原、重建结果与写保护 |
| `handoff-cnn-engineering-consolidation-20261030.md`、`handoff-3070-training.md` | 工程整理与 3070 训练环境（历史） |

### 问题跟踪（`docs/agent/issue/`）

| 文件 | 定位 |
|---|---|
| `issue/20260908_rolling-normalization-export/issue.md` | CNN rolling 归一化实验与后续回迁 quant 的 P1 问题记录：背景、当前 Dataset 内 per-code/frozen 归一化差异、导出 pipeline 待解问题 |

当前状态的**单一入口**仍是 `research/FINAL_STATUS_20261108.md`；交接文档只承载「下一个人需要知道什么」。

### 历史任务记录

历史任务目录（`task/YYYYMMDD_HHMM_<名称>/`，含 `PLAN.md` / `REVIEW_CHECKLIST.md` / `HARNESS_PROGRESS.md`）已于 2026-10-31 精简：已完结的过程记录全部删除，独有结论集中到 `task/agent_task_conclusions.md`（E0–E5 对照、费用模型与退出规则、强买门槛、换手/行业归因、checkpoint NumPy 兼容）。过程细节可查 git 历史。

仅保留 3 个已归档任务目录（`_archive` 后缀，过程记录只读）：

| 目录 | 状态 |
|---|---|
| `task/20261027_staged-order-strategy_archive/` | scope B（生产放行）仍 pending，是当前口径边界 |
| `task/20261030_2200_workspace-consolidation_archive/` | 审计报告要求改写后再处理，当前保持原状 |
| `task/20261031_1700_test-baseline-drift_archive/` | 测试基线漂移修正的 REPORT（含遗留风险清单，见 `handoff-cnn-experiment-20261031.md` §5.7） |

## 阅读顺序建议

**想知道「项目现在到哪一步」** → `docs/research/FINAL_STATUS_20261108.md`（**当前状态的单一入口**：验收目标逐条对照、§5 判据当前值、已尝试且未晋级的变体、未修复缺陷与研究局限）

**新人第一次接触** → 根[README](../README.md)与[AGENTS](../AGENTS.md) → [NEXT当前优先级](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划)；`README_TRAINING_CHAIN.md`及`final_delivery_20261030.md`仅作各自历史窗口的参照。

**准备做新实验** → `docs/research/review_20261030/00-必读/下一次实验必读.md`（强制）

**查某条研究为什么失败 / 为什么没达标** → 先看 `docs/research/FINAL_STATUS_20261108.md` §3（已尝试且未晋级的策略变体）与 §2（§5 判据当前值）；需要更细的机制解释再看 `d0_f56_rootcause_20261107.md`（F5/F6）、`e_group_results_20261107.md`（E 组）、`par_value_filter_20261108.md`（PV）

**查某个结论能不能复现** → `docs/research/review_20261030/00-必读/五个问题白话回答.md` 第 8 节 + `20-专项审计/fill_gap_analysis_20261030.md`

**要知道下一步做什么** → `docs/research/review_20261030/00-必读/五个问题白话回答.md` 第 10~11 节

## 已知的文档债务

1. `review_20261030/` 与 `20261026/source_drafts/` 内文件正文引用的绝对路径多为搬迁前的 Temp 位置，未改写（保留原始记录，映射到本目录即可）。
2. `worktree_consolidation_20261030/README.md` 的"已永久丢失"一节写于 18 文件恢复之前，需与 `review_20261030/` 交叉阅读。
3. `docs/` 顶层 `lambda_ablation_20260906.md`、`loss_ablation_20260905.md`、`retail_winrate_research_summary_20260920.md` 均属已证伪研究，保留仅为结论留档，不要据此重启实验。
