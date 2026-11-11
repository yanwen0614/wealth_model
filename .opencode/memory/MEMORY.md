# Project Memory

## Architecture & Decisions

### 整体目标与验收标准（2026-10-31 修订）
- 利用现有数据、自主探索并验证一套可执行的股票策略，使组合在扣除交易成本后收益非负，且严格跑赢同期大盘（沪深300），同时实际持仓始终≤10只。
- "可执行"指策略可通过真实税后回测管线完整运行，不依赖合成数据或规避真实市场约束。
- **验收标准**：数据到2026-09-30；验证无未来函数/特征泄漏；参数用滚动验证（半年训练+early stop+半年测试）+参数稳定性分析；并行修改用git worktree。
- 2026-01~08为烧样本，干净考试起算日为2026-10-01后。

### 验收判据口径
- **D0（8折协议）**：判据4–6分母为**8个验收折F1–F8**；`MIN_PASS_FOLDS=7`即7/8（87.5%）。F9/F10仅诊断。
- **v2 10折协议**：分母**10折**，`MIN_PASS_FOLDS=8`即8/10（80%）。两套口径不可换算。
- **#8秩口径分档**：v2=`leave_one_out_average_rank`（留一法+平均秩；并列取平均名次，置换不变）；D0=`cross_fold_mean_inclusive`（含本折均值+序位秩`rank_ic`，冻结值0.391641）。D0的留一法只作`c8_loo_diagnostic`（序位秩）。
- **v2 #8正式均值只在十折齐备（`c8_n_folds_used==10`且无未定义折）时存在**：否则`c8_spearman_mean=null`、`c8_spearman_mean_valid_folds`记剩余折均值、`c8_spearman_mean_is_diagnostic=true`。未定义折（常数窗口）→`c8_status="undefined"`；缺产物折→`c8_status="fail"`（原因记`c8_missing_folds`）。两者`c8_ok=false`，不得用剩余折均值冒充。

### 基准口径：声明窗 vs 实际窗
- 基准必须按声明窗完整计息；每折`backtest.json`同时落`benchmark.declared`（判据主比较期）与`benchmark.actual`（诊断）。
- 年化期数统一`len(nav)-1`；策略侧不能用engine `annualized_return`。
- **推理模式`require_labels=False`下实际窗=声明窗**：F1–F8验证`periods`与`n_periods`逐位一致。
- **连续账户必须用`benchmark_strategy_span`（与策略同起止）作主比较**，`benchmark_declared_span`仅作异窗参考（期数不同，不可主张同窗跑赢幅度）。

### 完整日历是主评估口径
- 完整日历是推理与回测的主评估口径，覆盖声明交易窗，预测名单不依赖未来标签（`require_labels=False`）。
- 主口径下信号效用、组合表现、终值可靠性分别接受验证。
- **不因尾部IC正负对主口径设额外门槛**。

### 交易状态门禁：roster降级为显式假设
- `st_policy="roster"`输出显式假设标记，`blocking=True`；`summary.json`顶层`execution_gate.formal_execution_gate_passed`恒False。

### 主档行为的准确描述
- 主档按当日预测排名优先补足空缺，新买入来自前十名；持仓达到排名退出条件后卖出（退出阈值600）。买入时可用现金在本批候选间等分，已有持仓不每日重新等权；实际持仓及未上市权益占用始终≤10只。
- `target_size` 有两个作用：①`buy_band = order_list[:target_size]` 买入带宽度；②退出阈值 `target_size + sell_buffer`（对卖出而言两参数只通过**和**起作用）。18 点网格中 `target_size` 与 `sell_buffer` 的 18 个组合 threshold 互不重复，故无法从该网格分离「买入带宽度效应」与「退出阈值效应」。
- 主档无主动择时空仓、无持仓中加仓、缺预测继续持有。

### 分批买入/卖出策略（updated 2026-11-11）
- 提案`docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md`（678行最终稿）。
- **四臂**：A=v2主档原样/B=只分批买（2批50:50,k=3）/C=只分批卖（2段,exit k=3）/D=两者。
- **状态机**由成交回报驱动（非发单推进），全事件幂等键=`event_id/sequence_no`。
- **C1–C5契约测试已全部实现**，core小夹具+真实策略调用正反例。过程中修复了三类缺口：episode生命周期双向判断、重复事件幂等性、carry持仓分段退出。
- **第一门（退化逐日逐笔复现）**：F10单折B臂vsA臂已通过，126天NAV逐日一致、162笔成交15字段多重集一致、候选证据完整覆盖（06:28启动，已验证PASS）。
- **身份原语已修复**：跨策略实例order_id碰撞（`5e19f06`）；跨fold过渡/四臂实验未做。
- **代码已在main**（`21ed2b1`合入`feat/batched-skeleton`），但**未新增实验门通过**——第一门仅限于F10单折，不构成完整策略验收。
- **证据对账**：层1 ledger↔OrderResult按`(order_id,side,instrument_id)`双向比对（含身份/价格/费用校验，系统强平白名单严格正则+FORCED_EXIT状态）；层2 raw TradeEvent↔parquet按15字段`Counter`多重集对账（不依赖order_id）。

### 运行纪律（2026-11-09确立）
- **训练启动**：直接调用`.venv\Scripts\python.exe`，**禁用`uv run`**。
- **后台托管**：`tmp/v2_train_guard.py`的`acquire_owner`（`O_EXCL`文件锁）防重复守护；按`--fold-set v2`+`walkforward_v2`识别本任务进程；`ProbeResult ok=False`永不当dead重启。
- **worktree合入**：每条合入前`git diff <base>..HEAD -- <file>`逐段核对，列出「已有能力保留清单」；合入后跑组合验证。
- **并行写隔离**：所有编码任务在独立worktree执行，主工作区只做只读核实与合并。
- **退出码铁律**（2026-11-11）：不得从日志文本推断成功。退出码只能来自持有子进程对象的启动器（`Start-Process -PassThru` → `$p.ExitCode`）；等待方只读台账、禁止补写0；等待超时 → `unknown` → 停链，不进入下游。
- **资源门守护脚本**：`scripts/research/gate1_run.py` 内存未知/GPU未知→fail-closed；连续采样只降低瞬时误判，不构成并发保护；真实重跑由主执行统一排期。
- **删除worktree前必须归档gitignored产物**（beta已归档487MB；E和grid18因未归档而永久丢失）。

### 低 beta 标签口径诊断（2026-11-11 完成，H1 不成立）
- 独立 worktree `feat/beta-diag`，已合入 main（`d272abe`）。预注册 `docs/research/beta_labelmode_diag_prereg_20261110.md`，结果 `docs/research/beta_labelmode_diag_results_20261111.md`。
- **结论：与 H1 不一致。** Δexcess = F3 −3.32pp / F8 −43.12pp / F10 +30.53pp；F8(−53.55%)与 F10(−0.54%) 的 excess_absolute **均未转正**；F3 超出 −3.0pp 容忍阈值。联合通过 A=0/3、B=0/3。
- **基线复现全部 0 ULP**：F3/F8/F10 的 annualized_return 与 excess 同 v2 逐位相同；逐 epoch train_loss/val_loss/val_rank_ic 全 0 ULP（13/13、13/13、6/6）；preds.npz SHA256 与 v2 相同。
- **机制未验证**：backtest.json 不落逐日 NAV，无法算 beta 中介；F10 改善 + F8 恶化方向相反，本身不支持「学到市场方向」叙事。禁止写「beta 是根因」「市场中性」。
- **rolling 与 target 方向不一致**（B rolling F3/F8/F10 全负），结论对策略族敏感；预注册只以 `primary.target` 判定。
- **证据归档**：`D:\code\cnn_evidence\beta_diag_20261111\`（99文件，487MB），SHA256SUMS.csv已校验。
- 代码：`scripts/research/walkforward_train.py` 新增 `--label_mode {excess,absolute}`（默认 excess）+ `build_fold_args(label_mode=...)`，共 +12/−4 行，excess 路径由 0 ULP 复现证明未变。

### RankIC口径边界（2026-11-11核实）
- `label_mode` 不影响 v2 val RankIC 的理论可比性：同一日去截面均值是常数移位，不改变秩。但 float32 舍入可能新建/合并并列，`rank_ic` 是序位秩，并列集合变化会改变 IC 数值。报告不得笼统称「因标签不同不可比」，须写明函数口径相同、样本数相同但 float32 舍入可能产生 ULP 级差异。

### 跨seed选股重合度（2026-11-11，信号层描述）
- 从preds直接计算（不训练、不回测），完整日历逐日直接计数集合交集。
- F10三对seed日均重合0.0079/0.0952/0.2698只（每天换掉9.73~9.99只，126天中97~125天完全无交集）。
- F1两seed日均重合2.0678只（换7.93只）。
- **这是信号层描述，不涉及账户路径；候选top-10≠真实持仓或成交；IC与重合度不能互相推出。** 
- 初版计算有方法错误（先按true_ret过滤排名池+平均J反解），已在文档中作废声明。

### 代码指纹漂移现状（2026-11-11）
- 当前main相对v2冻结指纹（`git_head=10c57e7`、`git_dirty=true`）有3个文件内容级漂移：
  - `walkforward_train.py`：`--label_mode`和`--d_model/layers/dropout`（默认值不变，excess路径由0ULP复现验证）
  - `walkforward_eval.py`：#8平均秩与缺折语义（仅影响统计口径，不改变回测数值）
  - `v2_pipeline.py`：连续账户`--fold-set v2`修复
- 快照内`walkforward_eval.py`的hash不对应任何已提交blob（快照时该文件为未提交修改态，内容不可复原）。
- **不主张当前main能逐位复现v2产物，也不主张漂移无害。**
- 完整声明见`walkforward_v2_results_20261110.md §8.1`。

## 关键数据事实

### D0数据版本
- `DEFAULT_PARQUET`=`Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`（12,404,539行×70列，size 4,668,433,077B）。

### 特征维数
- 默认 **F=80**=52 raw（P18+R16+N12+G6）+1共享`g9_observed_mask`+16`cs_*`+11`mkt_*`

### 三只退市股
- 002089.SZ新海宜（重大违法强制退市）、600766.SH园城黄金（财务类退市）、000982.SZ中银绒业（面值退市）。
- 买入时rank 1/1/4，持有期从未退出→策略持续选择。退市后锁仓至期末。

### 源码指纹（2026-11-10定稿）
- `scripts/research/run_fingerprint.py`：29文件固定清单（训练链23/评估链6，两组无交集，含`train.py`、`cs_mkt.py`、`batch.py`、`checkpoint.py`）；`diff_fingerprint`按链分组报告漂移；`FINGERPRINT_VERSION="v1"`。

### 超额年际离散度（描述统计，2026-11-10 巡检核实）
- **策略−全A等权**十折 `{54.92,−13.95,−11.40,13.31,−7.11,−3.62,15.44,−0.57,2.16,−21.85}pp`：mean=+2.73pp、sample sd=21.6736pp（n=10）。
- **策略−沪深300**十折：sample sd n=10=16.5953pp，n=9=11.5513pp。
- 两者基准不同，**16.59pp 不得用来否定 21.67pp**。单折超额变动不可当作稳定改进。

### core版本补证边界（2026-11-10定稿）
- `core_version_evidence.json` 为post_hoc补证，分级：A=安装版本与0.1.3确切一致（wheel SHA256+三个site-packages文件SHA256+dist-info Version）；B=安装mtime早于回测启动，支持历史版本关联；C=无运行期进程级加载/未重装观测证据。原始`source_fingerprint.json`的`git_head=10c57e7`、`dirty=True`保持原样，不回填。

## v2十折完整结果（core 0.1.3，backtest.json逐字节匹配0.1.2于F1–F9）

### 训练参数
- 训练起点2015-07-01；cap=None（由F1 val严格pre-test选择）；**实际workers=2**（16GB内存限制，非预注册的4，已如实披露）。
- val RankIC：F1=0.106013(6)、F2=0.096440(5)、F3=0.064244(8)、F4=0.069573(11)、F5=0.080336(2)、F6=0.149628(3)、F7=0.152247(8)、F8=0.129766(—)、F9=0.102731(5)、F10=0.097498(1)。

### 判据结果（10折分母，账面代理口径）
| # | 判据 | 实测 | 结果 |
|---|---|---|---|
| 1 | 单折税后收益≥0 | 账面8/10（F3−20.97%、F6−12.17%） | **税后未测** |
| 2 | 单折超额>0 | 8/10（F8−10.43pp、F10−31.07pp） | ❌ |
| 3 | 并集峰值≤10 | 持仓计数10/10 | 代理满足；**并集未测量** |
| 4 | **联合≥8/10** | **6/10**（F3/F6/F8/F10失败） | **❌** |
| 5 | 负超额≤3 | 2折 | ✅ |
| 6 | 剔除最佳折后>0 | +10.80pp | ✅ |
| 7 | 邻域同号 | 10/10折带内同号 | ✅ |
| 8 | 排名一致 | F8常数窗口未定义，正式均值`null`，9折诊断−0.238252 | ❌ |
| 9 | 平台高度 | 最大极差14.69pp≤15pp | ✅ |
| 10 | 因果性 | 审计覆盖19项代码路径 | 待正式宣告 |

### 连续账户（core 0.1.3，`--fold-set v2`）
```
NAV 1,000,000 → 1,891,983.02, total_return +89.20%, annual +13.58%
benchmark_strategy_span（同窗）：累计+1.17%，年化+0.23%
年化超额同窗+13.35pp，累计超额+88.03pp
期末3只no_price_history占14.60% NAV
```
连续账户报告已修正：主比较使用同窗基准（`benchmark_strategy_span`），`segment_start`字段标注为跨相邻两折的报告窗口。

### core 0.1.3 F10额外结果
core 0.1.2下F10因`release_pending_cash`浮点ULP崩溃（无产物），0.1.3修复后复跑完成：
- 年化+9.81%，基准+40.88%，超额−31.07pp（联合失败，同一批失败折）
- F1–F9的backtest.json在0.1.2与0.1.3下逐字节相同

## D0基线
- 训练半年协议，bs256/w2/lr3e-4；连续账户+33.25%（同窗基准−4.64%）。
- §5未通过（`#4=5/8`❌、`#8=0.39164`❌、`#9=0.24263`❌）。
- **D0 summary.json覆盖事故**（[2026-11-09]）：用`--out-root logs/walkforward_d0_fullcalendar_bt`运行覆盖冻结文件；语义已恢复一致（5/8、#8=0.391641、#9=0.24263）但原始字节哈希05DCB3…不可复原。已加写保护（`assert_writable` + `--allow-frozen-write`显式绕过）。

## 已修复的缺陷
- **core 0.1.3 release_pending_cash ULP缺陷**（[2026-11-10] `5fc7c8e`）：`sum(pending_cash.values())`与逐笔`cash +=`结合序不同导致1 ULP漂移。C方案：改为按插入序逐笔累加，`avail==cash`逐位相等；**B方案撤回**（`rel_tol=1e-12`会吞掉真实超支，如1e12+1元）。无容差，三类真实超支（100→101、1e12→1e12+1、1 ULP）仍抛错。`AccountSnapshot`未改（直接拷贝）。
- **v2 #8并列秩缺陷**（[2026-11-10] commit `61c9c87`）：`rank_ic`序位秩把并列拆成不同名次且随参数枚举顺序变化（反例`[1,1,2]`vs`[1,2,3]`：1.0/置换后0.5，标准Spearman恒0.8660254）。v2改用`_average_rank`+`_spearman_average_rank`；D0与`data/labels.py`未改。
- **v2 #8缺折时仍给正式均值**（[2026-11-10] commit `61c9c87`）：原逻辑仅`undefined_folds`非空才置None，缺1折产物时9折均值被当正式值。改为`folds_complete=(n_used==required and无未定义折)`统一判定，新增`c8_missing_folds`。
- **D0 #8冻结语义回归**（[2026-11-09]）：缺省`c8_method`误走留一法，D0 #8=0.39164→0.204076。修复后D0分支=`cross_fold_mean_inclusive`，留一法仅作`c8_loo_diagnostic`。
- **连续账户回归**（[2026-11-09] commit `818c7f8`）：worktree基于旧版`v2_pipeline.py`整段覆盖，冲掉`--fold-set v2`修复。修复后补齐产物校验。
- **D0 summary.json写保护**（[2026-11-10]）：`run_fingerprint.py`新增`FrozenPathWriteError`+`assert_writable`，命中5条前缀即拒绝写入。
- **分批SELL现金假阳性**（[2026-11-10] `c112a35`）：层1对账应在BUY/SELL按side处理净现金（BUY amount+三费 / SELL amount−三费），代理漏了side分支。
- **分批对账身份/价格遗漏**（[2026-11-10] `c112a35`）：`_verify_order_alignment`只比status/总shares/fees，漏比side/instrument_id/fill_price；系统强平白名单接受格式非法ID、普通filled冒充。修复：`fullmatch`结构化正则+FORCED_EXIT状态校验+逐笔身份核对。
- **分批episode生命周期缺陷**（[2026-11-10] `4a819dc`）：仅测"有权益应保留"一侧，漏了"无权益+余批取消应关闭"。`_reconcile`中`abandoned=True`时永不满足`settled >= tranches`条件。修复：权益占位与平仓关闭分开判断。
- **分批重复事件幂等性缺陷**（[2026-11-10] `4a819dc`）：`on_update`无条件调用`on_snapshot`，去重在其后，重投旧事件使内部快照回退。修复：在更新快照前拦截已处理事件。
- **分批carry退出缺陷**（[2026-11-10] `4a819dc`）：`_exit_orders`中无episode分支直接全量卖，绕过分段卖出。修复：carry持仓进入相同分段退出逻辑。
- **分批身份原语id碰撞**（[2026-11-10] `5e19f06`）：`_episode_cycle`/`_order_seq`为实例级状态，新strategy全重置；`_next_episode_id`只用`book.episodes`（当前打开）去重，记不住已关闭历史。修复：order_id带上cycle_counter。
- **分批候选证据完整性**（[2026-11-11] `0fcd804`）：`band_equivalence`传2天只查1天（另一天无占用证据被静默continue），仍`ok=True`。修复：区分pass/fail/incomplete，`required_days`/`missing_days`校验。
- **启动文档PowerShell引号**（[2026-11-11] `781291b`）：外层双引号提前展开`$env:...`，代码块过早闭合。修复：改用单引号+合并代码块。
- **资源门fail-open缺陷**（[2026-11-11] `8d51a55`）：内存探测异常返回`inf`通过门（死代码`all_readings_finite`未被使用），GPU未知可被`--allow-unknown-gpu`放行。修复：未知→fail-closed，删除放行开关；连续采样docstring注明不构成并发保护。
- **网格启动器guard缺陷**（[2026-11-11]）：`tmux has-session`按stdout判会话（空字符串`[bool]''=False`失效），GPU探测按`[int]''=0`当空闲。修复：按真实退出码判断+fail-closed。
- **E组PIT缺陷误判**（[2026-11-11]）：上游quant仓已修复股本PIT缺陷（消息可知日口径），E组任务从"重修复"改为"验证产物口径"。
- **fixed_nav实验统计单位混用**、**seed123完整日历已补齐**、**PV报告§6归因错误**、**D0 raw与E B0 NAV串组**、**B0权重漂移报告口径缺陷**、**600766价格断点猜测** — 全部[2026-11-08]巡检收口

## 尚未复现/已验证但未关闭的发现
### 参数稳定性（网格1，4/6完成，2026-11-11）
- **冻结分类**（预注册规则：符号+10pp幅度带）：`stable_same_sign=0, drifted_same_sign=3, sign_flipped=1`
- 覆盖2个折（F1/F10）、3个种子（42/123/2024），n=4变体：
  - S10-123（F10, seed=123）：`sign_flipped`，Δ=+58.01pp（−31.07→+26.94）
  - S10-2024（F10, seed=2024）：`drifted_same_sign`，Δ=+11.16pp
  - S01-123（F1, seed=123）：`drifted_same_sign`，Δ=+30.82pp
  - S01-2024（F1, seed=2024）：`drifted_same_sign`，Δ=−10.74pp
- 端点range：F1=41.56pp（3 seed）、F10=58.01pp（3 seed）
- 剩余：M10-D50（F10, dropout 0.5）、M01-D50（F1, dropout 0.5）
- **不构成"seed是主导因素/策略不稳健"结论**——仅描述性冻结分类；候选top-10≠实际持仓；n=4不推总体。

### E组信号层诊断（2026-11-11）
- **E1（UD防御过滤）**：信号层无差异/混合。被过滤股票超额收益更高（折均+0.591pp vs 保留−0.157pp，9/10折），设计假设不被支持。**账户层未测。**
- **E2（残差化）**：描述性负向——IC折均0.0885→0.0529/0.0653，9/10折IC下降。F3为正（ΔIC_d=+0.0105）。**不含统计检验或机制结论。**
- **E3（组合）**：未测。
- 三份E诊断文档的复现依赖（tmp/脚本）**随worktree清理已丢失，未归档**。数值表为当时有效记录。
- E1/E2均为信号层诊断，**不替代账户层回测晋级判定**。

### 跨seed选股重合度（2026-11-11，信号层）
- 见Architecture & Decisions §跨seed选股重合度。文档已作废初版错误值（true_ret筛选+平均J反解）。

## 未修复的缺陷/待办
- **v2正式验收未通过**：账面代理联合6/10<8/10；固定现有交易路径补扣非负税≤6/10；完整税后资金流参与预算未测，不变性不承诺。
- **#10因果性**：审计文档已覆盖19项代码路径但未正式宣告（需等完整日历产物就位后运行`v2_pipeline summary`）。
- **分批四臂**：第二门（四臂同口径）、第三门（占用并集≤10）、第四门（成本单列）未做；跨fold状态交接未做。代码已合入main（`21ed2b1`）但仅F10单折通过。
- **网格1**：4/6完成（需M10-D50+M01-D50完成§6.2完整覆盖）。
- **E组**：E1/E2信号层诊断完成（均无改善迹象），E3未测；原始诊断脚本/证据已丢失。
- **ST过滤器**：已实现但默认关闭，不进v2主档。独立诊断臂、独立目录。`是否退市风险警示`列实测99.78%匹配分红除权日（三只真实退市股该列恒0），已默认关闭。
- **证据清理教训**：2026-11-11合并E和grid18 worktree时，tmp/下gitignored产物（E诊断JSON/market cache/30+脚本）未归档即删除，永久丢失。beta 487MB归档正确，seed_overlap 27文件归档正确。**后续删除worktree前必须归档gitignored产物。**
- **代码指纹不一致**：当前main相对v2冻结指纹有3文件漂移，walkforward_eval.py快照内容不可复原。不主张当前main能逐位复现v2产物。
- **workers偏离**：预注册4→实际2（16GB内存限制）。结果报告须按workers=2书写。
- **cap选择**：F1 val RankIC选参（None=0.106013胜出）；F10仅算力/样本量诊断。声明为开发期决策。
- **不改候选顺序、不增加补位带策略**（仍有效）。

## 已排除的改进路径（均为描述性/信号层）
- **改标签（absolute）**：H1不成立，F8−43pp/F10+30pp方向相反。
- **E1（UD防御过滤）**：信号层无差异/混合，过滤方向与设计假设相反。
- **E2（规模+流动性残差化）**：信号层描述性负向（9/10折IC下降）。

## 因果性审计范围（2026-11-09）
- `docs/research/causality_audit_v2_20261109.md`：19项检查（A1–A3/B4–B7/C8–C11/D12–D14/E15–E16/F17–F19）全部通过代码路径/探针层面。
- **局限**（§5）：未覆盖源数据PIT、运行时IO追踪、全10折逐折数值及尚未生成的v2完整日历/回测产物。**不得因测试绿而解除ST/行业PIT/税务门禁**。

## 测试与工程基线
- cnn全量 unittest：**1356 tests，0F/10E/40S**（2026-11-08实测）；torch 2.12.0+cu130；RTX 3070 8GB/15.9GB RAM
- backtest-core全量 unittest：**725 tests OK**（0.1.3）；ruff/pyright 0
- `tests/unit/backtest`仍有`test_prefix_attestor`/`test_prefix_ledger_verifier`两项SHA pin不符（**故意保留，禁止修绿**）

### 18 点交易参数网格（更新 2026-11-11）
- `walkforward_v2_core013_fullcalendar_bt/*/backtest.json` 的 `grid.target` 每折 18 点（`target_size ∈ {60,80,100,120,150,200}` × `sell_buffer ∈ {0,200,500}`），十折共 180 点，134 点 `excess>0`。
- 逐折正点数：F1/F2/F4/F5/F7/F9 = 18/18；F6 = 16/18；F3 = 8/18；F8 = 2/18；F10 = 0/18。
- F1 虽 18/18 全正但极差 202.69pp —— 「全正」不能推出「收益相近」。
- 正点数只描述符号分布、极差只描述离散程度，二者都不构成定性判定；本文档不给「稳健/敏感/结构性」归类。
- **18 点与既有 7 点邻域带（`target_size=100`，threshold 590~610）只在 `(100,500)=600` 一点相交**，两者都含 threshold 维度、步长不同。
- `target_size` 同时决定买入带宽和退出阈值和（见Architecture §主档行为），**无法从该网格分离两效应**。

## 文档归档/证据状态（2026-11-11更新）
| 实验 | 归档状态 |
|---|---|
| beta标签诊断 | ✅ `D:\code\cnn_evidence\beta_diag_20261111\`，99文件/487MB，SHA256双向校验0不符 |
| seed_overlap | ✅ `D:\code\cnn_evidence\seed_overlap_20261111\`，27文件/92,682B，SHA256双向校验0不符；MANIFEST明确标示归档快照≠最终稿 |
| **E组** | ❌ **已丢失**（随worktree清理丢失，未归档）。三份文档保留数值表与结论，但逐日JSON明细、market cache脚本、30+诊断脚本不可复原。不重建冒充原件。 |
| **grid18** | ❌ 分析脚本已丢失；输入数据（冻结backtest.json）未丢失，可重算。 |
| 文档死链 | ✅ 40处未声明死链→0（12份md，+60/−17，2026-11-11 `ffe5371`）|

## 文档状态（2026-11-11，治理后）

| 文档 | 路径 | 状态 |
|---|---|---|
| v2结果报告（含§8.1指纹漂移、§9后续实验） | `docs/research/walkforward_v2_results_20261110.md` | 602行，已合main（`26bd282`、`ffe5371`、`113aaee`）|
| 18点参数网格 | `docs/research/grid18_param_stability_20261111.md` | 392行，已合main（`81a58aa`）|
| E2残差化信号诊断 | `docs/research/e_residual_signal_diagnostic_20261111.md` | 515行，已合main（`733fffb`）；证据可用声明已补 |
| E1防御过滤信号诊断 | `docs/research/e1_defensive_filter_signal_diagnostic_20261111.md` | 473行，已合main；证据可用声明+构造恒等说明已补 |
| E可行性 | `docs/research/e_residual_feasibility_20261111.md` | 464行，已合main |
| 跨seed选股重合度 | `docs/research/seed_top10_overlap_20261111.md` | 181行，已合main（`258c34b`）；初版错误值已作废 |
| FINAL_STATUS | `docs/research/FINAL_STATUS_20261108.md` | 已补§10.1–10.7状态更新 |
| 因果性审计 | `docs/research/causality_audit_v2_20261109.md` | 未改 |
| v2预注册 | `docs/research/walkforward_prereg_v2_20261109.md` | 未改 |
| beta诊断预注册/结果 | `docs/research/beta_labelmode_diag_prereg_20261110.md` / `_results_20261111.md` | 已合main；预注册v1.2 |
| 网格1预注册 | `docs/research/grid1_stability_prereg_20261111.md` | 147行，已合main（`349db85`）|
| 分批设计提案 | `docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md` | 678行最终稿，已合main（`bfafe65`）|
| 各类Agent Note | `docs/agent/note/` | 多条，已合main；导航已补全 |
