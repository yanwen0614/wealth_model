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
- `target_size`唯一作用是退出阈值`target_size+sell_buffer`，两参数只通过和起作用。
- 主档无主动择时空仓、无持仓中加仓、缺预测继续持有。

### 分批买入/卖出策略（proposed，2026-11-10定稿）
- 提案`docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md`（678行最终稿）。
- **四臂**：A=v2主档原样/B=只分批买（2批50:50,k=3）/C=只分批卖（2段,exit k=3）/D=两者。
- **状态机**由成交回报驱动（非发单推进），全事件幂等键=`event_id/sequence_no`。
- **C1–C5契约测试**全部skip未实现。第一门（退化逐日逐笔复现）～第四门（成本单列）全部未做。四臂未冻结、未跑任何回测。
- **证据对账**：层1 ledger↔OrderResult按`(order_id,side,instrument_id)`双向比对（含身份/价格/费用校验，系统强平白名单严格正则+FORCED_EXIT状态）；层2 raw TradeEvent↔parquet按15字段`Counter`多重集对账（不依赖order_id）。
- 独立worktree `feat/batched-skeleton`（`55a68e3`），未合入main。

### 运行纪律（2026-11-09确立）
- **训练启动**：直接调用`.venv\Scripts\python.exe`，**禁用`uv run`**。
- **后台托管**：`tmp/v2_train_guard.py`的`acquire_owner`（`O_EXCL`文件锁）防重复守护；按`--fold-set v2`+`walkforward_v2`识别本任务进程；`ProbeResult ok=False`永不当dead重启。
- **worktree合入**：每条合入前`git diff <base>..HEAD -- <file>`逐段核对，列出「已有能力保留清单」；合入后跑组合验证。
- **并行写隔离**：所有编码任务在独立worktree执行，主工作区只做只读核实与合并。
- **退出码铁律**（2026-11-11）：不得从日志文本推断成功。退出码只能来自持有子进程对象的启动器（`Start-Process -PassThru` → `$p.ExitCode`）；等待方只读台账、禁止补写 0；等待超时 → `unknown` → 停链，不进入下游。

### 低 beta 标签口径诊断（2026-11-11 完成，H1 不成立）
- 独立 worktree `feat/beta-diag`，预注册 `docs/research/beta_labelmode_diag_prereg_20261110.md`，结果 `docs/research/beta_labelmode_diag_results_20261111.md`。
- **结论：与 H1 不一致。** Δexcess = F3 −3.32pp / F8 −43.12pp / F10 +30.53pp；F8(−53.55%)与 F10(−0.54%) 的 excess_absolute **均未转正**；F3 超出 −3.0pp 容忍阈值。联合通过 A=0/3、B=0/3。
- **基线复现全部 0 ULP**：F3/F8/F10 的 annualized_return 与 excess 同 v2 逐位相同；逐 epoch train_loss/val_loss/val_rank_ic 全 0 ULP（13/13、13/13、6/6）；preds.npz SHA256 与 v2 相同。
- **机制未验证**：backtest.json 不落逐日 NAV，无法算 beta 中介；F10 改善 + F8 恶化方向相反，本身不支持「学到市场方向」叙事。禁止写「beta 是根因」「市场中性」。
- **rolling 与 target 方向不一致**（B rolling F3/F8/F10 全负），结论对策略族敏感；预注册只以 `primary.target` 判定。
- 代码：`scripts/research/walkforward_train.py` 新增 `--label_mode {excess,absolute}`（默认 excess）+ `build_fold_args(label_mode=...)`，共 +12/−4 行，excess 路径由 0 ULP 复现证明未变。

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
- **fixed_nav实验统计单位混用**、**seed123完整日历已补齐**、**PV报告§6归因错误**、**D0 raw与E B0 NAV串组**、**B0权重漂移报告口径缺陷**、**600766价格断点猜测** — 全部[2026-11-08]巡检收口
- **送转权益浮点**、**require_labels因果性**、**送转权益占名额**、**账户语义**、**交易状态门禁**、**回测引擎三线修复**、**股本/财务因子PIT前视**、**RollingIcGate前视**、**walkforward基准口径**

## 未修复的缺陷
- **税务完整性**：`dividend_tax_status="pretax"`（完整税后资金流参与预算/整手执行未测）
- **稀疏状态表未通过门禁**：缺行不能推断为非ST，ST过滤器不可实现
- **行业PIT前视**：申万2021版新增行业被回溯
- **退市股陈旧估值与不可执行性**
- **`realized_pnl`成本时点**：送转除权日=卖出日时重复结转（仅影响归因）
- **买入费用未计入`cost`的归因影响**：桥接已单列，不影响NAV
- **F1归因残差−1,152.89未桥接**：`realized_pnl`已扣卖出三费，加回全部`trade_fees`属重复计算；残差列明即可，不给确定贡献率
- **回测产物不含逐日 NAV**：`backtest.json` 只有聚合指标，无法直接算 beta 中介/暴露，需重跑导出

## 因果性审计范围（2026-11-09）
- `docs/research/causality_audit_v2_20261109.md`：19项检查（A1–A3/B4–B7/C8–C11/D12–D14/E15–E16/F17–F19）全部通过代码路径/探针层面。
- **局限**（§5）：未覆盖源数据PIT、运行时IO追踪、全10折逐折数值及尚未生成的v2完整日历/回测产物。**不得因测试绿而解除ST/行业PIT/税务门禁**。

## 测试与工程基线
- cnn全量 unittest：**1356 tests，0F/10E/40S**（2026-11-08实测）；torch 2.12.0+cu130；RTX 3070 8GB/15.9GB RAM
- backtest-core全量 unittest：**725 tests OK**（0.1.3）；ruff/pyright 0
- `tests/unit/backtest`仍有`test_prefix_attestor`/`test_prefix_ledger_verifier`两项SHA pin不符（**故意保留，禁止修绿**）

## 待办与已知缺口
- **v2正式验收未通过**：账面代理联合6/10<8/10；即使固定路径补扣非负税也≤6/10；完整税后资金流参与预算未测，不变性不承诺。
- **#10因果性**：审计文档已覆盖19项代码路径但未正式宣告（需等完整日历产物就位后运行`v2_pipeline summary`）。
- **分批买/卖**：骨架停在`55a68e3`（worktree `feat/batched-skeleton`），C1–C5与四道验收门未做，未合入main。
- **ST过滤器**：已实现但默认关闭，不进v2主档。独立诊断臂、独立目录。`是否退市风险警示`列实测99.78%匹配分红除权日（三只真实退市股该列恒0），已默认关闭。
- **workers偏离**：预注册4→实际2（16GB内存限制），不影响梯度/更新次数，但吞吐降低。结果报告须按workers=2书写。
- **cap选择**：F1 val RankIC选参（None=0.106013胜出）；F10仅算力/样本量诊断（F10 val=F9 test）。声明为开发期决策、跨窗泛化未验证。
- **不改候选顺序、不增加补位带策略**（仍有效）。
- **feat/beta-diag worktree 未合入**：代码 +12/−4 行待评审；`logs/beta_diag/` 产物不入库。

### 特征mask的精确覆盖
- `g9_observed_mask`源列18列=N12+G6，R组0/16命中。G组6列与N组前6列逐位相同（实测8,619,962行），实际只有12个独立缺失模式。所有组缺失由`data/transform_kernel.py:61`填0。维持现状。

## 文档状态（2026-11-11）
| 文档 | 路径 | 状态 |
|---|---|---|
| v2结果报告 | `docs/research/walkforward_v2_results_20261110.md` | 258行，已定稿 |
| 因果性审计 | `docs/research/causality_audit_v2_20261109.md` | 360行，已入库 |
| v2预注册 | `docs/research/walkforward_prereg_v2_20261109.md` | 已冻结 |
| 分批设计提案 | `docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md` | 678行最终稿 |
| D0事故记录 | `docs/agent/incident-d0-summary-overwrite-20261109.md` | 已入库 |
| ST过滤器Agent Note | `docs/agent/note/implemented/feature/2026-11-09-st-buy-eligibility-filter.md` | 已入库 |
| 并列秩Bug Note | `docs/agent/note/implemented/bug-fix/2026-11-10-v2-tied-rank-spearman.md` | 已入库 |
| beta诊断预注册 | `docs/research/beta_labelmode_diag_prereg_20261110.md` | v1.2，333→~350行 |
| beta诊断结果 | `docs/research/beta_labelmode_diag_results_20261111.md` | 已定稿，H1不成立 |
| beta诊断范围Note | `docs/agent/note/implemented/process/2026-11-10-beta-labelmode-diagnostic-scope.md` | 已入库 |
