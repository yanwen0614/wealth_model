# Project Memory

## Architecture & Decisions

### 整体目标与验收标准（2026-10-31 修订）
- 利用现有数据、自主探索并验证一套可执行的股票策略，使组合在扣除交易成本后收益非负，且严格跑赢同期大盘（沪深300），同时实际持仓始终≤10只。
- "可执行"指策略可通过真实税后回测管线完整运行，不依赖合成数据或规避真实市场约束。
- **验收标准**：数据到2026-09-30；验证无未来函数/特征泄漏；参数用滚动验证（半年训练+early stop+半年测试）+参数稳定性分析；并行修改用git worktree。
- **三条验收标准的当前状态（必须按此措辞，2026-11-12 巡检纠正）**：
  - **① 数据到 2026-09-30**：✅ **已满足**（`DEFAULT_PARQUET` = `...20130101-20260930...`，12,404,539 行）。
  - **② 无未来函数/特征泄漏**：**方法已执行 + 部分静态证据具备**，**不是**「已验证通过」。half_year 审计（`causality_audit_half_year_20261112.md`）6 项风险点中 5 项有静态/产物证据；**未验证**：运行时 IO 追踪、源数据层 PIT、`context_limit_for` 选行独立重算、逐位可重训。审计原文：「在声明的审查范围内未发现，不构成通用因果证明」。
  - **③ 滚动验证 + 参数稳定性**：**方法已执行完成**，**不是**「通过」。滚动验证 = half_year 十折已跑完（账面 6/10）；参数稳定性 = grid1 **6/6 预注册覆盖完成**，产出为**计数分解 1 stable / 3 drifted / 2 flipped**；预注册 §6 明确**只给计数、禁二值结论**，故「覆盖完成 ≠ 稳定性通过」。
  - **⟹ 三项验收标准均为「方法已执行/部分静态证据具备」；主目标（#4 联合 ≥8/10）**未通过**（账面 6/10、归零 5/10）；正式 #1 税后真实预算未实现（仅 20% 固定压力情景）。**
- 2026-01~08为烧样本，干净考试起算日为2026-10-01后。
- 基准已核实：`walkforward_eval.py` `DEFAULT_BENCHMARK="000300.SH"`（沪深300）。

### `true_ret` 是 EXCESS 标签（2026-11-11 实测确认，重要）
- `preds.npz` 的 `true_ret` **不是**原始前向收益，而是 `label_mode="excess"` 的**截面超额**（当日已扣截面均值）。
- 代码证据：`walkforward_eval.py:239-241`；`_excess_truth_by_code` 重算「raw_h − 当日截面均值」。
- 实测验证：十折逐日截面均值 ≈ **1e-5 量级**（F8 +0.000034、F10 +0.000029、F1 +0.000083）。
- **后果**：任何把 `true_ret` 当绝对收益的分析（等权全市场收益、市场结构、绝对涨跌）**全部无效**；decile/top-10/IC 等**相对**指标不受影响但都是 excess 刻度。
- 标签 NaN **不等于**停牌/退市，只表示该 code-day 无可用标签。

### **训练协议缺口：v2 用 expanding，不满足 objective 的「半年训练」要求（2026-11-11 核实，重要）**
- objective 验收标准第 3 条明确要求：**滚动验证的窗口是半年**，「用半年的数据做 early stop 然后用半年的数据做测试」。
- 实测两套协议的训练窗：
  - **D0（`train_protocol=half_year`）**：每折训练窗恰为半年，如 `F1: 2020-10-01~2021-03-31`、`F2: 2021-04-01~2021-09-30`（`run_identity.json` 逐折核实）。**符合要求**。结果：联合 **5/8**。
  - **v2（`expanding`）**：`TRAIN_START_V2="2015-07-01"` 起扩张，训练窗 **4.75~9.25 年**（F1 最短、F10 最长）。**不符合「半年训练」要求**。结果：联合 **6/10**。
- **代码层硬限制**：`walkforward_train.py` L385-390 明确 `fold_set=="v2"` 时 `protocol != "expanding"` 直接 `raise ValueError`；`walkforward_folds_v2.py` L47 注释「v2 训练窗恒为 expanding，协议固定，不接受 half_year 派生」。
- **`half_year` 协议本身已实现**（`walkforward_folds.py` L65 `TRAIN_PROTOCOLS=("expanding","half_year")`，`half_year_train_start(train_end, months=6)`），只是 v2 折集不接受它。
- **后果**：**主结论 6/10 出自 expanding 协议**，与 objective 要求的半年训练协议不同。v2 × `half_year` 已实测到九折（F1–F9 账面代理 **6/9**，F10 未开始），十折联合上界 **7/10 < 8/10**；D0 的 5/8 是另一套 8 折产物。
- **不得**把 v2 的 6/10 当作「满足半年训练验收标准」的结果。
- **已实现并合入 main**（`bf97e4f` + `b75ed17`）：新增 `scripts/research/protocol_identity.py`（564 行）+ `walkforward_folds_v2.folds_v2_for_protocol` 等。4 项验收点全部通过（我独立验证）：
  1. **产物目录隔离**（拒绝保护）：`assert_out_root_writable` 拒绝 `half_year`→`logs/walkforward_v2`（实测 raise）。
  2. **同名 F1 跨协议路径不碰撞**：`logs/walkforward_v2/F1/run_s42` vs `logs/walkforward_v2_halfyear/F1/run_s42`。
  3. **缺身份 fail-closed**：真实产物 8 组合判定全对（v2 expanding + half_year → raise；d0 half_year + expanding → raise；v2 backtest 无字段 → 由 fold.train_start 反推）。修复过程：`9a2f135` 最初有 P1（写路径无保护→`bf97e4f` 修复）和 preds_meta 折名字符串阻断溯源缺陷（`2a2c177` 修复）。
  4. **expanding 零漂移**：`folds_v2_for_protocol('expanding') is FOLDS_V2` → True；3 份历史产物正常解析。
- **权威溯源优先级**：`run_identity.json` 的 `train_protocol`+`fold`+`train_window` >>> `backtest.json` 的 CLI 字段（后者不可单独作历史凭据）。
- **已知未收紧点**：`walkforward_continuous.py` 显式 `--preds` 校验**只在 `train_protocol != expanding` 时执行**（expanding 下旧 preds 无 meta 身份，强制校验会误伤既有流程）。

### v2 x half_year 十折训练（2026-11-11 启动，2026-11-12 完结）
- **能力已合入 main**：`bf97e4f`（`feat/v2-halfyear-protocol`）→ merge。
- **训练已启动（2026-11-11 21:38）**：tmux session `hy`，启动器 `tmp/halfyear_run.ps1`（train→infer→bt，严格退出码，台账 `tmp/halfyear_ledger.tsv`）。
- **参数**：`bs1024 / lr 1.2e-3 / workers 2 / seed 42`（与 v2 主档一致，便于同 test 窗对照）。
- **out-root**：训练 `logs/walkforward_v2_halfyear`；推理 `logs/walkforward_v2_halfyear_fullcalendar`。**不覆盖任何 expanding 产物**。
- **F1 已完成（2026-11-11 23:5x）**：首个 half_year 折级结果。
  - 窗口：train `2019-10-01~2020-03-31`（恰半年）、val `2020-04-01~2020-09-30`、test `2020-10-01~2021-03-31`。
  - 年化 **+39.2162%**、累计 +17.3464%、**超额 +22.3094pp**、Sharpe 1.2149、最大回撤 14.99%、peak_holdings=10、periods=117。
  - **税后**（20% 毛股息上界，gross=440 元 → 仅 0.0088pp）：税后累计 +17.3376%、**税后年化 +39.1947%**。
  - **#1 ✅ / #2 ✅ / #3 ✅（positions 口径）**。
  - `fee_mode=historical`（交易费 7,595.59 已扣）、`stale_mark_count=0`、退市/停牌 0。
  - **门禁未解除**：`st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`。
  - **单折不可外推**：expanding 下 F1 是最高折（+123.67pp），失败折在 F3/F6/F8/F10；half_year 的失败折身份**未知**。
- **F2 已完成训练（2026-11-12 00:10，exit=0）**：`best_epoch=6`、val RankIC=**0.010017**（vs expanding F2 0.096440，**仅 1/9.6**）。`n_train` 比例（1:9.11）与日历天数比例（1:10.54）量级相称；据此可排除「半年窗被误加载成更短窗」这类计数错误，但**不据此作 RankIC 归因**。
- **已修 preds_meta 溯源缺陷（`2a2c177`）**：`identity_protocol` 原先在读取显式 `train_protocol` **之前**就因 `fold` 是字符串而 raise，导致 half_year 回测 exit=1。修复后改为「`train_identity`/显式协议优先，仅靠窗口反推时才要求 `fold` 为对象」。实测真实产物 6 组判定：halfyear+half_year PASS、halfyear+expanding RAISE、v2exp+expanding PASS、v2exp+half_year RAISE。
- **F1 同 test 窗对照（expanding vs half_year，2026-11-12 实测，重要）**：test 窗完全相同（`2020-10-01~2021-03-31`，基准均 +7.8447%）
  | 指标 | expanding | half_year | 差 |
  |---|---:|---:|---:|
  | 年化 | +140.5724% | +39.2162% | −101.36pp |
  | 累计 | +52.8697% | +17.3464% | −35.52pp |
  | 超额 | +123.6655pp | +22.3094pp | −101.36pp |
  | Sharpe | 3.071 | 1.215 | −1.856 |
  | 最大回撤 | 14.46% | 14.99% | +0.53pp |
  - **训练规模差异（关键解释项）**：`n_train` expanding **3,286,831** vs half_year **375,645**（**1/8.75**）；`n_val` 相同 410,120；`best_epoch` 6 vs 8。
  - **验证集 RankIC**：expanding **0.10601** vs half_year **0.05127**（约一半）。
  - **不可归因为「训练窗长度」单因素**：样本量、早期停止 epoch、优化轨迹全都不同。
  - **（该预警已被 F2 反驳）** 当时据 F1 单折推测「half_year 十折联合通过数可能低于 expanding 的 6/10」；F2 实测 half_year 超额 +78.94pp vs expanding +10.62pp，方向相反。**保留此条仅为记录当时的推断与随后的反例，不构成对后续折的预测**。
- **F2 与 expanding 对照（2026-11-12 实测）**：`n_train` half_year 410,120 vs expanding 3,736,029（**1:9.11**）；val RankIC half_year **0.010017** vs expanding **0.096440**。两折观测如此；比例上与样本量差异量级相称，但**不据此作因果归因**。
- **台账说明**：`tmp/halfyear_ledger.tsv` 中 F1 的 `bt` 行仍是首次失败的 `exit=1` 记录（修复后手工重跑成功，未补写台账）。
- **F2 全链路完成（2026-11-12 00:32:53，台账 bt exit=0，pid=816）**：
  - 窗口：train `2020-04-01~2020-09-30`、val `2020-10-01~2021-03-31`、test `2021-04-01~2021-09-30`（periods=123）。
  - 年化 **+69.7466%**、累计 +30.8578%、**超额 +78.9372pp**、Sharpe 2.2842、最大回撤 9.0427%、peak_holdings=10。
  - 税后年化 **+68.5600%**（税 0.4657pp，gross_div=23,287.00）、`fee_mode=historical`、`stale_mark_count=0`。
  - **#1 ✅ / #2 ✅ / #3 ✅**。基准累计 −4.7819%。
  - **重要反差**：F2 的 val RankIC 仅 **0.010017**（≈expanding 的 1/9.6），但回测超额 **+78.94pp**。**低 val RankIC 不预测该折回测失败**——不得把 RankIC 当收益的因果代理，也不得据 RankIC 预判后续折。
  - **必须纠正常见的「half_year 普遍更差」推断**（F2 直接反驳）：
    | 折 | expanding 超额 | half_year 超额 | 方向 |
    |---|---:|---:|---|
    | F1 | +123.67pp | +22.31pp | half_year 差 101pp |
    | F2 | +10.62pp | **+78.94pp** | half_year **好 68pp** |

  - → 两折方向相反，**不能**从 F1 单折外推「half_year 十折更差」。
  - **F1/F2 两折合计：2/2 通过 #1/#2/#3**。

- **F3 失败（2026-11-12 01:03:54，台账 bt exit=0 即回测本身成功）**：
  - 窗口：train `2020-10-01~2021-03-31`、val `2021-04-01~2021-09-30`、test `2021-10-01~2022-03-31`（periods=118）。
  - 年化 **−27.5734%**、累计 −14.5552%、**超额 −0.3607pp**、Sharpe −1.1460、最大回撤 26.4108%、peak=10。
  - 基准累计 **−14.3479%**（下跌半年）。税后年化同 −27.5734%（gross_div=0）。
  - **#1 ❌ / #2 ❌ / #3 ✅**。
  - **与 expanding F3 对照**：expanding 年化 −20.97% / **超额 +6.25pp**（跑赢基准但绝对亏损）；half_year 超额 **−0.36pp**（连基准都没跑赢）。方向：half_year 在此折**更差**。
- **F4 通过（2026-11-12 01:57:55 全链路完成，台账 train/infer/bt 三行均 exit=0，bt pid=11812）**：
  - 窗口：train `2021-04-01~2021-09-30`（恰半年）、val `2021-10-01~2022-03-31`、test `2022-04-01~2022-09-30`（periods=123），`train_protocol=half_year`。
  - 年化 **+16.0297%**、累计 +7.8495%、**超额 +36.5557pp**、Sharpe 0.5408、最大回撤 24.7137%、peak_holdings=10。
  - 基准 `declared` 累计 **−11.0209%**（年化 −20.5260%）。
  - 税后年化 **+15.6222%**（税 0.1927pp = 20%×gross_div 9,632.90/nav_baseline 1,000,000；after_total +7.6569%）。`fee_mode=historical`、`stale_mark_count=0`、`delisted_or_suspended_count=0`。
  - `account_semantics`：`nav_baseline=1,000,000`、`nav=1,078,495.1756`、`gross_cash_dividends_paid=9,632.90`、`withheld_cash_dividends_paid=0.0`；期末 cash 110.18 元、未实现市值 1,078,385.00。
  - **#1 ✅ / #2 ✅ / #3 ✅**。
  - 训练规模：`n_train=457,593`、`n_val=465,234`、`best_epoch=15`、`best_score(val RankIC)=0.08931482`（half_year 至今最高）。
  - **与 expanding 同 test 窗对照**（`logs/walkforward_v2_core013_fullcalendar_bt/F4`）：expanding 年化 **+13.3781%** / 超额 **+33.9042pp** / 累计 +6.5897%；差值 half_year **年化 +2.65pp**、**超额 +2.65pp**、累计 +1.26pp。
  - 训练规模对照：expanding `n_train=4,685,139`（half_year 为其 1:10.24）、`best_score=0.06957310`（`best_epoch=11`）；`n_val` 两侧同为 465,234。
- **F5 通过（2026-11-12 02:16:25 全链路完成，台账 train/infer/bt 三行均 exit=0，bt pid=1392）**：
  - 窗口：train `2021-10-01~2022-03-31`（恰半年）、val `2022-04-01~2022-09-30`、test `2022-10-01~2023-03-31`（实际 2022-10-10~2023-03-31，periods=118），`train_protocol=half_year`。
  - 年化 **+101.1153%**、累计 +40.5921%、**超额 +82.0787pp**、Sharpe 3.1840、最大回撤 7.7917%、peak_holdings=10。
  - 基准 `declared` 累计 **+8.8684%**（年化 +19.0366%）。
  - 税后年化 **+101.1153%**（`gross_cash_dividends_paid=0` → 税 0；after_total = total_return）。
  - `account_semantics`：`nav_baseline=1,000,000`、`nav=1,405,920.65587`、`withheld_cash_dividends_paid=0.0`；`fee_mode=historical`（`trade_fees=12,768.34413` 已扣）、`stale_mark_count=0`。
  - **#1 ✅ / #2 ✅ / #3 ✅**。
  - 训练规模：`n_train=465,234`、`n_val=508,591`、`best_epoch=1`、`best_score(val RankIC)=0.063129236`。
  - **与 expanding 同 test 窗对照**（`logs/walkforward_v2_core013_fullcalendar_bt/F5`，基准同为 +8.8684%）：expanding 年化 **+25.2204%** / 超额 **+6.1839pp** / 累计 +11.5904%；差值 half_year **年化 +75.89pp**、**超额 +75.89pp**、累计 +29.00pp。
  - 训练规模对照：expanding `n_train=5,196,520`（half_year 为其 1:11.17）、`best_score=0.08033582`（`best_epoch=2`）；`n_val` 两侧同为 508,591。
- **F6 失败（2026-11-12 02:56:56 全链路完成，台账 train/infer/bt 三行均 exit=0：train 02:16:25→02:24:55 pid=22324、infer 02:24:55→02:28:55 pid=12300、bt 02:28:55→02:56:56 pid=3672）**：
  - 窗口：train `2022-04-01~2022-09-30`（恰半年）、val `2022-10-01~2023-03-31`、test `2023-04-01~2023-09-30`（实际 2023-04-03~2023-09-28，periods=122），`train_protocol=half_year`。
  - 年化 **−24.2084%**、累计 −13.0413%、**超额 −5.6989pp**、Sharpe −1.6409、最大回撤 15.8114%、peak_holdings=10、threshold=600。
  - 基准 `declared` 累计 **−9.8043%**（年化 −18.5096%）。
  - 税后年化 **−24.5089%**（税 0.1740pp = 20%×gross_div 8,698.70/nav_baseline 1,000,000；after_total −13.2153%）。
  - `account_semantics`：`nav_baseline=1,000,000`、`nav=869,586.924612`、`withheld_cash_dividends_paid=0.0`；期末 cash 182.92 元、未实现市值 869,404.00；`fee_mode=historical`（`trade_fees=6,528.5754` 已扣）、`stale_mark_count=0`、`delisted_or_suspended_count=0`；门禁 `st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`。
  - **账面判定（非正式判据）**：账面年化≥0 否 / 账面超额>0 否 / positions峰值≤10 是；正式 #1 未测；正式 #3 见本节「#3 占用并集十折 ledger 实测」（该折并集峰值 10、超限 0）。
  - 训练规模：`n_train=508,591`、`n_val=505,310`、`best_epoch=1`、`best_score(val RankIC)=0.08853517`。
  - **与 expanding 同 test 窗对照**（`logs/walkforward_v2_core013_fullcalendar_bt/F6`，基准累计同为 −9.8043%）：expanding 年化 **−12.1706%** / 超额 **+6.3390pp** / 累计 −6.3329%；差值 half_year **年化 −12.04pp**、**超额 −12.04pp**、累计 −6.71pp。
  - 训练规模对照：expanding `n_train=5,753,756`（half_year 为其 1:11.31）、`best_score=0.14962768`（`best_epoch=3`）；`n_val` 两侧同为 505,310。
- **F7 失败（2026-11-12 03:14:26 全链路完成，台账 train/infer/bt 三行均 exit=0：train 02:56:56→03:05:26 pid=19948、infer 03:05:26→03:09:26 pid=20484、bt 03:09:26→03:14:26 pid=11664）**：
  - 窗口：train `2022-10-01~2023-03-31`（恰半年）、val `2023-04-01~2023-09-30`、test `2023-10-01~2024-03-31`（实际 2023-10-09~2024-03-29，periods=117），`train_protocol=half_year`。
  - 年化 **−45.5783%**、累计 −25.4833%、**超额 −37.4893pp**、Sharpe −1.3809、最大回撤 45.1593%、peak_holdings=10、threshold=600。
  - 基准 `declared` 累计 **−3.9960%**（年化 −8.0890%）。
  - 税后年化 **−45.5783%**（`gross_cash_dividends_paid=0` → 税 0；after_total = total_return）。
  - `account_semantics`：`nav_baseline=1,000,000`、`nav=745,166.51011`、`withheld_cash_dividends_paid=0.0`；期末 cash 349.51 元、未实现市值 744,817.00；`fee_mode=historical`（`trade_fees=2,465.4899` 已扣）、`stale_mark_count=0`、`delisted_or_suspended_count=0`；门禁 `st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`。
  - **账面判定（非正式判据）**：账面年化≥0 否 / 账面超额>0 否 / positions峰值≤10 是；正式 #1 未测；正式 #3 见本节「#3 占用并集十折 ledger 实测」（该折并集峰值 10、超限 0）。
  - 训练规模：`n_train=505,310`、`n_val=539,868`、`best_epoch=1`、`best_score(val RankIC)=0.10808794`。
  - **与 expanding 同 test 窗对照**（`logs/walkforward_v2_core013_fullcalendar_bt/F7`，基准累计同为 −3.9960%）：expanding 年化 **+13.6383%** / 超额 **+21.7273pp** / 累计 +6.3762%；差值 half_year **年化 −59.22pp**、**超额 −59.22pp**、累计 −31.86pp。
  - 训练规模对照：expanding `n_train=6,309,509`（half_year 为其 1:12.49）、`best_score=0.15224667`（`best_epoch=9`）；`n_val` 两侧同为 539,868。
- **F8 通过（2026-11-12 03:50:57 全链路完成，台账 train/infer/bt 三行均 exit=0：train 03:14:26→03:25:57 pid=11184、infer 03:25:57→03:30:27 pid=11828、bt 03:30:27→03:50:57 pid=23192）——账面通过但含退市股陈旧估值，仅条件性通过**：
  - 窗口：train `2023-04-01~2023-09-30`（恰半年）、val `2023-10-01~2024-03-31`、test `2024-04-01~2024-09-30`（`test_window_actual` 2024-04-01~2024-09-30，`n_days=123`、`n_periods=122`），`train_protocol=half_year`。
  - 年化 **+36.5034%**、累计 +16.9850%、**超额 +11.8673pp**、Sharpe 1.0158、最大回撤 15.1279%、peak_holdings=10、threshold=600、`turnover=8.9574`、`fill_audit.filled=191`/`illegal_fills=0`。
  - 基准 `declared` 累计 **+11.7422%**（年化 +24.6361%）。
  - 税后年化 **+36.1488%**（税 0.1533pp = 20%×gross_div 7,665.48/nav_baseline 1,000,000；after_total +16.8317%）。
  - `account_semantics`：`nav_baseline=1,000,000`、`nav=1,169,850.186976`、`withheld_cash_dividends_paid=0.0`；期末 cash 56.19 元、未实现市值 1,169,794.00；`fee_mode=historical`（`trade_fees=8,035.693024` 已扣）；`st_filter={"enabled": false}`；门禁 `st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`。
  - **`stale_mark_count=1`（已完成 half_year 九折中唯一非 0；F1–F7 与 F9 实测均为 0）**：`stale_marks` 唯一项 `002089.SZ`，`price_used=0.24`、`price_date=2024-04-17`、`days_stale=112`（结算缓冲段 2024-10-08~10-10 同项 `days_stale=115`），市值 114,240.00 元（占 NAV 9.77%），期末该持仓 `valuation_status="stale_mark"`；同一项也计入 `delisted_or_suspended_count=1`（`reason="price_fallback"`）、`missing_marks=[]`。该股 `end_state.positions` 为 476,000 股 @ 0.24 = 114,240 元（`cost=0.21`）。**成因已查明（2026-11-12）**：`002089.SZ` 最后一根 kline 为 2024-04-17（close 0.24，共 2222 行），之后无数据；**该股退市前预测 rank 一直是 1–43**（04-01 rank=2、04-02 rank=1、04-17 rank=8），**远低于退出阈值 600**（11 个有预测日中 rank>600 的天数 = 0）→ 策略**从不卖出** → 退市后锁仓至期末。**⟹ 不是「卖出规则过宽」，而是模型给退市股打了高分**（信号层缺陷）；「连续 N 日无有效报价强制清仓」规则只能处理退市后的账面问题，**不能阻止买入**。另两只退市股未造成问题：`600766.SH` rank 73–3485、`000982.SZ` rank 1057–3372（模型不看好、未持仓）→ F8 的 stale 暴露**集中在单只 `002089.SZ`**。
  - **退市股陈旧估值（重要，条件性通过）**：`002089.SZ`（新海宜，已退市）476,000 股 @ 0.24 = **114,240 元 = 期末 NAV 的 9.7654%**（`nav_baseline=1,000,000`、`nav=1,169,850.1870`、`periods=122`）。若该持仓按**归零**计（不可变现）：
    - 累计：`total_return` **+16.9850% → +5.5610%**（仍 ≥0，**#1 不翻**）；累计超额 +5.2428pp → **−6.1812pp**。
    - 年化：**+36.5034% → +11.3325%**（仍 >0，**#1 不翻**）；**年化超额 +11.8673pp → −13.3037pp**。
    - → **#2（账面超额>0）由「是」翻为「否」；#1（账面年化≥0）不翻。** F8 的账面通过**依赖这只已退市股票的陈旧估值**，不构成「可执行」意义的通过，只能记为**条件性账面通过**。
  - **口径提醒**：`primary.target.excess` 是**年化**超额（`annual − benchmark_declared_annual`，实测 36.5034−24.6361=+11.8673pp）；`−6.1812pp` 是**累计**超额（5.5610−11.7422）。把 `+11.8673` 与 `−6.1812` 直接配对是跨口径拼接，**不得**这样写；同口径两对见上条。
  - **账面判定（非正式判据）**：账面年化≥0 是 / 账面超额>0 是 / positions峰值≤10 是；正式 #1 未测；正式 #3 见本节「#3 占用并集十折 ledger 实测」（该折并集峰值 10、超限 0）。**但账面「是」依赖上条退市股陈旧估值**。
  - 训练规模：`n_train=539,868`、`n_val=531,390`、`best_epoch=3`、`best_score(val RankIC)=0.08670484`、`epochs_run=8`。
  - **与 expanding 同 test 窗对照**（`logs/walkforward_v2_core013_fullcalendar_bt/F8`，基准累计同为 +11.7422%、年化同为 +24.6361%）：expanding 年化 **+14.2040%** / 超额 **−10.4321pp** / 累计 +6.9249% / Sharpe 0.5806 / 最大回撤 18.1564%；差值 half_year **年化 +22.30pp**、**超额 +22.30pp**、累计 +10.06pp。
  - 训练规模对照：expanding `n_train=6,901,827`（half_year 为其 1:12.78）、`best_score=0.12976629`（`best_epoch=8`）；`n_val` 两侧同为 531,390。
  - **对照口径补充**：expanding F8 自身也有 `stale_mark_count=3` / `delisted_or_suspended_count=3`（`002089.SZ` 112 天、`002435.SZ` 63 天、`000971.SZ` 81 天，实测）。两臂都含退市/无后续行情标的，**该折跨协议对照不是干净的可执行比较**；「唯一非 0」只在 **half_year 已完成九折内**成立。
- **F9 通过（2026-11-12 04:22:58 全链路完成，台账 train/infer/bt 三行均 exit=0：train 03:50:57→04:10:27 pid=3120、infer 04:10:27→04:14:27 pid=19660、bt 04:14:27→04:22:58 pid=12572）**：
  - 窗口：train `2023-10-01~2024-03-31`（恰半年）、val `2024-04-01~2024-09-30`、test `2024-10-01~2025-03-31`（`test_window_actual` 2024-10-08~2025-03-31，`n_days=118`、`n_periods=117`），`train_protocol=half_year`。
  - 年化 **+20.5803%**、累计 +9.4699%、**超额 +37.6749pp**、Sharpe 0.9551、最大回撤 13.1346%、peak_holdings=10、threshold=600、`turnover=6.9684`、`fill_audit.filled=150`/`illegal_fills=0`。
  - 基准 `declared` 累计 **−8.6650%**（年化 −17.0946%）。
  - 税后年化 **+20.4550%**（税 0.0550pp = 20%×gross_div 2,751.00/nav_baseline 1,000,000；after_total +9.4149%）。
  - `account_semantics`：`nav_baseline=1,000,000`、`nav=1,094,699.121270`、`withheld_cash_dividends_paid=0.0`；期末 cash 5.1213 元、未实现市值 1,094,694.00、`residual_count=10`（`residual_pct_of_nav=0.999995`）；`fee_mode=historical`（`trade_fees=7,064.878730` 已扣）；`st_filter={"enabled": false}`；门禁 `st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`。
  - **`stale_mark_count=0`、`delisted_or_suspended_count=0`、`missing_marks=[]`**（结算缓冲段 2025-04-01~04-03 亦均为 0）。
  - **账面判定（非正式判据）**：账面年化≥0 是 / 账面超额>0 是 / positions峰值≤10 是；正式 #1 未测；正式 #3 见本节「#3 占用并集十折 ledger 实测」（该折并集峰值 10、超限 0）。
  - 训练规模：`n_train=531,390`、`n_val=562,461`、`best_epoch=9`、`best_score(val RankIC)=0.09440556`、`epochs_run=14`。
  - **与 expanding 同 test 窗对照**（`logs/walkforward_v2_core013_fullcalendar_bt/F9`，基准累计同为 −8.6650%）：expanding 年化 **+36.6027%** / 超额 **+53.6972pp** / 累计 +16.2761% / Sharpe 1.4805 / 最大回撤 16.7444%；差值 half_year **年化 −16.02pp**、**超额 −16.02pp**、累计 −6.81pp、Sharpe −0.5254、最大回撤 −3.61pp。
  - 训练规模对照：expanding `n_train=7,487,161`（half_year 为其 1:14.09）、`best_score=0.10273121`（`best_epoch=4`）；`n_val` 两侧同为 562,461。
- **F10 失败（2026-11-12 05:05:28 全链路完成，台账 train/infer/bt 三行均 exit=0；train 04:22:58→04:42:28 pid=17352、infer 04:42:28→04:46:28 pid=5920、bt 04:46:28→05:05:28 pid=2980）**：
  - 窗口：train `2024-04-01~2024-09-30`（恰半年）、val `2024-10-01~2025-03-31`、test `2025-04-01~2025-09-30`（`test_window_actual` 2025-04-01~2025-09-30，`n_days=126`、`n_periods=125`），`train_protocol=half_year`。
  - 年化 **+35.2497%**、累计 **+16.8788%**、**超额 −5.6346pp**、Sharpe 1.2046、最大回撤 12.4807%、peak_holdings=10、threshold=600、`turnover=6.4277`、`fill_audit.filled=136`/`illegal_fills=0`。
  - 基准 `declared` 累计 **+19.3691%**（年化 +40.8843%）。
  - 税后年化 **+35.1892%**（税 0.0270pp = 20%×gross_div 1,350.00/nav_baseline 1,000,000；after_total +16.8518%）。
  - `account_semantics`：`nav_baseline=1,000,000`、`nav=1,168,787.898730`、cash 1,849.8987 元、未实现市值 1,166,938.00；`fee_mode=historical`（`trade_fees=6,081.10127` 已扣）、`stale_mark_count=0`、`delisted_or_suspended_count=0`；门禁 `st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`。
  - **账面判定（非正式判据）**：账面年化≥0 是 / 账面超额>0 否 / positions峰值≤10 是 → 联合不通过（仅 #2 失败）；正式 #1 未测；正式 #3 见本节「#3 占用并集十折 ledger 实测」（该折并集峰值 10、超限 0）。
  - 训练规模：`n_train=562,461`、`n_val=539,928`、`best_epoch=9`、`best_score(val RankIC)=0.07259826`、`epochs_run=14`。
  - **与 expanding 同 test 窗对照**（`logs/walkforward_v2_core013_fullcalendar_bt/F10`，基准累计同为 +19.3691%）：expanding 年化 **+9.8111%** / 超额 **−31.0732pp** / 累计 +4.9530%；差值 half_year **年化 +25.44pp**、**超额 +25.44pp**、累计 +11.93pp。
  - 训练规模对照：expanding `n_train=8,104,687`（half_year 为其 1:14.41）、`best_score=0.09749803`（`best_epoch=1`）；`n_val` 两侧同为 539,928。
- **十折已完成（两个口径必须并列，不得只写一个）**：
  - **账面代理口径 6/10**（F1✅ F2✅ F3❌ F4✅ F5✅ F6❌ F7❌ **F8✅** F9✅ **F10❌**；非正式判据，#4 6/10 < 8/10 → **未通过**）。
  - **按「退市股归零」敏感性口径 5/10**：F8 累计 +16.9850% → +5.5610%（#1 仍为正）、年化超额 +11.8673pp → −13.3037pp（#2 翻负）→ F8 联合不通过；F9/F10 `stale_mark_count=0`，敏感性不改变其判定。
  - 两个口径都**不是**正式判据（正式税后 #1 未测；`ExecutionOccupancy` 并集 #3 **已十折实测**，见下条）。
  - `summary.json` 完整性：`fold_set=v2`、`missing_folds=[]`、`folds_present=F1..F10`、`criteria.target.complete=true`、`min_pass_folds=8`、`max_negative_excess_folds=3`。
  - target 口径判据：`c4_pass_folds=6`（`c4_ok=false`）、`c5_negative_excess_folds=4`（`c5_ok=false`）、`c6_mean_excess_drop_best=0.1535122204`（`c6_ok=true`）、`c10_causality="见 tests（本脚本不判定）"`；#7/#8/#9 见下条（七点实测）。
  - **#3 占用并集十折 ledger 实测（2026-11-12）**：产物根 `logs/walkforward_v2_halfyear_ledger/F1..F10/`（主档参数 `--thresholds 600 --write-ledger`，`--write-ledger` 只对 primary 主档落盘；台账 `tmp/halfyear_ledger_run.tsv` 十折 `bt` 全 `exit=0`，F10 12:05:32 完成）。`scripts.research.c3_union_from_ledger` 结果：**validity 全 ok、并集峰值 10/10 折 = 10、超限状态三口径全 0**。
    - `union≠positions` 只在 **F4**：row 口径 6 个（pre+post 12、daily 1），全在 2022-07-07，`row[381..386]`；`unlisted_entitlements` 中唯一 `shares>0` 项 = `walkforward-F4:dividend:20618:share-ex:2022-07-07` → `300861.SZ 240 股`（不在 positions/locked）→ **并集口径未退化为 positions 口径**。`row[385]/[386]` 的 `locked` 非零项 `603612.SH 3400` 同时在 positions 中。
    - 主档一致性：十折 `walkforward_v2_halfyear_ledger/F<n>/backtest.json` 的 `primary.target` 与 `walkforward_v2_halfyear/F<n>/backtest.json` **逐折 36 key 全等**（10/10，零差异）→ 加 ledger 不改回测行为。
    - 覆盖代理：每折 ledger 日历日 = 声明窗 `n_days + 4`（结算缓冲段），决策状态数 = 日历日数，均 ≥ `periods`。**`validity="ok"` 只证明该份 ledger 自身结构完整，不证明覆盖全部交易日/事件；「决策状态数 ≥ 期数」是弱覆盖代理，不是完整覆盖证明。**
    - 边界：峰值恰为 10 不构成通过，**超限状态数 = 0 才是**；本节结论仅覆盖 half_year 十折、`threshold=600`/`target_size=100`/`sell_buffer=500`；rolling（`top_n`）不落 ledger；**不改变 #4 = 6/10**，也不等于正式验收通过。
  - **#7/#9 已用预注册七点阈值输入实测**（`logs/walkforward_v2_halfyear_7thr/`，`--thresholds 590 595 598 600 602 605 610`、固定 `target_size=100`，只回测不重训，preds 与主档同源；台账 `tmp/halfyear7_ledger.tsv` 十折全 `exit=0`）：
    - **#7 不满足 = 8/10 折带内同号**，不同号折 = **F3、F10**（F3 的 595 +0.1857pp vs 600 −0.3607pp；F10 的 595/598 +0.3252pp vs 600 −5.6346pp）。
    - **#9 满足**，最大极差 **9.4503pp**（F1，`c9_plateau_range_max=0.09450257405344553`）；各折 range：F1 9.45 / F2 5.39 / F3 0.55 / F4 5.53 / F5 2.06 / F6 0.92 / F7 1.59 / F8 0.00 / F9 0.00 / F10 5.96 pp。
    - **#8 不满足 = −0.066005**（留一法 + 平均秩，10/10 折有定义、无未定义折；独立复算逐折与 `summary.json` 差 0.0，均值 `−0.066004575675157` 与外部复核值差 1.4e-17，属浮点求和顺序）。
    - 主档一致性：十折 `primary.target`（thr 600）的 `annual`/`excess` 与原 18 格产物**逐位相同**（差值 0.0）。
    - **与 18 点粗网格对比**：#7「4 折不同号（F3/F6/F8/F10）」→「2 折不同号（F3/F10）」判定不变；#8 −0.116303 → −0.066005 判定不变（均 fail）；**#9 在预注册输入下 9.4503pp 满足**（18 点的 66.7654pp 属另一输入集、从未是 #9 的判定输入，不得写成「同一判据翻转」）。
    - **读法**：#9 是「此前未按冻结输入测 → 现按冻结输入测且满足」，**不是**策略改善，也不是「18 格诊断错了」（同一批 preds，仅参数点集不同）。三项均为预注册输入口径实测值，**不等于**正式执行门禁通过（`formal_execution_gate_passed=false` 不变）。**#4 = 6/10 未通过不变。**
  - **18 点粗网格诊断值（保留作对照，不再是 #7/#9 判定输入）**：`logs/walkforward_v2_halfyear/summary.json` 的 `c7=false`、`c8=−0.1163033379`、`c9=0.6676538177`（`n_neighbors=6`、`rank_values=[80,80,100,100,120,120]`、`n_params_used_by_fold=18`）。另：`c7_neighborhood_all_same_sign` 语义是「带内每点超额**符号与主参数一致**」，**不是**「邻域全正」。
  - rolling 口径（`top_n` 变体）：`c4_pass_folds=2`（F2/F5）、`c5_negative_excess_folds=5`、`c6=−0.074040`、`c7=false`、`c8_spearman_mean=0.53`、`c9=0.090725`；同样 #7/#8/#9 输入为 `top_n` 5 点网格，非预注册 7 阈值。
- **协议身份 fail-open 收口已合入 main（`6b62362` merge `feat/ident-guard` @ `9349949`）**：
  - 反例 1：显式 `train_protocol` 分支新增**三字段交叉校验**（`train_window.start/end` 必须等于 `fold.train_start/train_end`），错配 raise。
  - 反例 2：`is_known_historical_expanding_path` 由 `startswith("walkforward")` 收紧为 `LEGACY_EXPANDING_ROOTS` **14 项白名单精确匹配**（实测覆盖全部真实 expanding 根，两个 `walkforward_v2_halfyear*` 正确排除）；`legacy_expanding_root=True` 不再单独生效。
  - 真实产物回归：166 项、**修复前后同为 8 项 raise 且是同一批**（7 个 `seed_robust*` + `logs/relative/run_20261026_100509/run_identity.json`）；这 8 项本来就没有任何协议字段（`train_protocol=None`、`fold` 为字符串或 None），fail-closed 正确，**非误杀**。
  - main 上 `test_protocol_identity` **44 项 OK**。
- **状态（2026-11-12 完结）**：F1–F10 全链路均已完成。F2–F10 的 `train`/`infer`/`bt` 台账均 `exit=0`；**F1 的 `bt` 台账行只有 `exit=1`**（首轮 `preds_meta` 契约缺陷 `2a2c177`），修复后手工重跑成功但未补写台账 → F1 结果按产物证据采信，**不倒写 `exit=0`**。`summary.json` 已生成，十折齐备（**`missing_folds=[]`**），可引用 `c4_pass_folds`。**联合判据 6/10 < 8/10，不可达。** 正式 #1（税后真实资金预算）、#10 因果性宣告、ST/行业 PIT/税务门禁均未测；**正式 #3 已用十折 ledger 实测（并集峰值 10、超限 0、F4 有 6 个 union≠positions 状态），但覆盖完整性仍是弱代理**。
  - **F8 遗留未决项**：`002089.SZ` 退市后按 `stale_mark` 0.24 计价 114,240 元（9.77% NAV），F8 的账面 #2 通过依赖该陈旧估值；退市股归零口径下 #2 转负、#1 仍为正（+5.5610%）。该敏感性**未**用独立可执行路径（真实清算价/无法成交）核实，「可执行性未证实」。
  - **证据归档**：`D:\code\cnn_evidence\halfyear_10fold_20261112\`（**完整副本**，87 项载荷 / 89 文件 / 757 MiB，含十折 `best_model.pth`、`preds.npz`、`preds_meta.json`、`config.json`、`epoch_metrics.json`、`training.log`、`backtest.json`、`run_identity.json`、`summary.json`、启动器、台账；复制后 SHA256 逐文件 0 不符，源目录未删除）。`best_models.sha256` 记录十折权重身份。**逐位重训可复原性未验证**（十折训练 `git_head` 跨 9 个不同提交）。
  - **七点回测归档**：`D:\code\cnn_evidence\halfyear_7thr_20261112\`（48 文件 / 3,716,162 B ≈ 3.54 MiB，含十折七点 `backtest.json`、`summary.json`、台账 `halfyear7_ledger.tsv`、启动器 `hy7_all.ps1`/`hy7_f1.ps1`、逐折日志、`input_identity.csv` 输入身份清单、`verify/` 复核脚本与输出；A 46/46、B 未登记 0、C 35/35 逐位一致）。**不重复归档权重与 `preds.npz`**：`input_identity.csv` 逐折钉 `preds_sha256`/`checkpoint_sha256` 及在 `halfyear_10fold_20261112/` 中的路径，并与该归档的 `SHA256SUMS.csv`/`best_models.sha256` 交叉核对 5 项×10 折全通过。原 18 点 `backtest.json` 与 `summary.json` 未被覆盖（SHA 与归档 10 折一致）。

### 验收判据口径
- **D0（8折）**：分母F1–F8，`MIN_PASS_FOLDS=7`（7/8）。
- **v2（10折）**：分母10折，`MIN_PASS_FOLDS=8`（8/10）。两套不可换算。
- **#8秩口径**：v2=`leave_one_out_average_rank`（平均秩）；D0=`cross_fold_mean_inclusive`（序位秩，冻结0.391641，`average_rank=False` 见 `walkforward_eval.py:1431`）。
- **v2 #8正式均值只在十折齐备且无未定义折时存在**；否则`c8_spearman_mean=null`+诊断字段。
- **#7/#8/#9 的正式值还额外要求预注册冻结输入**：`#7`/`#9` 用固定 `target_size=100` 的局部带 `{595,598,600,602,605}`、`#8` 用 7 阈值 `{590,595,598,600,602,605,610}`（`walkforward_prereg_v2_20261109.md` §5.1/§6.1）。`backtest.json` 无 `thresholds` 字段时脚本退回 `grid` 笛卡尔网格（18 点 / 6 点邻域），此时结果只能记**粗网格诊断**。**half_year 已用七点产物补齐**（`logs/walkforward_v2_halfyear_7thr/`）：#7 不满足 8/10、#8 −0.066005 不满足、#9 满足 9.4503pp。expanding 的 `logs/walkforward_v2_neighborhood` 有 7 阈值产物，其 #7/#9 正式、#8 因 F8 常数窗口为 `undefined`。`logs/walkforward_v2_halfyear/summary.json` 的 `c7=false`/`c8=−0.116303`/`c9=66.7654pp` 保留为 18 点粗网格诊断。

### 基准口径：声明窗 vs 实际窗
- 每折`backtest.json`同落`benchmark.declared`（判据主比较期）与`benchmark.actual`（诊断）。
- 年化期数统一`len(nav)-1`；策略侧不用engine `annualized_return`。
- **推理模式`require_labels=False`下实际窗=声明窗**。
- **连续账户用`benchmark_strategy_span`（同起止）作主比较**。
- **十折基准累计收益与原始指数 kline 重算逐位相同（2026-11-11）**：与 `backtest.json` `benchmark_declared.cumulative` 逐位一致（+7.84/−4.78/−14.35/−11.02/+8.87/−9.80/−4.00/+11.74/−8.66/+19.37）。
  - **仅验证基准数值与日期窗对齐**；**不等于**独立证明「基准数据无前视」——时间戳语义、运行期读取路径、源数据 PIT 范围未被覆盖。

### 完整日历是主评估口径
- 覆盖声明交易窗，预测名单不依赖未来标签；不因尾部IC正负设额外门槛。

### 交易状态门禁：roster降级为显式假设
- `st_policy="roster"`输出显式假设，`blocking=True`；`formal_execution_gate_passed`恒False。

### 主档行为（含持仓硬约束机制）
- 按当日预测排名优先补足空缺，新买入来自前十名；退出阈值600；买入时现金在本批候选等分，不每日重新等权。
- **持仓≤10 机制**：`occupancy.py` `ExecutionOccupancy` 维护 `positions>0 ∪ locked>0 ∪ unlisted_entitlements.shares>0` 的 code 集合；仅当 `corporate_action_provider is not None` 启用（`runner.py:450`），v2 主档启用（`walkforward_eval.py:722`）。
- 历史缺陷 `6e467d2`（2026-11-06）「未上市送转权益占名额，修复 target 峰值 11 只」。
- `target_size` 双作用：①`buy_band=order_list[:target_size]`；②退出阈值 `target_size+sell_buffer`（对卖出只以**和**起作用）。18 点网格 threshold 互不重复 → **无法分离两效应**。
- 主档无主动择时空仓、无持仓中加仓、缺预测继续持有。
- **资金投放实测（2026-11-11）**：期末 cash 占 NAV 0.065%–18.93%（F4 最高 18.93%、F2 14.96%、F6 10.17%），持仓 8–10 只，单只权重 8.4%–10.7%。仓位规则（W1/W2）在多数折无调整空间。

### 失败折的描述性分类（2026-11-11，仅描述，非因果规律）
十折逐折（test窗/策略累计/基准累计/超额pp）：
```
F1  2020-10-09..2021-03-31  +52.87%  +7.84%   +123.67
F2  2021-04-01..2021-09-30   +0.72%  -4.78%    +10.62
F3  2021-10-08..2022-03-31  -10.84% -14.35%     +6.25
F4  2022-04-01..2022-09-30   +6.59% -11.02%    +33.90
F5  2022-10-10..2023-03-31  +11.59%  +8.87%     +6.18
F6  2023-04-03..2023-09-28   -6.33%  -9.80%     +6.34
F7  2023-10-09..2024-03-29   +6.38%  -4.00%    +21.73
F8  2024-04-01..2024-09-30   +6.92% +11.74%    -10.43
F9  2024-10-08..2025-03-31  +16.28%  -8.66%    +53.70
F10 2025-04-01..2025-09-30   +4.95% +19.37%    -31.07
```
- **#1（绝对<0）只发生在基准下跌半年**：F3/F6（均跑赢基准但绝对亏损）。
- **#2（超额≤0）只发生在基准强涨半年**：F8/F10。这两折是十折中仅有的基准涨幅>10%的半年。
- **从6/10到8/10只需任意2折翻转**（修F3+F6、或F8+F10、或1+1）。**不存在「必须同时修两个方向」的约束**。

### 等权全市场收益重构（2026-11-11，方法已修正）
- 目的：仅测量**市场横截面表现**（等权全市场 vs HS300 的水平差异）。
- **错误方法（已作废）**：20 交易日 block 采样再复利 → F8 得 −14.68%，与 daily 口径 +1.99% 差 16.7pp。原因是 **F8 收益极度集中在最后 5 天**（2024-09-24..09-30，9/30 等权单日 **+11.07%**），block 边界 `2024-08-27→2024-09-26` 截断了 9/27 与 9/30。**block 采样在此类尖峰行情有严重偏差，不得使用**。
- **正确方法（daily 复利、同日交集、close-to-close）**：
  - **F8：等权 +1.99% vs HS300 +11.74% → 差 +9.76pp**
  - **F10：等权 +22.35% vs HS300 +19.37% → 差 −2.98pp**
- **仅此而已**：只是「同一半年里等权横截面与指数的水平差不同」的**横截面描述**。
  - **不得**据此推断「两个失败折成因不同」；
  - **不得**据此声称「F8 是大盘股机制 / 规模机制已验证」。
  - 两项都需要**账户层暴露与反事实**。

### 板块（688 科创板）暴露实测（2026-11-12，half_year 十折，描述性）
- 脚本 `tmp/star_bias.py`/`tmp/star_exposure.py`/`tmp/board_by_fold.py`/`tmp/board_pnl.py`（均在 `tmp/`，未入库）。
- **模型系统性偏好 688**：十折 top-10 中 688 占比均值 **21.5%**（全市场约 9–11%）。逐折倍数：F4 **5.60×**、F7 **4.56×**、F5 2.68×、F10 2.35×、F1 3.95×；F2/F6/F9 低于 1×。
- **F7（最大亏损折 −45.58%）在崩盘窗口 2024-01-22~2024-02-08 内 10 只持仓中 9 只是 688**；`top10 全 688 天数` = 7/118（F4 为 6/124）。该折持仓期市值变化 −250,397，其中 **STAR688 贡献 −231,556（92.5%）**，主板仅 −129。
- **F7 崩盘集中于 2024-01-22~02-08**：单日 −6.64%/−4.84%/−4.83%/ **−10.28%**，随后 V 反 +4.95%/+10.41%（2024 年初小盘流动性危机）。
- **同期板块收益（个股中位数，脚本 `board_by_fold.py`）**：F7 窗 688 **−22.7%** vs 主板 −10.3%（差 −12.3pp）；全体十折 688−主板差：F1 −19.9/F2 +0.4/F3 −13.5/F4 −3.5/F5 +6.6/F6 −11.6/F7 −12.3/F8 −3.2/F9 −1.5/F10 +17.8 pp。
- **关键反证（不得忽略）**：**F4 的 688 超额暴露 +39.4pp（5.60×）却通过（+36.56pp）**；**F1 的 688−主板 差 −19.9pp 却通过（+39.2%）**。→ **单看板块暴露出或单看板块下跌都不足以解释失败**；F7 是唯一「高暴露 × 板块大幅下跌」同时出现的折。这是**描述性共现，不是因果机制**。
- **板块损益口径敏感（2026-11-12 子代理实测，纠正主执行两处错误）**：
  - **`cash_delta` 口径**：F4 STAR688 **−139,530**（688 上**亏钱**，整折仍通过）、F5 **+257,784**（真正靠 688 赚钱的是 **F5**，占该折总损益 63.5%）、F7 −230,283、F10 −27,845。
  - **原「F4 靠 688 赚钱」是错的**；**原「F10 是通过折」也是错的**（F10 年化 +35.25% 但超额 −5.63pp → 未通过）。
  - 首末市值的分解对口径敏感：F7 首末 −231,556 vs `cash_delta` −230,283（差 4,436）；**F10 两口径符号相反**（+56,007 vs −27,845）→ 只能作量级描述。
- 应弃用的表述：不得写「板块暴露是 F7 亏损的原因」「禁配 688 可救 F7」。所示「F1 −19.9pp 是十折**最差**」（次差 F3 −13.5）。
- **F7 的 `max_drawdown=45.16%` 是十折唯一 40% 级**（其余失败折 26.41/15.81/12.48）。
- 既有文档线索：`docs/research/d0_f56_rootcause_20261107.md` §4.1 可修表（**不是末行**，其后还有「现金拖累」「成本/滑点」两行）已列「科创板超配」为**可修（中等）**，要求「先验证板块约束在八折上的整体影响」——**从未执行**；注意该文说的是 **D0 折集的 F7（赚钱）**，与 v2 half_year 的 F7（巨亏）方向相反，**不可混用**。
- **与行业方案的关键区别**：板块（688/300/主板）由代码前缀决定，**无 PIT 问题、无前视风险**；不受 `NEXT_EXPERIMENT_PLAN.md` §6.0 行业 PIT 门禁阻塞。
- **`buy_eligible_lookup` 无法单独实现板块上限（2026-11-12 实测）**：`_resolve_lookup(value, trading_date, name)`（`target_strategy.py:103-122`）**只给交易日、无账户状态**，返回 `frozenset`；而「688 ≤ 3 只」依赖持仓。实测拦截差异：静态名单（band 内只允许前 3 只 688）十折拦 **16/138**（F7 仅 1/14）；持仓相关口径拦 **60/138**（F7 10/14）。
  - **G1** `target_strategy.py:420-489` 无板块概念 → 需子类覆写 `_buy_orders`。
  - **G2** `walkforward_eval.py:841-856` 的 `backtest_fold` **不接受** `strategy_factory`；`:1041-1047` 网格循环无板块参数 → 需加 `board_cap` 参数。
  - **G3** `backtest.json`（`:1097-1143`）不落 `config_hash`、无板块字段 → 需 sidecar。
  - **G4** rolling 行无注入点（`:981-982`、`:1067-1071`）→ rolling 在 B1/B2 仍为基线行为。
  - **G6（实现级）**：`_buy_orders` 一次性产出当日买单、次日开盘成交 → 必须批内维护「已持688 + 本批已加入688」。实测反例：F7 首个执行日 2023-10-10 空仓建仓，同日成交 4 笔 688。
  - **G7（语义级）**：上限分母必须是 `_MAX_HOLDINGS=10`，**不能用当日实际持仓数**（十折实测最低持仓可到 **1**，F8 缓冲段）→ 冻结为**绝对只数**（B1=3 / B2=2），非百分比。
  - `run_cnn_backtest` **可以**接收 `buy_eligible_lookup`（`runner.py:306`），`_run_fold_backtest` 也透传（`:698-732`）→ **原先假设的 runner 缺口不存在**。
- 方案 note `docs/agent/note/proposed/feature/2026-11-12-board-exposure-cap-plan.md`（**519 行**，merge `900debe`）。

### 板块上限账户层十折实测（2026-11-12，**B1=688≤3，与 B0 同为 6/10**）
- 能力已合 main（`841892e` 所在 merge）：`BoardCapTargetStrategy`（`target_strategy.py:493-577`）+ `--board-cap`/`--board-prefix` CLI + `arm_identity.json` sidecar + 16 项单测；`board_cap=None` 零漂移（`backtest.json` 2413 叶键仅 `preds` 路径 1 处差异，属 CLI 回显）。
- 产物 `logs/walkforward_v2_halfyear_boardcap3/F1..F10/`，台账 `tmp/boardcap3_ledger.tsv` **10 折全 `exit=0`**（F1 22:37:43 → F10 23:32:05）；`arm_identity` **10/10 `board_cap=3`**。
- **逐折 Δexcess（B1−B0）**：F1 +0.42 / F2 0.00 / F3 **+2.20** / F4 **+4.53** / **F5 −41.75** / F6 +1.56 / **F7 +11.18** / F8 −2.92 / F9 −3.43 / F10 −4.27 pp。
- **B0=6/10、B1=6/10，无任何折翻转**；十折合计 Δexcess = **−32.48pp（净负）**。
- **F3 的超额翻正**（−0.36 → +1.84pp）但**年化仍 −25.38%**，#1 不过。
- **F7 改善最大（+11.18pp，−45.58% → −34.39%）但仍失败**；**F5 恶化最大（−41.75pp，+101.12% → +59.37%）仍通过**。
- **⟹ 在冻结参数（`thresholds=600`/`target_size=100`/`sell_buffer=500`）下，688≤3 不改变联合通过数**；这是继「降 beta 零和」后**第二个零和约束**。
- **边界**：单参数点（未做 cap 网格）；`min_edge=0` 故尾部门槛未受影响；`backtest.json` 顶层无 `board_cap` 字段（身份只在 `arm_identity.json`），而 `summarize`/`halfyear_preflight`/`v2_pipeline` **均不读 sidecar**（grep 实测）→ 该根跑 `--summary` 会得到不带臂标注的汇总，**不得当基线**。
- 产物身份注意：`F7` 曾出现 **22:37:16**（早于启动器 22:37:43）的手工单折冒烟遗留件，已隔离到 `tmp/boardcap3_quarantine/`；主执行在仅 5/10 时误跑的 `summary.json` 同样已隔离（`#4 2/5`）。说明见 `tmp/boardcap3_identity_note.md`。

### 板块上限（688≤3 只/日）信号层近似诊断（2026-11-12，**仅信号层，不作可修/不可修结论**）
- 脚本 `tmp/board_cap_signal.py`（预测层）+ `tmp/board_cap_realized.py`（实现层）。**只读 preds 的每日候选替换**，非账户回测。
- 规则：每日 top-10 中 688 限制 ≤3 只，被挤掉的与替补的逐股比较 `exp_ret` / `true_ret` 均值。
- **预测层：每一折都降分**（差 −0.0018 ~ −0.0180），因 688 预测分本就更高。
- **`true_ret` 均值差（替补−被挤掉688）**：F1 +0.0349 / F3 +0.0421 / F4 +0.0228 / F5 +0.0086 / F6 +0.0533 / F9 +0.0493 / F10 +0.0056；**F7 −0.0123**、**F8 −0.0220**。
- **严格边界（巡检 2026-11-12 收窄，必须遵守）**：
  - 该结果**只支持「已采样候选替换的前向标签均值差」**，**不是**账户反事实。退出规则、持有路径、整手约束、现金分配、T+1、名单顺序都可能改变结果。
  - `true_ret` 是 **excess** 标签、相邻日**重叠**（horizon=10）、停牌/退市**缺标签**——这些口径缺陷同样适用。
  - **不得**写「板块上限不能救 F7」「反而使 F7/F8 更差」「F7 亏损不能归因于选错板块」——这些是**账户层结论**，本诊断未测。
  - **可写**：「信号层近似下，F7/F8 的替补候选 `true_ret` 均值低于被挤掉的 688；**账户层未测**，不作可修/不可修结论。」
- 方案 note `docs/agent/note/proposed/feature/2026-11-12-board-exposure-cap-plan.md` 已同步该收窄。



### F10 账户层 beta 实测（2026-11-11，符号矛盾，不得作机制结论）
- 数据：`D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\nav.jsonl`（126 天，A 臂 = v2 主档 F10）。
- 对齐 HS300 后 125 个日收益对：
  - **全样本 OLS：beta = 1.1306，alpha = −0.114%/日（年化约 −27.6%），R² = 0.4986**
  - **滚动 20 日：mean beta = 0.6679，mean alpha = +0.039%/日**（在全样本均值 beta 下为 −0.046%/日）
- **两种估计给出不同符号** → **只记录"估计不一致"，不作机制解释**。全样本 OLS 与滚动窗口 alpha 是**不同统计量/不同估计范围**（样本权重、窗口长度均不同），单凭符号差不证明「beta 真实随时间不稳定」——估计噪声亦可产生该差异。
- **结论边界**：F10 相对表现差（gap −14.42pp）是事实；**「负 alpha」归因不稳健**，依赖 beta 估计方式。**不得**写「F10 是高 beta + 负 alpha」，**不得**据此否定仓位/择时路径，也**不得**声称「beta 随时间不稳定」。
- 策略日收益 sd 1.5743% vs HS300 0.9833%（波动更高，此项为直接观测，不依赖 beta 模型）。

### 跨 seed 预测集成的信号层结果（2026-11-11，仅信号层，非回测）
- F10 四个变体（v2_s42 / s123 / s2024 / M10-D50）`exp_ret` 对齐取均值再排 top-10。
- **非重叠采样（stride=10）才是有效口径**：F10 仅 12 个独立窗口、F1 仅 11 个。
- F10 全变体集成 top-10 超额 −1.2063% → **+0.1644%**（Δ +1.37pp，75% 样本变好，**n=12**）。
- F1 三 seed 集成 +5.6383% → **+6.4869%**（Δ +0.85pp，n=11）。
- **逐日重叠采样无效**：horizon=10 时相邻日共享 9/10 窗口，`sum = n × mean` 是恒等变形，**没有账户累计收益解释**，**不作倍数陈述**，不用于任何结论。
- 边界：信号层，无账户路径/费用/T+1/持仓上限；候选 top-10 ≠ 实际持仓。

### 分批族：预注册 §8.2 是真实权威来源（2026-11-12 核实，重要纠错）
- **权威文档是 `docs/research/walkforward_prereg_20261101.md` §8**（不是 `walkforward_prereg_v2_20261109.md`，后者止于 §5.2 且无分批内容）。**2026-11-01 冻结，先于任何分批收益数字**。
- **§8.2 网格 = 19 次运行 = 16 分批 + 3 外部对照**，`build_grid()` 实跑可复现：
  - A 档主族 12：`N∈{2,3}` × `k∈{1,3}` × `w∈{equal,front,back}`；固定 `entry_band=10`、**`exit_rank=20`**、`continuity=off`、`exit_tranches=1`
  - B 档一阶扰动 3：`B_continuity`(cont=on) / `B_exit2`(exit_t=2, k_exit=3) / `B_exit_rank10`(exit_rank=10)
  - C 档退化对照 1：`C_batch1_n1`（N=1, band=10, exit_rank=20, 全卖）
  - 外部对照 3：`target 100/500`、`target 100/0`、`rolling topn=10`
- **冻结参数（16 点全同，实测）**：`entry_band=10`、**`exit_rank=20`**、**`cash_reserve=0.005`**（§8.3 L229「可用现金 × 0.995」）、`max_holdings=10`、`lot_size=100`、`k_exit=3`。
- **主参数事先指定 `A_N3_k3_equal`**（N=3、k=3、等权、无连续性、全卖、band 10、exit_rank 20）。
- **§8.7 唯一实现 `scripts/research/staged_policy_sweep.py`**：`build_grid()` / `run_staged_fold()` / `summarize_fold()` / `--summary`；产物 `logs/walkforward/{fold}/staged_backtest.json`。**分批族走独立 sweep 路径，不经过 `walkforward_eval`，不需要 `strategy_factory` 接线**。
- **§8.4 追加判据第 11–13 条**：⑪必须与 3 个外部对照 + `C_batch1_n1` 并列报告（只报分批视为未完成）；⑫`annualized_return<0` 即 FAIL，**不因 excess>0 放宽**；⑬主参数一阶邻域 = `A_N2_k3_equal` 与 `A_N3_k1_equal`，要求同号/极差≤15pp/Spearman≥0.5。
- **通过口径（§8.4 L260）**：分批族要替代 §4 主参数，须同时满足 §5.1/§5.2/§5.4 全部十条 + 第 11–13 条；**仅「某折超额更高」不构成通过**。
- **`exit_rank=20` ≠ target 主档 `threshold=600`**：前者「排名>20 即退出」，后者「排名>600 才卖」，**不同策略，不可互相替代或直接比优劣**。

### 分批四臂映射（2026-11-12 note `929a8fa`，待评审）
- note `docs/agent/note/proposed/feature/2026-11-12-batched-arms-freeze.md`（184 行）。
- **映射裁决**：A=外部对照 `target 100/500`（在网格内）；B=`A_N3_k3_equal`（在网格内，主参数）；D=`B_exit2`（在网格内）；**C（只分批卖）§8.2 无对应点** → 若跑须标为**网格外新增点**（`C_exit2_n1`），理由：`B_exit2` 只测「分批买+分批卖」组合，无法分离「分批卖」单独作用。
- **A ≠ `C_batch1_n1`**：A 走 `target_strategy`（threshold=600）→ `backtest.json`；`C_batch1_n1` 走 `BatchedOrderStrategy`（exit_rank=20）→ `staged_backtest.json`。§8.4 第 11 条要求两者**并列**，非二选一。
- **待裁决**：C 臂是否作为网格外新增点；跑 A/B/D 三点还是全 19 次。
- **教训（我犯过）**：曾误 grep `walkforward_prereg_v2_20261109.md` 得出「预注册无 §8.2」的错误结论，并写入 note（已 `git revert 20839c4` 重写为 `929a8fa`）。**分批族查预注册必须查 `walkforward_prereg_20261101.md`**。

### 分批买入/卖出策略（2026-11-11）
- 提案`docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md`（679 行）。
- 四臂：A=v2主档原样/B=只分批买/C=只分批卖/D=两者。状态机由成交回报驱动，幂等键`event_id/sequence_no`。
- 第一门（退化逐日逐笔复现）F10单折B臂vsA臂已通过。代码已合main（`21ed2b1`），**未新增实验门通过**。

### 引擎事实：同日卖出回款**可以**用于同日买入（2026-11-12 源码实测，重要）
- `backtest_core/engine/account.py` `apply_sell` 成交分支：`available_cash=state.available_cash + net`（`net = amount − total_fee`）→ **卖出立即增加可用现金**。
- `backtest_core/engine/account_runner.py` 批量执行函数 docstring 原文：「执行一批已排程订单：**固定先卖后买（引擎不变量）**」；代码 `sells=[...SELL]; buys=[...BUY]; ordered=(*sells,*buys)`。
- **⟹ 「当日卖出回款 → 当日买入」在引擎里可行，不是物理不可能。**
- 若某实验选择「不把同日卖单预计回款计入买入预算」，那是**保守策略选择**（卖单可能被拒/跌停/停牌/整手 0），必须作为冻结参数显式记录（如 `rebalance_use_same_day_proceeds=False`），**不得**写成「引擎不允许」。
- `AccountView.available_cash` 已排除待成交卖单冻结与 T+1 锁定（`account_runner.py` 每日开盘前解锁 T+1 并释放 `pending_cash`）。

### 税务口径：能力、守卫与已修缺陷（2026-11-12 合入 main `724f7de`）
- **⚠ 税率优化的上界证明（2026-11-12 实算，重要）**：即使股息税为 **0%**（最乐观，gross 全额到账），失败折仍全部失败：
  | 折 | 当前年化 | 0% 税下年化 | Δpp |
  |---|---:|---:|---:|
  | F1 | 39.22% | 39.32% | +0.11 |
  | F2 | 69.75% | 75.74% | **+5.99** |
  | F3 | −27.57% | −27.57% | 0 |
  | F4 | 16.03% | 18.08% | +2.05 |
  | F5 | 101.12% | 101.12% | 0 |
  | **F6** | −24.21% | **−22.70%** | +1.51 |
  | F7 | −45.58% | −45.58% | 0 |
  | F8 | 36.50% | 38.28% | +1.78 |
  | F9 | 20.58% | 21.21% | +0.63 |
  | F10 | 35.25% | 35.55% | +0.30 |
  **⟹ 在「固定交易路径的静态/事后扣税口径」下，税后精确化不改变 6/10 判定**（F3/F6/F7/F10 在 0% 税下仍全失败）。**持股期差异税率精确化不能提升联合通过数**——它只影响「正式 #1 是否实现」这一独立问题。
  - **限定（必须保留）**：上述只说明**在现有 pretax 交易路径上**加税不改变判定。真实税务会改变可用现金 → 可能改变买入路径 → 可能带来新的成交差异，**理论上不能排除路径变化的二阶效应**（虽按 F1/F2 的 20% stress 实测幅度极小：F1 −0.16pp、F2 −1.72pp，且无折翻转）。**不得**把二阶路径效应说成确定不存在。
- **CLI**：`--dividend-tax-policy {pretax,cash_dividend_20pct_stress}`（`cc638d5`），默认 `pretax` 零漂移；`DEFAULT_DIVIDEND_TAX_POLICY="pretax"`、`DEFAULT_PRIMARY_THRESHOLD=600`。
- **组合守卫**（`be07736`+`c053233`→`bb75e8f`）：`adjusted`+非默认税口径**早拒绝**；非默认+`corporate_actions=False` **早拒绝**（预扣唯一载体）。`corporate_actions=False` 在 9 个生产调用点不可达（`backtest_fold` 硬编码 True），属纵深防御。
- **summary/CLI 一致性**（`f3808ef`/`7c42673`/`b22d6e6`→`483e8fa`）：
  - `summarize()` 新增 `_resolve_fold_tax_policy`：**双向校验**顶层 `dividend_tax_policy` 与 `execution.actions.dividend_tax_status`，矛盾 raise；各折口径不一致（混根）**在算判据前 fail-closed**；summary 追加 4 个税 metadata 键（既有字段逐位不变）。
  - `_assert_tax_policy_writable` 升为**三道** fail-closed：新增「根内任一折口径与请求不符 → 拒绝」。
  - CLI `--dividend-tax-policy` 默认改 **`None`**：`--summary` 不传=不断言、显式传=断言（**CLI 不得覆盖产物来源**）；`--backtest` 用 `or DEFAULT` 兜底，历史行为不变。
  - `tax_note` 仅非默认口径被覆盖为压力情景文案；默认 pretax 逐字不动。
- **helper 阻断**（`145de05`→`724f7de`）：
  - `halfyear_preflight`：`tax_conflict_folds`（自相矛盾）与**未知口径**（`KNOWN_DIVIDEND_TAX_POLICIES` 外）进入 `blocking` → `book_proxy_joint_ok=False`、结论「不可判定」；CLI 退出码改为 `1 if blocking`（原先税阻断仍退 0）。
  - **`uniform-unknown` 是独立 fail-open 洞**：十折同取同一未知值时 `mixed=False`，旧代码直接给 `joint_ok=True`。
  - `v2_pipeline`：新增 `_check_cross_root_tax_consistency`，两根税口径不一致 → raise（verdict 只有一份税标却同时承载两根判据）；同根不同口径视为自相矛盾同样 raise、同根同口径不误报。原测试 `test_verdict_transcribes_tax_identity_from_summary` 曾锁定混语义行为，已改写。
- **残留未收紧**：`undeclared`（十折都缺税字段）仍不阻断；verdict 的 `_source`/`_per_fold`/`_assumed_default_folds` 仍取 `pre_summary`（policy 一致但 source 不同时披露字段来自 pre）。
- **仅 20% 固定压力情景，不是 objective 的「税后真实资金预算」**：未实现持股期差异税率、延迟追扣、现金税二次效应。`dividend_tax_policy_implemented=none`。**不关闭正式 #1。**
- 测试：`tests/unit/scripts` 三套件 **122 项 OK**（v2_pipeline 60 / halfyear_preflight 22 / tax_policy 40）。

### 十折策略 beta/alpha 分解（2026-11-12，只读 ledger + HS300 日收益，重要）
- 脚本 `tmp/fold_beta.py` / `tmp/beta_counterfactual.py` / `tmp/beta_sweep.py`（均在 `tmp/`，未入库）。
- 数据：`logs/walkforward_v2_halfyear_ledger/F*/ledger.jsonl` 的 snapshot 市值 → 日收益；基准 `Z:/prd/kline_index/day/000300.SH.parquet`（2013-01-04~2026-10-19，3346 行）。
- **逐折 OLS（策略日收益 ~ 基准日收益）**：
  | 折 | n | beta | alpha(日) | R² | 判定 |
  |---|---:|---:|---:|---:|---|
  | F1 | 121 | 0.461 | +0.100% | 0.110 | 过 |
  | F2 | 127 | 0.476 | +0.238% | 0.124 | 过 |
  | F3 | 122 | 0.694 | −0.051% | 0.229 | 否 |
  | F4 | 127 | 1.084 | +0.156% | 0.345 | 过 |
  | F5 | 122 | 0.674 | +0.243% | 0.280 | 过 |
  | F6 | 126 | 0.600 | −0.064% | 0.229 | 否 |
  | **F7** | 121 | **1.506** | **−0.177%** | 0.310 | 否 |
  | F8 | 126 | 0.927 | +0.127% | 0.354 | 过 |
  | F9 | 121 | 0.410 | +0.085% | 0.214 | 过 |
  | F10 | 129 | 1.113 | −0.016% | 0.444 | 否 |
  - **合并（pooled n=1242）：beta 0.764、alpha +0.067%/日（年化约 +17.6%）、R² 0.246**。
  - **alpha 与判定完美分离（10/10）**：alpha>0 的 6 折全部通过、alpha≤0 的 4 折全部失败。**beta 无此性质**（beta≤1.0 有 5/7 过，beta>1.0 有 1/3 过）。
  - **推翻「满仓 beta≈1」的先前猜测**：实际 beta 均值仅 0.76，且 beta 不判别成败。
  - **alpha(日) 与 `primary.target.excess` 相关系数 0.943**（高度相关但非恒等；F4 alpha 年化 +45.8% vs 超额 +36.56pp，F10 alpha −3.8% vs 超额 −5.63pp 但 annual +35.25%）。
- **反事实（把日收益改为 alpha + target_beta×指数，保留各折自身 alpha；真实日序列重算，非近似）**：
  - beta=0 时纯 alpha 表现：F3 **+13.48pp**、F6 **+3.00pp**（**纯 alpha 为正**）；F7 **−28.31pp**、F10 **−40.70pp**（**纯 alpha 深度为负**）。
  - 但**全十折统一降 beta，联合通过数恒为 6/10**：beta ∈ {1.0, 0.7, 0.5, 0.3, 0.2, 0.0} 每档 pass 均为 6/10，失败折随档位变成 F3/F6/F7/F1——**F1 靠 beta 赚钱，降 beta 会把它打掉**。
  - **⟹ beta 调整是零和的，不能改善联合通过数。**（单独看 F3/F6 会得出「beta 能救」的片面结论，全十折扫描否证之。）
  - **边界**：这是对 NAV 日收益的**加权重构**，不是可执行策略（未实现真实减仓/对冲/择时）；且 alpha/beta 由同一段数据拟合，含估计噪声。**不得**据此声称「降 beta 可提升策略」，只能说「在该重构下联合通过数不变」。
- **F7/F10 是 alpha 问题（选股本身错），F3/F6 是 beta 拖累**——但两类都无法靠调整 beta 统一解决。

### 十折 top10/bottom10 spread 诊断（2026-11-12，信号层，只读 preds）
- 脚本 `tmp/spread_diag.py`（未入库）。逐日 `exp_ret` 排序取 top10/bottom10，比其 `true_ret` 均值。
- 结果（top10 / bottom10 / spread_pp / 全市场均值 / 判定）：
  | 折 | top10 | bottom10 | spread | all | 判定 |
  |---|---:|---:|---:|---:|---|
  | F1 | +2.9583% | −5.2260% | **+8.1843** | +0.0083% | 过 |
  | F2 | −0.1544% | −1.0086% | +0.8541 | +0.0303% | 过 |
  | F3 | −0.6378% | −4.0494% | +3.4117 | +0.0119% | 否 |
  | F4 | +1.6478% | −5.7983% | +7.4461 | −0.0126% | 过 |
  | F5 | +1.3052% | −5.1395% | +6.4447 | −0.0010% | 过 |
  | F6 | +0.4129% | −3.1834% | +3.5963 | +0.0034% | 否 |
  | F7 | −0.5684% | −4.5281% | **+3.9597** | +0.0105% | 否 |
  | F8 | +0.9420% | −2.4805% | +3.4225 | +0.0034% | 过 |
  | F9 | +0.2236% | −4.9969% | +5.2205 | +0.0095% | 过 |
  | F10 | −0.2530% | +0.0213% | **−0.2743** | +0.0029% | 否 |
- **两类失败的区分**：
  - **F10 是唯一 spread 为负的折**（−0.27pp）→ 排序方向在该折失效；负 spread 集中在少数天（2025-04-29 −31.32pp、07-16 −28.83、04-30 −28.66、07-14 −28.56、05-06 −21.55、05-07 −21.22），这些天 bottom10 大涨 +14%~+27% 而 top10 下跌（小盘暴涨日）。
  - **F3/F6/F7 的 spread 为正（+3.41/+3.60/+3.96）**，即**排序方向有效**，但这些折 top10 的**绝对 `true_ret` 水平低/为负**（−0.64%/+0.41%/−0.57%）→ 被市场整体拖累，不是排序失效。
- **边界**：`true_ret` 是 **excess** 刻度（已扣当日截面均值）；相邻日重叠（horizon=10）；停牌/退市缺标签。**信号层描述，非账户反事实**（无 T+1/费用/持仓路径/整手）。**不得**据此声称「反转 F10 可救」或「F7 不是选股问题」。

### 减少持仓数（N<10）信号层否证（2026-11-12）
- `_MAX_HOLDINGS = 10` 在 `target_strategy.py` 中是**硬编码常量**；18 点网格的 `target_size` 是**候选带宽**（`buy_band=order_list[:target_size]`），**不是持仓数** → 「持仓数 < 10」此前**从未被测**。
- 信号层预检（逐日取 `exp_ret` 排序前 N 的 `true_ret` 均值）：
  | 折 | N=10 | N=7 | N=5 | N=3 | 判定 |
  |---|---:|---:|---:|---:|---|
  | F1 | +2.9583% | +3.1652% | +2.5666% | +2.8142% | 过 |
  | F3 | −0.6378% | −0.6097% | −0.9802% | **−1.4929%** | 否 |
  | F4 | +1.6478% | +2.0886% | +3.0465% | +3.2749% | 过 |
  | F5 | +1.3052% | +1.1177% | +1.0508% | +0.7270% | 过 |
  | F6 | +0.4129% | +0.3995% | +0.4169% | +0.5044% | 否 |
  | F7 | −0.5684% | −0.8077% | −0.9374% | **−0.9154%** | 否 |
  | F8 | +0.9420% | +1.0521% | +1.0752% | +1.1116% | 过 |
  | F9 | +0.2236% | +0.5636% | +1.0731% | +1.0329% | 过 |
  | F10 | −0.2530% | −0.1231% | −0.4407% | **−1.1919%** | 否 |
- **`fail_both` 三折 F3/F7/F10 在 N=3 时全部更差**（−1.49/−0.92/−1.19 vs N=10 的 −0.64/−0.57/−0.25）；**减少持仓数 = 更集中 = 放大错误**。
- 原因之一：**板块集中加剧**——F7 的 688 占比 N=10 51.0% → N=5 54.4% → N=3 **56.5%**；F10 26.8% → 31.2%。
- **边界**：同上是信号层近似（excess 刻度/重叠/缺标签），**非账户回测**；不排除账户层结果不同（整手/现金/退出规则）。

### 折内 alpha 稳定性（2026-11-12，负面证据，重要）
- 把每折 ledger 日收益对半切，分别回归 `strategy_ret ~ index_ret`：
  | 折 | beta | alpha 前半 | alpha 后半 | 同号? |
  |---|---:|---:|---:|---|
  | F1 | 0.46 | **−0.136%** | +0.217% | **否** |
  | F2 | 0.48 | +0.130% | +0.350% | 是 |
  | F3 | 0.69 | +0.105% | −0.174% | **否** |
  | F4 | 1.08 | +0.150% | +0.186% | 是 |
  | F5 | 0.67 | +0.463% | +0.031% | 是 |
  | F6 | 0.60 | −0.007% | −0.118% | 是 |
  | F7 | 1.51 | +0.026% | **−0.436%** | **否** |
  | F8 | 0.93 | +0.092% | +0.185% | 是 |
  | F9 | 0.41 | +0.368% | **−0.190%** | **否** |
  | F10 | 1.11 | +0.040% | +0.016% | 是 |
- **4/10 折的 alpha 前后半窗不同号**（F1/F3/F7/F9）。其中 **F1、F9 是「通过的折」**：F1 前半 alpha 为负、F9 后半转负。
- **⟹ 「通过」的成因在折内也不稳定**；6/10 这一计数不含「通过是否稳健」的信息。**不得**据此称策略在某折「有稳定 alpha」。
- **边界**：半窗各约 60 个交易日，alpha 估计噪声大；不同号可能源于噪声而非真实机制变化。**只陈述观测，不作机制断言**。

### 运行纪律（2026-11-09/11确立）
- 训练启动直接调用`.venv\Scripts\python.exe`，**禁用`uv run`**。
- 后台托管用 `tmp/v2_train_guard.py` 的 `O_EXCL` 文件锁；`ProbeResult ok=False` 永不当dead重启。
- worktree合入前 `git diff <base>..HEAD -- <file>` 逐段核对+能力保留清单+main重跑验证。
- 并行写隔离：编码任务在独立worktree，主工作区只读核实与合并。
- **退出码铁律**：只能来自持有子进程对象的启动器（`Start-Process -PassThru`→`$p.ExitCode`）；等待方只读台账、禁止补写0。
- **`Get-Process -Id <launcher>` 的 CPU=0 不等于卡死（2026-11-11 实证）**：`.venv\Scripts\python.exe` 是 launcher 外壳（rss≈4MB、cpu=0），真实工作进程是其派生的 uv python 子进程（rss 1.1GB、cpu 490s）。判活须扫全部 python 进程并用 cmdline 匹配。
- 资源门 fail-closed；真实重跑由主执行统一排期。
- **删除worktree前必须归档gitignored产物**。
- **模型权重不是「可再生＝可丢弃」（2026-11-11 巡检确立）**：`best_model.pth` 必须**优先纳入归档**（SHA+字节数+variant/fold/seed/overrides/best_epoch 映射）。**「有重跑命令」不证明能逐位复原 checkpoint**——当前 main 相对 v2 指纹有 3 文件漂移、CUDA/硬件非确定性未排除；且网格 1 六项扰动已表明「重训差异本身是重要变量」（同 seed42 同 F1，仅 dropout 0.3→0.5 即把 excess 从 +123.67pp 打到 −21.17pp）。若未复制，必须保留源模型并在 MANIFEST 写明「**未归档但源模型保留、重训逐位可恢复未验证**」，**清理前必须先复制**。不得写「可再生等同可丢弃」。

### 低 beta 标签口径诊断（H1 不成立）
- 已合main（`d272abe`）。Δexcess = F3 −3.32pp / F8 −43.12pp / F10 +30.53pp；F8/F10 的 excess_absolute 均未转正；联合 A=0/3、B=0/3。
- **A组三折0 ULP复现**（preds SHA256逐字节相同、backtest与逐epoch全0 ULP）——这是 `walkforward_train.py` `excess` 默认路径未变的关键证据。
- 禁止写「beta是根因」「市场中性」。证据归档 `D:\code\cnn_evidence\beta_diag_20261111\`（107文件/487MB）。

### RankIC口径边界
- `label_mode` 不影响 v2 val RankIC 的理论可比性（同日去均值是常数移位，不改秩）；但 float32 舍入可能新建/合并并列，`rank_ic` 是序位秩，可产生 ULP 级差异。

### 跨seed选股重合度（信号层描述）
- 完整日历逐日直接计数集合交集：F10三对seed日均重合0.0079/0.0952/0.2698只；F1两seed 2.0678只。
- **信号层描述，不涉及账户路径；候选top-10≠真实持仓/成交；IC与重合度不能互推。**

### 代码指纹漂移现状（2026-11-11，已合main `8160e50`）
- 当前main相对v2冻结指纹（`git_head=10c57e7`、`git_dirty=true`）有**3个文件内容级漂移**：
  - `walkforward_train.py`（+49/−4）：`--label_mode`（默认excess）+ 模型层参覆盖（默认None）+ `apply_model_overrides`。引入 `6cc3223`、`2aadb5d`。
  - `walkforward_eval.py`（+140/−29）：#8平均秩+缺折语义。引入 `fd82a3f`、`520a9fd`。
  - `v2_pipeline.py`（+3）：`detail is None` → 打印`undefined`。引入 `fd82a3f`。
- **CRLF 伪漂移**：全新worktree上 `diff_fingerprint` 会额外报 `walkforward_folds_v2.py`/`st_filter.py`；`\r\n→\n` 归一后 SHA256 逐位相同。
- 快照内 `walkforward_eval.py` 的 hash 不对应任何已提交 blob（13提交 raw+LF+CRLF 全试）→ **不可复原**。
- **不主张当前main能逐位复现v2产物，也不主张漂移无害。**

## 关键数据事实

### D0数据版本
- `DEFAULT_PARQUET`=`Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`（12,404,539行×70列，4,668,433,077B，`kline_time` 2013-01-04..2026-09-30）。

### 特征维数
- 默认 **F=80**=52 raw（P18+R16+N12+G6）+1共享`g9_observed_mask`+16`cs_*`+11`mkt_*`

### 三只退市股
- 002089.SZ新海宜、600766.SH园城黄金、000982.SZ中银绒业。买入rank 1/1/4，持有期未退出→退市后锁仓至期末。

### 逐折标签缺失结构（2026-11-11 实测，重要）
- **每折末尾恰好 11 个交易日全市场 `true_ret` 均为 NaN**（horizon=10，标签需 `open[t+11]`）：
  F1 2021-03-17..03-31 / F2 2021-09-14..09-30 / F3 2022-03-17..03-31 / F4 2022-09-16..09-30 /
  F5 2023-03-17..03-31 / F6 2023-09-14..09-28 / F7 2024-03-15..03-29 / F8 2024-09-12..09-30 /
  F9 2025-03-17..03-31 / F10 2025-09-16..09-30
- top-10 的 NaN slot 里 **110（=11×10）是机械常数**，与停牌/退市无关，也**不是**随机期望。
- F8 top-10 NaN slot 总计169 = 尾窗110 + **有标签日59**。F10/F1 有标签日为 0。
- **F8 那 59 个机制已逐条验证（59/59）**：全部满足「该 code 自身 kline 在当日之后 ≤11 个交易日内终止」→ 前向标签窗口越过该股价格序列末端。
  - 002089.SZ 11 / 000971.SZ 11 / 600277.SH 11 / 600766.SH 11 / 002435.SZ 11 / 000982.SZ 4
  - slot 日 `是否ST=1`：000971、600277、002435；无 `history_status`：002089、600766、000982
- **`true_ret`=NaN ≠ 停牌/退市**。**不得**用 `exp_ret` 分位中位数≈0.5 证明「完全随机」或排除头部偏好（中位数描述不了尾部）。

### 源码指纹
- `scripts/research/run_fingerprint.py`：29文件（训练链23/评估链6），`diff_fingerprint` 按链分组，`FINGERPRINT_VERSION="v1"`。

### 超额年际离散度（描述统计）
- **策略−全A等权**十折 mean=+2.73pp、sample sd=**21.6736pp**（n=10）。
- **策略−沪深300**十折 sd n=10=16.5953pp、n=9=11.5513pp。**基准不同，16.59pp 不得用来否定 21.67pp。**

### 数据单位核实（2026-11-11）
- kline 的 `amount/(close×volume) ≈ 1000` → **volume 单位是手（100股）**，`amount` 单位是元。

## v2十折完整结果（core 0.1.3）

### 训练参数
- 训练起点2015-07-01；cap=None（F1 val选参0.106013胜出）；**实际workers=2**（预注册4，16GB限制）。
- val RankIC：F1=0.106013(6)、F2=0.096440(5)、F3=0.064244(8)、F4=0.069573(11)、F5=0.080336(2)、F6=0.149628(3)、F7=0.152247(9)、F8=0.129766(—)、F9=0.102731(4)、F10=0.097498(1)。

### 判据结果（账面代理口径，2026-11-11 更新）
| # | 判据 | 实测 | 结果 |
|---|---|---|---|
| 1 | 单折税后收益≥0 | 账面8/10；20%红利税静态上界下仍8/10 | 8/10（税后真实预算未测） |
| 2 | 单折超额>0 | 8/10（F8−10.43pp、F10−31.07pp） | ❌ |
| 3 | 并集峰值≤10 | **F10单折ledger实测 peak union=10、超限0，但 union==positions 744/744** | 该折关闭；**expanding 折集其余九折无 ledger，不可重建**（half_year 折集十折已补齐，见上文 half_year 节） |
| 4 | **联合≥8/10** | **6/10**（F3/F6/F8/F10） | **❌** |
| 5 | 负超额≤3 | 2折 | ✅ |
| 6 | 剔除最佳折后>0 | +10.80pp | ✅ |
| 7 | 邻域同号 | 10/10折带内同号 | ✅ |
| 8 | 排名一致 | F8常数窗口未定义，正式均值`null`，9折诊断−0.238252 | ❌ |
| 9 | 平台高度 | 最大极差14.69pp≤15pp | ✅ |
| 10 | 因果性 | 审计覆盖19项代码路径 | 待正式宣告 |

### 判据 #3 并集实测（F10 单折，2026-11-11）
- 数据源 `D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\ledger.jsonl`（744行：snapshot 260/submitted 162/terminal 162/fill 160）。A臂身份四指标与v2 F10逐位相同。
- **展开 pre+post 共 1,488 个状态，union 峰值 = 10，union>10 = 0**。
- **关键否定事实**：`locked` 恒为 `positions` 子集（1,488/1,488）；`union != positions` 的事件数 **0/1,488**；`unlisted_entitlements` 跨 1,488 状态求和 3,106 条（pre 侧 1,553 + post 侧 1,553），其中 `shares>0` 仅 12 条，全部 `603737.SH` 且已持有；单状态条目数 min=0 max=22。→ **该 ledger 上并集口径完全等价于 positions 口径**。
- **不得**写「两个额外分量确实非空、非退化」。
- 边界：expanding 折集只有 F10 有 ledger；其余九折无逐笔流水，**不可重建**。快照每日 2 条。
  （**half_year 折集**已另行用 `--write-ledger` 补齐十折逐笔 ledger，见上文 half_year 节「#3 占用并集十折 ledger 实测」。）

### 税后上界（2026-11-11，固定路径静态扣款情景）
- `fee_mode="historical"`，交易成本已扣（逐折 `trade_fees` 2207.41–12704.99 元）。全十折 `withheld_cash_dividends_paid=0.0`、`dividend_tax_status="pretax"`、`dividend_tax_policy_implemented=none`。
- **正确换算**：`after_tax_total = total_return − 0.20*gross_div/nav_baseline` → `after_tax_annual = (1+after_tax_total)^(242/periods) − 1`
- 逐折税后年化：F1 +140.5724% / F2 **+1.038855%** / F3 −20.9666% / F4 +13.3781% / F5 +25.2204% / F6 **−12.817441%** / F7 +13.6383% / F8 +13.708166% / F9 +36.5592% / F10 **+8.984642%**
- **文首占比是毛股息 gross/NAV**：F10 2.044% / F6 1.742% / F8 1.171% / F2 0.983% / F9 0.089%（其 20% 才是税负上界，F10 = 0.4088%）。
- 结论：#1 仍 8/10（F3/F6），#2 仍 8/10，#4 仍 6/10。**只能是「该上界不改变现有账面代理判决」，不是「税后重跑得到6/10」**。
- **未建模**：整手约束、延迟税追扣、现金税改变买入路径、差异化税率。
- **不得**写「税后缺口已闭合」或「缺口只剩某字段」。

### 连续账户
- NAV 1,000,000→1,891,983.02，total +89.20%，annual +13.58%；`benchmark_strategy_span`（同窗1212期）cum +1.17%/annual +0.23% → 累计超额+88.03pp、年化+13.35pp。期末3只 `no_price_history` 占14.60% NAV。折级 `realized_pnl`/`trade_fees` 因 `segment_start` 跨折**不可求和**。

## D0基线
- 半年协议，bs256/w2/lr3e-4；连续账户+33.25%（同窗基准−4.64%）。§5未通过（#4=5/8、#8=0.39164、#9=0.24263）。
- **D0 summary.json覆盖事故**（[2026-11-09]）：语义已恢复但原始字节哈希不可复原。已加写保护。

## 已修复的缺陷
- **core 0.1.3 release_pending_cash ULP**（`5fc7c8e`）。
- **v2 #8并列秩**（`61c9c87`）：`_average_rank`+`_spearman_average_rank`。
- **v2 #8缺折仍给正式均值**（`61c9c87`）：`folds_complete`统一判定+`c8_missing_folds`。
- **D0 #8冻结语义回归**（[2026-11-09]）。
- **连续账户回归**（`818c7f8`）。
- **D0 summary.json写保护**：`FrozenPathWriteError`+`assert_writable`。
- **持仓突破11只**（`6e467d2`）。
- **分批系列**：SELL现金假阳性、对账身份/价格遗漏（`c112a35`）、episode生命周期、重复事件幂等、carry绕过分批退出（`4a819dc`）、身份原语id碰撞（`5e19f06`）、候选证据完整性（`0fcd804`）。
- **资源门fail-open**（`8d51a55`）。
- **网格启动器guard**：按真实退出码判断+fail-closed。
- **主执行自身七处统计/方法错误**（2026-11-11 巡检纠错或自查，已验证并修复文档）：①税后年化单位混用；②误称并集分量非退化；③F8的110误当停牌命中；④「必须同时修两方向」逻辑错误；⑤20日 block 采样算等权全市场收益有严重尖峰偏差；⑥把 `688410.SH` 的除权跳空当持有亏损；⑦F10「负 alpha」归因（beta 估计方式不同则符号相反）。
- **preds_meta 折名字符串阻断溯源**（`2a2c177`）：`identity_protocol` 原先在读取显式 `train_protocol` 之前就因 `fold` 是字符串而 raise，修复后改为「`train_identity`/显式协议优先，仅靠窗口反推时才要求 `fold` 为对象」。
- **c3 并集校验 fail-closed**（`68728b8`）：空 ledger、缺必要 state/bucket、非法/非有限 shares 不再静默返回 peak=0，改为 `validity='empty'/'incomplete'` + 统计量为 None；新增正例负例共 19 项单测。
- **walkforward_eval ledger 透传**（`40c4780`）：`_run_fold_backtest` 新增可选 `ledger_path`/`raw_trades_path` 参数（默认 None 行为不变），`backtest_fold` 新增 `--write-ledger` 开关，primary 主档可落 `ledger.jsonl`；新增 `c3_union_from_ledger.py` 只读校验脚本（11 项单测）。

## 尚未复现/已验证但未关闭的发现

### 参数稳定性（网格1，**6/6 覆盖完成**，2026-11-11）
- **冻结分类规则**（sign_match + |Δexcess| ≤ 10pp）→ stable_same_sign / drifted_same_sign / sign_flipped。**只给计数分解，禁止二值总结论**。
- 预注册 §6.2 完整覆盖 = **6 项**（S10-123/S10-2024/S01-123/S01-2024/M10-D50/M01-D50）；3 项为可选（S08-123/S08-2024/M10-L3），**未执行**，不属必需。
- **6 项覆盖完成 ≠ 参数稳定性通过 ≠ v2 正式验收通过**（#4 仍 6/10）。

| 变体 | 折 | 年化 | 超额pp | Δpp | 分类 | best_epoch | seed | overrides |
|---|---|---|---|---|---:|---:|---|---:|---:|---|
| 基线 | F10 | +9.8111% | −31.0732 | — | — | — | 42 | — |
| 基线 | F1 | +140.5724% | +123.6655 | — | — | — | 42 | — |
| S10-123 | F10 | +67.82% | +26.94 | +58.01 | **sign_flipped** | 12 | 123 | {} |
| S10-2024 | F10 | +20.97% | −19.91 | +11.16 | drifted_same_sign | 5 | 2024 | {} |
| S01-123 | F1 | +171.39% | +154.48 | +30.82 | drifted_same_sign | 3 | 123 | {} |
| S01-2024 | F1 | +129.83% | +112.92 | −10.74 | drifted_same_sign | 5 | 2024 | {} |
| M10-D50 | F10 | +11.45% | −29.44 | +1.64 | **stable_same_sign** | 5 | 42 | {dropout:0.5} |
| **M01-D50** | F1 | **−4.26%** | **−21.17** | **−144.83** | **sign_flipped** | 8 | 42 | {dropout:0.5} |

- **最终计数（n=6）：stable_same_sign=1, drifted_same_sign=3, sign_flipped=2**。全部 peak_holdings=10。
- 全部六变体 train/infer/bt 三阶段**真实 exit=0**（台账 `tmp/grid1_ledger.tsv`）。
- **M01-D50 是最极端项**：同 dropout 0.5，在 F10 几乎无影响（Δ+1.64pp stable），在 F1 把 excess 从 +123.67pp 打到 −21.17pp（Δ−144.83pp flipped）。**同一扰动在两折方向相反**。
- **预注册偏离**：S10-123 训练 200m46s 超预注册 §7.1 参考区间 76–135 min（epochs_run=17、best_epoch=12 早停推迟）；§7.1 已声明时长不构成保证，故非协议违约，已在结果文档 §7 单列。
- **不构成"seed是主导因素/策略不稳健"结论**（描述性冻结分类；n=6 且只覆盖 2 折，不推总体）。

### E组信号层诊断（2026-11-11）
- **E1（UD防御过滤）**：信号层无差异/混合。被过滤股票超额更高（折均+0.591pp vs 保留−0.157pp，9/10折）。**账户层未测。**
- **E2（残差化）**：描述性负向（IC 0.0885→0.0529/0.0653，9/10折下降，F3例外）。
- **E3（组合）**：未测。
- 原始诊断脚本已随worktree清理丢失。

### ST 过滤信号层近似（2026-11-11，**仅近似，非回测**）
- 用 `Z:/prd/quant_data_prd.db` `history_status` 构造禁买集合（`是否ST=1` 或 `是否停牌=1`）：
  - **F8 窗口 2024-04-01..09-30：18,160 个 (code,day) 对**（全年2024：33,055）
  - F8 按 `exp_ret` 排名跳过禁买取 top-10：baseline −0.6674% → filtered −1.2022%，Δ **−0.5349pp**；103/112 天名单变化
- **不得**由此外推账户层结论或解释其机制。**E1 结果不能替代 ST 机制**。也**不得**写成「已排除 ST 过滤路径」。

### F8 分档（decile，112有标签日，**excess 刻度**）
```
F8:  D0 +0.4056%  D1 +0.2827%  ...  D8 -0.2931%  D9 -1.5808%
     D0-全档均值 +0.4020%   top1% +0.0738%
F10: D0 -0.4046%  ...  D9 -0.6588%   D0-均值 -0.4075%  top1% -1.1487%
F1:  D0 +2.0372%  top1% +4.7405%
F9:  D0 -0.1858%  top1% +0.4274%
F6:  D0 +0.6712%  top1% +0.6894%
F3:  D0 -0.3218%  top1% -0.6259%
```
- 全档均值实测 +0.0036%（F8）/+0.0029%（F10），确证 excess 刻度。
- **两表池定义不同**：decile 块 = **both-finite 池**（exp 与 true 同时有限）；§2 top-10 表 = **exp 池**（先按 exp 排名、后剔除 NaN slot）。exp 池 D0 = **+0.4044%**（先排名后剔除；若先剔除再按原桶宽取数会得 +0.4074%，属错误顺序）。两表不可直接相减。
- F8 的 D0 为正而 top-10 为负；但 decile 内同样剔除 NaN 行，**不得**据此断言「信号整体有效、仅尾部偏弱」。

## 未修复的缺陷/待办
- **v2正式验收未通过**：联合账面代理6/10<8/10（expanding 与 half_year 两套协议均 6/10）。
- **half_year 十折 #7/#8/#9 已按预注册七点输入实测**（`logs/walkforward_v2_halfyear_7thr/`，`tmp/halfyear7_ledger.tsv` 十折 `exit=0`）：#7 不满足（8/10 同号，不同号 F3/F10）、#8 不满足（−0.066005）、#9 满足（9.4503pp）。三项均为预注册输入口径值，**不等于**正式执行门禁通过；#9 是「补齐冻结输入后满足」，不是策略改善。#4 6/10 不受影响。`formal_execution_gate` 仍 False。`logs/walkforward_v2_halfyear/summary.json` 的 18 点诊断值保持原样。
- **#10因果性**：覆盖19项代码路径但未正式宣告。
- **判据#3十折并集**：**half_year 十折已用逐笔 ledger 实测**（`logs/walkforward_v2_halfyear_ledger/`，主档 `threshold=600`）：并集峰值 10、超限 0、F4 有 6 个 `union≠positions`（`unlisted_entitlements` 非零 → `300861.SZ 240 股`）。**结构性缺口已解除，但覆盖完整性仍是弱代理**（`validity="ok"` 不代表覆盖全部交易日/事件）。rolling（`top_n`）变体无 ledger，仍未测。
- **税后真实预算/路径重跑**：未做。
- **分批四臂**：第二/三/四门未做；跨fold状态交接未做。
- **网格1**：**6/6 覆盖完成**（结果文档已合入）。
- **E组**：E3未测；原始脚本已丢失。
- **ST过滤器**：已实现但默认关闭。
- **证据清理教训**：删除worktree前必须归档gitignored产物；best_model.pth 属必要原始交付，**不得当可再生删除**（见运行纪律）。
- **代码指纹**：3文件内容级漂移，`walkforward_eval.py`快照不可复原。
- **workers偏离**：预注册4→实际2。
- **不改候选顺序、不增加补位带策略**（仍有效）。
- **原始PIT/税务/ST门禁不因新统计解除。**
- **行业 PIT 未通过**：`industry_constituent` 含 2021 年后纳入/剔除日期，不得用于归因。
- **无干净半年留出窗**：v2 test 覆盖 2020-10..2025-09；2025-10..2025-12 仅 3 个月未测；2026-01..08 已烧；2026-09 不可验收。**任何新验证只能复用这 10 折，存在过拟合风险。**

## 已描述的改进路径（证据等级见各项，**不是"已排除"**）
- **改标签（absolute）**：H1 不成立（三折 A/B 对比，A 组 0 ULP 复现）。
- **E1（UD防御过滤）**：**信号层**无差异/混合。**账户层未测**，不构成账户级排除。
- **E2（规模+流动性残差化）**：**信号层**描述性负向（9/10 折 IC 下降）。**账户层未测**。
- **ST 过滤**：仅**信号层近似**（F8 单折），**不能替代账户层机制验证**，不构成排除。
- **波动率目标仓位**（`docs/research/vol_target_20261104.md`）：D0 八折 + F60（**含财务前视**）——F1 0/48 为正。**限制：非 v2 十折、非 T+1 干净数据，不得直接外推 v2。**
- **`primary.rolling`**：这是 **`top_n` 网格变体**（`walkforward_eval.py` L792-821，`PRIMARY_TOPN=10`），即**交易策略的持仓数变体**，与 `NORMALIZE=rolling`（训练归一化）**无关**。实测 joint **4/10**（新增 F2/F9 annual 转负）。
- **18 点交易参数网格**：见下节——**只排除本 18 个离散配置在冻结 preds 下达 8/10**，不排除其他参数配置、仓位规则、执行规则。

### 18 点网格（**expanding 折集**）：本 18 配置在冻结 preds 下最高 6/10（2026-11-11 实测）
> **范围限定**：本节全部结论只适用 **expanding 折集**（`logs/walkforward_v2_core013_fullcalendar_bt/`）。
> **half_year 折集的上限不同**：`(target_size=100, sell_buffer=0)` 得 **7/10**（失败 F3/F6/F7），为 18 点中最高；
> 主档 `(100,500)` 为 6/10。独立复算 `tmp/verify_grid18.py`，分布：7/10=1 点、6/10=8 点、5/10=6 点、4/10=3 点。
> 该 7/10 **此前从未被报告或记忆记录**（2026-11-12 发现），`docs/research/walkforward_v2_halfyear_results_20261112.md`
> 的 18 点部分只展示 #7/#8/#9 诊断、从未报告各点联合通过数。**不得**把两个上限互換或据此改冻结主参数。
> **`(100,0)` 的 7/10 依赖 F8 退市股陈旧估值**（`stale_mark_count=1`，`002089.SZ` 114,240 元 = 期末 NAV 9.9974%）：
> 归零口径下 F8 年化 +30.29% → **+5.72%**（#1 仍过）、年化超额 +5.66pp → **−18.91pp**（#2 翻负）→ **`(100,0)` 归零也是 6/10**。
> 主档 `(100,500)` 归零为 5/10。**归零换算分母用 `nav_baseline`（1,000,000），不是期末 `nav`**——用 `nav` 会得 +8.65%/−15.98pp（错误）。

`target_size∈{60,80,100,120,150,200}` × `sell_buffer∈{0,200,500}`，每折 18 点，**18 个点全部最高 6/10**。
逐折检查「同一网格点同时满足 #1(annual≥0) 且 #2(excess>0)」：
```
F3 : 0/18   最好点 ts=120 sb=500  annual −17.42%  excess +9.79pp
F6 : 0/18   最好点 ts=60  sb=0    annual  −6.82%  excess +11.69pp
F10: 0/18   最好点 ts=120 sb=200  annual +15.43%  excess −25.46pp
F8 : 2/18   最好点 ts=100 sb=200  annual +30.95%  excess  +6.31pp（两判据同时通过）
```
- **F3/F6/F10 在本 18 点的每一个点上都无法同时通过 #1 与 #2**（逐折 0/18）。
- **F8 通过 2 个点**：`(100,200)` annual +30.95% / excess +6.31pp；`(120,200)` annual +25.23% / excess +0.60pp。两者都在 `sell_buffer=200`。
- **F4 通过 10 个点**，但与 F8 的通过集**交集为空**（实测）：F8 需 `sb=200`；F4 在 `sb=200` 只有 `(150,200)` 通过（annual +2.38%），而 `(100,200)`/`(120,200)` 均失败（annual −5.05% / −0.39%）。
- 因此失败折**身份会变、数量不变**：主档 `(100,500)` 失败集 {F3,F6,F8,F10}；`(100,200)` 失败集 {F3,F4,F6,F10}。都是 6/10。
- **准确结论**：在**本 18 点离散网格**、**冻结 preds**、**既有执行规则**下，10 折联合通过数最高 6/10。**不得**据此称「参数维度已穷尽」「任何参数无解」，也**不得**推出「只改信号才能达标」——仓位设计、执行规则、其他参数区间均**未测**。
- `sell_buffer` 是主导变量但无全局优值：`sb=0` 在 F8/F10 最差（均值 −32.50/−41.82pp），对 F3 恰好 `sb=500` 全正、F6 `sb=200` 较差。
- `target_size` 与 `sell_buffer` 在 `threshold = target_size + sell_buffer` 上**不可分离**（18 点 threshold 互不重复），故不能把差异归因于「买入带宽」或「退出阈值」任一单独机制。

## 因果性审计范围（2026-11-09）
- 19项检查（A1–A3/B4–B7/C8–C11/D12–D14/E15–E16/F17–F19）通过代码路径/探针层面。
- **2026-11-11 新增一项独立验证**：基准 HS300 十折累计收益用原始指数 kline 重算，与 `backtest.json` 逐位相同。
- **局限**：未覆盖源数据PIT、运行时IO追踪、全10折逐折数值。**不得因测试绿而解除ST/行业PIT/税务门禁**。

## 测试与工程基线
- cnn全量 unittest：**1356 tests，0F/10E/40S**（2026-11-08实测）；torch 2.12.0+cu130；RTX 3070 8GB/15.9GB RAM
- backtest-core全量 unittest：**725 tests OK**（0.1.3）；ruff/pyright 0
- `tests/unit/backtest` 的 `test_prefix_attestor`/`test_prefix_ledger_verifier` 两项SHA pin不符**故意保留，禁止修绿**

## 文档归档/证据状态
| 实验 | 归档状态 |
|---|---|
| beta标签诊断 | ✅ `D:\code\cnn_evidence\beta_diag_20261111\`，107文件/487MB，双向0不符 |
| seed_overlap | ✅ `D:\code\cnn_evidence\seed_overlap_20261111\`，27文件/92,682B，25项0不符 |
| **E组** | ❌ 已丢失（未归档即删worktree），不重建冒充原件 |
| **grid1** | ✅ D:\code\cnn_evidence\grid1_20261111\，**102 文件/448.73 MiB**，SHA 双向 100/100 零不符；**含 6 份 best_model.pth（各 45,109,585 B）实复制** |
| grid18 (§7 重算脚本) | ✅ D:\code\cnn_evidence\grid18_s7_20261111\（2 文件 + MANIFEST）|
| **grid18** | ❌ 分析脚本丢失；输入数据在，可重算 |
| 文档死链 | ✅ 未声明死链 40→0 |
| gate1 A臂 ledger | ✅ `D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\` |
| c3diag 临时复算脚本 | `%TEMP%\opencode\c3diag\`，不入库、已删（文档已声明） |
| **ledger_c3 (冒烟+failclosed)** | ✅ `D:\code\cnn_evidence\ledger_c3_20261112\`，12 文件 / 5.43 MB |

## 文档状态（2026-11-11）
| 文档 | 路径 | 状态 |
|---|---|---|
| v2结果报告（含§8.1指纹漂移、§8.2协议缺口、§9） | `docs/research/walkforward_v2_results_20261110.md` | ~730行 |
| 判据#3并集（F10单折） | `docs/research/c3_occupancy_union_20261111.md` | 125行，`80dfe3b` |
| 税后静态上界 | `docs/research/tax_upper_bound_20261111.md` | 82行，`80dfe3b` |
| 未通过折分类+F8标签缺失分解 | `docs/research/failure_mode_split_20261111.md` | 176行，`80dfe3b` |
| 18点参数网格（含§7结构性不可通过节） | `docs/research/grid18_param_stability_20261111.md` | ~525行，`3d371cb` |
| E2残差化 | `docs/research/e_residual_signal_diagnostic_20261111.md` | 525行，`733fffb` |
| E1防御过滤 | `docs/research/e1_defensive_filter_signal_diagnostic_20261111.md` | 483行 |
| E可行性 | `docs/research/e_residual_feasibility_20261111.md` | 474行 |
| 跨seed重合度 | `docs/research/seed_top10_overlap_20261111.md` | 181行，`258c34b` |
| FINAL_STATUS（含§10.9协议缺口） | `docs/research/FINAL_STATUS_20261108.md` | §10.1–10.9 |
| 因果性审计 | `docs/research/causality_audit_v2_20261109.md` | 未改 |
| v2预注册 | `docs/research/walkforward_prereg_v2_20261109.md` | 未改 |
| beta预注册/结果 | `docs/research/beta_labelmode_diag_prereg_20261110.md` / `_results_20261111.md` | 已合main |
| 网格1预注册 | `docs/research/grid1_stability_prereg_20261111.md` | 187行，`349db85` |
| **网格1结果** | `docs/research/grid1_stability_results_20261111.md` | **210行**，`a73620a`（6项覆盖完成，计数1/3/2；§7预注册偏离；5处事实修正：墙钟11.49h、M01-D50与基线同seed42、peak为positions口径非并集）|
| 波动率目标（旧，D0/F60） | `docs/research/vol_target_20261104.md` | 271行，结论负向 |
| 分批提案 | `docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md` | 678行，`bfafe65` |
| 后续实验计划 | `docs/research/NEXT_EXPERIMENT_PLAN.md` | 269行（§7 W1/W2）|
