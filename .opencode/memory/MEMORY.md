# Project Memory

## Architecture & Decisions

### 整体目标与验收标准（2026-10-31 修订）
- 利用现有数据、自主探索并验证一套可执行的股票策略，使组合在扣除交易成本后收益非负，且严格跑赢同期大盘（沪深300），同时实际持仓始终≤10只。
- "可执行"指策略可通过真实税后回测管线完整运行，不依赖合成数据或规避真实市场约束。
- **验收标准**：数据到2026-09-30；验证无未来函数/特征泄漏；参数用滚动验证（半年训练+early stop+半年测试）+参数稳定性分析；并行修改用git worktree。
- 2026-01~08为烧样本，干净考试起算日为2026-10-01后。
- 基准已核实：`walkforward_eval.py` `DEFAULT_BENCHMARK="000300.SH"`（沪深300）。

### 验收判据口径
- **D0（8折）**：分母F1–F8，`MIN_PASS_FOLDS=7`（7/8）。
- **v2（10折）**：分母10折，`MIN_PASS_FOLDS=8`（8/10）。两套不可换算。
- **#8秩口径**：v2=`leave_one_out_average_rank`（平均秩）；D0=`cross_fold_mean_inclusive`（序位秩，冻结0.391641，代码 `average_rank=False` 见 `walkforward_eval.py:1431`）。
- **v2 #8正式均值只在十折齐备且无未定义折时存在**；否则`c8_spearman_mean=null`+诊断字段。

### 基准口径：声明窗 vs 实际窗
- 每折`backtest.json`同落`benchmark.declared`（判据主比较期）与`benchmark.actual`（诊断）。
- 年化期数统一`len(nav)-1`；策略侧不用engine `annualized_return`。
- **推理模式`require_labels=False`下实际窗=声明窗**。
- **连续账户用`benchmark_strategy_span`（同起止）作主比较**。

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
- **从6/10到8/10只需任意2折翻转**（修F3+F6、或F8+F10、或1+1）。**不存在「必须同时修两个方向」的约束**——方向分类只是描述，不是因果规律，也不构成单方向修补的上限。

### 分批买入/卖出策略（2026-11-11）
- 提案`docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md`（678行）。
- 四臂：A=v2主档原样/B=只分批买/C=只分批卖/D=两者。状态机由成交回报驱动，幂等键`event_id/sequence_no`。
- 第一门（退化逐日逐笔复现）F10单折B臂vsA臂已通过。代码已合main（`21ed2b1`），**未新增实验门通过**。

### 运行纪律（2026-11-09/11确立）
- 训练启动直接调用`.venv\Scripts\python.exe`，**禁用`uv run`**。
- 后台托管用 `tmp/v2_train_guard.py` 的 `O_EXCL` 文件锁；`ProbeResult ok=False` 永不当dead重启。
- worktree合入前 `git diff <base>..HEAD -- <file>` 逐段核对+能力保留清单+main重跑验证。
- 并行写隔离：编码任务在独立worktree，主工作区只读核实与合并。
- **退出码铁律**：只能来自持有子进程对象的启动器（`Start-Process -PassThru`→`$p.ExitCode`）；等待方只读台账、禁止补写0。
- 资源门 fail-closed；真实重跑由主执行统一排期。
- **删除worktree前必须归档gitignored产物**。

### 低 beta 标签口径诊断（H1 不成立）
- 已合main（`d272abe`）。Δexcess = F3 −3.32pp / F8 −43.12pp / F10 +30.53pp；F8/F10 的 excess_absolute 均未转正；联合 A=0/3、B=0/3。
- **A组三折0 ULP复现**（preds SHA256逐字节相同、backtest与逐epoch全0 ULP）——这是 `walkforward_train.py` `excess` 默认路径未变的关键证据。
- 禁止写「beta是根因」「市场中性」。证据归档 `D:\code\cnn_evidence\beta_diag_20261111\`（107文件/487MB）。

### RankIC口径边界
- `label_mode` 不影响 v2 val RankIC 的理论可比性（同日去均值是常数移位，不改秩）；但 float32 舍入可能新建/合并并列，`rank_ic` 是序位秩，可产生 ULP 级差异。

### 跨seed选股重合度（信号层描述）
- 完整日历逐日直接计数集合交集：F10三对seed日均重合0.0079/0.0952/0.2698只；F1两seed 2.0678只。
- **信号层描述，不涉及账户路径；候选top-10≠真实持仓/成交；IC与重合度不能互推。**
- 初版方法错误（先按`true_ret`过滤排名池+平均J反解）已作废。

### 代码指纹漂移现状（2026-11-11，已合main `8160e50`）
- 当前main相对v2冻结指纹（`git_head=10c57e7`、`git_dirty=true`）有**3个文件内容级漂移**：
  - `walkforward_train.py`（+49/−4）：`--label_mode`（默认excess）+ 模型层参覆盖（默认None）+ `apply_model_overrides`。引入 `6cc3223`、`2aadb5d`。
  - `walkforward_eval.py`（+140/−29）：#8平均秩+缺折语义。引入 `fd82a3f`、`520a9fd`。
  - `v2_pipeline.py`（+3）：`detail is None` → 打印`undefined`。引入 `fd82a3f`。**不是** `2a8df28`/`6510b9f`（已含在指纹内）。
- **CRLF 伪漂移**：全新worktree上 `diff_fingerprint` 会额外报 `walkforward_folds_v2.py`/`st_filter.py`；`\r\n→\n` 归一后 SHA256 逐位相同。以内容级为准。
- 快照内 `walkforward_eval.py` 的 hash 不对应任何已提交 blob（13提交 raw+LF+CRLF 全试）→ 快照时未提交态，**不可复原**。
- **不主张当前main能逐位复现v2产物，也不主张漂移无害。**

## 关键数据事实

### D0数据版本
- `DEFAULT_PARQUET`=`Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`（12,404,539行×70列，4,668,433,077B）。

### 特征维数
- 默认 **F=80**=52 raw（P18+R16+N12+G6）+1共享`g9_observed_mask`+16`cs_*`+11`mkt_*`

### 三只退市股
- 002089.SZ新海宜、600766.SH园城黄金、000982.SZ中银绒业。买入rank 1/1/4，持有期未退出→退市后锁仓至期末。

### 逐折标签缺失结构（2026-11-11 实测，重要）
- **每折末尾恰好 11 个交易日全市场 `true_ret` 均为 NaN**（horizon=10，标签需 `open[t+11]`，越过 fold 末端不可观测）。十折逐折核实为**末尾连续11日**：
  F1 2021-03-17..03-31 / F2 2021-09-14..09-30 / F3 2022-03-17..03-31 / F4 2022-09-16..09-30 /
  F5 2023-03-17..03-31 / F6 2023-09-14..09-28 / F7 2024-03-15..03-29 / F8 2024-09-12..09-30 /
  F9 2025-03-17..03-31 / F10 2025-09-16..09-30
- top-10 的 NaN slot 里 **110（=11×10）是机械常数**，与停牌/退市无关，也**不是**随机期望。
- F8 top-10 NaN slot 总计169 = 尾窗110 + **有标签日59**。F10/F1 有标签日为 0。
- **F8 那 59 个的机制已逐条验证（59/59）**：全部满足「该 code 自身 kline 在当日之后 ≤11 个交易日内终止」→ 前向标签窗口越过该股价格序列末端。
  - 002089.SZ 11 / 000971.SZ 11 / 600277.SH 11 / 600766.SH 11 / 002435.SZ 11 / 000982.SZ 4
  - slot 日 `是否ST=1`：000971、600277、002435；无 `history_status` 记录：002089、600766、000982
  - 600766.SH 的 ST 记录止于 2024-06-05，之后至 6/27 起仅剩停牌行
- **`true_ret`=NaN ≠ 停牌/退市**，只表示该 code-day 无可用标签。**不得**用 `exp_ret` 分位中位数≈0.5 证明「完全随机」或排除头部偏好（中位数描述不了尾部，尾部样本量本身受标签缺失影响）。

### 源码指纹
- `scripts/research/run_fingerprint.py`：29文件（训练链23/评估链6），`diff_fingerprint` 按链分组，`FINGERPRINT_VERSION="v1"`。

### 超额年际离散度（描述统计）
- **策略−全A等权**十折 mean=+2.73pp、sample sd=**21.6736pp**（n=10）。
- **策略−沪深300**十折 sd n=10=16.5953pp、n=9=11.5513pp。**基准不同，16.59pp 不得用来否定 21.67pp。**

### core版本补证边界
- `core_version_evidence.json` 为post_hoc补证，分级A/B/C。原始 `source_fingerprint.json` 的 `git_head=10c57e7`、`dirty=True` 保持原样不回填。

## v2十折完整结果（core 0.1.3）

### 训练参数
- 训练起点2015-07-01；cap=None（F1 val选参0.106013胜出）；**实际workers=2**（预注册4，16GB限制）。
- val RankIC：F1=0.106013(6)、F2=0.096440(5)、F3=0.064244(8)、F4=0.069573(11)、F5=0.080336(2)、F6=0.149628(3)、F7=0.152247(8)、F8=0.129766(—)、F9=0.102731(5)、F10=0.097498(1)。

### 判据结果（账面代理口径，2026-11-11 更新）
| # | 判据 | 实测 | 结果 |
|---|---|---|---|
| 1 | 单折税后收益≥0 | 账面8/10；20%红利税静态上界下仍8/10 | 8/10（税后真实预算未测） |
| 2 | 单折超额>0 | 8/10（F8−10.43pp、F10−31.07pp） | ❌ |
| 3 | 并集峰值≤10 | **F10单折ledger实测 peak union=10、超限0，但 union==positions 744/744** | 该折关闭；**九折不可重建** |
| 4 | **联合≥8/10** | **6/10**（F3/F6/F8/F10） | **❌** |
| 5 | 负超额≤3 | 2折 | ✅ |
| 6 | 剔除最佳折后>0 | +10.80pp | ✅ |
| 7 | 邻域同号 | 10/10折带内同号 | ✅ |
| 8 | 排名一致 | F8常数窗口未定义，正式均值`null`，9折诊断−0.238252 | ❌ |
| 9 | 平台高度 | 最大极差14.69pp≤15pp | ✅ |
| 10 | 因果性 | 审计覆盖19项代码路径 | 待正式宣告 |

### 判据 #3 并集实测（F10 单折，2026-11-11）
- 数据源 `D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\ledger.jsonl`（744行：snapshot 260/submitted 162/terminal 162/fill 160）。A臂身份四指标与v2 F10逐位相同（`annualized_return=0.09729578268921402`等）。
- **展开 pre+post 共 1,488 个状态，union 峰值 = 10，union>10 = 0**。
- **关键否定事实**：`locked` 恒为 `positions` 子集（1,488/1,488）；`union != positions` 的事件数 **0/1,488**；`unlisted_entitlements` 3,106 条中正股数仅 12 条，全部 `603737.SH` 且已持有。→ **该 ledger 上并集口径完全等价于 positions 口径，额外分量未增加任何占用**。
- **不得**写「两个额外分量确实非空、非退化」（此前主执行错误说法，已纠正）。
- 边界：只有 F10 有 ledger；其余九折冻结产物只有 `backtest.json` 无逐笔流水，**不可重建**。快照为每日 2 条（日初+日终）。

### 税后上界（2026-11-11，固定路径静态扣款情景）
- `fee_mode="historical"`，交易成本已扣（逐折 `trade_fees` 2207.41–12704.99 元）。全十折 `withheld_cash_dividends_paid=0.0`、`dividend_tax_status="pretax"`、`dividend_tax_policy_implemented=none`。
- **正确换算（不可从年化直接减税负pp）**：
  `after_tax_total = total_return − 0.20*gross_div/nav_baseline` → `after_tax_annual = (1+after_tax_total)^(242/periods) − 1`
- 逐折税后年化：F1 +140.5724% / F2 **+1.038855%** / F3 −20.9666% / F4 +13.3781% / F5 +25.2204% / F6 **−12.817441%** / F7 +13.6383% / F8 +13.708166% / F9 +36.5592% / F10 **+8.984642%**
- 税负上界占比：F10 2.044% / F6 1.742% / F8 1.171% / F2 0.983% / F9 0.089% / 其余 0。
- 结论：#1 仍 8/10（F3/F6），#2 仍 8/10，#4 仍 6/10。**但只能是「该上界不改变现有账面代理判决」，不是「税后重跑得到6/10」**。
- **未建模**：整手约束、延迟税追扣（差异化税率按持股期限）、现金税改变买入路径、差异化税率（一律取20%最高档为上界）。
- **不得**写「税后缺口已闭合」或「缺口只剩某字段」（此前主执行错误说法，已纠正）。

### 连续账户
- NAV 1,000,000→1,891,983.02，total +89.20%，annual +13.58%；`benchmark_strategy_span`（同窗1212期）cum +1.17%/annual +0.23% → 累计超额+88.03pp、年化+13.35pp。期末3只 `no_price_history` 占14.60% NAV。折级 `realized_pnl`/`trade_fees` 因 `segment_start` 跨折**不可求和**。

## D0基线
- 半年协议，bs256/w2/lr3e-4；连续账户+33.25%（同窗基准−4.64%）。§5未通过（#4=5/8、#8=0.39164、#9=0.24263）。
- **D0 summary.json覆盖事故**（[2026-11-09]）：语义已恢复但原始字节哈希不可复原。已加写保护（`assert_writable`+`--allow-frozen-write`）。

## 已修复的缺陷
- **core 0.1.3 release_pending_cash ULP**（`5fc7c8e`）：按插入序逐笔累加，无容差；三类真实超支仍抛错。
- **v2 #8并列秩**（`61c9c87`）：`_average_rank`+`_spearman_average_rank`；D0与`data/labels.py`未改。
- **v2 #8缺折仍给正式均值**（`61c9c87`）：`folds_complete`统一判定+`c8_missing_folds`。
- **D0 #8冻结语义回归**（[2026-11-09]）：D0分支=`cross_fold_mean_inclusive`。
- **连续账户回归**（`818c7f8`）：worktree基于旧版整段覆盖。
- **D0 summary.json写保护**：`FrozenPathWriteError`+`assert_writable`。
- **持仓突破11只**（`6e467d2`）：未上市送转权益未占名额。
- **分批系列**：SELL现金假阳性、对账身份/价格遗漏（`c112a35`）、episode生命周期、重复事件幂等、carry绕过分批退出（`4a819dc`）、身份原语id碰撞（`5e19f06`）、候选证据完整性（`0fcd804`）。
- **资源门fail-open**（`8d51a55`）：未知→fail-closed，删`--allow-unknown-gpu`。
- **网格启动器guard**：按真实退出码判断+fail-closed。
- **主执行自身三处统计错误**（2026-11-11 巡检纠错并已修复文档）：①税后年化单位混用（累计pp直接减年化）②误称并集分量非退化（实为 union==positions）③F8的110误当停牌命中（实为尾窗机械常数）。

## 尚未复现/已验证但未关闭的发现

### 参数稳定性（网格1，5/6完成）
- 冻结分类规则（符号+10pp幅度带）→ `stable_same_sign`/`drifted_same_sign`/`sign_flipped`。
- 已出5个变体（基线seed=42用v2冻结值）：
  - S10-123（F10,123）：`sign_flipped`，Δ=+58.01pp
  - S10-2024（F10,2024）：`drifted_same_sign`，Δ=+11.16pp
  - S01-123（F1,123）：`drifted_same_sign`，Δ=+30.82pp
  - S01-2024（F1,2024）：`drifted_same_sign`，Δ=−10.74pp
  - **M10-D50（F10.dropout=0.5）：训练已完成（exit=0，16:47:33），best_epoch=5，`best_score=0.13025280836303046`（v2基线F10=0.097498），`model_overrides={"dropout_rate":0.5}`，`epochs_run=10`，`git_head=401336b`，`train_script_sha256=be8afa68…`**；infer 阶段随后启动
  - 端点range：F1=41.56pp、F10=58.01pp
- 剩余：`M01-D50`（F1, dropout 0.5）未开始 → §6.2 完整覆盖尚缺 1 项
- **不构成"seed是主导因素/策略不稳健"结论**（描述性冻结分类；n小不推总体）。

### E组信号层诊断（2026-11-11）
- **E1（UD防御过滤）**：信号层无差异/混合。被过滤股票超额更高（折均+0.591pp vs 保留−0.157pp，9/10折）。**账户层未测。**
- **E2（残差化）**：描述性负向（IC 0.0885→0.0529/0.0653，9/10折下降，F3例外）。
- **E3（组合）**：未测。
- 原始诊断脚本已随worktree清理丢失。

### ST 过滤信号层近似（2026-11-11，**仅近似，非回测**）
- 用 `Z:/prd/quant_data_prd.db` `history_status` 构造禁买集合（`是否ST=1` 或 `是否停牌=1`）：
  - **F8 窗口 2024-04-01..09-30：18,160 个 (code,day) 对**（全年2024：33,055）
  - 在 F8 上按 `exp_ret` 排名跳过禁买后取 top-10：baseline −0.6674% → filtered −1.2022%，Δ **−0.5349%**；103/112 天名单变化；改善45.5%/恶化46.4%
- **不得**由此外推账户层结论、称「保护性过滤固有代价」或「过滤损失反弹收益」。无账户路径反事实、不建模标签缺失。**E1 结果不能替代 ST 机制**。也**不得**写成「已排除 ST 过滤路径」。

### F8 分档（decile，112有标签日）
```
F8:  D0 +0.4056%  D1 +0.2827%  ...  D8 -0.2931%  D9 -1.5808%
     D0-全档均值 +0.4020%   top1% +0.0738%
F10: D0 -0.4046%  ...  D9 -0.6588%   D0-均值 -0.4075%  top1% -1.1487%
F1:  D0 +2.0372%  top1% +4.7405%
F9:  D0 -0.1858%  top1% +0.4274%
F6:  D0 +0.6712%  top1% +0.6894%
F3:  D0 -0.3218%  top1% -0.6259%
```
- F8 的 D0 为正而 top-10 为负；但 decile 内同样剔除 NaN 行，**不得**据此断言「信号整体有效、仅尾部偏弱」。

## 未修复的缺陷/待办
- **v2正式验收未通过**：联合账面代理6/10<8/10。
- **#10因果性**：覆盖19项代码路径但未正式宣告。
- **判据#3十折并集**：只有F10有ledger；九折结构性不可重建（需重跑，单折回测4.8–26.4min）。
- **税后真实预算/路径重跑**：未做。
- **分批四臂**：第二/三/四门未做；跨fold状态交接未做。
- **网格1**：5/6完成，缺 M01-D50。
- **E组**：E3未测；原始脚本已丢失。
- **ST过滤器**：已实现但默认关闭；`是否退市风险警示` 实测99.78%匹配分红除权日，已默认关闭。
- **证据清理教训**：删除worktree前必须归档gitignored产物。
- **代码指纹**：3文件内容级漂移，`walkforward_eval.py`快照不可复原。
- **workers偏离**：预注册4→实际2。
- **不改候选顺序、不增加补位带策略**（仍有效）。
- **原始PIT/税务/ST门禁不因新统计解除。**

## 已排除的改进路径（均为描述性/信号层）
- **改标签（absolute）**：H1不成立。
- **E1（UD防御过滤）**：信号层无差异/混合，方向与设计假设相反。
- **E2（规模+流动性残差化）**：信号层描述性负向。

## 因果性审计范围（2026-11-09）
- 19项检查（A1–A3/B4–B7/C8–C11/D12–D14/E15–E16/F17–F19）通过代码路径/探针层面。
- **局限**：未覆盖源数据PIT、运行时IO追踪、全10折逐折数值。**不得因测试绿而解除ST/行业PIT/税务门禁**。

## 测试与工程基线
- cnn全量 unittest：**1356 tests，0F/10E/40S**（2026-11-08实测）；torch 2.12.0+cu130；RTX 3070 8GB/15.9GB RAM
- backtest-core全量 unittest：**725 tests OK**（0.1.3）；ruff/pyright 0
- `tests/unit/backtest` 的 `test_prefix_attestor`/`test_prefix_ledger_verifier` 两项SHA pin不符**故意保留，禁止修绿**

## 18 点交易参数网格
- `grid.target` 每折18点（`target_size∈{60,80,100,120,150,200}` × `sell_buffer∈{0,200,500}`），十折180点，134点`excess>0`。
- 逐折正点数：F1/F2/F4/F5/F7/F9=18/18；F6=16/18；F3=8/18；F8=2/18；F10=0/18。
- F1 全正但极差202.69pp →「全正」不推出「收益相近」。
- 按预注册#4单折联合定义逐点重算，最高 **6/10**，低于8/10。
- 18点与7点邻域带（ts=100，threshold 590~610）只在(100,500)=600一点相交。

## 文档归档/证据状态
| 实验 | 归档状态 |
|---|---|
| beta标签诊断 | ✅ `D:\code\cnn_evidence\beta_diag_20261111\`，107文件/487MB，双向0不符 |
| seed_overlap | ✅ `D:\code\cnn_evidence\seed_overlap_20261111\`，27文件/92,682B，25项0不符 |
| **E组** | ❌ 已丢失（未归档即删worktree），不重建冒充原件 |
| **grid18** | ❌ 分析脚本丢失；输入数据（冻结backtest.json）在，可重算 |
| 文档死链 | ✅ 未声明死链 40→0（12份md，`ffe5371`）|
| gate1 A臂 ledger | ✅ `D:\code\cnn_wt_batch\logs\gate1\A_baseline_v2\`（ledger 2.99MB + nav + orders + trades_raw + result）|
| c3diag 临时复算脚本 | `%TEMP%\opencode\c3diag\`，不入库、已删（文档已声明） |

## 文档状态（2026-11-11）
| 文档 | 路径 | 状态 |
|---|---|---|
| v2结果报告（含§8.1指纹漂移、§9） | `docs/research/walkforward_v2_results_20261110.md` | 672行，§3表格#1/#3已加指向新文档的注释（数字未改）|
| **判据#3并集（F10单折）** | `docs/research/c3_occupancy_union_20261111.md` | **124行**，`62407c0` 合入 |
| **税后静态上界** | `docs/research/tax_upper_bound_20261111.md` | **82行**，`62407c0` 合入 |
| **未通过折分类+F8标签缺失分解** | `docs/research/failure_mode_split_20261111.md` | **164行**，`62407c0` 合入 |
| 18点参数网格 | `docs/research/grid18_param_stability_20261111.md` | 400行，`81a58aa` |
| E2残差化 | `docs/research/e_residual_signal_diagnostic_20261111.md` | 525行，`733fffb` |
| E1防御过滤 | `docs/research/e1_defensive_filter_signal_diagnostic_20261111.md` | 483行 |
| E可行性 | `docs/research/e_residual_feasibility_20261111.md` | 474行 |
| 跨seed重合度 | `docs/research/seed_top10_overlap_20261111.md` | 181行，`258c34b` |
| FINAL_STATUS | `docs/research/FINAL_STATUS_20261108.md` | §10.1–10.8 |
| 因果性审计 | `docs/research/causality_audit_v2_20261109.md` | 未改 |
| v2预注册 | `docs/research/walkforward_prereg_v2_20261109.md` | 未改 |
| beta预注册/结果 | `docs/research/beta_labelmode_diag_prereg_20261110.md` / `_results_20261111.md` | 已合main |
| 网格1预注册 | `docs/research/grid1_stability_prereg_20261111.md` | 187行，`349db85` |
| 分批提案 | `docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md` | 678行，`bfafe65` |
| 后续实验计划 | `docs/research/NEXT_EXPERIMENT_PLAN.md` | 269行（§7 W1/W2）|
