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
- 后果：任何把 `true_ret` 当绝对收益的分析**全部无效**；decile/top-10/IC 等**相对**指标不受影响但都是 excess 刻度。
- 标签 NaN **不等于**停牌/退市，只表示该 code-day 无可用标签。

### 训练协议缺口：v2 用 expanding（2026-11-11 核实）
- objective 要求**半年训练+early stop+半年测试**。v2（expanding）训练窗 4.75~9.25 年，**不符合要求**。half_year 协议已实现（`walkforward_folds_v2.folds_v2_for_protocol`），合入 main `bf97e4f`。`walkforward_folds.py` 两协议：expanding/half_year。v2 折集默认只有 expanding（代码硬限制 L385-390），但 `folds_v2_for_protocol("half_year")` 可派生。
- 两套折集不可换算：D0=8折 MIN=7，v2=10折 MIN=8。
- 权威溯源优先级：`run_identity.json` >>> `backtest.json` CLI 字段。
- 协议身份 fail-open 收口已合入 main（`6b62362`）：三字段交叉校验 + `LEGACY_EXPANDING_ROOTS` 14 项白名单。

### v2 × half_year 十折结果（2026-11-12 完结）
- 参数：bs1024 / lr 1.2e-3 / workers 2 / seed 42。
- **账面代理 6/10**（F1/F2/F4/F5/F8/F9 过，F3/F6/F7/F10 不过），**退市股归零 5/10**（F8 #2 翻负）。
- 失败折跨协议对照：F3/F6/F10 在 expanding 与 half_year **两套协议都失败**（跨协议稳定失败）；F7 expanding 过、half_year 败。
- F1 test 窗对照（expanding vs half_year）：年化 +140.57% vs +39.22%（差 −101pp）。
- 详细逐折结果见 `docs/research/walkforward_v2_halfyear_results_20261112.md`（928 行）。
- `summary.json`：`c4_pass_folds=6`（`c4_ok=false`）、`c5_negative_excess_folds=4`（`c5_ok=false`）、`c6=0.1535`（`c6_ok=true`）。
- **#3 并集十折 ledger 实测**（`--write-ledger`）：并集峰值 10/10、超限 0、F4 有 6 个 union≠positions（`300861.SZ 240 股`）。
- **#7/#9 七点实测**（`logs/walkforward_v2_halfyear_7thr/`）：#7 不满足(8/10 同号，F3/F10 不同号)、#8 −0.066005 不满足、#9 9.4503pp 满足。
- **代码身份**：F1–F4 跑在税守卫合入前（cc638d5），F5–F10 在合入后（bb75e8f），但 guard 在 raw+stress 下不触发。**十折同快照未证实**，不重跑。
- 证据归档：`D:\code\cnn_evidence\halfyear_10fold_20261112\`（87 载荷/757 MiB）；七点 `_7thr_20261112\`（48 文件/3.54 MiB）。

### 验收判据口径
- D0（8折）：`MIN_PASS_FOLDS=7`（7/8）。v2（10折）：`MIN_PASS_FOLDS=8`（8/10）。
- #8秩口径：v2=`leave_one_out_average_rank`；D0=`cross_fold_mean_inclusive`。
- #7/#8/#9 正式值要求预注册冻结输入：7 阈值 `{590,595,598,600,602,605,610}`。

### 基准口径
- 每折同落 `benchmark.declared`（判据主比较期）与 `benchmark.actual`（诊断）。
- 十折基准累计收益与原始指数 kline 重算**逐位相同**（已独立验证）。

### 主档行为
- `_MAX_HOLDINGS=10` 硬编码；按排名补空缺，新买入来自前十名；退出阈值 600（=target_size+sell_buffer）；买入现金在本批候选等分，不每日重新等权。
- `target_size` 双作用：候选带宽 + 退出阈值 `target_size+sell_buffer`，18 点网格不可分离两者效应。
- 持仓≤10 机制由 `ExecutionOccupancy`（positions+locked+unlisted_entitlements）维护。
- 主档无主动择时空仓、无持仓中加仓、缺预测继续持有。

### 已否证方向（只否证自己的点，不推出「组合/执行层已穷尽」）
1. **18 点参数网格**（`target_size×sell_buffer`）：expanding 折集最高 6/10；half_year 折集 `(100,0)` 得 7/10（归零 6/10），仍 < 8/10。
2. **rolling top_n 变体**：实测 4/10。
3. **降 beta 反事实**（NAV 日收益加权重构，不可执行）：联合通过数恒 6/10，**零和**（F1 靠 beta 赚钱，降 beta 把它打掉）。
4. **减少持仓数 N<10 信号层**（此前从未测：`_MAX_HOLDINGS=10` 是硬编码，18 点网格的 `target_size` 是候选带宽不是持仓数）：F3/F7/F10 在 N=3 时**全部更差**（板块集中加剧）。
5. **板块上限 688≤3 账户层**（`boardcap3` 十折实测）：B1=B0=**6/10，无折翻转**，十折 Δexcess **−32.48pp 净负**。

**未测方向**（不因此被排除）：仓位设计(W1/W2)、分批四臂(E/B/C/D)、E1/E3账户层、成本与执行规则、其他板块口径/其他 cap 值。

### 十折策略 beta/alpha 分解（2026-11-12 首次系统测量）
从 ledger 日收益与 HS300 日收益回归（n=1242 合并）：
- **合并：beta 0.764、alpha +0.067%/日（年化+17.6%）、R² 0.246**
- **alpha 与判定完美分离 10/10**：alpha>0 → 6 折全过，alpha≤0 → 4 折全败
- beta 无此性质（beta≤1.0 有 5/7 过，beta>1.0 有 1/3 过）
- 推翻「满仓 beta≈1」猜测（实际均值 0.76）
- alpha(日) 与 `primary.target.excess` 相关系数 **0.943**

**降 beta 反事实**（真实日序列重算，非近似）：全十折统一降 beta→通过数**恒为 6/10**（失败折变成 F3/F6/F7/F1）。单独看 F3/F6 在 beta=0 时 alpha 为正（+13.48/+3.00pp），但全十折扫描否证。

### 十折 top10/bottom10 spread 诊断（2026-11-12，信号层）
- **F10 是唯一 spread 为负的折**（−0.27pp）→ 排序方向失效，集中在 2025 年 4~7 月少数小盘暴涨日
- **F3/F6/F7 spread 为正**（+3.41/+3.60/+3.96）→ 排序方向有效，但 top10 绝对水平低（被市场拖累）

### 折内 alpha 稳定性（2026-11-12，负面证据）
- **4/10 折 alpha 前后半窗不同号**（F1/F3/F7/F9）。其中 **F1、F9 是通过折**（F1 前半 alpha 为负、F9 后半转负）。
- **6/10 这个计数不含「通过是否稳健」的信息**。

### F8 退市股成因（2026-11-12 查明）
`002089.SZ` 最后 kline 2024-04-17（close 0.24），**退市前 rank 一直 1–43**（远低于 600 阈值）→ 策略从不卖出 → 锁仓 **476,000 股 @ 0.24 = 114,240 元 = 期末 NAV 的 9.7654%**（`valuation_status="stale_mark"`、`price_date=2024-04-17`、`days_stale=112`、`cost=0.21`；结算缓冲段 `days_stale=115`）。
**归零敏感性**（该持仓按不可变现计）：年化 **+36.5034% → +11.3325%**（#1 不翻）、年化超额 **+11.8673pp → −13.3037pp**、累计超额 **+5.2428pp → −6.1812pp** → **#2 翻负**。
**不是「卖出规则过宽」，是模型给退市股打高分**（信号层缺陷）。另两只退市股 rank 73–3485/1057–3372 未持仓。
口径提醒：`primary.target.excess` 是**年化**超额（36.5034−24.6361=+11.8673pp），`−6.1812pp` 是**累计**超额，两者不可配对。

### 板块（688 科创板）暴露（2026-11-12，描述性）
- 模型系统性偏好 688：十折 top-10 中 688 占比均值 **21.5%**（全市场 9–11%）。
- F7 崩盘窗口 2024-01-22~02-08（2024 初小盘流动性危机），**10 只持仓 9 只是 688**；持仓期市值变化 −250,397，其中 **STAR688 贡献 −231,556（92.5%）**。
- 同期 F7 窗 688 中位 **−22.7%** vs 主板 −10.3%（差 −12.3pp）。
- **关键反证**：F4 的 688 超额暴露 +39.4pp（5.60×）却通过（+36.56pp）→ **单看板块不足解释失败**。
- **板块损益口径敏感**：F4 `cash_delta` 口径 STAR688 **−139,530**（亏钱但折通过）；F5 **+257,784**（真正靠 688 赚钱）；F10 首末口径 +56,007 vs `cash_delta` **−27,845**（符号相反）。

### 板块上限账户层十折实测（2026-11-12，B1=688≤3，B0=B1=6/10）
- 能力已合 main（`841892e`）：`BoardCapTargetStrategy` + `--board-cap` CLI + `arm_identity.json` sidecar。
- B0=6/10、B1=6/10，**无任何折翻转**；十折合计 Δexcess **−32.48pp（净负）**。
- 最大改善 F7 +11.18pp（仍失败，−34.39%）；最大恶化 F5 **−41.75pp**（仍通过，+59.37%）。
- F3 超额翻正（−0.36→+1.84pp）但年化仍 −25.38%（#1 不过）。
- **边界**：单参数点（cap=3）；`backtest.json` 顶层无 `board_cap` 字段（身份只落 `arm_identity.json`），`summarize`/`preflight`/`v2_pipeline` **均不读 sidecar**→该根跑 `--summary` 得无臂标注结果，不得当基线。
- 证据归档：`D:\code\cnn_evidence\halfyear_boardcap3_20261112\`（26 载荷/3,041,770 B）。

### 板块上限信号层近似（2026-11-12，不作可修/不可修结论）
- `true_ret` 均值差（替补−被挤掉688）：7 折为正，**F7 −0.0123、F8 −0.0220**。
- **严格边界**：只支持候选替换的前向标签均值差，**不是账户反事实**（退出/持有/整手/现金/T+1/名单顺序可能改变结果）。
- `true_ret` 是**excess**标签、相邻日**重叠**（horizon=10）、停牌退市**缺标签**。

### 分批四臂映射（2026-11-12 note `929a8fa`）
- **权威来源**：`docs/research/walkforward_prereg_20261101.md` §8（2026-11-01 冻结），不是 `walkforward_prereg_v2_20261109.md`（后者止于 §5.2）。
- **§8.2 网格**=19 次运行=16 分批+3 外部对照。**`exit_rank=20`**（非 600）、**`cash_reserve=0.005`**（可用现金×0.995，非 0.0）。主参数 `A_N3_k3_equal`。
- **映射裁决**（待评审）：A=外部对照 `target 100/500`（在网格内）；B= `A_N3_k3_equal`（在网格内）；C=§8.2 **无对应点**→若跑须标网格外新增点（`C_exit2_n1`）；D=`B_exit2`（在网格内）。
- **§8.7 唯一实现 `staged_policy_sweep.py`**，分批族走独立 sweep 路径，**不走 `walkforward_eval`**。
- **四个硬绑定的前置阻塞**（S1-S4/`12d53dc` note 237 行）：S1 折表是 D0 八折（`get_fold`）；S2 无 `--fold-set`/`--train_protocol`；S3 checkpoint 写死 `logs/walkforward/{fold}/run_s42`；S4 默认 out-root = D0 目录，**8 个旧 `staged_backtest.json` 已存在**（2026-11-01，覆盖风险）。
- **P1-P6 参数化代码在 `feat/staged-v2-param`（未合入 main）**：`8ba7368`（P1–P6，17 tests）+ `eab05e1`（summary D0 打印零漂移）+ `c323446`（P4 补全：只读证据根 fail-closed + `_staged` 独立产物根）+ `a0c0429`（白名单 deny-by-default：v2+half_year 产物根必须位于 `logs/walkforward_v2_halfyear_staged` 之内）。最终 45 tests OK；d0 默认路径零漂移、build_grid 16 点 SHA `246fa5e8...` 不变。
- **教训（我犯过）**：曾误 grep `walkforward_prereg_v2_20261109.md` 得出「预注册无 §8.2」的错误结论，并写入 note（已 `git revert 20839c4` 重写为 `929a8fa`）。**分批族查预注册必须查 `walkforward_prereg_20261101.md`**。

### 分批买入/卖出策略（2026-11-11，代码已合入 main `419a97b`）
- 四臂定义（已实现第一门，F10 单折 PASS）：A=v2主档/B=只分批买/C=只分批卖/D=两者。
- 第一门退化逐日逐笔复现已通过（`logs/gate1/verdict.json`=PASS，A 臂为 expanding 非 half_year）。
- `run_cnn_backtest` 已可接收 `buy_eligible_lookup`，`_run_fold_backtest` 已透传。
- 预注册 §8.4 第 11-13 条判据：⑪必须与 3 个外部对照 + `C_batch1_n1` 并列报告；⑫`annualized_return<0` 即 FAIL，不因 excess>0 放宽；⑬主参数一阶邻域要求同号/极差≤15pp/Spearman≥0.5。
- 第二~四门尚未开跑；跨 fold 状态交接未做。

### 引擎事实：同日卖出回款可用于同日买入（2026-11-12 源码核实，重要）
- `apply_sell` 成交分支：`available_cash=state.available_cash + net`（**卖出立即增加可用现金**）
- `account_runner.py` 批量执行 docstring：「**固定先卖后买（引擎不变量）**」，代码 `ordered=(*sells,*buys)`
- 若某实验选择「不预支」，那是**保守策略选择**（卖单可能被拒/跌停/停牌），须作冻结参数显式记录，不得写「引擎不允许」

### 税务口径：能力、守卫与已修缺陷（合入 main `724f7de`）
- **税率优化上界证明**：即使股息税为 **0%**（最乐观），**F3/F6/F7/F10 四个失败折全部仍失败**（F6 −24.21%→−22.70%）。**在固定交易路径的静态/事后扣税口径下，税后精确化不改变 6/10 判定**（只影响正式 #1 是否实现）。限定：真实税务改变可用现金→可能改变买入路径→**理论上不能排除路径变化的二阶效应**（F1 -0.16pp/F2 -1.72pp 实测幅度极小），**不得把二阶效应说成确定不存在**。
- CLI：`--dividend-tax-policy {pretax,cash_dividend_20pct_stress}`，默认 `pretax` 零漂移。
- 守卫：`adjusted`+非默认税口径早拒绝（`be07736`）；非默认+`corporate_actions=False`早拒绝（`c053233`）。
- **summary 一致性修复**（`483e8fa`，40 tests OK）：`summarize()` 新增 `_resolve_fold_tax_policy` 双向校验（顶层 vs `execution.actions.dividend_tax_status` 矛盾即 raise）；`_assert_tax_policy_writable` 升级为三道 fail-closed（新增根内折扫描）；CLI `--dividend-tax-policy` 默认改 `None`（`--summary` 可选断言，不覆盖来源；`--backtest` 用 or DEFAULT 兜底）；`tax_note` 仅非默认口径覆盖为压力文案。
- **helper 阻断**（`145de05`，122 tests OK）：preflight 的 `tax_conflict_folds`/未知口径**进 blocking**→`book_proxy_joint_ok=False`+CLI 退出码为 1；`uniform-unknown`（十折同取未知值且 `mixed=False`）**独立 fail-open 洞**已堵；pipeline 新增 `_check_cross_root_tax_consistency` 跨根校验（异根 raise、同根不误报）。
- **残留未收紧**：`undeclared`（十折都缺税字段）仍不阻断；verdict 的 `_source`/`_per_fold`/`_assumed_default_folds` 仍取 `pre_summary`。
- 仅 20% 固定压力情景，**不是** objective 的「税后真实资金预算」。`dividend_tax_policy_implemented=none`。
- **持股期差异税率事后重算脚本**（`85fd083`，`holding_period_tax.py` 605 行 + 245 行测试）：FIFO 三档 20%/10%/0%，分红数据源 `Z:/dev/quant_data_dev.db`（`dividend` 表 121,033 行）。**仅在事后重建近似，不关闭正式 #1**（分红明细未落盘、持股起算用成交日、送转/配股后批次成本未建模）。

### 20% 股息税压力情景十折（2026-11-12 完成）
- F1-F10 全部 `exit=0`，账面代理 **6/10** 与 pretax 相同（F1/F2/F4/F5/F8/F9 过）。
- 归零口径 **5/10**（F8：ann +35.8885%→+10.7767%、exc +11.2523pp→−13.8595pp，#2 翻负）。
- **真实路径重跑**（F2 有 9 只期末股数变化），**非静态扣款**。
- **实验轴边界**：只跑 `--thresholds 600` 单点，**#7/#8/#9 未测**（需 7 点输入）。pretax 侧 #7=8/10、#8=−0.066005、#9=9.4503pp 不适用于 stress。
- 证据归档：`D:\code\cnn_evidence\halfyear_taxstress_10fold_20261112\`（43 文件/2,846,639 B）。

### W1/W2 仓位设计（方案已冻结，未执行）
- note `docs/agent/note/proposed/feature/2026-11-12-w1-position-sizing-plan.md`（550 行，merge `655efc9`）。
- W1=fixed_nav 预算（`target_strategy.py` 已实现，`_BUY_BUDGET_DENOMINATORS` 含 `fixed_nav`）→ W1 只差 CLI 接线、不需新代码；但±3pp 触发再平衡未实现。
- W2=15% 单个股钳制（`bind_count ≡ 0` 是**代数恒等，恒不触发**，只作退化断言）。
- C 臂=退化一致性断言（B1+B2 同时激活，需与 W0/W1 汇编同表合并报告）。
- T+1 现金流：note 已纠正为「**保守预算规则，不是引擎或市场的物理限制**」（`apply_sell` 立即加 `available_cash`，引擎先卖后买）。
- **5 项 review 未收敛**：exact triggers、双卖去重、新买+补仓现金分配优先序、D0≠half_year。

### 运行纪律（2026-11-09/11确立）
- 训练启动直接调用`.venv\Scripts\python.exe`，**禁用`uv run`**。
- 后台托管用 `tmp/v2_train_guard.py` 的 `O_EXCL` 文件锁；`ProbeResult ok=False` 永不当dead重启。
- worktree合入前 `git diff <base>..HEAD -- <file>` 逐段核对+能力保留清单+main重跑验证。
- 并行写隔离：编码任务在独立worktree，主工作区只读核实与合并。
- **退出码铁律**：只能来自持有子进程对象的启动器（`Start-Process -PassThru`→`$p.ExitCode`）；等待方只读台账、禁止补写0。
- **删除worktree前必须归档gitignored产物**。**模型权重不是「可再生＝可丢弃」**：`best_model.pth` 必须优先纳入归档（SHA+字节数+variant/fold/seed/overrides/best_epoch 映射），清理前必须先复制副本。不得写「可再生等同可丢弃」。
- **`memory_save` 不得重写全文**（2026-11-12 事故教训：485→402 行，删 337 行。已 `git checkout` 恢复，改用精准 `edit` 追加）。`memory_save` 传入最小增量而非精简全文。

### 代码指纹漂移现状（2026-11-11）
- 当前main相对v2冻结指纹（`git_head=10c57e7`、`git_dirty=true`）有**3个文件内容级漂移**：`walkforward_train.py`(+49/−4)、`walkforward_eval.py`(+140/−29)、`v2_pipeline.py`(+3)。
- CRLF 伪漂移：全新worktree上 `diff_fingerprint` 额外报 `walkforward_folds_v2.py`/`st_filter.py`；`\r\n→\n` 归一后 SHA256 逐位相同。
- **不主张当前main能逐位复现v2产物，也不主张漂移无害。**

## 关键数据事实
- `DEFAULT_PARQUET`=`Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`（12,404,539行×70列）。
- 默认 **F=80**=52 raw（P18+R16+N12+G6）+1共享`g9_observed_mask`+16`cs_*`+11`mkt_*`。
- 三只退市股：002089.SZ/600766.SH/000982.SZ。
- 每折末尾恰好 11 个交易日全市场 `true_ret` 均为 NaN（horizon=10）。
- kline `volume` 单位是手（100股），`amount` 单位是元。
- `preds_meta.json` 含 `checkpoint`（相对路径）、`checkpoint_sha256`、`train_protocol`、`label_mode`；**`fold_set` 不在顶层**（在 `train_identity.fold_set` 嵌套）。

## v2十折完整结果（core 0.1.3，expanding 协议）
- 训练起点 2015-07-01，实际 workers=2。
- **账面代理 6/10**（主档 (100,500)），失败 F3/F6/F8/F10。
- 连续账户：NAV 1,000,000→1,891,983.02，total +89.20%，annual +13.58%。
- 详细判据表见 `docs/research/walkforward_v2_results_20261110.md`。

## D0基线
- half_year 协议，bs256/w2/lr3e-4；联合 **5/8**（#8=0.39164、#9=0.24263）。连续账户 +33.25%。

## 参数稳定性（网格1，6/6 覆盖完成）
- 计数分解：**stable_same_sign=1, drifted_same_sign=3, sign_flipped=2**（n=6）。
- 最极端项：M01-D50（same seed 42，仅 dropout 0.3→0.5），F1 excess 从 +123.67pp 打到 **−21.17pp**（Δ−144.83pp），F10 几乎无影响（Δ+1.64pp）。**同一扰动在两折方向相反**。
- 全部六变体 `exit=0`，`peak_holdings=10`。**禁止二值结论**（覆盖完成≠稳定性通过）。
- 证据归档：`D:\code\cnn_evidence\grid1_20261111\`（102 文件/448.73 MiB，含 6 份 best_model.pth）。

## 已修复的缺陷（2026-11-12 新增）
- **summary 税口径来源一致性**（`483e8fa`）：双向校验、混根拒绝、三道写入保护、CLI 默认改 None、tax_note 覆盖。40 tests OK。
- **helper 税口径阻断**（`145de05`）：preflight 矛盾折进 blocking、未知口径阻断、CLI 退出码跟随；pipeline 跨根校验。122 tests OK。
- **adjusted+非默认税口径早拒绝**（`be07736`）+ **非默认需要 corporate_actions=True**（`c053233`）。21 tests OK。
- **staged_policy_sweep v2 参数化**（分支 `feat/staged-v2-param`，未合入 main）：`8ba7368` 17 tests → `c323446` 39 → `a0c0429` 45；只读证据根保护与 `_staged` 独立产物根由 `c323446`+`a0c0429` 提供，`8ba7368`/`eab05e1` 当时只有「目标已存在拒绝 + 跨折集根拒绝 + D0 旧产物保护」三层。
- **P4 证据根写保护**（子代理发现，线路核实修复）：v2+half_year 的 default_out_root 与 checkpoint-root 均指向冻结证据根 `logs/walkforward_v2_halfyear`，必须要求独立根或拒绝。
- **c3 并集校验 fail-closed**（`68728b8`）：空 ledger 不再静默返回 peak=0。
- **walkforward_eval ledger 透传**（`40c4780`）：`--write-ledger` 开关 + `c3_union_from_ledger` 只读校验（11 tests）。
- 其他：core 0.1.3 ULP 修复（`5fc7c8e`）、#8 并列秩（`61c9c87`）、持仓突破 11 只（`6e467d2`）、分批系列（5e19f06 等）、网格启动器 guard、preds_meta 溯源缺陷（`2a2c177`）。

## 测试与工程基线
- cnn 全量 unittest：**1356 tests，0F/10E/40S**（2026-11-08）；torch 2.12.0+cu130；RTX 3070 8GB/15.9GB RAM
- `tests/unit/backtest` 的 `test_prefix_attestor`/`test_prefix_ledger_verifier` 两项SHA pin不符**故意保留，禁止修绿**
- backtest-core 全量：**725 tests OK**（0.1.3）；ruff/pyright 0

## 文档归档/证据状态
| 实验 | 归档状态 |
|---|---|
| half_year 十折 | ✅ `D:\code\cnn_evidence\halfyear_10fold_20261112\`，87 载荷/757 MiB |
| half_year 七点 | ✅ `D:\code\cnn_evidence\halfyear_7thr_20261112\`，48 文件/3.54 MiB |
| 压力税十折 | ✅ `D:\code\cnn_evidence\halfyear_taxstress_10fold_20261112\`，43 文件/2,846,639 B |
| 板块上限十折 | ✅ `D:\code\cnn_evidence\halfyear_boardcap3_20261112\`，26 载荷/3,041,770 B |
| beta标签诊断 | ✅ `D:\code\cnn_evidence\beta_diag_20261111\`，107 文件/487 MB |
| seed_overlap | ✅ `D:\code\cnn_evidence\seed_overlap_20261111\`，27 文件/92,682 B |
| grid1 稳定性 | ✅ `D:\code\cnn_evidence\grid1_20261111\`，102 文件/448.73 MiB，含 6 份权重 |
| E 组 | ❌ 已丢失（未归档即删 worktree），不重建 |
| ledger_c3 | ✅ `D:\code\cnn_evidence\ledger_c3_20261112\`，12 文件/5.43 MB |
| grid18 s7 脚本 | ✅ `D:\code\cnn_evidence\grid18_s7_20261111\`，2 文件 |
| taxstress 冒烟 | ✅ 归档 `halfyear_taxstress_20261112\`（F1 级，13 文件） |
| tax_probe 比对 | ✅ 含 guard/F1/pretax_v3+v4/stress_v3+v4/EVIDENCE.md，14 文件 |

## 文档状态（2026-11-13 更新）
| 文档 | 路径 | 行数/状态 |
|---|---|---|
| v2 half_year 结果报告 | `docs/research/walkforward_v2_halfyear_results_20261112.md` | 928 行（含 18 点网格附录）|
| v2 结果报告 | `docs/research/walkforward_v2_results_20261110.md` | ~730 行 |
| 板块暴露上限方案(note) | `docs/agent/note/proposed/feature/2026-11-12-board-exposure-cap-plan.md` | 519 行，`900debe` |
| W1/W2 仓位方案(note) | `docs/agent/note/proposed/feature/2026-11-12-w1-position-sizing-plan.md` | 550 行，`655efc9` |
| 分批四臂冻结(note) | `docs/agent/note/proposed/feature/2026-11-12-batched-arms-freeze.md` | 237 行，`12d53dc` |
| 分批四臂映射(note) | `docs/agent/note/proposed/feature/2026-11-12-batched-arms-freeze.md`（同上）| §5 映射裁决 |
| 分批提案 | `docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md` | 678 行，`bfafe65` |
| 因果性审计(half_year) | `docs/research/causality_audit_half_year_20261112.md` | 6 项 |
| 因果性审计(v2) | `docs/research/causality_audit_v2_20261109.md` | 19 项 |
| 网格1结果 | `docs/research/grid1_stability_results_20261111.md` | 210 行 |
| 后续实验计划 | `docs/research/NEXT_EXPERIMENT_PLAN.md` | 269 行（§7 W1/W2）|
| 波动率目标(旧) | `docs/research/vol_target_20261104.md` | 271 行 |

## 待办
- **v2 正式验收未通过**：half_year 账面 6/10 < 8/10（归零 5/10）；expanding 同 6/10。
- 分批四臂：**卡在实现身份裁决**（note `2026-11-13-batched-implementation-identity.md`）。`staged_policy_sweep.py` 用 `batched_order_strategy.BatchedOrderStrategy`+`BatchedPolicy`（`exit_rank=20`），而 gate1 PASS 证据来自 `batched_v2.BatchedOrdersStrategy`+`BatchedPolicyV2`（`exit_rank=600`，`plan.json` 实测），**PASS 不可转移**。另两项待评审：C 臂、实验范围（全 19 次 vs 只 A/B/D）。
- 两个分支**已合入 main**（`9745dc8` staged / `3ad7ed5` tax，均 `ort` 零冲突）：`feat/staged-v2-param`（`a0c0429`，45 tests）与 `feat/holding-period-tax-v2`（`58d789b`，18 tests）。main 上重跑 63 tests OK、ruff 0、`build_grid` SHA `246fa5e8...` 不变、d0 零漂移。两 worktree 已归档产物后删除。
- 正式 #1（税后真实资金预算）：仅 20% stress 固定压力情景；持股期差异税率**已跑十折事后重算**（三口径 20% flat / 除权日 FIFO / 卖出日 FIFO 通过折均为同一 6 折 F1/F2/F4/F5/F8/F9，无折翻转），**未关闭正式 #1**，`dividend_tax_policy_implemented=none`。
- 判据 #10 因果性宣告：审计范围覆盖 19+6 项，未正式宣告。
- 无干净半年留出窗（2026-01~08 已烧），任何新验证只能复用 10 折。
- `undeclared`（十折都缺税字段）仍不阻断（helper 残留）。
- `cnn_wt_taxsummary` 空目录被历史 shell 占用（git 已注销），不阻塞。
