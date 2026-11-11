# 低 beta 假设诊断实验预注册（label_mode: excess → absolute）

- 文档版本：v1.2（见 §10 版本与时间事实）
- 日期：2026-11-10
- 分支：`feat/beta-diag`（独立 worktree `D:\code\cnn_wt_beta`），基线提交 `61c9c87`
- 性质：**开发期 / 事后选折诊断（post-hoc fold-selected diagnostic）**
- 关系：**独立于** `docs/research/walkforward_prereg_v2_20261109.md`，不修改该文件，不改写 v2 正式结论

## 0. 性质声明（先读这一节）

本轮实验是在**已经看过 v2 十折结果之后**设计的，折的选择（F3/F8/F10）来自 v2 的失败判据，因此：

1. **不恢复成干净样本外（OOS）**：这不是一次独立于结果的验证，而是一次有明确假设的定向诊断。
2. **不能替代** v2 主协议的正式判据（`#4 联合 ≥8/10` 仍为 `passed=false`，本轮不改变该结论）。
3. **不得推断**十折泛化行为；本轮结论只覆盖 F3/F8/F10 三折的可观测终点。
4. **特别禁止**把「三折 absolute 结果」与「其余七折的旧 excess 结果」拼成任何形式的
   「新版十折 / x/10 / 8/10」或类似汇总指标。**报告中一旦出现跨变体拼接的汇总折数，视为无效结果。**
5. H0/H1 的判定**只对本轮三折的可观测终点成立**，不外推到十折、不外推到未来窗口。

## 1. 实验假设

### H1（处理假设）
把训练标签从截面超额（`label_mode=excess`，标签 = `future_ret − 当日截面均值`，
`data/labels.py` 的 `_cross_sectional_excess`）改为绝对收益（`label_mode=absolute`，
标签 = `future_ret = open[t+1+10]/open[t+1]-1`），会让模型学到市场方向，从而同时提升
**两个高市场收益折（F8、F10）**的股票组合超额收益，并把两者都推过零；同时允许对照折 F3
在事前经济容忍阈值内让出部分超额。**唯一判定规则见 §3.2，本节不单独构成判据。**

### H0（对立假设）
改变标签**不改变**失败折的结论：F8 或 F10 的超额仍 ≤ 0，或三折联合通过数仍低于设定门。

### 必须先承认的前提（防止机制误读）
- `LABEL_MODE=excess` **推不出**组合 beta≈0：同日去均值只改变个股标签的相对位置，
  不改变 long-only top-10 组合对市场的暴露。因此本实验是**假设检验**，不是「已证明的修复」。
- 已知描述统计（**不是因果结论**）：十折策略 vs 沪深300 半年收益的**样本内**回归，
  剔除 F1 极端值后 **n=9**：`beta=+0.275, alpha=+4.42%/半年, r=+0.385`。
  该统计 **n=9（全十折为 n=10）**，仅为描述，不得当作机制证据。

## 2. 实验设计

### 2.1 折选择（事后选择，理由写死）
只重训 3 折：

| 折 | v2 失败原因 | 选择理由 |
|---|---|---|
| F3 | 收益为负（`annualized_return=-20.97%`，`excess=+6.25pp`） | 唯一「负收益折」代表，用作**低市场收益折对照** |
| F8 | 超额为负（`annualized=+14.20%`，`excess=-10.43pp`，基准 +24.64%） | 牛市跑输折 1 |
| F10 | 超额最负（`annualized=+9.81%`，`excess=-31.07pp`，基准 +40.88%） | 牛市跑输最严重折 |

F3 是本轮**唯一对照折（n=1）**；F8/F10 是两个处理目标折。其余 7 折**不重训、不重跑**，
也不进入任何汇总。

### 2.2 两个变体（除标签外完全相同）

| 变体 | 标签 | 作用 |
|---|---|---|
| A | `label_mode=excess` | 基线复现校验（必须复现 v2 现有结果） |
| B | `label_mode=absolute` | H1 处理组 |

其余配置逐项固定，与 v2 预注册一致：

- 折集 `v2`（`walkforward_folds_v2.py`）、`train_protocol=expanding`、`TRAIN_START=2015-07-01`
- `HORIZON=10`、`SEQ_LEN=60`、52 类 `EMDLoss`、`CS_RANK=True`、`MKT_FACTORS=True`
- `NORMALIZE=relative`、`ROLLING_SCOPE=e5`、`cap=None`（`--max_windows_per_code 0`）
- `seed=42`、`patience=5`、`epochs=50`、`batch_size=1024`、`lr=1.2e-3`、`num_workers=2`
- `scheduler=CosineWarmup`、`warmup_epochs=3`、早停指标 `val RankIC`
- 训练栈不接触 test 窗（`walkforward_train` 将 TEST_START/TEST_END 置 None）

### 2.3 评测链路
每折每变体：训练 → 完整日历推理（`walkforward_fullcalendar.py`，`inference_only=True`，
`require_labels=False`）→ 回测（`walkforward_eval.py --backtest`，`price_basis=raw`、
`fee_mode=historical`、`st_policy=roster`、`--fold-set v2`）。

### 2.4 主指标（唯一用于判定）
取自 `backtest.json` 的：

- `primary.target.annualized_return`（策略年化，声明窗口径）
- `primary.target.excess`（= 策略年化 − 声明窗基准年化）

辅助报告（不参与判定）：`primary.target.excess_align`、`primary.target.excess_actual`、
`primary.rolling.*`、`peak_holdings`、`test_days`。

## 3. 判定规则（跑之前写死，禁止事后修改）

### 3.1 定义
- `Δexcess_i = excess_absolute_i − excess_excess_i`，单位 **pp**，逐折计算（i ∈ {F3, F8, F10}）。
  其中 `excess_excess_i` 取**变体 A 本轮实测值**（若变体 A 复现通过，则与 v2 现有值等价）。
- `Δannualized_i` 同法计算，仅作辅助解释。
- 三折**联合通过**（描述性）：某折同时满足 `annualized_return ≥ 0` 且 `excess > 0`。
  基线（v2 现状）三折联合通过数 = **0/3**。

### 3.2 唯一判定规则（写死，删除了此前与硬规则矛盾的表）

先判复现门（§4.5）：**A 未复现 → 整个实验判「无效（不复现）」，不进入 H1 判定。**

在 A 复现（逐位/1 ULP）通过的前提下，H1 **只有一个充要条件**：

> **H1 成立的充要条件是：F8 与 F10 的 `Δexcess` 均 > 0 且均转正（由 `excess ≤ 0` 变为 `excess > 0`），同时 F3 的 `Δexcess ≥ −3.0 pp`（X 事前写死，理由见 §3.3）。若 F8 或 F10 任一 `Δexcess ≤ 0`、或任一未转正（`excess_absolute ≤ 0`），则 H1 不成立，无论其它折如何。**

由此得到三分组（互斥、穷尽，描述性分组而非显著性检验）：

| 结果分类 | 条件 |
|---|---|
| **支持 H1** | `Δexcess_F8 > 0` **且** `Δexcess_F10 > 0`；**且** F8 与 F10 的 `excess_absolute` 均 > 0（两者都转正）；**且** `Δexcess_F3 ≥ −3.0 pp` |
| **与 H1 不一致** | `Δexcess_F8 ≤ 0` **或** `Δexcess_F10 ≤ 0`；**或** F8/F10 任一 `excess_absolute ≤ 0`（未转正） |
| **不确定 / 需更多折** | F8/F10 均 `Δexcess > 0` 且均已转正，但 `Δexcess_F3 < −3.0 pp`；或极端值/缺产物/复现门部分失败 |

补充说明（不改变上面的充要条件）：
- 此前版本出现的「至少一折转正即支持 H1」表述**已删除**；任意「只有一个改善」「只有一个转正」的情形一律落入「与 H1 不一致」。
- 三折联合通过数（`annualized_return ≥ 0` 且 `excess > 0`）只作**描述性计数**（基线 0/3 → 处理组 x/3），**不得**与其余七折合并成 x/10。

### 3.3 对照折容忍阈值 `X = 3.0 pp` 的设定理由（事前写死）
- 本轮对照折只有一个（F3，n=1），任何「显著性」判断都不成立，故用**经济容忍阈值**而非统计检验。
- `X=3.0pp` 的取法：约等于本轮关注的最小失败幅度（F8 −10.43pp）的 **1/3.5**，也小于 v2
  邻域平台容差（单折 15pp 极差、±5pp 带宽）的 1 档；含义是「允许对照折让出一定收益，
  但让出幅度不得超过失败折所需改善量的三分之一量级」。
- 该阈值是**事前经济约定**，不是从本轮结果反推，也不是显著性水平。

## 4. 有效性边界（写死，不留给事后解释空间）

### 4.1 折选择是事后选择，不是干净 OOS

F3/F8/F10 是**看过 v2 十折结果后按失败挑选**的。因此本轮是**开发期/事后选折诊断**：

- 不恢复成干净样本外（OOS）；
- **不能替代** v2 主协议的正式判据；
- **不得推断**十折泛化行为；
- **特别禁止**把「三折 absolute 结果」与「其余七折的旧 excess 结果」拼成任何形式的
  「新版十折 / 8/10」或类似汇总指标。**若报告中出现跨变体拼接的汇总折数，视为无效。**
- H0/H1 的判定**只对本轮三折的可观测终点**成立，不外推到十折或未来窗口。

### 4.2 「绝对标签→学到市场方向→改善超额」是机制假设，需中介证据

- 三折收益改善**只支持处理效应（treatment effect）**，不足以单独证明「beta 中介」这一根因机制。
  若要在结论中提及机制，必须同时给出**中介证据**（例如逐折/逐日组合收益对市场收益的
  beta 或暴露的**前后变化**，并说明其口径与局限）；没有中介证据时，结论只能写到
  「处理组收益/超额变化」，**不得**写「证明了 beta 是根因」。
- 对照折 F3 只有 **n=1**，**无任何统计显著性依据**：
  - 文档、报告、回复中**禁止使用「显著」/「不显著」**这类统计用语来描述该对照；
  - 事前写死**经济差异容忍阈值** `X = 3.0 pp` 与三分组，且**唯一判定规则以 §3.2 为准**；
    §3.2 的充要条件要求 F8 与 F10 **都改善且都转正**，不是「至少一个转正」；
  - 明确标注 **n=3（其中对照仅 n=1）**，分类是**描述性分组，不是显著性检验**。

### 4.3 运行判活（分阶段，不要求四证齐全）

**A. 运行中（in-flight）判活**
- 主依据：**真实 PID 存在** + **命令身份匹配**（命令行/创建时间能对上本轮任务，避免 PID 复用误判）。
  台账记录 PID 与命令全文即可，不需要复杂守护。
- 辅助依据：CPU 时间推进 / 日志文件 mtime 推进 / 日志内容前进。这些只作**活跃性旁证**，缺失不算死亡。
- **明确允许**：数据加载、feature cache 构建、首个 epoch 完成前**没有模型产物是正常的**，不得因此判死亡。

**B. 完成（finished）判定**
- 必须：**子进程退出码 == 0**，**且**所需产物存在并可校验（训练=`best_model.pth`+`run_identity.json`+`epoch_metrics.json`；
  推理=`preds.npz`+`preds_meta.json`；回测=`backtest.json`）。
- 退出码 0 且产物齐全可校验 → `finished`。
- **产物不完整 + 退出码非零** → `failed`。

**C. 不确定（unknown）**
- 进程探测失败、或证据互相冲突（如 PID 不存在但日志仍在推进 / PID 存在但命令行不匹配）→
  判 `unknown`，**不是 dead**。
- **不得从日志文本推断退出码**：退出码只能来自拥有子进程对象的启动器（`Start-Process -PassThru`
  的 `$p.ExitCode`）。日志出现「训练完成」不等于 ExitCode==0，台账空白即视为 `unknown`。
- `unknown` 状态下：**不自动重启**，保留 PID/日志/产物证据，停止该任务链并报告。

**D. 禁止事项**
- 禁止在**未确认死亡**时重启同一任务（避免重复训练/覆盖产物）。
- 禁止因 `pane_dead=0` 反复空等；也禁止把 `pane_dead` 单独当死亡判据。
- 同一 GPU **顺序**执行训练，不并发重训争显存；**不更新共享 venv**（不改依赖、不 `uv sync`、不 `uv run`）。

**E. 运行台账**
每次训练启动落一条台账（`tmp/beta_diag_ledger.tsv`，原始路径；worktree 已清理，归档副本见
`D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\beta_diag_ledger.tsv`），字段：
`命令全文` / `任务名(折+变体)` / `启动时间` / `PID` / `退出码` / `日志路径` / `产物路径`。
退出码由启动作业（`tmp/run_train.ps1` / `tmp/queue_driver.ps1` 的 `Start-Process -PassThru`；
归档副本见 `D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\run_train.ps1` 与
`D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\queue_driver.ps1`）
在子进程真正结束后写入；等待方（另一条队列）只读取台账，**不得补写**。
判活时同时检查：① `tmux list-panes -t <sess> -F "#{pane_dead} #{pane_dead_status}"`；
② 台账该任务 PID 是否仍在（`Get-Process -Id`）；③ 日志 mtime/内容是否推进；④ 产物是否落盘。
按 A/B/C 三档归类后再判定，**不以单一证据下结论**。等待超时 → `unknown` → 停链，不进入下游阶段。

### 4.4 样本量标注必须精确

涉及回归/描述统计时，`n=10`（全十折）与「剔除 F1 后 `n=9`」**必须分开标注**，不得把剔除 F1 的
回归仍标成 n=10。本轮三折为 **n=3，其中对照折 n=1**。

### 4.5 复现门（变体 A 必须先过）

变体 A 必须与既有 `logs/walkforward_v2_core013_fullcalendar_bt/F3|F8|F10/backtest.json`
逐字段对照 `primary.target.annualized_return` 与 `primary.target.excess`。判定标准是
**数值逐位相等**，不是业务容差：

| 状态 | 条件 |
|---|---|
| **复现通过** | 两个字段均与 v2 参考**逐位相等**（差 = 0，或仅浮点末位 1 ULP 内） |
| **未复现（停止该折，只报告）** | 任一字段差 > 1 ULP |
| **`best_epoch` 不同但两指标逐位相同** | 允许继续，但必须记录 `best_epoch` 差异与实际 `epochs_run` |
| **缺产物 / 对照文件缺失** | 视为未通过复现门（`unknown`），停链报告 |

判定实现：`tmp/queue_driver.ps1`（原始路径；worktree 已清理，归档副本见
`D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\queue_driver.ps1`）的 `Test-Repro` 用 `DoubleToInt64Bits` 计算 ULP 距离，
逐折逐字段输出 `A` 值、`v2` 值、差值、ULP 距离与 ok 布尔，并在 `best_epoch` 不同时打印
`REPRO <fold> NOTE`。**不得**用 0.10pp 之类业务容差作为「是否复现」的标准；0.10pp 量级
只允许出现在结果分类的经济差异讨论里（本实验实际未使用该阈值）。

未复现时必须写清差异来源属于**配置漂移**（代码/参数/数据不同）还是**环境漂移**
（torch/cuDNN/GPU/workers），不得继续烧算力，不得用 B 变体结果替代，也不得把该折 A 结果
当作 H1 的对照基线。

#### 4.5.1 逐 epoch 对比（训练结束后立即执行，不等全部折跑完）

每折 A 训练一结束，必须**立即**与 `logs/walkforward_v2/<fold>/run_s42/epoch_metrics.json`
做逐 epoch 对比（实现：`tmp/epoch_ulp_compare.ps1`，由 `tmp/epoch_ulp_monitor.ps1` 在检测到
`epoch_metrics.json` 落盘后自动触发；原始路径为 `tmp/<file>`，worktree 已清理，归档副本见
`D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\epoch_ulp_compare.ps1` 与
`D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\epoch_ulp_monitor.ps1`）：

- 逐 epoch 比对 `train_loss`、`val_loss`、`val_rank_ic`，用 `DoubleToInt64Bits` 算 ULP 距离；
- 同时比对 `best_epoch`、`epochs_run` 与 epoch 条数；
- epoch 条数不同 → `NOT_REPRODUCED`；任一字段 ULP > 1 → `NOT_REPRODUCED`（停链报告）；
- ULP = 1 → `REPRODUCED_WITH_1ULP_DIFF`（记录）；全部 0 → `REPRODUCED_BIT_IDENTICAL`。

A_F10 实测：6/6 epoch 全部 `train_loss`/`val_loss`/`val_rank_ic` **0 ULP**，`best_epoch=1`、
`epochs_run=6` 与 v2 相同。

#### 4.5.2 `preds.npz` 字节对比的正确读法（防误读）

A_F10 的 `preds.npz` 与 `logs/walkforward_v2_fullcalendar/F10/preds.npz` 的 **SHA256 完全相同**
（`6896d53d709819ece38e04dc9c13ba4cba1ea59168d0962db8e5be4e35cb8626`）。

若改用逐数组比较，会看到 `true_ret` 的 `np.array_equal` 为 `False`——这**只是 IEEE-754
`NaN != NaN` 的语义**，不代表数值差异：实测 `NaN` 位置（该折 56,395 个无标签样本）与所有
有限值**完全一致**，`exp_ret` / `dates` / `codes` 逐位相同。因此记录口径固定为：

> `preds.npz` 一致性以 **SHA256 相同** 为判据；逐数组比较仅供诊断，`true_ret` 的
> `array_equal=False` 在 NaN 位置一致时必须记为「一致」，不得写作「有差异」。

### 4.6 口径隔离（不改变 v2 正式结论）
- 不修改 `docs/research/walkforward_prereg_v2_20261109.md`（冻结文件）。
- 不写 `logs/walkforward_v2*`、`logs/walkforward_d0*`、`logs/KEEP` 下任何文件（只读引用）。
- 本轮全部产物落 `logs/beta_diag/`（训练/推理/回测分别子目录），v2 主产物只读比对。
- 本轮**不重算** v2 的 `summary.json` / `verdict.json`，不生成任何「新版十折」汇总。
- 本轮结论的宣告范围：仅 F3/F8/F10 的三折诊断；v2 正式判据 `#4=6/10, passed=false` **保持不变**。

## 5. 成本预算与止损

### 5.1 实测参考（同一机器、同一 parquet、bs1024/workers2）
- F10：`n_train=8,104,687`，实测 **683 s/epoch**，`best_epoch=1`，`epochs_run=6`。
- F3：`n_train=4,184,249`，`best_epoch=8`，`epochs_run=13`。
- F8：`n_train=6,901,827`，`best_epoch=8`，`epochs_run=13`。

### 5.2 预算（单卡顺序执行）
| 阶段 | 预计 |
|---|---|
| A：F10 复现校验 | ≈ 70 min（先跑，作为门） |
| A：F3 + F8 | ≈ 200 min |
| B：F3 + F8 + F10 | ≈ 290 min |
| 推理（6 次全日历） | ≈ 30–60 min |
| 回测（6 次，18 点 target 网格 + 5 点 rolling） | ≈ 120–180 min |
| **合计上界** | **≈ 13 h**（不含缓存冷建） |

### 5.3 止损
1. A 的 F10 未过复现门 → 停止，不跑 B。
2. 任何折训练日志出现 NaN loss / 无任何 epoch 改善（`best_model.pth` 未生成）→ 该变体该折判 `failed`，停止后续。
3. 剩余磁盘 < 50 GB 或可用内存 < 2 GB → 暂停并报告。
4. 总 wall clock 超过 **24 h** → 停止，报告已完成部分。

## 6. 禁止事项（汇总）

1. 不修改 v2 预注册；不写 v2/D0/KEEP 产物目录；不重算 v2 summary/verdict。
2. 不把三折结果与其余七折拼成任何「十折 / x10 / 8/10」汇总。
3. 不用「显著 / 不显著」描述 F3 对照；不宣称「低 beta 是根因」「实现市场中性」。
4. 不在主工作区 `D:\code\cnn_full_20260905\cnn` 改代码；不 stash/reset/切主分支。
5. 不用 `uv run` / `uv sync`（禁改共享 venv）。
6. 不在未确认死亡时重启任务；不并发占 GPU。
7. 不伪造数据：未跑完就报告进度与缺口。

## 7. 代码改动承诺（若需要）

变体 B 需要把 `label_mode` 贯通到 `scripts/research/walkforward_train.py`（当前 `build_fold_args`
写死 `args.label_mode = "excess"`，且无 CLI 旋钮）。允许的**最小改动**：

1. `walkforward_train._build_parser` 增加 `--label_mode {excess,absolute}`，默认 `excess`。
2. `build_fold_args(..., label_mode: str = "excess")` 增加关键字参数，内部 `args.label_mode = label_mode`。
3. `train_fold` 传入 `opts.label_mode`。

验收证据要求：
- `excess` 路径行为不变：`build_fold_args` 默认值单测仍断言 `args.label_mode == "excess"`；
  且 A 变体（F10）能复现 v2 结果（§4.5），这是最强的行为等价证据。
- `tests/unit/scripts` 相关子集 + `ruff check .` 全绿。
- 除上述 3 处外不改任何文件；`git diff --stat` 必须只包含这些。

## 8. 产物布局

```
logs/beta_diag/
  A_train/F{3,8,10}/run_s42/{config.json,run_identity.json,epoch_metrics.json,best_model.pth,training.log}
  B_train/F{3,8,10}/run_s42/...
  A_infer/F{3,8,10}/{preds.npz,preds_meta.json}
  B_infer/F{3,8,10}/...
  A_bt/F{3,8,10}/backtest.json
  B_bt/F{3,8,10}/backtest.json
  beta_diag_table.json        # 三折 A/B 对照 + Δ + 分类
tmp/beta_diag_ledger.tsv      # 运行台账（原始路径；归档副本见归档根 worktree\tmp\）
```

（`logs/` 已被 `.gitignore` 忽略；台账在 `tmp/`。）

worktree 退役后，上述 gitignored 产物与 `tmp/` 运行证据已归档到
`D:\code\cnn_evidence\beta_diag_20261111\worktree\`（保留原相对结构，逐文件 SHA256 与路径映射见该归档根
`MANIFEST.md`）。这是这些产物当前唯一位置；上面两行是原始产出时的相对布局，不是当前路径。
`tmp/beta_diag_ledger.tsv` 的归档副本为
`D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\beta_diag_ledger.tsv`。

## 9. 判定输出模板（跑完后按此生成）

```
| 折 | 市场基准(声明) | A annual | A excess | B annual | B excess | Δannual(pp) | Δexcess(pp) |
| F3  | ... | ... | ... | ... | ... | ... | ... |
| F8  | ... | ... | ... | ... | ... | ... | ... |
| F10 | ... | ... | ... | ... | ... | ... | ... |

复现门（A vs v2 core013）：F10 {通过/部分/未通过}（Δannual=…pp, Δexcess=…pp, best_epoch=…）
三折联合通过（描述性）：A = x/3，B = y/3（n=3，禁止与其余七折合并）
判定：{支持 H1 | 与 H1 不一致 | 不确定/需更多折 | 无效（不复现）}
理由：逐条引用 §3.2 触发条件
限制：n=3（对照 n=1）；非 OOS；机制未验证（无中介证据）；不改变 v2 结论
```

## 10. 版本与时间事实（如实记录，不回填）

本文档由 v1.0 逐步修订到 **v1.2**。真实时序如下，**不声称「训练前已冻结完整版本」**：

| 时间 | 事件 |
|---|---|
| 2026-11-10 ≈18:50 | v1.0 初稿写成（假设、折选择、变体、判定规则、复现门、成本预算、代码改动承诺） |
| 2026-11-10 19:01:24 | **变体 A（excess）F10 训练启动**（PID 17440，`logs/beta_diag/A_train/F10/run_s42`） |
| 2026-11-10 ≈19:07 | 在 A 训练**已运行期间**补入 §4 有效性边界（事后选折、中介证据、判活、样本量） |
| 2026-11-10 19:15:20 | A F10 完成 epoch 1，`val_rank_ic=0.0974980285` 与 v2 同 epoch 逐位一致 |
| 2026-11-10 ≈19:30 | v1.1：按巡检意见补 §4.1–§4.4 四节边界 |
| 2026-11-10 ≈19:45 | **v1.2（当前定稿）**：统一 H1 唯一规则（§3.2）、删除「不显著」措辞、复现门改为逐位/1 ULP（§4.5）、删掉日志补 0 逻辑；**变体 B 尚未启动** |
| — | 变体 B（absolute）三个折：**未启动、未产出任何结果** |

因此本实验的有效性约束是**部分事后补写**的：
- §3 判定规则与 §3.3 阈值 `X=3.0pp` 在 **B 启动前**写死（B 至今未启动）；
- §4 有效性边界中「事后选折」「禁止跨变体拼接」等条目在 A 训练运行期间补入，
  这属于**约束加严**（收窄解读范围），不是放宽判定；
- **已查看过的数据**：v2 十折既有的 `backtest.json`/`summary.json`、A 变体 F10 的 epoch 1 指标；
- **未查看过的数据**：变体 B 的任何训练/推理/回测结果，A 变体 F3/F8/F10 的最终回测。

### 10.1 基准波动幅度的两个描述统计（引用巡检独立核实值，不重算）

两者**基准不同，不能互相否定**：

- **策略 − 全A等权**，十折 `{54.92, −13.95, −11.40, 13.31, −7.11, −3.62, 15.44, −0.57, 2.16, −21.85} pp`：
  mean = **+2.73 pp**，sample sd = **21.6736 pp**（n=10）。
- **策略 − 沪深300**，十折：sample sd **n=10 = 16.5953 pp**，**n=9 = 11.5513 pp**。

含义：十折超额的年际离散度在 **≈12–22 pp** 量级，取决于基准与样本量口径。因此任何单折
超额变动都不可能被当作「稳定改进」；这也是本轮只做描述性三分组、不做显著性检验的直接原因。
**16.59pp（沪深300 基准）不得用来否定 21.67pp（全A等权基准）。**

---

**冻结声明（如实版）**：

- §3.2 唯一判定规则、§3.3 阈值 `X=3.0pp`、§4.5 复现门：**在变体 B 启动前写死**，此后不得修改。
- §4.1–§4.4 有效性边界：在变体 A 训练运行期间补入（见 §10 时间表），属于约束加严。
- 结果产生后不得修改任何判定条款；若必须修改，只能新增版本并同时作废本版结果。
- 本文件与 `docs/research/walkforward_prereg_v2_20261109.md` 相互独立；后者未被修改。
