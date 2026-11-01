# 滚动验证预注册协议（2026-11-01 冻结，跑之前写死，跑之后不得改）

> 本文件是验收的唯一判据来源。任何偏离必须在报告里单列，不得静默修改。
> 目标（用户定义）：税后收益 ≥ 0 + 严格跑赢沪深300 + 任意日持仓 ≤ 10 只，三者同时成立。

---

## 1. 数据边界

| 项 | 冻结值 |
|---|---|
| 训练数据 | 目标口径 2013-01-01 ~ **2026-09-30**（含），F60 70 列；**实测可用边界为 2026-08-31**，见 §2.2 |
| 行情/标签口径 | `future_ret[t] = open[t+1+H]/open[t+1]-1`，H=10 |
| 基准 | `000300.SH` close-to-close，不扣费率 |
| 费用 | 买入佣金万2、卖出佣金万2、印花税万5（卖出单边）、过户费万1（双边）、最低佣金 5 元 |
| 滑点 | core σ-ADV v1 默认，不可配置 |
| 本金 | 1,000,000 元 |
| 持仓上限 | 10（`backtest/cnn_adapter/target_strategy.py` `_MAX_HOLDINGS`），硬约束 |

## 2. 滚动验证折划分（expanding window，10 折；其中验收 8 折 + 诊断 2 折）

每折：`train` 从 2013-01-01 起膨胀到 `val_start-1天`；`val` 半年（用于 early stop）；
`test` 紧随其后的半年（**唯一产出验收数字的窗口**）。val 与 test 不重叠，train 严格早于 val。

| 折 | train_end | val | test | 用途 |
|---|---|---|---|---|
| F10 | 2025-09-30 | 2025-10-01 ~ 2026-03-31 | 2026-04-01 ~ 2026-09-30 | **诊断，不验收**（跨烧样本） |
| F9 | 2025-03-31 | 2025-04-01 ~ 2025-09-30 | 2025-10-01 ~ 2026-03-31 | **诊断，不验收**（跨烧样本） |
| F8 | 2024-09-30 | 2024-10-01 ~ 2025-03-31 | **2025-04-01 ~ 2025-09-30** | **验收** |
| F7 | 2024-03-31 | 2024-04-01 ~ 2024-09-30 | **2024-10-01 ~ 2025-03-31** | **验收** |
| F6 | 2023-09-30 | 2023-10-01 ~ 2024-03-31 | **2024-04-01 ~ 2024-09-30** | **验收** |
| F5 | 2023-03-31 | 2023-04-01 ~ 2023-09-30 | **2023-10-01 ~ 2024-03-31** | **验收** |
| F4 | 2022-09-30 | 2022-10-01 ~ 2023-03-31 | **2023-04-01 ~ 2023-09-30** | **验收** |
| F3 | 2022-03-31 | 2022-04-01 ~ 2022-09-30 | **2022-10-01 ~ 2023-03-31** | **验收** |
| F2 | 2021-09-30 | 2021-10-01 ~ 2022-03-31 | **2022-04-01 ~ 2022-09-30** | **验收** |
| F1 | 2021-03-31 | 2021-04-01 ~ 2021-09-30 | **2021-10-01 ~ 2022-03-31** | **验收** |

### 2.1 验收折 vs 诊断折

**验收只用 F1–F8**（8 个 test 窗，覆盖 2021-10-01 ~ 2025-09-30，4 年，两两不重叠、首尾相接），
因为它们的 train/val/test 全部早于 2026-01-01，不触碰烧样本红线。

**F9/F10 仅作诊断**：其 test 窗（2025-10 ~ 2026-09）含 2026-01~08 烧样本，任何数字只能写进
「诊断」一节，**不得进入 §5 判据计算，不得作为通过与否的依据**。报告里必须把两组分开列表。

### 2.2 数据可用边界（2026-11-01 实测，影响 F10）

训练 parquet `F60` 实际覆盖 **2013-01-04 ~ 2026-08-31**；`future_ret[t]=open[t+11]/open[t+1]-1`
要求 t+11 个交易日，故**可算标签日最晚到 2026-08-14**。

因此 F10 的 test 窗实际只有 2026-04-01 ~ 2026-08-14（约 4.5 个月，不是半年）。
这**不影响 F1–F8 验收**（它们最晚的标签日是 2025-09-30 区间内，数据完整）。
F10 报告时必须注明「窗口被数据边界截断」，且它本身只是诊断折。

延伸数据到 2026-09-30 已实测不可行（上游 `alpha_factor` 财务列与 DB 2026H1 合并报表回退，
硬补等于发明数据），详见 `docs/research/data_boundary_20261101.md`。

## 3. 模型与训练（冻结）

| 项 | 值 | 理由 |
|---|---|---|
| 模型 | CNNTransformer，F=80 / seq=60 / 52 类 / d_model=256 / nhead=8 / 4 层 | 现行主链路 |
| 归一化 | `relative`（E0） | 无状态、无 fit，跨折无 scaler 泄漏 |
| 标签 | `EXCESS`（截面超额） | 目标是截面排序；绝对收益含市场 beta |
| 损失 | EMDLoss（p=2, label_smoothing） | 主链路既定 |
| 优化器 | AdamW lr=3e-4, wd=1e-5, CosineWarmup（warmup 3） | 既定 |
| batch | 256 | 既定 |
| 早停 | **RankIC on val**，patience=**5**，max_epochs=50 | val CE 无区分力（历史实测贴常数基线） |
| seed | 主跑 42；补跑 123 / 2024 | 单 seed 先通链路 |
| 特征 | `CS_RANK=True` + `MKT_FACTORS=True`（16+11 列） | 既定默认 |

早停指标若 RankIC 不可用（实现缺失），回退 val loss 必须在报告里显式声明为「降级口径」。

### 3.1 训练集窗口下采样（算力约束，2026-11-01 修订）

**修订原因（纯算力，与任何 test 结果无关）**：实测 F8 全量训练集 9,227,603 窗口，
`0.085 s/batch × 36,045 batch ≈ 56 分钟/epoch`；8 折 × 50 epoch 需 40 小时以上，无法完成。

**修订内容**（只改训练集采样密度，**不改**模型/特征/标签/折划分/判据）：
- `max_windows_per_code = 250`：`data/reader.py` `build_groups` 的均匀采样（`np.linspace` 沿时间轴），
  每只股票保留 250 个窗口（约每 12 个交易日 1 个），时序覆盖完整。
  训练集降至约 1.3M 窗口 → ~10 分钟/epoch。
- `batch_size` 保持 256（不变）。
- `max_epochs` 保持 50，`patience` 保持 5（早停会让实际 epoch 数远低于 50）。

**为什么可接受**：相邻窗口重叠 59/60 天，信息高度冗余；均匀下采样保留全部时间跨度，
不引入未来信息、不改变标签定义。**代价必须写进报告**：训练样本变少可能削弱模型，
因此若最终判定不通过，必须区分「模型能力不足」与「策略本身不成立」——
后者需要至少一折用全量窗口复核。

**红线上限**：本修订在任何 test 结果产生之前写入，不得因看到 test 数字再调。


## 4. 回测策略族（每折在 test 窗独立跑）

两条模式都跑，**并列报告，不得择优**：

- **target 模式**（主）：`target_size ∈ {60,80,100,120,150,200}` × `sell_buffer ∈ {0,200,500}`
- **rolling 模式**（对照）：`topn ∈ {8,9,10,11,12}`

主参数（事前指定，不给事后挑选空间）：`target_size=100, sell_buffer=500` 与 `topn=10`。

### 4.1 rolling 模式的持仓上限（2026-11-01 修订，实测发现）

**实测事实**：`CnnOrderStrategy` 的 `top_n` 同时充当「排名带宽」和「实际持仓数」
（`backtest/cnn_adapter/order_strategy.py` `CnnOrderStrategy._rank_targets` 直接取 `ranked[:top_n]`），
**不受 `_MAX_HOLDINGS=10` 约束**。F8 实测 `topn=11 → peak=12`、`topn=12 → peak=13`，
**违反「任意日持仓 ≤ 10」的硬约束**。

**修订内容**：
- `topn > 10` 的档位**一律判为不满足持仓约束**（§5.1 第 3 条 FAIL），
  一律不得作为通过候选——这是硬约束，不因收益好看而放宽。
- 报告仍须**并列列出全部 5 档**（含违规档），并标注「持仓超限」。
- 因此 rolling 模式的**有效候选只有 `topn ≤ 10`**（`8/9/10` 三档）。
- `target` 模式已有 `_MAX_HOLDINGS` 硬 cap（`backtest/cnn_adapter/target_strategy.py`
  `slots = max(_MAX_HOLDINGS - held_count, 0)`），F8 实测全部档位 `peak ≤ 10`，**符合约束**。

**为什么不改代码**：`top_n` 的语义是「每日换仓的前 N 名」，缩小到 10 以内是策略定义本身；
强行加 cap 会让 `topn=12` 退化成 `topn=10`，掩盖真实语义。正确做法是按约束判 FAIL 并如实报告。


## 5. 验收判据（三条联合，全部满足才算通过）

### 5.1 三条硬指标（逐折计算，然后汇总）

1. **税后收益 ≥ 0**：`annualized_return >= 0`
2. **严格跑赢沪深300**：`excess = annualized_return - benchmark_annual > 0`
3. **持仓 ≤ 10**：核心引擎硬编码 `_MAX_HOLDINGS=10`；另由报告从逐日持仓明细复核峰值 ≤ 10

### 5.2 跨折一致性（滚动验证的意义所在）

4. **折数通过率**：8 个验收折（F1–F8）中满足 5.1 三条的折数 **≥ 7**（87.5%）。主参数为基准。
5. **符号不翻转**：8 个验收折的超额序列中，`excess>0` 的折不得与 `excess<0` 的折交替成「多数折负」——以「负超额折数 ≤ 3」表达。
6. **不靠单窗**：8 个验收折中剔除超额最高的一折后，剩余 7 折的**算术平均超额仍 > 0**。

### 5.3 参数稳定性（判断是否过拟合）

7. **邻域全正**：主参数一阶邻域（`target_size` 的 ±一档、`sell_buffer` 的相邻档）内，**8 个验收折每一折**的超额符号与主参数一致（不出现主参数正、邻域负）。
8. **排名一致**：参数取值在两窗口（各验收折 test 与全样本拼接）的排名 Spearman 相关 **≥ 0.5**；否则判定「档位差异是噪声」，主参数不得作为结论。
9. **平台高度**：主参数所在平台的超额极差 ≤ 15 pp（同一验收折内相邻档最大差值）。

### 5.4 因果性（第 2 条用户要求）

10. **无未来函数**：`tests` 中存在可执行断言；audit 报告给出 3 项证据：
    a. 特征在 `t` 日只依赖 `≤ t` 的原始行（`_transform_context` 行不得出现在标签日）
    b. 标签 `future_ret[t]` 只用 `t+1..t+11`
    c. 训练/验证/测试三段的日期严格不交叠，且 scaler 只在 train 上 fit

**全部 10 条满足 → 通过；缺任一条 → 不通过，逐条写明缺哪条。**

## 6. 输出物（每折每参数一套，不允许只报最好的）

- `logs/walkforward/F{k}/metrics.json`（附 config_hash + data_fingerprint）
- `logs/walkforward/F{k}/preds.npz`（4 键，H=10，经 horizon 自证）
- `logs/walkforward/summary.json`（8 个验收折 × 全参数网格的汇总矩阵；F9/F10 诊断折单列不入矩阵）
- `docs/research/walkforward_validation_<date>.md`（报告，含全部折全部档位表格）

## 7. 明确禁止

1. 用 test 期结果回选参数或回选模型
2. 只报通过的那一折/那一档
3. 拿 H≠10 的缓存做回测
4. 在报告里把「部分通过」写成「通过」
5. 事后修改本协议的判据阈值

---

## 8. 分批入场 / 分批退出策略族（2026-11-01 冻结，先于任何分批收益数字）

> 本章只**追加**策略族与判据，不改 §2 折划分、§3 模型、§4 既有网格，也不改 §5.1–§5.4
> 的任何阈值。分批族的一切参数与判据在原协议之外另立，并以 §8.4 第 11–13 条并入验收。

### 8.1 现有 staged 机制的能力边界（实施前实测结论）

| 问题 | 结论 |
|---|---|
| `run_staged_window()` 入参 | `window: WindowDefinition`（`anchor_date` + `evaluation_end` + `execution_calendar`，要求 `evaluation_end` 之后**恰好 3 个** buffer 交易日）、`config: StagedWindowConfig`（`source_id` / `signal_file_sha256` / `checkpoint_sha256` 字节级 pin）、`signal_parquet_path`、`market: MarketDataProvider` |
| 能否直接吃 `preds.npz` | **不能**。只吃 signal Parquet，且必需列 `trading_date/instrument_id/exp_ret/status/buy_eligible`，并对整文件做 SHA-256 强校验；npz 四键（exp_ret/true_ret/dates/codes）无 `status`/`buy_eligible`，也不带文件 pin |
| 支持的 tranche 维度 | 批次数固定 1（B1 / C70）或 3（S1 / S2）；间隔**硬编码** 0/3/6 交易日；比例**硬编码**等分 1/3（C70 只投 70%）；无「递减/递增」权重 |
| 排名连续性约束 | 仅 S2，且只对 `t6` 生效（`_tranche_history_ok` 从 `start+4` 起查）；S1 无约束 |
| 退出能否分批 | **不能**。`_exit_sell_orders` 一次性卖出全部可卖股数，无分批、无止损批卖 |
| 与 `target_strategy` 的 `_MAX_HOLDINGS` 如何共存 | 不共存。staged 用**五槽**预算（`budget_per_episode = initial_cash / 5`，`open_episode` 上限 5 槽），买入带硬编码 `rank ≤ 5`、退出 `rank ≥ 11`；结构上最多 5 只持仓，`≤10` 由 core 快照断言兜底 |
| 能否直接复用 | **不能**。它服务 W1/W2 单窗 + 冻结信号 Parquet 链路，且 `staged_candidate_runner.py` / `staged_allocation.py` / `staged_order_strategy.py` 等 14 个文件被 `w1_prefix/prefix_attestor.py` 的源码 SHA pin 覆盖（该 pin 为**故意保留的红项，禁止修绿**） |

**最小改造方案（本章采用）**：不改 staged 三件套，新增并行实现 + 独立 sweep 脚本，复用
core 订单引擎（`run_account_backtest_from_orders`）、`CnnPredictionAdapter`、`CnnMarketDataProvider`、
`CostConfig`、`evaluate_account` 与既有 benchmark 口径：

- 新增 `backtest/cnn_adapter/batched_order_strategy.py`：`BatchedPolicy`（纯参数）+
  `BatchedOrderStrategy`（订单意图生成，结构上限 10 槽、支持入场分批 / 退出分批）；
- 新增 `scripts/research/staged_policy_sweep.py`：吃 `preds.npz` + 折 test 窗，跑 §8.2 网格，
  落盘 `logs/walkforward/{fold}/staged_backtest.json`（结构与 `backtest.json` 对齐 + `staged` 段），
  并逐日复核实际持仓峰值；
- 零改动：`target_strategy.py`、`order_strategy.py`、`staged_*` 全部保持原语义。

### 8.2 网格（19 次运行：16 分批 + 3 外部对照，总组合数 ≤ 30）

共同口径（所有分批策略）：本金 1,000,000、费用同 §1、滑点 core σ-ADV v1、执行 T+1 开盘、
持仓上限 10、年化基数 242、终值 `final_liquidation=force`（与 §4 对照组同口径）。

**A 档：主族全因子（12）** `N ∈ {2,3}` × `k ∈ {1,3}` × `w ∈ {equal, front, back}`
其余固定：`entry_band=10`、`exit_rank=20`、`continuity=off`、`exit_tranches=1`。

**B 档：主参数一阶扰动（3）** 以 `A_N3_k3_equal` 为基线：
`continuity=on`、`exit_tranches=2 (k_exit=3)`、`exit_rank=10`。

**C 档：分批族退化对照（1）** `N=1`（一次全入）、`entry_band=10`、`exit_rank=20`、全卖退出。
用于把「分批」与「紧退出+10 槽」两个效应分离。

**外部对照（3，§4 既有主参数，必须并列）**：`target 100/500`、`target 100/0`、`rolling topn=10`。

**主参数（事前指定）**：`A_N3_k3_equal`（即 N=3、k=3、等分、无连续性、全卖退出、band 10、exit_rank 20）。

维度取值理由：

| 维度 | 取值 | 理由 |
|---|---|---|
| N（批次数） | 1 / 2 / 3 | 1 = 退化对照；3 是 S1/S2 既有先例且现金缓冲足以覆盖单日跳空；>3 在 10 槽 × 半年窗下交易次数与成本上升过快 |
| k（间隔，交易日） | 1 / 3 | 1 = 最快摊平；3 = S1 先例（且与 H=10 预测窗口同量级，避免批次跨出信号有效期） |
| 权重 | equal / front(50/30/20) / back(20/30/50) | equal 无偏；front 押「信号即有效」；back 押「等确认」——三者覆盖单调权重两端，避免连续权重调参 |
| 连续性 | off / on | on = S2 语义（批次间排名必须始终在前 band），检验「追涨式补仓」是否放大回撤 |
| 退出 | 全卖 / 2 批（间隔 3） | 全卖 = 与 target 语义可比；2 批检验「排名恶化后留一半」是否减少错误清仓 |
| exit_rank | 20（主）/ 10（敏感性） | 20 与 `entry_band=10` 构成 10 名滞后带（对应 target 的 buy/sell buffer 思想）；10 检验退出紧度敏感性 |
| entry_band | 10（固定） | 与持仓上限同值，避免「带宽 > 槽位」造成的候选集虚高 |

### 8.3 分批策略的精确定义（实现即契约）

1. **排名**：`exp_ret` 降序、并列按 `instrument_id` 升序（与 target/rolling 同源）。
2. **建仓**：信号日 D 上，若 `rank ≤ entry_band` 且不在占用集，则开 episode；
   占用集 = 正持仓 ∪ T+1 锁定 ∪ 未完成建仓的 episode ∪ 退出中的 episode，
   **占用集达到 10 即不再开新 episode**（结构上限）。
3. **第 i 批预算** = `决策日 NAV / 10 × w_i`（`w` 和为 1），同日多笔总和超过
   `可用现金 × 0.995` 时按比例整体缩放（**不预估当日卖出回款**，保守口径）。
   买入以 `cash_amount` 下单，股数由 core 按成交价 + 费用折算整手向下。
4. **批次日程**：第 i 批在信号日 `D + i×k`（信号日即缓存覆盖的全部交易日）发出；
   单批未成交（core 拒绝：零手/涨停/现金不足）不重试，计划内其余批次照常发出。
   若全部批次都已发出、次一信号日收盘该 code 仍无持仓，则该 episode 结束并记
   `abandoned`；该 code 必须先跌出 `entry_band`，才允许重新开 episode
   （避免同一拒单在带内日复一日重试）。
5. **连续性（可选）**：第 i 批发出前，需 `D..D+i×k` 每个信号日的 rank 存在且 `≤ entry_band`；
   任一不满足则**取消该 episode 剩余批次**（已建仓位保留，按退出规则处理）。
6. **退出**：任一日 `rank > exit_rank` 即启动退出（缺预测视为非退出信号，持有不动，与
   `target_strategy` 同口径）。`exit_tranches=1` 全卖可卖量；`exit_tranches=2` 先卖
   `建仓股数 / 2`（整手向下，且不超过可卖量），`k_exit=3` 个信号日后清掉剩余可卖量。
   退出一旦启动即单向完成，中途排名回升不撤销；启动退出的同时取消该 code 未发出的建仓批次。
7. **缺失/空截面**：当日无该 code 预测 → 不触发退出、不建仓（不猜测资格）。
8. **持仓上限复核**：除结构保证外，sweep 从 `result.account_snapshots` 逐日统计
   `shares>0` 的代码数，任一日 > 10 即该策略该折判 FAIL 并写入 `violations`（含日期）。

### 8.4 验收判据追加（第 11–13 条，与 §5 并列；不改 §5 阈值）

11. **对照组并列报告**：分批族任何结论必须与 §8.2 的 3 个外部对照（target 100/500、
    target 100/0、rolling topn=10）**及** `C_batch1_n1` 退化对照同时列出；只报分批、或用
    不同口径的旧数字替代对照，一律视为未完成。
12. **税后收益 ≥ 0 为硬门槛**：任何折 `annualized_return < 0` 即该折 FAIL，
    **不因 `excess > 0` 放宽**（F1 主参数 −31.0%/+1.0pp 就是这一类，已判 FAIL）。
13. **批次维度稳定性**（与 §5.3 同口径、同阈值）：主参数（`N=3,k=3,equal`）的一阶邻域为
    `N=2,k=3,equal` 与 `N=3,k=1,equal`；要求
    a. 每一折邻域超额符号与主参数一致（同 §5.3 第 7 条）；
    b. 邻域超额极差 ≤ 15 pp（同 §5.3 第 9 条）；
    c. 档位排名 Spearman ≥ 0.5（同 §5.3 第 8 条）。
    任一条不满足 → 判定「批次差异是噪声」，分批族不得单独作为通过结论。

**通过口径**：分批族若要替代 §4 主参数成为结论，须同时满足 §5.1/§5.2/§5.4 全部十条
（以该策略为主参数重算）+ 第 11–13 条。仅「分批族某一折超额更高」不构成通过。

### 8.5 报告要求

- 每折输出 `logs/walkforward/{fold}/staged_backtest.json`，含全部 16 个分批策略 + 3 个对照，
  不得只落盘最好的几档；
- 报告须给出：逐折逐策略 `annualized_return / excess / peak_holdings / turnover`、
  `holdings_violation` 清单、批次取消数、`exit_tranches` 实际成交笔数；
- 「一次进出 vs 分批」的差异必须按折给出，不接受只给全样本均值。

### 8.6 试算与冻结声明

**冻结先于数字**：§8.1–§8.5 的全部参数、网格与判据在本章写入时即固定，此后不得修改。

写入前唯一的试算是在 F1 test 窗复跑 §4 主参数 `target 100/500`（14.7 s，
年化 −0.3101、峰值持仓 10，与既有 `logs/walkforward/F1/backtest.json` 逐位一致），
目的仅为确认回测接口与既有产物同源；**该试算未参与网格设计，也未产出任何分批策略数字**。

本章写入后的接口冒烟（**仅验证接口连通，未参与网格设计**）：
F1 test 窗、`--out-root tmp/staged_trial`、`--only` 单点运行 `C_batch1_n1` 与
`A_N3_k3_equal`（各约 19 s），确认 `BatchedOrderStrategy` → core 引擎 → `evaluate_account`
链路可跑、逐日持仓峰值可复核、三个外部对照可同口径并列；产物留在 `tmp/staged_trial/` 等
`tmp/` 子目录，**未写入 `logs/walkforward/`**，也不作为任何折的验收数字。

冒烟暴露的唯一口径问题是「core 拒绝单批后是否重试」。据此**只澄清了 §8.3 第 4 条的措辞**
（改为「计划内其余批次照常发出；全部批次发出后仍无持仓则 episode 结束并记 `abandoned`，
须先跌出买入带才可重开」），**未改动任何参数、权重、间隔、档位数量或判据阈值**。
冒烟中出现的单点收益数字不参与本章任何取值决定，也不得作为结论引用。

### 8.7 实施与调用（本章唯一实现，2026-11-01）

| 文件 | 作用 |
|---|---|
| `backtest/cnn_adapter/batched_order_strategy.py` | `BatchedPolicy`（§8.2 单点参数，构造期校验）+ `BatchedOrderStrategy`（§8.3 订单生成）+ `peak_holdings` / `holdings_violations`（§8.3 第 8 条复核） |
| `scripts/research/staged_policy_sweep.py` | `build_grid()` 冻结网格、`run_staged_fold()` 单折全量跑、`summarize_fold()` §8.4 第 13 条、`--summary` 跨折汇总 |
| `tests/unit/backtest/test_batched_order_strategy.py` | 权重表 / 参数校验 / 批次日程 / 连续性 / 分批退出 / 10 槽上限 / 真实 core 引擎小样本 |
| `tests/unit/backtest/test_staged_policy_sweep.py` | 网格规模与唯一性、主参数在网格内、邻域判据 |

零改动清单：`target_strategy.py` / `order_strategy.py` / `staged_allocation.py` /
`staged_order_strategy.py` / `staged_candidate_runner.py` / `walkforward_folds.py` /
`train.py` / `data/` 全部未改（staged 三件套仍由 `w1_prefix/prefix_attestor.py`
的源码 SHA pin 锁定，改动会使该红项从「故意保留」变成「真实回归」）。

调用：

```bash
# 单折全网格（16 分批 + 3 对照）→ logs/walkforward/F1/staged_backtest.json
uv run --project . python -m scripts.research.staged_policy_sweep --fold F1
# 跨折汇总 §8.4 第 13 条 → logs/walkforward/staged_summary.json
uv run --project . python -m scripts.research.staged_policy_sweep --summary
```

接口契约：输入 `preds.npz` 四键（`exp_ret/true_ret/dates/codes`），不做 horizon 重算，
只沿用 `preds_meta.json` 已记录的 `label_mode` 与 `verified_horizon`（缺失时才按
checkpoint 重跑自证；缺 checkpoint 则结果标 `UNVERIFIED`）。输出 JSON 顶层
`fold / preds / horizon_verification / test_days / benchmark / prereg / staged / primary / criteria`，
其中 `staged.grid` 为 16 个分批策略、`staged.reference` 为 3 个对照组（峰值持仓同样由
逐日快照实测），`criteria.per_policy` / `criteria.per_reference` 给出 §5.1 三条逐策略结论。

## 9. 明确禁止（续）

6. 只落盘或只报告部分分批档位（§8.5 已要求全 16 档 + 3 对照）
7. 用「分批族某折更高」替代 §5 通过判据
8. 在分批结果产生后再改 §8.2 网格或 §8.4 判据

## 10. 分批族对「收益 ≥ 0」的机制判读（机制层面，非数字结论）

分批入场不改变选股信号（同一模型、同一 `exp_ret`），它改变的是**暴露路径**：

- **摊薄建仓时点风险**：单批全额在 D+1 开盘一次成交，其后 10 日标签窗的回撤全额承担；
  N 批在 D+1 起按 k 日摊开，单日跳空对组合的冲击降到约 1/N。
- **现金缓冲是有代价的**：分批在上行折建不满仓——批次越多、间隔越长，平均敞口越低
  （机制上约 `1/N` 的建仓节奏滞后于一次性买入）。因此**天然利好下跌折、拖累上涨折**。
  F1（基准 −32.0%）是最可能受益的折，F8（基准 +38.6%）是最可能被拖累的折。
- **退出分批只减小「错误清仓」的单次损失**，不增加信号信息量，预期幅度小于入场分批。
- **成本方向确定变差**：批次增加 → 成交笔数增加 → 佣金/滑点/印花上升，
  且分批降低资金周转效率。若某折超额改善幅度 < 1 pp，应优先怀疑为成本噪声而非真实改善。

因此 §8.4 第 12 条把「税后收益 ≥ 0」写成硬门槛：分批能把深跌折的回撤压小，
但**不能把负的选股能力变成正收益**。若 8 折仍有多折绝对收益为负，结论应为
「分批改善风险路径，不改善方向」。该判读在任何分批折数字产生之前写入。
