# 网格 1（模型层参 + 训练随机数）稳定性实验预注册

- 日期：2026-11-11
- 分支：`feat/grid1-stability`（独立 worktree `D:\code\cnn_wt_grid1`），基线提交 `61c9c87`（`main`）
- 上级协议：`docs/research/walkforward_prereg_v2_20261109.md` §6.2（本文件**只执行**该节，不放宽、不改写）
- 性质：**小样本稳定性描述**，不是超参搜索，不是 v2 判据的一部分
- 冻结时点：本文件在**任何变体训练启动之前**写定；此后 seed 列表、扰动项、折选择、执行顺序、判定规则、预算上限均不得修改
- 冻结 commit：`2aadb5d`（`feat/grid1-stability`，父提交 `61c9c87` = `main`），记录本 hash 的提交紧随其后（`docs(research): 记录预注册冻结 commit hash`）；训练启动时间必晚于该提交

## 0. 性质声明（先读）

1. 本实验**不重跑** seed=42 基线：基线直接引用已冻结的 v2 十折回测产物
   （`logs/walkforward_v2_core013_fullcalendar_bt/{F}/backtest.json`）。
2. 本实验**不改变** v2 正式判据（`#4 联合 ≥8/10` 仍为 `passed=false`）。网格 1 结果**不得**
   写成「v2 判据通过」或任何折数汇总。
3. 变体数量小（见 §6），**禁止**使用「显著」「证明」「稳健性已建立」等统计措辞；
   禁止据结果择优、禁止声称任何参数为最优。
4. 每个变体只落一个点，**不解释为参数曲线**。

## 1. §6.2 原文（冻结内容，逐字引用）

> ### 6.2 网格 1：模型层参 + 训练随机数（需重训）
>
> - 小样本采样，**不做大搜索**，**不得据其择优**。
> - 冻结内容：
>   - seed ∈ `{42, 123, 2024}`，至少 3 个；在 F1 与 F10 两个端点或全部 10 折执行，由算力决定，实际范围必须写入结果报告。
>   - 模型层参至少 1 个非默认取值（`d_model` / `layers` / `dropout` 的单点扰动）。
> - 用途：判断「换种子/换结构后结论是否同号」，不是超参搜索。

## 2. 实际覆盖范围（本轮的冻结主张）

§6.2 有**两部分**要求，必须同时覆盖才算完成：

- **随机数部分**：F1 与 F10 两个端点 × seed ∈ `{123, 2024}`，共 **4 次单折训练**
  （seed=42 使用既有 v2 结果，不重跑）。
- **模型层参部分**：端点 × 至少 1 个非默认模型层参，见 §3 的 `M10-D50` / `M01-D50`
  （`dropout_rate 0.3 → 0.5`），共 **2 次**。

合计 **6 项**为 §6.2 的完整覆盖。**只跑 4 次换 seed 只覆盖随机数部分，不能声称补齐 §6.2。**

- **F1 是必需的**：§6.2 原文把「F1 与 F10 两个端点」写成并列条件，F1 不可被 F8/F3 替代。
  F1 是唯一大幅正超额折（基线 +123.67pp），F10 是最负超额折（基线 −31.07pp），两端覆盖
  超额区间的两个极端。
- **F8 / F3 若追加，标为「失败折补充诊断」**，不得计入这 6 项，不得替代 F1。
- 部分完成时的报告义务（三种情形分别写明，不得混用）：
  - 只完成 4 次 seed → 「§6.2 随机数部分已完成、模型层参部分未做，网格 1 未完整覆盖」；
  - 只完成部分 seed → 「§6.2 随机数部分未完成、模型层参部分未做，网格 1 未完整覆盖」；
  - 6 项齐备但缺可选项 → 「§6.2 完整覆盖（6 项），未执行失败折补充诊断（S08-* / M10-L3）」。

## 3. 变体定义（冻结）

`baseline` = v2 冻结产物（seed=42、默认结构：`d_model=256, num_encoder_layers=4,
dropout_rate=0.3, nhead=8, cnn_out_channels=128`），不重跑。

| ID | 折 | seed | 模型层参（相对默认） | 类别 |
|---|---|---|---|---|
| S10-123 | F10 | 123 | 默认 | 端点 × 随机数 |
| S10-2024 | F10 | 2024 | 默认 | 端点 × 随机数 |
| S01-123 | F1 | 123 | 默认 | 端点 × 随机数 |
| S01-2024 | F1 | 2024 | 默认 | 端点 × 随机数 |
| M10-D50 | F10 | 42 | `dropout_rate 0.3 → 0.5` | 端点 × 模型层参 |
| M01-D50 | F1 | 42 | `dropout_rate 0.3 → 0.5` | 端点 × 模型层参 |
| S08-123（可选） | F8 | 123 | 默认 | 失败折补充诊断 |
| S08-2024（可选） | F8 | 2024 | 默认 | 失败折补充诊断 |
| M10-L3（可选） | F10 | 42 | `num_encoder_layers 4 → 3` | 端点 × 模型层参（第二扰动点） |

- 模型层参扰动**选定 `dropout_rate`**：不改变张量形状、不改变前向计算图拓扑、
  不改 `d_model`/`nhead` 的可整除约束，是三者中最不易引入实现差异的单点扰动。
- `num_encoder_layers 4 → 3` 为**可选第二扰动点**，仅在预算允许时执行；它改变计算量，
  耗时会下降，不得把下降后的耗时当作其他变体的成本参考。
- 所有变体除表中列出的维度外，配置与 v2 主档**逐项相同**（见 §4）。

## 4. 其余配置（逐项固定，与 v2 主档一致）

- 折集 `v2`、`train_protocol=expanding`、`TRAIN_START=2015-07-01`
- `HORIZON=10`、`SEQ_LEN=60`、52 类 `EMDLoss`、`CS_RANK=True`、`MKT_FACTORS=True`
- `NORMALIZE=relative`、`ROLLING_SCOPE=e5`、`cap=None`（`--max_windows_per_code 0`）
- `patience=5`、`epochs=50`、`batch_size=1024`、`lr=1.2e-3`、`num_workers=2`
- `scheduler=CosineWarmup`、`warmup_epochs=3`、早停指标 `val RankIC`
- **标签口径固定 `label_mode=excess`（默认值），禁止改动**
- 训练栈不接触 test 窗（`walkforward_train` 将 TEST_START/TEST_END 置 None）
- 推理与回测：`walkforward_fullcalendar --fold-set v2 --run-dir run_s<seed>` →
  `walkforward_eval --backtest --price-basis raw --fee-mode historical --st-policy roster`
- 判定口径：`backtest.json` 的 `primary.target.excess` 与 `primary.target.annualized_return`

## 5. 执行顺序（冻结；同 GPU 顺序执行，禁止并发）

1. `S10-123` → 2. `S10-2024` → 3. `S01-123` → 4. `S01-2024`
   （= §2 **随机数部分**，4 次）
5. `M10-D50` → 6. `M01-D50`（= §2 **模型层参部分**，2 次；1–6 合计 6 项 = §6.2 完整覆盖）
7. 预算剩余时：`S08-123`、`S08-2024`（失败折补充诊断，2 次）
8. 预算剩余时：`M10-L3`（第二模型扰动点，1 次）

每个变体的「训练 → 完整日历推理 → 回测」连续执行；任一步非零退出即**停止整条链**，
不进入下一个变体，不回退、不重试（退出码只认持有子进程对象的启动器写回的值）。

## 6. 判定规则（冻结，无重叠）

对每个变体 `v`（折 `f`），令 `baseline_excess(f)` 为 v2 冻结产物同折 `primary.target.excess`：

```
Δexcess_pp(v) = (excess_v − baseline_excess(f)) × 100
```

逐变体给出**三个相互独立、互不覆盖的标签**（不得合并成单一结论）：

| 字段 | 取值 | 定义 |
|---|---|---|
| `sign_match` | `true` / `false` | `excess_v` 与 `baseline_excess(f)` 同为 >0 或同为 <0 时 `true`；否则 `false` |
| `magnitude_band` | `"small"` / `"large"` | `|Δexcess_pp| ≤ 10` → `"small"`；`|Δexcess_pp| > 10` → `"large"` |
| `classification` | 三值之一 | `sign_flipped` if `sign_match=false`；否则 `drifted_same_sign` if `magnitude_band="large"`；否则 `stable_same_sign` |

零值处理（消除歧义）：`excess_v == 0` 时 `sign_match=false`，`classification="sign_flipped"`，
表内备注 `zero_touch=true`；`baseline_excess(f) == 0` 属未定义，该折不得进入判定，
必须单列声明（本轮两端基线分别为 +1.236655 与 −0.310732，非零）。

**汇总只给计数分解**，形式固定为：

```
n_variants = N
stable_same_sign = a
drifted_same_sign = b
sign_flipped = c
```

**禁止**输出「参数不敏感」「结论依赖特定取值」这类二值总结论；**禁止**使用「多数」「均」
「显著」等措辞。唯一允许的一句描述是「N 个变体中 a 个同号小漂移、b 个同号大漂移、c 个翻号」。

## 7. 耗时与预算（实测口径）

台账 `D:\code\cnn_wt_beta\tmp\beta_diag_ledger.tsv` 的实测单折训练耗时（start → 下一条记录 start）：

| 任务 | 标签口径 | 折 | 实测耗时 | 早停 epoch / 运行 epoch |
|---|---|---|---|---|
| A_F10_train | excess | F10 | 76.3 min | 1 / 6 |
| A_F3_train | excess | F3 | 87.3 min | 8 / 13 |
| A_F8_train | excess | F8 | 134.9 min | 8 / 13 |
| B_F10_train | absolute | F10 | 134.0 min | 6 / 11 |
| B_F3_train | absolute | F3 | 57.4 min | 4 / 9 |
| B_F8_train | absolute | F8 | 65.2 min | 1 / 6 |

- 本轮全部变体使用 **excess 标签**，与 A 臂同口径，**参考区间取 76–135 分钟/单折训练**。
- **新 seed / 新结构会改变早停 epoch 数与耗时，不得把 seed=42 的 epoch 数当作固定成本。**
  尤其 F10 在 seed=42 时第 1 个 epoch 即触顶、6 个 epoch 结束（76 min）；换种子后早停可能
  推迟到 11–13 个 epoch（对照 B_F10 = 134 min），即同一折的耗时可能接近翻倍。
- F1 训练窗止于 2020-03-31，样本量小于 F8/F10，但 seed=42 时运行了 11 个 epoch；
  其耗时无实测样本，**只能给区间，不给点估计**。
- 单变体成本按训练 + 推理 + 回测计：训练 76–135 min，完整日历推理与回测各约 3 min
  （beta 台账实测 2.6–3.6 min）。
- **预算上限**：§6.2 完整覆盖 = §5 的 1–6 共 6 项（随机数 4 + 模型层参 2），上界估算
  `6 × 138 min ≈ 13.8 h`；含 §5 的 7–9 三个可选项时共 9 项，上界 `9 × 138 min ≈ 20.7 h`。
  **硬上限：12 次单折训练 或 累计 24 h 墙钟，先到者为准。** 触限即停，保留已完成变体，
  在结果报告中如实写明未执行项，不得自行加码。
- 预算紧张时的取舍：**优先保证 §5 的 1–4（随机数部分 4 项）**，模型层参部分可砍；
  只完成 1–4 时按 §2 的报告义务写「§6.2 随机数部分已完成、模型层参部分未做，网格 1 未完整覆盖」。
- 启动前置检查：`free < 4 GiB` 或 GPU 上已有他人训练进程时**不得启动**。
