# 网格 1（模型层参 + 训练随机数）稳定性结果（2026-11-11）

- 日期：2026-11-11
- 预注册：`docs/research/grid1_stability_prereg_20261111.md`（冻结 commit `2aadb5d`，187 行）
- 变体训练源身份：分支 `feat/grid1-stability`，git head `401336b1433c687c0e10cd13681f242964ca995a`；当前源码导航见 [walkforward_train.py](../../scripts/research/walkforward_train.py)，历史训练身份不随 main HEAD 改绑。
- 基线：v2 冻结回测产物（不重跑）
- 性质：**§6.2 完整覆盖（6 项）**，小样本稳定性描述；不是超参搜索，不是 v2 判据的一部分

## 0. 证据可用性

| 项 | 位置 |
|---|---|
| 归档根 | `D:\code\cnn_evidence\grid1_20261111\` |
| 校验清单 | `D:\code\cnn_evidence\grid1_20261111\SHA256SUMS.csv`（100 行，`sha256,bytes,relpath`） |
| 归档说明 | `D:\code\cnn_evidence\grid1_20261111\MANIFEST.md` |
| 当前源码与说明入口 | [训练脚本](../../scripts/research/walkforward_train.py)、[冻结预注册](grid1_stability_prereg_20261111.md)；原始运行身份见 §4 |

归档规模：**100 文件 / 470,528,999 字节（448.73 MiB）**，SHA256 双向复算 **mismatch = 0**。

分档：

| 档 | 文件数 | KiB/MiB | 内容 |
|---|---:|---:|---|
| `backtest/` | 6 | 2.68 MiB | 6 变体 `backtest.json`（本文全部数值的数据源） |
| `identity/` | 24 | 0.09 MiB | 每变体 `run_identity.json` / `config.json` / `epoch_metrics.json` / `training.log` |
| `models/` | 6 | 258.12 MiB | 6 份 `best_model.pth`（含 SHA256，见 MANIFEST §2.2） |
| `preds/` | 18 | 187.71 MiB | `preds.npz` + `preds_meta.json` + `infer/manifest.json` |
| `ledger/` | 1 | 0.01 MiB | `grid1_ledger.tsv`（18 条任务，真实 exit code 全 0） |
| `scripts/` | 9 | 0.03 MiB | 3 个 `.ps1` 启动器、4 个 `.py` 分析脚本、2 个队列日志 |
| `launcher_logs/` | 36 | 0.10 MiB | 每变体 train/infer/bt × stdout/stderr |

**未归档项：无。** 源侧 `logs/grid1/` + `tmp/` 下 100 个文件（不含 `tmp/__pycache__`）已全量复制。

`preds/` 归档为扁平命名 `<variant>__<fold>__preds.npz`，与历史源路径
`logs/grid1/<variant>/infer/<fold>/preds.npz` 一一对应。预测与分析脚本的当前位置见下表，
[跨 seed 选股重合度报告](seed_top10_overlap_20261111.md)据此定位三个变体输入。

<a id="grid1-archive-files"></a>

### 0.1 预测与分析脚本的永久位置

| 历史源相对路径（训练源身份同 §4） | 永久归档文件 |
|---|---|
| `logs/grid1/S10-123/infer/F10/preds.npz` | [preds/S10-123__F10__preds.npz](/D:/code/cnn_evidence/grid1_20261111/preds/S10-123__F10__preds.npz) |
| `logs/grid1/S10-2024/infer/F10/preds.npz` | [preds/S10-2024__F10__preds.npz](/D:/code/cnn_evidence/grid1_20261111/preds/S10-2024__F10__preds.npz) |
| `logs/grid1/S01-123/infer/F1/preds.npz` | [preds/S01-123__F1__preds.npz](/D:/code/cnn_evidence/grid1_20261111/preds/S01-123__F1__preds.npz) |
| `tmp/grid1_analyze.py` | [scripts/grid1_analyze.py](/D:/code/cnn_evidence/grid1_20261111/scripts/grid1_analyze.py) |
| `tmp/grid1_rule_selftest.py` | [scripts/grid1_rule_selftest.py](/D:/code/cnn_evidence/grid1_20261111/scripts/grid1_rule_selftest.py) |

映射依据为归档 [MANIFEST.md](/D:/code/cnn_evidence/grid1_20261111/MANIFEST.md) §2.1、§2.3 与
[SHA256SUMS.csv](/D:/code/cnn_evidence/grid1_20261111/SHA256SUMS.csv) 的同名条目。
本表是现存归档的位置索引；归档清单记录原校验结果，不构成新的全量内容复验或 worktree 可退役证明。

## 1. 执行摘要

**§6.2 完整覆盖（6 项）**——随机数部分 4 项（F1/F10 × seed 123/2024）+ 模型层参部分 2 项
（F1/F10 × `dropout_rate 0.3→0.5`）。未执行三项可选诊断（S08-123 / S08-2024 / M10-L3）。

按预注册 §6 冻结规则，逐变体给出三标签后仅作计数分解：

```
n_variants = 6
stable_same_sign = 1
drifted_same_sign = 3
sign_flipped = 2
```

**6 个变体中 1 个同号小漂移、3 个同号大漂移、2 个翻号。**

6 项覆盖完成**不等于**参数稳定性通过，**不等于** v2 正式验收通过（`#4 联合 ≥8/10` 仍为
`passed=false`，与本实验无关）。

## 2. 覆盖范围（对齐预注册 §2）

预注册 §6.2 含两部分要求，本轮同时覆盖：

- **随机数部分**：F1 与 F10 两个端点 × seed ∈ `{123, 2024}`，共 4 次单折训练
  （seed=42 引用既有 v2 结果，不重跑）。
- **模型层参部分**：两个端点 × `dropout_rate 0.3 → 0.5`，共 2 次。

合计 **6 项**。折选择为预注册 §3 事前指定的两个端点：F1（基线超额最高，+123.6655pp）与
F10（基线超额最低，−31.0732pp），覆盖超额区间的两个极端。

**未执行**：`S08-123`、`S08-2024`（F8 补充诊断）、`M10-L3`（`num_encoder_layers 4→3` 第二扰动点）。
三者均为预注册 §3 标注的可选项，不属 §6.2 必需覆盖。

## 3. 六变体逐项结果

数据源：`backtest.json` 的 `primary.target`（`annualized_return` / `excess`）。
`Δexcess_pp = (excess_v − baseline_excess(f)) × 100`，基线与变体同折比较。

| 变体 | 折 | 年化 | 超额 | Δexcess（pp） | `sign_match` | `magnitude_band` | `classification` |
|---|---|---:|---:|---:|:-:|:-:|---|
| S10-123 | F10 | +67.82% | +26.94% | +58.0121 | false | large | `sign_flipped` |
| S10-2024 | F10 | +20.97% | −19.91% | +11.1595 | true | large | `drifted_same_sign` |
| S01-123 | F1 | +171.39% | +154.48% | +30.8160 | true | large | `drifted_same_sign` |
| S01-2024 | F1 | +129.83% | +112.92% | −10.7444 | true | large | `drifted_same_sign` |
| M10-D50 | F10 | +11.45% | −29.44% | +1.6356 | true | small | `stable_same_sign` |
| M01-D50 | F1 | −4.26% | −21.17% | −144.8330 | false | large | `sign_flipped` |

基线（v2 冻结产物，`logs/walkforward_v2_core013_fullcalendar_bt/{F}/backtest.json`）：

| 折 | `annualized_return` | `excess` | `periods` | `test_days` | `peak_holdings` |
|---|---:|---:|---:|---:|---:|
| F1 | +1.4057237783951084 | +1.2366553995058047 | 117 | 118 | 10 |
| F10 | +0.098111146015738 | −0.31073235283316825 | 125 | 126 | 10 |

六变体原值（`backtest.json` 原始浮点，4 位小数见上表）：

| 变体 | `annualized_return` | `excess` | `total_return` | `periods` | `test_days` | `peak_holdings` |
|---|---:|---:|---:|---:|---:|---:|
| S10-123 | 0.6782321057262466 | 0.26938860687734034 | 0.3065997627399999 | 125 | 126 | 10 |
| S10-2024 | 0.2097059106249637 | −0.19913758822394256 | 0.10333275043699985 | 125 | 126 | 10 |
| S01-123 | 1.7138840733554606 | 1.5448156944661569 | 0.62042467564 | 117 | 118 | 10 |
| S01-2024 | 1.298279918607319 | 1.1292115397180154 | 0.4952983675199998 | 117 | 118 | 10 |
| M10-D50 | 0.11446705265670087 | −0.2943764461922054 | 0.05757600264000007 | 125 | 126 | 10 |
| M01-D50 | −0.04260652735578918 | −0.2116749062450929 | −0.02083070696000011 | 117 | 118 | 10 |

- **六个变体落盘 `peak_holdings` 均为 10（positions 口径日度峰值）**；判据 #3 的正式
  `ExecutionOccupancy` 并集口径（持仓 ∪ 冻结 ∪ 未上市权益）本实验未验证——并集需逐笔
  ledger，本实验未产出。`target_size=100`、`sell_buffer=500`、`threshold=600` 与主档相同。
- 折窗一致：F1 `2020-10-09..2021-03-31`（118 日 / 117 期），F10 `2025-04-01..2025-09-30`（126 日 / 125 期）。
- M01-D50 是本轮唯一 `excess` 与 `annualized_return` 同时为负的变体
  （`excess = −0.2116749062450929`）。

## 4. 身份与可复现性

来源：各变体 `train/<fold>/run_*/run_identity.json` 与 `epoch_metrics.json`；耗时取自
`ledger/grid1_ledger.tsv` 的 `started_at`/`finished_at`（真实 exit code 全为 0）。

| 变体 | 折 | seed | `model_overrides` | `best_epoch` | `best_score` | `epochs_run`（早停） | 训练耗时 | 推理 | 回测 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| S10-123 | F10 | 123 | `{}` | 12 | 0.14528361894943684 | 17 | 200m46s | 3m20s | 17m40s |
| S10-2024 | F10 | 2024 | `{}` | 5 | 0.13990573409478327 | 10 | 119m43s | 3m20s | 16m40s |
| S01-123 | F1 | 123 | `{}` | 3 | 0.09111525334731563 | 8 | 42m01s | 2m40s | 4m20s |
| S01-2024 | F1 | 2024 | `{}` | 5 | 0.12588070040734395 | 10 | 51m01s | 2m40s | 4m40s |
| M10-D50 | F10 | 42 | `{"dropout_rate": 0.5}` | 5 | 0.13025280836303046 | 10 | 119m24s | 3m20s | 24m40s |
| M01-D50 | F1 | 42 | `{"dropout_rate": 0.5}` | 8 | 0.11493898822153917 | 13 | 65m42s | 2m40s | 4m20s |

- 六变体 `git_head` 均为 `401336b1433c687c0e10cd13681f242964ca995a`；
  `train_script_sha256` 均为 `be8afa688e27df453863f7f761463ee82d2d992b11eeacb310e3b6ae966621d6`。
- 环境一致：Python 3.12.13、torch 2.12.0+cu130、RTX 3070；`featurenum=80`、`seq_len=60`、
  `label_mode=excess`、`normalize=relative`。
- 模型结构（除 M*-D50 的 dropout）：`d_model=256`、`nhead=8`、`num_encoder_layers=4`、
  `cnn_out_channels=128`、`cnn_kernel_sizes=[1,3,5,7,10]`。
- 早停指标统一 `rank_ic`（`early_stop_degraded=false`），`patience=5`、`epochs=50`。
- 训练/推理/回测三段 exit code **全部为 0**（18 条台账记录）。
- 复现路径：**收益类数值**（`annualized_return` / `excess` / `Δexcess` / `peak_holdings`）可从
  各变体 `backtest.json` 的 `primary.target` 完全复算，归档于
  `D:\code\cnn_evidence\grid1_20261111\backtest\`；**身份与耗时**（seed / `model_overrides` /
  `best_epoch` / 各阶段墙钟 / exit code）来自归档的 `run_identity.json`、
  `epoch_metrics.json` 与 `tmp/grid1_ledger.tsv`（归档为 `ledger/grid1_ledger.tsv`）。

## 5. 判定规则与计数（对齐预注册 §6）

规则冻结于预注册 §6，逐变体输出三个**相互独立、互不覆盖**的标签：

| 字段 | 取值 | 定义 |
|---|---|---|
| `sign_match` | `true` / `false` | `excess_v` 与 `baseline_excess(f)` 同为 >0 或同为 <0 → `true`，否则 `false` |
| `magnitude_band` | `"small"` / `"large"` | `|Δexcess_pp| ≤ 10` → `"small"`；`> 10` → `"large"` |
| `classification` | 三值 | `sign_flipped` if `sign_match=false`；否则 `drifted_same_sign` if `large`；否则 `stable_same_sign` |

本轮两端基线分别为 +1.236655（F1）与 −0.310732（F10），均非零，无零值歧义；
无变体 `excess_v == 0`，`zero_touch` 不触发。

计数分解（唯一允许的汇总形式）：

```
n_variants = 6
stable_same_sign = 1
drifted_same_sign = 3
sign_flipped = 2
```

允许的唯一描述句：**6 个变体中 1 个同号小漂移、3 个同号大漂移、2 个翻号。**

逐变体标签分布：

| `classification` | 变体 |
|---|---|
| `stable_same_sign` | M10-D50 |
| `drifted_same_sign` | S10-2024、S01-123、S01-2024 |
| `sign_flipped` | S10-123、M01-D50 |

## 6. 边界与不主张清单

1. **完成覆盖 ≠ 稳定性通过 ≠ 正式验收通过。** §6.2 只要求上述 6 项；本轮完成的是覆盖，
   v2 正式判据 `#4 联合 ≥8/10` 仍为 `passed=false`，本实验不改变该判定，也不产生任何折数汇总。
2. **只给计数分解。** 本文不输出二值或定性总结论（例如「参数取值不影响结论」或
   「结论取决于特定取值」这类判断），也不以「多数」「均」等聚合措辞替代逐变体标签。
3. **`Δexcess` 的量级不可跨折比较。** 基线在 F1 为 +123.6655pp、在 F10 为 −31.0732pp；
   同一个 10pp 幅度带在两折各自的相对量级不同（例如 S10-2024 的 +11.1595pp 相对 F10 基线约
   36%，而 S01-2024 的 −10.7444pp 相对 F1 基线约 8.7%）。**报告指出该不可比性，但不因此改判**——
   幅度带按预注册定义逐变体与其同折基线比较。
4. **幅度带 10pp 是预注册冻结的阈值**（§6），不是事后选定；本轮未做任何阈值调整。
5. **只测两个折。** 变体仅覆盖 F1 与 F10（预注册 §3 指定的端点），**不外推到其余八折**。
6. **`dropout_rate 0.5` 是单点扰动，不构成 dropout 曲线**；`num_encoder_layers 4→3`
   （预注册可选第二扰动点 `M10-L3`）**未测**。不得由两个 dropout 点推断趋势。
7. **基线非本 worktree 重跑。** 基线来自 v2 冻结产物（`git_head=10c57e7`），变体在
   `git_head=401336b` 上训练；当前 main 相对 v2 冻结指纹有 **3 个文件内容级漂移**
   （`walkforward_train.py` / `walkforward_eval.py` / `v2_pipeline.py`，见
   `walkforward_v2_results_20261110.md` §8.1）。故基线与变体之间除列明的扰动项外，
   还存在该指纹差异，本文不主张二者等价。
8. **收益类数值可完全复算**：`annualized_return` / `excess` / `Δexcess` / `peak_holdings`
   可由冻结 `backtest.json` 的 `primary.target` 复算，路径见 §0；身份与耗时证据见 §4。
9. **M01-D50 的负超额不解释为机制。** 该变体与同折基线**同为 seed=42**，唯一显式模型层参
   变化是 `dropout_rate 0.3→0.5`；此外二者还存在已声明的代码指纹差异（§6 第 7 条）。
   单点结果不分解这些维度的各自贡献。
10. **不据结果择优。** 本文不指定任何 seed 或结构为更优取值，也不据此启动后续训练。

## 7. 与预注册的偏离

| 项 | 预注册 | 实际 | 说明 |
|---|---|---|---|
| §6.2 必需覆盖 | 6 项 | **6 项，齐备** | 无偏离 |
| 可选诊断 | S08-123 / S08-2024 / M10-L3，预算剩余时执行 | **未执行** | 硬预算上限内未扩项，按 §3 标注为可选，不影响 §6.2 完整性 |
| 执行顺序 | S10-123 → S10-2024 → S01-123 → S01-2024 → M10-D50 → M01-D50 | **完全一致** | 无偏离 |
| 单变体训练耗时参考区间 | 76–135 min（§7.1，来自 beta 台账） | S10-123 **200m46s**，超出区间上界；其余 42–120 min | 预注册 §7.1 已声明「新 seed 会改变早停 epoch 数与耗时，不得把 seed=42 的 epoch 数当固定成本」；S10-123 `epochs_run=17`（`best_epoch=12`）即为超界原因。台账真实 ExitCode=0 |
| 单变体总时长参考区间 | 83–165 min（§7.3） | S10-123 约 **221.8 min**（200.8+3.3+17.7），超出上界 | 同上，源于训练段超界 |
| 预算 | 12 次训练 或 24 h 墙钟 | 6 次训练，约 11.49 h 墙钟（06:59:11 → 18:28:17） | 未触限 |
| 判定规则 | §6 三标签 + 计数分解 | **完全按 §6 执行** | 无偏离 |
| 标签口径 | `label_mode=excess` 固定 | 六变体 `run_identity.json` 均为 `excess` | 无偏离 |

除上表所列耗时参考区间与实际测量不符外，预注册的覆盖范围、变体定义、执行顺序、
判定规则、标签口径均按冻结内容执行，未作任何修改。
