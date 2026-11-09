# CNN 策略实验交接 — 2026-10-31

> 只写「做实验需要知道什么」。所有数字为 2026-10-31 实测；未实测的标「假设」。
> 开工前必读：`docs/research/review_20261030/00-必读/下一次实验必读.md`

---

## 0. 现状一句话

**目标未达成**：没有策略通过「税后收益非负 + 跑赢沪深300 + 每日持仓 ≤10」联合验收。
26 条历史路线全灭已归档，不要重启（`docs/research/review_20261030/00-必读/五个问题白话回答.md` §3）。

**当前工作方式**：用 **2026-09 及以前的历史数据做滚动回测**，验证「有效参数的邻域参数也有效」。
暂不用 2026-10 及以后的新数据（数据也不够，见 §3.1）。

**当前主链路（D0）**：`scripts/research/` 四步流水线 —— `walkforward_train`
（**必须显式 `--train_protocol half_year`**）→ `walkforward_fullcalendar`（完整日历推理）
→ `walkforward_eval --backtest`（八折判据）→ `walkforward_continuous`（连续账户）。
入口与命令见 `scripts/research/README.md`「当前 D0 标准入口」。**本文 §4 的旧 npz 路线
（`preds_fullA_2025.npz` + `neighborhood_validation.py`）是历史路径**，其 advisory 结论
（`target_size ∈ [50,150]` 全正超额）建立在 115 个样本外交易日与旧 checkpoint 上，
已不再是当前验收依据。

> **协议偏离**：预注册 `walkforward_prereg_20261101.md:20-22` 写的是 `expanding`
> （`train` 从 2013-01-01 起膨胀），D0 实跑的是 `half_year`（每折前 6 个日历月），
> 授权来自 `NEXT_EXPERIMENT_PLAN.md` §8.1。**「预注册 expanding + 当前 D0 数据」从未执行**；
> 旧 expanding 产物（`logs/walkforward/`）用的是含前视的旧 parquet `...26c3db036a26`，不可对比。
> 真实训练窗只从 `logs/walkforward_d0/<F>/run_s42/run_identity.json` 读；
> `backtest.json` 的 `fold.train_start` 恒为 `2013-01-01` 是 `fold.as_dict()` 默认值，**不反映实际训练窗**。

**本轮邻域验证结论**（详见 `docs/research/neighborhood_validation_20261031.md`，
属**历史路径**，非当前 D0 验收结论）：

- `target` 模式：`target_size ∈ [50,150]` 整片区域在样本外 2025H2 全部正超额（+49.7~+66.9 pp），
  形式上通过三条判据
- **但单点不可信**：`target_size=100` 在样本外排第 1、在全年排第 5（5 档中位次差 4）
- `rolling` 模式：5 档 `topn` 全部负超额（−3.1~−12.0 pp），**不通过**
- 仍不算达标：只有 115 个样本外交易日、信号源头 checkpoint 已丢失无法重生成、
  收益集中在少数月份（2025-08 单月贡献绝对收益大头）

**horizon 自证已落地**（`343cc71`）：`run_backtest.load_preds()` 现会对 `true_ret` 复算校验真实 horizon，
不符直接 `parser.error`；`eval_bins_mapping.py` / `eval_three_way.py` / `run_eval_pipeline.py` 的 `--horizon`
默认已统一为 `PREDICTED_HORIZON=10`。仍存在的坑见 §5.7。

---

## 1. 三个仓

| 仓 | 路径 | HEAD | 作用 |
|---|---|---|---|
| cnn | `D:\code\cnn_full_20260905\cnn` | 见下注 | 模型训练 + 回测适配层 |
| backtest-core | `D:\code\cnn_full_20260905\backtest-core` | `1f0c83f` | 回测引擎（三仓共享） |
| quant | `D:\code\quant` | `e4b4814` | 数据仓储与导出 |

cnn 的 HEAD 随文档提交本身变化，故不在文中写死：用 `git -C <cnn> log -1 --format=%h` 取当前值，
并 `git status -sb` 确认 `main...origin/main` 无 ahead（无 ahead 即已推送）。
core / quant 的 HEAD 稳定，可直接用上表值。
未跟踪项：cnn 有 `.bluecode/`，quant 有 `docs/research/`（均非代码）。
`wheels/backtest_core-0.1.1-py3-none-any.whl` 与 core `dist/` 是**同一份构建**
（sha256 `bbb061c2…`）。`stop_after_close` 已从 core 接到 cnn 的 `run_staged_window()` 与
CLI `--stop-after-close`（`backtest/cnn_adapter/staged_candidate_runner.py`）。

回测测试已迁移到新框架（`backtest/cnn_adapter/`），但**全量测试仍隐式依赖 Temp 下的证据目录**，
不是零前置（见 §5.1）。

---

## 2. 数据资产

### 2.1 行情（已到 2026-10，不是历史文档写的 09-30）

| 数据 | 路径 | 最新日期 | 文件数 |
|---|---|---|---|
| 个股日线（原始价） | `Z:\prd\kline\day` | **2026-10-23** | 5,228 |
| 个股日线（后复权） | `Z:\prd\kline_adj\day` | **2026-10-22** | 5,228 |
| 沪深300 日线 | `Z:\prd\kline_index\day\000300.SH.parquet`（单文件） | **2026-10-19** | 所在目录 `Z:\prd\kline_index\day` 共 833 个指数文件，`000300.SH` 是本项目基准 |
| 因子产物 | `Z:\prd\alpha_factor` | 2026-10-22 | 5,228 |
| 关系库 | `Z:\prd\quant_data_prd.db`（4.87 GB） | 2026-10-23 | — |

`Z:` 是 UNC 网络盘 `\\192.168.0.123\quant-data`。

### 2.2 训练数据 parquet（三代并存，别用错）

| 文件 | 行×列 | 时间范围 | 说明 |
|---|---|---|---|
| `Z:\dev\train_data_pit\train_data_v1_F60-0f3a9834_20130101-20260930_e4b4814f0786.parquet` | 12,363,396 × **70** | 2013-01-04 ~ **2026-09-30** | **当前权威（PIT）**。quant `a47e233` 修复财务前视后重导；财务 13 列逐版本 as-of。`--parquet` 显式指定 |
| `Z:\test\train_data\train_data_v1_F60_20130101-20260831_26c3db036a26.parquet` | 12,254,385 × **70** | 2013-01-04 ~ **2026-08-31** | **cnn 默认**（`config/defaults.py` `DEFAULT_PARQUET`）。比旧版多 12 个两融因子列；**13 个财务列含前视偏差，不得用于验收** |
| `data/test/train_data/train_data_v1_20130101-20251231_0faaf8c69c89.parquet` | 11,413,377 × 58 | ~2025-12-31 | 最早一代，无两融列；`logs/KEEP/baseline/config.json` 指向它 |

记号：**F60** 是 parquet 代次名（该文件 70 列），**F=NN** 指模型输入特征维数（如 F=80、F=53），两者不是同一套计数。
F60 比最早一代多 12 列：`margin_*_raw` / `margin_*_ts` / `short_*_raw` / `short_*_ts`。
`APPROVED_RAW_FEATURES`(52) 全部存在于两代 F60，无缺失。

三代区别只在**财务列语义与覆盖末端**：最早一代无两融列且无 PIT 保证；`26c3db` 的财务列把重述值提前生效（前视）；`e4b4814f` 为 PIT 修正版，与 `26c3db` 在 2013-01-04~2026-08-31 段行对齐、OHLCV/技术因子逐位一致（仅 42 行 `TOT_SHARE` + 2 行 `margin_balance_ratio_raw` 属快照漂移），另含 2026-09 段 109,011 行。

### 2.3 生成方式

`D:\code\quant\scripts\export_training_data.py`，参数 `--start/--end/--env/--out`。
因子清单 `EXPORT_FACTORS`（60 个），产物 = 复权K线 + 股本as-of + 60因子 + is_trading。

---

## 3. 为什么现在还不用 2026-10 的数据

### 3.1 可算标签日不足（已实测）

标签口径 `future_ret[t] = open[t+1+10]/open[t+1]-1`（`data/labels.py` `_future_ret_open_open`，H=10），
一个信号日需要 t+11 个交易日的数据。

用 A 股交易日历（`trade_calendar` 的 SSE/SZSE）倒推：

| 想要的可算标签日 | 个股数据需覆盖到 | 指数数据需覆盖到 |
|---|---|---|
| 1 个 | 2026-10-23（**已达成**） | 2026-10-19（**未达成**） |
| 5 个 | 2026-10-29 | 2026-10-29 |
| 10 个 | 2026-11-05 | 2026-11-05 |
| 20 个 | 2026-11-19 | 2026-11-19 |

当前实测：个股 2026-10-23、指数 2026-10-19。按指数口径 → **0 个可算标签日**；
按个股口径 → 1 个（10-08）。

**结论**：不是「永远开不了考」，而是样本量太少、没有统计意义。故本轮不用 10 月数据。

### 3.2 重导训练数据（已解决）

早期重导到 10 月实测失败：

```
ValueError: self-check 失败：因子整列NaN（非白名单） pe
```

当时的根因（2026-10-31 实测）：财务源表本身齐，但导出读的 `Z:\prd\alpha_factor` 里
12 个财务列全空（`pe` `pb` `pcf` `ps` `revenue_growth` `profit_growth` `revenue_growth_qoq`
`profit_growth_qoq` `net_margin` `roe` `roa` `debt_to_equity`），其中 4 个在
`APPROVED_RAW_FEATURES` 内（`net_margin` `roe` `roa` `debt_to_equity`）。

**已完成**：quant 侧重算财务因子并修复 PIT 语义（`a47e233`，逐版本 as-of），
重导产物 `Z:\dev\train_data_pit\train_data_v1_F60-0f3a9834_20130101-20260930_e4b4814f0786.parquet`
的 13 个财务列非空率 85–99%，不再有整列为空的列。见 `docs/research/data_boundary_20261101.md` §4。

---

## 4. 下一步：滚动回测 + 参数邻域验证

### 4.1 本轮输入信号（唯一可用的现成信号）

回测只吃 npz 预测缓存，仓库里现成的只有下面两个（均在 `logs/`）：

| 文件 | 交易日 | 覆盖区间 | 样本数 | 股票数 |
|---|---|---|---|---|
| `logs/preds_fullA_2025.npz` | 232 | 2025-01-02 ~ 2025-12-16 | 1,180,872 | 5,135 |
| `logs/preds_fullA_2026.npz` | 149 | 2026-01-05 ~ 2026-08-14 | 768,549 | 5,196 |

- **源头 checkpoint 已丢失**：`logs/relative/run_20260929_162734/best_model.pth` 与
  `logs/relative/run_20260929_174047` 的目录**均已不存在**，这两个 npz **无法重新生成**。
  不要尝试「重跑一下就有了」。
- **全仓 npz 存量**：仅 `preds_fullA/B_2025|2026` 共 8 个 + 3 个 `m_research/dualalpha` + jkx 系列，
  **没有任何 preds 覆盖 2026-09 及以后**。
- **本轮结论**：用 2026-09 及以前历史数据做滚动回测时，唯一现成且合规的信号是
  **`logs/preds_fullA_2025.npz`**。`preds_fullA_2026.npz` 覆盖的 2026-01~08 属烧样本红线（§6 第 3 条），
  只能用于调试链路，**不得用于验收判定**。
- 若确实需要新信号，只能重新训练 + 导出 npz（见 §4.3 链路说明），不能从现有 npz 拼接。

#### npz 真实 horizon（下表是 `load_preds` 加自证之前的存量测量；现在 `load_preds` 会自动拦 H≠10）

用 parquet 真实 OHLC 反推 `true_ret`（对照 `open[t+1+h]/open[t+1]-1`，h=5 与 h=10），
11 个 npz 实测结果：

| npz | 真实 horizon |
|---|---|
| `preds_fullA_2025/2026`、`preds_fullB_2025/2026`、`m_research/preds_B2025_xgbgate` | **H=10**（中位误差 ≤1e-8） |
| `preds_jkxI5_2025/2026`、`preds_jkxI30_2025/2026`、`m_research/preds_dualalpha_2025`、`_gate` | **H=5**（H5 假设误差 0，H10 假设误差 ≥1e-2） |

（判定依据是「两个假设的误差差 6 个数量级以上」，不是阈值调参；上表分类无歧义。）

**已修复**：`load_preds(path, parquet_path)` 现在会复算 `open[t+1+h]/open[t+1]-1` 与缓存 `true_ret` 比对，
H≠`PREDICTED_HORIZON` 时抛 `PredictionHorizonError` 并由 CLI 转 `parser.error`；仅当不传 `parquet_path` 时退化为 warning。
把上表下半部分（H=5）喂给带 `--parquet` 的调用会被拦下。

**重新生成 npz**：`scripts/eval_bins_mapping.py` / `eval_three_way.py` / `run_eval_pipeline.py` 的 `--horizon`
默认均为 `backtest.cnn_adapter.predictions.PREDICTED_HORIZON`（当前 10）；显式传其它值会告警，
且下游 `load_preds` 自证会拒绝该缓存。

### 4.2 核心判据（这是本轮的定义）

一个参数「有效」**不算数**，必须满足：

1. 主参数在样本外回测中跑赢沪深300（税后）
2. **该参数的邻域参数也有效**（如 `top_n=10` 有效，则 8/9/11/12 也应有效）
3. 邻域内不能出现符号翻转（正收益 → 负收益）

单点最优一律视为过拟合。这是对历史 26 条路线的直接教训。

### 4.3 现有工具（都已核实存在）

| 用途 | 命令/路径 | 说明 |
|---|---|---|
| 滚动信号生成 | `scripts/generate_walkforward_signals.py` | 参数 `--checkpoint --parquet --calendar --decision-start --decision-end --out-dir` |
| 回测（双模式） | `scripts/run_backtest.py` | `--mode rolling` / `--mode target`，参数见下 |
| 全流程评估 | `scripts/run_eval_pipeline.py` | — |
| 多 seed 训练 | `scripts/multi_seed_train.py` | `--seeds 42,123,2024`，含 λ 抖动 |
| 三分评估 | `scripts/eval_three_way.py` | val/test 严格分离 + 阈值样本外校准 |

`run_backtest.py` 关键参数（target 模式）：
`--target_size`（默认100，买入带名次带宽）、`--sell_buffer`（默认500）、
`--exit_on_nonpositive`、`--exit_threshold`、`--strong_buy_threshold`、`--min_edge`、
`--topn`（rolling 模式，可传多个做对比）。

**链路断裂（重要）**：`generate_walkforward_signals.py` 产出的是 `signals.parquet` + `metadata.json`，
而 `run_backtest.py` 的 `load_preds()` **只吃 npz** 的 `exp_ret` / `true_ret` / `dates` / `codes` 四键。
**全仓没有任何脚本把 `signals.parquet` 转成该 npz 格式**。读 `signals.parquet` 的只有
`run_2025_ab_execution` / `run_2025_restricted` / `validation_2025_bridge` / `prefix_ledger_verifier`
（都是 2025/W1 特定链路，不是通用回测入口）。

所以：**要跑回测，只能用现成 npz；或走「`multi_seed_train` + `eval_bins_mapping` 重新生成 npz」**。
`generate_walkforward_signals.py` 的产物不能直接喂给 `run_backtest.py`。

### 4.4 参数扫描入口 + 直调契约

**已有固化入口** `scripts/research/`（2026-10-31 落地，本轮实验即用它）：

| 脚本 | 作用 |
|---|---|
| `neighborhood_validation.py` | 扫 `target_size` / `topn` 双维度，双窗口（样本外 2025H2 + 全年），按 §4.2 三判据自动汇总 |
| `neighborhood_stability.py` | 月度/季度分解、剔除最强月、参数排名翻转检验 |

```powershell
uv run --project . python -m scripts.research.neighborhood_validation `
  --preds logs/preds_fullA_2025.npz --out logs/neighborhood_2025.json
uv run --project . python -m scripts.research.neighborhood_stability `
  --preds logs/preds_fullA_2025.npz
```

要扫其它维度（`sell_buffer` / `exit_threshold` / `strong_buy_threshold` / `min_edge` /
`stop_half|stop_full`），在 `neighborhood_validation.py` 的 `sweep()` 里加循环，或直接调下面的契约。

**直调契约**（`backtest/cnn_adapter/runner.py` `run_cnn_backtest`）：

```python
run_cnn_backtest(
    *, pred_cache, parquet_path, top_n, mode, target_size, sell_buffer,
    exit_on_nonpositive, exit_threshold, strong_buy_threshold,
    min_edge, min_edge_tail_ratio, stop_half, stop_full, ...
) -> CnnBacktestOutcome
```

- `pred_cache` 必须是含 4 键的 dict：`exp_ret` / `true_ret` / `dates` / `codes`
- 结果从返回对象取三个字段：`.account_evaluation`（dict）/ `.config_hash` / `.data_fingerprint`
- 可扫维度：`target_size` / `sell_buffer` / `topn` / `exit_threshold` /
  `strong_buy_threshold` / `min_edge` / `stop_half|stop_full`
- **无 slippage 参数**：滑点恒走 core 的 σ-ADV v1 默认，不可配置，跨组合比较时口径天然一致

一个 target 模式的实测量级（供对照，勿当基准）：
`preds_fullA_2026` + `target_size=100` + `sell_buffer=500` → 年化 **-17.49%**、超额 **-15.63%**；
rolling `topn=10` → 年化 **-44.51%**、超额 **-42.65%**；同期基准 `000300.SH` 年化 **-1.86%**。

### 4.5 执行顺序

1. **切样本内外**：按 `config/defaults.py` 的 `TRAIN_END=2025-06-30` 切；在全年上直接跑会混入样本内信息
2. **扫邻域**：用 `scripts/research/neighborhood_validation.py`（已含 `target_size` / `topn` 双维度）
3. **看平台**：有效参数应落在一片「高原」上，不是孤立尖峰
4. **查稳定性**：跑 `neighborhood_stability.py`。**只看「全正超额」不够** ——
   必须同时看参数排名在不同窗口是否一致。排名翻转（如本轮 `100` 在 OOS 第 1、全年第 5）
   说明档位差异是噪声
5. **记录口径**：费用、滑点、基准、持仓上限（≤10）全程冻结，中途不得改

**跑之前必须先知道的四条**：

- `run_backtest.py` **默认指数目录不存在**，必须显式 `--index_dir Z:/prd/kline_index/day`
- `--horizon` 只能是 10（不传或传 10 等价，其它值直接报错退出）
- **`run_backtest` 会校验 `--preds` 的真实 horizon**（`343cc71` 起）：`load_preds(path, parquet_path)` 复算样本比对，
  H≠10 直接 `parser.error`。**前提是传了 `--parquet`**——不传则退化为 warning 静默放行（§5.7）
- 历史 `config_hash` 与改动前不可比（`horizon` 入参变过），跨版本对比用 `data_fingerprint`

细节与实测证据见 §5.6。第 3 条的具体清单见 §4.1 下方「npz 真实 horizon」表。

### 4.6 必须遵守

- 每个参数组合都要报告**同期沪深300**对比，不能只报绝对收益
- 持仓峰值必须 ≤10（`_MAX_HOLDINGS = 10` 硬编码在 `backtest/cnn_adapter/target_strategy.py`）
- 滚动窗口必须有明确的 buffer，不可用未来数据
- 一旦发现某参数只有单点有效，直接判定为过拟合，不再深挖

### 4.7 worktree 合入前核对（防整段覆盖回归）

- 合入前逐文件执行 `git diff <base>..HEAD -- <file>`，确认改动范围；不得以「各分支单测各自通过」代替范围审查。
- 列出**能力保留清单**：`main` 在该文件中已有的函数/参数/常量/断言，逐项确认分支里仍然存在。
- 合入后在合并后的 `main` 上重跑组合验证（相关测试 + 关键命令 `--dry-run`），不只跑分支内测试。
- 若发现分支基于旧版文件整段覆盖，先回填旧版新增能力，再合入。

---

## 5. 必须知道的坑（都实测过）

### 5.1 全量测试：有 Temp 目录前置，基线 0F/10E/40S（1356 项）

```powershell
uv run --project . python -m unittest discover -s tests -t . -q
```

**真基线（Temp 证据已就位）= 1356 项 → 0 failures / 10 errors / 40 skipped**（2026-11-08 实测）。
`LegacyBacktestDisabledError` 出现 **0 次**（回测已迁到 `backtest/cnn_adapter/`）。

**前置：4 个 Temp 目录必须存在**，否则会退化（2026-11-03 口径为 1F/30E/42S）。它们不在仓库内：

| 目录（父路径 `C:\Users\yanwen\AppData\Local\Temp\opencode\`） | 用它的测试 | 缺失后果 |
|---|---|---|
| `staged_execution_input_snapshot_20261027_v1`（49 文件） | `test_fractional_scenarios`（17） | +17 error |
| `ca_300502_official_search3_20261028`（2 文件） | `test_fractional_scenarios` | 计入上述 |
| `three_day_engineering_harness`（549 文件） | `test_historical_costs`（1） | +1 failure |
| `validation_2025_restricted_delivery_20261029`（**空目录**） | `test_2025_restricted`（3） | +3 error |

证据来源绝对根：
`D:\code\cnn_full_20260905\evidence_tmp_20261030\_additional_20261031\`

恢复命令（可直接粘贴，PowerShell）：

```powershell
$src = "D:\code\cnn_full_20260905\evidence_tmp_20261030\_additional_20261031"
$dst = "$env:LOCALAPPDATA\Temp\opencode"
Copy-Item -Recurse -Force "$src\staged_execution_input_snapshot_20261027_v1" $dst
Copy-Item -Recurse -Force "$src\ca_300502_official_search3_20261028" $dst
Copy-Item -Recurse -Force "$src\three_day_engineering_harness" $dst
New-Item -ItemType Directory -Force -Path "$dst\validation_2025_restricted_delivery_20261029" | Out-Null
```

**校验覆盖度（别说成「全部文件都已校验」）**：`SHA256SUMS.txt` 共 **634 条**，覆盖
`three_day_engineering_harness`(549) + `ca_300502_official_search3_20261028`(2) + `excl`(21) +
`pause_listing`(13) + `state_evidence_W1_ds`(30) + `state_evidence_W1_luna`(11) + 若干单文件；
**`staged_execution_input_snapshot_20261027_v1` 的 49 个文件不在 `SHA256SUMS` 内**
（`validation_2025_ab_v1_unique` 的第 14 组 14 个与 `w1_real_prefix_exploration_20261029_v2` 的 149 个同样不在）。
即：复制后能恢复出真基线，但 snapshot 那 49 个文件是**无哈希校验**的。

不恢复时的退化基线（2026-11-03 实测，**未随测试总数变化重测**）为 **1F/30E/42S**（附加 20 个 `FileNotFoundError` + 1 个
`AssertionError`，来自 `test_historical_costs` 的「证据目录不存在」断言），不是引擎缺陷。

**真基线明细（Temp 就位时）**：

- **0 failures**
- **10 errors，与回测引擎无关**：`test_prefix_attestor`(1) 与 `test_prefix_ledger_verifier`(1)
  是 W1 前缀 pin 与当前 `staged_candidate_runner.py` 字节不符（**故意保留，禁止修绿**）；
  其余 8 个归 plotly 缺失 / Windows 文件锁 / `train.py` KeyError `'CNNTransformerConfig'` /
  `RelativeScaler.identity_hash` 缺失 / `CrossEntropyLoss(sample_weight=)` API 差异。
  逐项归因见 `AGENTS.md` 的 Gotchas，此处不重复。

回测测试分层：`tests/unit/backtest/test_engine.py` 是**空索引文件**（0 测试，注明迁移去向）；
实际覆盖在 `test_metrics_and_benchmark.py`（费率/指标 parity/指数基准）、
`test_cnn_adapter_rolling_semantics.py`、`test_cnn_adapter_target_semantics.py`、
`test_cnn_adapter_regression.py`。

### 5.2 quant 在 Windows 跑测试需三个前置

1. `fcntl` 缺失（quant 的 `src/utils/auth.py`、`src/core/model_bridge/feature_cache.py`）→ 注入进程内桩
2. 必须设 `QUANT_REPO_ROOT`，否则 17 个 q02/q04 用例假失败
3. 跑导出还需 `QUANT_DATA_ROOT=Z:\` 与 `QUANT_DB_ENV=prd`

```python
# 前置桩（写进临时脚本，sys.path 需含 D:\code\quant）
import sys, types
if sys.platform == "win32" and "fcntl" not in sys.modules:
    m = types.ModuleType("fcntl")
    m.LOCK_EX, m.LOCK_SH, m.LOCK_NB, m.LOCK_UN = 2, 1, 4, 8
    m.flock = m.lockf = m.ioctl = lambda *a, **k: None
    sys.modules["fcntl"] = m
```

设好后 `tests/unit/backtesting` = **390 passed / 3 skipped**。

### 5.3 wheel 升级三件套（升级 backtest-core 时才相关）

1. **同名 wheel 会被 uv 缓存命中** → 必须 bump 版本号后才 `uv build`
2. **`uv lock` 会刷镜像源** → 直接把 tsinghua 批量改成 pypi.org（core 113 行 / quant 1035 行
   无关 churn）。正确做法：`git checkout -- uv.lock` 后手工改 backtest-core 那 4 行
   （version / path / filename / hash），再 `uv sync --frozen` 验证
3. **`wheels/.gitignore` 内容是 `*`** → 新 wheel 必须 `git add -f`，否则 pyproject 指向的文件
   不在仓库里（全新 checkout 会挂）。另：`uv sync --frozen` 会卸掉不在 dev 组的 pytest，
   需 `uv pip install pytest pytest-asyncio` 装回

### 5.4 默认参数 ≠ 旧 baseline

| 项 | 现行默认（`config/defaults.py`） | `logs/KEEP/baseline/config.json` |
|---|---|---|
| HORIZON | **10** | 5 |
| BINS | `linspace(-0.38, 0.38, 51)` | `-0.25 ~ 0.25` |
| NORMALIZE | relative | per_code |
| featurenum | 80（52 raw + 1 mask + 16 cs + 11 mkt） | 45 |
| LR / BATCH | 3e-4 / 256 | 1e-4 / 512 |

`logs/KEEP/baseline/best_model.pth` 是 **F=45 / per_code / H=5 旧基线**，不能直接用于现行 F=80。
`logs/KEEP/` 下 4 个 scaler pkl 身份见 `G:\backups\cnn_full_20261030\scalers_KEEP\SCALER_IDENTITIES.json`。

### 5.5 强买门槛的现金口径：新旧引擎不可比（真问题，未修）

`backtest/cnn_adapter/target_strategy.py` `budget = usable / len(candidates)`（预算 = 可用现金 / 当日成交家数），
被 `strong_buy` / `min_edge` 跳过的槽位，现金会分摊给成交者。
旧引擎 `backtest/engine.py` `run_backtest_target` 是 `nav / target_size` 每槽固定，跳过即留现金。

实测（target_size=5、3 只被跳过）：旧引擎留 60% 现金，新策略留 **0%**。

影响：`docs/agent/task/agent_task_conclusions.md` §3 的「现金比 14–33%」结论出自旧引擎，
**与当前 adapter 口径不可直接比较**。已在该文档加口径警示。用 `strong_buy` 做实验时务必注意。

### 5.6 回测 CLI 两个坑（都实测过，会让结果口径不清）

**(a) 默认指数目录不存在 → 必须显式 `--index_dir`**

`scripts/run_backtest.py` 的 `default_index_dir()` 返回 `Z:/test/kline_index/day`，
该路径**在 2026-10-31 实测不存在**（`Z:/test` 下只有 `train_data`）。
不带参数直接跑会抛：

```
FileNotFoundError: 指数数据缺失: Z:/test/kline_index/day\000300.SH.parquet
```

可用目录：

| 目录 | 最新日期 | 说明 |
|---|---|---|
| `Z:/prd/kline_index/day` | 2026-10-19 | 833 个指数文件，**推荐** |
| `Z:/dev/kline_index/day` | 2026-09-30 | dev 环境 |

最低可用命令（已实测跑通 rolling 与 target 两种模式）：

```powershell
uv run --project . python -m scripts.run_backtest `
  --preds logs/preds_fullA_2026.npz `
  --parquet "Z:/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet" `
  --index_dir "Z:/prd/kline_index/day" --topn 10 --out_dir logs/bt_check
```

> 上例 `--parquet` 指向旧 F60，只适用于 `preds_fullA_2026.npz` 这类由旧数据训练出的缓存（复现历史）。新训练与验收用 PIT 版路径（见 §2.2）。

**(b) `--horizon` 不参与计算，只能填 10**

- `backtest/cnn_adapter/predictions.py` `PREDICTED_HORIZON = 10`，`LABEL_FORMULA` 由该常量
  派生（`f"...horizon={PREDICTED_HORIZON}"`），与训练默认 `HORIZON=10`（`config/defaults.py`）一致；
  实测预测缓存 `true_ret` 也是 H=10（3 个样本对齐：`cached_true` 与 `open[t+11]/open[t+1]-1` 完全相等）
- `scripts/run_backtest.py --horizon` 默认 `None`，**不参与任何计算**：
  显式传入且 ≠ 10 → `parser.error` 退出码 2（校验在引擎执行前，不会创建 `--out_dir`）；
  不传或传 10 均可正常跑，两者输出的 `metrics.json` 完全相同
- **历史 `config_hash` 不可比**：`config_hash` payload 含 `"horizon": PREDICTED_HORIZON`。
  该常量从 5 改为 10 后，`logs/bt_*/metrics.json` 里旧 hash（如 `aa899b50…`）与新跑（`08b983c7…`）
  不能相等。要证明「代码变了但数字没变」，用 `data_fingerprint`（`0ce5e693…`，未变）+ 逐日 nav 复算，
  不要用 `config_hash`
- 已实测：rolling top10 在 `preds_fullA_2026.npz` 上改动前后 P&L 逐项相同
  （annual -0.4451 / sharpe -2.513 / mdd 0.4136 / final_nav 695813.51 / 超额 -0.4265），只有 `config_hash` 变

### 5.7 horizon 自证现状（已实现，343cc71）

`scripts/run_backtest.py` 的 `load_preds(path, parquet_path)` 会先做 horizon 自证：

- 确定性挑最多 40 个候选下标，跳过 `is_trading=False` / t、t+1、t+1+H 缺 `open` 的样本，最多复算 10 个；
- 逐个比 `open[t+1+h]/open[t+1]-1` 与缓存 `true_ret`，命中 `PREDICTED_HORIZON` 才通过；
- 命中其它 h 或全部不可复算 → 抛 `PredictionHorizonError`，CLI 转 `parser.error`（提示含缓存路径、检测到的 h、期望 h）；
- `parquet_path=None` 时退化为 warning（仅向后兼容的旧调用点，不做静态自证）。

**残留风险**：不传 `parquet_path` 的调用点仍会静默放行 H≠10 缓存。新脚本一律显式传 parquet。
`preds_fullA_2025.npz` 的源头 checkpoint 已丢失（§4.1），校验只能靠自证，不能靠重生成。

完整历史风险清单（含 R2 生成脚本默认 5、R3 双字面量）见
`docs/agent/task/20261031_1700_test-baseline-drift_archive/REPORT.md` 的「遗留风险」章。

---

## 6. 红线

1. 不重签 pin、不把报错测试改绿凑数
2. 不重跑 W1 求收益。W1 是 4 个策略窗口、每窗口按「向下取整/向上取整」两种碎股假设各跑 = 8 个分支；
   因 300502 转增碎股无法确定「该算几股」而 fail-closed 中断，**一个收益数字都没有**，
   只能作为条件情景，进不了达标判定（`docs/research/review_20261030/00-必读/五个问题白话回答.md` §5）
3. 不在 2026-01~08 烧样本上验收
4. 不用 20 只持仓（硬约束 ≤10）
5. 不加回方向择时门（已有三类独立负向证据）
6. 不猜丢失文件内容、不把「无法评价」写成「可评价」
7. **不把单点最优当结论**（这是本轮的核心判据，见 §4.2）
8. **不拿 H=5 缓存当 H=10 用**：`load_preds` 会自证，但**只在传了 `--parquet` 时**；不带 parquet 的调用仍静默放行（§5.7）
9. 不在样本内窗口（2025-01~06）上报告「有效」；邻域实验必须切到 `TRAIN_END=2025-06-30` 之后

---

## 7. 关键文件索引

| 用途 | 路径 |
|---|---|
| 开工前必读（强制） | `docs/research/review_20261030/00-必读/下一次实验必读.md` |
| 26 条路线失败盘点 | `docs/research/review_20261030/00-必读/五个问题白话回答.md` §3 |
| 最终交付与验收状态 | `docs/research/final_delivery_20261030.md` |
| 数据缺口真相 | `docs/research/review_20261030/20-专项审计/quant_source_audit_20261030.md` |
| 训练数据股票问题 | `docs/research/review_20261030/20-专项审计/train_data_stock_audit_20261030.md` |
| 八项不可复现判定 | `docs/research/review_20261030/20-专项审计/fill_gap_analysis_20261030.md` |
| 归一化决策唯一事实源 | `docs/per_code_normalization_spec.md` |
| 历史任务结论汇编 | `docs/agent/task/agent_task_conclusions.md` |
| 训练入口 | `train.py` |
| 回测入口 | `scripts/run_backtest.py` |
| 参数邻域扫描 | `scripts/research/neighborhood_validation.py` |
| 邻域稳定性诊断 | `scripts/research/neighborhood_stability.py` |
| 邻域验证报告（2025 实测） | `docs/research/neighborhood_validation_20261031.md` |
| 本轮改动与遗留风险清单 | `docs/agent/task/20261031_1700_test-baseline-drift_archive/REPORT.md` |
| 滚动信号 | `scripts/generate_walkforward_signals.py` |
| 分批回测 | `backtest/cnn_adapter/staged_candidate_runner.py` |
| 数据导出 | `D:\code\quant\scripts\export_training_data.py` |
| P0 冷备份 | `G:\backups\cnn_full_20261030\` |
| 外置证据（14.0 GB） | `D:\code\cnn_full_20260905\evidence_tmp_20261030\` |
| 结论性报告归档（223 份） | `docs/archive/temp_reports_20261031/` |

---

## 8. 建议技能

| 场景 | 技能 |
|---|---|
| **任何 cnn 代码改动** | `quant-model`（兼容别名 `cnn-harness`）—— 3-agent 流水线 + 质量门 |
| 排查「跑不通/结果不对」 | `systematic-debugging` —— 先定位再改 |
| 隔离实验分支 | `using-git-worktrees` |
| 多个独立调研并行 | `dispatching-parallel-agents` |

**只推进实验、不改代码** → 不用加载技能，按 §4 做，但先读 §7 第一行那份必读文档。

---

## 9. 未验证的假设

记号：**假设** = 有推测但未证实；**未验证** = 根本没查过。

1. ~~**假设**：`alpha_factor` 财务因子全空是「这代产物未重算」而非永久损坏~~ —— 已证实并解决：quant 侧重算并修复 PIT（`a47e233`），PIT 版 13 列非空率 85–99%，见 §3.2。
2. **假设**：`kline_index` 比个股慢 4 个交易日是采集节奏差异而非断供 —— 只看到日期差，未查采集日志。
3. **假设**：`Z:\prd\model_features`（5,100 文件，2025-11 ~ 2026-08）是模型侧特征缓存 —— 只看了单文件结构，未追调用方。
4. **未验证**：F60 的 12 个新增两融因子列（6 个 G 组 `*_raw` + 6 个 N 组 `*_ts`）是否应保留在默认 52 特征内。
   这 12 列**已全部在** `APPROVED_RAW_FEATURES` 中，「是否该进 52 列」已不成立；未查过的是「是否该保留 / 是否该启用」。
5. **未验证**：参数邻域「高原」的判定阈值（多宽算宽、多平算平）尚无标准，需本轮实验后固化。
