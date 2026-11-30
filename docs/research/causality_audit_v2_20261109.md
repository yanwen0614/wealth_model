# v2 协议因果性审计（2026-11-09）

> 目的：对 v2 协议链路做「无未来函数、无特征泄漏」的逐项核验。
> 结论先行，证据在后。断言范围为本文 §5 明示的覆盖边界。

---

## 0. 范围与口径

| 项 | 内容 |
|---|---|
| 审计对象 | HEAD `c84abfe`（v2 折集 `scripts/research/walkforward_folds_v2.py` + 训练/完整日历推理/评估参数化） |
| 审计时点 | 2026-11-09 |
| 证据来源 | 代码路径、特征缓存元数据（`E:\cnn_cache`，只读）、`logs/walkforward_v2/{F1,F2}/run_s42` 既存产物（`run_identity.json` / `config.json`）、既有单元测试 |
| 只读边界 | 不重跑训练、推理、回测；不写 `logs/`；不改仓库文件 |
| 产物溯源 | F1/F2 的 `run_identity.json` 记 `git_head=32052bf`（`c84abfe` 的父提交）；`c84abfe` 的提交内容为 v2 折集与评估参数化 |

未覆盖项集中在 §5：源数据层 PIT、运行时 IO 追踪、v2 全 10 折逐折数值、v2 完整日历/回测产物。

---

## 1. 结论摘要

**未发现未来函数或特征泄漏。** 逐项核验以下全部通过。

| 项 | 内容 | 结论 |
|---|---|---|
| A1 | 标签公式 `open[t+1+H]/open[t+1]-1`，H=10 | 通过 |
| A2 | 窗口末行取 y（`label_pos = s+seq_len-1`） | 通过 |
| A3 | `valid_starts` 不越 `end_date` | 通过 |
| B4 | transform 纯逐行 | 通过 |
| B5 | relative 用 `close[t-1]` | 通过 |
| B6 | `cs_*`/`mkt_*` 截面同日 only | 通过 |
| B7 | relative 无状态 | 通过 |
| C8 | 缓存 key 覆盖全部影响字段 | 通过 |
| C9 | 训练不读 test 窗 | 通过 |
| C10 | 早停只看 val | 通过 |
| C11 | 早停指标 = val RankIC | 通过 |
| D12 | 推理免未来标签 | 通过 |
| D13 | checkpoint/scaler 同源 | 通过 |
| D14 | 推理日 ≤ `test_end` | 通过 |
| E15 | 信号 T / T+1 开盘执行 | 通过 |
| E16 | 基准按声明窗 | 通过 |
| F17 | 折链不变式 | 通过 |
| F18 | cap 采样确定性 | 通过 |
| F19 | #8 留一法排除自身 | 通过 |

两条例外观察（均非泄漏，见 §4）：warmup context 行截面特征在不完整股票池日期上重算；`_apply_excess_labels` 的截面均值按各数据集自身帧计算。

五项局限（见 §5）：未重跑链路、未验证源层 PIT、未覆盖 v2 全 10 折数值、v2 无完整日历/回测产物、warmup 探针为抽样。

---

## 2. 逐项证据

### A 标签因果性

**A1 标签公式 —— 通过**
`data/labels.py:6-19` `_future_ret_open_open`：`base = open_arr[1: n - horizon]`、`target = open_arr[1 + horizon:]`、`values = target / base - 1`，即 `future_ret[t] = open[t+1+horizon] / open[t+1] - 1`，horizon=10，严格向后偏移两段起点。

**A2 窗口末行取 y —— 通过**
`data/dataset.py:403` `label_pos = s + self.config.seq_len - 1`；窗口 `[s, s+seq_len)` 的末行即标签日，标签用到 `open[label_pos+1]` 与 `open[label_pos+1+horizon]`（即 `open[s+60]`/`open[s+70]`），只需标签日之后存在 `horizon+1` 行。

**A3 `valid_starts` 不跨窗 —— 通过**
`data/reader.py:304-305`：`apply_time_filter_with_context` 在 context 拼接后仍执行 `df = df[df["kline_time"] <= pd.to_datetime(cfg.end_date)]`，帧本身不越窗；`max_s` 带标签分支为 `n - seq_len - horizon`（`data/reader.py:579`）。
实测（探针 1）：v2 F1 训练缓存最大标签日 2020-03-16 < `train_end` 2020-03-31，标签日后最少剩余 11 行，无窗口缺 `horizon+1` 未来行。

### B 特征因果性

**B4 transform 纯逐行 —— 通过**
`data/transform_kernel.py:21-31`（`relative_transform`）与 `:34-62`（`apply_column_rule`）：只有 `np.roll`/除法/`arcsinh`/`np.clip`/`np.where(missing, 0.0, ...)` 等逐元素与相邻行算术，无跨日聚合、无拟合统计（relative 路径）。

**B5 relative 用 `close[t-1]` —— 通过**
`data/transform_kernel.py:27-31` `previous = np.roll(helper, 1)`，`previous[0] = np.nan`，`np.divide(vals, previous) - 1`。
实测（探针 2）：`close=10,20,40,80`、`open=100` → `[0.0, 5.0, 4.0, 1.5]`；首行 NaN 经填 0 后为 0.0，第二值 9 被 `clip±5` 截到 5。

**B6 截面同日 only —— 通过**
`data/cs_mkt.py:42` `values.groupby(df["kline_time"].to_numpy()).rank(pct=True)`；`:94` `frame.groupby("kline_time", sort=True)`。分组键只有当日 `kline_time`，未来行不参与当日 rank。

**B7 relative 无状态 —— 通过**
`data/scaler.py:356` `RelativeScaler`：`__dict__` 仅 `['add_mask','feature_cols','feature_cols_out','mask_cols']`，无 `fit`/`save`/`per_code_stats` 属性。
实测（探针 2）：同输入两次 `max|diff|=0.0`；先 transform 其他 code 再回算原输入，`max|diff|=0.0`。

### C 数据切分与训练

**C8 缓存 key 完整 —— 通过**
`data/feature_cache.py:83-128` `compute_cache_key` 的 payload 含 `cache_format_version`/`base_identity`/`role`/`rolling_scope`/`scaler_identity_hash`/`seq_len`/`horizon`/`max_windows_per_code`/`bins_digest`，并对非默认 `label_mode`、开启的 `cs_rank`+列子集、开启的 `mkt_factors`+因子列表、`require_labels=False` 追加字段；`data/cached_dataset.py:148-224` `scaler_identity` 写入 `fit_start_date`/`fit_end_date`/parquet 路径/size/mtime/`transform_digest`/`SCALER_VERSION` 后进入 key。
实测（探针 6）：34 个缓存目录 34 个不同 key，训练/验证 role 分离，每个训练缓存 `label_max < kline_max`。

**C9 训练不读 test 窗 —— 通过**
`scripts/research/walkforward_train.py:174-176` `args.test_start = None`、`args.test_end = None`；`:384-385` `cfg["TEST_START"] = None`、`cfg["TEST_END"] = None`；`:563` 落盘 `"test_window": {"start": fold.test_start, "end": fold.test_end, "read": False}`。
元数据（探针 3/4）：`run_identity.test_window = {'start':'2020-10-01','end':'2021-03-31','read':false}`；`config.json` 的 `TEST_START`/`TEST_END` 均为 `null`。

**C10 早停只看 val —— 通过**
`scripts/research/walkforward_train.py:508` 自建训练循环每 epoch 仅 `val_res = _validate(model, val_loader, criterion, device, val_dates, val_rets)`；`:425` 只构造 `train_loader, val_loader, scaler_stats`，全程无 test loader。

**C11 早停指标 = val RankIC —— 通过**
`scripts/research/walkforward_train.py:517` `score = val_res["rank_ic"] if resolved_metric == "rank_ic" else -val_res["loss"]`；`run_identity.json` 记 `early_stop_metric=rank_ic`、`early_stop_metric_requested=rank_ic`、`early_stop_degraded=false`，`best_score=0.10601`（F1）。

### D 推理与产物同源

**D12 推理免未来标签 —— 通过**
`scripts/research/walkforward_fullcalendar.py:461` `inference_only=True` → `scripts/eval_bins_mapping.py:291` `require_labels=not inference_only` → `data/reader.py:579` `max_s = n - seq_len + 1`（只需窗口末行存在）。`data/dataset.py:182-191` 同时禁止推理模式设置 `max_windows_per_code` 或用于 training role。

**D13 checkpoint/scaler 同源 —— 通过**
`scripts/research/walkforward_fullcalendar.py:430` `run_path = old_root / fold_name / run_dir / "best_model.pth"`（该折训练产出），`:454` `allow_fit_scaler=False`：relative 只按 `COLUMN_RULES` 重建变换，不做任何 fit。

**D14 推理日 ≤ `test_end` —— 通过**
`scripts/research/walkforward_fullcalendar.py:274-282`：`out_of_range = [d for d in days_new if d < fold.test_start or d > fold.test_end]`，非空即 `raise CoverageError`；同时声明窗内缺交易日也 raise。

### E 执行与基准

**E15 信号 T / T+1 开盘 —— 通过**
backtest-core（`wheels/backtest_core-0.1.2-py3-none-any.whl`，安装于 `.venv/Lib/site-packages/backtest_core/`）`policies/execution.py:41-61`：`T1_OPEN` 分支 `index = bisect_right(dates, signal_date)` 返回严格下一交易日（`:51`）；`:64-75` `execution_price` 在 `T1_OPEN` 返回 `bar.open`（`:69-70`）；`:78-94` `validate_no_lookahead` 要求 `T1_OPEN` 下 `execution_time > signal_time`，否则 raise（`:87-89`）。本仓 `backtest/cnn_adapter/execution_audit.py:128-129` 强制 `execution_mode == "t1_open"`。

**E16 基准按声明窗 —— 通过**
`scripts/research/walkforward_eval.py:510-527` `benchmark_window(index_dates, index_close, lo, hi)` 按指数交易日全集截取 `[lo, hi]`，年化期数 = 区间交易日数 − 1；`:693` 以 `fold.test_start, fold.test_end` 生成 `bench_declared`（`:694` 的 `bench_actual` 为诊断口径）。

### F 折定义与判据实现

**F17 折链不变式 —— 通过**
`scripts/research/walkforward_folds_v2.py:104-149` `validate_folds_v2()` 断言：10 折；`train_start` 恒为 `TRAIN_START_V2`；`train_start < train_end < val_start <= val_end < test_start <= test_end`；按 `test_start` 排序后 test 窗两两不重叠且首尾相接（`_next_day(left.test_end) == right.test_start`）；首折起点 `COVERAGE_START_V2`、末折终点 `COVERAGE_END_V2`。
实测（探针 17）：`validate_folds_v2()` 复跑通过，F1–F10 `chain_ok=True`，`MIN_PASS_FOLDS_V2 = 8/10`。

**F18 cap 采样确定性 —— 通过**
`data/reader.py:598-602`：`len(valid_starts) > max_windows_per_code` 时 `idx = np.linspace(0, len(valid_starts) - 1, max_windows_per_code, dtype=int)`，对升序 `valid_starts` 均匀取位，不读取标签值、不含随机数。推理模式由 `data/dataset.py:182-191` 禁止设置 cap。

**F19 #8 留一法 —— 通过**
`scripts/research/walkforward_eval.py:916-968` `_leave_one_out_spearman`：逐折 `others = np.delete(arr, k, axis=0)`，参考均值为「其余折」有限值算术平均，不含折 k 自身。
实测（探针 19）：5 折探针 `loo spearman = [1.0, 1.0, 1.0, 1.0, nan]`，`undefined_reasons = {"4": "constant_window"}`；fold0 参考均值 `[0.205, 0.2725, 0.345]`（= 后 4 行均值），row0 未参与。

---

## 3. 实测探针

探针脚本位于 `tmp/audit_causality/`（不入库，见 §6）。缓存目录 `E:\cnn_cache` 只读取 `meta.json` 与索引小数组。

### 探针 1 — v2 F1 训练缓存标签日上界

```
$env:PYTHONPATH='.'; uv run --project . python tmp/audit_causality/probe1_label_bounds.py

cache key: 90bde9b3f6632a7d role: training
n_windows: 3286831 total_rows: 3535401
label day min: 2015-07-01T00:00:00.000000000 max: 2020-03-16T00:00:00.000000000
train_end: 2020-03-31
max_label_day <= train_end: True
min rows after label_pos (need >= horizon+1=11): 11
any window lacking horizon+1 future rows: False
window_rows_before_label (should be seq_len-1=59): 59 59
label day count: 1147 first: 2015-07-01 last: 2020-03-16
windows on last 3 label days: {'2020-03-12': 3527, '2020-03-13': 3527, '2020-03-16': 3518}
```

### 探针 1b — 训练/验证标签日互斥

```
$env:PYTHONPATH='.'; uv run --project . python tmp/audit_causality/probe1b_val_bounds.py

validation 3537ebe32eeb0226-g0 n_windows=410,120 label 2020-04-01 .. 2020-09-15 days=114
training   90bde9b3f6632a7d-g0 n_windows=3,286,831 label 2015-07-01 .. 2020-03-16 days=1147
validation ba637eacd584340c-g0 n_windows=410,120 label 2020-04-01 .. 2020-09-15 days=114
validation e86190dbcaeaf245-g0 n_windows=410,120 label 2020-04-01 .. 2020-09-15 days=114

[train 90bde9b3f6632a7d-g0] max_label_day=2020-03-16 <= train_end=2020-03-31: True
[val 3537ebe32eeb0226-g0] label range within [2020-04-01,2020-09-30]: True
[val ba637eacd584340c-g0] label range within [2020-04-01,2020-09-30]: True
[val e86190dbcaeaf245-g0] label range within [2020-04-01,2020-09-30]: True

train/val label-day overlap: 0 []
train label days > train_end: 0
```

### 探针 2 — RelativeScaler 无状态

```
$env:PYTHONPATH='.'; uv run --project . python tmp/audit_causality/probe234_folds.py   # PROBE 2 段

has 'fit' attr: False | has 'save': False | has per_code_stats: False | __dict__: ['add_mask', 'feature_cols', 'feature_cols_out', 'mask_cols']
same input twice, max|diff|: 0.0 | identical: True
after transforming other code, max|diff| vs first: 0.0
open/close[t-1]-1 with close=10,20,40,80 -> [0.0, 5.0, 4.0, 1.5]
expected [nan, 100/10-1, 100/20-1, 100/40-1] = [nan, 9, 4, 1.5]
P group rules: {'open': ('relative', 'close'), 'close': ('relative', 'close'), 'high': ('relative', 'close'), 'low': ('relative', 'close')}
```

### 探针 3 — `run_identity.test_window.read`

```
test_window: {'start': '2020-10-01', 'end': '2021-03-31', 'read': False}
read == False: True
fold_set: v2 | protocol: expanding | normalize: relative | label_mode: excess
```

### 探针 4 — `config.json` 窗口

```
NORMALIZE = 'relative'
TRAIN_START = '2015-07-01'
TRAIN_END = '2020-03-31'
VAL_START = '2020-04-01'
VAL_END = '2020-09-30'
TEST_START = None
TEST_END = None
SEQ_LEN = 60
HORIZON = 10
CS_RANK = True
MKT_FACTORS = True
train_end < val_start: True
```

### 探针 5 — 既有因果性测试

```
$env:PYTHONPATH='.'; uv run --project . python -m unittest \
    tests.unit.data.test_identity tests.unit.data.test_causality_truncation tests.unit.data.test_transform_kernel

Ran 21 tests in 19.856s
OK
```

```
$env:PYTHONPATH='.'; uv run --project . python -m unittest \
    tests.unit.data.test_prediction_roster_causality \
    tests.unit.scripts.test_walkforward_folds_v2 \
    tests.unit.scripts.test_walkforward_cache_isolation

Ran 33 tests in 4.776s
OK
```

### 探针 17/19 — 折链与留一法

```
PROBE 17: validate_folds_v2 + window invariants
  F1: 2015-07-01~2020-03-31 | 2020-04-01~2020-09-30 | 2020-10-01~2021-03-31  chain_ok=True
  F2: 2015-07-01~2020-09-30 | 2020-10-01~2021-03-31 | 2021-04-01~2021-09-30  chain_ok=True
  F3: 2015-07-01~2021-03-31 | 2021-04-01~2021-09-30 | 2021-10-01~2022-03-31  chain_ok=True
  F4: 2015-07-01~2021-09-30 | 2021-10-01~2022-03-31 | 2022-04-01~2022-09-30  chain_ok=True
  F5: 2015-07-01~2022-03-31 | 2022-04-01~2022-09-30 | 2022-10-01~2023-03-31  chain_ok=True
  F6: 2015-07-01~2022-09-30 | 2022-10-01~2023-03-31 | 2023-04-01~2023-09-30  chain_ok=True
  F7: 2015-07-01~2023-03-31 | 2023-04-01~2023-09-30 | 2023-10-01~2024-03-31  chain_ok=True
  F8: 2015-07-01~2023-09-30 | 2023-10-01~2024-03-31 | 2024-04-01~2024-09-30  chain_ok=True
  F9: 2015-07-01~2024-03-31 | 2024-04-01~2024-09-30 | 2024-10-01~2025-03-31  chain_ok=True
  F10: 2015-07-01~2024-09-30 | 2024-10-01~2025-03-31 | 2025-04-01~2025-09-30  chain_ok=True
all folds ok: True | MIN_PASS_FOLDS_V2: 8 / 10

PROBE 19: leave-one-out excludes self
loo spearman: [1.0, 1.0, 1.0, 1.0, nan]
meta: {"n_folds": 5, "skipped_params": [], "n_params_used_by_fold": [3, 3, 3, 3, 3], "undefined_reasons": {"4": "constant_window"}}
reference mean for fold0 (excludes row0): [0.205, 0.2725, 0.34500000000000003]
row0 not included: True
```

---

## 4. 已记录的观察（非泄漏）

### 4.1 warmup context 行的截面特征在不完整股票池日期上重算

`start_date` 截断后，早于 start 的 context 日期上 `mkt_*`/`cs_*` 与全历史帧不同。

- 机制：`data/reader.py:440-449` 的 `compute_cross_sectional_rank` / `compute_market_factors` 在 `apply_time_filter_with_context` 之后计算；context 阶段每股只保留自己最后 59 行（`data/reader.py:79-83` `context_limit_for`，relative 非 rolling → `max(seq_len-1, 1) = 59`），早期日期只有少数股票在场，因此这些日期的截面口径与全历史帧不同。
- 因 rank/均值只在同一交易日内做，不含未来信息。
- 影响面仅限窗口最前端若干根 warmup 特征的横截面口径与训练期不完全一致；声明窗内（`>= start_date`）对 `mkt_mom_20d` 实测差异为 0，其余列未单独拆分该段。

实测（探针 7，3 只代码合成帧）：

```
start_date = 2019-05-21 | full rows/code: 400 | cut rows/code (incl context): 319
common dates: 319 first: 2019-04-24 last: 2020-07-13

mkt_mom_20d      max_abs_diff=0.0162907 n_differing_days=19/319
mkt_vol_20d      max_abs_diff=0.00252499 n_differing_days=19/319
mkt_mom_5d       max_abs_diff=0.0089431 n_differing_days=4/319
mkt_breadth_up   max_abs_diff=0 n_differing_days=0/319
close            max_abs_diff=0.00752779 n_differing_days=1/319
open             max_abs_diff=0.0117818 n_differing_days=1/319

mkt_mom_20d differing days ON/AFTER start_date (299 days): 0
```

`mkt_mom_20d` 的 19 个差异日为 2019-04-24 ~ 2019-05-20，均在 `start_date`（2019-05-21）之前；以 `d > start_date` 统计的 299 天差异为 0，`start_date` 当日（19 个差异日之外）差异亦为 0，故 `>= start_date` 段整体无差异。其余列只打印合计天数，未单独拆分该段；差异归因于 `[首个 context 日, start_date)` 段，对 `mkt_mom_20d` 已实测确认，对其余列仅为机制推断。`close`/`open` 各 1 天差异位于截断帧首行：`cut frame first 3 rows open: [0.0, 0.001948…, 0.005683…]` vs `full frame same dates: [0.011781…, 0.001948…, 0.005683…]`，即截断帧首日无 `close[t-1]` 导致该行 P 组值为 0。

探针 8 在真实缓存上复现同一现象（F1 train 帧 vs F1 val 帧，抽样 200 只代码，仅比对 context 行 `date < 2020-04-01`）：

```
context rows compared train vs val cache:
col                       n  n_differ   max_abs_diff
mkt_mom_20d           11800     11800      0.0477708
mkt_vol_20d           11800     11800      0.0114942
mkt_mom_5d            11800     11001      0.0514139
mkt_breadth_up        11800     10202       0.281479
mkt_dispersion        11800     10202       0.00892103
mkt_turnover          11800     10202       0.0197381
cs_roe                11800     10202       0.296273
```

差异的成因同上：val 帧在 `start_date` 之前只有每只股 59 行 context，同一日历日在两帧的在场股票集合不同，逐日截面统计因此不同。探针只打印了上表所列列，未覆盖全部 `cs_*`/`mkt_*` 列。

### 4.2 `_apply_excess_labels` 的截面均值按各数据集自身帧计算

`data/dataset.py:277-298` `_apply_excess_labels` 按 `kline_time` 跨该数据集帧内全部 code 求均值；train 帧与 val 帧股票集合略有差异，同一标签日在两帧的截面均值基准不完全相同。

- 不涉及未来数据（同日均值），仅口径差异。
- `start_date` 之前的 context 行与标签日天然互斥（`data/dataset.py:277` docstring 与 `valid_starts` 的 `is_context[label_pos]` 过滤）。
- 声明窗内（`>= 2020-04-01`）val 行在 train 帧中无对应行（train 止于 2020-03-31），无法逐位比对，本条以代码路径为依据。

---

## 5. 审计局限

1. **未重跑训练/推理/回测**（禁止）。「训练期间从未物理读取 test 窗」仅为代码路径 + `TEST_*=None` + `run_identity.read=false` 三重静态/元数据证据，**未做运行时 IO 追踪**。
2. **未验证 quant 源层 PIT**：原始因子列（尤其 R 组财务因子 `roe`/`roa`/`net_margin`/`gross_margin`）的 as-of 正确性属源数据层审计；本仓内截断不变性测试只覆盖 reader 侧变换后的前缀一致性，**不能替代**源层回溯核验。
3. **未验证 v2 全 10 折**：审计时仅 F1/F2 完成训练，F3 训练中；其余折缺 `run_identity.json`/cache，A3/D13/F19 的逐折数值未核实，只核实了折定义与代码路径。
4. **v2 尚无完整日历推理/回测产物**（`logs/walkforward_v2_fullcalendar`、`logs/walkforward_v2_fullcalendar_bt` 均不存在），D12/D14/E15/E16 仅核实代码，未对产物实测。
5. **探针 8 只抽样 200 只股票**、仅比对 context 行，未做全市场全量 bitwise 比对。

---

## 6. 复现方式

探针脚本位于 `tmp/audit_causality/`，**不入库**（`tmp/` 被忽略）；本文件记录其输入、命令与期望输出要点，脚本需按原逻辑重建。

| 探针 | 脚本 | 输入（只读） | 期望输出要点 |
|---|---|---|---|
| 1 | `probe1_label_bounds.py` | `E:\cnn_cache\90bde9b3f6632a7d-g0`（F1 training, relative/excess） | `max_label_day <= train_end: True`；`min rows after label_pos: 11`；无窗口缺未来行 |
| 1b | `probe1b_val_bounds.py` | 同上 + F1 validation 缓存（`3537ebe32eeb0226-g0`） | train/val 标签日交集 0；val 标签日 ∈ [2020-04-01, 2020-09-30] |
| 2/3/4/17/19 | `probe234_folds.py` | `logs/walkforward_v2/F1/run_s42/{run_identity,config}.json`；`data.scaler`/`data.schema`；`walkforward_eval._leave_one_out_spearman`；`walkforward_folds_v2` | `__dict__` 四键；两次 transform 逐位一致；`test_window.read=False`；`TEST_*=None`；F1–F10 `chain_ok=True`；LOO `[1,1,1,1,nan]` 且 fold0 参考均值排除 row0 |
| 6 | `probe6_cache_isolation.py` | 遍历 `E:\cnn_cache` 各 `meta.json` + `kline_time.npy` + `window_*` 索引 | 目录数与 distinct key 数相等；每条训练缓存 `label_max < kline_max` |
| 7 | `probe7_boundary_consistency.py` | 合成 mini parquet（3 只代码） | 逐特征 `n_differing_days`；`mkt_mom_20d` 在严格晚于 `start_date` 的 299 天中差异为 0 |
| 8 | `probe8_warmup_mkt_consistency.py` | 抽样 200 只代码，train vs val 缓存 context 行 | 逐列 `n_differ` / `max_abs_diff` |

运行要求：

```bash
# 项目根目录；探针含仓库内模块 import，需把根目录放进 PYTHONPATH
$env:PYTHONPATH='.'
uv run --project . python tmp/audit_causality/<probe>.py
```

要点：

- 缓存与 `logs/walkforward_v2` 均为**只读**输入；探针不写任何目录。
- 探针 6 只扫描 `cache_format_version == "v3_relative_groups"` 的目录，旧 generation 会被跳过（输出条数与目录总数据此变化）。
- 探针 7 自行构造 mini parquet 到临时目录并在结束时清理；不触碰生产 parquet。
- 探针 2/3/4/17/19 共用 `probe234_folds.py`；F1 的 `run_identity.json`/`config.json` 缺失时 PROBE 3/4 段直接失败。
- 探针 5 的输出含 `Ran N tests` 的耗时行，随机器负载变化；判定依据是末行 `OK`。
- `probe9_cross_section_completeness.py` 的逐日 `rows/date` 分布可用，但其末尾「按 code 汇总 context 行落在不完整股票池日期」一段不予引用：该段用 `datetime64[ns]` 标量与 `datetime.date` 集合比较，恒不相等，属探针自身缺陷。
- 既有回归测试独立于上述脚本，可直接跑（探针 5）：

```bash
$env:PYTHONPATH='.'
uv run --project . python -m unittest \
    tests.unit.data.test_identity tests.unit.data.test_causality_truncation tests.unit.data.test_transform_kernel
uv run --project . python -m unittest \
    tests.unit.data.test_prediction_roster_causality \
    tests.unit.scripts.test_walkforward_folds_v2 \
    tests.unit.scripts.test_walkforward_cache_isolation
```
