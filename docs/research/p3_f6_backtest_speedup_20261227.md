# 分红除权季折回测性能定位与提速（2026-12-27）

**唯一判定：`晋级可合并`**

公开回测执行链路在 `4–9 月` 分红除权季折出现 `7–30×` 的异常耗时。本报告记录定位结果、无语义变化的缓存/索引优化、F6 单臂与全折耗时，以及对既有双雷达基线结果的逐格对账。全部验证在原始价 `backtest-core` 端到端链路完成，`stale=0`。

---

## 1. 定位结果

对 F6（`2023-04-01..2023-09-30`，`123` 个信号日，`admitted_events=3380`）使用 `cProfile` 与逐方法计时，暖臂（第二次及以后复用同一 fold context）耗时构成：

| 热点 | 优化前暖臂耗时 | 根因 |
|---|---:|---|
| `RawExecutionStateLookup.get` | **17.55s**（含 `_derive_code` 17.53s / `_read_raw` 16.42s） | F6 实际触达 **563** 个代码，`_states`/`_histories` 缓存上限均为 **512**；跨臂按相同顺序循环扫描时 563 > 512 造成 LRU/FIFO 全程抖动，每臂重读 561 个原始 parquet 并重算状态（`codes_loaded` 每臂 +561）。 |
| `backtest_core` `AccountState.__post_init__` / `_freeze_mapping` | 约 **3–4s** | F6 窗口累计产生 **11,030** 个公司行动操作（`RecordPosition 3380` / `CreateCashReceivable 3328` / `CashPayment 3328` / `CreateShareEntitlement 497` / `ListShareEntitlement 497`），随日期累积进 `processed_action_operations`、`record_positions`、`record_costs`，每次账户状态构造重复校验；微基准 11,030 ops 单次构造约 3ms × 905 次 ≈ 2.7s。 |
| `CorporateActionProvider.account_operations_for_day` + `tax_metadata` | **0.55s** | 每交易日全量扫描 3,380 个事件，且 `account_operations_for_day` 内部每日重复调用 `tax_metadata`（再次全扫事件）。 |
| 原始行情加载 `CnnRawMarketDataProvider._load` | 暖臂 0.004s | `records_cache` 跨臂生效，`read_raw_market_inputs` 暖臂 0 次；此前怀疑的重复加载实际为上面的 `RawExecutionStateLookup._read_raw`。 |
| fold context 构建 | 35–45s/折 | 一次性成本（SQLite 名册/分红/复权查询与除权参考 prefetch），与臂数无关。 |

`10–3 月` 折（`F1/F3/F5/F7`）触达代码数低于 512 且公司行动事件很少，不触发上述抖动，因此单臂通常 `<1s`；`4–9 月` 折（`F2/F4/F6/F8/F10/F12`）同时命中缓存抖动与大量 CA 操作累积，导致整折放大到数百至数千秒。

---

## 2. 优化内容（零语义变化）

| 文件 | 改动 |
|---|---|
| `backtest/cnn_adapter/ca/raw_execution_states.py` | `_HISTORY_CACHE_CODES` 512→4096，`_states` 改为 LRU（命中时 `move_to_end`）；`_read_raw` 仅保留 `self.calendar` 内的日期（`_derive_code` 只消费日历日的 `opens/has_bar/prev_close`，状态值逐位不变，单代码内存显著缩小）；共享 `_RAW_BYTES_CACHE_MAX` 64→1024。 |
| `backtest/cnn_adapter/ca/raw_market_inputs.py` | 共享 `_RAW_BYTES_CACHE_MAX` 64→1024（原始日线单文件实测 ≤165KB，1024 项约 100MB/进程）。 |
| `backtest/cnn_adapter/ca/corporate_actions.py` | `CorporateActionProvider.__init__` 按日期预索引 `_by_day`（保留 `_events` 原顺序，操作元组顺序与逐日全量扫描逐位一致）；`tax_metadata` 按 policy 缓存并返回副本；`account_operations_for_day` 只遍历当日相关事件。 |
| `scripts/research/benchmark_fold_backtest.py` | 新增可复用的单折基准/对账脚本：支持单臂 cold/warm 计时、`cProfile`、`--all-arms`（124 臂）、`--plan-a`（16 臂）与逐字段 `max_diff`/`stale_sum` 汇总。 |

未修改 `config/defaults.py`、`train.py`、`docs/archive/*`、`scripts/frozen/*`、`artifacts/baseline/b4060_robust_v2/`，也未写入任何既有缓存 junction 目录。

---

## 3. 耗时对比

### 3.1 F6 单臂与全折（124 臂）

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| 单臂 cold（首次） | 33.00–34.36s | 29.62s（F6 全折首臂；另一次独立单臂测量 40.78s，同期 context build 也从 39→45s，受存储/主机负载波动影响） |
| 单臂 warm | 24.13–25.77s | **6.92–7.34s**（独立单臂）；F6 全折暖臂中位 **7.68s**（3.36×） |
| F6 124 臂全折（context + arms） | 双雷达墙钟 71.4 分钟（18:15:19→19:26:42，3 worker 并发；handoff 记录独立口径 49 分钟 / 2927s） | **1048.69s（17.48 分钟）**；tmux 进程墙钟 1066.43s（17.77 分钟）；其中 context 35.05s、arms 1013.64s |
| 相对基线 | — | 对 71.4 分钟口径 **4.0×**；对 49 分钟口径 **2.8×**（口径含并发/独立差异，见上） |

F6 优化后冷臂仍包含一次性读取 561 个原始 parquet 的成本；全折 124 臂中仅首臂 cold，其余 123 臂复用 fold context 内缓存。

### 3.2 全部慢折（`4–9 月`）耗时

优化前基线来自双雷达报告（`4–9 月`折 124 臂 637–2,927s，其中 F6 最深）与折 JSON 完成时间；优化后为全 14 折方案 A 验证中每折 16 臂（4 base + `exp_min` 3 档×4 格）单进程实测（非 124 臂全量重跑，含每折 context 构建）：

| 折 | 优化前参考（124 臂） | 优化后 16 臂实测 elapsed（context + arms） | 优化后 arms_sec |
|---|---:|---:|---:|
| F1 | 109s（墙钟，3 worker） | 21.56s | 17.74s |
| F2 | 637s 级别慢折 | 174.38s | 138.01s |
| F3 | 113s（墙钟，3 worker） | 23.79s | 19.10s |
| F4 | 637s 级别慢折 | 211.80s | 166.89s |
| F5 | 201s（墙钟，3 worker） | 23.45s | 18.81s |
| **F6** | **2927s / 49min（独立口径）；71.4min 墙钟** | **209.95s（16 臂）**；124 臂全量见 §3.1 | 170.47s（16 臂） |
| F7 | 88–104s 级快折 | 34.53s | 31.41s |
| F8 | 637s 级别慢折 | 213.28s | 163.64s |
| F9 | 202s（墙钟，3 worker） | 55.06s | 46.49s |
| F10 | 637s 级别慢折 | 208.10s | 163.14s |
| F11 | 203s（墙钟，3 worker） | 60.49s | 50.20s |
| F12 | 637s 级别慢折 | 149.57s | 120.07s |
| F13_POST | — | 10.13s | 7.30s |
| OOD_1M | — | 4.62s | 2.22s |

慢折在优化后单臂暖耗时中位约 7–8s，不再随触达代码数超过 512 而每臂重复读盘。

---

## 4. 逐格对账结果

### 4.1 F6 全 124 臂（对账 `logs/dual_radar_fusion_20261227/folds/F6.json`）

- 覆盖：全部 **124/124** 臂（`base` 4 格 + 10 信号 × 3 ramp × 4 格）。
- `total_return` `max_diff = 0.0`；逐字段 `annual / excess / sharpe / mdd / turnover / avg_exposure / bench_cum / pass / stale` 全部 `max_diff = 0.0`。
- `stale_sum = 0`（124 臂全部 `stale=0`）。

### 4.2 全 14 折方案 A（对账 `logs/dual_radar_fusion_20261227/folds/*.json`）

- 范围：`F1..F10 + F11 + F12 + F13_POST + OOD_1M` 共 **14 折 × 16 臂 = 224 臂**；每折包含 `base` 4 格（`w40/w50 × t1000/t1200`）与代表信号 `exp_min` 全部 3 档（`q20_q90_f50 / q20_q90_f00 / q60_q90_f00`）× 4 格。
- 结果：`total_return / annual / sharpe / mdd / turnover / avg_exposure / pass / stale` 逐格 `max_diff = 0.0`；**224/224 臂 `stale_sum = 0`**。
- `F12` 的 `bench_cum` 与 `excess` 存在机器精度级差异：`bench_cum` `2.22e-16`、`excess` `4.44e-16`。原因是外部指数文件 `Z:/prd/kline_index/day/000300.SH.parquet` 的修改时间为 `2026-12-27 19:45:35`，晚于双雷达基线完成时间 `19:26:42`，基准文件发生外部微调；策略侧结果（`total_return` 等）仍逐位一致，非本次代码改动引入。除该外部基准 ulp 外，其余字段与折 `max_diff` 全为 `0.0`。

---

## 5. 复现命令

环境约定：

```powershell
cd D:\code\cnn_full_20260905\wt\p3-f6-speedup
$env:PYTHONPATH = "D:\code\cnn_full_20260905\wt\p3-f6-speedup;D:\code\cnn_full_20260905\cnn"
$py = "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe"
```

F6 全 124 臂耗时与对账：

```powershell
& $py -m scripts.research.benchmark_fold_backtest --fold F6 --all-arms `
  --out logs\p3_f6_speedup_20261227\f6_after.json
```

单臂 cold/warm 计时（可选 `--profile`）：

```powershell
& $py -m scripts.research.benchmark_fold_backtest --fold F6 `
  --arm base__w40_t1000 --repeats 2
```

全 14 折方案 A（每折 16 臂）：

```powershell
foreach ($fn in "F1","F2","F3","F4","F5","F6","F7","F8","F9","F10","F11","F12","F13_POST","OOD_1M") {
  & $py -m scripts.research.benchmark_fold_backtest --fold $fn --plan-a `
    --out "logs\p3_f6_speedup_20261227\plan_a_$fn.json"
}
```

单元测试与静态检查：

```powershell
& $py -m unittest tests.unit.backtest.test_corporate_actions `
  tests.unit.backtest.test_raw_execution_states `
  tests.unit.backtest.test_raw_market_inputs `
  tests.unit.backtest.test_raw_market_provider `
  tests.unit.backtest.test_corporate_action_runner_e2e -q
& $py -m compileall -q backtest\cnn_adapter\ca scripts\research\benchmark_fold_backtest.py
& $py -m ruff check backtest/cnn_adapter/ca scripts/research/benchmark_fold_backtest.py
```

说明：CA/raw 相关 70 项单测中 69 项通过；`tests.unit.backtest.test_corporate_action_context.CoreRunnerContextTest.test_all_real_core_updates_forwarded_without_projection` 在主工作区 main 上同样失败（`ExecutionPhase.CASH_OPERATION` 未转发），属既有失败，与本次改动无关。

---

## 6. 紧凑结果 JSON

```json
{"plan_a":{"folds":["F1","F2","F3","F4","F5","F6","F7","F8","F9","F10","F11","F12","F13_POST","OOD_1M"],"arms_per_fold":16,"total_arms":224,"total_stale":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"by_fold":{"F1":{"arms":16,"context_sec":3.83,"arms_sec":17.74,"elapsed_sec":21.56,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F2":{"arms":16,"context_sec":36.37,"arms_sec":138.01,"elapsed_sec":174.38,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F3":{"arms":16,"context_sec":4.69,"arms_sec":19.1,"elapsed_sec":23.79,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F4":{"arms":16,"context_sec":44.91,"arms_sec":166.89,"elapsed_sec":211.8,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F5":{"arms":16,"context_sec":4.64,"arms_sec":18.81,"elapsed_sec":23.45,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F6":{"arms":16,"context_sec":39.48,"arms_sec":170.47,"elapsed_sec":209.95,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F7":{"arms":16,"context_sec":3.12,"arms_sec":31.41,"elapsed_sec":34.53,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F8":{"arms":16,"context_sec":49.64,"arms_sec":163.64,"elapsed_sec":213.28,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F9":{"arms":16,"context_sec":8.58,"arms_sec":46.49,"elapsed_sec":55.06,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F10":{"arms":16,"context_sec":44.97,"arms_sec":163.14,"elapsed_sec":208.1,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F11":{"arms":16,"context_sec":10.29,"arms_sec":50.2,"elapsed_sec":60.49,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"F12":{"arms":16,"context_sec":29.5,"arms_sec":120.07,"elapsed_sec":149.57,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":2.220446049250313e-16,"excess_diff":4.440892098500626e-16},"F13_POST":{"arms":16,"context_sec":2.83,"arms_sec":7.3,"elapsed_sec":10.13,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0},"OOD_1M":{"arms":16,"context_sec":2.4,"arms_sec":2.22,"elapsed_sec":4.62,"stale_sum":0,"max_diff_total_return":0.0,"max_diff_strategy_fields":0.0,"bench_cum_diff":0.0,"excess_diff":0.0}}},"f6_all_124":{"arms":124,"context_sec":35.05,"arms_sec":1013.64,"elapsed_sec":1048.69,"warm_median_sec":7.68,"cold_first_sec":29.62,"stale_sum":0,"max_diff_total_return":0.0,"field_max_diffs":{"total_return":0.0,"annual":0.0,"excess":0.0,"sharpe":0.0,"mdd":0.0,"stale":0.0,"turnover":0.0,"avg_exposure":0.0}}}
```

产物位置（本机未入库日志）：`logs/p3_f6_speedup_20261227/f6_after.json`、`plan_a_*.json`、`f14_plan_a.log`、`compact_summary.json`。

---

## 7. 未解除门禁披露

本次只做零语义性能优化，不改变任何策略/回测口径，以下既有门禁保持未解除：

- `#8` 退出阈值稳定性问题未闭环；
- `st_verification="unverifiable"`（`st_policy="roster"` 闭世界假设，`formal_acceptance="hypothesis_only"`）；
- 股息税为静态 `20%` 现金分红预扣压力口径（`cash_dividend_20pct_stress`），未实现持股期差别化个税，不等于完整税后结果；
- `F12` 原始库存在 `open=0.0` 异常证券日，部分臂走 `adjusted_fallback`；
- `C_attn_lam050` 分位源自非重叠测试折，尚未补齐训练期 OOF 序列（影响双雷达策略结论，不影响本次性能对账）；
- 无 `2026-12-18` 之后的真前瞻新样本；`F13_POST`/`OOD_1M` 均为已参与探索期的历史区间。
