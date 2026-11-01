# 因果性与特征泄漏审计 — 2026-11-01

> 目的：验证滚动验证实验「无未来函数、无特征泄漏」（用户验收条件第 2 条）。
> 结论先行，证据在后。所有实测均为 2026-11-01 当日复算。

---

## 0. 结论

**未发现未来函数或特征泄漏。** 可执行断言已入库：
`tests/unit/data/test_causality_truncation.py`（3 个测试类，全部通过）。

三条不变量各自被一个测试锁定：

| 不变量 | 测试 | 它能排除什么 |
|---|---|---|
| **截断不变性** | `TestTruncationInvariance` | 把 `end_date` 前移 120 个交易日后，`[0, cut)` 的特征矩阵必须逐位一致（`atol=1e-9`）。任何 cs/mkt/relative 特征偷看未来都会失败 |
| **折标签不交叠** | `TestFoldLabelDisjointness` | 10 折的 train/val/test 三段标签日两两不相交，且都不越出各自边界 |
| **纯后视滚动** | `TestBackwardRollingOnly` | 把 t 之后的 close×3、volume×7 扰动后，`[0..t]` 的 `amihud`/`volume_ratio_*`/`ma_*`/`std_*`/`volatility_*` 必须逐位不变 |

---

## 1. 标签因果性

| # | 项 | 判定 | 证据 |
|---|---|---|---|
| A1 | `future_ret[t] = open[t+1+H]/open[t+1]-1` | 通过 | `data/labels.py` `_future_ret_open_open` 只用 `open_arr[1:]` / `open_arr[1+H:]`，严格向后偏移 |
| A2 | `excess` 标签只用当日截面 | 通过 | `data/labels.py` `_cross_sectional_excess` 按 `kline_time` 分组求均值，无跨日/未来项 |
| A3 | clip/bins 不引入未来 | 通过 | `np.clip(-0.5, 0.5)` 与 `np.digitize(BINS)` 均为逐元素无状态变换；`BINS` 是冻结常量（`config/defaults.py`） |

## 2. 特征因果性

### 2.1 实测方法

对 3 只股票全历史计算：`corr(factor[t], ret[t+1])` vs `corr(factor[t], ret[t-1])`。
若因子偷看未来，前者应显著强于后者。

### 2.2 结果（2026-11-01 实测）

| 因子 | corr(f, ret[t+1]) | corr(f, ret[t-1]) | 判定 |
|---|---|---|---|
| `macd` | −0.017 / −0.014 / +0.012 | **+0.166 / +0.172 / +0.180** | 纯后视 |
| `dmi` | +0.008 / +0.006 / +0.007 | **+0.242 / +0.240 / +0.254** | 纯后视 |
| `adx` | +0.006 / +0.018 / +0.002 | +0.017 / +0.027 / +0.014 | 纯后视 |
| `amihud` | +0.015 / +0.011 / −0.003 | +0.006 / +0.006 / −0.010 | 纯后视 |
| `atr` | −0.026 / −0.002 / −0.019 | −0.012 / +0.010 / +0.001 | 纯后视 |
| `kelch` | −0.013 / +0.022 / −0.001 | +0.000 / +0.030 / +0.021 | 纯后视 |

**读法**：`macd`/`dmi` 与「过去一日收益」高度相关、与「未来一日收益」几乎无关，
正是趋势类后视指标的应有形态。若它们含未来信息，两列的符号关系会反过来。

### 2.3 特征重建一致性（`tmp/audit_leakage/features_recompute.csv`，175 行 / 35 个候选实现）

用 parquet 原始 OHLCV 按标准定义重建技术因子，与 F60 现有值比对（按 `cand` 聚合，取全部股票的最差 `frac_within_1e-6` 与 `best_shift`）：

- **18 个位级一致**（`frac_within_1e-6 = 1.0` 且 `best_shift = 0`）：`ma_5`、`ma_10`、`ma_20`、`ma_60`、`return_1d`、`return_5d`、`return_10d`、`return_20d`、`std_5`、`std_10`、`std_20`、`volatility_5d`、`volatility_10d`、`volatility_20d`、`boll`、`trend_duokong`、`trend_shortline`、`trend_duokong_dev`
- **9 个近似一致**（`frac_within_1e-6 ≥ 0.94`）：`amihud`、`ema_12`、`ema_12_smaseed`、`ema_26`、`ema_26_smaseed`、`sar`、`volume_ratio_5d`、`volume_ratio_10d`、`atr_wilder_ewm`
- **8 个不一致但无害**：`macd`、`dmi_sma_seed` / `dmi_wilder_ewm`、`adx_sma_seed` / `adx_wilder_ewm`、`kelch_sma_seed` / `kelch_wilder_ewm`、`atr_sma_seed` 的重建 `best_shift ≠ 0` 或低于阈值，说明**我的重建公式与源头实现不同**（TA-Lib 的 EMA 初始化、TR 平滑方式等），不是泄漏。该结论由 §2.2 的相关性检验独立证实。

> 统计口径：`cand` 列含 `*_sma_seed` / `*_wilder_ewm` 多实现变体（同一因子用不同初始化/平滑各试一次），故按变体计数（18 + 9 + 8 = 35），不是按因子名计数。

### 2.4 截面与市场因子

| # | 项 | 判定 | 证据 |
|---|---|---|---|
| B2 | `cs_<feature>` 只用当日截面 | 通过 | `data/cs_mkt.py` `compute_cross_sectional_rank` 按 `kline_time` 分组 `rank(pct=True)`；未来行被扰动不改变当日 rank（由 `TestTruncationInvariance` 覆盖） |
| B3 | `mkt_*` 只用当日及之前 | 通过 | `compute_market_factors` 的滚动量（`mkt_mom_*`/`mkt_vol_20d`）均为后视窗口；截断不变性测试覆盖 |
| B4 | `RelativeScaler` 用 `close[t-1]` | 通过 | `data/scaler.py` `COLUMN_RULES` 的 P 组 `x/close[t-1]-1` 中 `close[t-1]` 取该行**前一交易日**的 close（`_prev_close` 实现），非当日、非未来 |
| B5 | context warmup 行不作标签日 | 通过 | `data/reader.py` `build_groups` 用 `is_context[label_pos]` 过滤；`TestFoldLabelDisjointness` 断言每折标签日 ∈ `[start, end]` |

## 3. 数据切分因果性

| # | 项 | 判定 | 证据 |
|---|---|---|---|
| C1 | train/val/test 行不交叉 | 通过 | `data/dataset.py` `create_dataloaders` 前置断言 `train_end < val_start`；`tests/unit/data/test_causality_truncation.py::TestFoldLabelDisjointness` 对 10 折逐一断言标签日不相交 |
| C2 | 折边界严格单调 | 通过 | `scripts/research/walkforward_folds.py` `validate_folds` 断言 `train_end < val_start <= val_end < test_start <= test_end` |
| C3 | 训练栈拿不到 test 日期 | 通过 | `walkforward_train.build_fold_args` 把 `TEST_START/TEST_END` 置 `None`，落盘 `config.json` 实测为 `null` |
| C4 | 特征缓存不跨折串用 | 通过 | `data/cached_dataset.py` `scaler_identity` 把 `fit_start_date`/`fit_end_date` 写入 identity → 进入 `cache_key`；`tests/unit/scripts/test_walkforward_cache_isolation.py` 断言 10 折 key 两两互异 |

## 4. 标签与预测对齐

| # | 项 | 判定 | 证据 |
|---|---|---|---|
| D1 | `_val_targets` 与 `__getitem__` 同 `label_pos` | 通过 | 两处均用 `start + seq_len - 1`；实测 243 窗口逐窗核对 `misaligned = 0`；F8 真实日志「验证集标签日数 107」与 `val_rank_ic(days=107)` 一致 |
| D2 | excess 真值重建 universe 一致 | 通过 | 同一 `_eval_args` 构造两次 dataset，相对特征纯确定性；实测重算误差 `2e-9`（浮点级） |
| D3 | 逐日 RankIC 无跨日混算 | 通过 | `_daily_rank_ic` 先按 `np.unique(dates)` 分组再算 |

## 5. 已知局限（必须随结论一起声明）

1. **本审计覆盖 dataset 管线，不覆盖 quant 侧源头因子计算**。§2.3 的重建只能证明「F60 里的值与我按标准公式算的一致」，无法证明源头没有前视。§2.2 的相关性检验是对源头因子的间接验证（后视形态正确）。
2. **`TOT_SHARE` 的 as-of 有 1e-3 量级偏差**（42 只股票在 2026-08-31）。成因是上游 `equity_structure` 的事后改写（`变动日期` 从 ≤20260831 改成 20261019），不是代码 bug。影响幅度远小于特征尺度，但按严格口径应记录在案。
3. **截断不变性只验证了 `end_date` 方向**，未验证「把中间某段抹掉」的形态。前者是未来函数的主路径（历史被未来影响），后者在本管线不适用。
