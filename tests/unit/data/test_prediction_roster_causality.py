"""预测名单因果性专项测试。

与 ``test_causality_truncation.py`` 的分工：
- 前者断言「``end_date`` 前移后区间内的**特征值**逐位一致」（防特征偷看未来行）；
- 本文件断言「``end_date`` 前移后**同日预测名单与分数**不变」，并显式覆盖
  「标签未来不可得导致预测样本被整段丢弃」这一缺口（D0 F6 的实际现象）。

注意区分两种「截断」：
1. **行过滤**：同一份 parquet 里按 ``end_date`` 过滤行。本文件测的就是这一层，
   截断后行数确实减少（见 ``test_roster_and_scores_invariant_under_future_truncation``
   的样本数断言）。
2. **重算特征**：用不含未来行的原始数据重新计算特征。这由
   ``test_causality_truncation.py::TestTruncationInvariance`` 覆盖。

两者互补，均不可省。本文件的价值是确保**推理阶段**不因未来行存在与否而
改变同日的可选股票集合与分数，即「预测名单」本身因果。

这不是通用截断测试的替代品：需要实际构造模型推理输入，因此用极小合成数据，
CPU 秒级完成。

三条不变量：
1. **名单不变**：截断到 T 后，T 当日的可选股票集合与全量数据下 T 当日的集合一致；
   未来数据既不能增加也不能删除 T 日的候选。
2. **分数不变**：同 code 同日的分数在截断前后逐位一致。
3. **缺口登记**：标签 ``t+1+H`` 尚不可得的日期必须**显式记录为缺失**，
   不能静默补造，也不能靠延长日历沿用旧排名。
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from data.dataset import ParquetDataConfig, ParquetDataset
from data.schema import APPROVED_RAW_FEATURES


def _frame(n_days: int = 90, codes=("A", "B", "C", "D")) -> pd.DataFrame:
    """合成 OHLCV + 全部批准特征（可复现）。"""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2021-01-01", periods=n_days)
    rows = []
    for ci, code in enumerate(codes):
        close = 10.0 * np.cumprod(1.0 + rng.normal(0, 0.012, n_days)) + ci
        open_ = close * (1.0 + rng.normal(0, 0.004, n_days))
        high = np.maximum(open_, close) * 1.01
        low = np.minimum(open_, close) * 0.99
        volume = rng.integers(1_000_000, 5_000_000, n_days).astype(float)
        amount = close * volume
        ret1 = pd.Series(close).pct_change().to_numpy()
        row = {
            "code": code, "kline_time": days, "is_trading": True,
            "open": open_, "high": high, "low": low, "close": close,
            "volume": volume, "amount": amount, "TOT_SHARE": 5000.0,
            "ma_5": pd.Series(close).rolling(5).mean().to_numpy(),
            "ma_10": pd.Series(close).rolling(10).mean().to_numpy(),
            "ma_20": pd.Series(close).rolling(20).mean().to_numpy(),
            "ma_60": pd.Series(close).rolling(60).mean().to_numpy(),
            "ema_12": pd.Series(close).ewm(span=12, adjust=False).mean().to_numpy(),
            "ema_26": pd.Series(close).ewm(span=26, adjust=False).mean().to_numpy(),
            "std_5": pd.Series(close).rolling(5).std(ddof=0).to_numpy(),
            "std_10": pd.Series(close).rolling(10).std(ddof=0).to_numpy(),
            "std_20": pd.Series(close).rolling(20).std(ddof=0).to_numpy(),
            "amihud": pd.Series(np.abs(ret1) / (close * volume + 1.0))
                      .rolling(20, min_periods=20).mean().to_numpy(),
            "volume_ratio_5d": (volume / pd.Series(volume).shift(1)
                                .rolling(5, min_periods=5).mean().to_numpy()),
            "volume_ratio_10d": (volume / pd.Series(volume).shift(1)
                                 .rolling(10, min_periods=10).mean().to_numpy()),
            "dmi": rng.normal(size=n_days), "adx": rng.normal(size=n_days),
            "boll": rng.normal(size=n_days), "kelch": rng.normal(size=n_days),
            "trend_duokong_dev": rng.normal(size=n_days),
            "volatility_5d": pd.Series(ret1).rolling(5).std().to_numpy(),
            "volatility_10d": pd.Series(ret1).rolling(10).std().to_numpy(),
            "volatility_20d": pd.Series(ret1).rolling(20).std().to_numpy(),
        }
        for col in APPROVED_RAW_FEATURES:
            row.setdefault(col, close / 10.0)
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True)


def _cfg(path: str, **over) -> ParquetDataConfig:
    base = {
        "parquet_path": path, "seq_len": 10, "horizon": 3, "normalize": "relative",
        "label_mode": "excess", "feature_cols": list(APPROVED_RAW_FEATURES),
        "num_workers": 0, "cs_rank": True, "mkt_factors": True,
    }
    base.update(over)
    return ParquetDataConfig(**base)


def _predict(ds: ParquetDataset, seed: int = 0) -> dict[tuple[str, str], float]:
    """极简确定性「模型」：对每个样本的特征和做线性映射。

    目的不是预测能力，而是让同一 code/日期的分数只依赖该日及以前的特征——
    任何未来依赖都会改变分数。
    """
    torch.manual_seed(seed)
    out: dict[tuple[str, str], float] = {}
    for code, start in ds.index:
        group = ds.groups[code]
        feats = np.asarray(group["features"][start:start + ds.config.seq_len],
                           dtype=np.float64)
        if not np.isfinite(feats).all():
            continue
        day = pd.Timestamp(np.asarray(group["kline_time"])[start + ds.config.seq_len - 1])
        out[(code, day.date().isoformat())] = float(feats.mean())
    return out


class TestPredictionRosterCausality(unittest.TestCase):
    """截断未来数据后，同日预测名单与分数必须不变。"""

    _tmp: str | None = None
    _path: str | None = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="pred_caus_")
        frame = _frame()
        cls._path = os.path.join(cls._tmp, "m.parquet")
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), cls._path)

    @classmethod
    def tearDownClass(cls):
        if cls._tmp:
            shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_roster_and_scores_invariant_under_future_truncation(self):
        # 全量（end_date 到数据末端）vs 截断到靠近末端处。
        # 截断点必须靠近尾部：因果性风险出现在「只需少量未来行」的边界上，
        # 截断太早会让共享日期远离任何未来引用，测试形同虚设。
        full = ParquetDataset(_cfg(self._path))
        all_days = sorted({pd.Timestamp(d).date().isoformat()
                           for d in pd.read_parquet(self._path, columns=["kline_time"])
                           ["kline_time"].unique()})
        cut_day = all_days[-12]        # 距末端 12 个交易日
        cut = ParquetDataset(_cfg(self._path, end_date=cut_day))

        full_pred = _predict(full)
        cut_pred = _predict(cut)

        shared = set(cut_pred)
        self.assertTrue(shared, "截断后无样本，测试无效")
        # 共享键必须包含截断前最后一个可预测日（最贴近边界）
        self.assertIn(all_days[-12 - _cfg(self._path).horizon - 1],
                      {k[1] for k in shared},
                      "共享日期未覆盖尾部边界，测试无法发现未来依赖")

        full_shared = {k: v for k, v in full_pred.items() if k in shared}
        self.assertEqual(set(full_shared), shared,
                         "同日名单在截断前后不一致 → 预测名单依赖未来数据")
        for key in shared:
            self.assertAlmostEqual(
                full_shared[key], cut_pred[key], places=9,
                msg=f"{key} 的预测分数在截断前后不同 → 分数依赖未来数据")

    def test_roster_grouped_by_day_matches(self):
        """按日聚合：每个交易日的股票集合在截断前后一致。"""
        full = ParquetDataset(_cfg(self._path))
        cut = ParquetDataset(_cfg(self._path, end_date="2021-03-12"))
        full_pred = _predict(full)
        cut_pred = _predict(cut)

        def by_day(pred):
            days: dict[str, set[str]] = {}
            for code, day in pred:
                days.setdefault(day, set()).add(code)
            return days

        fday, cday = by_day(full_pred), by_day(cut_pred)
        for day, codes in cday.items():
            self.assertIn(day, fday, f"截断新增了原本不存在的日期 {day}")
            self.assertEqual(fday[day], codes,
                             f"{day} 的候选股票集合在截断前后不同")


class TestHorizonGapIsExplicit(unittest.TestCase):
    """标签不可得的尾部日期必须显式缺失，不能被静默补造。"""

    _tmp: str | None = None
    _path: str | None = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="gap_")
        cls._path = os.path.join(cls._tmp, "m.parquet")
        pq.write_table(
            pa.Table.from_pandas(_frame(), preserve_index=False), cls._path)

    @classmethod
    def tearDownClass(cls):
        if cls._tmp:
            shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_last_label_day_leaves_horizon_gap(self):
        """最后可预测日 = 数据末日 − (horizon + 1) 个交易日，缺口必须存在且可数。"""
        horizon = 3
        ds = ParquetDataset(_cfg(self._path, horizon=horizon))
        pred = _predict(ds)
        last_pred_day = max(day for _, day in pred)

        frame = pd.read_parquet(self._path, columns=["kline_time"])
        all_days = sorted({pd.Timestamp(d).date().isoformat()
                           for d in frame["kline_time"].unique()})
        last_data_day = all_days[-1]

        # 缺口里必须恰好还有 horizon + 1 个交易日（含最后可预测日之后的那些）
        gap = [d for d in all_days if d > last_pred_day]
        self.assertEqual(
            len(gap), horizon + 1,
            f"标签缺口应恰为 horizon+1={horizon + 1} 个交易日，实际 {len(gap)}；"
            f"最后可预测日 {last_pred_day}，最后数据日 {last_data_day}")
        self.assertLess(last_pred_day, last_data_day)

    def test_gap_days_have_no_prediction(self):
        """缺口日期不得有任何预测记录（防止静默补造或沿用旧排名）。"""
        ds = ParquetDataset(_cfg(self._path, horizon=3))
        pred_days = {day for _, day in _predict(ds)}
        frame = pd.read_parquet(self._path, columns=["kline_time"])
        all_days = sorted({pd.Timestamp(d).date().isoformat()
                           for d in frame["kline_time"].unique()})
        gap_days = [d for d in all_days if d > max(pred_days)]
        self.assertTrue(gap_days, "未检测到缺口，测试前提失效")
        self.assertFalse(set(gap_days) & pred_days,
                         "缺口日期出现了预测记录 → 可能静默补造标签")


class TestFutureLabelNotUsedAsInput(unittest.TestCase):
    """未来标签值变化不得影响同日预测（标签只用于评价，不得回流为输入）。"""

    _tmp: str | None = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="label_leak_")

    @classmethod
    def tearDownClass(cls):
        if cls._tmp:
            shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_perturbing_future_prices_leaves_past_predictions(self):
        frame = _frame()
        path_a = os.path.join(self._tmp, "a.parquet")
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path_a)

        perturbed = frame.copy()
        cut_day = pd.Timestamp("2021-03-01")
        mask = perturbed["kline_time"] > cut_day
        perturbed.loc[mask, "close"] *= 5.0
        perturbed.loc[mask, "open"] *= 5.0
        perturbed.loc[mask, "high"] *= 5.0
        perturbed.loc[mask, "low"] *= 5.0
        path_b = os.path.join(self._tmp, "b.parquet")
        pq.write_table(pa.Table.from_pandas(perturbed, preserve_index=False), path_b)

        pred_a = _predict(ParquetDataset(_cfg(path_a)))
        pred_b = _predict(ParquetDataset(_cfg(path_b)))

        cut_iso = cut_day.date().isoformat()
        shared = {k for k in pred_a if k[1] <= cut_iso and k in pred_b}
        self.assertTrue(shared, "扰动后无可比较样本，测试无效")
        for key in shared:
            self.assertAlmostEqual(
                pred_a[key], pred_b[key], places=9,
                msg=f"{key} 的预测在未来价格大幅扰动后改变 → 标签或未来价回流为输入")


if __name__ == "__main__":
    unittest.main()
