"""预测名单因果性专项测试。

与 ``test_causality_truncation.py`` 的分工：

| 层次 | 覆盖者 |
|---|---|
| reader 内变换的前缀一致性 | ``test_causality_truncation.py::TestTruncationInvariance`` |
| 预计算源因子的真实 PIT | quant 源层审计 + 重算探针（**不在此文件**） |
| **推理名单不依赖未来标签存在** | 本文件 |
| 真实 checkpoint 推理与折间切换 | 待补（本文件只用合成占位模型） |

**本文件的核心不是「截断后还存在的键是否一致」**——那样会让消失的样本逃过检查。
而是**先固定决策日 T**，再断言：T 日所有具备历史窗口的股票都必须得到预测，
无论 T 之后是否存在数据。

## 历史缺陷与修复

修复前 ``ParquetDataset`` 把特征窗口与标签生成耦合，导致「某股票在决策日 T 之后无行」
时它在 T 的预测整段消失（与 D0 F6 的 11 日窗口缺口是同一机制）：

```
max_s = n - seq_len - horizon        # 旧：要求 T+H 存在
valid_starts = [... if not np.isnan(future_ret[label_pos])]
```

现由 ``ParquetDataConfig.require_labels`` 区分两种语义：

| 值 | 语义 | 使用方 |
|---|---|---|
| `True`（默认） | 要求标签可用，样本集合与旧行为逐位一致 | 训练 / 验证 / 带标签评价 |
| `False` | 只要求历史窗口完整，覆盖到数据末日 | 推理入口 |

``TestRequireLabelsSwitch`` 断言两种行为都成立；``TestDecisionDayRoster``
断言推理路径的名单因果。

## 标签定义

标签是未来 **open-to-open** 收益：``future_ret[t] = open[t+1+H] / open[t+1] - 1``，
不是「未来收盘价」。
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

from data.dataset import ParquetDataConfig, ParquetDataset
from data.schema import APPROVED_RAW_FEATURES

HORIZON = 3
SEQ_LEN = 10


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
        "parquet_path": path, "seq_len": SEQ_LEN, "horizon": HORIZON,
        "normalize": "relative", "label_mode": "excess",
        "feature_cols": list(APPROVED_RAW_FEATURES),
        "num_workers": 0, "cs_rank": True, "mkt_factors": True,
    }
    base.update(over)
    return ParquetDataConfig(**base)


def _inference_cfg(path: str, **over) -> ParquetDataConfig:
    """推理配置：evaluation role + require_labels=False（不能用 training role）。"""
    base = {"role": "evaluation", "require_labels": False}
    base.update(over)
    return _cfg(path, **base)


def _predict(ds: ParquetDataset) -> dict[tuple[str, str], float]:
    """占位确定性模型：样本特征的均值。

    只依赖该样本窗口内特征；任何未来依赖都会改变分数。不用于评价预测能力。
    """
    out: dict[tuple[str, str], float] = {}
    for code, start in ds.index:
        group = ds.groups[code]
        feats = np.asarray(group["features"][start:start + SEQ_LEN], dtype=np.float64)
        if not np.isfinite(feats).all():
            continue
        day = pd.Timestamp(np.asarray(group["kline_time"])[start + SEQ_LEN - 1])
        out[(code, day.date().isoformat())] = float(feats.mean())
    return out


def _eligible_codes(ds: ParquetDataset, day_iso: str) -> set[str]:
    """在决策日 day_iso「具备完整历史窗口」的股票集合（与标签无关）。"""
    target = pd.Timestamp(day_iso)
    eligible: set[str] = set()
    for code, group in ds.groups.items():
        times = pd.to_datetime(np.asarray(group["kline_time"])).normalize()
        positions = [i for i, t in enumerate(times) if t == target]
        if not positions:
            continue
        label_pos = positions[0]
        # 只需历史：窗口 [label_pos-SEQ_LEN+1, label_pos] 完整即可产生信号
        if label_pos - SEQ_LEN + 1 >= 0:
            eligible.add(code)
    return eligible


class TestDecisionDayRoster(unittest.TestCase):
    """固定决策日 T：T 日的名单不得由 T 之后的数据决定。"""

    _tmp: str | None = None
    _frame_data: pd.DataFrame | None = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="roster_")
        cls._frame_data = _frame()

    @classmethod
    def tearDownClass(cls):
        if cls._tmp:
            shutil.rmtree(cls._tmp, ignore_errors=True)

    def _write(self, frame: pd.DataFrame, name: str) -> str:
        path = os.path.join(self._tmp, name)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
        return path

    def _decision_day(self, back: int = 20) -> str:
        days = sorted({pd.Timestamp(d).date().isoformat()
                       for d in self._frame_data["kline_time"].unique()})
        return days[-back]

    def test_eligible_codes_present_on_decision_day(self):
        """T 日具备历史窗口的股票，必须出现在 T 日的预测中（全量路径）。"""
        path = self._write(self._frame_data, "full.parquet")
        ds = ParquetDataset(_cfg(path))
        day = self._decision_day()
        eligible = _eligible_codes(ds, day)
        self.assertTrue(eligible, "测试前提失效：T 日无可预测股票")
        got = {c for c, d in _predict(ds) if d == day}
        self.assertEqual(
            eligible, got,
            f"{day} 名单与「具备历史窗口」集合不符："
            f"缺 {sorted(eligible - got)}，多 {sorted(got - eligible)}")

    def test_roster_scores_invariant_under_future_truncation(self):
        """截断到 T 后，T 日名单与分数必须与全量一致（以 T 为锚，非以截断结果为锚）。

        全量用带标签模式（有完整标签），截断侧用 ``require_labels=False``
        推理模式（只有历史）。两边在 T 的名单与分数必须一致。
        """
        path = self._write(self._frame_data, "full2.parquet")
        day = self._decision_day()
        full = ParquetDataset(_cfg(path))
        cut = ParquetDataset(_inference_cfg(path, end_date=day))

        full_pred = _predict(full)
        cut_pred = _predict(cut)
        full_day = {c for c, d in full_pred if d == day}
        cut_day = {c for c, d in cut_pred if d == day}
        self.assertTrue(full_day, "全量在 T 日无预测，测试前提失效")
        self.assertEqual(full_day, cut_day,
                         f"{day} 名单在截断后改变：缺 {sorted(full_day - cut_day)}")
        for code in full_day:
            self.assertAlmostEqual(
                full_pred[(code, day)], cut_pred[(code, day)], places=9,
                msg=f"{code}@{day} 分数在截断后改变 → 依赖未来数据")

    def test_stock_without_future_rows_still_predictable(self):
        """个股在 T 之后的行被删除时，它在 T 仍必须可预测（推理模式）。"""
        day = self._decision_day()
        cut_day = pd.Timestamp(day)
        truncated = self._frame_data[
            ~((self._frame_data["code"] == "A")
              & (self._frame_data["kline_time"] > cut_day))].copy()
        path = self._write(truncated, "no_future_A.parquet")
        ds = ParquetDataset(_inference_cfg(path))
        got = {c for c, d in _predict(ds) if d == day}
        self.assertIn("A", got,
                      f"A 在 {day} 之后无数据，但它当日的信号不应因此消失")

    def test_inference_covers_beyond_last_label_day(self):
        """推理模式必须覆盖到数据末日，带标签模式只能到末日 − (H+1)。"""
        path = self._write(self._frame_data, "cover.parquet")
        labeled = ParquetDataset(_cfg(path))
        inference = ParquetDataset(_inference_cfg(path))
        all_days = sorted({pd.Timestamp(d).date().isoformat()
                           for d in self._frame_data["kline_time"].unique()})

        last_labeled = max(d for _, d in _predict(labeled))
        last_inference = max(d for _, d in _predict(inference))
        self.assertEqual(last_inference, all_days[-1],
                         "推理模式未覆盖数据末日")
        labeled_gap = [d for d in all_days if d > last_labeled]
        self.assertEqual(len(labeled_gap), HORIZON + 1,
                         f"带标签模式缺口应恰为 H+1={HORIZON + 1}，实际 {len(labeled_gap)}")
        self.assertGreater(last_inference, last_labeled)


class TestRequireLabelsSwitch(unittest.TestCase):
    """`require_labels` 开关的两种行为必须都成立，防止开关变成空转。

    默认 True 保持训练/验证/带标签评价的旧行为（要求未来标签可用）；
    推理入口显式 False 时只要求历史窗口。
    """

    _tmp: str | None = None
    _frame_data: pd.DataFrame | None = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="switch_")
        cls._frame_data = _frame()

    @classmethod
    def tearDownClass(cls):
        if cls._tmp:
            shutil.rmtree(cls._tmp, ignore_errors=True)

    def _truncated_path(self) -> tuple[str, str]:
        days = sorted({pd.Timestamp(d).date().isoformat()
                       for d in self._frame_data["kline_time"].unique()})
        day = days[-20]
        cut_day = pd.Timestamp(day)
        truncated = self._frame_data[
            ~((self._frame_data["code"] == "A")
              & (self._frame_data["kline_time"] > cut_day))].copy()
        path = os.path.join(self._tmp, "no_future_A.parquet")
        pq.write_table(pa.Table.from_pandas(truncated, preserve_index=False), path)
        return path, day

    def test_labeled_path_still_requires_future_labels(self):
        """默认 require_labels=True 时，未来行缺失的股票仍被丢弃（旧行为保持）。"""
        path, day = self._truncated_path()
        ds = ParquetDataset(_cfg(path))
        got = {c for c, d in _predict(ds) if d == day}
        self.assertNotIn(
            "A", got,
            "带标签模式不应产生无标签样本：A 在无未来行时被预测了")

    def test_inference_path_keeps_stock_without_future_labels(self):
        """require_labels=False 时，同一文件里 A 在 T 日仍可预测。"""
        path, day = self._truncated_path()
        ds = ParquetDataset(_inference_cfg(path))
        got = {c for c, d in _predict(ds) if d == day}
        self.assertIn(
            "A", got,
            "推理模式仍丢弃了「未来行缺失」的股票 → require_labels 未生效")

    def test_labeled_sample_set_unchanged(self):
        """默认开关注释：带标签样本集合与开关引入前一致（按日期集合比较）。"""
        path = os.path.join(self._tmp, "plain.parquet")
        pq.write_table(
            pa.Table.from_pandas(self._frame_data, preserve_index=False), path)
        default_ds = ParquetDataset(_cfg(path))
        explicit_ds = ParquetDataset(_cfg(path, require_labels=True))
        self.assertEqual(
            sorted(_predict(default_ds)), sorted(_predict(explicit_ds)),
            "显式 require_labels=True 改变了样本集合 → 旧路径被破坏")

    def test_inference_rejects_sampling_limit(self):
        """完整日历推理拒绝训练采样上限（不能让某些交易日整日缺信号）。"""
        path = os.path.join(self._tmp, "sampling.parquet")
        pq.write_table(
            pa.Table.from_pandas(self._frame_data, preserve_index=False), path)
        with self.assertRaises(ValueError) as ctx:
            ParquetDataset(_inference_cfg(path, max_windows_per_code=5))
        self.assertIn("max_windows_per_code", str(ctx.exception))

    def test_inference_rejects_training_role(self):
        """推理模式不得挂在 training role 上，避免训练入口误消费无标签样本。"""
        path = os.path.join(self._tmp, "training_role.parquet")
        pq.write_table(
            pa.Table.from_pandas(self._frame_data, preserve_index=False), path)
        with self.assertRaises(ValueError) as ctx:
            ParquetDataset(_cfg(path, require_labels=False, role="training"))
        self.assertIn("training", str(ctx.exception))

    def test_label_availability_marks_tail_samples(self):
        """推理模式的尾部样本必须被标记为无标签，评价侧不得计入 IC。"""
        path = os.path.join(self._tmp, "availability.parquet")
        pq.write_table(
            pa.Table.from_pandas(self._frame_data, preserve_index=False), path)
        inference = ParquetDataset(_inference_cfg(path))
        labeled = ParquetDataset(_cfg(path))

        inf_avail = inference.label_availability()
        self.assertEqual(len(inf_avail), len(inference))
        self.assertTrue(inf_avail.any(), "推理样本全部无标签，测试前提可疑")
        self.assertFalse(inf_avail.all(),
                         "推理覆盖到数据末日，尾部样本必然无标签")
        # 带标签路径：每个样本都必须有标签（否则入选条件被破坏）
        self.assertTrue(labeled.label_availability().all())

    def test_label_available_matches_finite_future_ret(self):
        """label_available 必须与 future_ret 有限性逐位一致。"""
        path = os.path.join(self._tmp, "consistency.parquet")
        pq.write_table(
            pa.Table.from_pandas(self._frame_data, preserve_index=False), path)
        ds = ParquetDataset(_inference_cfg(path))
        for i, (code, s) in enumerate(ds.index):
            label_pos = s + ds.config.seq_len - 1
            finite = bool(np.isfinite(ds.groups[code]["future_ret"][label_pos]))
            self.assertEqual(ds.label_available(i), finite, f"idx={i} 不一致")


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
        ds = ParquetDataset(_cfg(self._path))
        pred_days = {day for _, day in _predict(ds)}
        last_pred_day = max(pred_days)

        frame = pd.read_parquet(self._path, columns=["kline_time"])
        all_days = sorted({pd.Timestamp(d).date().isoformat()
                           for d in frame["kline_time"].unique()})

        gap = [d for d in all_days if d > last_pred_day]
        self.assertEqual(
            len(gap), HORIZON + 1,
            f"标签缺口应恰为 horizon+1={HORIZON + 1} 个交易日，实际 {len(gap)}；"
            f"最后可预测日 {last_pred_day}，最后数据日 {all_days[-1]}")
        self.assertLess(last_pred_day, all_days[-1])

    def test_gap_days_have_no_prediction(self):
        """缺口日期不得有任何预测记录（防止静默补造或沿用旧排名）。"""
        ds = ParquetDataset(_cfg(self._path))
        pred_days = {day for _, day in _predict(ds)}
        frame = pd.read_parquet(self._path, columns=["kline_time"])
        all_days = sorted({pd.Timestamp(d).date().isoformat()
                           for d in frame["kline_time"].unique()})
        gap_days = [d for d in all_days if d > max(pred_days)]
        self.assertTrue(gap_days, "未检测到缺口，测试前提失效")
        self.assertFalse(set(gap_days) & pred_days,
                         "缺口日期出现了预测记录 → 可能静默补造标签")


class TestFutureLabelNotUsedAsInput(unittest.TestCase):
    """未来价格大幅扰动不得影响决策日及以前的预测分数。"""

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

        cut_day = pd.Timestamp("2021-03-01")
        perturbed = frame.copy()
        mask = perturbed["kline_time"] > cut_day
        for col in ("close", "open", "high", "low"):
            perturbed.loc[mask, col] *= 5.0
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
                msg=f"{key} 的预测在未来价格大幅扰动后改变 → 未来价回流为输入")


if __name__ == "__main__":
    unittest.main()
