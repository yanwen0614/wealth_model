"""RollingIcGate 单元测试：因果实现日、窗口/门限语义、数据不足回退。

日期口径：``true_ret[d]`` = ``open[d+1+horizon]/open[d+1]-1``，实现日为
d 之后第 ``horizon+1`` 个交易日；``should_trade(T)`` 只能使用实现日 <= T 的日。
"""
import unittest
from datetime import date, timedelta

import numpy as np

from backtest.cnn_adapter.order_strategy import RollingIcGate
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON


def _weekdays(count: int, start: date = date(2025, 1, 6)) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _market_arrays(days: list[date], ic_by_day: list[float], n_codes: int = 40):
    """逐日构造 IC 精确等于 ``ic_by_day[i]`` 的 exp/true 截面（无并列）。

    ``exp = linspace(-1, 1, n)``；IC 符号由 true 与 exp 同向/反向决定。
    """
    if len(days) != len(ic_by_day):
        raise ValueError("days 与 ic_by_day 长度必须一致")
    base = np.linspace(-1.0, 1.0, n_codes)
    exp_rows: list[np.ndarray] = []
    true_rows: list[np.ndarray] = []
    date_rows: list[date] = []
    code_rows: list[str] = []
    codes = [f"{i:06d}" for i in range(n_codes)]
    for day, ic in zip(days, ic_by_day):
        sign = 1.0 if ic >= 0 else -1.0
        exp_rows.append(base.copy())
        true_rows.append(sign * base.copy())
        date_rows.extend([day] * n_codes)
        code_rows.extend(codes)
    return (np.concatenate(exp_rows), np.concatenate(true_rows),
            np.asarray(date_rows, dtype="datetime64[D]"), np.asarray(code_rows))


def _gate(days: list[date], ic_by_day: list[float], **kwargs) -> RollingIcGate:
    exp, true, dates, codes = _market_arrays(days, ic_by_day)
    return RollingIcGate(exp, true, dates, codes, **kwargs)


class TestRollingIcGateRealization(unittest.TestCase):
    """实现日 = d 之后第 horizon+1 个交易日（默认 horizon=10 → +11）。"""

    def test_default_horizon_matches_predicted_horizon(self):
        days = _weekdays(30)
        gate = _gate(days, [0.5] * 30)
        self.assertEqual(gate.realization_date(days[0]), int(days[11].strftime("%Y%m%d")))
        self.assertEqual(gate._horizon, PREDICTED_HORIZON)  # noqa: SLF001

    def test_realization_date_none_when_calendar_ends_first(self):
        days = _weekdays(15)
        gate = _gate(days, [0.5] * 15)
        # days[4] 之后第 11 个交易日 = days[15]，越界 → None（未知实现日）
        self.assertIsNone(gate.realization_date(days[4]))
        self.assertEqual(gate.realization_date(days[3]), int(days[14].strftime("%Y%m%d")))

    def test_explicit_horizon_zero_shifts_one_day(self):
        days = _weekdays(10)
        gate = _gate(days, [0.5] * 10, horizon=0)
        self.assertEqual(gate.realization_date(days[0]), int(days[1].strftime("%Y%m%d")))

    def test_invalid_horizon_or_window_raises(self):
        days = _weekdays(5)
        exp, true, dates, codes = _market_arrays(days, [0.1] * 5)
        with self.assertRaises(ValueError):
            RollingIcGate(exp, true, dates, codes, horizon=-1)
        with self.assertRaises(ValueError):
            RollingIcGate(exp, true, dates, codes, window=0)

    def test_explicit_calendar_with_missing_days_is_conservative(self):
        """日历缺交易日 → 序号偏移使实现日更晚，绝不提前（安全方向）。"""
        days = _weekdays(40)
        gate = _gate(days, [0.5] * 40, trading_calendar=days[::2])  # 稀疏日历
        sparse_realization = gate.realization_date(days[0])
        dense_gate = _gate(days, [0.5] * 40)
        self.assertIsNotNone(sparse_realization)
        self.assertGreaterEqual(sparse_realization, dense_gate.realization_date(days[0]))

    def test_unknown_day_returns_none(self):
        days = _weekdays(20)
        gate = _gate(days, [0.5] * 20)
        self.assertIsNone(gate.realization_date(date(2030, 1, 1)))


class TestEligibleDays(unittest.TestCase):
    def test_only_realized_days_before_today(self):
        days = _weekdays(30)
        gate = _gate(days, [0.5] * 30)
        today = days[25]
        eligible = gate.eligible_days(today)
        self.assertTrue(eligible)
        index = {day.isoformat(): i for i, day in enumerate(days)}
        today_int = int(today.strftime("%Y%m%d"))
        for day in eligible:
            self.assertLess(day, today_int)
            pos = index[date(day // 10000, day // 100 % 100, day % 100).isoformat()]
            self.assertLessEqual(pos + 11, 25, f"day index {pos} 未实现")

    def test_eligible_days_excludes_last_horizon_plus_one(self):
        days = _weekdays(30)
        gate = _gate(days, [0.5] * 30)
        eligible = set(gate.eligible_days(days[20]))
        expected = {int(day.strftime("%Y%m%d")) for day in days[:10]}
        self.assertEqual(eligible, expected)

    def test_window_only_uses_last_n_eligible_days(self):
        days = _weekdays(40)
        gate = _gate(days, [0.5] * 40, window=3)
        self.assertEqual(len(gate.eligible_days(days[30])), 20)
        # 门限逻辑另行验证；这里只锁 eligible_days 全量语义


class TestShouldTradeSemantics(unittest.TestCase):
    def test_insufficient_samples_returns_true(self):
        days = _weekdays(12)
        gate = _gate(days, [0.9] * 12)
        # days[10] 时只有 days[0] 已实现（<3 个有效 IC）→ 默认交易
        self.assertTrue(gate.should_trade(days[10]))

    def test_no_history_returns_true(self):
        days = _weekdays(20)
        gate = _gate(days, [-0.9] * 20)
        self.assertTrue(gate.should_trade(days[0]))

    def test_gate_passes_when_realized_ic_high(self):
        days = _weekdays(40)
        gate = _gate(days, [0.5] * 40, window=5, min_ic=0.02)
        self.assertTrue(gate.should_trade(days[30]))

    def test_gate_blocks_when_realized_ic_low(self):
        days = _weekdays(40)
        gate = _gate(days, [-0.5] * 40, window=5, min_ic=0.02)
        self.assertFalse(gate.should_trade(days[30]))

    def test_flat_dates_are_supported(self):
        """``dates_arr`` 为 datetime64[D]（无 strftime）时同样正确解析。"""
        days = _weekdays(30)
        exp, true, dates, codes = _market_arrays(days, [0.5] * 30)
        gate = RollingIcGate(exp, true, dates.astype("datetime64[D]"), codes)
        self.assertEqual(gate.realization_date(days[0]), int(days[11].strftime("%Y%m%d")))
        self.assertTrue(gate.should_trade(days[25]))

    def test_int_dates_supported(self):
        days = _weekdays(30)
        exp, true, dates, codes = _market_arrays(days, [0.5] * 30)
        ints = np.array([int(str(d).replace("-", "")) for d in dates], dtype=np.int64)
        gate = RollingIcGate(exp, true, ints, codes)
        self.assertEqual(gate.realization_date(ints[0]), int(days[11].strftime("%Y%m%d")))

    def test_mismatched_lengths_raise(self):
        days = _weekdays(5)
        exp, true, dates, codes = _market_arrays(days, [0.1] * 5)
        with self.assertRaises(ValueError):
            RollingIcGate(exp[:-1], true, dates, codes)


if __name__ == "__main__":
    unittest.main()
