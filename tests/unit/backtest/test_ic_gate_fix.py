"""RollingIcGate 前视缺陷回归测试（缺陷 1）。

核心断言：
1. ``should_trade(t)`` 看不到 t-1 的高 IC（该日 true_ret 需 t+10 才实现）；
2. ``should_trade(t)`` 用到的每个历史日 d 都满足 ``pos(d) + H + 1 <= pos(t)``；
3. 负对照：旧实现（不加实现日约束）会用 t-1 的高 IC，因此本测试非空转；
4. 边界：有效样本 < 3 时返回 True（保持原行为）。
"""
import unittest
from datetime import date, timedelta

import numpy as np
from scipy.stats import spearmanr

from backtest.cnn_adapter.order_strategy import RollingIcGate
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON

HORIZON = PREDICTED_HORIZON
REALIZATION_GAP = HORIZON + 1  # d 之后第 11 个交易日


def _weekdays(count: int, start: date = date(2025, 1, 6)) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _arrays(days: list[date], ic_by_day: list[float], n_codes: int = 40):
    """逐日截面构造 IC 精确等于给定值的 exp/true（线性无并列）。"""
    base = np.linspace(-1.0, 1.0, n_codes)
    codes = [f"{i:06d}" for i in range(n_codes)]
    exp_parts, true_parts, date_parts, code_parts = [], [], [], []
    for day, ic in zip(days, ic_by_day):
        sign = 1.0 if ic >= 0 else -1.0
        exp_parts.append(base.copy())
        true_parts.append(sign * base.copy())
        date_parts.extend([day] * n_codes)
        code_parts.extend(codes)
    return (np.concatenate(exp_parts), np.concatenate(true_parts),
            np.asarray(date_parts), np.asarray(code_parts))


def _old_should_trade(exp, true, dates, codes, trading_date: date, *,
                      window: int, min_ic: float) -> bool:
    """旧实现复刻（前视对照）：past_days 里所有 d < today 的日都参与 IC。"""
    dates_i = np.array([int(str(d).replace("-", "")) if not hasattr(d, "strftime")
                        else int(d.strftime("%Y%m%d")) for d in dates], dtype=np.int64)
    today = int(trading_date.strftime("%Y%m%d"))
    index: dict[int, list[int]] = {}
    for pos, day in enumerate(dates_i):
        index.setdefault(int(day), []).append(pos)
    past = sorted(day for day in index if day < today)[-window:]
    ics = []
    for day in past:
        rows = index[day]
        ev, tv = exp[rows], true[rows]
        ok = np.isfinite(ev) & np.isfinite(tv)
        if int(ok.sum()) < 20:
            continue
        ics.append(float(spearmanr(ev[ok], tv[ok])[0]))
    if len(ics) < 3:
        return True
    return float(np.mean(ics)) >= min_ic


class TestLastDaysInvisible(unittest.TestCase):
    """t-1 的高 IC 在 t 日不可见（其 true_ret 需 t+10 才实现）。"""

    def setUp(self):
        # 40 个交易日；最后 GAP 天（t-GAP+1..t）全为高 IC +0.9，更早全为低 IC -0.9
        self.days = _weekdays(40)
        self.today = self.days[35]
        ic = [-0.9] * 40
        for offset in range(1, REALIZATION_GAP + 1):
            ic[35 - offset] = 0.9
        self.ic = ic
        exp, true, dates, codes = _arrays(self.days, ic)
        self.exp, self.true, self.dates, self.codes = exp, true, dates, codes
        self.gate = RollingIcGate(exp, true, dates, codes, window=3, min_ic=0.02,
                                  horizon=HORIZON, trading_calendar=self.days)

    def test_high_ic_at_t_minus_1_is_not_visible(self):
        """只有已实现日（<= t-11）进入计算；t-1 的高 IC 不影响判定。"""
        self.assertFalse(self.gate.should_trade(self.today))

    def test_eligible_days_all_realized_before_today(self):
        pos = {day: i for i, day in enumerate(self.days)}
        today_pos = pos[self.today]
        eligible = self.gate.eligible_days(self.today)
        self.assertTrue(eligible)
        for day in eligible:
            day_date = date(day // 10000, day // 100 % 100, day % 100)
            day_pos = pos[day_date]
            self.assertLessEqual(
                day_pos + REALIZATION_GAP, today_pos,
                f"{day_date} 的实现日 {self.days[day_pos + REALIZATION_GAP]} 晚于 {self.today}",
            )

    def test_window_picks_last_three_realized_days(self):
        eligible = self.gate.eligible_days(self.today)
        window_days = eligible[-3:]
        expected = self.days[35 - REALIZATION_GAP - 2: 35 - REALIZATION_GAP + 1]
        self.assertEqual([date(d // 10000, d // 100 % 100, d % 100) for d in window_days],
                         expected)

    def test_negative_control_old_implementation_uses_recent_high_ic(self):
        """旧实现会取 t-1/t-2/t-3 的高 IC → True；证明本测试非空转。"""
        self.assertTrue(_old_should_trade(self.exp, self.true, self.dates, self.codes,
                                          self.today, window=3, min_ic=0.02))
        self.assertFalse(self.gate.should_trade(self.today))


class TestRealizedBoundary(unittest.TestCase):
    """实现日恰好等于 today 时可用；晚一天则不可用。"""

    def test_day_realized_exactly_today_is_eligible(self):
        days = _weekdays(40)
        gate = RollingIcGate(*_arrays(days, [0.5] * 40), window=5, min_ic=0.02)
        first = int(days[0].strftime("%Y%m%d"))
        today = days[REALIZATION_GAP]
        self.assertIn(first, gate.eligible_days(today))
        self.assertNotIn(first, gate.eligible_days(days[REALIZATION_GAP - 1]))

    def test_realization_date_matches_calendar_offset(self):
        days = _weekdays(30)
        gate = RollingIcGate(*_arrays(days, [0.5] * 30), horizon=HORIZON,
                             trading_calendar=days)
        for i in range(len(days) - REALIZATION_GAP):
            self.assertEqual(gate.realization_date(days[i]),
                             int(days[i + REALIZATION_GAP].strftime("%Y%m%d")))


class TestWindowSemantics(unittest.TestCase):
    """window 只统计已实现日，而不是最近 N 个自然/缓存日。"""

    def test_window_skips_unrealized_days(self):
        days = _weekdays(40)
        ic = [0.5] * 40
        ic[39] = -0.9
        ic[38] = -0.9
        ic[37] = -0.9
        gate = RollingIcGate(*_arrays(days, ic), window=3, min_ic=0.02)
        # 最后 3 个缓存日（含 3 个未实现的负 IC）不可用 → 仍应交易
        self.assertTrue(gate.should_trade(days[39]))

    def test_recent_unrealized_days_do_not_flip_decision(self):
        days = _weekdays(40)
        ic = [0.5] * 40
        for offset in range(1, REALIZATION_GAP + 1):
            ic[35 - offset] = -0.9
        gate = RollingIcGate(*_arrays(days, ic), window=3, min_ic=0.02)
        self.assertTrue(gate.should_trade(days[35]))


class TestInsufficientSamples(unittest.TestCase):
    """有效 IC 不足 3 个时返回 True（原行为，不因修复而拒绝交易）。"""

    def test_too_few_realized_days(self):
        days = _weekdays(20)
        gate = RollingIcGate(*_arrays(days, [-0.9] * 20), window=10, min_ic=0.02)
        # days[12] 时只有 days[0..1] 已实现（< 3 个有效 IC）
        self.assertTrue(gate.should_trade(days[12]))

    def test_first_day_has_no_history(self):
        days = _weekdays(30)
        gate = RollingIcGate(*_arrays(days, [-0.9] * 30), window=10, min_ic=0.02)
        self.assertTrue(gate.should_trade(days[0]))

    def test_empty_cache_returns_true(self):
        empty = np.array([], dtype=np.float64)
        gate = RollingIcGate(empty, empty, np.array([], dtype="datetime64[D]"),
                             np.array([], dtype="U6"), window=10, min_ic=0.02)
        self.assertTrue(gate.should_trade(date(2025, 3, 3)))


class TestCalendarFallback(unittest.TestCase):
    """未显式提供日历时用 dates_arr 去重升序，并保守处理日历尾部。"""

    def test_default_calendar_from_dates(self):
        days = _weekdays(30)
        gate = RollingIcGate(*_arrays(days, [0.5] * 30), window=3, min_ic=0.02)
        self.assertEqual(gate.realization_date(days[0]),
                         int(days[REALIZATION_GAP].strftime("%Y%m%d")))

    def test_sparse_cache_calendar_delays_realization(self):
        """缓存缺日（dates_arr 为交易日历子集）→ 序号偏移使实现日更晚，安全。"""
        dense = _weekdays(60)
        sparse = dense[::2]
        exp, true, dates, codes = _arrays(sparse, [0.5] * len(sparse))
        gate = RollingIcGate(exp, true, dates, codes, window=3, min_ic=0.02)
        dense_gate = RollingIcGate(*_arrays(dense, [0.5] * len(dense)), window=3, min_ic=0.02)
        self.assertGreater(gate.realization_date(sparse[0]),
                           dense_gate.realization_date(dense[0]))

    def test_calendar_end_yields_none_and_day_not_used(self):
        days = _weekdays(12)  # 不足 GAP 天 ×2
        gate = RollingIcGate(*_arrays(days, [-0.9] * 12), window=10, min_ic=0.02)
        self.assertIsNone(gate.realization_date(days[-1]))
        # 日历不足以确定任何实现日 → 无可用样本 → 默认交易
        self.assertTrue(gate.should_trade(days[-1]))


class TestHorizonPlumbing(unittest.TestCase):
    def test_horizon_zero_uses_next_day(self):
        days = _weekdays(20)
        gate = RollingIcGate(*_arrays(days, [0.5] * 20), horizon=0,
                             trading_calendar=days)
        self.assertEqual(gate.realization_date(days[0]),
                         int(days[1].strftime("%Y%m%d")))

    def test_explicit_calendar_wider_than_dates(self):
        days = _weekdays(40)
        wide = _weekdays(60)
        gate = RollingIcGate(*_arrays(days, [0.5] * 40), horizon=HORIZON,
                             trading_calendar=wide)
        # 更宽日历让最后几天也能确定实现日
        self.assertIsNotNone(gate.realization_date(days[30]))
        self.assertEqual(gate.realization_date(days[30]),
                         int(wide[41].strftime("%Y%m%d")))


class TestRunnerIntegration(unittest.TestCase):
    """``run_cnn_backtest(ic_gate_window=...)`` 必须传 horizon 与交易日历给 gate。"""

    def test_runner_passes_horizon_and_calendar_to_gate(self):
        import shutil
        import tempfile
        from unittest.mock import patch

        import backtest.cnn_adapter.order_strategy as order_mod
        from tests.unit.backtest._adapter_fixtures import (
            build_synthetic_sample,
            run_synthetic_backtest,
            trading_days,
        )

        tmp = tempfile.mkdtemp(prefix="icgate_")
        self.addCleanup(shutil.rmtree, tmp, True)
        days = trading_days(40)
        codes = [f"{i:06d}.SZ" for i in range(25)]
        sample = []
        for day_index, day in enumerate(days):
            for code_index, code in enumerate(codes):
                base = 10.0 + code_index * 0.1
                drift = 0.002 * (code_index - 12)
                sample.append((day, code, 0.05 - 0.02 * code_index / len(codes),
                               base * (1 + drift * day_index),
                               base * (1 + drift * (day_index + 1))))
        cache, parquet = build_synthetic_sample(tmp, sample, "icgate")
        real_cls = order_mod.RollingIcGate
        captured: dict = {}

        def _spy(*args, **kwargs):
            captured.update(kwargs)
            return real_cls(*args, **kwargs)

        with patch.object(order_mod, "RollingIcGate", side_effect=_spy):
            outcome = run_synthetic_backtest(cache, parquet, top_n=5, ic_gate_window=5)

        self.assertEqual(captured.get("horizon"), PREDICTED_HORIZON)
        self.assertEqual(tuple(captured.get("trading_calendar") or ()), tuple(days))
        self.assertGreaterEqual(len(outcome.result.account_snapshots), 1)


if __name__ == "__main__":
    unittest.main()
