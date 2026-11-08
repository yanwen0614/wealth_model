"""面值退市风险过滤：纯函数层 + 与 buy_eligible 注入点叠加。

期望值全部手算，不由实现输出反推。

主口径 = ``window_mode="market"``：20 个**市场交易日**（含归属日），
有效观测 <15 → ``unverifiable``，否则 ``n_below >= 15`` → ``at_risk``。
冻结常量见 ``par_value_filter`` 模块 docstring；「连续 15 日」被「计数 15 日」
严格包含，因此不并列实现第二个条件（见 ``TestConsecutiveImpliedByCount``）。
"""
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from backtest.cnn_adapter.par_value_filter import (
    PAR_VALUE_MIN_BELOW,
    PAR_VALUE_MIN_OBSERVATIONS,
    PAR_VALUE_THRESHOLD,
    PAR_VALUE_WINDOW,
    STATUS_AT_RISK,
    STATUS_OK,
    STATUS_UNVERIFIABLE,
    WINDOW_MODE_MARKET,
    WINDOW_MODE_OWN_ROWS,
    build_par_value_status,
    classify_window,
    longest_consecutive_true,
    par_value_buy_lookup,
)

DAY = date(2025, 3, 3)


def _days(n: int, end: date = DAY) -> list[date]:
    return [end - timedelta(days=i) for i in range(n - 1, -1, -1)]


def _calendar(n: int, end: date = DAY) -> list[date]:
    return _days(n, end)


def _frame(code: str, closes, end: date = DAY, dates=None):
    days = _days(len(closes), end) if dates is None else dates
    return pd.DataFrame({
        "date": pd.to_datetime(days),
        "code": code,
        "raw_close": np.asarray(closes, dtype=float),
    })


def _keys(*pairs):
    return pd.DataFrame({
        "date": pd.to_datetime([p[0] for p in pairs]),
        "code": [p[1] for p in pairs],
    })


class TestFrozenConstants(unittest.TestCase):
    def test_thresholds_are_the_preregistered_values(self):
        self.assertEqual(PAR_VALUE_THRESHOLD, 1.0)
        self.assertEqual(PAR_VALUE_WINDOW, 20)
        self.assertEqual(PAR_VALUE_MIN_BELOW, 15)
        self.assertEqual(PAR_VALUE_MIN_OBSERVATIONS, 15)


class TestClassifyWindow(unittest.TestCase):
    def test_15_days_below_is_at_risk(self):
        status, info = classify_window([0.9] * 15 + [1.2] * 5)
        self.assertEqual(status, STATUS_AT_RISK)
        self.assertEqual(info["n_below"], 15)

    def test_14_days_below_is_ok_boundary(self):
        status, info = classify_window([0.9] * 14 + [1.2] * 6)
        self.assertEqual(status, STATUS_OK)
        self.assertEqual(info["n_below"], 14)

    def test_exactly_one_yuan_is_not_below(self):
        status, info = classify_window([1.0] * 20)
        self.assertEqual(status, STATUS_OK)
        self.assertEqual(info["n_below"], 0)

    def test_insufficient_observations_is_unverifiable(self):
        # 14 个有效观测（< 15）→ unverifiable，即使全部 <1 元
        status, info = classify_window([0.9] * 14)
        self.assertEqual(status, STATUS_UNVERIFIABLE)
        self.assertEqual(info["n_observations"], 14)

    def test_14_below_of_15_observations_is_ok(self):
        # 有效 15、其中 14 天 <1 元 → 够观测但未达 15 → ok
        status, info = classify_window([0.9] * 14 + [1.2])
        self.assertEqual(status, STATUS_OK)
        self.assertEqual(info["n_observations"], 15)

    def test_nan_rows_are_not_below(self):
        status, info = classify_window([0.9] * 10 + [np.nan] * 5 + [1.5] * 5)
        self.assertEqual(status, STATUS_OK)
        self.assertEqual(info["n_below"], 10)
        self.assertEqual(info["max_consecutive_below"], 10)

    def test_longest_consecutive_helper(self):
        self.assertEqual(longest_consecutive_true(
            np.array([True, True, False, True, True, True])), 3)
        self.assertEqual(longest_consecutive_true(np.array([False, False])), 0)
        self.assertEqual(longest_consecutive_true(np.array([])), 0)


class TestConsecutiveImpliedByCount(unittest.TestCase):
    """「连续 15 日 <1 元」在 20 日窗口内必然使计数 >=15 → 计数规则已包含它。"""

    def test_consecutive_15_always_triggers_count_rule(self):
        cases = [
            [1.5] * 5 + [0.9] * 15,
            [0.9] * 15 + [1.5] * 5,
            [0.9] * 10 + [1.5] * 3 + [0.9] * 7,
        ]
        for closes in cases:
            status, info = classify_window(closes)
            self.assertGreaterEqual(info["n_below"], PAR_VALUE_MIN_BELOW)
            self.assertEqual(status, STATUS_AT_RISK)

    def test_count_rule_fires_where_consecutive_rule_would_not(self):
        # 计数 16 天 <1 元但最长连续仅 4 天 → 连续规则不触发，计数规则触发。
        closes = ([0.9] * 4 + [1.5]) * 4
        status, info = classify_window(closes)
        self.assertEqual(info["max_consecutive_below"], 4)
        self.assertEqual(info["n_below"], 16)
        self.assertEqual(status, STATUS_AT_RISK)


class TestMarketWindowMode(unittest.TestCase):
    def test_market_window_requires_calendar(self):
        frame = _frame("000001.SZ", [1.5] * 20)
        with self.assertRaises(ValueError):
            build_par_value_status(frame, _keys((DAY, "000001.SZ")),
                                   window_mode=WINDOW_MODE_MARKET)

    def test_suspended_stock_is_unverifiable_under_market_window(self):
        # 该股只有 5 个交易日有 K 线，但市场日历 20 天 → 有效 5 < 15 → unverifiable
        cal = _calendar(20)
        quoted = cal[-5:]
        frame = _frame("000001.SZ", [0.5] * 5, dates=quoted)
        out = build_par_value_status(
            frame, _keys((DAY, "000001.SZ")),
            window_mode=WINDOW_MODE_MARKET, calendar=cal,
            unverifiable_policy="allow")
        row = out.iloc[0]
        self.assertEqual(row["par_value_status"], STATUS_UNVERIFIABLE)
        self.assertEqual(int(row["n_observations"]), 5)
        self.assertTrue(bool(row["par_value_buyable"]))

    def test_same_stock_verifiable_under_own_rows(self):
        # 同一只 5 行行情的股票，own_rows 用自身最近 20 行 → 只有 5 行 <15 → 仍
        # unverifiable，但若给足 20 行则不同口径会分歧（见下一用例）。
        cal = _calendar(20)
        quoted = cal[-5:]
        frame = _frame("000001.SZ", [0.5] * 5, dates=quoted)
        out = build_par_value_status(
            frame, _keys((DAY, "000001.SZ")), window_mode=WINDOW_MODE_OWN_ROWS)
        self.assertEqual(out.iloc[0]["par_value_status"], STATUS_UNVERIFIABLE)

    def test_market_vs_own_rows_disagree_on_long_suspension(self):
        # 构造：该股 20 个自身交易日中 15 天 <1 元（own_rows → at_risk），
        # 但其中大量发生在市场日历更早位置、市场 20 日窗口只看到 5 个有效行
        # （market → unverifiable）。用于说明口径差异是实质性的。
        cal_days = _calendar(60)
        stock_days = cal_days[:20]
        closes = [0.8] * 15 + [1.5] * 5
        frame = _frame("000001.SZ", closes, dates=stock_days)
        own = build_par_value_status(
            frame, _keys((DAY, "000001.SZ")), window_mode=WINDOW_MODE_OWN_ROWS)
        market = build_par_value_status(
            frame, _keys((DAY, "000001.SZ")), window_mode=WINDOW_MODE_MARKET,
            calendar=cal_days)
        self.assertEqual(own.iloc[0]["par_value_status"], STATUS_AT_RISK)
        self.assertEqual(market.iloc[0]["par_value_status"], STATUS_UNVERIFIABLE)

    def test_missing_day_inside_window_counts_as_nan(self):
        # 市场窗口 20 天，该股有 16 天数据、缺 4 天；16>=15 可判定，
        # 其中 15 天 <1 元 → at_risk
        cal = _calendar(20)
        quoted = [d for i, d in enumerate(cal) if i % 5 != 0]
        self.assertEqual(len(quoted), 16)
        closes = [0.8] * 15 + [1.5]
        frame = _frame("000001.SZ", closes, dates=quoted)
        out = build_par_value_status(
            frame, _keys((DAY, "000001.SZ")), window_mode=WINDOW_MODE_MARKET,
            calendar=cal)
        row = out.iloc[0]
        self.assertEqual(int(row["n_observations"]), 16)
        self.assertEqual(int(row["n_below_20"]), 15)
        self.assertEqual(row["par_value_status"], STATUS_AT_RISK)

    def test_window_anchors_on_key_date_not_latest_row(self):
        # 关键 PIT 检查：key 在 DAY，而 frame 还有 10 天更晚的数据；窗口必须锚定
        # 在 DAY 的市场 20 日窗口，不能被更晚数据挤掉。
        cal = _calendar(40, end=DAY + timedelta(days=10))
        closes = [0.8] * 40
        frame = _frame("000001.SZ", closes, end=DAY + timedelta(days=10),
                       dates=cal)
        out = build_par_value_status(
            frame, _keys((DAY, "000001.SZ")), window_mode=WINDOW_MODE_MARKET,
            calendar=cal)
        row = out.iloc[0]
        self.assertEqual(int(row["n_observations"]), 20)
        self.assertEqual(row["par_value_status"], STATUS_AT_RISK)


class TestUnverifiablePolicies(unittest.TestCase):
    def test_allow_policy_buys_and_marks(self):
        frame = _frame("000001.SZ", [0.8] * 3)
        out = build_par_value_status(frame, _keys((DAY, "000001.SZ")),
                                    window_mode=WINDOW_MODE_OWN_ROWS,
                                    unverifiable_policy="allow")
        row = out.iloc[0]
        self.assertEqual(row["par_value_status"], STATUS_UNVERIFIABLE)
        self.assertTrue(bool(row["par_value_buyable"]))

    def test_deny_policy_blocks(self):
        frame = _frame("000001.SZ", [0.8] * 3)
        out = build_par_value_status(frame, _keys((DAY, "000001.SZ")),
                                    window_mode=WINDOW_MODE_OWN_ROWS,
                                    unverifiable_policy="deny")
        row = out.iloc[0]
        self.assertEqual(row["par_value_status"], STATUS_UNVERIFIABLE)
        self.assertFalse(bool(row["par_value_buyable"]))

    def test_absent_code_is_unverifiable(self):
        frame = _frame("999999.SZ", [1.5] * 20)
        out = build_par_value_status(frame, _keys((DAY, "000001.SZ")),
                                    window_mode=WINDOW_MODE_OWN_ROWS)
        self.assertEqual(out.iloc[0]["par_value_status"], STATUS_UNVERIFIABLE)
        self.assertEqual(int(out.iloc[0]["n_observations"]), 0)

    def test_invalid_policy_raises(self):
        frame = _frame("000001.SZ", [1.5] * 20)
        with self.assertRaises(ValueError):
            build_par_value_status(frame, _keys((DAY, "000001.SZ")),
                                   window_mode=WINDOW_MODE_OWN_ROWS,
                                   unverifiable_policy="maybe")

    def test_invalid_window_mode_raises(self):
        frame = _frame("000001.SZ", [1.5] * 20)
        with self.assertRaises(ValueError):
            build_par_value_status(frame, _keys((DAY, "000001.SZ")),
                                   window_mode="weekly")


class TestNoLookahead(unittest.TestCase):
    def test_future_recovery_does_not_rescue(self):
        # 归属日前 16 天 <1 元，之后 10 天涨回 1.5 元 → 仍 at_risk
        past = [0.9] * 16 + [1.5] * 4
        future = [1.5] * 10
        all_days = _days(len(past) + len(future), DAY + timedelta(days=10))
        frame = pd.DataFrame({
            "date": pd.to_datetime(all_days), "code": "000001.SZ",
            "raw_close": np.array(past + future, dtype=float)})
        out = build_par_value_status(frame, _keys((DAY, "000001.SZ")),
                                    window_mode=WINDOW_MODE_OWN_ROWS)
        self.assertEqual(out.iloc[0]["par_value_status"], STATUS_AT_RISK)
        self.assertEqual(int(out.iloc[0]["n_below_20"]), 16)

    def test_future_crash_does_not_block(self):
        past = [1.5] * 20
        future = [0.5] * 10
        all_days = _days(len(past) + len(future), DAY + timedelta(days=10))
        frame = pd.DataFrame({
            "date": pd.to_datetime(all_days), "code": "000001.SZ",
            "raw_close": np.array(past + future, dtype=float)})
        out = build_par_value_status(frame, _keys((DAY, "000001.SZ")),
                                    window_mode=WINDOW_MODE_OWN_ROWS)
        self.assertEqual(out.iloc[0]["par_value_status"], STATUS_OK)
        self.assertEqual(int(out.iloc[0]["n_below_20"]), 0)


class TestPerCodeIndependence(unittest.TestCase):
    def test_windows_do_not_leak_across_codes(self):
        f1 = _frame("000001.SZ", [1.5] * 20)
        f2 = _frame("000002.SZ", [0.9] * 18 + [1.5] * 2)
        frame = pd.concat([f1, f2], ignore_index=True)
        out = build_par_value_status(
            frame, _keys((DAY, "000001.SZ"), (DAY, "000002.SZ")),
            window_mode=WINDOW_MODE_OWN_ROWS)
        by_code = out.set_index("code")
        self.assertTrue(bool(by_code.loc["000001.SZ", "par_value_buyable"]))
        self.assertFalse(bool(by_code.loc["000002.SZ", "par_value_buyable"]))


class TestParValueLookup(unittest.TestCase):
    def test_lookup_contains_only_buyable_codes(self):
        f1 = _frame("000001.SZ", [1.5] * 20)
        f2 = _frame("000002.SZ", [0.9] * 18 + [1.5] * 2)
        frame = pd.concat([f1, f2], ignore_index=True)
        status = build_par_value_status(
            frame, _keys((DAY, "000001.SZ"), (DAY, "000002.SZ")),
            window_mode=WINDOW_MODE_OWN_ROWS)
        lookup = par_value_buy_lookup(status)
        self.assertEqual(lookup[DAY], frozenset({"000001.SZ"}))

    def test_lookup_stacks_with_ud_column(self):
        f1 = _frame("000001.SZ", [1.5] * 20)
        f2 = _frame("000002.SZ", [1.5] * 20)
        frame = pd.concat([f1, f2], ignore_index=True)
        keys = _keys((DAY, "000001.SZ"), (DAY, "000002.SZ"))
        keys["in_ud"] = [False, True]
        status = build_par_value_status(frame, keys,
                                        window_mode=WINDOW_MODE_OWN_ROWS)
        self.assertEqual(par_value_buy_lookup(status, eligible_col="in_ud")[DAY],
                         frozenset({"000002.SZ"}))

    def test_lookup_intersection_can_be_empty(self):
        f1 = _frame("000001.SZ", [1.5] * 20)
        f2 = _frame("000002.SZ", [0.9] * 20)
        frame = pd.concat([f1, f2], ignore_index=True)
        keys = _keys((DAY, "000001.SZ"), (DAY, "000002.SZ"))
        keys["in_ud"] = [False, True]
        status = build_par_value_status(frame, keys,
                                        window_mode=WINDOW_MODE_OWN_ROWS)
        self.assertEqual(par_value_buy_lookup(status, eligible_col="in_ud")
                         .get(DAY, frozenset()), frozenset())


class TestStrategyInjection(unittest.TestCase):
    """与 CnnTargetOrderStrategy 的 buy_eligible_lookup 叠加。"""

    CODES = ["000001", "000002", "000003", "000004"]
    SCORES = [0.01, 0.05, 0.03, 0.04]  # 排名：000002, 000004, 000003, 000001

    def _strategy(self, **kwargs):
        import tempfile

        from backtest.cnn_adapter.cache import load_prediction_cache, save_prediction_cache
        from backtest.cnn_adapter.predictions import CnnPredictionAdapter
        from backtest.cnn_adapter.target_strategy import CnnTargetOrderStrategy

        tmp = tempfile.mkdtemp(prefix="par_value_")
        path = f"{tmp}/preds.npz"
        save_prediction_cache(
            path,
            np.asarray(self.SCORES, dtype=np.float64),
            np.linspace(0.01, 0.02, len(self.CODES)),
            np.array([DAY.isoformat()] * len(self.CODES), dtype="datetime64[D]"),
            np.asarray(self.CODES),
        )
        cache = load_prediction_cache(path)
        adapter = CnnPredictionAdapter(
            cache, model_name="cnn_transformer",
            checkpoint="logs/run_demo/best_model.pth",
            bins_version="BINS52_v1", eval_script_version="eval_bins_mapping@v1")
        return CnnTargetOrderStrategy(adapter, **kwargs)

    def _orders(self, strategy, account=None):
        return strategy.orders_for(
            trading_date=DAY, signal_time=strategy.signal_time_for(DAY),
            account=account or _Account(), market=_Market())

    def test_par_value_lookup_filters_new_buy(self):
        # 买入带 = {000002, 000004}（target_size=2）；只放行 000004
        strategy = self._strategy(
            target_size=2, sell_buffer=500,
            buy_eligible_lookup={DAY: frozenset({"000004"})})
        buys = [(o.instrument_id, o.cash_amount) for o in self._orders(strategy)
                if o.side.value == "buy"]
        self.assertEqual([code for code, _ in buys], ["000004"])
        self.assertEqual(strategy.counters.skipped_universe_count, 1)

    def test_held_code_is_not_forced_sold(self):
        strategy = self._strategy(
            target_size=2, sell_buffer=500,
            buy_eligible_lookup={DAY: frozenset({"000004"})})
        account = _Account(positions={"000001": _Position(100)})
        sells = [o.instrument_id for o in self._orders(strategy, account)
                 if o.side.value == "sell"]
        self.assertEqual(sells, [])

    def test_lookup_none_keeps_default_behavior(self):
        base = self._strategy(target_size=2, sell_buffer=500)
        explicit = self._strategy(target_size=2, sell_buffer=500,
                                  buy_eligible_lookup=None)
        self.assertEqual(
            [(o.instrument_id, o.cash_amount) for o in self._orders(base)
             if o.side.value == "buy"],
            [(o.instrument_id, o.cash_amount) for o in self._orders(explicit)
             if o.side.value == "buy"])


class _Position:
    def __init__(self, shares, price=10.0):
        self._shares = shares
        self._price = price

    @property
    def shares(self):
        return self._shares

    @property
    def cost(self):
        return 10.0

    @property
    def price(self):
        return self._price

    @property
    def market_value(self):
        return self._shares * self._price


class _Account:
    def __init__(self, cash=1_000_000.0, positions=None):
        self._cash = cash
        self._positions = positions or {}

    @property
    def cash(self):
        return self._cash

    @property
    def available_cash(self):
        return self._cash

    @property
    def positions(self):
        return self._positions

    @property
    def locked(self):
        return {}

    @property
    def nav(self):
        return self._cash + sum(p.market_value for p in self._positions.values())


class _Market:
    def get_bars(self, instrument_ids, start, end, interval="1d"):
        ids = [instrument_ids] if isinstance(instrument_ids, str) else list(instrument_ids)
        return {code: [] for code in ids}


if __name__ == "__main__":
    unittest.main()
