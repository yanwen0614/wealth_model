"""BoardCapTargetStrategy：板块暴露上限（默认 688）只约束新买入。

覆盖四件事：
1. ``board_cap=None`` / 未传参时与父类 ``CnnTargetOrderStrategy`` **逐单相同**（零漂移）；
2. 上限是**绝对只数**，且同一批买单在下单时就计数（空仓建仓日不会放行 4 只 688）；
3. 已持仓 688 计入上限，超出的候选被跳过并沿买入带继续找非 688；
4. 卖出完全不受影响（已持仓超限不强制卖）。
"""
import os
import shutil
import tempfile
import unittest
from datetime import date

import numpy as np

from backtest.cnn_adapter.cache import load_prediction_cache, save_prediction_cache

DAY = date(2025, 3, 3)


def _make_strategy(testcase, codes, scores, cls=None, **kwargs):
    from backtest.cnn_adapter.predictions import CnnPredictionAdapter
    from backtest.cnn_adapter.target_strategy import CnnTargetOrderStrategy

    exp_ret = np.asarray(scores, dtype=np.float64)
    true_ret = np.linspace(0.01, 0.02, len(codes))
    dates = np.array([DAY.isoformat()] * len(codes), dtype="datetime64[D]")
    path = os.path.join(testcase.tmp, "preds_board_cap.npz")
    save_prediction_cache(path, exp_ret, true_ret, dates, np.asarray(codes))
    adapter = CnnPredictionAdapter(
        load_prediction_cache(path), model_name="cnn_transformer",
        checkpoint="logs/run_demo/best_model.pth", bins_version="BINS52_v1",
        eval_script_version="eval_bins_mapping@v1")
    return (cls or CnnTargetOrderStrategy)(adapter, **kwargs)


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
    def __init__(self, cash=100000.0, positions=None):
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


class _TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="board_cap_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def _orders(strategy, account=None):
    return strategy.orders_for(trading_date=DAY, signal_time=strategy.signal_time_for(DAY),
                               account=account or _Account(), market=_Market())


def _tuple(orders):
    return [(o.instrument_id, o.side.value, o.shares, o.cash_amount) for o in orders]


def _buys(orders):
    return [o.instrument_id for o in orders if o.side.value == "buy"]


def _sells(orders):
    return [o.instrument_id for o in orders if o.side.value == "sell"]


def _star(n, start_score=0.5):
    return [f"688{i:03d}.SH" for i in range(n)]


class TestBoardCapNoneIsZeroDrift(_TempDir):
    def test_default_equals_parent_orders_verbatim(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(5) + ["600001.SH", "600002.SH", "300001.SZ"]
        scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.3]
        parent = _make_strategy(self, codes, scores, target_size=8, sell_buffer=500)
        child = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                               target_size=8, sell_buffer=500)
        self.assertEqual(_tuple(_orders(parent)), _tuple(_orders(child)))

    def test_explicit_none_equals_parent_orders_verbatim(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(4) + ["600001.SH", "600002.SH"]
        scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        parent = _make_strategy(self, codes, scores, target_size=6, sell_buffer=500)
        child = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                               target_size=6, sell_buffer=500, board_cap=None)
        held = {"600001.SH": _Position(100)}
        self.assertEqual(_tuple(_orders(parent, _Account(positions=dict(held)))),
                         _tuple(_orders(child, _Account(positions=dict(held)))))
        self.assertEqual(_tuple(_orders(parent)), _tuple(_orders(child)))
        self.assertEqual(child.skipped_board_cap_count, 0)


class TestBoardCapBuyOrders(_TempDir):
    def test_cap_limits_star_buys_and_backfills_non_star(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(5) + ["600001.SH", "600002.SH"]
        scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
        strategy = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                                  target_size=7, sell_buffer=500, board_cap=3)
        orders = _orders(strategy)
        star_buys = [code for code in _buys(orders) if code.startswith("688")]
        self.assertEqual(star_buys, ["688000.SH", "688001.SH", "688002.SH"])
        self.assertEqual(_buys(orders), ["688000.SH", "688001.SH", "688002.SH",
                                         "600001.SH", "600002.SH"])
        self.assertEqual(strategy.skipped_board_cap_count, 2)

    def test_held_star_positions_count_toward_cap(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(5) + ["600001.SH"]
        scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        strategy = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                                  target_size=6, sell_buffer=500, board_cap=3)
        held = {"688100.SH": _Position(100), "688101.SH": _Position(100)}
        orders = _orders(strategy, _Account(positions=held))
        star_buys = [code for code in _buys(orders) if code.startswith("688")]
        self.assertEqual(star_buys, ["688000.SH"])
        self.assertEqual(strategy.skipped_board_cap_count, 4)

    def test_empty_account_full_star_band_allows_only_cap(self):
        # G6 反例：空仓建仓日、买入带前 10 全是 688 → 只放行 cap 只，不是 10 只。
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(10)
        scores = [0.9 - 0.01 * i for i in range(10)]
        strategy = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                                  target_size=10, sell_buffer=500, board_cap=3)
        orders = _orders(strategy)
        self.assertEqual(_buys(orders), ["688000.SH", "688001.SH", "688002.SH"])
        self.assertEqual(strategy.skipped_board_cap_count, 7)

    def test_cap_ignores_position_count_denominator(self):
        # 绝对只数：只持 1 只非 688 时仍允许 3 只 688（不是按当前持仓的比例）。
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(4) + ["600001.SH"]
        scores = [0.9, 0.8, 0.7, 0.6, 0.5]
        strategy = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                                  target_size=5, sell_buffer=500, board_cap=3)
        orders = _orders(strategy, _Account(positions={"600001.SH": _Position(100)}))
        star_buys = [code for code in _buys(orders) if code.startswith("688")]
        self.assertEqual(len(star_buys), 3)

    def test_held_star_inside_band_is_not_counted_twice(self):
        # 持有 688000 且它仍在买入带内：它不产生新买入，因此不得再吃一个名额。
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(5)
        scores = [0.9, 0.8, 0.7, 0.6, 0.5]
        strategy = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                                  target_size=5, sell_buffer=500, board_cap=3)
        orders = _orders(strategy, _Account(positions={"688000.SH": _Position(100)}))
        star_buys = [code for code in _buys(orders) if code.startswith("688")]
        # 已持 1 只 → 本批最多再买 2 只（380 只上限 3）。
        self.assertEqual(star_buys, ["688001.SH", "688002.SH"])
        self.assertEqual(strategy.skipped_board_cap_count, 2)


class TestBoardCapDoesNotTouchSells(_TempDir):
    def test_over_cap_holding_is_not_force_sold(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(3) + ["600001.SH"]
        scores = [0.9, 0.8, 0.7, 0.6]
        strategy = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                                  target_size=4, sell_buffer=500, board_cap=1)
        held = {"688000.SH": _Position(100), "688001.SH": _Position(100),
                "688002.SH": _Position(100)}
        orders = _orders(strategy, _Account(positions=held))
        self.assertEqual(_sells(orders), [])
        self.assertEqual([code for code in _buys(orders) if code.startswith("688")], [])

    def test_rank_beyond_buffer_still_sells_star_holding(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = _star(2) + ["600001.SH"]
        scores = [0.9, 0.8, 0.1]
        strategy = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                                  target_size=2, sell_buffer=0, board_cap=1)
        orders = _orders(strategy, _Account(positions={"600001.SH": _Position(100)}))
        self.assertEqual(_sells(orders), ["600001.SH"])


class TestBoardCapValidation(_TempDir):
    def test_rejects_non_positive_cap(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        for bad in (0, -1, True):
            with self.assertRaises((TypeError, ValueError)):
                _make_strategy(self, ["688000.SH"], [0.1], cls=BoardCapTargetStrategy,
                               board_cap=bad)

    def test_rejects_empty_prefix(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        with self.assertRaises(ValueError):
            _make_strategy(self, ["688000.SH"], [0.1], cls=BoardCapTargetStrategy,
                           board_prefix="  ", board_cap=3)

    def test_custom_prefix_targets_other_board(self):
        from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy

        codes = ["300001.SZ", "300002.SZ", "300003.SZ", "600001.SH"]
        scores = [0.9, 0.8, 0.7, 0.6]
        strategy = _make_strategy(self, codes, scores, cls=BoardCapTargetStrategy,
                                  target_size=4, sell_buffer=500,
                                  board_prefix="300", board_cap=1)
        self.assertEqual(_buys(_orders(strategy)), ["300001.SZ", "600001.SH"])


class TestBoardCapRunnerWiring(_TempDir):
    """runner 层：``board_cap=None`` 与默认构造路径逐位相同；启用时才改行为。"""

    def _run(self, **kwargs):
        from tests.unit.backtest._adapter_fixtures import (
            build_synthetic_sample,
            run_synthetic_backtest,
            trading_days,
        )

        days = trading_days(6)
        codes = _star(4) + ["600001.SH", "600002.SH"]
        sample = []
        for day in days:
            for pos, code in enumerate(codes):
                sample.append((day, code, 0.9 - 0.05 * pos, 10.0, 10.0))
        self._seq = getattr(self, "_seq", 0) + 1
        cache, parquet = build_synthetic_sample(self.tmp, sample, name=f"board{self._seq}")
        return run_synthetic_backtest(
            cache, parquet, mode="target", target_size=5, sell_buffer=500,
            initial_capital=1_000_000.0, **kwargs)

    def test_default_none_matches_omitted(self):
        baseline = self._run()
        explicit = self._run(board_cap=None)
        self.assertEqual(dict(baseline.account_evaluation), dict(explicit.account_evaluation))
        self.assertEqual(baseline.config_hash, explicit.config_hash)

    def test_cap_changes_behavior_and_hash(self):
        baseline = self._run()
        capped = self._run(board_cap=2)
        self.assertNotEqual(baseline.config_hash, capped.config_hash)
        base_star = {str(event.instrument_id) for event in baseline.result.trades
                     if event.status.value in ("filled", "forced_exit")
                     and str(event.instrument_id).startswith("688")}
        cap_star = {str(event.instrument_id) for event in capped.result.trades
                    if event.status.value in ("filled", "forced_exit")
                    and str(event.instrument_id).startswith("688")}
        self.assertTrue(cap_star, "启用上限后仍应有 688 买入（上限不是禁配）")
        self.assertLessEqual(len(cap_star), 2)
        self.assertLess(len(cap_star), len(base_star))

    def test_rejects_board_cap_in_rolling_mode(self):
        from tests.unit.backtest._adapter_fixtures import (
            build_synthetic_sample,
            run_synthetic_backtest,
            trading_days,
        )

        days = trading_days(6)
        sample = [(day, "600001.SH", 0.5, 10.0, 10.0) for day in days]
        cache, parquet = build_synthetic_sample(self.tmp, sample, name="board_rolling")
        with self.assertRaises(ValueError):
            run_synthetic_backtest(cache, parquet, mode="rolling", top_n=5, board_cap=3)

    def test_rejects_board_cap_with_strategy_factory(self):
        from tests.unit.backtest._adapter_fixtures import (
            build_synthetic_sample,
            run_synthetic_backtest,
            trading_days,
        )

        days = trading_days(6)
        sample = [(day, "600001.SH", 0.5, 10.0, 10.0) for day in days]
        cache, parquet = build_synthetic_sample(self.tmp, sample, name="board_factory")

        def factory(_request):
            raise AssertionError("factory 不应被调用")

        with self.assertRaises(ValueError):
            run_synthetic_backtest(cache, parquet, mode="target", target_size=5,
                                   sell_buffer=500, board_cap=3,
                                   strategy_factory=factory)


if __name__ == "__main__":
    unittest.main()
