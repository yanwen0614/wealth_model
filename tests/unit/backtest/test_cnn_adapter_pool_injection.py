"""E 组股票池注入点：rank_universe_lookup / buy_eligible_lookup / 预算分母口径。

覆盖三层：
1. 两个 lookup 均为 ``None``（或显式传 None）时，订单序列与改动前逐位一致；
2. ``rank_universe_lookup`` 改变排名宇宙（买入带与卖出阈值同时收敛）；
3. ``buy_eligible_lookup`` 只过滤新买入，不影响卖出，并分别验证 ``actual`` 与
   ``pre_filter`` 两种预算分母。
"""
import os
import shutil
import tempfile
import unittest
from datetime import date

import numpy as np

from backtest.cnn_adapter.cache import load_prediction_cache, save_prediction_cache

DAY = date(2025, 3, 3)


def _synth_cache(testcase, codes, scores):
    exp_ret = np.asarray(scores, dtype=np.float64)
    true_ret = np.linspace(0.01, 0.02, len(codes))
    dates = np.array([DAY.isoformat()] * len(codes), dtype="datetime64[D]")
    path = os.path.join(testcase.tmp, "preds_pool.npz")
    save_prediction_cache(path, exp_ret, true_ret, dates, np.asarray(codes))
    return load_prediction_cache(path)


def _make_strategy(testcase, codes, scores, **kwargs):
    from backtest.cnn_adapter.predictions import CnnPredictionAdapter
    from backtest.cnn_adapter.target_strategy import CnnTargetOrderStrategy

    cache = _synth_cache(testcase, codes, scores)
    adapter = CnnPredictionAdapter(
        cache, model_name="cnn_transformer", checkpoint="logs/run_demo/best_model.pth",
        bins_version="BINS52_v1", eval_script_version="eval_bins_mapping@v1")
    return CnnTargetOrderStrategy(adapter, **kwargs)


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
        self.tmp = tempfile.mkdtemp(prefix="e_group_pool_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def _orders(strategy, account=None):
    return strategy.orders_for(trading_date=DAY, signal_time=strategy.signal_time_for(DAY),
                               account=account or _Account(), market=_Market())


def _buys(orders):
    return [(o.instrument_id, o.cash_amount) for o in orders if o.side.value == "buy"]


def _sells(orders):
    return [(o.instrument_id, o.shares) for o in orders if o.side.value == "sell"]


CODES = ["000001", "000002", "000003", "000004"]
SCORES = [0.01, 0.05, 0.03, 0.04]


class TestNoneLookupsAreNoOp(_TempDir):
    def test_default_matches_explicit_none(self):
        base = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500)
        explicit = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500,
                                  rank_universe_lookup=None, buy_eligible_lookup=None,
                                  buy_budget_denominator="actual")
        base_orders = _orders(base)
        explicit_orders = _orders(explicit)
        self.assertEqual(_buys(base_orders), _buys(explicit_orders))
        self.assertEqual(_sells(base_orders), _sells(explicit_orders))
        self.assertEqual(base.counters, explicit.counters)

    def test_none_lookups_leave_counters_and_skips_untouched(self):
        strategy = _make_strategy(self, CODES, SCORES, target_size=4, sell_buffer=500,
                                  strong_buy_threshold=0.035)
        _orders(strategy)
        self.assertEqual(strategy.counters.skipped_universe_count, 0)
        self.assertEqual(strategy.counters.skipped_strong_buy_count, 2)

    def test_pre_filter_denominator_without_lookup_equals_actual(self):
        actual = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500)
        pre = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500,
                             buy_budget_denominator="pre_filter")
        self.assertEqual(_buys(_orders(actual)), _buys(_orders(pre)))


class TestRankUniverseLookup(_TempDir):
    def test_rank_universe_shrinks_both_buy_band_and_rank_map(self):
        # 全宇宙排名：000002(0.05) > 000004(0.04) > 000003(0.03) > 000001(0.01)
        strategy = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=0,
                                  rank_universe_lookup={DAY: frozenset({"000001", "000003"})})
        orders = _orders(strategy)
        # 排除后仅 000003(0.03) > 000001(0.01)，买入带取前 2 → 两只都买。
        self.assertEqual([c for c, _ in _buys(orders)], ["000003", "000001"])

    def test_rank_universe_excludes_holding_from_sell_semantics(self):
        # 持有 000002；它被移出排名宇宙后 rank 缺失 → 视为「缺预测」继续持有。
        strategy = _make_strategy(self, CODES, SCORES, target_size=1, sell_buffer=0,
                                  rank_universe_lookup={DAY: frozenset({"000001", "000003"})})
        orders = _orders(strategy, _Account(positions={"000002": _Position(100)}))
        self.assertEqual(_sells(orders), [])

    def test_missing_date_yields_empty_universe(self):
        strategy = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500,
                                  rank_universe_lookup={date(2030, 1, 1): frozenset({"000001"})})
        self.assertEqual(_buys(_orders(strategy)), [])

    def test_callable_lookup_matches_mapping(self):
        mapping = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500,
                                 rank_universe_lookup={DAY: frozenset({"000002", "000004"})})
        callable_strategy = _make_strategy(
            self, CODES, SCORES, target_size=2, sell_buffer=500,
            rank_universe_lookup=lambda _day: frozenset({"000002", "000004"}))
        self.assertEqual(_buys(_orders(mapping)), _buys(_orders(callable_strategy)))


class TestBuyEligibleLookup(_TempDir):
    def test_buy_eligible_only_filters_new_buys(self):
        strategy = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500,
                                  buy_eligible_lookup={DAY: frozenset({"000003"})})
        orders = _orders(strategy)
        # 买入带 {000002, 000004}；仅 000003 可买 → 无候选。
        self.assertEqual(_buys(orders), [])
        self.assertEqual(strategy.counters.skipped_universe_count, 2)

    def test_buy_eligible_does_not_force_sell_of_held_code(self):
        # 持有 000001（不在买入带）；即使它不在 buy_eligible 也不应被卖出。
        strategy = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500,
                                  buy_eligible_lookup={DAY: frozenset({"000003"})})
        orders = _orders(strategy, _Account(positions={"000001": _Position(100)}))
        self.assertEqual(_sells(orders), [])
        self.assertEqual(_buys(orders), [])

    def test_actual_denominator_redistributes_budget(self):
        strategy = _make_strategy(self, CODES, SCORES, target_size=3, sell_buffer=500,
                                  buy_eligible_lookup={DAY: frozenset({"000002", "000003"})},
                                  buy_budget_denominator="actual")
        buys = _buys(_orders(strategy))
        self.assertEqual([c for c, _ in buys], ["000002", "000003"])
        for _, amount in buys:
            self.assertAlmostEqual(amount or 0.0, 50000.0)

    def test_pre_filter_denominator_keeps_excluded_slot_as_cash(self):
        strategy = _make_strategy(self, CODES, SCORES, target_size=3, sell_buffer=500,
                                  buy_eligible_lookup={DAY: frozenset({"000002", "000003"})},
                                  buy_budget_denominator="pre_filter")
        buys = _buys(_orders(strategy))
        self.assertEqual([c for c, _ in buys], ["000002", "000003"])
        # 买入带 3 只（000002/000004/000003），000004 被过滤 → 分母 3。
        for _, amount in buys:
            self.assertAlmostEqual(amount or 0.0, 100000.0 / 3.0)

    def test_pre_filter_denominator_counts_only_eligible_slots(self):
        # 持有 000002 占名额；买入带 {000002, 000004}，过滤后剩 000004。
        strategy = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500,
                                  buy_eligible_lookup={DAY: frozenset({"000003", "000004"})},
                                  buy_budget_denominator="pre_filter")
        buys = _buys(_orders(strategy, _Account(positions={"000002": _Position(100)})))
        self.assertEqual([c for c, _ in buys], ["000004"])
        # 已持有的 000002 不进分母（它不占预算份额），分母 = 1。
        self.assertAlmostEqual(buys[0][1] or 0.0, 100000.0)


class TestLookupValidation(_TempDir):
    def test_rejects_non_mapping_non_callable(self):
        with self.assertRaises(TypeError):
            _make_strategy(self, CODES, SCORES, rank_universe_lookup=[("000001",)])

    def test_rejects_unknown_budget_denominator(self):
        with self.assertRaises(ValueError):
            _make_strategy(self, CODES, SCORES, buy_budget_denominator="median")

    def test_rejects_string_payload(self):
        strategy = _make_strategy(self, CODES, SCORES, target_size=2, sell_buffer=500,
                                  buy_eligible_lookup={DAY: "000001"})
        with self.assertRaises(TypeError):
            _orders(strategy)


if __name__ == "__main__":
    unittest.main()
