"""Synthetic raw-object/public-core assembly; no production input or actor learning."""
import importlib.metadata
import json
import os
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

import backtest_core
import pandas as pd
from backtest_core.contracts.config import CostConfig, ExecutionConfig, PortfolioConfig
from backtest_core.contracts.enums import Side
from backtest_core.contracts.order import OrderIntent
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.ext.ashare_ca.ashare_io.raw_execution_states import RawExecutionStateLookup
from backtest_core.ext.ashare_ca.ashare_io.raw_market_provider import CnnRawMarketDataProvider
from backtest_core.ext.ashare_ca.ca_core.corporate_actions import CorporateActionEvent, CorporateActionProvider

from backtest.cnn_adapter.benchmark import benchmark_window
from backtest.cnn_adapter.historical_costs import build_cost_resolver
from backtest.cnn_adapter.portfolio_market_binding import bind_episode_market, run_bound_market_account
from backtest.cnn_adapter.quantity_rules import MappingQuantityRuleResolver, QuantityRule


class _Orders:
    def __init__(self, schedule):
        self.schedule = schedule
        self.accounts = {}
        self.views = {}

    def orders_for(self, *, trading_date, signal_time, account, market):
        self.accounts[trading_date] = account
        self.views[trading_date] = market
        return self.schedule.get(trading_date, ())


class _Observer:
    def __init__(self):
        self.updates = []

    def on_update(self, update):
        self.updates.append(update)


class _CashPolicy:
    owner = "synthetic-policy"
    preflight_pure = True

    def __init__(self):
        self.contexts = []

    def operations_for(self, context):
        self.contexts.append(context)
        return ()


class PortfolioMarketBindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = Path("D:/code/cnn_full_20260905/cnn/.venv/Lib/site-packages").resolve()
        distribution = importlib.metadata.distribution("backtest-core")
        if not Path(backtest_core.__file__).resolve().is_relative_to(target):
            raise AssertionError("core module must originate from isolated final target")
        if distribution.version != "0.3.1" or not Path(str(distribution.locate_file(""))).resolve().is_relative_to(target):
            raise AssertionError("core metadata must originate from actual released 0.3.1 site")

    def setUp(self):
        root = Path(__file__).resolve().parents[3] / "tmp/portfolio_market_binding_fixtures"
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "raw.parquet"
        self.days = tuple(date(2021, 3, day) for day in (15, 16, 17, 18, 19, 22, 23, 24))
        self.calendar = (date(2021, 3, 12), *self.days, date(2021, 3, 25), date(2021, 3, 26))
        self.codes = ("A.SZ", "688001.SH")
        rows = []
        self.states = {}
        for code in self.codes:
            history = tuple(stamp.date() for stamp in pd.bdate_range(end="2021-03-11", periods=25))
            for day in (*history, *self.calendar):
                if code == self.codes[1] and day == self.days[1]:
                    continue
                price = 9.9 if code == "A.SZ" and day >= self.days[3] else 10.0
                if day > self.days[-1]:
                    price = 1000.0
                rows.append({"code": code, "kline_time": pd.Timestamp(day), "open": price,
                    "high": price, "low": price, "close": price, "volume": 12_000_000,
                    "amount": round(price * 120_000 * 100_000)})
                self.states[code, day] = {"market_state": "trading", "st_known": True,
                    "reference_known": True, "limit_known": True, "limit_up": False, "limit_down": False}
        self.states[self.codes[1], self.days[2]]["market_state"] = "suspended"
        self.states[self.codes[1], self.days[4]]["limit_known"] = False
        pd.DataFrame(rows).to_parquet(self.path, index=False)
        self.actions = CorporateActionProvider((CorporateActionEvent(
            event_id="mini-cash", instrument_id="A.SZ", kind="cash_dividend", source_table="synthetic",
            source_row_id="1", source_snapshot_hash="a" * 64, source_version="mini-v1",
            record_date=self.days[2], ex_date=self.days[3], pay_date=self.days[4], gross_cash_per_share=0.1,
        ),))
        self.provider = CnnRawMarketDataProvider(self.path, signal_start=self.days[0],
            signal_end=self.days[-1], execution_end=self.calendar[-1], verified_states=self.states,
            corporate_action_dates=frozenset({("A.SZ", self.days[3])}))
        start, end = date(2019, 1, 1), date(2025, 12, 31)
        self.quantity = MappingQuantityRuleResolver({
            code: (start, end, QuantityRule(200, 200, 100_000, "synthetic-common200", start, end))
            for code in self.codes
        })
        self.costs = build_cost_resolver(commission=CostConfig())
        self.benchmark = {day.isoformat(): 3000.0 + i * 5 for i, day in enumerate(self.calendar)}
        self.identity = {"manifest_id": "synthetic-mini", "codes": self.codes, "benchmark_source": "synthetic"}

    def bind(self, **changes):
        args = {"main_start": self.days[0], "main_end": self.days[-1], "decision_dates": self.days,
                "quantity_resolver": self.quantity, "cost_resolver": self.costs, "input_identity": self.identity}
        args.update(changes)
        return bind_episode_market(self.provider, self.states, self.actions, self.calendar, self.benchmark, **args)

    def schedule(self):
        a, b = self.codes
        return {
            self.days[0]: (OrderIntent(a, Side.BUY, shares=200, order_id="a-buy"),
                           OrderIntent(b, Side.BUY, shares=200, order_id="b-missing")),
            self.days[1]: (OrderIntent(b, Side.BUY, shares=200, order_id="b-suspended"),),
            self.days[2]: (OrderIntent(b, Side.BUY, shares=200, order_id="b-buy"),),
            self.days[5]: (OrderIntent(b, Side.SELL, shares=200, order_id="b-sell"),),
            self.days[-1]: (OrderIntent(a, Side.BUY, shares=200, order_id="FORBIDDEN-LAST-DAY"),),
        }

    def test_binding_retains_objects_units_calendar_and_same_window_benchmark(self):
        binding = self.bind()
        self.assertIs(binding.provider, self.provider)
        self.assertIs(binding.states, self.states)
        self.assertIs(binding.actions, self.actions)
        self.assertIs(binding.quantity_resolver, self.quantity)
        self.assertIs(binding.cost_resolver, self.costs)
        self.assertEqual(binding.calendar, self.days)
        self.assertEqual(binding.decision_dates, self.days[:-1])
        self.assertFalse(binding.formal_actual)
        self.assertEqual(binding.benchmark_summary, benchmark_window(self.benchmark, [d.isoformat() for d in self.days]))
        bar = binding.provider.get_bar("A.SZ", self.days[0])
        self.assertIsNotNone(bar)
        assert bar is not None
        self.assertEqual((bar.close, bar.volume, bar.amount), (10.0, 120_000, 1_200_000.0))
        self.identity["manifest_id"] = "mutated-after-binding"
        self.assertEqual(json.loads(binding.input_identity)["manifest_id"], "synthetic-mini")

    def test_unknown_and_missing_states_are_not_filled_or_loaded_by_binding(self):
        directory = Path(self.temp.name) / "lookup_raw"
        directory.mkdir()
        frame = pd.read_parquet(self.path)
        for code in self.codes:
            frame.loc[frame["code"] == code].to_parquet(directory / f"{code}.parquet", index=False)
        states = RawExecutionStateLookup(directory, calendar=self.calendar, st_policy="strict")
        provider = CnnRawMarketDataProvider(directory, signal_start=self.days[0], signal_end=self.days[-1],
            execution_end=self.days[-1], verified_states=states)
        binding = bind_episode_market(provider, states, None, self.calendar, self.benchmark,
            main_start=self.days[0], main_end=self.days[-1], decision_dates=self.days,
            quantity_resolver=self.quantity, cost_resolver=self.costs, input_identity=self.identity)
        self.assertEqual(states.stats["codes_loaded"], 0)
        self.assertIsNone(binding.provider.get_bar(self.codes[1], self.days[1]))
        bar = binding.provider.get_bar(self.codes[1], self.days[3])
        assert bar is not None
        self.assertFalse(bar.st_state_known)

    def test_mismatched_states_bad_window_and_bad_decision_dates_rejected(self):
        other = dict(self.states)
        with self.assertRaises(ValueError):
            bind_episode_market(self.provider, other, self.actions, self.calendar, self.benchmark,
                main_start=self.days[0], main_end=self.days[-1], decision_dates=self.days,
                quantity_resolver=self.quantity, cost_resolver=self.costs, input_identity=self.identity)
        for changes in ({"main_end": date(2021, 3, 27)}, {"decision_dates": (self.calendar[-1],)},
                        {"decision_dates": (self.days[1], self.days[0])}):
            with self.assertRaises(ValueError):
                self.bind(**changes)

    def test_native_account_matches_existing_object_path_CA_costs_and_non100_quantity(self):
        binding = self.bind()
        baseline = run_account_backtest_from_orders(
            execution_calendar=self.days, signal_dates=self.days[:-1], evaluation_end=self.days[-1],
            stop_after_close=self.days[-1], strategy=_Orders(self.schedule()), market=self.provider,
            execution_config=ExecutionConfig(lot_size=200, final_liquidation="mark"),
            portfolio_config=PortfolioConfig(lot_size=200), cost_config_resolver=self.costs,
            account_actions_provider=lambda day: self.actions.account_operations_for_day(day, period_id=binding.run_id),
            run_id=binding.run_id, model_id="portfolio-market-binding", initial_capital=10_000.0)
        snapshots, quotes = [], []
        def before(snapshot):
            snapshots.append(snapshot)
            quotes.append(binding.quotes_for(snapshot, self.codes))
        strategy, observer = _Orders(self.schedule()), _Observer()
        actual = run_bound_market_account(binding, strategy=strategy, predecision_callback=before,
                                          observer=observer, initial_cash=10_000.0)
        finance = lambda result: [(s.date, s.nav, s.cash, tuple(sorted(
            (code, p.shares, p.market_value) for code, p in s.positions.items()))) for s in result.account_snapshots]
        self.assertEqual(finance(actual), finance(baseline))
        trades = lambda result: [(t.execution_time, t.instrument_id, t.side, t.shares, t.execution_price,
                                  t.commission, t.stamp_tax, t.transfer_fee, t.status) for t in result.trades]
        self.assertEqual(trades(actual), trades(baseline))
        self.assertEqual(len(snapshots), 7)
        for snapshot in snapshots:
            self.assertIs(strategy.accounts[snapshot.trading_date], snapshot.account)
        self.assertIsNone(quotes[1][self.codes[1]])
        self.assertFalse(quotes[4][self.codes[1]].limit_state_known)
        with self.assertRaisesRegex(ValueError, "identity"):
            binding.quotes_for(replace(snapshots[0], run_id="wrong-episode"), self.codes)
        filled = [t for t in actual.trades if t.status.value == "filled"]
        self.assertTrue(any(t.instrument_id == self.codes[1] and t.shares == 200 for t in filled))
        self.assertGreater(sum(t.commission + t.stamp_tax + t.transfer_fee for t in filled), 0)
        self.assertTrue(all(t.execution_time.date() <= self.days[-1] for t in actual.trades))
        self.assertNotIn(self.days[-1], strategy.accounts)
        self.assertFalse(any(t.status.value == "forced_exit" for t in actual.trades))
        final = actual.account_snapshots[-1]
        self.assertEqual(final.date, binding.main_end)
        self.assertEqual(final.positions["A.SZ"].shares, 200)
        final_price = final.positions["A.SZ"].price
        assert final_price is not None
        self.assertAlmostEqual(final_price, 9.9)
        expected_cash = 10_000.0 + 20.0
        for trade in filled:
            sign = 1 if trade.side is Side.SELL else -1
            assert trade.execution_price is not None
            expected_cash += sign * trade.shares * trade.execution_price
            expected_cash -= trade.commission + trade.stamp_tax + trade.transfer_fee
        self.assertAlmostEqual(final.cash, expected_cash, places=7)
        self.assertTrue(observer.updates)

    def test_strategy_public_view_cannot_read_future_T1_or_post_window_bars(self):
        binding = self.bind()
        strategy = _Orders({})
        run_bound_market_account(binding, strategy=strategy, predecision_callback=None,
                                 observer=None, initial_cash=10_000.0)
        for day, market in strategy.views.items():
            self.assertEqual(market.get_bars("A.SZ", day, day)["A.SZ"][-1].trading_date, day)
            future = self.calendar[self.calendar.index(day) + 1]
            with self.assertRaisesRegex(ValueError, "cutoff"):
                market.get_bars("A.SZ", day, future)

    def test_last_day_only_has_no_executable_new_order_or_buffer_gain(self):
        binding = self.bind(decision_dates=(self.days[-1],))
        strategy = _Orders(self.schedule())
        result = run_bound_market_account(binding, strategy=strategy, predecision_callback=None,
                                          observer=None, initial_cash=10_000.0)
        self.assertFalse(strategy.accounts)
        self.assertFalse(result.trades)
        self.assertEqual(result.account_snapshots[-1].nav, 10_000.0)

    def test_optional_cash_policy_reaches_native_preflight_without_shadow_cash(self):
        binding, policy = self.bind(), _CashPolicy()
        result = run_bound_market_account(binding, strategy=_Orders(self.schedule()),
            predecision_callback=None, observer=None, initial_cash=10_000.0,
            cash_policy=policy, cash_policy_preflight=True)
        self.assertTrue(policy.contexts)
        self.assertTrue(any(context.buy_preview is not None for context in policy.contexts))
        self.assertEqual(result.account_snapshots[-1].date, binding.main_end)

    def test_capacity_native_lot1_counterexample_and_legal_common_lot_clipping(self):
        costs = build_cost_resolver(commission=CostConfig(p_cap=0.003))
        schedule = {self.days[0]: (OrderIntent("A.SZ", Side.BUY, shares=400),)}
        direct = run_account_backtest_from_orders(
            execution_calendar=self.days, signal_dates=self.days[:-1], strategy=_Orders(schedule), market=self.provider,
            execution_config=ExecutionConfig(lot_size=1, final_liquidation="mark"),
            portfolio_config=PortfolioConfig(lot_size=1), cost_config_resolver=costs,
            run_id="native-capacity-probe", model_id="synthetic", initial_capital=10_000.0)
        native = [trade for trade in direct.trades if trade.status.value == "filled"]
        self.assertEqual(len(native), 1)
        self.assertGreater(native[0].shares, 200)
        self.assertLess(native[0].shares, 400)
        self.assertNotEqual(native[0].shares % 200, 0)
        result = run_bound_market_account(self.bind(cost_resolver=costs), strategy=_Orders(schedule),
            predecision_callback=None, observer=None, initial_cash=10_000.0)
        self.assertEqual([trade.shares for trade in result.trades if trade.status.value == "filled"], [200])

    def test_missing_rule_is_not_replaced_with_100_fallback(self):
        def missing(day, code):
            raise ValueError("missing sourced rule")
        observer = _Observer()
        with self.assertRaisesRegex(ValueError, "missing sourced rule"):
            run_bound_market_account(self.bind(quantity_resolver=missing), strategy=_Orders(self.schedule()),
                predecision_callback=None, observer=observer, initial_cash=10_000.0)
        self.assertFalse(any(update.trade is not None for update in observer.updates))

    def test_mixed_rules_cross_day_and_preview_match_actual_no_688_exclusion(self):
        start, end = date(2019, 1, 1), date(2025, 12, 31)
        quantity = MappingQuantityRuleResolver({
            "A.SZ": (start, end, QuantityRule(100, 100, 100_000, "synthetic-ordinary", start, end)),
            "688001.SH": (self.days[1], end, QuantityRule(200, 1, 100_000, "synthetic-STAR", self.days[1], end)),
        })
        schedule = {self.days[0]: (OrderIntent("A.SZ", Side.BUY, shares=100, order_id="ordinary"),),
            self.days[2]: (OrderIntent("688001.SH", Side.BUY, shares=201, order_id="star201"),),
            self.days[5]: (OrderIntent("688001.SH", Side.SELL, shares=201, order_id="star-exit"),)}
        cash_policy = _CashPolicy()
        result = run_bound_market_account(self.bind(quantity_resolver=quantity), strategy=_Orders(schedule),
            predecision_callback=None, observer=None, initial_cash=10_000.,
            cash_policy=cash_policy, cash_policy_preflight=True)
        self.assertEqual([order.filled_shares for order in result.order_results], [100, 201, 201])
        previews = [context.buy_preview for context in cash_policy.contexts if context.phase.value == "before_buy_commit"]
        self.assertEqual([preview.shares for preview in previews], [100, 201])
        fills = [trade for trade in result.trades if trade.status.value == "filled" and trade.side is Side.BUY]
        self.assertEqual([(p.shares, p.fill_price) for p in previews], [(t.shares, t.execution_price) for t in fills])
        audit = json.loads(result.provenance["quantity_rule_sources"])
        self.assertEqual({row["source_id"] for row in audit}, {"synthetic-ordinary", "synthetic-STAR"})
        self.assertTrue(all(row["execution_date"] >= self.days[1].isoformat() for row in audit))

    def test_capacity_step3_preview_and_actual_keep_same_grid(self):
        start, end = date(2019, 1, 1), date(2025, 12, 31)
        quantity = MappingQuantityRuleResolver({code: (start, end,
            QuantityRule(200, 3, 205, "synthetic-step3", start, end)) for code in self.codes})
        costs = build_cost_resolver(commission=CostConfig(p_cap=0.00169))
        schedule = {self.days[0]: (OrderIntent("A.SZ", Side.BUY, shares=203, order_id="grid3-capacity"),)}
        policy = _CashPolicy()
        result = run_bound_market_account(self.bind(quantity_resolver=quantity, cost_resolver=costs),
            strategy=_Orders(schedule), predecision_callback=None, observer=None, initial_cash=10_000.,
            cash_policy=policy, cash_policy_preflight=True)
        self.assertEqual(result.order_results[0].filled_shares, 200)
        self.assertEqual(result.order_results[0].reason, "capacity_exceeded")
        previews = [context.buy_preview for context in policy.contexts if context.phase.value == "before_buy_commit"]
        self.assertEqual([preview.shares for preview in previews], [200])
        final = result.final_account_state
        assert final is not None
        self.assertFalse(final.cash_book.reservations)

    def test_native_fixed_share_cash_gap_and_star_wrapper_parity(self):
        frame = pd.read_parquet(self.path)
        gap = (frame["code"] == "A.SZ") & (frame["kline_time"] == pd.Timestamp(self.days[1]))
        frame.loc[gap, ["open", "high", "low", "close"]] = 11.0
        frame.loc[gap, "amount"] = 11 * 120_000 * 100_000
        frame.to_parquet(self.path, index=False)
        start, end = date(2019, 1, 1), date(2025, 12, 31)
        unsafe = MappingQuantityRuleResolver({"A.SZ": (
            start, end, QuantityRule(200, 1, 100_000, "synthetic-min200-step1", start, end))})
        schedule = {self.days[0]: (OrderIntent("A.SZ", Side.BUY, shares=200, order_id="cash-gap"),)}
        unsafe(self.days[1], "A.SZ").validate(Side.BUY, 200, self.days[1])
        direct = run_account_backtest_from_orders(
            execution_calendar=self.days, signal_dates=self.days[:-1], strategy=_Orders(schedule), market=self.provider,
            execution_config=ExecutionConfig(lot_size=1, final_liquidation="mark"),
            portfolio_config=PortfolioConfig(lot_size=1), cost_config_resolver=self.costs,
            run_id="native-cash-gap", model_id="synthetic", initial_capital=2200.0)
        error, wrapped = None, None
        try:
            binding = bind_episode_market(self.provider, self.states, None, self.calendar, self.benchmark,
                main_start=self.days[0], main_end=self.days[-1], decision_dates=self.days,
                quantity_resolver=unsafe, cost_resolver=self.costs, input_identity={"codes": ["A.SZ"]})
            wrapped = run_bound_market_account(binding, strategy=_Orders(schedule),
                predecision_callback=None, observer=None, initial_cash=2200.0)
        except ValueError as caught:
            error = str(caught)
        probe = {"native_fixed_request": 200, "decision_close": 10.0, "T1_open": 11.0, "initial_cash": 2200.0,
            "native_filled_shares": [order.filled_shares for order in direct.order_results],
            "native_status": [order.status.value for order in direct.order_results],
            "native_reason": [order.reason for order in direct.order_results],
            "wrapper_error": error, "wrapper_returned": wrapped is not None,
            "scope": "SYNTHETIC_NO_ALPHA_FIXED_SHARE_CASH_GAP"}
        evidence = Path(__file__).resolve().parents[3] / "tmp/market_quantity_023_0001"
        evidence.mkdir(parents=True, exist_ok=True)
        tag = os.environ.get("PORTFOLIO_MARKET_TEST_JOB", "manual")
        (evidence / f"cash_gap_{tag}.json").write_text(json.dumps(probe, indent=2))
        self.assertEqual(probe["native_filled_shares"], [0])
        self.assertEqual(probe["native_reason"], ["insufficient_cash"])
        self.assertIsNone(error)
        assert wrapped is not None
        self.assertEqual([order.reason for order in wrapped.order_results], ["insufficient_cash"])
        supported = run_bound_market_account(self.bind(), strategy=_Orders(schedule),
            predecision_callback=None, observer=None, initial_cash=2200.0)
        self.assertEqual([order.filled_shares for order in supported.order_results], [0])
        self.assertEqual([order.reason for order in supported.order_results], ["insufficient_cash"])
        self.assertEqual(supported.account_snapshots[-1].cash, 2200.0)

    def test_actual_execution_day_rules_and_maximum_are_enforced(self):
        current = [self.quantity]
        def resolver(day, code):
            return current[0](day, code)
        start, end = date(2019, 1, 1), date(2025, 12, 31)
        other = MappingQuantityRuleResolver({code: (start, end, QuantityRule(
            100, 100, 100_000, "synthetic-other", start, end)) for code in self.codes})
        def before(_snapshot):
            current[0] = other
        costs = build_cost_resolver(commission=CostConfig(p_cap=0.003))
        schedule = {self.days[0]: (OrderIntent("A.SZ", Side.BUY, shares=400),)}
        result = run_bound_market_account(self.bind(quantity_resolver=resolver, cost_resolver=costs),
            strategy=_Orders(schedule), predecision_callback=before, observer=None, initial_cash=10_000.0)
        self.assertEqual([trade.shares for trade in result.trades if trade.status.value == "filled"], [300])
        audit = json.loads(result.provenance["quantity_rule_sources"])
        self.assertEqual(audit[0]["source_id"], "synthetic-other")
        self.assertEqual(audit[0]["execution_date"], self.days[1].isoformat())
        limited = MappingQuantityRuleResolver({code: (start, end, QuantityRule(
            200, 200, 200, "synthetic-limited", start, end)) for code in self.codes})
        observer = _Observer()
        with self.assertRaisesRegex(ValueError, "单笔上限"):
            run_bound_market_account(self.bind(quantity_resolver=limited), strategy=_Orders(schedule),
                predecision_callback=None, observer=observer, initial_cash=10_000.0)
        self.assertFalse(any(update.trade is not None for update in observer.updates))
