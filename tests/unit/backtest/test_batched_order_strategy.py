"""分批入场 / 分批退出策略契约测试（预注册 §8.3 定义）。"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from backtest.cnn_adapter.batched_order_strategy import (
    MAX_HOLDINGS,
    BatchedOrderStrategy,
    BatchedPolicy,
    holdings_violations,
    peak_holdings,
    tranche_weights,
)

DAYS = [date(2025, 3, 3) + timedelta(days=offset) for offset in range(30)]


def _signal_time(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 15, 0, tzinfo=__import__("datetime").UTC)


@dataclass(frozen=True)
class _Prediction:
    instrument_id: str
    value: float


class _StubAdapter:
    """固定排名的轻量替身：score 由 code 后缀决定（越大越靠前）。"""

    def __init__(self, scores: dict[str, float], days: list[date] | None = None) -> None:
        self._scores = scores
        self._days = tuple(days or DAYS)

    @property
    def available_dates(self) -> tuple[date, ...]:
        return self._days

    def predictions_for_date(self, trading_date: date) -> tuple[_Prediction, ...]:
        if trading_date not in self._days:
            return ()
        return tuple(_Prediction(code, score) for code, score in self._scores.items())


@dataclass(frozen=True)
class _Position:
    shares: int


class _Account:
    def __init__(self, cash: float = 1_000_000.0, positions: dict[str, int] | None = None,
                 locked: dict[str, int] | None = None, nav: float | None = None) -> None:
        self.cash = cash
        self.available_cash = cash
        self.positions = {code: _Position(shares) for code, shares in (positions or {}).items()}
        self.locked = dict(locked or {})
        self.nav = cash if nav is None else nav


class TestTrancheWeights(unittest.TestCase):
    def test_frozen_table_sums_to_one(self):
        for count in (1, 2, 3):
            for mode in ("equal", "front", "back"):
                weights = tranche_weights(count, mode)
                self.assertEqual(len(weights), count)
                self.assertAlmostEqual(sum(weights), 1.0, places=12)

    def test_front_back_are_mirror_ordered(self):
        self.assertGreater(tranche_weights(3, "front")[0], tranche_weights(3, "front")[-1])
        self.assertLess(tranche_weights(3, "back")[0], tranche_weights(3, "back")[-1])

    def test_unknown_combination_rejected(self):
        with self.assertRaises(ValueError):
            tranche_weights(4, "equal")
        with self.assertRaises(ValueError):
            tranche_weights(0, "equal")
        with self.assertRaises(ValueError):
            tranche_weights(2, "bogus")


class TestPolicyValidation(unittest.TestCase):
    def test_entry_band_cannot_exceed_holdings(self):
        with self.assertRaises(ValueError):
            BatchedPolicy(name="bad", entry_band=11, max_holdings=10)

    def test_exit_rank_must_not_be_tighter_than_entry(self):
        with self.assertRaises(ValueError):
            BatchedPolicy(name="bad", entry_band=10, exit_rank=9)

    def test_exit_tranches_limited_to_two(self):
        with self.assertRaises(ValueError):
            BatchedPolicy(name="bad", exit_tranches=3)

    def test_as_dict_exposes_weights(self):
        payload = BatchedPolicy(name="p", tranches=3).as_dict()
        self.assertEqual(payload["weights"], [1 / 3, 1 / 3, 1 / 3])
        self.assertEqual(payload["max_holdings"], MAX_HOLDINGS)


class TestSingleShot(unittest.TestCase):
    """N=1（退化对照）：一次全额，预算 = NAV / 10。"""

    def test_one_buy_with_tenth_nav_budget(self):
        adapter = _StubAdapter({"000001.SZ": 3.0})
        policy = BatchedPolicy(name="n1", tranches=1)
        strategy = BatchedOrderStrategy(adapter, policy)
        account = _Account()
        orders = strategy.orders_for(trading_date=DAYS[0], signal_time=_signal_time(DAYS[0]),
                                     account=account, market=None)
        self.assertEqual(len(orders), 1)
        order = orders[0]
        self.assertEqual(order.instrument_id, "000001.SZ")
        self.assertAlmostEqual(order.cash_amount, 1_000_000.0 / 10, places=6)
        self.assertIsNone(order.shares)

    def test_no_repeat_buy_on_next_day(self):
        adapter = _StubAdapter({"000001.SZ": 3.0})
        strategy = BatchedOrderStrategy(adapter, BatchedPolicy(name="n1", tranches=1))
        strategy.orders_for(trading_date=DAYS[0], signal_time=_signal_time(DAYS[0]),
                           account=_Account(), market=None)
        account = _Account(cash=900_000.0, positions={"000001.SZ": 1000})
        self.assertEqual(strategy.orders_for(
            trading_date=DAYS[1], signal_time=_signal_time(DAYS[1]),
            account=account, market=None), ())


class TestThreeTranches(unittest.TestCase):
    """N=3，k=3：批次落在 D、D+3、D+6，预算按权重切分。"""

    def _run(self, policy: BatchedPolicy) -> dict[int, list]:
        adapter = _StubAdapter({"000001.SZ": 3.0})
        strategy = BatchedOrderStrategy(adapter, policy)
        opened: dict[int, list] = {}
        for index, day in enumerate(DAYS):
            account = _Account(cash=1_000_000.0, nav=1_000_000.0,
                               positions={"000001.SZ": 1000} if index > 0 else None)
            orders = strategy.orders_for(trading_date=day, signal_time=_signal_time(day),
                                        account=account, market=None)
            if orders:
                opened[index] = list(orders)
        return opened

    def test_batches_at_interval_and_weighted(self):
        opened = self._run(BatchedPolicy(name="n3k3", tranches=3, interval=3))
        self.assertEqual(sorted(opened), [0, 3, 6])
        unit = 1_000_000.0 / MAX_HOLDINGS
        for index in (0, 3, 6):
            self.assertAlmostEqual(opened[index][0].cash_amount, unit / 3, places=6)

    def test_front_weights_follow_table(self):
        opened = self._run(BatchedPolicy(name="front", tranches=3, interval=3,
                                         weight_mode="front"))
        amounts = [opened[index][0].cash_amount for index in (0, 3, 6)]
        self.assertGreater(amounts[0], amounts[1])
        self.assertGreater(amounts[1], amounts[2])
        self.assertAlmostEqual(sum(amounts), 1_000_000.0 / MAX_HOLDINGS, places=6)


class TestContinuity(unittest.TestCase):
    def test_rank_loss_cancels_remaining_batches(self):
        adapter = _StubAdapter({"000001.SZ": 3.0, "000002.SZ": 2.0})
        policy = BatchedPolicy(name="cont", tranches=3, interval=3, entry_band=1,
                               continuity=True)
        strategy = BatchedOrderStrategy(adapter, policy)
        strategy.orders_for(trading_date=DAYS[0], signal_time=_signal_time(DAYS[0]),
                           account=_Account(), market=None)
        # 次日更强标的把 000001.SZ 挤到 rank 2，连续性检查应取消剩余批次
        adapter._scores = {"000001.SZ": 2.0, "000002.SZ": 9.0}
        held = {"000001.SZ": 1000, "000002.SZ": 1000}
        for index in range(1, 7):
            strategy.orders_for(trading_date=DAYS[index],
                               signal_time=_signal_time(DAYS[index]),
                               account=_Account(cash=900_000.0, positions=held),
                               market=None)
        self.assertEqual(strategy.counters["cancelled_tranche_count"], 2)

    def test_rejected_tranches_abandon_after_schedule_exhausted(self):
        """全部批次被拒（账户始终无持仓）→ episode 结束后不再重开，直到跌出买入带。"""
        adapter = _StubAdapter({"000001.SZ": 3.0, "000009.SZ": 1.0})
        policy = BatchedPolicy(name="ab", tranches=3, interval=1, entry_band=1, exit_rank=1)
        strategy = BatchedOrderStrategy(adapter, policy)
        for index in range(0, 3):
            strategy.orders_for(trading_date=DAYS[index], signal_time=_signal_time(DAYS[index]),
                               account=_Account(), market=None)
        strategy.orders_for(trading_date=DAYS[3], signal_time=_signal_time(DAYS[3]),
                           account=_Account(), market=None)
        self.assertEqual(strategy.counters["abandoned_code_count"], 1)
        # 仍在买入带时不得重复开 episode
        self.assertEqual(len(strategy._episodes), 0)
        strategy.orders_for(trading_date=DAYS[4], signal_time=_signal_time(DAYS[4]),
                           account=_Account(), market=None)
        self.assertEqual(strategy.counters["abandoned_code_count"], 1)
        # 跌出买入带 → 解除丢弃标记
        adapter._scores = {"000001.SZ": 3.0, "000009.SZ": 99.0}
        strategy.orders_for(trading_date=DAYS[5], signal_time=_signal_time(DAYS[5]),
                           account=_Account(), market=None)
        self.assertEqual(strategy.counters["abandoned_code_count"], 0)
        # 重新回到买入带 → 允许重新建仓
        adapter._scores = {"000001.SZ": 99.0, "000009.SZ": 1.0}
        orders = strategy.orders_for(trading_date=DAYS[6],
                                     signal_time=_signal_time(DAYS[6]),
                                     account=_Account(), market=None)
        self.assertTrue(any(order.instrument_id == "000001.SZ" for order in orders))


class TestExit(unittest.TestCase):
    def test_rank_beyond_exit_rank_sells_all(self):
        adapter = _StubAdapter({"000001.SZ": 1.0})
        policy = BatchedPolicy(name="ex", tranches=1, entry_band=1, exit_rank=1)
        strategy = BatchedOrderStrategy(adapter, policy)
        strategy.orders_for(trading_date=DAYS[0], signal_time=_signal_time(DAYS[0]),
                           account=_Account(), market=None)
        adapter._scores = {"000001.SZ": 1.0, "000002.SZ": 9.0}
        orders = strategy.orders_for(
            trading_date=DAYS[1], signal_time=_signal_time(DAYS[1]),
            account=_Account(cash=900_000.0, positions={"000001.SZ": 1500}), market=None)
        sells = [order for order in orders if order.side.value == "sell"]
        self.assertTrue(sells)
        self.assertEqual(sells[0].shares, 1500)

    def test_two_step_exit_sells_half_then_rest(self):
        adapter = _StubAdapter({"000001.SZ": 1.0})
        policy = BatchedPolicy(name="ex2", tranches=1, entry_band=1, exit_rank=1,
                               exit_tranches=2, exit_interval=2)
        strategy = BatchedOrderStrategy(adapter, policy)
        strategy.orders_for(trading_date=DAYS[0], signal_time=_signal_time(DAYS[0]),
                           account=_Account(), market=None)
        adapter._scores = {"000001.SZ": 1.0, "000002.SZ": 9.0}
        positions = {"000001.SZ": 1500}
        first = strategy.orders_for(
            trading_date=DAYS[1], signal_time=_signal_time(DAYS[1]),
            account=_Account(cash=0.0, positions=positions), market=None)
        sells = [order for order in first if order.side.value == "sell"]
        self.assertEqual(sells[0].shares, 700)  # 1500//2 向下取整手
        flat = strategy.orders_for(
            trading_date=DAYS[2], signal_time=_signal_time(DAYS[2]),
            account=_Account(cash=0.0, positions={"000001.SZ": 800}), market=None)
        self.assertEqual([order for order in flat if order.side.value == "sell"], [])
        rest = strategy.orders_for(
            trading_date=DAYS[3], signal_time=_signal_time(DAYS[3]),
            account=_Account(cash=0.0, positions={"000001.SZ": 800}), market=None)
        sells = [order for order in rest if order.side.value == "sell"]
        self.assertEqual(sells[0].shares, 800)


class TestHoldingsCap(unittest.TestCase):
    def test_episodes_never_exceed_max_holdings(self):
        scores = {f"{index:06d}.SZ": float(100 - index) for index in range(1, 15)}
        adapter = _StubAdapter(scores)
        policy = BatchedPolicy(name="cap", tranches=2, interval=1)
        strategy = BatchedOrderStrategy(adapter, policy)
        orders = strategy.orders_for(trading_date=DAYS[0],
                                     signal_time=_signal_time(DAYS[0]),
                                     account=_Account(), market=None)
        self.assertEqual(len(orders), MAX_HOLDINGS)

    def test_occupied_positions_count_against_cap(self):
        scores = {f"{index:06d}.SZ": float(100 - index) for index in range(1, 15)}
        adapter = _StubAdapter(scores)
        strategy = BatchedOrderStrategy(adapter, BatchedPolicy(name="cap2"))
        held = {f"{index:06d}.SZ": 100 for index in range(20, 26)}
        orders = strategy.orders_for(
            trading_date=DAYS[0], signal_time=_signal_time(DAYS[0]),
            account=_Account(positions=held), market=None)
        self.assertEqual(len(orders), 4)


class TestSnapshotHelpers(unittest.TestCase):
    def test_peak_and_violations(self):
        from types import SimpleNamespace

        def snapshot(day: str, count: int):
            positions = {f"{index:06d}.SZ": _Position(100) for index in range(count)}
            return SimpleNamespace(date=day, positions=positions)

        snapshots = [snapshot("2025-03-03", 3), snapshot("2025-03-04", 11),
                     snapshot("2025-03-05", 10)]
        self.assertEqual(peak_holdings(snapshots), 11)
        self.assertEqual(holdings_violations(snapshots), ["2025-03-04"])
        self.assertEqual(holdings_violations(snapshots, limit=11), [])


class TestEngineIntegration(unittest.TestCase):
    """真实 core 引擎小样本：持仓 ≤10、建仓分批真实成交、退出清仓。"""

    def test_synthetic_engine_respects_cap_and_batches(self):
        import numpy as np
        import pandas as pd
        from backtest_core.contracts.config import ExecutionConfig, PortfolioConfig
        from backtest_core.engine import run_account_backtest_from_orders

        from backtest.cnn_adapter.market import CnnMarketDataProvider
        from backtest.cnn_adapter.predictions import CnnPredictionAdapter

        days = [date(2025, 3, 3) + timedelta(days=offset) for offset in range(20)]
        days = [day for day in days if day.weekday() < 5][:15]
        codes = [f"{index:06d}.SZ" for index in range(1, 13)]
        rows, exp, true, dates_arr, code_arr = [], [], [], [], []
        for code_index, code in enumerate(codes):
            for day_index, day in enumerate(days):
                price = 10.0 + code_index * 0.1 + day_index * 0.01
                rows.append({"code": code, "kline_time": pd.Timestamp(day), "open": price,
                             "high": price * 1.001, "low": price * 0.999, "close": price,
                             "volume": 5_000_000.0, "amount": 5_000_000.0 * price,
                             "is_trading": True})
                exp.append(float(100 - code_index))
                true.append(0.001)
                dates_arr.append(pd.Timestamp(day).date().isoformat())
                code_arr.append(code)
        with tempfile.TemporaryDirectory() as tmp:
            parquet = f"{tmp}/mini.parquet"
            pd.DataFrame(rows).to_parquet(parquet, index=False)
            adapter = CnnPredictionAdapter(
                {"exp_ret": np.asarray(exp), "true_ret": np.asarray(true),
                 "dates": np.asarray(dates_arr, dtype="datetime64[D]"),
                 "codes": np.asarray(code_arr)},
                model_name="cnn_transformer", checkpoint="mini.pth",
                bins_version="BINS52_v1", eval_script_version="test@v1")
            strategy = BatchedOrderStrategy(adapter, BatchedPolicy(name="it", tranches=3))
            result = run_account_backtest_from_orders(
                dates=days, execution_calendar=days, signal_dates=days,
                strategy=strategy, market=CnnMarketDataProvider(parquet),
                execution_config=ExecutionConfig(final_liquidation="force"),
                portfolio_config=PortfolioConfig(top_n=10, lot_size=100),
                run_id="test_batched", model_id="cnn_transformer",
                initial_capital=1_000_000.0)
        self.assertLessEqual(peak_holdings(result.account_snapshots), MAX_HOLDINGS)
        self.assertEqual(holdings_violations(result.account_snapshots), [])
        self.assertEqual(len(result.account_snapshots), len(days))
        # 3 批等分：至少 3 个不同的信号日产生买单
        buy_days = {event.signal_time.date() for event in result.trades
                    if event.side.value == "buy" and event.shares > 0}
        self.assertGreaterEqual(len(buy_days), 3)
        # 尾日强制清仓后无残留
        last = result.account_snapshots[-1]
        self.assertFalse([code for code, position in last.positions.items() if position.shares > 0])


if __name__ == "__main__":
    unittest.main()
