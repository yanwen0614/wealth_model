"""账户收益口径拆解单测：账面 NAV、现金、已实现损益、陈旧估值与退市资产。

全部用 ``AccountSnapshot``/``TradeEvent`` 合成夹具，不读盘、不跑引擎：
语义模块是纯报告层，必须能在快照上独立复算。
"""

from __future__ import annotations

import unittest
from datetime import UTC, date, datetime
from types import SimpleNamespace

from backtest_core.contracts.account import AccountSnapshot, PositionSnapshot
from backtest_core.contracts.enums import EventStatus, Side
from backtest_core.contracts.events import TradeEvent

from backtest.cnn_adapter.account_semantics import (
    build_account_semantics,
    realized_pnl_from_trades,
)

_SIGNAL = datetime(2025, 3, 3, 15, 0, tzinfo=UTC)
_EXEC_1 = datetime(2025, 3, 4, 1, 30, tzinfo=UTC)
_EXEC_2 = datetime(2025, 3, 6, 1, 30, tzinfo=UTC)
_DAY_1 = date(2025, 3, 3)
_DAY_2 = date(2025, 3, 4)
_DAY_3 = date(2025, 3, 6)


def _trade(side: Side, shares: int, price: float, *, when: datetime,
           fees: float = 0.0) -> TradeEvent:
    amount = shares * price
    return TradeEvent(
        signal_time=_SIGNAL, execution_time=when, instrument_id="A.SZ", side=side,
        shares=shares, base_price=price, execution_price=price, amount=amount,
        commission=fees, stamp_tax=0.0, transfer_fee=0.0, slippage_cost=0.0,
        participation=None, status=EventStatus.FILLED, reason=None,
    )


def _snapshot(day: date, *, cash: float, positions: dict[str, PositionSnapshot],
              nav: float) -> AccountSnapshot:
    return AccountSnapshot(date=day, cash=cash, positions=positions, nav=nav)


class _Market:
    """最小行情：``bars[(code, day)] = close``，缺失即停牌/退市。"""

    def __init__(self, bars: dict[tuple[str, date], float]) -> None:
        self._bars = bars

    def get_bar(self, code: str, day: date):
        close = self._bars.get((code, day))
        if close is None:
            return None
        return SimpleNamespace(close=close, is_trading=True)


class RealizedPnlTest(unittest.TestCase):
    def _position_snapshot(self, day: date, *, cost: float, shares: int = 100,
                           cash: float = 9_000.0) -> AccountSnapshot:
        price = cost
        return _snapshot(day, cash=cash, positions={
            "A.SZ": PositionSnapshot(shares=shares, cost=cost, price=price,
                                     market_value=shares * price),
        }, nav=cash + shares * price)

    def test_round_trip_realized_pnl_uses_snapshot_cost_and_fees(self) -> None:
        prior = self._position_snapshot(_DAY_2, cost=10.05)
        trades = (_trade(Side.SELL, 100, 12.0, when=_EXEC_2, fees=6.0),)
        replay = realized_pnl_from_trades(trades, [prior])
        # (12 − 10.05) × 100 − 6 费 = 189
        self.assertAlmostEqual(replay.realized_pnl, 189.0)
        self.assertAlmostEqual(replay.trade_fees, 6.0)
        self.assertEqual(replay.resolved_sells, 1)
        self.assertEqual(replay.unresolved_sells, 0)

    def test_sell_without_prior_snapshot_is_counted_not_zero_cost(self) -> None:
        trades = (_trade(Side.SELL, 100, 12.0, when=_EXEC_1, fees=6.0),)
        replay = realized_pnl_from_trades(trades, [])
        self.assertAlmostEqual(replay.realized_pnl, 0.0)
        self.assertEqual(replay.unresolved_sells, 1)
        self.assertEqual(replay.resolved_sells, 0)

    def test_segment_start_filters_reporting_but_keeps_true_basis(self) -> None:
        prior = self._position_snapshot(_DAY_2, cost=10.0)
        trades = (
            _trade(Side.SELL, 100, 11.0, when=_EXEC_1),
            _trade(Side.SELL, 100, 12.0, when=_EXEC_2),
        )
        replay = realized_pnl_from_trades(trades, [prior], start_date=_DAY_2)
        self.assertAlmostEqual(replay.realized_pnl, 200.0)
        self.assertEqual(replay.resolved_sells, 1)


class BuildSemanticsTest(unittest.TestCase):
    def _snapshots(self) -> list[AccountSnapshot]:
        day1 = _snapshot(_DAY_2, cash=9_000.0, positions={
            "A.SZ": PositionSnapshot(shares=100, cost=10.0, price=10.0, market_value=1_000.0),
        }, nav=10_000.0)
        day2 = _snapshot(_DAY_3, cash=9_000.0, positions={
            "A.SZ": PositionSnapshot(shares=100, cost=10.0, price=12.0, market_value=1_200.0),
        }, nav=10_200.0)
        return [day1, day2]

    def test_nav_return_is_marked_total_and_cash_gap_is_labelled(self) -> None:
        payload = build_account_semantics(
            self._snapshots(), initial_capital=10_000.0, trades=(
                _trade(Side.BUY, 100, 10.0, when=_EXEC_1),
            ),
        )
        self.assertEqual(payload["basis"], "nav_marked")
        self.assertAlmostEqual(payload["nav_total_return"], 0.02)
        self.assertAlmostEqual(payload["cash_only_total_return"], -0.10)
        self.assertAlmostEqual(payload["book_vs_cash_gap_pp"], 12.0)
        self.assertAlmostEqual(payload["realized_pnl"], 0.0)
        self.assertAlmostEqual(payload["unrealized_market_value"], 1_200.0)
        self.assertAlmostEqual(payload["cash_balance"], 9_000.0)
        self.assertFalse(payload["residual_is_cash"])
        self.assertIn("正确账面总收益", payload["valuation_note"])

    def test_realized_pnl_uses_basis_snapshots_for_segment(self) -> None:
        snapshots = self._snapshots()
        later = _snapshot(_DAY_3, cash=11_000.0, positions={}, nav=11_000.0)
        payload = build_account_semantics(
            [later], initial_capital=10_000.0,
            trades=(_trade(Side.SELL, 100, 12.0, when=_EXEC_2, fees=0.0),),
            basis_snapshots=snapshots + [later],
            segment_start=_DAY_2, nav_baseline=10_200.0,
        )
        # 成本 10.0 → (12 − 10) × 100 = 200；nav_baseline 决定收益分母
        self.assertAlmostEqual(payload["realized_pnl"], 200.0)
        self.assertAlmostEqual(payload["nav_total_return"], 11_000.0 / 10_200.0 - 1.0)

    def test_same_day_close_marked_not_stale(self) -> None:
        market = _Market({("A.SZ", _DAY_2): 10.0, ("A.SZ", _DAY_3): 12.0})
        payload = build_account_semantics(
            self._snapshots(), initial_capital=10_000.0, market=market,
            calendar=[_DAY_2, _DAY_3],
        )
        self.assertEqual(payload["stale_mark_count"], 0)
        self.assertEqual(payload["delisted_or_suspended_count"], 0)
        self.assertEqual(payload["residual_positions"][0]["valuation_status"], "same_day_close")

    def test_stale_mark_reports_days_and_delisted_bucket(self) -> None:
        # 估值日 2025-03-06 停牌，最近有效收盘在 2025-03-04（2 个交易日前）
        market = _Market({("A.SZ", _DAY_2): 10.0})
        calendar = [date(2025, 3, 3), _DAY_2, date(2025, 3, 5), _DAY_3]
        payload = build_account_semantics(
            self._snapshots(), initial_capital=10_000.0, market=market, calendar=calendar,
        )
        self.assertEqual(payload["stale_mark_count"], 1)
        stale = payload["stale_marks"][0]
        self.assertEqual(stale["code"], "A.SZ")
        self.assertEqual(stale["days_stale"], 2)
        self.assertEqual(payload["delisted_or_suspended_count"], 1)
        self.assertEqual(payload["delisted_or_suspended"][0]["reason"], "price_fallback")

    def test_missing_mark_position_is_excluded_not_zero_valued(self) -> None:
        day = _snapshot(_DAY_3, cash=9_000.0, positions={
            "A.SZ": PositionSnapshot(shares=100, cost=10.0, price=None, market_value=None),
        }, nav=9_000.0)
        payload = build_account_semantics([day], initial_capital=10_000.0)
        self.assertEqual(payload["missing_marks"][0]["valuation_status"],
                         "missing_mark_excluded_from_nav")
        self.assertIsNone(payload["missing_marks"][0]["market_value"])
        self.assertEqual(payload["unrealized_market_value"], 0.0)

    def test_empty_snapshots_returns_explicit_placeholder(self) -> None:
        payload = build_account_semantics([], initial_capital=1_000.0)
        self.assertEqual(payload["valuation_policy"], "no_snapshots")
        self.assertNotIn("nav_total_return", payload)


if __name__ == "__main__":
    unittest.main()
