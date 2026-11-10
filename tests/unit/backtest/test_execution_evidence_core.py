"""真实 core 引擎小夹具：零手 / 涨停锁定 / 容量截断的成交证据两层对账。

为什么必须用真实 core：mock 回报 ID 会让「非成交事件没有 ``order_id``」这一关键事实
消失（``account_runner`` 只给 ``FILLED``/``FORCED_EXIT`` 补 id），从而掩盖层 2 的真正
约束。本夹具在合成行情（25 个交易日、2 只股票）上跑真实引擎，覆盖：

- 零手：``cash_amount`` 折算整手后为 0 → ``SKIPPED(ZERO_LOT)``；
- 涨停锁定：执行日 bar ``limit_up=True`` + ``limit_up_policy="lock"`` → ``LOCKED``；
- 容量截断：订单金额远超 ADV20 → ``FILLED``（实际量）+ ``SKIPPED(CAPACITY_EXCEEDED)``，
  订单裁决 ``PARTIAL``。

每条都验证：
1. 层 1（ledger ↔ ``OrderResult``）按 ``order_id`` 一对一通过；
2. 层 2（``trades_raw`` ↔ ``ResultStore parquet``）完整记录多重集通过；
3. 非成交事件在 raw 里**没有** ``order_id``，仍能进入层 2 比对。
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

from backtest_core.contracts import (
    EventStatus,
    ExecutionConfig,
    OrderIntent,
    OrderStatus,
    PortfolioConfig,
    Side,
)
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.io import ResultStore
from backtest_core.testing import SyntheticMarketProvider, build_market, make_bar

from backtest.cnn_adapter.execution_ledger import (
    ExecutionLedgerObserver,
    compare_trade_events,
    load_ledger,
    load_raw_trades,
    verify_ledger,
    write_raw_trades,
)

RUN_ID = "evidence_core"
MODEL_ID = "cnn_transformer"
INITIAL_CAPITAL = 1_000_000.0


class _ScriptedStrategy:
    """按日期返回固定订单；不发单的日期返回空元组。"""

    def __init__(self, entries: dict[date, tuple[OrderIntent, ...]]) -> None:
        self._entries = entries

    def orders_for(self, *, trading_date, signal_time, account, market):
        del signal_time, account, market
        return self._entries.get(trading_date, ())


def _calendar(count: int = 25) -> list[date]:
    return list(build_market("AAA", trading_days=count).trading_dates("AAA"))


def _run(*, entries: dict[date, tuple[OrderIntent, ...]], market, execution_config=None,
         ledger_path: Path, raw_path: Path):
    """真实 core 引擎 + ledger observer；返回 (result, store_dir)。"""
    days = _calendar()
    strategy = _ScriptedStrategy(entries)
    with ExecutionLedgerObserver(ledger_path) as observer:
        result = run_account_backtest_from_orders(
            dates=days, execution_calendar=days, signal_dates=days,
            strategy=strategy, market=market,
            execution_config=execution_config or ExecutionConfig(final_liquidation="mark"),
            portfolio_config=PortfolioConfig(top_n=10, lot_size=100),
            run_id=RUN_ID, model_id=MODEL_ID, initial_capital=INITIAL_CAPITAL,
            observer=observer,
        )
    write_raw_trades(raw_path, result.trades)
    return result


class _EvidenceCoreBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ledger_path = self.root / "ledger.jsonl"
        self.raw_path = self.root / "trades_raw.jsonl"
        self.store_dir = self.root / "store"
        self.days = _calendar()

    def _assert_two_layers(self, result) -> None:
        ResultStore(self.store_dir).write(result, _manifest_like(result))
        layer1 = verify_ledger(self.ledger_path, expected_trades=result.order_results)
        self.assertTrue(layer1.ok, layer1.errors)
        layer2 = compare_trade_events(self.raw_path, self.store_dir)
        self.assertTrue(layer2.ok, layer2.errors)
        self.assertEqual(layer2.raw_count, len(result.trades))
        self.assertEqual(layer2.parquet_count, len(result.trades))


def _manifest_like(result):
    """用 core 结果自带 provenance 拼最小 RunManifest（只为本测试写 parquet）。"""
    from backtest_core.contracts.result import MetricMethodology
    from backtest_core.io import RunManifest

    created_at = __import__("datetime").datetime.now(__import__("datetime").UTC)
    return RunManifest(
        schema_version=result.schema_version, engine_version=result.engine_version,
        policy_version=result.policy_version, run_id=result.run_id,
        model_id=result.model_id, config_hash="evidence-core-fixture",
        data_fingerprint="synthetic-mini", methodology=result.methodology or MetricMethodology(),
        created_at=created_at, trades_location=result.provenance.get("trades_location", "result"),
    )


class TestZeroLot(_EvidenceCoreBase):
    """零手：``cash_amount`` 折算整手为 0 → ``SKIPPED(ZERO_LOT)``，无 order_id。"""

    def test_zero_lot_skipped_event_reconciles(self):
        execution_day = self.days[5]
        market = build_market("AAA", trading_days=25, base_amount=100_000_000.0)
        result = _run(
            entries={execution_day: (OrderIntent(instrument_id="AAA", side=Side.BUY,
                                                 cash_amount=1.0),)},
            market=market, ledger_path=self.ledger_path, raw_path=self.raw_path)

        raw = load_raw_trades(self.raw_path)
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]["status"], EventStatus.SKIPPED.value)
        self.assertEqual(raw[0]["reason"], "zero_lot")
        self.assertIsNone(raw[0]["order_id"])
        self.assertEqual(raw[0]["shares"], 0)

        self.assertEqual(len(result.order_results), 1)
        self.assertIs(result.order_results[0].status, OrderStatus.REJECTED)
        self._assert_two_layers(result)

        verification = verify_ledger(self.ledger_path, expected_trades=result.order_results)
        self.assertEqual(verification.order_alignment["aligned"], 1)


class TestLimitUpLocked(_EvidenceCoreBase):
    """涨停锁定：执行日 bar ``limit_up`` + ``limit_up_policy="lock"`` → ``LOCKED``。"""

    def test_limit_up_locked_event_reconciles(self):
        signal_day = self.days[5]
        execution_day = self.days[6]
        base = build_market("AAA", trading_days=25, base_amount=100_000_000.0)
        bars = list(base.bars_for("AAA"))
        index = bars.index(next(bar for bar in bars if bar.trading_date == execution_day))
        bars[index] = make_bar("AAA", execution_day, close=bars[index].close,
                               open_=bars[index].open, high=bars[index].high,
                               low=bars[index].low, volume=bars[index].volume,
                               amount=bars[index].amount, limit_up=True)
        market = SyntheticMarketProvider(bars)
        result = _run(
            entries={signal_day: (OrderIntent(instrument_id="AAA", side=Side.BUY,
                                              shares=100),)},
            market=market, execution_config=ExecutionConfig(final_liquidation="mark",
                                                            limit_up_policy="lock"),
            ledger_path=self.ledger_path, raw_path=self.raw_path)

        raw = load_raw_trades(self.raw_path)
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]["status"], EventStatus.LOCKED.value)
        self.assertEqual(raw[0]["reason"], "limit_up")
        self.assertIsNone(raw[0]["order_id"])

        self.assertIs(result.order_results[0].status, OrderStatus.REJECTED)
        self._assert_two_layers(result)


class TestCapacityPartial(_EvidenceCoreBase):
    """容量截断：订单金额远超 ADV20 → ``FILLED`` + ``SKIPPED(CAPACITY_EXCEEDED)``，PARTIAL。"""

    def test_capacity_partial_event_reconciles(self):
        signal_day = self.days[22]
        # 薄盘 + 低价：ADV20=10,000 元、p_cap=0.10 → 容量上限 1,000 元 ≈ 1,000 股
        # （base_price=1.0），请求 5,000 元必然被截断但仍能成交整数手。
        market = build_market("AAA", trading_days=25, base_price=1.0, base_amount=10_000.0)
        result = _run(
            entries={signal_day: (OrderIntent(instrument_id="AAA", side=Side.BUY,
                                              cash_amount=5_000.0),)},
            market=market, ledger_path=self.ledger_path, raw_path=self.raw_path)

        raw = load_raw_trades(self.raw_path)
        statuses = [row["status"] for row in raw]
        self.assertEqual(statuses.count(EventStatus.FILLED.value), 1)
        self.assertEqual(statuses.count(EventStatus.SKIPPED.value), 1)
        filled = next(row for row in raw if row["status"] == EventStatus.FILLED.value)
        capacity = next(row for row in raw if row["reason"] == "capacity_exceeded")
        self.assertGreater(filled["shares"], 0)
        self.assertEqual(capacity["shares"], 0)
        # 容量余量事件没有 order_id（core 只给成交事件补 id）
        self.assertIsNone(capacity["order_id"])

        self.assertIs(result.order_results[0].status, OrderStatus.PARTIAL)
        self.assertEqual(result.order_results[0].filled_shares, filled["shares"])
        self._assert_two_layers(result)

        verification = verify_ledger(self.ledger_path, expected_trades=result.order_results)
        self.assertEqual(verification.order_alignment["shares_mismatch"], 0)
        self.assertEqual(verification.order_alignment["fees_mismatch"], 0)


class TestBuyThenSellRoundTrip(_EvidenceCoreBase):
    """真实 core 往返：买入（扣 amount+fees）→ 卖出（收 amount−fees），层 1/2 全过。

    专门覆盖净现金的方向性：core 的 ``apply_sell`` 是 ``amount - 三项费用``，
    与买入方向相反；只用 BUY 夹具无法发现按买入公式核对卖出产生的假阳性。
    """

    def test_real_core_buy_then_sell_reconciles_both_sides(self):
        buy_signal = self.days[5]
        sell_signal = self.days[10]
        market = build_market("AAA", trading_days=25, base_amount=100_000_000.0)
        result = _run(
            entries={
                buy_signal: (OrderIntent(instrument_id="AAA", side=Side.BUY, shares=500),),
                sell_signal: (OrderIntent(instrument_id="AAA", side=Side.SELL, shares=500),),
            },
            market=market, ledger_path=self.ledger_path, raw_path=self.raw_path)

        sides = [event.side for event in result.trades]
        self.assertIn(Side.BUY, sides)
        self.assertIn(Side.SELL, sides)
        buy = next(event for event in result.trades if event.side is Side.BUY)
        sell = next(event for event in result.trades if event.side is Side.SELL)
        # 卖出有印花税/过户费，费用必须非零才能触发方向性差异
        self.assertGreater(sell.commission + sell.stamp_tax + sell.transfer_fee, 0.0)

        self._assert_two_layers(result)
        verification = verify_ledger(self.ledger_path, expected_trades=result.order_results)
        self.assertEqual(verification.order_alignment["aligned"], 2)
        self.assertEqual(verification.order_alignment["cash_mismatch"], 0)
        self.assertEqual(verification.order_alignment["fill_detail_mismatch"], 0)

        # 用 ledger 里的真实 cash_delta 验证方向：买入为负、卖出为正，且等于净额
        sells = [row for row in load_ledger(self.ledger_path) if row["phase"] == "fill"
                 and row["trade"]["side"] == "sell"]
        buys = [row for row in load_ledger(self.ledger_path) if row["phase"] == "fill"
                and row["trade"]["side"] == "buy"]
        self.assertEqual(len(sells), 1)
        self.assertEqual(len(buys), 1)
        sell_fees = (sell.commission + sell.stamp_tax + sell.transfer_fee)
        self.assertAlmostEqual(sells[0]["cash_delta"], sell.amount - sell_fees, places=6)
        self.assertAlmostEqual(buys[0]["cash_delta"],
                               -(buy.amount + buy.commission + buy.stamp_tax + buy.transfer_fee),
                               places=6)


class TestMixedScenario(_EvidenceCoreBase):
    """同一折里同时出现三类事件：两层对账仍必须全部通过。"""

    def test_mixed_events_reconcile(self):
        execution_day = self.days[5]
        capacity_day = self.days[22]
        base = build_market("AAA", trading_days=25, base_amount=100_000_000.0)
        market = SyntheticMarketProvider(list(base.bars_for("AAA")))
        result = _run(
            entries={
                execution_day: (OrderIntent(instrument_id="AAA", side=Side.BUY,
                                            cash_amount=1.0),),
                capacity_day: (OrderIntent(instrument_id="AAA", side=Side.BUY,
                                           cash_amount=100_000.0),),
            },
            market=market, ledger_path=self.ledger_path, raw_path=self.raw_path)
        self.assertGreaterEqual(len(result.trades), 2)
        self._assert_two_layers(result)
        # 层 2 不依赖 order_id：raw 里既有有 id 的成交，也有无 id 的跳过
        raw = load_raw_trades(self.raw_path)
        self.assertTrue(any(row["order_id"] is None for row in raw))
        self.assertTrue(any(row["order_id"] is not None for row in raw))


if __name__ == "__main__":
    unittest.main()
