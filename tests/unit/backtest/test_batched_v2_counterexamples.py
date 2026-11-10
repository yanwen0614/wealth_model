"""分批 v2 的 C1–C5 反例契约（真实 core 夹具 + 真实策略调用，非占位）。

编号与设计 note「E. 验收门 → 第 7 条 · 五条契约测试」最终版一致（旧版曾是 C1–C4，
已作废）。每条对应一次已确认的设计错误；既有断言与夹具语义一律保留，
只在其后补实质验证（真实 core 引擎 / 真实 ``orders_for`` 调用）:

- C1 类型契约：策略回调内 ``account.positions[code].shares`` 可用（真实 core
  ``_AccountStateView`` → ``PositionSnapshot``）；观察者回调内 ``post_state.positions[code]``
  是数值，写成 ``.shares`` 必须 ``AttributeError``。
- C2 单批卖股数：``held=1500, locked=500``、``rank>exit_rank``、``exit_tranches=1``
  时请求必须是 **1500**（整单被 core 拒 ``LOCKED_POSITION``），不是 1000。
- C3 剩余目标扣减：``target_total=700``、已成交 300、当日 ``held=1200`` 时下一次 A 腿
  请求必须是 **400**；``target_total==0`` 当日直接进 B 腿且无 ``leg_a_completed_index``。
- C4 证据对账：同码同方向同开盘多张订单层 1 一对一通过、层 2 多重集相等；
  丢一条 TERMINAL 层 1 必须 FAIL；``pending`` 中无 ``OrderResult`` 的订单允许 0 条 TERMINAL。
- C5 层 2 证据来源：仅 FILL 事件（等价于「FILL + OrderResult」可得的信息）**无法**复现
  层 2；接上 ``result.trades`` 全记录后通过。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from backtest_core.contracts import (
    AccountState,
    CostConfig,
    EventStatus,
    ExecutionConfig,
    OrderIntent,
    PortfolioConfig,
    PositionSnapshot,
    ReasonCode,
    Side,
)
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.engine.account import apply_sell
from backtest_core.io import ResultStore
from backtest_core.policies.cost import AShareCostModel
from backtest_core.testing import build_market

from backtest.cnn_adapter.batched_v2 import (
    BatchedEpisodeBook,
    BatchedOrdersStrategy,
    BatchedPolicyV2,
    EpisodeState,
    HoldState,
    ZeroRequestKind,
    classify_zero_request,
)
from backtest.cnn_adapter.execution_ledger import (
    ExecutionLedgerObserver,
    compare_trade_events,
    load_ledger,
    verify_ledger,
    write_raw_trades,
)

RUN_ID = "batched_v2_contract"
MODEL_ID = "cnn_transformer"
INITIAL_CAPITAL = 1_000_000.0

FLAT_STATE = AccountState(cash=1_000.0, available_cash=1_000.0, positions={}, locked={},
                          cost={}, last_marks={})


# -- 真实 core 夹具 ---------------------------------------------------------


@dataclass(frozen=True)
class _Prediction:
    instrument_id: str
    value: float


class _FixedAdapter:
    """固定排名替身：``scores`` 越大名次越前。"""

    def __init__(self, scores: dict[str, float], days: tuple[date, ...]) -> None:
        self._scores = dict(scores)
        self._days = tuple(days)

    @property
    def available_dates(self) -> tuple[date, ...]:
        return self._days

    def predictions_for_date(self, trading_date: date) -> tuple[_Prediction, ...]:
        if trading_date not in self._days:
            return ()
        return tuple(_Prediction(code, score) for code, score in self._scores.items())


class _ViewPosition:
    """``AccountView.positions`` 条目（与 core ``PositionSnapshot`` 同形状）。"""

    def __init__(self, shares: int, price: float = 10.0) -> None:
        self.shares = shares
        self.cost = price
        self.price = price
        self.market_value = shares * price


class _AccountViewStub:
    """策略侧 ``AccountView`` 形状替身（positions 为对象，locked 为 int 映射）。"""

    def __init__(self, positions: dict[str, int], locked: dict[str, int] | None = None,
                 available_cash: float = 1_000_000.0) -> None:
        self.cash = available_cash
        self.available_cash = available_cash
        self.positions = {code: _ViewPosition(shares) for code, shares in positions.items()}
        self.locked = dict(locked or {})
        self.nav = available_cash


class _ScriptedStrategy:
    """按日期返回固定订单；可捕获真实 core 传入的 ``AccountView``。"""

    def __init__(self, entries: dict[date, tuple[OrderIntent, ...]]) -> None:
        self._entries = dict(entries)
        self.views: list[tuple[date, object]] = []

    def orders_for(self, *, trading_date, signal_time, account, market):
        del signal_time, market
        self.views.append((trading_date, account))
        return self._entries.get(trading_date, ())


class _CapturingObserver:
    def __init__(self) -> None:
        self.updates = []

    def on_update(self, update) -> None:
        self.updates.append(update)


def _calendar(count: int = 25) -> list[date]:
    return list(build_market("AAA", trading_days=count).trading_dates("AAA"))


def _cost_model() -> AShareCostModel:
    return AShareCostModel(CostConfig())


def _held_state(shares: int, locked: int = 0) -> AccountState:
    return AccountState(
        cash=100_000.0, available_cash=100_000.0, positions={"AAA": float(shares)},
        locked={"AAA": float(locked)} if locked else {}, cost={"AAA": 10.0},
        last_marks={"AAA": 10.0})


# -- C1 --------------------------------------------------------------------


class TestC1AccountViewSharesType(unittest.TestCase):
    """C1：两条回调路径的持仓形状不同，类型假设错误必须当场暴露。"""

    def test_observer_state_position_is_numeric_not_position_view(self):
        state = AccountState(cash=1_000.0, available_cash=1_000.0, positions={"AAA": 100.0},
                             locked={}, cost={"AAA": 10.0}, last_marks={"AAA": 10.0})
        # 观察者路径：post_state.positions[code] 是 float，`.shares` 必须 AttributeError
        with self.assertRaises(AttributeError):
            state.positions["AAA"].shares  # type: ignore[attr-defined]
        # 策略路径（AccountView）：position 对象有 shares 属性
        view_position = HoldState(code="AAA", known=True, holds=True, shares=100,
                                  locked_shares=0, sellable_shares=100)
        self.assertEqual(view_position.shares, 100)

        # 真实 core 双路径：策略回调拿到 AccountView（PositionSnapshot），
        # 观察者回调拿到 AccountState（数值），同一持仓两种形状。
        days = _calendar()
        entries = {days[5]: (OrderIntent(instrument_id="AAA", side=Side.BUY, shares=100),)}
        strategy = _ScriptedStrategy(entries)
        observer = _CapturingObserver()
        run_account_backtest_from_orders(
            dates=days, execution_calendar=days, signal_dates=days, strategy=strategy,
            market=build_market("AAA", trading_days=25, base_amount=100_000_000.0),
            execution_config=ExecutionConfig(final_liquidation="mark"),
            portfolio_config=PortfolioConfig(top_n=10, lot_size=100),
            run_id=RUN_ID, model_id=MODEL_ID, initial_capital=INITIAL_CAPITAL,
            observer=observer,
        )
        view_hits = [(day, view) for day, view in strategy.views
                     if "AAA" in view.positions]
        self.assertTrue(view_hits, "真实 core 未把持仓暴露给策略回调")
        _, view = view_hits[-1]
        position = view.positions["AAA"]
        self.assertIsInstance(position, PositionSnapshot)
        self.assertIsInstance(position.shares, int)
        self.assertEqual(position.shares, 100)
        # 观察者路径同一持仓是数值
        last_state = observer.updates[-1].post_state
        numeric = last_state.positions["AAA"]
        self.assertIsInstance(numeric, float)
        with self.assertRaises(AttributeError):
            numeric.shares  # type: ignore[attr-defined]
        self.assertEqual(int(numeric), position.shares)

        # 策略侧取值只能走 AccountView：数值条目必须显式失败，不得静默 int() 掉
        numeric_view = type("_NumericView", (), {"positions": {"AAA": 100.0}})()
        with self.assertRaises(TypeError):
            BatchedOrdersStrategy._held(numeric_view, "AAA")
        self.assertEqual(BatchedOrdersStrategy._held(view, "AAA"), 100)


# -- C2 --------------------------------------------------------------------


class TestC2ExitTrancheRequestedShares(unittest.TestCase):
    """C2：单批卖出的请求股数是**全部持仓**，不是可卖量（整单由 core 拒绝）。"""

    def test_single_exit_tranche_requests_all_held_shares(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        book = BatchedEpisodeBook()
        book.open_episode("AAA", initial_hold=HoldState(
            code="AAA", known=True, holds=True, shares=1_500, locked_shares=500,
            sellable_shares=1_000))
        self.assertTrue(book.hold_state("AAA").holds)
        self.assertEqual(episode.tranches_filled, 0)

        # 真实策略调用：rank(600) > exit_rank(20)、exit_tranches=1 → 请求全部 held
        days = (date(2026, 3, 2),)
        adapter = _FixedAdapter({"AAA": 1.0, "ZZZ": 2.0}, days)
        policy = BatchedPolicyV2(tranches=1, exit_tranches=1, exit_rank=1, entry_band=1)
        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        account = _AccountViewStub({"AAA": 1_500}, {"AAA": 500})
        orders = strategy.orders_for(trading_date=days[0],
                                     signal_time=datetime(2026, 3, 2, 15, 0, tzinfo=UTC),
                                     account=account, market=None)
        sells = [order for order in orders if order.side is Side.SELL]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].shares, 1_500)
        self.assertNotEqual(sells[0].shares, 1_000)

        # 真实 core 账户层：1500 > sellable 1000 → 整单 rejected(LOCKED_POSITION)
        locked_state = _held_state(1_500, 500)
        rejected = apply_sell(locked_state, "AAA", 1_500, 10.0, _cost_model(), lot_size=100)
        self.assertFalse(rejected.filled)
        self.assertIs(rejected.reason, ReasonCode.LOCKED_POSITION)
        self.assertEqual(rejected.shares, 0)
        # 反事实：若改发 1000（可卖量）就会成交，与基线行为不同
        filled = apply_sell(locked_state, "AAA", 1_000, 10.0, _cost_model(), lot_size=100)
        self.assertTrue(filled.filled)
        self.assertEqual(filled.shares, 1_000)


# -- C3 --------------------------------------------------------------------


class TestC3RemainingTargetDeduction(unittest.TestCase):
    """C3：A 腿剩余目标 = ``target_total - filled_a``，不重复请求全额。"""

    def test_next_request_subtracts_already_filled_shares(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=700)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 300, order_id="o1")
        # 剩余应为 700 - 300 = 400（当日 held=1200）
        self.assertEqual(episode.target_shares - episode.filled_shares, 400)
        self.assertIs(classify_zero_request(episode, HoldState(
            code="AAA", known=True, holds=True, shares=1_200, locked_shares=0,
            sellable_shares=1_200)).kind, ZeroRequestKind.WAIT)

        # 真实 orders_for：exit_tranches=2 冻结 A 腿 700（held=1500），已成交 300 → 请求 400
        days = (date(2026, 3, 2),)
        adapter = _FixedAdapter({"AAA": 1.0, "ZZZ": 2.0}, days)
        policy = BatchedPolicyV2(tranches=1, exit_tranches=2, exit_interval=3,
                                 exit_rank=1, entry_band=1)
        book = BatchedEpisodeBook()
        target = book.open_episode("AAA", episode_id="AAA#1")
        target.start_index = 0
        target.begin_exit(index=0, held=1_500, tranches=2, lot_size=100)
        self.assertEqual(target.exit_leg_a_target, 700)
        book.note_exit_issue("AAA", "aaa:exit:0", 0)
        book.on_exit_fill(order_id="aaa:exit:0", fill_id="aaa:exit:0:fill:1", shares=300)
        book.on_exit_terminal("aaa:exit:0", "partial")
        self.assertEqual(target.exit_filled_shares, 300)

        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        orders = strategy.orders_for(trading_date=days[0],
                                     signal_time=datetime(2026, 3, 2, 15, 0, tzinfo=UTC),
                                     account=_AccountViewStub({"AAA": 1_200}), market=None)
        sells = [order for order in orders if order.side is Side.SELL]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].shares, 400)
        self.assertNotEqual(sells[0].shares, 700)

        # 多次重试后 filled_a 不超过 target_total
        filled = target.exit_filled_shares
        for _ in range(5):
            remaining = target.exit_leg_a_target - filled
            request = (remaining // policy.lot_size) * policy.lot_size
            if request <= 0:
                break
            filled += request
            self.assertLessEqual(filled, target.exit_leg_a_target)

        # target_total == 0：当日直接进 B 腿，且不设 leg_a_completed_index
        tiny_book = BatchedEpisodeBook()
        tiny = tiny_book.open_episode("AAA", episode_id="AAA#1")
        tiny.start_index = 0
        tiny.begin_exit(index=0, held=100, tranches=2, lot_size=100)
        self.assertEqual(tiny.exit_leg_a_target, 0)
        tiny_strategy = BatchedOrdersStrategy(adapter, policy, book=tiny_book)
        tiny_orders = tiny_strategy.orders_for(
            trading_date=days[0], signal_time=datetime(2026, 3, 2, 15, 0, tzinfo=UTC),
            account=_AccountViewStub({"AAA": 100}), market=None)
        tiny_sells = [order for order in tiny_orders if order.side is Side.SELL]
        self.assertEqual(len(tiny_sells), 1)
        self.assertEqual(tiny_sells[0].shares, 100)
        self.assertIsNone(tiny.exit_leg_a_completed_index)


# -- C4 --------------------------------------------------------------------


class TestC4EvidenceReconciliation(unittest.TestCase):
    """C4：层 1 一对一对账 + 层 2 多重集，且必须能发现「丢 TERMINAL」与允许 pending。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ledger_path = self.root / "ledger.jsonl"
        self.raw_path = self.root / "trades_raw.jsonl"
        self.store_dir = self.root / "store"
        self.days = _calendar()

    def _run(self, *, entries, stop_after_close=None, evaluation_end=None):
        strategy = _ScriptedStrategy(entries)
        with ExecutionLedgerObserver(self.ledger_path) as observer:
            result = run_account_backtest_from_orders(
                dates=self.days, execution_calendar=self.days, signal_dates=self.days,
                strategy=strategy,
                market=build_market("AAA", trading_days=25, base_amount=100_000_000.0),
                execution_config=ExecutionConfig(final_liquidation="mark"),
                portfolio_config=PortfolioConfig(top_n=10, lot_size=100),
                run_id=RUN_ID, model_id=MODEL_ID, initial_capital=INITIAL_CAPITAL,
                observer=observer, stop_after_close=stop_after_close,
                evaluation_end=evaluation_end)
        return result

    def _write_store(self, result) -> None:
        from backtest_core.contracts.result import MetricMethodology
        from backtest_core.io import RunManifest

        ResultStore(self.store_dir).write(result, RunManifest(
            schema_version=result.schema_version, engine_version=result.engine_version,
            policy_version=result.policy_version, run_id=result.run_id,
            model_id=result.model_id, config_hash="batched-v2-contract",
            data_fingerprint="synthetic-mini",
            methodology=result.methodology or MetricMethodology(),
            created_at=datetime.now(__import__("datetime").UTC),
            trades_location=result.provenance.get("trades_location", "result")))

    def test_same_code_same_side_multiple_orders_and_missing_terminal(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        book.note_issue("AAA", "o1", 0)
        book.note_issue("AAA", "o2", 1)
        book.on_terminal("o1", "filled")
        self.assertIsNotNone(book.episode("AAA"))
        self.assertFalse(FLAT_STATE.positions)

        # 真实 core：同一 code 同一方向同一开盘两张订单
        signal_day = self.days[5]
        result = self._run(entries={signal_day: (
            OrderIntent(instrument_id="AAA", side=Side.BUY, shares=100),
            OrderIntent(instrument_id="AAA", side=Side.BUY, shares=200),
        )})
        buys = [trade for trade in result.trades
                if trade.side is Side.BUY and trade.status is EventStatus.FILLED]
        self.assertEqual(len(buys), 2)
        self.assertEqual(buys[0].execution_time, buys[1].execution_time)
        self.assertEqual(len(result.order_results), 2)

        # 层 1 一对一对账通过
        layer1 = verify_ledger(self.ledger_path, expected_trades=result.order_results)
        self.assertTrue(layer1.ok, layer1.errors)
        self.assertEqual(layer1.order_alignment["aligned"], 2)

        # 层 2 完整记录多重集相等（同码同向同开盘 → 不能用三元组唯一化）
        write_raw_trades(self.raw_path, result.trades)
        self._write_store(result)
        layer2 = compare_trade_events(self.raw_path, self.store_dir)
        self.assertTrue(layer2.ok, layer2.errors)
        self.assertEqual(layer2.raw_count, len(result.trades))

        # 故意丢失一条 TERMINAL → 层 1 必须 FAIL
        rows = load_ledger(self.ledger_path)
        terminal_index = next(index for index, row in enumerate(rows)
                              if row["phase"] == "terminal")
        del rows[terminal_index]
        tampered = self.root / "ledger_missing_terminal.jsonl"
        tampered.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8")
        broken = verify_ledger(tampered, expected_trades=result.order_results)
        self.assertFalse(broken.ok)
        self.assertTrue(any("no TERMINAL event" in error for error in broken.errors),
                        broken.errors)

    def test_pending_order_without_order_result_allows_zero_terminal(self):
        # 尾日订单只排程不执行：provenance.pending_orders 有记录、无 OrderResult、无 TERMINAL
        stop_day = self.days[6]
        result = self._run(
            entries={
                self.days[4]: (OrderIntent(instrument_id="AAA", side=Side.BUY, shares=100),),
                stop_day: (OrderIntent(instrument_id="AAA", side=Side.BUY, shares=100),),
            },
            stop_after_close=stop_day, evaluation_end=stop_day)
        pending = json.loads(result.provenance["pending_orders"])
        self.assertEqual(len(pending), 1)
        pending_id = pending[0]["order_id"]
        self.assertTrue(pending_id)
        self.assertNotIn(pending_id, {item.order.order_id for item in result.order_results})
        rows = load_ledger(self.ledger_path)
        self.assertFalse([row for row in rows
                          if row["order_id"] == pending_id and row["phase"] == "terminal"])
        verification = verify_ledger(self.ledger_path, expected_trades=result.order_results)
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.order_alignment["aligned"], 1)


# -- C5 --------------------------------------------------------------------


class TestC5Layer2EvidenceSource(unittest.TestCase):
    """C5：必须证明「仅 FILL + OrderResult」的数据不足以通过层 2。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ledger_path = self.root / "ledger.jsonl"
        self.store_dir = self.root / "store"
        self.days = _calendar()

    def test_fill_only_evidence_cannot_reproduce_layer2(self):
        skipped_reason = "zero_lot"
        self.assertEqual(skipped_reason, "zero_lot")

        # 真实 core：一个零手买单（SKIPPED，无 order_id）+ 一个正常成交买单
        market = build_market("AAA", trading_days=25, base_amount=100_000_000.0)
        with ExecutionLedgerObserver(self.ledger_path) as observer:
            result = run_account_backtest_from_orders(
                dates=self.days, execution_calendar=self.days, signal_dates=self.days,
                strategy=_ScriptedStrategy({self.days[5]: (
                    OrderIntent(instrument_id="AAA", side=Side.BUY, cash_amount=1.0),
                    OrderIntent(instrument_id="AAA", side=Side.BUY, shares=100),
                )}),
                market=market,
                execution_config=ExecutionConfig(final_liquidation="mark"),
                portfolio_config=PortfolioConfig(top_n=10, lot_size=100),
                run_id=RUN_ID, model_id=MODEL_ID, initial_capital=INITIAL_CAPITAL,
                observer=observer)
        from backtest_core.contracts.result import MetricMethodology
        from backtest_core.io import RunManifest

        ResultStore(self.store_dir).write(result, RunManifest(
            schema_version=result.schema_version, engine_version=result.engine_version,
            policy_version=result.policy_version, run_id=result.run_id,
            model_id=result.model_id, config_hash="batched-v2-c5",
            data_fingerprint="synthetic-mini",
            methodology=result.methodology or MetricMethodology(),
            created_at=datetime.now(__import__("datetime").UTC),
            trades_location=result.provenance.get("trades_location", "result")))
        statuses = [trade.status for trade in result.trades]
        self.assertIn(EventStatus.SKIPPED, statuses)
        non_fill = [trade for trade in result.trades if trade.status is not EventStatus.FILLED]
        self.assertTrue(non_fill)
        self.assertTrue(all(trade.order_id is None for trade in non_fill))

        # 数据源不足：只用 FILL 事件（= FILL + OrderResult 可得的信息）→ 层 2 失败
        fill_only_path = self.root / "trades_fill_only.jsonl"
        write_raw_trades(fill_only_path,
                         [trade for trade in result.trades
                          if trade.status is EventStatus.FILLED])
        broken = compare_trade_events(fill_only_path, self.store_dir)
        self.assertFalse(broken.ok)
        self.assertGreater(broken.parquet_only, 0)
        self.assertTrue(any("zero_lot" in error or "skipped" in error
                            for error in broken.errors), broken.errors)

        # 接上 result.trades 全记录（含 SKIPPED）→ 层 2 通过
        full_path = self.root / "trades_full.jsonl"
        write_raw_trades(full_path, result.trades)
        full = compare_trade_events(full_path, self.store_dir)
        self.assertTrue(full.ok, full.errors)
        self.assertEqual(full.raw_count, len(result.trades))
        self.assertEqual(full.parquet_count, len(result.trades))


if __name__ == "__main__":
    unittest.main()
