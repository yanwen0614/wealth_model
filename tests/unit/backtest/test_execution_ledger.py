"""执行反馈证据骨架测试：observer 扇出 / ledger 去重与重放 / 原始 TradeEvent 落盘。

覆盖点（设计依据 ``docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md``）：
- ``CompositeObserver`` 顺序扇出，任一 observer 抛错整体失败（不吞异常）；
- ``ExecutionLedgerObserver`` 按 ``(event_id, sequence_no)`` 去重，SNAPSHOT
  （order_id/fill_id 均为 None）**不能**被去重吞掉；FILL 另按 ``fill_id`` 去重；
- ``load_ledger`` → ``verify_ledger`` 校验 sequence_no 连续、event_id 唯一；
- ``trades_raw.jsonl`` 保存 ``TradeEvent`` 全字段（含 skipped/locked 拒绝状态）；
- ``run_cnn_backtest`` 旧路径（不传新参数）观察者仍是原 ``ExecutionOccupancy``。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, date, datetime, time
from pathlib import Path
from unittest import mock

from backtest_core.contracts import (
    AccountState,
    EventStatus,
    ExecutionPhase,
    ExecutionUpdate,
    ReasonCode,
    Side,
    TradeEvent,
)

from backtest.cnn_adapter.execution_ledger import (
    CompositeObserver,
    ExecutionLedgerObserver,
    compare_trade_events,
    load_ledger,
    load_raw_trades,
    raw_trade_record,
    verify_ledger,
    write_raw_trades,
)
from backtest.cnn_adapter.occupancy import ExecutionOccupancy

DAY = date(2026, 3, 2)


def _state(cash: float = 1_000.0, positions: dict[str, float] | None = None,
           locked: dict[str, float] | None = None) -> AccountState:
    positions = dict(positions or {})
    return AccountState(
        cash=cash, available_cash=cash, positions=positions,
        locked=dict(locked or {}), cost={code: 10.0 for code in positions},
        last_marks={code: 10.0 for code in positions},
    )


def _trade(*, status: EventStatus = EventStatus.FILLED, side: Side = Side.BUY,
           shares: int = 100, fill_id: str | None = "f1",
           order_id: str | None = "o1", reason: ReasonCode | None = None,
           price: float | None = 10.0, amount: float = 1_000.0,
           commission: float = 5.0) -> TradeEvent:
    return TradeEvent(
        signal_time=datetime.combine(DAY, time(15), UTC),
        execution_time=datetime.combine(DAY, time(15, 1), UTC),
        instrument_id="AAA", side=side, shares=shares, base_price=price,
        execution_price=price, amount=amount, commission=commission, stamp_tax=0.0,
        transfer_fee=0.01, slippage_cost=0.0, participation=None, status=status,
        reason=reason, episode_id="ep1", order_id=order_id, fill_id=fill_id,
        sequence_no=1,
    )


def _fill_update(sequence_no: int = 1, fill_id: str = "f1") -> ExecutionUpdate:
    """真实形状的 BUY FILL：现金变化 = -(amount + 三项费用)，持仓 +100。"""
    trade = _trade(fill_id=fill_id)
    total = trade.amount + trade.commission + trade.stamp_tax + trade.transfer_fee
    pre = _state(cash=10_000.0)
    post = _state(cash=10_000.0 - total, positions={"AAA": 100})
    return ExecutionUpdate(
        event_id=f"run:execution:{sequence_no}", sequence_no=sequence_no,
        phase=ExecutionPhase.FILL, trading_date=DAY, episode_id="ep1", order_id="o1",
        attempt_id="o1:attempt:1", fill_id=fill_id, trade=trade, pre_state=pre,
        post_state=post, cash_delta=post.cash - pre.cash,
    )


def _snapshot_update(sequence_no: int) -> ExecutionUpdate:
    state = _state(cash=1_000.0 - sequence_no, positions={"AAA": 100})
    return ExecutionUpdate(
        event_id=f"run:execution:{sequence_no}", sequence_no=sequence_no,
        phase=ExecutionPhase.SNAPSHOT, trading_date=DAY, episode_id=None, order_id=None,
        attempt_id=None, fill_id=None, trade=None, pre_state=state, post_state=state,
        cash_delta=0.0,
    )


def _terminal_update(sequence_no: int, status: str = "rejected") -> ExecutionUpdate:
    state = _state()
    return ExecutionUpdate(
        event_id=f"run:execution:{sequence_no}", sequence_no=sequence_no,
        phase=ExecutionPhase.TERMINAL, trading_date=DAY, episode_id="ep1", order_id="o1",
        attempt_id="o1:attempt:1", fill_id=None, trade=None, pre_state=state,
        post_state=state, cash_delta=0.0, order_status=status,
        reason=ReasonCode.LIMIT_UP.value,
    )


class _Recorder:
    def __init__(self) -> None:
        self.updates: list[ExecutionUpdate] = []

    def on_update(self, update: ExecutionUpdate) -> None:
        self.updates.append(update)


class _Exploder:
    def __init__(self) -> None:
        self.calls = 0

    def on_update(self, update: ExecutionUpdate) -> None:
        self.calls += 1
        raise RuntimeError(f"observer boom at {update.event_id}")


class TestCompositeObserver(unittest.TestCase):
    def test_fan_out_preserves_registration_order_and_payload(self):
        first, second = _Recorder(), _Recorder()
        composite = CompositeObserver([first, second])
        update = _snapshot_update(1)
        composite.on_update(update)
        self.assertEqual(composite.observers, (first, second))
        self.assertEqual(len(composite), 2)
        self.assertIs(first.updates[0], update)
        self.assertIs(second.updates[0], update)

    def test_one_observer_error_propagates_and_stops_fan_out(self):
        first, exploder, last = _Recorder(), _Exploder(), _Recorder()
        composite = CompositeObserver([first, exploder, last])
        with self.assertRaisesRegex(RuntimeError, "observer boom"):
            composite.on_update(_snapshot_update(1))
        self.assertEqual(len(first.updates), 1)
        self.assertEqual(exploder.calls, 1)
        self.assertEqual(last.updates, [])

    def test_rejects_empty_or_non_observer(self):
        with self.assertRaises(ValueError):
            CompositeObserver([])
        with self.assertRaises(TypeError):
            CompositeObserver([object()])
        with self.assertRaises(TypeError):
            CompositeObserver("not-a-sequence")


class TestLedgerDedup(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ledger.jsonl"

    def test_same_event_id_is_recorded_once(self):
        with ExecutionLedgerObserver(self.path) as observer:
            update = _snapshot_update(1)
            observer.on_update(update)
            observer.on_update(update)
        self.assertEqual(len(load_ledger(self.path)), 1)
        self.assertEqual(observer.written_count, 1)
        self.assertEqual(observer.skipped_duplicate_count, 1)

    def test_distinct_sequence_numbers_are_both_recorded(self):
        with ExecutionLedgerObserver(self.path) as observer:
            observer.on_update(_snapshot_update(1))
            observer.on_update(_snapshot_update(2))
        rows = load_ledger(self.path)
        self.assertEqual([row["sequence_no"] for row in rows], [1, 2])

    def test_snapshot_without_order_and_fill_ids_is_not_swallowed(self):
        """关键回归：SNAPSHOT 的 order_id/fill_id 都是 None，不能被去重合并。"""
        with ExecutionLedgerObserver(self.path) as observer:
            for sequence_no in (1, 2, 3):
                observer.on_update(_snapshot_update(sequence_no))
        rows = load_ledger(self.path)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["phase"] == "snapshot" for row in rows))
        self.assertTrue(all(row["order_id"] is None and row["fill_id"] is None for row in rows))
        self.assertEqual([row["sequence_no"] for row in rows], [1, 2, 3])

    def test_fill_deduplicated_by_fill_id(self):
        with ExecutionLedgerObserver(self.path) as observer:
            observer.on_update(_fill_update(sequence_no=1, fill_id="f-dup"))
            # 同 fill_id、不同 event_id/sequence_no：仍只记一次
            observer.on_update(_fill_update(sequence_no=2, fill_id="f-dup"))
        rows = load_ledger(self.path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(observer.skipped_duplicate_count, 1)

    def test_ledger_row_carries_required_evidence_columns(self):
        with ExecutionLedgerObserver(self.path) as observer:
            observer.on_update(_fill_update(sequence_no=1, fill_id="f1"))
            observer.on_update(_terminal_update(sequence_no=2))
        fill_row, terminal_row = load_ledger(self.path)
        for key in ("phase", "event_id", "sequence_no", "trading_date", "episode_id",
                    "order_id", "attempt_id", "fill_id", "trade", "status", "reason",
                    "cash_delta"):
            self.assertIn(key, fill_row)
        self.assertEqual(fill_row["phase"], "fill")
        self.assertEqual(fill_row["trade"]["status"], "filled")
        self.assertEqual(fill_row["trade"]["order_id"], "o1")
        self.assertEqual(terminal_row["status"], "rejected")
        self.assertEqual(terminal_row["reason"], ReasonCode.LIMIT_UP.value)


class TestLedgerReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ledger.jsonl"

    def test_write_read_verify_round_trip(self):
        with ExecutionLedgerObserver(self.path) as observer:
            observer.on_update(_snapshot_update(1))
            observer.on_update(_fill_update(sequence_no=2, fill_id="f1"))
            observer.on_update(_terminal_update(sequence_no=3))
        rows = load_ledger(self.path)
        self.assertEqual(len(rows), 3)
        verification = verify_ledger(self.path)
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.event_count, 3)
        self.assertEqual(verification.phases, {"fill": 1, "snapshot": 1, "terminal": 1})

    def test_verify_flags_sequence_gap_and_duplicate_event_id(self):
        with ExecutionLedgerObserver(self.path) as observer:
            observer.on_update(_snapshot_update(1))
            observer.on_update(_snapshot_update(3))
        verification = verify_ledger(self.path)
        self.assertFalse(verification.ok)
        self.assertTrue(any("contiguous" in error for error in verification.errors))

        self.path.write_text(
            '{"phase": "snapshot", "event_id": "e1", "sequence_no": 1, "trading_date": "2026-03-02"}'
            "\n"
            '{"phase": "snapshot", "event_id": "e1", "sequence_no": 2, "trading_date": "2026-03-02"}'
            "\n",
            encoding="utf-8",
        )
        verification = verify_ledger(self.path)
        self.assertFalse(verification.ok)
        self.assertTrue(any("duplicate event_id" in error for error in verification.errors))

    def test_malformed_ledger_line_fails_loudly(self):
        self.path.write_text("{not json}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            load_ledger(self.path)


class TestRawTrades(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "trades_raw.jsonl"

    def test_full_trade_event_fields_are_persisted(self):
        skipped = _trade(status=EventStatus.SKIPPED, shares=0, fill_id=None,
                        reason=ReasonCode.ZERO_LOT, price=None, amount=0.0, commission=0.0)
        locked = _trade(status=EventStatus.LOCKED, shares=0, fill_id=None,
                        reason=ReasonCode.LIMIT_UP, price=None, amount=0.0, commission=0.0)
        filled = _trade()
        count = write_raw_trades(self.path, [filled, skipped, locked])
        self.assertEqual(count, 3)
        rows = load_raw_trades(self.path)
        self.assertEqual([row["status"] for row in rows], ["filled", "skipped", "locked"])
        self.assertEqual(rows[1]["reason"], ReasonCode.ZERO_LOT.value)
        self.assertEqual(rows[2]["reason"], ReasonCode.LIMIT_UP.value)
        # 身份列（TRADE_ARROW_SCHEMA 不写）必须完整保留
        self.assertEqual(rows[0]["episode_id"], "ep1")
        self.assertEqual(rows[0]["order_id"], "o1")
        self.assertEqual(rows[0]["fill_id"], "f1")
        self.assertEqual(rows[0]["sequence_no"], 1)
        self.assertEqual(rows[0]["signal_time"], "2026-03-02T15:00:00+00:00")
        self.assertEqual(set(rows[0]), set(raw_trade_record(filled)))

    def test_non_trade_event_rejected(self):
        with self.assertRaises(ValueError):
            raw_trade_record({"status": "filled"})  # type: ignore[arg-type]


def _order_result(order_id: str, status: str = "filled", filled_shares: int = 100,
                  side: Side = Side.BUY, code: str = "AAA", fees: float = 5.01,
                  requested_shares: int = 1_000):
    """最小 ``OrderResult``：core 契约按 status 校验 shares/价格/原因，这里只造合法组合。

    ``fees`` 默认 5.01 = ``_trade`` 的 5.0 佣金 + 0.01 过户费（层 1 会逐单核对）。
    """
    from backtest_core.contracts import OrderIntent, OrderResult, OrderStatus

    resolved = OrderStatus(status)
    if resolved is OrderStatus.REJECTED:
        order = OrderIntent(instrument_id=code, side=side, shares=requested_shares,
                            order_id=order_id)
        return OrderResult(order=order, status=resolved, filled_shares=0, fill_price=None,
                           fees=0.0, reason="limit_up")
    order = OrderIntent(instrument_id=code, side=side, shares=requested_shares, order_id=order_id)
    return OrderResult(order=order, status=resolved, filled_shares=filled_shares,
                       fill_price=10.0, fees=fees, reason=None)


def _liquidation_rows(*, order_id: str, code: str, shares: int, fee: float = 5.0,
                      locked: bool = False, fill_status: EventStatus = EventStatus.FORCED_EXIT,
                      fill_reason: ReasonCode | None = ReasonCode.FORCED_EXIT,
                      trading_date: date = DAY):
    """构造 core ``_liquidate_positions`` 形状的 FILL/TERMINAL 行（无 OrderResult）。

    严格照 core 命名：``attempt_id = f"{order_id}:attempt:1"``、
    ``fill_id = f"{order_id}:attempt:1:fill:1"``；FILL 的 ``status``/``reason`` 默认
    ``forced_exit``（普通 ``filled`` SELL 不能冒充）。
    """
    from backtest_core.contracts import AccountState

    attempt_id = f"{order_id}:attempt:1"
    fill_id = f"{attempt_id}:fill:1"

    def _held(quantity: int, locked_quantity: int) -> AccountState:
        return AccountState(
            cash=1_000.0, available_cash=1_000.0, positions={code: quantity} if quantity else {},
            locked={code: locked_quantity} if locked_quantity else {},
            cost={code: 10.0} if quantity else {}, last_marks={code: 10.0} if quantity else {})

    if locked:
        return [
            ExecutionUpdate(
                event_id="run:execution:1", sequence_no=1, phase=ExecutionPhase.TERMINAL,
                trading_date=trading_date, episode_id=None, order_id=order_id, attempt_id=None,
                fill_id=None, trade=None, pre_state=_held(shares, shares),
                post_state=_held(shares, shares), cash_delta=0.0, order_status="locked",
                reason=ReasonCode.LOCKED_POSITION.value),
        ]
    pre = _held(shares, 0)
    post = _held(0, 0)
    trade = TradeEvent(
        signal_time=datetime.combine(trading_date, time(0), UTC),
        execution_time=datetime.combine(trading_date, time(0, 1), UTC),
        instrument_id=code, side=Side.SELL, shares=shares, base_price=10.0,
        execution_price=10.0, amount=shares * 10.0, commission=fee, stamp_tax=0.0,
        transfer_fee=0.0, slippage_cost=0.0, participation=None, status=fill_status,
        reason=fill_reason, order_id=order_id, fill_id=fill_id, sequence_no=1)
    return [
        ExecutionUpdate(
            event_id="run:execution:1", sequence_no=1, phase=ExecutionPhase.FILL,
            trading_date=trading_date, episode_id=None, order_id=order_id,
            attempt_id=attempt_id, fill_id=fill_id, trade=trade,
            pre_state=pre, post_state=post, cash_delta=post.cash - pre.cash),
        ExecutionUpdate(
            event_id="run:execution:2", sequence_no=2, phase=ExecutionPhase.TERMINAL,
            trading_date=trading_date, episode_id=None, order_id=order_id,
            attempt_id=attempt_id, fill_id=None, trade=None,
            pre_state=post, post_state=post, cash_delta=0.0, order_status="filled"),
    ]


class TestLedgerOrderAlignment(unittest.TestCase):
    """层 1：`verify_ledger(expected_trades=...)` 按 order_id 一对一对账。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ledger.jsonl"

    def _write(self, updates) -> None:
        with ExecutionLedgerObserver(self.path) as observer:
            for update in updates:
                observer.on_update(update)

    def test_aligned_orders_pass(self):
        self._write([_snapshot_update(1), _fill_update(2, "f1"), _terminal_update(3, "filled")])
        verification = verify_ledger(self.path, expected_trades=[_order_result("o1", "filled")])
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.order_alignment["expected_orders"], 1)
        self.assertEqual(verification.order_alignment["aligned"], 1)
        self.assertEqual(verification.order_alignment["orphan_terminals"], 0)

    def test_order_result_without_terminal_is_an_error(self):
        """关键：不能用「至多一条」放过缺失终态。"""
        self._write([_snapshot_update(1)])
        verification = verify_ledger(self.path, expected_trades=[_order_result("o1")])
        self.assertFalse(verification.ok)
        self.assertTrue(any("no TERMINAL event" in error for error in verification.errors))

    def test_duplicate_terminal_is_an_error(self):
        self._write([_snapshot_update(1), _terminal_update(2), _terminal_update(3)])
        verification = verify_ledger(self.path, expected_trades=[_order_result("o1")])
        self.assertFalse(verification.ok)
        self.assertTrue(any("expected exactly 1" in error for error in verification.errors))

    def test_status_mismatch_is_an_error(self):
        self._write([_snapshot_update(1), _fill_update(2, "f1"), _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "partial", filled_shares=100)])
        self.assertFalse(verification.ok)
        self.assertTrue(any("status mismatch" in error for error in verification.errors))

    def test_filled_shares_mismatch_is_an_error(self):
        self._write([_snapshot_update(1), _fill_update(2, "f1"), _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "filled", filled_shares=999)])
        self.assertFalse(verification.ok)
        self.assertTrue(any("filled_shares mismatch" in error for error in verification.errors))

    def test_fees_mismatch_is_an_error(self):
        self._write([_snapshot_update(1), _fill_update(2, "f1"), _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "filled", fees=5.02)])
        self.assertFalse(verification.ok)
        self.assertTrue(any("fees mismatch" in error for error in verification.errors))

    def test_rejected_order_without_fill_is_legal(self):
        """无成交时 ``fill_price=None`` 是合法规则：TERMINAL(rejected) 不报错。"""
        self._write([_snapshot_update(1), _terminal_update(2, "rejected")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "rejected")])
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.order_alignment["aligned"], 1)
        self.assertEqual(verification.order_alignment["fill_detail_mismatch"], 0)

    def _write_sell(self, *, commission: float, cash_delta: float,
                    execution_price: float = 10.0, shares: int = 100) -> None:
        """写一条 SELL FILL + TERMINAL，供买卖净现金用例复用。"""
        amount = shares * execution_price
        trade = TradeEvent(
            signal_time=datetime.combine(DAY, time(15), UTC),
            execution_time=datetime.combine(DAY, time(15, 1), UTC),
            instrument_id="AAA", side=Side.SELL, shares=shares,
            base_price=execution_price, execution_price=execution_price, amount=amount,
            commission=commission, stamp_tax=0.0, transfer_fee=0.0, slippage_cost=0.0,
            participation=None, status=EventStatus.FILLED, reason=None,
            episode_id="ep1", order_id="s1", fill_id="f1", sequence_no=1)
        pre = _state(cash=0.0, positions={"AAA": shares})
        post = _state(cash=cash_delta, positions={})
        self._write([
            _snapshot_update(1),
            ExecutionUpdate(
                event_id="run:execution:2", sequence_no=2, phase=ExecutionPhase.FILL,
                trading_date=DAY, episode_id="ep1", order_id="s1",
                attempt_id="s1:attempt:1", fill_id="f1", trade=trade,
                pre_state=pre, post_state=post, cash_delta=cash_delta),
            ExecutionUpdate(
                event_id="run:execution:3", sequence_no=3, phase=ExecutionPhase.TERMINAL,
                trading_date=DAY, episode_id="ep1", order_id="s1",
                attempt_id="s1:attempt:1", fill_id=None, trade=None,
                pre_state=post, post_state=post, cash_delta=0.0, order_status="filled"),
        ])

    def _sell_order_result(self, *, fees: float = 5.0):
        from backtest_core.contracts import OrderIntent, OrderResult, OrderStatus

        return OrderResult(
            order=OrderIntent(instrument_id="AAA", side=Side.SELL, shares=1_000,
                              order_id="s1"),
            status=OrderStatus.FILLED, filled_shares=100, fill_price=10.0, fees=fees,
            reason=None)

    def test_sell_with_fees_uses_amount_minus_fees(self):
        """巡检反例：SELL amount=1000, commission=5 → cash_delta=995（不是 1005）。"""
        self._write_sell(commission=5.0, cash_delta=995.0)
        verification = verify_ledger(self.path, expected_trades=[self._sell_order_result()])
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.order_alignment["cash_mismatch"], 0)

    def test_sell_cash_delta_matching_buy_formula_is_an_error(self):
        """少扣费用：卖出 cash_delta 记成 amount+fees → 必须报错（不能按买入公式放行）。"""
        self._write_sell(commission=5.0, cash_delta=1_005.0)
        verification = verify_ledger(self.path, expected_trades=[self._sell_order_result()])
        self.assertFalse(verification.ok)
        self.assertTrue(any("cash mismatch (sell)" in error for error in verification.errors))
        self.assertIn("amount-fees=995.0", " ".join(verification.errors))

    def test_sell_overcharged_fees_is_an_error(self):
        """多扣费用：卖出 cash_delta 记成 990 而实际应收 995 → 报错。"""
        self._write_sell(commission=5.0, cash_delta=990.0)
        verification = verify_ledger(self.path, expected_trades=[self._sell_order_result()])
        self.assertFalse(verification.ok)
        self.assertTrue(any("cash mismatch (sell)" in error for error in verification.errors))

    def test_sell_without_fees_is_exact_amount(self):
        """卖出零费用：cash_delta 必须恰等于 amount。"""
        self._write_sell(commission=0.0, cash_delta=1_000.0)
        verification = verify_ledger(self.path, expected_trades=[
            self._sell_order_result(fees=0.0)])
        self.assertTrue(verification.ok, verification.errors)

    def test_buy_with_fees_uses_amount_plus_fees(self):
        """买入正例回照：cash_delta = -(amount+fees)，费用非零时仍通过。"""
        self._write([_snapshot_update(1), _fill_update(2, "f1"), _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "filled", fees=5.01)])
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.order_alignment["cash_mismatch"], 0)

    def test_buy_with_overcharged_fees_is_an_error(self):
        """买入少扣/多扣：cash_delta 与 amount+fees 不符 → 报错。"""
        bad_trade = _trade(commission=5.0)
        total = bad_trade.amount + bad_trade.commission + bad_trade.stamp_tax + bad_trade.transfer_fee
        pre = _state(cash=10_000.0)
        post = _state(cash=10_000.0 - total + 1.0, positions={"AAA": 100})
        update = ExecutionUpdate(
            event_id="run:execution:2", sequence_no=2, phase=ExecutionPhase.FILL,
            trading_date=DAY, episode_id="ep1", order_id="o1",
            attempt_id="o1:attempt:1", fill_id="f1", trade=bad_trade,
            pre_state=pre, post_state=post, cash_delta=post.cash - pre.cash)
        self._write([_snapshot_update(1), update, _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "filled", fees=5.01)])
        self.assertFalse(verification.ok)
        self.assertTrue(any("cash mismatch (buy)" in error for error in verification.errors))

    def test_whitelisted_liquidation_terminal_without_order_result_is_ok(self):
        """系统强平（有 FILL 且确实减仓）允许没有 OrderResult，并计入白名单计数。"""
        order_id = "run:liquidation:2026-03-02:AAA"
        self._write(_liquidation_rows(order_id=order_id, code="AAA", shares=100))
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 1)
        self.assertEqual(verification.order_alignment["orphan_terminals"], 0)

    def test_whitelisted_liquidation_locked_terminal_is_ok(self):
        order_id = "run:liquidation:2026-03-02:AAA:locked"
        self._write(_liquidation_rows(order_id=order_id, code="AAA", shares=100, locked=True))
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 1)

    def test_non_whitelisted_orphan_terminal_is_an_error(self):
        """普通订单的孤立终态不能放行（即使 id 前缀像清算也不行）。"""
        self._write([_snapshot_update(1), _terminal_update(2)])
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["orphan_terminals"], 1)
        self.assertTrue(any("not a verified system-liquidation order" in error
                            for error in verification.errors))

    def test_liquidation_prefix_without_matching_fill_is_an_error(self):
        """只抄 id 前缀、没有减仓 FILL 的形状必须被拒绝（白名单核对证据，不只看 id）。"""
        state = _state(positions={"AAA": 100})
        self._write([ExecutionUpdate(
            event_id="run:execution:1", sequence_no=1, phase=ExecutionPhase.TERMINAL,
            trading_date=DAY, episode_id=None, order_id="run:liquidation:2026-03-02:AAA",
            attempt_id=None, fill_id=None, trade=None, pre_state=state, post_state=state,
            cash_delta=0.0, order_status="filled")])
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["orphan_terminals"], 1)

    def test_liquidation_locked_terminal_without_locked_position_is_an_error(self):
        order_id = "run:liquidation:2026-03-02:AAA:locked"
        state = _state(positions={"AAA": 100})
        self._write([ExecutionUpdate(
            event_id="run:execution:1", sequence_no=1, phase=ExecutionPhase.TERMINAL,
            trading_date=DAY, episode_id=None, order_id=order_id, attempt_id=None,
            fill_id=None, trade=None, pre_state=state, post_state=state, cash_delta=0.0,
            order_status="locked", reason=ReasonCode.LOCKED_POSITION.value)])
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)

    # -- P1-c（巡检反例）：layer-1 必须发现身份/价格错配，不能用层 2 相等代替 --

    def test_exact_inspection_counterexample_identity_and_price_mismatch(self):
        """巡检原样反例：OrderResult=fees 0，ledger FILL 是 BBB/sell/99。

        修复前该形状返回 ``errors=[]``；现在必须在层 1 报错。
        """
        from backtest_core.contracts import OrderIntent, OrderResult, OrderStatus

        order_id = "o1"
        order_result = OrderResult(
            order=OrderIntent(instrument_id="AAA", side=Side.BUY, shares=100,
                              order_id=order_id),
            status=OrderStatus.FILLED, filled_shares=100, fill_price=10.0, fees=0.0,
            reason=None)
        bad_trade = replace(_trade(), instrument_id="BBB", side=Side.SELL,
                            execution_price=99.0, amount=9_900.0, commission=0.0,
                            stamp_tax=0.0, transfer_fee=0.0, slippage_cost=0.0)
        pre = _state(cash=10_000.0, positions={"BBB": 100})
        post = _state(cash=19_900.0)
        update = ExecutionUpdate(
            event_id="run:execution:2", sequence_no=2, phase=ExecutionPhase.FILL,
            trading_date=DAY, episode_id="ep1", order_id=order_id,
            attempt_id=f"{order_id}:attempt:1", fill_id="f1", trade=bad_trade,
            pre_state=pre, post_state=post, cash_delta=post.cash - pre.cash)
        self._write([_snapshot_update(1), update, _terminal_update(3, "filled")])
        verification = verify_ledger(self.path, expected_trades=[order_result])
        self.assertFalse(verification.ok)
        joined = " ".join(verification.errors)
        self.assertIn("identity mismatch", joined)
        self.assertIn("fill price mismatch", joined)
        self.assertGreaterEqual(verification.order_alignment["fill_detail_mismatch"], 1)

    def test_fill_with_wrong_instrument_or_side_is_an_error(self):
        """反例：OrderResult 是 AAA/BUY，ledger 的 FILL 却记成 BBB/SELL。"""
        bad_trade = replace(_trade(), instrument_id="BBB", side=Side.SELL,
                            shares=100, amount=1_000.0)
        pre = _state(cash=10_000.0)
        post = _state(cash=10_000.0 - 1_005.01, positions={"AAA": 100})
        update = ExecutionUpdate(
            event_id="run:execution:2", sequence_no=2, phase=ExecutionPhase.FILL,
            trading_date=DAY, episode_id="ep1", order_id="o1",
            attempt_id="o1:attempt:1", fill_id="f1", trade=bad_trade,
            pre_state=pre, post_state=post, cash_delta=post.cash - pre.cash)
        self._write([_snapshot_update(1), update, _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "filled", fees=5.01)])
        self.assertFalse(verification.ok)
        self.assertGreaterEqual(verification.order_alignment["fill_detail_mismatch"], 1)
        joined = " ".join(verification.errors)
        self.assertIn("identity mismatch", joined)
        self.assertIn("BBB", joined)

    def test_fill_with_wrong_execution_price_is_an_error(self):
        """反例：只改成交价（99 而非 10）——层 2 自洽也必须在层 1 失败。"""
        bad_trade = replace(_trade(), execution_price=99.0, amount=9_900.0,
                            commission=5.0)
        pre = _state(cash=10_000.0)
        post = _state(cash=10_000.0 - 9_905.01, positions={"AAA": 100})
        update = ExecutionUpdate(
            event_id="run:execution:2", sequence_no=2, phase=ExecutionPhase.FILL,
            trading_date=DAY, episode_id="ep1", order_id="o1",
            attempt_id="o1:attempt:1", fill_id="f1", trade=bad_trade,
            pre_state=pre, post_state=post, cash_delta=post.cash - pre.cash)
        self._write([_snapshot_update(1), update, _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "filled", fees=5.01)])
        self.assertFalse(verification.ok)
        joined = " ".join(verification.errors)
        self.assertIn("fill price mismatch", joined)

    def test_fill_cash_delta_inconsistent_with_amount_and_fees_is_an_error(self):
        bad_trade = _trade()
        pre = _state(cash=10_000.0)
        post = _state(cash=10_000.0, positions={"AAA": 100})
        update = ExecutionUpdate(
            event_id="run:execution:2", sequence_no=2, phase=ExecutionPhase.FILL,
            trading_date=DAY, episode_id="ep1", order_id="o1",
            attempt_id="o1:attempt:1", fill_id="f1", trade=bad_trade,
            pre_state=pre, post_state=post, cash_delta=0.0)
        self._write([_snapshot_update(1), update, _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1", "filled", fees=5.01)])
        self.assertFalse(verification.ok)
        self.assertTrue(any("cash mismatch" in error for error in verification.errors))

    # -- 强平白名单必须严格核对来源 ID 全结构 --

    def test_liquidation_id_with_extra_suffix_is_rejected(self):
        """巡检反例：``...:AAA:unexpected:suffix`` 不得被当作强平。"""
        bad_id = "run:liquidation:2026-03-02:AAA:unexpected:suffix"
        pre = _state(cash=9_000.0, positions={"AAA": 200})
        post = _state(cash=10_000.0)
        trade = TradeEvent(
            signal_time=datetime.combine(DAY, time(0), UTC),
            execution_time=datetime.combine(DAY, time(0, 1), UTC),
            instrument_id="AAA", side=Side.SELL, shares=100, base_price=10.0,
            execution_price=10.0, amount=1_000.0, commission=5.0, stamp_tax=0.0,
            transfer_fee=0.0, slippage_cost=0.0, participation=None,
            status=EventStatus.FORCED_EXIT, reason=ReasonCode.FORCED_EXIT,
            order_id=bad_id, fill_id=f"{bad_id}:attempt:1:fill:1", sequence_no=1)
        self._write([
            ExecutionUpdate(
                event_id="run:execution:1", sequence_no=1, phase=ExecutionPhase.FILL,
                trading_date=DAY, episode_id=None, order_id=bad_id,
                attempt_id=f"{bad_id}:attempt:1", fill_id=trade.fill_id, trade=trade,
                pre_state=pre, post_state=post, cash_delta=post.cash - pre.cash),
            ExecutionUpdate(
                event_id="run:execution:2", sequence_no=2, phase=ExecutionPhase.TERMINAL,
                trading_date=DAY, episode_id=None, order_id=bad_id,
                attempt_id=f"{bad_id}:attempt:1", fill_id=None, trade=None,
                pre_state=post, post_state=post, cash_delta=0.0, order_status="filled"),
        ])
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 0)

    def test_liquidation_id_with_non_iso_date_is_rejected(self):
        """``not-a-date`` 与 ``2026-1-2`` 都必须拒绝（严格 ISO + 原样回写）。"""
        for bad_date in ("not-a-date", "2026-1-2"):
            with self.subTest(bad_date=bad_date):
                self.path.unlink(missing_ok=True)
                order_id = f"run:liquidation:{bad_date}:AAA"
                self._write(_liquidation_rows(order_id=order_id, code="AAA", shares=100))
                verification = verify_ledger(self.path, expected_trades=[])
                self.assertFalse(verification.ok)
                self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 0)

    def test_liquidation_date_must_equal_event_date(self):
        """来源 id 的日期与事件 ``trading_date`` 不一致 → 拒绝。"""
        order_id = "run:liquidation:2024-01-02:AAA"
        self._write(_liquidation_rows(order_id=order_id, code="AAA", shares=100,
                                      trading_date=DAY))
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 0)

    def test_plain_filled_sell_cannot_impersonate_forced_exit(self):
        """普通 ``filled`` SELL（status=filled）不能冒充强平。"""
        order_id = "run:liquidation:2026-03-02:AAA"
        self._write(_liquidation_rows(order_id=order_id, code="AAA", shares=100,
                                      fill_status=EventStatus.FILLED,
                                      fill_reason=None))
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 0)

    def test_liquidation_fill_with_non_core_attempt_or_fill_id_is_rejected(self):
        """attempt_id/fill_id 不符合 core 命名 → 拒绝（来源必须是 core 生成，不是手抄）。

        ``ExecutionUpdate`` 会校验 ``fill_id`` 与 ``trade.fill_id`` 一致，所以篡改必须
        同时改两者（模拟手写证据），不能只改其中一个。
        """
        order_id = "run:liquidation:2026-03-02:AAA"
        rows = _liquidation_rows(order_id=order_id, code="AAA", shares=100, trading_date=DAY)

        def _retag(update, *, attempt_id: str, fill_id: str):
            return replace(update, attempt_id=attempt_id, fill_id=fill_id,
                           trade=replace(update.trade, fill_id=fill_id))

        variants = [
            (_retag(rows[0], attempt_id="custom-attempt",
                    fill_id=f"{order_id}:attempt:1:fill:1"), rows[1]),
            (_retag(rows[0], attempt_id=f"{order_id}:attempt:1",
                    fill_id="custom-fill"), rows[1]),
            (rows[0], replace(rows[1], attempt_id="custom-attempt")),
        ]
        for index, updates in enumerate(variants):
            with self.subTest(index=index):
                self.path.unlink(missing_ok=True)
                self._write(updates)
                verification = verify_ledger(self.path, expected_trades=[])
                self.assertFalse(verification.ok)
                self.assertEqual(
                    verification.order_alignment["whitelisted_liquidation"], 0)

    def test_liquidation_shares_must_match_position_reduction(self):
        """FILL 的 shares 必须等于 ``pre.positions - post.positions``。"""
        order_id = "run:liquidation:2026-03-02:AAA"
        rows = _liquidation_rows(order_id=order_id, code="AAA", shares=100, trading_date=DAY)
        tampered_trade = replace(rows[0].trade, shares=150,
                                 amount=150 * rows[0].trade.execution_price)
        self._write([replace(rows[0], trade=tampered_trade), rows[1]])
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 0)

    def test_liquidation_terminal_must_chain_from_fill_post_state(self):
        """TERMINAL 的 ``post_state`` 必须等于 FILL 的 ``post_state``。"""
        order_id = "run:liquidation:2026-03-02:AAA"
        rows = _liquidation_rows(order_id=order_id, code="AAA", shares=100, trading_date=DAY)
        broken = replace(rows[1], post_state=_state(positions={"AAA": 100}))
        self._write([rows[0], broken])
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 0)

    def test_liquidation_locked_with_fill_or_attempt_is_rejected(self):
        """冻结腿必须无 FILL、``attempt_id is None``。"""
        order_id = "run:liquidation:2026-03-02:AAA:locked"
        locked_rows = _liquidation_rows(order_id=order_id, code="AAA", shares=100, locked=True)
        self._write([replace(locked_rows[0], attempt_id=f"{order_id}:attempt:1")])
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["whitelisted_liquidation"], 0)

    def test_duplicate_order_result_is_an_error(self):
        self._write([_snapshot_update(1), _fill_update(2, "f1"), _terminal_update(3, "filled")])
        verification = verify_ledger(
            self.path, expected_trades=[_order_result("o1"), _order_result("o1")])
        self.assertFalse(verification.ok)
        self.assertTrue(any("duplicate OrderResult" in error for error in verification.errors))

    def test_unalignable_order_without_id_is_counted_not_hidden(self):
        from backtest_core.contracts import OrderIntent, OrderResult, OrderStatus

        self._write([_snapshot_update(1)])
        anonymous = OrderResult(
            order=OrderIntent(instrument_id="AAA", side=Side.BUY, shares=100),
            status=OrderStatus.FILLED, filled_shares=100, fill_price=10.0, fees=5.0,
            reason=None)
        verification = verify_ledger(self.path, expected_trades=[anonymous])
        self.assertFalse(verification.ok)
        self.assertEqual(verification.order_alignment["unalignable"], 1)

    def test_without_expected_trades_alignment_is_not_run(self):
        self._write([_snapshot_update(1), _terminal_update(2)])
        verification = verify_ledger(self.path)
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(dict(verification.order_alignment), {})

    def test_string_expected_trades_rejected(self):
        self._write([_snapshot_update(1)])
        with self.assertRaises(TypeError):
            verify_ledger(self.path, expected_trades="o1")


class TestCompareTradeEvents(unittest.TestCase):
    """层 2：`trades_raw.jsonl` ↔ `ResultStore` parquet 的完整记录多重集对账。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw_path = Path(self.tmp.name) / "trades_raw.jsonl"

    def test_identical_events_pass(self):
        events = [_trade()]
        write_raw_trades(self.raw_path, events)
        comparison = compare_trade_events(self.raw_path, events)
        self.assertTrue(comparison.ok, comparison.errors)
        self.assertEqual(comparison.raw_count, 1)
        self.assertEqual(comparison.parquet_count, 1)

    def test_swapped_shares_and_changed_fees_are_detected(self):
        """P1-c 反例：股数互换 + 价格/费用全改，必须逐字段报错而不是看总股数。

        层 2 不带 ``order_id``：100/200 互换后 shares 多重集仍相等，所以差异一定体现在
        ``execution_price`` / ``amount`` / ``commission`` 上；另加一条 shares 真不同的
        场景，确认 ``shares`` 也会被逐字段列出。
        """
        first = _trade(fill_id="f1", price=10.0, amount=1_000.0, commission=5.0)
        second = replace(_trade(fill_id="f2", price=10.0, amount=2_000.0, commission=5.0),
                         shares=200)
        write_raw_trades(self.raw_path, [first, second])
        parquet_events = [
            replace(first, shares=200, execution_price=99.0, amount=19_800.0,
                    commission=50.0),
            replace(second, shares=100, execution_price=99.0, amount=9_900.0,
                    commission=50.0),
        ]
        comparison = compare_trade_events(self.raw_path, parquet_events)
        self.assertFalse(comparison.ok)
        self.assertEqual(comparison.raw_only, 2)
        self.assertEqual(comparison.parquet_only, 2)
        joined = " ".join(comparison.errors)
        for field in ("execution_price", "amount", "commission"):
            self.assertIn(field, joined)

        shares_comparison = compare_trade_events(
            self.raw_path, [replace(first, shares=150), replace(second, shares=250)])
        self.assertFalse(shares_comparison.ok)
        self.assertIn("shares", " ".join(shares_comparison.errors))

    def test_non_fill_events_compare_without_order_id(self):
        """SKIPPED/LOCKED 在 core 里没有 order_id，层 2 仍必须能比对。"""
        skipped = replace(_trade(status=EventStatus.SKIPPED, shares=0, fill_id=None,
                                 reason=ReasonCode.ZERO_LOT, price=None, amount=0.0,
                                 commission=0.0), order_id="o1")
        locked = replace(_trade(status=EventStatus.LOCKED, shares=0, fill_id=None,
                                reason=ReasonCode.LIMIT_UP, price=None, amount=0.0,
                                commission=0.0), order_id="o1")
        anonymous_skipped = replace(skipped, order_id=None)
        anonymous_locked = replace(locked, order_id=None)
        events = [anonymous_skipped, anonymous_locked]
        write_raw_trades(self.raw_path, events)
        comparison = compare_trade_events(self.raw_path, events)
        self.assertTrue(comparison.ok, comparison.errors)

    def test_duplicate_multiset_counts_are_preserved(self):
        events = [_trade(), _trade()]
        write_raw_trades(self.raw_path, events)
        self.assertTrue(compare_trade_events(self.raw_path, events).ok)
        # 少一条 → 多重集不等（聚合桶会误判为相等）
        comparison = compare_trade_events(self.raw_path, events[:1])
        self.assertFalse(comparison.ok)
        self.assertEqual(comparison.raw_only, 1)

    def test_missing_layer2_field_fails(self):
        record = raw_trade_record(_trade())
        del record["participation"]
        self.raw_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing layer-2 field"):
            compare_trade_events(self.raw_path, [_trade()])

    def test_round_trip_through_result_store(self):
        from backtest_core.io import ResultStore

        from tests.unit.backtest._adapter_fixtures import build_synthetic_sample, trading_days

        days = trading_days(4)
        sample = [(day, "AAA", 1.0, 10.0, 10.0) for day in days]
        with tempfile.TemporaryDirectory() as tmp:
            pred_cache, parquet = build_synthetic_sample(tmp, sample, "layer2_rt")
            from backtest.cnn_adapter.runner import run_cnn_backtest

            outcome = run_cnn_backtest(
                pred_cache=pred_cache, parquet_path=parquet, dates=days, mode="target",
                target_size=1, sell_buffer=5, raw_trades_path=self.raw_path)
            store_dir = Path(tmp) / "store"
            ResultStore(store_dir).write(outcome.result, outcome.manifest)
            comparison = compare_trade_events(self.raw_path, store_dir)
        self.assertTrue(comparison.ok, comparison.errors)
        self.assertGreater(comparison.raw_count, 0)
        self.assertEqual(comparison.raw_count, comparison.parquet_count)


class TestRunnerObserverWiring(unittest.TestCase):
    """runner 改动是纯增量：默认参数下观察者与旧路径逐位一致。"""

    def test_default_path_returns_occupancy_observer_unchanged(self):
        from backtest.cnn_adapter.runner import _assemble_observer

        occupancy = ExecutionOccupancy()
        self.assertIs(_assemble_observer(occupancy, None, None, need_identities=False), occupancy)
        self.assertIsNone(_assemble_observer(None, None, None, need_identities=False))

    def test_extra_observers_fan_out_after_occupancy(self):
        from backtest.cnn_adapter.runner import _assemble_observer

        occupancy = ExecutionOccupancy()
        recorder = _Recorder()
        composite = _assemble_observer(occupancy, [recorder], None, need_identities=False)
        self.assertIsInstance(composite, CompositeObserver)
        self.assertEqual(composite.observers[0], occupancy)
        self.assertEqual(composite.observers[1], recorder)

    def test_raw_trades_without_observer_still_gets_identity_hook(self):
        from backtest.cnn_adapter.runner import _assemble_observer

        composite = _assemble_observer(None, None, None, need_identities=True)
        self.assertIsNotNone(composite)
        composite.on_update(_snapshot_update(1))

    def test_strategy_factory_request_carries_occupancy_and_dates(self):
        from backtest.cnn_adapter.runner import StrategyBuildRequest

        request = StrategyBuildRequest(
            adapter=object(), mode="target", occupancy=None, target_size=100,
            sell_buffer=500, exit_on_nonpositive=False, exit_threshold=0.0,
            strong_buy_threshold=0.0, min_edge=0.0, min_edge_tail_ratio=0.3,
            stop_half=None, stop_full=None, rank_universe_lookup=None,
            buy_eligible_lookup=None, buy_budget_denominator="actual", top_n=10,
            ic_gate=None, pred_cache={}, parquet_path="x.parquet",
            signal_days=(DAY,), execution_days=(DAY,),
        )
        self.assertEqual(request.mode, "target")
        self.assertEqual(request.signal_days, (DAY,))

    def test_factory_result_validation(self):
        from backtest.cnn_adapter.runner import (
            StrategyBuildResult,
            _resolve_factory_result,
        )

        class _Strategy:
            def orders_for(self, **_kwargs):
                return ()

        resolved = _resolve_factory_result(_Strategy())
        self.assertIsNone(resolved.portfolio_top_n)
        resolved = _resolve_factory_result(StrategyBuildResult(strategy=_Strategy(), portfolio_top_n=10))
        self.assertEqual(resolved.portfolio_top_n, 10)
        with self.assertRaises(TypeError):
            _resolve_factory_result(object())
        with self.assertRaises(ValueError):
            _resolve_factory_result(StrategyBuildResult(strategy=_Strategy(), portfolio_top_n=0))

    def test_engine_observer_is_unchanged_when_new_params_default(self):
        """端到端：不传新参数时交给 core 的 observer 就是原 ExecutionOccupancy 实例。"""
        from backtest.cnn_adapter import runner as runner_module
        from tests.unit.backtest._adapter_fixtures import build_synthetic_sample, trading_days

        days = trading_days(3)
        sample = [(day, "AAA", 1.0, 10.0, 10.0) for day in days]
        with tempfile.TemporaryDirectory() as tmp:
            pred_cache, parquet = build_synthetic_sample(tmp, sample, "factory_default")
            captured: dict[str, object] = {}

            def _capture(**kwargs):
                captured.update(kwargs)
                raise RuntimeError("stop-after-capture")

            with mock.patch.object(runner_module, "run_account_backtest_from_orders", _capture):
                with self.assertRaisesRegex(RuntimeError, "stop-after-capture"):
                    runner_module.run_cnn_backtest(
                        pred_cache=pred_cache, parquet_path=parquet, mode="target",
                        dates=days,
                    )
        self.assertIsNone(captured["observer"])

    def test_factory_path_reproduces_default_path_bitwise(self):
        """``strategy_factory`` 复用同一 target 策略构造：仅哈希含工厂身份。

        **当前覆盖范围（不是最终门）**：逐日 NAV 逐位相等、成交笔数相等、
        ``run_id``/``config_hash`` 的差异方向正确（工厂身份进哈希）。逐笔全字段
        （price/fee/shares/status/reason）尚未在该用例内断言，**最终以「逐笔全字段门」
        为准**——即设计 note E 第 1 门要求的 instrument/side/shares/price/fee 逐笔一致。
        """
        from backtest.cnn_adapter.runner import run_cnn_backtest
        from backtest.cnn_adapter.target_strategy import CnnTargetOrderStrategy
        from tests.unit.backtest._adapter_fixtures import build_synthetic_sample, trading_days

        days = trading_days(8)
        sample = [(day, code, float(10 - index), 10.0 + index, 10.3 + index)
                  for day in days for index, code in enumerate(("AAA", "BBB", "CCC"))]
        with tempfile.TemporaryDirectory() as tmp:
            pred_cache, parquet = build_synthetic_sample(tmp, sample, "factory_equiv")
            baseline = run_cnn_backtest(pred_cache=pred_cache, parquet_path=parquet,
                                        dates=days, mode="target", target_size=2, sell_buffer=5)

            def factory(request):
                self.assertEqual(request.mode, "target")
                self.assertEqual(request.signal_days, tuple(days))
                return CnnTargetOrderStrategy(
                    request.adapter, target_size=request.target_size,
                    sell_buffer=request.sell_buffer, occupancy=request.occupancy,
                    buy_budget_denominator=request.buy_budget_denominator)

            via_factory = run_cnn_backtest(pred_cache=pred_cache, parquet_path=parquet,
                                           dates=days, mode="target", target_size=2,
                                           sell_buffer=5, strategy_factory=factory)
        self.assertEqual([round(s.nav, 9) for s in baseline.result.account_snapshots],
                         [round(s.nav, 9) for s in via_factory.result.account_snapshots])
        self.assertEqual(len(baseline.result.trades), len(via_factory.result.trades))
        self.assertEqual(baseline.manifest.run_id, via_factory.manifest.run_id)
        # 工厂身份进 config_hash（策略语义可变），默认路径哈希保持不变
        self.assertNotEqual(baseline.config_hash, via_factory.config_hash)

    def test_factory_trade_fields_match_on_this_fixture(self):
        """补充证据（仍不是最终门）：本夹具下逐笔 5 个关键字段也相等。

        只覆盖本合成夹具；`benchmark` 级结论仍需真实折的逐笔全字段门。
        """
        from backtest.cnn_adapter.runner import run_cnn_backtest
        from backtest.cnn_adapter.target_strategy import CnnTargetOrderStrategy
        from tests.unit.backtest._adapter_fixtures import build_synthetic_sample, trading_days

        days = trading_days(8)
        sample = [(day, code, float(10 - index), 10.0 + index, 10.3 + index)
                  for day in days for index, code in enumerate(("AAA", "BBB", "CCC"))]

        def _fields(outcome):
            return [(event.instrument_id, event.side.value, event.shares,
                     None if event.execution_price is None else round(event.execution_price, 9),
                     round(event.commission, 9), event.status.value,
                     None if event.reason is None else event.reason.value)
                    for event in outcome.result.trades]

        with tempfile.TemporaryDirectory() as tmp:
            pred_cache, parquet = build_synthetic_sample(tmp, sample, "factory_fields")
            baseline = run_cnn_backtest(pred_cache=pred_cache, parquet_path=parquet,
                                        dates=days, mode="target", target_size=2, sell_buffer=5)

            def factory(request):
                return CnnTargetOrderStrategy(
                    request.adapter, target_size=request.target_size,
                    sell_buffer=request.sell_buffer, occupancy=request.occupancy,
                    buy_budget_denominator=request.buy_budget_denominator)

            via_factory = run_cnn_backtest(pred_cache=pred_cache, parquet_path=parquet,
                                           dates=days, mode="target", target_size=2,
                                           sell_buffer=5, strategy_factory=factory)
        self.assertEqual(_fields(baseline), _fields(via_factory))
