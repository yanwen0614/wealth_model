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
    compare_raw_trades,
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
    pre = _state()
    post = _state(cash=0.0, positions={"AAA": 100})
    trade = _trade(fill_id=fill_id)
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
                  side: Side = Side.BUY, code: str = "AAA"):
    """最小 ``OrderResult``：core 契约按 status 校验 shares/价格/原因，这里只造合法组合。"""
    from backtest_core.contracts import OrderIntent, OrderResult, OrderStatus

    resolved = OrderStatus(status)
    if resolved is OrderStatus.REJECTED:
        order = OrderIntent(instrument_id=code, side=side, shares=100, order_id=order_id)
        return OrderResult(order=order, status=resolved, filled_shares=0, fill_price=None,
                           fees=0.0, reason="limit_up")
    order = OrderIntent(instrument_id=code, side=side, shares=100, order_id=order_id)
    return OrderResult(order=order, status=resolved, filled_shares=filled_shares,
                       fill_price=10.0, fees=5.0, reason=None)


class TestLedgerOrderAlignment(unittest.TestCase):
    """`verify_ledger(expected_trades=...)`：已终态订单必须恰好一条去重 TERMINAL。"""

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
        # 两条 TERMINAL 的 event_id/sequence 不同 → 结构校验通过但语义重复
        verification = verify_ledger(self.path, expected_trades=[_order_result("o1")])
        self.assertFalse(verification.ok)
        self.assertTrue(any("expected exactly 1" in error for error in verification.errors))

    def test_orphan_terminal_is_diagnostic_not_error(self):
        """core 尾日清算发 TERMINAL 但不写 order_results：只计数，不判错。"""
        self._write([_snapshot_update(1), _terminal_update(2)])
        verification = verify_ledger(self.path, expected_trades=[])
        self.assertTrue(verification.ok, verification.errors)
        self.assertEqual(verification.order_alignment["orphan_terminals"], 1)
        self.assertEqual(verification.order_alignment["expected_orders"], 0)

    def test_duplicate_order_result_is_an_error(self):
        self._write([_snapshot_update(1), _terminal_update(2)])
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


class TestCompareRawTrades(unittest.TestCase):
    """`compare_raw_trades`：raw 与 ledger 的 status 分层投影比对。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw_path = Path(self.tmp.name) / "trades_raw.jsonl"
        self.ledger_path = Path(self.tmp.name) / "ledger.jsonl"

    def _write_ledger(self, updates) -> None:
        with ExecutionLedgerObserver(self.ledger_path) as observer:
            for update in updates:
                observer.on_update(update)

    def test_filled_layer_matches(self):
        write_raw_trades(self.raw_path, [_trade()])
        self._write_ledger([_snapshot_update(1), _fill_update(2, "f1")])
        comparison = compare_raw_trades(self.raw_path, self.ledger_path)
        self.assertTrue(comparison.ok, comparison.errors)
        self.assertEqual(comparison.compared["filled"], (1, 100, 1, 100))

    def test_forced_exit_folds_into_filled_layer(self):
        locked = _trade(side=Side.SELL, status=EventStatus.LOCKED, shares=0, fill_id=None,
                        reason=ReasonCode.LOCKED_POSITION, price=None, amount=0.0,
                        commission=0.0)
        real_exit = replace(_trade(side=Side.SELL), status=EventStatus.FORCED_EXIT,
                            reason=ReasonCode.FORCED_EXIT)
        write_raw_trades(self.raw_path, [real_exit, locked])
        self._write_ledger([_snapshot_update(1)])
        comparison = compare_raw_trades(self.raw_path, self.ledger_path)
        self.assertEqual(comparison.raw_detail["forced_exit"], (1, 100))
        self.assertEqual(comparison.raw_detail["locked"], (1, 0))
        # ledger 只有 snapshot → filled 层两边不等，报错且指出层名
        self.assertFalse(comparison.ok)
        self.assertTrue(any("layer 'filled' mismatch" in error for error in comparison.errors))

    def test_rejected_layer_matches(self):
        skipped = _trade(status=EventStatus.SKIPPED, shares=0, fill_id=None,
                         reason=ReasonCode.ZERO_LOT, price=None, amount=0.0, commission=0.0)
        write_raw_trades(self.raw_path, [skipped])
        self._write_ledger([_snapshot_update(1), _terminal_update(2, "rejected")])
        comparison = compare_raw_trades(self.raw_path, self.ledger_path)
        self.assertTrue(comparison.ok, comparison.errors)
        self.assertEqual(comparison.compared["rejected"], (1, 0, 1, 0))

    def test_mismatch_reports_layer(self):
        write_raw_trades(self.raw_path, [_trade()])
        self._write_ledger([_snapshot_update(1)])
        comparison = compare_raw_trades(self.raw_path, self.ledger_path)
        self.assertFalse(comparison.ok)
        self.assertTrue(any("'filled'" in error for error in comparison.errors))

    def test_raw_without_order_id_fails(self):
        record = raw_trade_record(_trade())
        record["order_id"] = None
        self.raw_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        self._write_ledger([_snapshot_update(1)])
        with self.assertRaisesRegex(ValueError, "cannot be grouped by"):
            compare_raw_trades(self.raw_path, self.ledger_path)

    def test_conflicting_identity_for_same_order_fails(self):
        """同一 order_id 在 raw 侧对应两种 (side, code) → 证据自相矛盾，显式失败。"""
        first = _trade()
        second = _trade(side=Side.SELL)
        second = replace(second, fill_id="f2")
        write_raw_trades(self.raw_path, [first, second])
        self._write_ledger([_snapshot_update(1)])
        with self.assertRaisesRegex(ValueError, "evidence is inconsistent"):
            compare_raw_trades(self.raw_path, self.ledger_path)

    def test_side_or_code_mismatch_between_sources_reported(self):
        write_raw_trades(self.raw_path, [_trade()])
        # ledger 侧同一 order 记成了卖出 → 分组键不一致
        sell_update = replace(_fill_update(2, "f1"), trade=replace(
            _fill_update(2, "f1").trade, side=Side.SELL))
        self._write_ledger([_snapshot_update(1), sell_update])
        comparison = compare_raw_trades(self.raw_path, self.ledger_path)
        self.assertFalse(comparison.ok)
        self.assertTrue(any("identifies" in error for error in comparison.errors))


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
        """``strategy_factory`` 复用同一 target 策略构造：NAV/成交逐位相同，仅哈希含工厂身份。"""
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
