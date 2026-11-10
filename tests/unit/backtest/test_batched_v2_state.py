"""分批 episode 状态机骨架测试（成交驱动 + core 持仓事实，纯单测无 GPU/parquet）。

关键回归：
- 发单不推进状态，只有 ``on_fill`` 才推进；
- 部分成交按实际股数累加，同一批多次成交只算一批；
- ``on_terminal(REJECTED)`` 不推进批次，只记 ``unfilled_count``；
- 累计成交 > 0 但 core 快照无持仓 → ``hold_state`` 返回无持仓（不得用累计成交当证据）；
- ``request == 0``：已达标 → COMPLETE；locked / 零手 / 未达标 → WAIT；
- 多次 SNAPSHOT 只更新持仓事实，不改变 episode 的批次/成交状态。
"""

from __future__ import annotations

import unittest
from datetime import date

from backtest_core.contracts import AccountState

from backtest.cnn_adapter.batched_v2 import (
    BatchedEpisodeBook,
    EpisodeState,
    HoldState,
    ZeroRequestKind,
    classify_zero_request,
)

DAY = date(2026, 3, 2)


def _state(*, positions: dict[str, float] | None = None,
           locked: dict[str, float] | None = None, cash: float = 1_000.0) -> AccountState:
    positions = dict(positions or {})
    return AccountState(
        cash=cash, available_cash=cash, positions=positions,
        locked=dict(locked or {}), cost={code: 10.0 for code in positions},
        last_marks={code: 10.0 for code in positions},
    )


class _PositionView:
    def __init__(self, shares: int) -> None:
        self.shares = shares
        self.cost = 10.0
        self.price = 10.0
        self.market_value = shares * 10.0


class _AccountViewStub:
    """``AccountView`` 形状替身：positions 为 PositionView，locked 为 int 映射。"""

    def __init__(self, positions: dict[str, int], locked: dict[str, int] | None = None) -> None:
        self.cash = 1_000.0
        self.available_cash = 1_000.0
        self.positions = {code: _PositionView(shares) for code, shares in positions.items()}
        self.locked = dict(locked or {})
        self.nav = 1_000.0


class TestEpisodeStateConstruction(unittest.TestCase):
    def test_rejects_empty_identity(self):
        with self.assertRaises(ValueError):
            EpisodeState(code="", episode_id="ep")
        with self.assertRaises(ValueError):
            EpisodeState(code="AAA", episode_id="")
        with self.assertRaises(ValueError):
            EpisodeState(code="AAA", episode_id="ep", filled_shares=-1)

    def test_defaults_are_zero_and_not_exited(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        self.assertEqual(episode.tranches_issued, 0)
        self.assertEqual(episode.tranches_filled, 0)
        self.assertEqual(episode.filled_shares, 0)
        self.assertFalse(episode.exit_started)
        self.assertEqual(episode.exit_tranches_done, 0)
        self.assertFalse(episode.abandoned)


class TestIssueDoesNotAdvance(unittest.TestCase):
    def test_note_issue_only_records_bookkeeping(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.note_issue("o2", 1)
        self.assertEqual(episode.tranches_issued, 2)
        self.assertEqual(episode.tranches_filled, 0)
        self.assertEqual(episode.filled_shares, 0)
        self.assertEqual(episode.tranche_of("o1"), 0)
        self.assertEqual(episode.tranche_of("o2"), 1)
        self.assertIsNone(episode.tranche_of("missing"))

    def test_duplicate_order_id_rejected(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.note_issue("o1", 0)
        with self.assertRaises(ValueError):
            episode.note_issue("o1", 1)

    def test_issue_does_not_make_hold_state_positive(self):
        """发单后（尚无快照/无成交）不得认为已持仓。"""
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        episode.note_issue("o1", 0)
        hold = book.hold_state("AAA")
        self.assertFalse(hold.known)
        self.assertFalse(hold.holds)
        self.assertFalse(episode.is_target_met(hold))


class TestFillAdvances(unittest.TestCase):
    def test_on_fill_accumulates_shares_and_tranches(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.note_issue("o2", 1)
        self.assertTrue(episode.on_fill("f1", 400, order_id="o1"))
        self.assertEqual(episode.filled_shares, 400)
        self.assertEqual(episode.tranches_filled, 1)
        self.assertTrue(episode.on_fill("f2", 600, order_id="o2"))
        self.assertEqual(episode.filled_shares, 1_000)
        self.assertEqual(episode.tranches_filled, 2)

    def test_partial_fill_uses_actual_shares(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 300, order_id="o1")
        self.assertEqual(episode.filled_shares, 300)
        self.assertFalse(episode.is_target_met(HoldState(
            code="AAA", known=True, holds=True, shares=300, locked_shares=300,
            sellable_shares=0)))

    def test_same_tranche_multiple_fills_count_once(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 300, order_id="o1")
        episode.on_fill("f2", 200, order_id="o1")
        self.assertEqual(episode.filled_shares, 500)
        self.assertEqual(episode.tranches_filled, 1)
        self.assertEqual(episode.filled_shares_of("o1"), 500)

    def test_same_tranche_across_attempts_counts_once(self):
        """P1-a 回归：同一逻辑 tranche 的多个 attempt（不同 order_id）只计一批。"""
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 100, order_id="o1")
        episode.note_issue("o2", 0)
        episode.on_fill("f2", 100, order_id="o2")
        self.assertEqual(episode.filled_shares, 200)
        self.assertEqual(episode.tranches_filled, 1)

    def test_distinct_tranches_across_orders_count_separately(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.note_issue("o2", 1)
        episode.on_fill("f1", 100, order_id="o1")
        episode.on_fill("f2", 100, order_id="o2")
        self.assertEqual(episode.tranches_filled, 2)

    def test_unregistered_order_falls_back_to_order_key(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.on_fill("f1", 100, order_id="ghost")
        episode.on_fill("f2", 100, order_id="ghost")
        self.assertEqual(episode.tranches_filled, 1)

    def test_duplicate_fill_id_is_noop(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.note_issue("o1", 0)
        self.assertTrue(episode.on_fill("f1", 100, order_id="o1"))
        self.assertFalse(episode.on_fill("f1", 100, order_id="o1"))
        self.assertEqual(episode.filled_shares, 100)
        self.assertEqual(episode.tranches_filled, 1)

    def test_invalid_fill_arguments_rejected(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        with self.assertRaises(ValueError):
            episode.on_fill("", 100, order_id="o1")
        with self.assertRaises(ValueError):
            episode.on_fill("f1", 0, order_id="o1")
        with self.assertRaises(ValueError):
            episode.on_fill("f1", 100, order_id="")

    def test_fill_without_order_id_falls_back_to_fill_keyed_tranche(self):
        """降级口径：无 order_id 时每笔成交单独计一批（调用方须保留 fill_id 以便还原）。"""
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.on_fill("f1", 100)
        episode.on_fill("f2", 200)
        self.assertEqual(episode.filled_shares, 300)
        self.assertEqual(episode.tranches_filled, 2)
        self.assertFalse(episode.on_fill("f2", 200))


class TestTerminalDoesNotAdvance(unittest.TestCase):
    def test_rejected_records_unfilled_only(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_terminal("o1", "rejected")
        self.assertEqual(episode.tranches_filled, 0)
        self.assertEqual(episode.filled_shares, 0)
        self.assertEqual(episode.unfilled_count, 1)
        self.assertEqual(episode.terminal_status_of("o1"), "rejected")

    def test_skipped_and_locked_count_as_unfilled(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.note_issue("o1", 0)
        episode.note_issue("o2", 1)
        episode.on_terminal("o1", "SKIPPED")
        episode.on_terminal("o2", "locked")
        self.assertEqual(episode.unfilled_count, 2)
        self.assertEqual(episode.tranches_filled, 0)

    def test_filled_terminal_is_not_unfilled(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 100, order_id="o1")
        episode.on_terminal("o1", "filled")
        self.assertEqual(episode.unfilled_count, 0)

    def test_repeated_terminal_is_counted_once(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.note_issue("o1", 0)
        episode.on_terminal("o1", "rejected")
        episode.on_terminal("o1", "rejected")
        self.assertEqual(episode.unfilled_count, 1)

    def test_conflicting_terminal_status_raises(self):
        """P1-b 回归：同一订单报出两种终态即证据矛盾，必须显式失败。"""
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.note_issue("a1", 0)
        episode.on_terminal("a1", "filled")
        with self.assertRaisesRegex(ValueError, "refusing conflicting status"):
            episode.on_terminal("a1", "rejected")
        self.assertEqual(episode.terminal_status_of("a1"), "filled")

    def test_conflicting_terminal_status_is_case_insensitive(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.note_issue("a1", 0)
        episode.on_terminal("a1", "FILLED")
        episode.on_terminal("a1", "filled")
        with self.assertRaises(ValueError):
            episode.on_terminal("a1", "Rejected")

    def test_same_terminal_status_idempotent_with_mixed_case(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        episode.note_issue("a1", 0)
        episode.on_terminal("a1", "rejected")
        episode.on_terminal("a1", "REJECTED")
        self.assertEqual(episode.unfilled_count, 1)


class TestHoldStateFromCore(unittest.TestCase):
    def test_no_snapshot_is_unknown_not_flat(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        hold = book.hold_state("AAA")
        self.assertFalse(hold.known)
        self.assertFalse(hold.holds)
        self.assertFalse(hold.is_flat)

    def test_account_state_snapshot_drives_hold_fact(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        book.on_snapshot(_state(positions={"AAA": 500}, locked={"AAA": 200}))
        hold = book.hold_state("AAA")
        self.assertTrue(hold.known)
        self.assertTrue(hold.holds)
        self.assertEqual(hold.shares, 500)
        self.assertEqual(hold.locked_shares, 200)
        self.assertEqual(hold.sellable_shares, 300)

    def test_account_view_shapes_are_also_accepted(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        book.on_snapshot(_AccountViewStub({"AAA": 800}))
        self.assertEqual(book.hold_state("AAA").shares, 800)

    def test_cumulative_fill_without_position_is_flat(self):
        """关键回归：卖出/送转/携带都会让累计成交为正，但快照里没有持仓。"""
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 1_000, order_id="o1")
        book.on_snapshot(_state(positions={}))
        hold = book.hold_state("AAA")
        self.assertTrue(hold.known)
        self.assertFalse(hold.holds)
        self.assertTrue(hold.is_flat)
        self.assertFalse(episode.is_target_met(hold))

    def test_zero_share_entry_is_treated_as_absent(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        book.on_snapshot(_state(positions={"AAA": 0}))
        self.assertFalse(book.hold_state("AAA").holds)

    def test_locked_cannot_exceed_shares(self):
        """core 契约已拒绝 locked > positions；本层对形状替身同样做防御性收敛。"""
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        with self.assertRaises(ValueError):
            _state(positions={"AAA": 100}, locked={"AAA": 500})
        book.on_snapshot(_AccountViewStub({"AAA": 100}, {"AAA": 500}))
        hold = book.hold_state("AAA")
        self.assertEqual(hold.locked_shares, 100)
        self.assertEqual(hold.sellable_shares, 0)


class TestZeroRequestClassification(unittest.TestCase):
    def _met(self) -> tuple[EpisodeState, HoldState]:
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 1_000, order_id="o1")
        return episode, HoldState(code="AAA", known=True, holds=True, shares=1_000,
                                  locked_shares=0, sellable_shares=1_000)

    def test_target_met_is_complete(self):
        episode, hold = self._met()
        decision = classify_zero_request(episode, hold)
        self.assertIs(decision.kind, ZeroRequestKind.COMPLETE)
        self.assertTrue(decision.is_complete)
        self.assertEqual(decision.reason, "target_met")

    def test_locked_is_wait_not_complete(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 100, order_id="o1")
        hold = HoldState(code="AAA", known=True, holds=True, shares=100,
                         locked_shares=100, sellable_shares=0)
        decision = classify_zero_request(episode, hold)
        self.assertIs(decision.kind, ZeroRequestKind.WAIT)
        self.assertEqual(decision.reason, "locked")

    def test_zero_lot_is_wait(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        hold = HoldState(code="AAA", known=True, holds=False, shares=0,
                         locked_shares=0, sellable_shares=0)
        decision = classify_zero_request(episode, hold, lot_zero=True)
        self.assertIs(decision.kind, ZeroRequestKind.WAIT)
        self.assertEqual(decision.reason, "zero_lot")

    def test_underfilled_is_wait(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 400, order_id="o1")
        hold = HoldState(code="AAA", known=True, holds=True, shares=400,
                         locked_shares=0, sellable_shares=400)
        decision = classify_zero_request(episode, hold)
        self.assertIs(decision.kind, ZeroRequestKind.WAIT)
        self.assertEqual(decision.reason, "underfilled")

    def test_unknown_state_is_wait(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        decision = classify_zero_request(episode, HoldState(
            code="AAA", known=False, holds=False, shares=0,
            locked_shares=0, sellable_shares=0))
        self.assertIs(decision.kind, ZeroRequestKind.WAIT)
        self.assertEqual(decision.reason, "state_unknown")

    def test_book_delegates_to_classifier(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 1_000, order_id="o1")
        book.on_snapshot(_state(positions={"AAA": 1_000}))
        self.assertTrue(book.zero_request_decision("AAA").is_complete)
        book.on_snapshot(_state(positions={}))
        self.assertFalse(book.zero_request_decision("AAA").is_complete)
        with self.assertRaises(KeyError):
            book.zero_request_decision("BBB")


class TestBookOrderDispatch(unittest.TestCase):
    """订单级入口：``order_id → code`` 分派，未知订单显式失败（不静默丢拒绝）。"""

    def test_note_issue_registers_order_mapping_without_advancing(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        book.note_issue("AAA", "o1", 0)
        self.assertEqual(book.code_for_order("o1"), "AAA")
        self.assertEqual(episode.tranches_issued, 1)
        self.assertEqual(episode.tranches_filled, 0)
        self.assertEqual(episode.filled_shares, 0)

    def test_fill_dispatched_by_order_id(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        book.note_issue("AAA", "o1", 0)
        self.assertTrue(book.on_fill(order_id="o1", fill_id="f1", shares=400))
        self.assertEqual(episode.filled_shares, 400)
        self.assertEqual(episode.tranches_filled, 1)
        self.assertFalse(book.on_fill(order_id="o1", fill_id="f1", shares=400))

    def test_terminal_dispatched_by_order_id(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA")
        book.note_issue("AAA", "o1", 0)
        book.on_terminal("o1", "rejected")
        self.assertEqual(episode.unfilled_count, 1)
        self.assertEqual(episode.tranches_filled, 0)

    def test_unknown_order_fails_closed(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        with self.assertRaises(KeyError):
            book.on_fill(order_id="ghost", fill_id="f1", shares=100)
        with self.assertRaises(KeyError):
            book.on_terminal("ghost", "rejected")
        # 显式 code 可绕过映射（跨折携带等场景），但仍要求 episode 存在
        with self.assertRaises(KeyError):
            book.on_fill(order_id=None, fill_id="f1", shares=100, code="BBB")

    def test_explicit_code_dispatch_when_order_unregistered(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        book.on_fill(order_id=None, fill_id="f1", shares=300, code="AAA")
        self.assertEqual(episode.filled_shares, 300)
        book.on_terminal("ghost", "locked", code="AAA")
        self.assertEqual(episode.unfilled_count, 1)

    def test_close_episode_clears_order_mapping(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        book.note_issue("AAA", "o1", 0)
        book.close_episode("AAA")
        self.assertIsNone(book.code_for_order("o1"))


class TestInitialHold(unittest.TestCase):
    """``open_episode(initial_hold=...)``：冷启动已知起点的显式入口。"""

    def test_initial_hold_makes_first_day_not_wait(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000, initial_hold=HoldState(
            code="AAA", known=True, holds=True, shares=1_000, locked_shares=0,
            sellable_shares=1_000))
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 1_000, order_id="o1")
        hold = book.hold_state("AAA")
        self.assertTrue(hold.known)
        self.assertTrue(hold.holds)
        decision = book.zero_request_decision("AAA")
        self.assertIs(decision.kind, ZeroRequestKind.COMPLETE)

    def test_without_initial_hold_first_day_waits(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 1_000, order_id="o1")
        self.assertFalse(book.hold_state("AAA").known)
        decision = book.zero_request_decision("AAA")
        self.assertIs(decision.kind, ZeroRequestKind.WAIT)
        self.assertEqual(decision.reason, "state_unknown")

    def test_initial_hold_flat_start_is_known_and_empty(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA", initial_hold=HoldState(
            code="AAA", known=True, holds=False, shares=0, locked_shares=0,
            sellable_shares=0))
        hold = book.hold_state("AAA")
        self.assertTrue(hold.known)
        self.assertFalse(hold.holds)
        self.assertTrue(hold.is_flat)

    def test_snapshot_overrides_initial_hold(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA", initial_hold=HoldState(
            code="AAA", known=True, holds=True, shares=500, locked_shares=0,
            sellable_shares=500))
        self.assertEqual(book.hold_state("AAA").shares, 500)
        book.on_snapshot(_state(positions={"AAA": 200}))
        self.assertEqual(book.hold_state("AAA").shares, 200)

    def test_initial_hold_validated(self):
        book = BatchedEpisodeBook()
        with self.assertRaises(TypeError):
            book.open_episode("AAA", initial_hold={"shares": 100})
        with self.assertRaises(ValueError):
            book.open_episode("AAA", initial_hold=HoldState(
                code="BBB", known=True, holds=True, shares=100, locked_shares=0,
                sellable_shares=100))
        with self.assertRaises(ValueError):
            book.open_episode("AAA", initial_hold=HoldState(
                code="AAA", known=False, holds=False, shares=0, locked_shares=0,
                sellable_shares=0))

    def test_closed_episode_drops_seed(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA", initial_hold=HoldState(
            code="AAA", known=True, holds=True, shares=500, locked_shares=0,
            sellable_shares=500))
        book.close_episode("AAA")
        self.assertFalse(book.hold_state("AAA").known)


class TestSnapshotsDoNotMutateEpisodes(unittest.TestCase):
    def test_multiple_snapshots_leave_episode_state_intact(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 600, order_id="o1")
        baseline = (episode.tranches_issued, episode.tranches_filled,
                    episode.filled_shares, episode.exit_tranches_done,
                    episode.abandoned)
        for shares in (600, 600, 500, 0, 800):
            book.on_snapshot(_state(positions={"AAA": shares} if shares else {}))
            self.assertEqual((episode.tranches_issued, episode.tranches_filled,
                              episode.filled_shares, episode.exit_tranches_done,
                              episode.abandoned), baseline)
        self.assertEqual(book.hold_state("AAA").shares, 800)

    def test_snapshot_does_not_advance_tranche_counts(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        book.on_snapshot(_state(positions={"AAA": 1_000}))
        self.assertEqual(episode.tranches_filled, 0)
        self.assertEqual(episode.filled_shares, 0)


class TestBookLifecycle(unittest.TestCase):
    def test_open_close_and_duplicate_open(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA")
        self.assertEqual(episode.episode_id, "AAA#1")
        self.assertEqual(book.codes, ("AAA",))
        self.assertEqual(book.episodes, (episode,))
        with self.assertRaises(ValueError):
            book.open_episode("AAA")
        self.assertIs(book.close_episode("AAA"), episode)
        self.assertIsNone(book.episode("AAA"))
        with self.assertRaises(KeyError):
            book.close_episode("AAA")

    def test_custom_episode_id(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", episode_id="custom")
        self.assertEqual(episode.episode_id, "custom")

    def test_abandon_requires_flat_snapshot_and_issued_tranches(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", target_shares=1_000)
        book.on_snapshot(_state(positions={}))
        self.assertFalse(book.abandon_if_unfilled("AAA"))
        episode.note_issue("o1", 0)
        self.assertTrue(book.abandon_if_unfilled("AAA"))
        self.assertTrue(episode.abandoned)

    def test_abandon_blocked_while_holding(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA")
        episode.note_issue("o1", 0)
        book.on_snapshot(_state(positions={"AAA": 100}))
        self.assertFalse(book.abandon_if_unfilled("AAA"))
        self.assertFalse(episode.abandoned)

    def test_abandon_blocked_before_any_snapshot(self):
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA")
        episode.note_issue("o1", 0)
        self.assertFalse(book.abandon_if_unfilled("AAA"))

    def test_snapshot_requires_positions_mapping(self):
        book = BatchedEpisodeBook()
        with self.assertRaises(TypeError):
            book.on_snapshot(object())


class TestIdentityAllocation(unittest.TestCase):
    """身份原语归 book：episode_id / order_id 在 book 生命周期内只增不复用。"""

    def test_episode_id_not_reused_after_close(self):
        book = BatchedEpisodeBook()
        first = book.open_episode("AAA")
        self.assertEqual(first.episode_id, "AAA#1")
        book.close_episode("AAA")
        second = book.open_episode("AAA")
        self.assertEqual(second.episode_id, "AAA#2")
        self.assertNotEqual(second.episode_id, first.episode_id)
        self.assertEqual(book.seen_episode_ids, {"AAA#1", "AAA#2"})

    def test_explicit_episode_id_reuse_rejected(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA", episode_id="AAA#1")
        book.close_episode("AAA")
        with self.assertRaisesRegex(ValueError, "already used in this book"):
            book.open_episode("AAA", episode_id="AAA#1")

    def test_seen_order_ids_survive_close(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        book.note_issue("AAA", "o1", 0)
        book.close_episode("AAA")
        self.assertIn("o1", book.seen_order_ids)
        book.open_episode("AAA")
        with self.assertRaisesRegex(ValueError, "already used in this book"):
            book.note_issue("AAA", "o1", 0)

    def test_order_id_counter_is_monotonic_across_episodes(self):
        book = BatchedEpisodeBook()
        first = book.open_episode("AAA")
        o1 = book.next_order_id(first.episode_id, "buy", 0)
        book.note_issue("AAA", o1, 0)
        book.close_episode("AAA")
        second = book.open_episode("AAA")
        o2 = book.next_order_id(second.episode_id, "buy", 0)
        self.assertNotEqual(o1, o2)
        self.assertGreater(book.order_seq, 1)

    def test_seed_identities_blocks_rebuilt_book_from_reusing_history(self):
        """book 重建时必须能声明历史 id，否则计数器归零会与上一段生命周期撞号。"""
        book = BatchedEpisodeBook()
        book.seed_identities(episode_ids=["AAA#1"], order_ids=["AAA#1:buy:0:1"],
                            order_seq=1, episode_cycle={"AAA": 1})
        episode = book.open_episode("AAA")
        self.assertEqual(episode.episode_id, "AAA#2")
        order_id = book.next_order_id(episode.episode_id, "buy", 0)
        self.assertEqual(order_id, "AAA#2:buy:0:2")
        self.assertNotIn(order_id, book.seen_order_ids)

    def test_seed_identities_rejected_after_episode_open(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        with self.assertRaisesRegex(ValueError, "before any episode is open"):
            book.seed_identities(episode_ids=["BBB#1"])


if __name__ == "__main__":
    unittest.main()
