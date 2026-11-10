"""成交驱动的分批下单生成器测试（``BatchedOrdersStrategy``，纯 CPU、无 parquet/GPU）。

覆盖点（与 ``test_batched_v2_counterexamples`` 的 C1–C5 契约互补）：

- **发单不推进、成交才推进**：``orders_for`` 发出第一腿后，state 的
  ``tranches_issued`` 增加而 ``tranches_settled``/``tranches_filled``/``filled_shares``
  不变；只有 ``on_update`` 的 FILL/TERMINAL 才推进日程。
- 同一腿在途时不得叠发下一腿（core 无撤单）。
- 退出分片：A 腿按 ``target - filled`` 刷新请求，B 腿在 ``k_exit`` 之后才发。
- 零请求分类：``request == 0`` 必须给出 ``classify_zero_request`` 的原因，不得静默跳过。
- 残余批次放弃：续建腿名次掉出 ``entry_band`` → 取消剩余腿并记
  ``cancelled_continuation_count``。
- ``entry_band`` 语义是候选带名次（100），不受 ``max_holdings`` 封顶；
  续建腿用 ``rank <= entry_band`` 复核，不是 ``rank <= max_holdings``。
- 25,000 元最低佣金绑定门槛**不参与**预算：``cash_amount`` 只由 ``episode_target`` 决定。
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta

from backtest_core.contracts import (
    AccountState,
    EventStatus,
    ExecutionPhase,
    ExecutionUpdate,
    Side,
    TradeEvent,
)

from backtest.cnn_adapter.batched_v2 import (
    BatchedEpisodeBook,
    BatchedOrdersStrategy,
    BatchedPolicyV2,
    EpisodeState,
    classify_zero_request,
    tranche_weights,
)

DAY0 = date(2026, 3, 2)
DAYS = tuple(date(2026, 3, 2) for _ in range(1)) + tuple(
    date(2026, 3, 2 + offset) for offset in range(1, 12))
SIGNAL_TIME = datetime(2026, 3, 2, 15, 0, tzinfo=UTC)


@dataclass(frozen=True)
class _Prediction:
    instrument_id: str
    value: float


class _FixedAdapter:
    def __init__(self, scores: dict[str, float], days: tuple[date, ...] = DAYS) -> None:
        self._scores = dict(scores)
        self._days = tuple(days)

    @property
    def available_dates(self) -> tuple[date, ...]:
        return self._days

    def predictions_for_date(self, trading_date: date) -> tuple[_Prediction, ...]:
        if trading_date not in self._days:
            return ()
        return tuple(_Prediction(code, score) for code, score in self._scores.items())


class _VarAdapter(_FixedAdapter):
    """按日可变排名：``schedule[day]`` 覆盖基础分数（模拟名次滑落）。"""

    def __init__(self, scores: dict[str, float], schedule: dict[date, dict[str, float]],
                 days: tuple[date, ...] = DAYS) -> None:
        super().__init__(scores, days)
        self._schedule = dict(schedule)

    def predictions_for_date(self, trading_date: date) -> tuple[_Prediction, ...]:
        if trading_date not in self._days:
            return ()
        scores = self._schedule.get(trading_date, self._scores)
        return tuple(_Prediction(code, score) for code, score in scores.items())


class _ViewPosition:
    def __init__(self, shares: int, price: float = 10.0) -> None:
        self.shares = shares
        self.cost = price
        self.price = price
        self.market_value = shares * price


class _AccountView:
    def __init__(self, positions: dict[str, int], locked: dict[str, int] | None = None,
                 available_cash: float = 1_000_000.0) -> None:
        self.cash = available_cash
        self.available_cash = available_cash
        self.positions = {code: _ViewPosition(shares) for code, shares in positions.items()}
        self.locked = dict(locked or {})
        self.nav = available_cash


class _Occupancy:
    def __init__(self, codes: set[str]) -> None:
        self.occupied_codes = frozenset(codes)


def _state(*, cash: float = 1_000_000.0, positions: dict[str, float] | None = None,
           locked: dict[str, float] | None = None) -> AccountState:
    positions = dict(positions or {})
    return AccountState(cash=cash, available_cash=cash, positions=positions,
                        locked=dict(locked or {}),
                        cost={code: 10.0 for code in positions},
                        last_marks={code: 10.0 for code in positions})


_UPDATE_SEQ = [0]


def _update(*, phase: ExecutionPhase, order_id: str | None, trading_date: date,
            trade: TradeEvent | None = None, status: str | None = None,
            pre: AccountState | None = None, post: AccountState | None = None) -> ExecutionUpdate:
    _UPDATE_SEQ[0] += 1
    pre = _state() if pre is None else pre
    post = pre if post is None else post
    return ExecutionUpdate(
        event_id=f"test:execution:{_UPDATE_SEQ[0]}", sequence_no=_UPDATE_SEQ[0],
        phase=phase, trading_date=trading_date, episode_id=None, order_id=order_id,
        attempt_id=f"{order_id}:attempt:1" if order_id else None,
        fill_id=f"{order_id}:attempt:1:fill:1" if trade is not None else None,
        trade=trade, pre_state=pre, post_state=post,
        cash_delta=post.cash - pre.cash, order_status=status)


def _buy_trade(*, order_id: str, code: str = "AAA", shares: int, day: date) -> TradeEvent:
    return TradeEvent(
        signal_time=datetime.combine(day, datetime.min.time(), tzinfo=UTC),
        execution_time=datetime.combine(day, datetime.min.time(), tzinfo=UTC)
        + timedelta(minutes=1),
        instrument_id=code, side=Side.BUY, shares=shares, base_price=10.0,
        execution_price=10.0, amount=shares * 10.0, commission=5.0, stamp_tax=0.0,
        transfer_fee=0.01, slippage_cost=0.0, participation=None,
        status=EventStatus.FILLED, reason=None, order_id=order_id,
        fill_id=f"{order_id}:attempt:1:fill:1", sequence_no=1)


def _sell_trade(*, order_id: str, code: str = "AAA", shares: int, day: date) -> TradeEvent:
    return TradeEvent(
        signal_time=datetime.combine(day, datetime.min.time(), tzinfo=UTC),
        execution_time=datetime.combine(day, datetime.min.time(), tzinfo=UTC)
        + timedelta(minutes=1),
        instrument_id=code, side=Side.SELL, shares=shares, base_price=10.0,
        execution_price=10.0, amount=shares * 10.0, commission=5.0, stamp_tax=0.0,
        transfer_fee=0.01, slippage_cost=0.0, participation=None,
        status=EventStatus.FILLED, reason=None, order_id=order_id,
        fill_id=f"{order_id}:attempt:1:fill:1", sequence_no=1)


def _fill_after_buy(*, pre: AccountState, code: str, shares: int) -> AccountState:
    held = pre.positions.get(code, 0.0) + shares
    spent = shares * 10.0 + 5.01
    return _state(cash=pre.cash - spent,
                  positions={**pre.positions, code: held},
                  locked={**pre.locked, code: held})


def _orders(strategy: BatchedOrdersStrategy, *, day: date, account: _AccountView):
    return strategy.orders_for(trading_date=day, signal_time=datetime.combine(day, datetime.min.time(), tzinfo=UTC),
                               account=account, market=None)


class TestWeightsAndPolicy(unittest.TestCase):
    def test_weight_table(self):
        self.assertEqual(tranche_weights(2, "equal"), (0.5, 0.5))
        self.assertAlmostEqual(sum(tranche_weights(3, "front")), 1.0)
        with self.assertRaises(ValueError):
            tranche_weights(4, "equal")

    def test_entry_band_is_rank_ceiling_not_slots(self):
        """``entry_band=100``（候选带）在 ``max_holdings=10`` 下必须合法。"""
        policy = BatchedPolicyV2(entry_band=100, max_holdings=10, exit_rank=600)
        self.assertEqual(policy.entry_band, 100)
        self.assertEqual(policy.max_holdings, 10)

    def test_exit_rank_must_not_be_tighter_than_entry(self):
        with self.assertRaises(ValueError):
            BatchedPolicyV2(entry_band=100, exit_rank=50)

    def test_default_policy_matches_frozen_note(self):
        policy = BatchedPolicyV2()
        self.assertEqual(policy.entry_band, 100)
        self.assertEqual(policy.exit_rank, 600)
        self.assertEqual(policy.tranches, 1)
        self.assertEqual(policy.exit_tranches, 1)
        self.assertEqual(policy.cash_reserve, 0.0)


class TestIssueDoesNotAdvance(unittest.TestCase):
    """ISSUED ≠ HELD：``orders_for`` 发单后不得推进任何成交/日程进度。"""

    def test_first_tranche_issue_advances_only_issued_count(self):
        adapter = _FixedAdapter({"AAA": 3.0, "BBB": 2.0, "CCC": 1.0})
        policy = BatchedPolicyV2(tranches=2, interval=3, entry_band=100, exit_rank=600)
        strategy = BatchedOrdersStrategy(adapter, policy)
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        self.assertEqual([order.side for order in orders], [Side.BUY] * 3)
        for order in orders:
            episode = strategy.book.episode(order.instrument_id)
            self.assertIsNotNone(episode)
            self.assertEqual(episode.tranches_issued, 1)
            self.assertEqual(episode.tranches_settled, 0)
            self.assertEqual(episode.tranches_filled, 0)
            self.assertEqual(episode.filled_shares, 0)
            self.assertFalse(episode.is_target_met(strategy.book.hold_state(order.instrument_id)))

    def test_second_tranche_not_issued_while_first_in_flight(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=2, interval=1, entry_band=100, exit_rank=600)
        strategy = BatchedOrdersStrategy(adapter, policy)
        first = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        self.assertEqual(len(first), 1)
        # 第二天：已发但未收到任何回报 → 不得叠发（core 无撤单）
        second = _orders(strategy, day=DAYS[1], account=_AccountView({}))
        self.assertEqual(second, ())

    def test_second_tranche_issued_after_terminal(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=2, interval=1, entry_band=100, exit_rank=600)
        strategy = BatchedOrdersStrategy(adapter, policy)
        first = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        order_id = first[0].order_id
        # TERMINAL(filled) 推进日程，但不推进 filled_shares
        episode = strategy.book.episode("AAA")
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=order_id,
                                   trading_date=DAYS[0], status="filled"))
        self.assertEqual(episode.tranches_settled, 1)
        self.assertEqual(episode.tranches_filled, 0)
        self.assertEqual(episode.filled_shares, 0)
        # 次日到点：发第二腿
        second = _orders(strategy, day=DAYS[1], account=_AccountView({"AAA": 300}))
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0].side, Side.BUY)

    def test_second_tranche_waits_for_interval_from_start(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=2, interval=3, entry_band=100, exit_rank=600)
        strategy = BatchedOrdersStrategy(adapter, policy)
        first = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=first[0].order_id,
                                   trading_date=DAYS[0], status="filled"))
        for offset in (1, 2):
            self.assertEqual(_orders(strategy, day=DAYS[offset],
                                     account=_AccountView({"AAA": 300})), ())
        third = _orders(strategy, day=DAYS[3], account=_AccountView({"AAA": 300}))
        self.assertEqual(len(third), 1)


class TestFillAdvances(unittest.TestCase):
    """FILL 才推进 ``filled_shares`` / ``tranches_filled``。"""

    def test_buy_fill_accumulates_shares_and_spend(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=2, interval=1, entry_band=100, exit_rank=600)
        strategy = BatchedOrdersStrategy(adapter, policy)
        first = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        order_id = first[0].order_id
        pre = _state()
        post = _fill_after_buy(pre=pre, code="AAA", shares=300)
        strategy.on_update(_update(phase=ExecutionPhase.FILL, order_id=order_id,
                                   trading_date=DAYS[0],
                                   trade=_buy_trade(order_id=order_id, shares=300, day=DAYS[0]),
                                   pre=pre, post=post))
        episode = strategy.book.episode("AAA")
        self.assertEqual(episode.filled_shares, 300)
        self.assertEqual(episode.tranches_filled, 1)
        self.assertAlmostEqual(episode.spent_cash, 3_005.01)
        self.assertEqual(strategy.book.hold_state("AAA").shares, 300)

    def test_sell_fill_does_not_touch_entry_totals(self):
        adapter = _FixedAdapter({"AAA": 3.0, "ZZZ": 9.0})
        policy = BatchedPolicyV2(tranches=1, exit_tranches=1, entry_band=1, exit_rank=1,
                                 max_holdings=1)
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA")
        episode.start_index = 0
        episode.tranches_issued = 1
        episode.tranches_settled = 1
        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        account = _AccountView({"AAA": 500})
        sells = _orders(strategy, day=DAYS[0], account=account)
        sell = next(order for order in sells if order.side is Side.SELL)
        pre = _state(cash=0.0, positions={"AAA": 500.0})
        post = _state(cash=4_994.99)
        strategy.on_update(_update(phase=ExecutionPhase.FILL, order_id=sell.order_id,
                                   trading_date=DAYS[0],
                                   trade=_sell_trade(order_id=sell.order_id, shares=500, day=DAYS[0]),
                                   pre=pre, post=post))
        self.assertEqual(episode.filled_shares, 0)
        self.assertEqual(episode.tranches_filled, 0)
        self.assertEqual(episode.exit_filled_shares, 500)
        self.assertEqual(episode.exit_tranches_done, 1)


class TestExitSlicing(unittest.TestCase):
    """退出分片：A 腿按 ``target - filled`` 刷新，B 腿在 ``k_exit`` 之后。"""

    def _strategy(self, *, exit_tranches: int, exit_interval: int = 3) -> BatchedOrdersStrategy:
        adapter = _FixedAdapter({"AAA": 0.1, "ZZZ": 9.0})
        policy = BatchedPolicyV2(tranches=1, exit_tranches=exit_tranches,
                                 exit_interval=exit_interval, entry_band=1, exit_rank=1,
                                 max_holdings=1)
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA")
        episode.start_index = 0
        episode.tranches_issued = 1
        episode.tranches_settled = 1
        return BatchedOrdersStrategy(adapter, policy, book=book)

    def test_two_tranche_exit_a_leg_then_b_leg(self):
        strategy = self._strategy(exit_tranches=2, exit_interval=3)
        episode = strategy.book.episode("AAA")
        held = _state(cash=0.0, positions={"AAA": 1_000.0})
        sells = _orders(strategy, day=DAYS[0], account=_AccountView({"AAA": 1_000}))
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].shares, 500)
        self.assertEqual(episode.exit_leg_a_target, 500)
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=sells[0].order_id,
                                   trading_date=DAYS[0], status="filled", pre=held, post=held))
        # A 腿未成交 → 仍 A 腿，请求不变
        again = _orders(strategy, day=DAYS[1], account=_AccountView({"AAA": 1_000}))
        self.assertEqual(len(again), 1)
        self.assertEqual(again[0].shares, 500)
        # A 腿成交 500 → 记 completed，B 腿在 k_exit 之后
        after_a = _state(cash=4_994.99, positions={"AAA": 500.0})
        strategy.on_update(_update(phase=ExecutionPhase.FILL, order_id=again[0].order_id,
                                   trading_date=DAYS[1],
                                   trade=_sell_trade(order_id=again[0].order_id, shares=500,
                                                     day=DAYS[1]),
                                   pre=held, post=after_a))
        self.assertEqual(episode.exit_filled_shares, 500)
        self.assertEqual(episode.exit_leg_a_completed_index, 1)
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=again[0].order_id,
                                   trading_date=DAYS[1], status="filled",
                                   pre=after_a, post=after_a))
        for offset in (2, 3):
            self.assertEqual(_orders(strategy, day=DAYS[offset],
                                     account=_AccountView({"AAA": 500})), ())
        b_leg = _orders(strategy, day=DAYS[4], account=_AccountView({"AAA": 500}))
        self.assertEqual(len(b_leg), 1)
        self.assertEqual(b_leg[0].shares, 500)

    def test_single_exit_tranche_is_daily_recheck_without_latch(self):
        strategy = self._strategy(exit_tranches=1)
        episode = strategy.book.episode("AAA")
        sells = _orders(strategy, day=DAYS[0], account=_AccountView({"AAA": 1_500},
                                                                   {"AAA": 500}))
        self.assertEqual(sells[0].shares, 1_500)  # 全部 held，不扣 locked
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=sells[0].order_id,
                                   trading_date=DAYS[0], status="rejected"))
        # 次日名次回到带内 → 不再卖（无锁存）
        self.assertEqual(episode.exit_started, False)
        inside_adapter = _FixedAdapter({"AAA": 0.5, "ZZZ": 0.1})
        inside = BatchedOrdersStrategy(
            inside_adapter, BatchedPolicyV2(tranches=1, exit_tranches=1, entry_band=1,
                                            exit_rank=600), book=strategy.book)
        # exit_rank=600 > rank(1) → 不卖
        self.assertEqual(_orders(inside, day=DAYS[1], account=_AccountView({"AAA": 1_500})), ())


class TestZeroRequestClassification(unittest.TestCase):
    """``request == 0`` 必须有明确分类，不得静默跳过。"""

    def test_locked_exit_request_is_wait_with_reason(self):
        adapter = _FixedAdapter({"AAA": 0.1, "ZZZ": 9.0})
        policy = BatchedPolicyV2(tranches=1, exit_tranches=2, entry_band=1, exit_rank=1,
                                 max_holdings=1)
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA")
        episode.start_index = 0
        episode.tranches_issued = 1
        episode.tranches_settled = 1
        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        # 全部锁定 → A 腿请求被可卖量封顶为 0
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({"AAA": 1_000},
                                                                    {"AAA": 1_000}))
        self.assertEqual(orders, ())
        self.assertEqual(episode.zero_request_reason, "locked")
        self.assertEqual(strategy.counters["zero_request_waits"], 1)
        decision = classify_zero_request(episode, strategy.book.hold_state("AAA"))
        self.assertTrue(decision.kind.value == "wait")

    def test_zero_budget_entry_records_reason(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=100, exit_rank=600)
        strategy = BatchedOrdersStrategy(adapter, policy)
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({}, available_cash=0.0))
        self.assertEqual(orders, ())
        self.assertEqual(strategy.counters["zero_request_waits"], 0)  # 无候选开箱即无请求


class TestContinuationAbandon(unittest.TestCase):
    """续建腿名次掉出 ``entry_band`` → 取消剩余腿并记账。"""

    def test_rank_drop_cancels_remaining_tranches(self):
        adapter = _VarAdapter(
            {"AAA": 3.0, "BBB": 1.0},
            schedule={DAYS[1]: {"AAA": 0.5, "BBB": 9.0}},
            days=DAYS)
        policy = BatchedPolicyV2(tranches=2, interval=1, entry_band=1, exit_rank=600,
                                 max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy)
        first = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        # entry_band=1 → 只有 rank 1 的 AAA 开箱
        self.assertEqual([order.instrument_id for order in first], ["AAA"])
        episode = strategy.book.episode("AAA")
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=first[0].order_id,
                                   trading_date=DAYS[0], status="filled"))
        second = _orders(strategy, day=DAYS[1], account=_AccountView({"AAA": 300}))
        self.assertEqual(second, ())
        self.assertTrue(episode.abandoned)
        self.assertEqual(strategy.counters["cancelled_continuation_count"], 1)

    def test_rank_inside_band_keeps_tranche_eligible(self):
        """``rank <= entry_band`` 是续建资格；``entry_band=100`` 时 rank 11..100 也必须可续建。"""
        scores = {f"S{rank:03d}": float(1000 - rank) for rank in range(1, 101)}
        adapter = _VarAdapter(scores, schedule={}, days=DAYS)
        policy = BatchedPolicyV2(tranches=2, interval=1, entry_band=100, exit_rank=600,
                                 max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy)
        first = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        self.assertEqual(len(first), 1)  # max_holdings=1 只开一箱
        code = first[0].instrument_id
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=first[0].order_id,
                                   trading_date=DAYS[0], status="filled"))
        # 把该 code 推到 rank 11（仍在 entry_band=100 内）
        shifted = dict(scores)
        shifted[code] = float(1000 - 11)
        for other in (f"S{rank:03d}" for rank in range(1, 101)):
            if other != code and shifted[other] < shifted[code]:
                shifted[other] = shifted[code] - 1.0
        follow_adapter = _VarAdapter(shifted, schedule={},
                                     days=DAYS)
        follow = BatchedOrdersStrategy(follow_adapter, policy, book=strategy.book)
        second = _orders(follow, day=DAYS[1], account=_AccountView({code: 300}))
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0].instrument_id, code)


class TestBudgetIndependentOfMinCommission(unittest.TestCase):
    """25,000 元最低佣金绑定门槛**不参与**预算（不得抬高 ``cash_amount``）。"""

    def test_cash_amount_equals_episode_target_share(self):
        adapter = _FixedAdapter({"AAA": 3.0, "BBB": 2.0})
        policy = BatchedPolicyV2(tranches=2, interval=3, entry_band=100, exit_rank=600,
                                 cash_reserve=0.0)
        strategy = BatchedOrdersStrategy(adapter, policy)
        orders = _orders(strategy, day=DAYS[0],
                         account=_AccountView({}, available_cash=100_000.0))
        self.assertEqual(len(orders), 2)
        episode_target = 100_000.0 / 2
        for order in orders:
            self.assertAlmostEqual(order.cash_amount, episode_target * 0.5)

    def test_small_budget_is_not_raised_to_min_commission_threshold(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=100, exit_rank=600)
        strategy = BatchedOrdersStrategy(adapter, policy)
        orders = _orders(strategy, day=DAYS[0],
                         account=_AccountView({}, available_cash=1_000.0))
        self.assertEqual(len(orders), 1)
        self.assertAlmostEqual(orders[0].cash_amount, 1_000.0)
        self.assertLess(orders[0].cash_amount, 25_000.0)


class TestOccupancyAndHoldingCap(unittest.TestCase):
    def test_occupancy_reserves_slots(self):
        adapter = _FixedAdapter({f"S{rank:03d}": float(100 - rank) for rank in range(1, 21)})
        policy = BatchedPolicyV2(tranches=1, entry_band=100, exit_rank=600, max_holdings=3)
        strategy = BatchedOrdersStrategy(adapter, policy,
                                        occupancy=_Occupancy({"X1", "X2"}))
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        self.assertEqual(len(orders), 1)  # 3 槽 - 2 占用
        self.assertEqual(orders[0].instrument_id, "S001")

    def test_max_holdings_caps_new_episodes(self):
        adapter = _FixedAdapter({f"S{rank:03d}": float(100 - rank) for rank in range(1, 21)})
        policy = BatchedPolicyV2(tranches=1, entry_band=100, exit_rank=600, max_holdings=2)
        strategy = BatchedOrdersStrategy(adapter, policy)
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        self.assertEqual(len(orders), 2)


class TestNoEpisodeExitBranch(unittest.TestCase):
    def test_carried_position_sold_on_rank_drop(self):
        adapter = _FixedAdapter({"AAA": 0.1, "ZZZ": 9.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=1, max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy)
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({"AAA": 800}))
        sells = [order for order in orders if order.side is Side.SELL]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].shares, 800)
        self.assertEqual(sells[0].instrument_id, "AAA")


class TestCarryExitSlicing(unittest.TestCase):
    """carry（无 episode）持仓必须走同一套退出状态机，不得静默降级为整仓卖出。"""

    def test_carry_position_honours_exit_tranches_two(self):
        adapter = _FixedAdapter({"AAA": 0.1, "ZZZ": 9.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=1, exit_tranches=2,
                                 exit_interval=3, max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy)
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({"AAA": 1_500}))
        sells = [order for order in orders if order.side is Side.SELL]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].shares, 700)
        self.assertNotEqual(sells[0].shares, 1_500)
        episode = strategy.book.episode("AAA")
        self.assertIsNotNone(episode)
        self.assertTrue(episode.carry)
        self.assertEqual(episode.exit_leg_a_target, 700)
        self.assertEqual(episode.tranches_issued, 0)  # carry 不产生建仓腿
        self.assertEqual(strategy.counters["carry_episode_count"], 1)

    def test_carry_episode_keeps_half_exit_progress_across_days(self):
        """half-exit 状态不得被重建或重置：同一 episode 跨日复用。"""
        adapter = _FixedAdapter({"AAA": 0.1, "ZZZ": 9.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=1, exit_tranches=2,
                                 exit_interval=3, max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy)
        first = _orders(strategy, day=DAYS[0], account=_AccountView({"AAA": 1_500}))
        episode = strategy.book.episode("AAA")
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=first[0].order_id,
                                   trading_date=DAYS[0], status="filled"))
        filled = _state(cash=0.0, positions={"AAA": 1_500.0})
        after = _state(cash=6_994.99, positions={"AAA": 800.0})
        strategy.on_update(_update(phase=ExecutionPhase.FILL, order_id=first[0].order_id,
                                   trading_date=DAYS[1],
                                   trade=_sell_trade(order_id=first[0].order_id, shares=700,
                                                     day=DAYS[1]),
                                   pre=filled, post=after))
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=first[0].order_id,
                                   trading_date=DAYS[1], status="filled", pre=after, post=after))
        self.assertIs(strategy.book.episode("AAA"), episode)
        self.assertEqual(episode.exit_filled_shares, 700)
        self.assertEqual(episode.exit_leg_a_completed_index, 1)
        self.assertEqual(strategy.counters["carry_episode_count"], 1)

    def test_carry_episode_single_tranche_still_sells_whole_position(self):
        adapter = _FixedAdapter({"AAA": 0.1, "ZZZ": 9.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=1, exit_tranches=1,
                                 max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy)
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({"AAA": 1_500}))
        sells = [order for order in orders if order.side is Side.SELL]
        self.assertEqual([order.shares for order in sells], [1_500])


class TestEpisodeLifecycle(unittest.TestCase):
    """``_reconcile`` 两侧边界：权益占位必须保留，已平仓且余批取消必须关闭。"""

    def _seed_episode(self, book: BatchedEpisodeBook) -> EpisodeState:
        episode = book.open_episode("AAA", episode_id="AAA#0")
        episode.start_index = 0
        episode.tranches_issued = 1
        episode.tranches_settled = 1
        episode.tranches_filled = 1
        episode.filled_shares = 100
        return episode

    def test_occupancy_keeps_episode_after_flat_snapshot(self):
        """送转权益未上市：``held==0`` 但仍在 occupancy → 必须保留 episode 与进度。"""
        book = BatchedEpisodeBook()
        adapter = _FixedAdapter({"AAA": 3.0, "BBB": 2.0})
        policy = BatchedPolicyV2(tranches=2, entry_band=1, exit_rank=60, max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy, occupancy=_Occupancy({"AAA"}),
                                        book=book)
        episode = self._seed_episode(book)
        episode.exit_started = True
        episode.exit_leg_a_target = 50
        book.on_snapshot(_state(positions={}))
        strategy._reconcile(_AccountView({}))
        self.assertIs(book.episode("AAA"), episode)
        self.assertTrue(episode.exit_started)
        self.assertEqual(episode.exit_leg_a_target, 50)

    def test_abandoned_flat_episode_is_closed(self):
        """``abandoned`` + 平仓 + 无 occupancy：剩余腿永不到点，必须关闭而非占槽。"""
        book = BatchedEpisodeBook()
        adapter = _FixedAdapter({"AAA": 3.0, "BBB": 2.0})
        policy = BatchedPolicyV2(tranches=2, entry_band=1, exit_rank=60, max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        episode = self._seed_episode(book)
        episode.mark_abandoned()
        book.on_snapshot(_state(positions={}))
        strategy._reconcile(_AccountView({}))
        self.assertIsNone(book.episode("AAA"))
        self.assertEqual(strategy.counters["episode_closed_after_flat"], 1)

    def test_closed_episode_frees_slot_for_next_candidate(self):
        """关闭后名额立即释放：``max_holdings=1`` 下 BBB 必须能买入。"""
        book = BatchedEpisodeBook()
        adapter = _FixedAdapter({"AAA": 1.0, "BBB": 3.0})  # BBB 名次 1，AAA 名次 2
        policy = BatchedPolicyV2(tranches=2, entry_band=1, exit_rank=60, max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        episode = self._seed_episode(book)
        episode.mark_abandoned()
        book.on_snapshot(_state(positions={}))
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        buys = [order for order in orders if order.side is Side.BUY]
        self.assertEqual([order.instrument_id for order in buys], ["BBB"])
        self.assertIsNone(book.episode("AAA"))

    def test_live_episode_waiting_for_continuation_is_kept(self):
        """未放弃、未到点的续建腿仍有未来：``settled<tranches`` 且持仓非空 → 保留。"""
        book = BatchedEpisodeBook()
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=2, interval=3, entry_band=1, exit_rank=60,
                                 max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        episode = self._seed_episode(book)
        book.on_snapshot(_state(positions={"AAA": 100.0}))
        strategy._reconcile(_AccountView({"AAA": 100}))
        self.assertIs(book.episode("AAA"), episode)
        self.assertFalse(episode.abandoned)

    def test_carry_episode_closed_when_flat(self):
        """carry episode 没有建仓腿，平仓后必须关闭（不能等 ``settled >= tranches``）。"""
        book = BatchedEpisodeBook()
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=2, entry_band=1, exit_rank=1, exit_tranches=2,
                                 max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        _orders(strategy, day=DAYS[0], account=_AccountView({"AAA": 1_500}))
        episode = book.episode("AAA")
        self.assertTrue(episode.carry)
        book.on_snapshot(_state(positions={}))
        strategy._reconcile(_AccountView({}))
        self.assertIsNone(book.episode("AAA"))


class TestEventIdempotence(unittest.TestCase):
    """全事件幂等：重复/晚到的 FILL 与 SNAPSHOT 都不得回退快照。"""

    def _strategy(self) -> BatchedOrdersStrategy:
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=600, max_holdings=1)
        return BatchedOrdersStrategy(adapter, policy)

    def test_late_duplicate_fill_does_not_rewind_snapshot(self):
        strategy = self._strategy()
        first = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        order_id = first[0].order_id
        episode = strategy.book.episode("AAA")
        empty = _state()
        after100 = _state(cash=995_000.0, positions={"AAA": 100.0})
        after200 = _state(cash=990_000.0, positions={"AAA": 200.0})
        trade1 = _buy_trade(order_id=order_id, shares=100, day=DAYS[0])
        u1 = _update(phase=ExecutionPhase.FILL, order_id=order_id, trading_date=DAYS[0],
                     trade=trade1, pre=empty, post=after100)
        # 第二笔成交必须有独立 fill_id（同一 fill_id 属重复投递，不是第二笔成交）
        trade2 = replace(trade1, fill_id=f"{order_id}:attempt:1:fill:2")
        _UPDATE_SEQ[0] += 1
        u2 = ExecutionUpdate(
            event_id=f"test:execution:{_UPDATE_SEQ[0]}", sequence_no=_UPDATE_SEQ[0],
            phase=ExecutionPhase.FILL, trading_date=DAYS[0], episode_id=None,
            order_id=order_id, attempt_id=f"{order_id}:attempt:1",
            fill_id=trade2.fill_id, trade=trade2, pre_state=after100, post_state=after200,
            cash_delta=after200.cash - after100.cash)
        strategy.on_update(u1)
        strategy.on_update(u2)
        self.assertEqual(strategy.book.hold_state("AAA").shares, 200)
        self.assertEqual(episode.filled_shares, 200)
        before = strategy.counters["duplicate_event_count"]
        strategy.on_update(u1)  # 旧事件晚到重投
        self.assertEqual(strategy.book.hold_state("AAA").shares, 200)
        self.assertEqual(episode.filled_shares, 200)
        self.assertEqual(strategy.counters["duplicate_event_count"], before + 1)

    def test_duplicate_snapshot_without_order_id_does_not_rewind(self):
        strategy = self._strategy()
        snapshot = _update(phase=ExecutionPhase.SNAPSHOT, order_id=None, trading_date=DAYS[0],
                           pre=_state(positions={"AAA": 100.0}),
                           post=_state(positions={"AAA": 100.0}))
        newer = _update(phase=ExecutionPhase.SNAPSHOT, order_id=None, trading_date=DAYS[0],
                        pre=_state(positions={"AAA": 100.0}),
                        post=_state(positions={"AAA": 300.0}))
        strategy.on_update(snapshot)
        strategy.on_update(newer)
        self.assertEqual(strategy.book.hold_state("AAA").shares, 300)
        strategy.on_update(snapshot)  # 同 event_id/sequence_no 重投（order_id/fill_id 皆 None）
        self.assertEqual(strategy.book.hold_state("AAA").shares, 300)
        self.assertEqual(strategy.counters["duplicate_event_count"], 1)

    def test_stale_snapshot_with_earlier_sequence_does_not_rewind(self):
        """不同 event_id 但序号更早的快照晚到：同样不得回退持仓。"""
        strategy = self._strategy()
        earlier = _update(phase=ExecutionPhase.SNAPSHOT, order_id=None, trading_date=DAYS[0],
                          pre=_state(positions={"AAA": 100.0}),
                          post=_state(positions={"AAA": 100.0}))
        later = _update(phase=ExecutionPhase.SNAPSHOT, order_id=None, trading_date=DAYS[0],
                        pre=_state(positions={"AAA": 100.0}),
                        post=_state(positions={"AAA": 400.0}))
        strategy.on_update(later)
        strategy.on_update(earlier)  # 更早的序号，晚到
        self.assertEqual(strategy.book.hold_state("AAA").shares, 400)
        self.assertEqual(strategy.counters["stale_snapshot_count"], 1)

    def test_conflicting_sequence_for_same_event_id_raises(self):
        strategy = self._strategy()
        good = _update(phase=ExecutionPhase.SNAPSHOT, order_id=None, trading_date=DAYS[0],
                       pre=_state(positions={"AAA": 100.0}),
                       post=_state(positions={"AAA": 100.0}))
        strategy.on_update(good)
        from backtest_core.contracts import ExecutionUpdate
        conflicting = ExecutionUpdate(
            event_id=good.event_id, sequence_no=good.sequence_no + 100,
            phase=good.phase, trading_date=good.trading_date, episode_id=None,
            order_id=None, attempt_id=None, fill_id=None, trade=None,
            pre_state=good.pre_state, post_state=good.post_state, cash_delta=0.0)
        with self.assertRaisesRegex(ValueError, "different sequence_no"):
            strategy.on_update(conflicting)


class TestCrossInstanceIdentity(unittest.TestCase):
    """跨策略实例共享同一 book（跨折 carry 接口）时身份不得复用。

    根因：``episode_cycle`` / ``order_seq`` 曾是实例级状态，新实例全重置，而
    ``_next_episode_id`` 只看仍打开的 episode，于是关闭过的 id 会被重新生成，
    ``order_id``（``episode_id + seq`` 组合）随之撞号，破坏层 1 对账。
    """

    @staticmethod
    def _reject(strategy: BatchedOrdersStrategy, order_id: str, *, day: date) -> None:
        strategy.on_update(_update(phase=ExecutionPhase.TERMINAL, order_id=order_id,
                                   trading_date=day, status="rejected"))

    def test_new_strategy_on_same_book_does_not_reuse_order_id(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=600, max_holdings=1)
        s1 = BatchedOrdersStrategy(adapter, policy)
        first = _orders(s1, day=DAYS[0], account=_AccountView({}))
        self.assertEqual(len(first), 1)
        first_id = first[0].order_id
        self._reject(s1, first_id, day=DAYS[0])
        # 首腿零成交 + 平仓快照 → episode 关闭（当日重试路径的真实形态）
        s1.book.on_snapshot(_state(positions={}))
        s1._reconcile(_AccountView({}))
        self.assertIsNone(s1.book.episode("AAA"))

        s2 = BatchedOrdersStrategy(adapter, policy, book=s1.book)
        second = _orders(s2, day=DAYS[0], account=_AccountView({}))
        self.assertEqual(len(second), 1)
        second_id = second[0].order_id
        self.assertNotEqual(second_id, first_id, "COLLISION")
        self.assertNotEqual(second[0].episode_id, first[0].episode_id)
        self.assertEqual(s2.book.seen_episode_ids,
                         {first[0].episode_id, second[0].episode_id})

    def test_episode_id_not_reused_across_instances(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=600, max_holdings=1)
        s1 = BatchedOrdersStrategy(adapter, policy)
        first = _orders(s1, day=DAYS[0], account=_AccountView({}))
        first_episode_id = s1.book.episode("AAA").episode_id
        self._reject(s1, first[0].order_id, day=DAYS[0])
        s1.book.on_snapshot(_state(positions={}))
        s1._reconcile(_AccountView({}))

        s2 = BatchedOrdersStrategy(adapter, policy, book=s1.book)
        _orders(s2, day=DAYS[0], account=_AccountView({}))
        second_episode_id = s2.book.episode("AAA").episode_id
        self.assertNotEqual(second_episode_id, first_episode_id)

    def test_repeated_open_close_cycles_inside_one_strategy_stay_unique(self):
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=600, max_holdings=1)
        strategy = BatchedOrdersStrategy(adapter, policy)
        seen: list[str] = []
        for _ in range(3):
            orders = _orders(strategy, day=DAYS[0], account=_AccountView({}))
            self.assertEqual(len(orders), 1)
            seen.append(orders[0].order_id)
            self._reject(strategy, orders[0].order_id, day=DAYS[0])
            strategy.book.on_snapshot(_state(positions={}))
            strategy._reconcile(_AccountView({}))
            self.assertIsNone(strategy.book.episode("AAA"))
        self.assertEqual(len(set(seen)), 3)
        self.assertEqual(len(strategy.book.seen_order_ids), 3)

    def test_closed_episode_history_blocks_id_reuse(self):
        """book 上已记录的历史 id 即使 episode 关闭也不被复用（只增不减）。"""
        adapter = _FixedAdapter({"AAA": 3.0})
        policy = BatchedPolicyV2(tranches=1, entry_band=1, exit_rank=600, max_holdings=1)
        book = BatchedEpisodeBook()
        episode = book.open_episode("AAA", episode_id="AAA#1")
        book.note_issue("AAA", "AAA#1:buy:0:1", 0)
        book.close_episode("AAA")
        self.assertEqual(book.seen_episode_ids, {"AAA#1"})
        self.assertIn("AAA#1:buy:0:1", book.seen_order_ids)
        strategy = BatchedOrdersStrategy(adapter, policy, book=book)
        orders = _orders(strategy, day=DAYS[0], account=_AccountView({}))
        self.assertEqual(len(orders), 1)
        self.assertNotEqual(orders[0].episode_id, episode.episode_id)
        self.assertNotEqual(orders[0].order_id, "AAA#1:buy:0:1")


if __name__ == "__main__":
    unittest.main()
