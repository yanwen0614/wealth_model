"""Synthetic core 0.2.2 runner budget checks; state feedback is tested separately."""

import unittest
from dataclasses import replace
from datetime import UTC, date, datetime, time

from backtest_core.contracts import CostConfig, ExecutionConfig, ExecutionMode, PortfolioConfig, Side
from backtest_core.contracts.account import AccountState
from backtest_core.contracts.account_actions import CashPayment, CreateCashReceivable, RecordPosition, ShareEntitlement
from backtest_core.contracts.cash import CashOperation, CashOperationKind, cash_key
from backtest_core.contracts.cash_policy import BuyPreview, CashPhase, CashPolicyContext
from backtest_core.contracts.enums import ReasonCode
from backtest_core.contracts.order import OrderIntent
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.engine.cash import apply_cash_operation
from backtest_core.engine.cash_preflight import RequiredCashOperationError
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import (
    DividendDeclaration,
    StatutoryTaxCashPolicy,
    plan_policy_cash,
    run_tax_account_backtest,
)
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import (
    OWNER,
    TaxExecutionState,
    advance_tax,
    prepare_tax_plan,
    reconcile_tax_cash_journal,
)
from backtest_core.ext.ashare_ca.tax_ledger.contracts import (
    DayClose,
    DividendEvent,
    DividendReceipt,
    FillFact,
    OpeningPosition,
    PositionCoverage,
    TaxLot,
)
from backtest_core.testing import SyntheticMarketProvider, make_bar

FIRST, RECORD, LAST = date(2024, 2, 2), date(2024, 2, 5), date(2024, 2, 6)
PAY, END = date(2024, 2, 7), date(2024, 2, 8)
ZERO = CostConfig(commission_rate=0, min_commission=0, stamp_tax_rate=0, transfer_fee_rate=0, spread_floor=0)


def empty_state():
    return TaxExecutionState.open(date(2024, 1, 30), (
        OpeningPosition("acct", "AAA", "opening", (), True, True, "fixture-opening"),
    ))


def owed_state(acquired=date(2024, 1, 2), gross="1"):
    lot = TaxLot("acct", "AAA", "lot", acquired, 100, 100, "fixture-opening")
    state = TaxExecutionState.open(date(2024, 1, 30), (
        OpeningPosition("acct", "AAA", "opening", (lot,), True, True, "fixture-opening"),
    ))
    on = date(2024, 2, 1)
    state = advance_tax(state, DividendEvent("acct", "AAA", "div", on, gross, None, "fixture-ca"),
                        as_of=on, known_on=on, availability_source="fixture-clock")
    state = advance_tax(state, DayClose("record-close", on, (
        PositionCoverage("acct", "AAA", 100, True, "fixture-position", True),
    )), as_of=on, next_execution_day=FIRST)
    state = advance_tax(state, FillFact("acct", "AAA", "sell", FIRST, "sell", 100, "fixture-fill"),
                        as_of=FIRST, known_on=FIRST, availability_source="fixture-clock")
    return advance_tax(state, DayClose("sell-close", FIRST, (
        PositionCoverage("acct", "AAA", 0, True, "fixture-position", True),
    )), as_of=FIRST, next_execution_day=LAST)


class Orders:
    def __init__(self, orders):
        self.orders = orders
        self.views = []

    def orders_for(self, *, trading_date, signal_time, account, market):
        self.views.append((trading_date, account.available_cash))
        return self.orders.get(trading_date, ())


class PlanningOnlyPolicy:
    """Exercises the pure planner on a fixed declared fixture state, without publishing it."""
    preflight_pure = True
    owner = OWNER

    def __init__(self, state, declarations=()):
        self.state, self.declarations = state, declarations
        self.plans = []

    def operations_for(self, context):
        plan = plan_policy_cash(self.state, context, declarations=self.declarations,
                                known_asof=datetime.combine(context.trading_date, datetime.min.time(), UTC))
        self.plans.append(plan)
        return plan.operations


def run(policy, strategy, capital=1100, actions=None, dates=(FIRST, RECORD)):
    market = SyntheticMarketProvider(make_bar("AAA", day, 10, open_=10) for day in dates)
    return run_account_backtest_from_orders(
        dates=dates, strategy=strategy, market=market,
        execution_config=ExecutionConfig(execution_mode=ExecutionMode.T1_OPEN, final_liquidation="mark"),
        portfolio_config=PortfolioConfig(), cost_config=ZERO,
        run_id="synthetic-tax", model_id="synthetic", initial_capital=capital,
        cash_policy=policy, cash_policy_preflight=True, account_actions_provider=actions,
    )


def fixture_clock(context):
    if context.buy_preview is not None:
        return context.buy_preview.execution_time
    if context.trades:
        return max(trade.execution_time for trade in context.trades)
    hour = 9 if context.phase == CashPhase.BEFORE_OPEN_ORDERS else (
        16 if context.phase == CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS else 15
    )
    return datetime.combine(context.trading_date, time(hour), UTC)


def policy_for(state=None, declarations=()):
    calendar = (FIRST, RECORD, LAST, PAY, END, date(2024, 2, 9))
    return StatutoryTaxCashPolicy(
        state or empty_state(), account_id="acct", declarations=declarations,
        phase_clock=fixture_clock, settlement_day=lambda trade: trade.execution_time.date(),
        settlement_source="synthetic-explicit-trade-date-settlement",
        next_execution_day=lambda day: next(candidate for candidate in calendar if candidate > day),
    )


def run_full(policy, strategy, capital: float = 2000, actions=None, dates=(FIRST, RECORD, LAST, PAY, END), market=None, **kwargs):
    market = market or SyntheticMarketProvider(make_bar("AAA", day, 10, open_=10) for day in dates)
    return run_tax_account_backtest(
        policy=policy, dates=dates, strategy=strategy, market=market,
        execution_config=ExecutionConfig(execution_mode=ExecutionMode.T1_OPEN, final_liquidation="mark"),
        portfolio_config=PortfolioConfig(), cost_config=ZERO, signal_timezone=UTC,
        run_id="synthetic-full-tax", model_id="synthetic", initial_capital=capital,
        account_actions_provider=actions, **kwargs,
    )


class TaxCashPolicyTests(unittest.TestCase):
    def test_candidate_entitlement_reserve_and_buy_rollback_together(self):
        state = empty_state()
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "5", None, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock",
        )
        policy = PlanningOnlyPolicy(state, (declaration,))
        result = run(policy, Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),)}),
                     actions=lambda day: (RecordPosition("record", "div", "AAA", day),) if day == RECORD else ())
        self.assertEqual(result.order_results[0].filled_shares, 0)
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.positions, {})
        self.assertEqual(account.cash, 1100)
        self.assertFalse(account.cash_book.ledger)
        self.assertEqual(policy.state, state)

    def test_existing_liability_protects_pending_open_buy_and_payment_does_not_double_nav(self):
        state = owed_state()
        policy = PlanningOnlyPolicy(state)
        strategy = Orders({RECORD: (OrderIntent("AAA", Side.BUY, shares=100),)})
        result = run(policy, strategy, capital=1001, dates=(RECORD, LAST))
        self.assertEqual(strategy.views[0], (RECORD, 981))
        self.assertEqual(result.order_results[0].filled_shares, 0)
        self.assertEqual([snapshot.nav for snapshot in result.account_snapshots], [981, 981])
        account = result.final_account_state
        self.assertIsNotNone(account)
        assert account is not None
        self.assertEqual(account.cash, 981)
        self.assertEqual(account.cash_book.liability_value, 0)
        debit = [record for record in account.cash_book.ledger.values() if record.operation.kind.value == "debit"]
        self.assertEqual(len(debit), 1)
        self.assertTrue(debit[0].accepted)
        self.assertEqual(debit[0].phase, CashPhase.BEFORE_OPEN_ORDERS)
        self.assertEqual(policy.state, state)

    def test_last_day_unpaid_liability_already_reduces_actual_runner_nav(self):
        state = owed_state()
        result = run(PlanningOnlyPolicy(state), Orders({}), capital=1001, dates=(RECORD,))
        self.assertEqual(result.account_snapshots[-1].nav, 981)
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.cash, 1001)
        self.assertEqual(account.cash_book.liability_value, 20)
        self.assertFalse(any(record.operation.kind.value == "debit" for record in account.cash_book.ledger.values()))

    def test_post_record_actor_view_contains_actual_reserved_cash_without_nav_charge(self):
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "1", None, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock",
        )
        strategy = Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),)})
        result = run(PlanningOnlyPolicy(empty_state(), (declaration,)), strategy, capital=2000,
                     actions=lambda day: (RecordPosition("record", "div", "AAA", day),) if day == RECORD else ())
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.record_positions["record"], 100)
        self.assertEqual(account.cash_book.reserved, 20)
        self.assertEqual(strategy.views[-1][1], account.cash - 20)
        self.assertEqual(result.account_snapshots[-1].nav, account.cash + 1000)

    def test_candidate_operation_failure_uses_cash_policy_rejected_and_discards_journal(self):
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "100", None, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock",
        )
        result = run(PlanningOnlyPolicy(empty_state(), (declaration,)),
                     Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),)}))
        self.assertEqual(result.order_results[0].reason, ReasonCode.CASH_POLICY_REJECTED)
        account = result.final_account_state
        assert account is not None
        self.assertFalse(account.positions)
        self.assertFalse(account.cash_book.ledger)

    def test_required_phase_caps_real_own_cash_and_preserves_external_owner(self):
        account = AccountState(100, 100, {"AAA": 100}, {}, {"AAA": 10}, {"AAA": 10})
        external = CashOperation("other", "hold", CashOperationKind.RESERVE, 99, "other", "other", "hold")
        account, _ = apply_cash_operation(account, external, owner="other", trading_date=RECORD, phase="fixture")
        context = CashPolicyContext(account, CashPhase.BEFORE_DECISION, RECORD, phase_event_id="record-view")
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "1", None, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock",
        )
        state = empty_state()
        plan = plan_policy_cash(state, context, declarations=(declaration,), known_asof=datetime(2024, 2, 5, tzinfo=UTC))
        self.assertFalse(plan.cash_funded)
        self.assertEqual(plan.unreserved_cents, 1900)
        self.assertEqual([operation.amount for operation in plan.operations], [1])
        for operation in plan.operations:
            account, record = apply_cash_operation(account, operation, owner=OWNER, trading_date=RECORD, phase=context.phase)
            self.assertTrue(record.accepted)
        self.assertEqual(account.cash_book.reservations[cash_key("other", "hold")], 99)
        self.assertEqual(account.available_cash, 0)
        self.assertEqual(context.state.available_cash, 1)
        self.assertEqual(state, empty_state())

    def test_full_runner_actual_fills_receipt_and_tax_journal_are_linked(self):
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "1", PAY, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock", "receivable", "payment",
        )
        actions = {
            RECORD: (RecordPosition("record", "div", "AAA", RECORD),),
            LAST: (CreateCashReceivable("receivable", "div", "AAA", "record", 1, LAST, PAY),),
            PAY: (CashPayment("payment", "div", PAY),),
        }
        policy = policy_for(declarations=(declaration,))
        strategy = Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),),
                           RECORD: (OrderIntent("AAA", Side.SELL, shares=100),)})
        result = run_full(policy, strategy, actions=lambda day: actions.get(day, ()))
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.cash, 2078)
        self.assertEqual(account.available_cash, 2078)
        self.assertFalse(account.positions)
        self.assertEqual(account.cash_book.liability_value, 0)
        self.assertEqual(account.cash_book.reserved, 0)
        self.assertEqual(len(policy.tax_state.ledger.fills), 2)
        self.assertTrue(all((fill.source_id or "").startswith("core-fill:") for fill in policy.tax_state.ledger.fills))
        self.assertEqual(len(policy.tax_state.ledger.receipts), 1)
        receipt = policy.tax_state.ledger.receipts[0]
        self.assertEqual((receipt.fact_id, receipt.actual_date, receipt.actual_amount), ("payment", PAY, 100))
        self.assertEqual(policy.tax_state.groups[0].status, "PAID")
        self.assertEqual(result.provenance["tax_account_id"], "acct")
        self.assertEqual(result.provenance["formal_actual"], "false")
        snapshots = {snapshot.date: snapshot for snapshot in result.account_snapshots}
        self.assertEqual(snapshots[LAST].nav, 2078)
        self.assertEqual(snapshots[PAY].nav, 2078)
        self.assertEqual(snapshots[PAY].available_cash, 1978)

    def test_full_runner_past_liability_protects_old_open_buy_and_publishes_paid(self):
        policy = policy_for(owed_state())
        strategy = Orders({RECORD: (OrderIntent("AAA", Side.BUY, shares=100),)})
        result = run_full(policy, strategy, capital=1001, dates=(RECORD, LAST))
        self.assertEqual(result.order_results[0].filled_shares, 0)
        self.assertEqual([snapshot.nav for snapshot in result.account_snapshots], [981, 981])
        self.assertEqual(policy.tax_state.groups[0].status, "PAID")

    def test_pure_phases_do_not_publish_tax_state_or_process_conditional_fill(self):
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "1", None, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock",
        )
        policy = policy_for(declarations=(declaration,))
        state = policy.tax_state
        account = AccountState(2000, 2000, {}, {}, {}, {})
        preview = BuyPreview(OrderIntent("AAA", Side.BUY, shares=100), RECORD,
                             datetime(2024, 2, 5, 9, 30, tzinfo=UTC), "actual-candidate", 100, 10, 1000, 0, 0, 0, 1000, 0)
        for phase in (CashPhase.BEFORE_OPEN_ORDERS, CashPhase.BEFORE_DECISION, CashPhase.BEFORE_BUY_COMMIT):
            context = CashPolicyContext(account, phase, RECORD, phase_event_id="phase",
                                        buy_preview=preview if phase == CashPhase.BEFORE_BUY_COMMIT else None)
            first = policy.operations_for(context)
            self.assertEqual(policy.operations_for(context), first)
            self.assertIs(policy.tax_state, state)
            self.assertEqual(policy.tax_state.ledger.fills, ())
            self.assertFalse(account.cash_book.ledger)

    def test_underfunded_reserve_does_not_abort_required_phase_or_prevent_real_sell(self):
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", LAST, "50", date(2024, 2, 9), "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock", "receivable", "payment",
        )
        actions = {
            LAST: (RecordPosition("record", "div", "AAA", LAST),),
            PAY: (CreateCashReceivable("receivable", "div", "AAA", "record", 50, PAY, date(2024, 2, 9)),),
        }
        policy = policy_for(declarations=(declaration,))
        strategy = Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),),
                           LAST: (OrderIntent("AAA", Side.SELL, shares=100),)})
        result = run_full(policy, strategy, actions=lambda day: actions.get(day, ()))
        self.assertIn((LAST, 0), strategy.views)
        self.assertEqual([order.filled_shares for order in result.order_results], [100, 100])
        snapshot = next(item for item in result.account_snapshots if item.date == LAST)
        self.assertEqual(snapshot.cash_book.reserved, 999)
        self.assertEqual(snapshot.available_cash, 0)
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.cash, 998)
        self.assertEqual(account.cash_receivables["receivable"].amount, 5000)
        self.assertEqual(policy.tax_state.ledger.receipts, ())
        self.assertEqual(policy.tax_state.groups[0].status, "PAID")
        self.assertTrue(all(record.accepted for record in account.cash_book.ledger.values()))

    def test_special_calendar_remains_unresolved_in_actual_runner_without_definite_debit(self):
        policy = policy_for(owed_state(acquired=date(2024, 1, 29)))
        result = run_full(policy, Orders({}), capital=1001, dates=(RECORD, LAST))
        self.assertEqual(policy.tax_state.groups[0].status, "UNRESOLVED")
        self.assertEqual(result.provenance["tax_cash_status"], "UNRESOLVED")
        account = result.final_account_state
        assert account is not None
        self.assertFalse(any(record.operation.kind in (CashOperationKind.DEBIT, CashOperationKind.RECOGNIZE_LIABILITY)
                             for record in account.cash_book.ledger.values()))
        self.assertEqual(account.cash_book.reserved, 20)
        self.assertEqual(account.cash, 1001)

    def test_future_unknown_declaration_and_future_actual_queue_do_not_enter_open_planning(self):
        policy = policy_for()
        future = DividendDeclaration(
            DividendEvent("acct", "AAA", "future", RECORD, None, None, None),
            "future-record", datetime(2024, 2, 5, 16, tzinfo=UTC), "fixture-clock",
        )
        with_future = policy_for(declarations=(future,))
        account = AccountState(100, 100, {}, {}, {}, {})
        context = CashPolicyContext(account, CashPhase.BEFORE_OPEN_ORDERS, RECORD, phase_event_id="prefix")
        self.assertEqual(policy.operations_for(context), with_future.operations_for(context))
        self.assertEqual(with_future.tax_state, empty_state())
        with self.assertRaisesRegex(ValueError, "open phase cannot claim"):
            plan_policy_cash(empty_state(), context, declarations=(future,),
                             known_asof=datetime(2024, 2, 5, 16, tzinfo=UTC))
        closed_day = CashPolicyContext(account, CashPhase.BEFORE_OPEN_ORDERS, FIRST, phase_event_id="past-open")
        with self.assertRaisesRegex(ValueError, "closed-day facts"):
            policy_for(owed_state()).operations_for(closed_day)
        queued = advance_tax(empty_state(), FillFact("acct", "AAA", "future", PAY, "buy", 100, "future-source"),
                             as_of=FIRST, known_on=PAY, availability_source="fixture-clock")
        with self.assertRaisesRegex(ValueError, "cannot preload future actual"):
            policy_for(queued)

    def test_wrapper_and_policy_reject_unsupported_domain_and_other_account(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            StatutoryTaxCashPolicy(empty_state(), account_id="other", declarations=(), phase_clock=fixture_clock,
                                   settlement_day=lambda trade: trade.execution_time.date(), settlement_source="fixture",
                                   next_execution_day=lambda day: LAST)
        with self.assertRaisesRegex(ValueError, "only T1_OPEN/final mark"):
            run_tax_account_backtest(policy=policy_for(), portfolio_config=PortfolioConfig(),
                                     execution_config=ExecutionConfig(execution_mode=ExecutionMode.SAME_DAY_CLOSE,
                                                                      final_liquidation="mark"))

    def test_failed_primitive_id_replay_and_same_phase_new_attempt(self):
        state = empty_state()
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "10", None, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock",
        )
        preview = BuyPreview(OrderIntent("AAA", Side.BUY, shares=100), RECORD,
                             datetime(2024, 2, 5, 9, 30, tzinfo=UTC), "attempt", 100, 1, 100, 0, 0, 0, 100, 0)
        account = AccountState(100, 100, {}, {}, {}, {})
        context = CashPolicyContext(account, CashPhase.BEFORE_BUY_COMMIT, RECORD,
                                    phase_event_id="attempt", buy_preview=preview)
        plan = plan_policy_cash(state, context, declarations=(declaration,), known_asof=preview.execution_time)
        failed_operation = plan.operations[0]
        failed_account, failed = apply_cash_operation(account, failed_operation, owner=OWNER,
                                                     trading_date=RECORD, phase=context.phase)
        self.assertFalse(failed.accepted)
        funded = replace(failed_account, cash=400, available_cash=400)
        replay, old_result = apply_cash_operation(funded, failed_operation, owner=OWNER,
                                                 trading_date=RECORD, phase=context.phase)
        self.assertIs(replay, funded)
        self.assertEqual(old_result, failed)
        next_context = CashPolicyContext(funded, context.phase, RECORD, phase_event_id="attempt", buy_preview=preview)
        retry = plan_policy_cash(state, next_context, declarations=(declaration,), known_asof=preview.execution_time)
        self.assertNotEqual(retry.operations[0].operation_id, failed_operation.operation_id)
        self.assertTrue(retry.cash_funded)
        self.assertFalse(funded.cash_book.ledger[cash_key(OWNER, failed_operation.operation_id)].accepted)

    def test_planned_pay_date_without_actual_payment_never_becomes_receipt(self):
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "1", PAY, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock", "receivable", "payment",
        )
        actions = {
            RECORD: (RecordPosition("record", "div", "AAA", RECORD),),
            LAST: (CreateCashReceivable("receivable", "div", "AAA", "record", 1, LAST, PAY),),
        }
        policy = policy_for(declarations=(declaration,))
        strategy = Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),),
                           RECORD: (OrderIntent("AAA", Side.SELL, shares=100),)})
        result = run_full(policy, strategy, actions=lambda day: actions.get(day, ()))
        account = result.final_account_state
        assert account is not None
        self.assertEqual(policy.tax_state.ledger.receipts, ())
        self.assertEqual(account.cash, 1978)
        self.assertEqual(account.cash_receivables["receivable"].amount, 100)
        self.assertEqual(policy.tax_state.groups[0].status, "PAID")

    def test_required_core_precision_failure_preserves_actual_failed_journal(self):
        policy = policy_for(owed_state(gross="0.0001"))
        with self.assertRaises(RequiredCashOperationError) as captured:
            run_full(policy, Orders({}), capital=1e15, dates=(RECORD,))
        error = captured.exception
        self.assertFalse(error.record.accepted)
        self.assertEqual(error.record.reason, "amount_below_cash_precision")
        self.assertIn(error.record, error.state.cash_book.ledger.values())
        state = reconcile_tax_cash_journal(policy.tax_state, error.state, as_of=RECORD, reserve_upper_cents=1)
        self.assertEqual(state.shortfall_cents, 1)
        self.assertIn("amount_below_cash_precision", state.cash_issues)
        self.assertNotEqual(state.groups[0].status, "PAID")

    def test_sell_proceeds_cannot_finance_buy_through_required_tax_reserve(self):
        state = TaxExecutionState.open(date(2024, 1, 30), tuple(
            OpeningPosition("acct", code, f"opening-{code}", (), True, True, "fixture-opening")
            for code in ("AAA", "BBB")
        ))
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "1", None, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock",
        )
        policy = policy_for(state, (declaration,))
        dates = (FIRST, RECORD, LAST, PAY, END)
        market = SyntheticMarketProvider(make_bar(code, day, price, open_=price)
                                         for day in dates for code, price in (("AAA", 10), ("BBB", 9.89)))
        strategy = Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),),
                           RECORD: (OrderIntent("AAA", Side.SELL, shares=100),
                                    OrderIntent("BBB", Side.BUY, shares=200))})
        result = run_full(policy, strategy, market=market,
                          actions=lambda day: (RecordPosition("record", "div", "AAA", day),) if day == RECORD else ())
        self.assertEqual([order.filled_shares for order in result.order_results], [100, 100, 0])
        self.assertEqual(result.order_results[-1].reason, ReasonCode.INSUFFICIENT_CASH)
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.cash, 1978)
        self.assertFalse(account.positions)
        self.assertEqual(policy.tax_state.groups[0].status, "PAID")

    def test_full_policy_last_unpaid_day_reconciles_real_liability_and_nav(self):
        policy = policy_for(owed_state())
        result = run_full(policy, Orders({}), capital=1001, dates=(RECORD,))
        self.assertEqual(result.account_snapshots[-1].nav, 981)
        self.assertEqual(policy.tax_state.groups[0].status, "DETERMINED")
        self.assertEqual(policy.tax_state.required_reserve_cents, 2000)
        self.assertTrue(policy.tax_state.cash_records)
        self.assertFalse(any(record.operation.kind == CashOperationKind.DEBIT for record in policy.tax_state.cash_records))

    def test_applied_payment_without_matching_observed_receivable_is_not_fabricated(self):
        declaration = DividendDeclaration(
            DividendEvent("acct", "AAA", "div", RECORD, "1", PAY, "fixture-ca"),
            "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock", "unobserved-receivable", "payment",
        )
        actions = {
            RECORD: (RecordPosition("record", "div", "AAA", RECORD),),
            LAST: (CreateCashReceivable("receivable", "div", "AAA", "record", 1, LAST, PAY),),
            PAY: (CashPayment("payment", "div", PAY),),
        }
        policy = policy_for(declarations=(declaration,))
        strategy = Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),),
                           RECORD: (OrderIntent("AAA", Side.SELL, shares=100),)})
        with self.assertRaisesRegex(ValueError, "prior authoritative receivable observation"):
            run_full(policy, strategy, actions=lambda day: actions.get(day, ()))
        self.assertEqual(policy.tax_state.ledger.receipts, ())

    def test_unknown_share_action_origin_keeps_unknown_upper_without_fake_debit(self):
        account = AccountState(100, 100, {}, {}, {}, {}, unlisted_entitlements={
            "share-action": ShareEntitlement("unknown-capital-origin", "AAA", 100, END),
        })
        context = CashPolicyContext(account, CashPhase.BEFORE_DECISION, RECORD, phase_event_id="unknown-ca")
        state = empty_state()
        plan = plan_policy_cash(state, context, known_asof=datetime(2024, 2, 5, 15, tzinfo=UTC))
        self.assertIsNone(plan.reserve_upper_cents)
        self.assertIsNone(plan.unreserved_cents)
        self.assertFalse(plan.cash_funded)
        self.assertIn("corporate_action_origin_or_coverage_unknown", plan.issues)
        self.assertFalse(any(operation.kind == CashOperationKind.DEBIT for operation in plan.operations))
        self.assertEqual(state.ledger.fills, ())

    def test_full_policy_failed_candidate_publishes_no_fill_or_candidate_cash_journal(self):
        for gross, reason in (("5", ReasonCode.INSUFFICIENT_CASH), ("100", ReasonCode.CASH_POLICY_REJECTED)):
            with self.subTest(gross=gross):
                declaration = DividendDeclaration(
                    DividendEvent("acct", "AAA", "div", RECORD, gross, None, "fixture-ca"),
                    "record", datetime(2024, 2, 1, tzinfo=UTC), "fixture-clock",
                )
                policy = policy_for(declarations=(declaration,))
                result = run_full(policy, Orders({FIRST: (OrderIntent("AAA", Side.BUY, shares=100),)}),
                                  capital=1100, dates=(FIRST, RECORD),
                                  actions=lambda day: (RecordPosition("record", "div", "AAA", day),) if day == RECORD else ())
                self.assertEqual(result.order_results[0].reason, reason)
                account = result.final_account_state
                assert account is not None
                self.assertEqual(account.cash, 1100)
                self.assertFalse(account.positions)
                self.assertFalse(account.cash_book.ledger)
                self.assertEqual(policy.tax_state.ledger.fills, ())
                self.assertEqual(policy.tax_state.ledger.lots, ())
                self.assertEqual(policy.tax_state.cash_records, ())

    def test_imported_receipt_amount_and_registered_entitlement_remain_reconciled(self):
        for actual in ("100", "99"):
            with self.subTest(actual=actual):
                state = owed_state()
                receipt = DividendReceipt("acct", "AAA", "imported-receipt", "div", RECORD,
                                          actual, "actual-receipt-evidence")
                state = advance_tax(state, receipt, as_of=RECORD, known_on=RECORD, availability_source="fixture-clock")
                state = advance_tax(state, DayClose("receipt-close", RECORD, (
                    PositionCoverage("acct", "AAA", 0, True, "fixture-close", True),
                )), as_of=RECORD, next_execution_day=LAST)
                self.assertEqual(sum(lot.remaining_shares for lot in state.ledger.lots), 0)
                self.assertEqual(state.ledger.allocations[0].registered_shares, 100)
                self.assertEqual(state.ledger.allocations[0].remaining_shares, 0)
                account = AccountState(1000, 1000, {}, {}, {}, {})
                legacy = prepare_tax_plan(state, account, LAST)
                context = CashPolicyContext(account, CashPhase.BEFORE_OPEN_ORDERS, LAST, phase_event_id="imported")
                plan = plan_policy_cash(state, context, known_asof=datetime(2024, 2, 6, 9, tzinfo=UTC))
                gap = "receipt_entitlement_amount_mismatch"
                if actual == "99":
                    self.assertIn(gap, legacy.issues)
                    self.assertIn(gap, plan.issues)
                    self.assertFalse(plan.cash_funded)
                else:
                    self.assertNotIn(gap, legacy.issues)
                    self.assertNotIn(gap, plan.issues)
                    self.assertTrue(plan.cash_funded)
                policy = policy_for(state)
                result = run_full(policy, Orders({}), capital=1000, dates=(LAST,))
                self.assertEqual(result.provenance["tax_cash_status"], "UNRESOLVED" if actual == "99" else "FUNDED")
                self.assertEqual(policy.tax_state.ledger.receipts, state.ledger.receipts)
                if actual == "99":
                    self.assertIn(gap, policy.tax_state.cash_issues)
                    self.assertIn(gap, result.provenance["tax_cash_issues"])

    def test_imported_receipt_without_registered_allocation_is_unresolved(self):
        for actual in ("0", "100"):
            with self.subTest(actual=actual):
                state = advance_tax(empty_state(), DividendEvent("acct", "AAA", "div", RECORD, "1", None, "fixture-ca"),
                                    as_of=RECORD, known_on=RECORD, availability_source="fixture-clock")
                state = advance_tax(state, DayClose("record-close", RECORD, (
                    PositionCoverage("acct", "AAA", 0, True, "fixture-close", True),
                )), as_of=RECORD, next_execution_day=LAST)
                state = advance_tax(state, DividendReceipt("acct", "AAA", "actual", "div", LAST, actual, "receipt-source"),
                                    as_of=LAST, known_on=LAST, availability_source="fixture-clock")
                state = advance_tax(state, DayClose("receipt-close", LAST, (
                    PositionCoverage("acct", "AAA", 0, True, "fixture-close", True),
                )), as_of=LAST, next_execution_day=PAY)
                self.assertEqual(state.ledger.allocations, ())
                gap = "receipt_entitlement_reconciliation_unknown"
                self.assertIn(gap, prepare_tax_plan(state, AccountState(1000, 1000, {}, {}, {}, {}), PAY).issues)
                policy = policy_for(state)
                result = run_full(policy, Orders({}), capital=1000, dates=(PAY,))
                self.assertEqual(result.provenance["tax_cash_status"], "UNRESOLVED")
                self.assertIn(gap, policy.tax_state.cash_issues)
                self.assertEqual(policy.tax_state.ledger.receipts, state.ledger.receipts)
