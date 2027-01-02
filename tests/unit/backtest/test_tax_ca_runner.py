"""Opt-in core 0.3.1 synthetic cash/CA closure; no real source or account IO."""
import hashlib
import json
import unittest
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal

from backtest_core.contracts import CostConfig, ExecutionConfig, ExecutionMode, PortfolioConfig, Side
from backtest_core.contracts.cash import CashOperationKind
from backtest_core.contracts.cash_policy import CashPhase
from backtest_core.contracts.execution_feedback import ExecutionPhase, ExecutionUpdate
from backtest_core.contracts.order import OrderIntent
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.ext.ashare_ca.ca_core.context import CorporateActionContext
from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import descriptor_from_row
from backtest_core.ext.ashare_ca.ca_core.tax_delegation import build_tax_delegation_plan, execution_calendar_sha256
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import StatutoryTaxCashPolicy
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import TaxExecutionState, advance_tax, calendar_binding_for
from backtest_core.ext.ashare_ca.tax_ledger.contracts import (
    CalendarBinding,
    DayClose,
    DividendEvent,
    DividendReceipt,
    FillFact,
    OpeningPosition,
    PositionCoverage,
    TaxLot,
    canonical,
)
from backtest_core.ext.ashare_ca.tax_ledger.serialization import (
    checkpoint,
    checkpoint_v2,
    validated_snapshot,
    validated_snapshot_v2,
)
from backtest_core.testing import SyntheticMarketProvider, make_bar

from backtest.cnn_adapter.tax_ca_runner import run_statutory_ca_backtest
from tests.unit.backtest.test_tax_ca_delegation import DAYS, SH, fixture

ZERO = CostConfig(commission_rate=0, min_commission=0, stamp_tax_rate=0, transfer_fee_rate=0, spread_floor=0)


def phase_clock(context):
    if context.buy_preview is not None: return context.buy_preview.execution_time
    if context.trades: return max(trade.execution_time for trade in context.trades)
    hour = 9 if context.phase == CashPhase.BEFORE_OPEN_ORDERS else 16 if context.phase == CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS else 15
    return datetime.combine(context.trading_date, time(hour), SH)


class ObserverClock:
    def __init__(self):
        self.days, self.cache = {}, {}
    def __call__(self, update):
        if update.event_id in self.cache: return self.cache[update.event_id]
        if update.trade is not None: result = update.trade.execution_time
        elif update.cash_operation is not None:
            phase = update.cash_operation.phase
            hour = 9 if phase == "before_open_orders" else 16 if phase == "after_all_fills_and_terminal_actions" else 15
            if phase == "before_buy_commit": hour = 9
            result = datetime.combine(update.trading_date, time(hour, 30 if phase == "before_buy_commit" else 0), SH)
        elif update.phase == ExecutionPhase.SNAPSHOT:
            count = self.days.get(update.trading_date, 0)
            self.days[update.trading_date] = count + 1
            result = datetime.combine(update.trading_date, time(9 if count == 0 else 16), SH)
        else: result = datetime.combine(update.trading_date, time(9, 30) if update.attempt_id else time(15), SH)
        self.cache[update.event_id] = result
        return result


class Strategy:
    def __init__(self, orders): self.orders, self.views = orders, []
    def orders_for(self, *, trading_date, signal_time, account, market):
        self.views.append((trading_date, account.available_cash))
        return self.orders.get(trading_date, ())


class Reader:
    def __init__(self): self.updates: list[ExecutionUpdate] = []
    def on_update(self, update): self.updates.append(update)


def make_policy(snapshot, scope, facts, coverage, *, calendar=None, state=None):
    plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
    state = state or TaxExecutionState.open(scope.window_start.replace(day=3),
        tuple(OpeningPosition(scope.account_id, code, f"opening-{code}", (), True, True, "fixture")
              for code in sorted({item.instrument_id for item in snapshot.descriptors})), calendar_binding=calendar)
    policy = StatutoryTaxCashPolicy(state, account_id=scope.account_id, declarations=plan.binding.declarations,
        phase_clock=phase_clock, settlement_day=lambda trade: trade.execution_time.date(), settlement_source="fixture-same-day-settlement",
        next_execution_day=lambda day: next(candidate for candidate in (*DAYS, DAYS[-1].replace(day=11)) if candidate > day),
        guard_records=plan.guard_records, source_coverage_id=coverage.source_id,
        ca_source_complete=coverage.ca_events_complete, quantity_source_complete=coverage.quantity_facts_complete)
    return policy


def run(snapshot, scope, facts, coverage, policy, strategy, *, days=DAYS, observers=(), **extra):
    capital = extra.pop("capital", 4000)
    return run_statutory_ca_backtest(snapshot=snapshot, binding_scope=scope, source_facts=facts, source_coverage=coverage,
        policy=policy, dates=days, expected_calendar_sha256=execution_calendar_sha256(days), observer_cutoff=ObserverClock(),
        observer_clock_source="fixture-model-execution-clock", execution_config=ExecutionConfig(execution_mode=ExecutionMode.T1_OPEN, final_liquidation="mark"),
        portfolio_config=PortfolioConfig(), cost_config=ZERO, observers=observers,
        market=SyntheticMarketProvider(make_bar(code, day, 10, open_=10) for day in days
            for code in sorted({item.instrument_id for item in snapshot.descriptors})), strategy=strategy,
        run_id="tax-ca-fixture", model_id="synthetic", initial_capital=capital, signal_timezone=SH, **extra)


def same_day_fixture(gross="0.50"):
    snapshot, scope, facts, coverage = fixture(gross=gross)
    row = dict(snapshot.descriptors[0].raw_row)
    del row["_row_hash"]
    row["派息日"] = 20240108
    row["_row_hash"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    descriptor = descriptor_from_row(row, table="dividend", file_sha256="a" * 64)
    snapshot = replace(snapshot, descriptors=(descriptor,))
    facts = (replace(facts[0], event_id=descriptor.event_id, row_sha256=row["_row_hash"]),)
    return snapshot, scope, facts, coverage


class TaxCABinary64Tests(unittest.TestCase):
    def test_exact_half_unit_different_day_control(self):
        snapshot, scope, facts, coverage = fixture(gross="0.50")
        policy = make_policy(snapshot, scope, facts, coverage)
        result = run(snapshot, scope, facts, coverage, policy, Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=300),),
                                                                     DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=300),)}), capital=10000)
        self.assertEqual(policy.tax_state.ledger.receipts[0].actual_amount, Decimal("150"))
        self.assertEqual(policy.tax_state.groups[0].unrounded_tax, Decimal("30"))
        self.assertEqual(result.provenance["tax_cash_status"], "FUNDED")

    def test_nonbinary_full_public_cash_closure_preserves_receipt_and_raw_tax_basis(self):
        mechanical = float(300) * float(Decimal("0.07"))
        self.assertEqual(str(mechanical), "21.000000000000004")
        for same_day in (False, True):
            for calendar in (None, CalendarBinding()):
                for sold in (100, 300):
                    with self.subTest(same_day=same_day, calendar=calendar, sold=sold):
                        snapshot, scope, facts, coverage = same_day_fixture("0.07") if same_day else fixture(gross="0.07")
                        policy = make_policy(snapshot, scope, facts, coverage, calendar=calendar)
                        reader = Reader()
                        result = run(snapshot, scope, facts, coverage, policy, Strategy({
                            DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=300),),
                            DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=sold),),
                        }), observers=(reader,), calendar_binding=calendar, capital=10000)
                        account = result.final_account_state
                        assert account is not None
                        declaration = policy.declarations[0]
                        receipt = policy.tax_state.ledger.receipts[0]
                        self.assertEqual(receipt.actual_amount, Decimal(str(mechanical)))
                        self.assertEqual(declaration.event.gross_per_share, Decimal("0.07"))
                        self.assertEqual(sum(item.registered_shares for item in policy.tax_state.ledger.allocations), 300)
                        self.assertEqual(sum(item.remaining_shares for item in policy.tax_state.ledger.allocations), 300-sold)
                        self.assertTrue(all(item.gross_per_share == Decimal("0.07") for item in policy.tax_state.ledger.allocations))
                        self.assertEqual(policy.tax_state.groups[0].unrounded_tax, Decimal("0.014")*sold)
                        self.assertEqual(policy.tax_state.groups[0].status, "PAID")
                        self.assertEqual(account.cash_book.liability_value, 0)
                        self.assertEqual(account.cash_book.reserved, (300-sold)*0.02)
                        self.assertFalse(account.cash_receivables)
                        self.assertEqual({item.operation.operation_id: item for item in policy.tax_state.cash_records},
                                         {item.operation.operation_id: item for item in account.cash_book.ledger.values()})
                        self.assertEqual(result.provenance["tax_cash_status"], "FUNDED")
                        self.assertEqual(result.provenance["formal_actual"], "false")
                        actual = [entry for update in reader.updates for entry in update.post_state.cash_receivables.values()]
                        self.assertTrue(actual)
                        self.assertTrue(all(item.amount == item.gross_amount == mechanical and item.withheld_amount == 0 for item in actual))
                        payment = next(update for update in reader.updates if update.pre_state.cash_receivables and not update.post_state.cash_receivables)
                        payment_id = declaration.payment_operation_id
                        assert payment_id is not None
                        self.assertEqual(payment.post_state.pending_cash[payment_id], mechanical)
                        buy = next(update for update in reader.updates if update.trade is not None and update.trade.side == Side.BUY)
                        self.assertEqual(buy.pre_state.cash_book.reserved, 6)
                        ledger = policy.tax_state.ledger
                        if calendar is None:
                            restored = validated_snapshot(json.loads(json.dumps(checkpoint(ledger))))
                        else:
                            restored = validated_snapshot_v2(json.loads(json.dumps(checkpoint_v2(ledger, expected_calendar_binding=calendar))),
                                                             expected_calendar_binding=calendar)
                        self.assertEqual(canonical(restored), canonical(ledger))
                        self.assertEqual(hashlib.sha256(canonical(restored).encode()).hexdigest(), hashlib.sha256(canonical(ledger).encode()).hexdigest())
                        self.assertEqual(restored.receipts[0], receipt)


class TaxCASameDayPaymentTests(unittest.TestCase):
    def test_default_none_context_same_day_gross_path_is_preserved(self):
        snapshot, scope, _, _ = same_day_fixture()
        context = CorporateActionContext(snapshot, period_id=scope.period_id, reset_anchor=scope.window_start,
                                         empty_reset=True, strict_tax=False)
        result = run_account_backtest_from_orders(
            dates=DAYS, strategy=Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=400),),
                                          DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=400),)}),
            market=SyntheticMarketProvider(make_bar("AAA", day, 10, open_=10) for day in DAYS),
            execution_config=ExecutionConfig(execution_mode=ExecutionMode.T1_OPEN, final_liquidation="mark"),
            portfolio_config=PortfolioConfig(), cost_config=ZERO, initial_capital=10000,
            run_id="same-day-default-context", model_id="synthetic", signal_timezone=SH,
            observer=context, account_actions_provider=context.account_actions_for_day)
        account = result.final_account_state
        assert account is not None
        self.assertIsNone(context.cash_tax_delegate)
        self.assertEqual(account.gross_cash_dividends_paid, 200)
        self.assertEqual(account.cash, 10192)

    def test_same_day_public_runner_retains_real_receipt_tax_and_journal(self):
        snapshot, scope, facts, coverage = same_day_fixture()
        for calendar in (None, CalendarBinding()):
            with self.subTest(calendar=calendar):
                policy = make_policy(snapshot, scope, facts, coverage, calendar=calendar)
                reader = Reader()
                strategy = Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=400),),
                                     DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=400),)})
                result = run(snapshot, scope, facts, coverage, policy, strategy, capital=10000,
                             observers=(reader,), calendar_binding=calendar)
                account = result.final_account_state
                assert account is not None
                self.assertEqual(policy.tax_state.ledger.receipts[0].actual_amount, 200)
                self.assertEqual(policy.tax_state.groups[0].status, "PAID")
                self.assertEqual(account.cash, 10152)
                self.assertFalse(account.cash_receivables)
                self.assertEqual(account.cash_book.liability_value, 0)
                self.assertEqual(tuple(policy.tax_state.cash_records), tuple(account.cash_book.ledger.values()))
                self.assertEqual(sum(record.applied_amount for record in policy.tax_state.cash_records
                                     if record.operation.kind == CashOperationKind.DEBIT), 40)
                self.assertEqual(result.provenance["formal_actual"], "false")


class TaxCARunnerTests(unittest.TestCase):
    def test_e_day_keeps_receivable_inventory_and_unpaid_tax_without_buffer(self):
        snapshot, scope, facts, coverage = fixture()
        policy = make_policy(snapshot, scope, facts, coverage)
        result = run(snapshot, scope, facts, coverage, policy, Strategy({
            DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=200),),
            DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=100),),
        }), days=DAYS[:3])
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.positions, {"AAA": 100})
        self.assertEqual(account.cash, 2997)
        self.assertEqual(sum(item.amount for item in account.cash_receivables.values()), 200)
        self.assertEqual(account.cash_book.liability_value, 20)
        self.assertEqual(result.account_snapshots[-1].nav, 4177)
        self.assertFalse(policy.tax_state.ledger.receipts)
        self.assertEqual(policy.tax_state.as_of, DAYS[2])

    def test_missing_in_window_ca_date_and_wrong_reset_are_rejected(self):
        snapshot, scope, facts, coverage = fixture()
        for days, message in ((DAYS[:2] + DAYS[3:], "absent from actual execution calendar"),
                              (DAYS[1:], "outside source/plan window")):
            with self.subTest(days=days), self.assertRaisesRegex(ValueError, message):
                run(snapshot, scope, facts, coverage, make_policy(snapshot, scope, facts, coverage), Strategy({}), days=days)

    def test_sell_then_buy_consumes_real_proceeds_with_live_tax_reserve(self):
        snapshot, scope, facts, coverage = fixture()
        other, _, other_facts, _ = fixture(code="BBB", row_id=8)
        snapshot = replace(snapshot, descriptors=(*snapshot.descriptors, *other.descriptors))
        facts = (*facts, *other_facts)
        policy = make_policy(snapshot, scope, facts, coverage)
        reader = Reader()
        result = run(snapshot, scope, facts, coverage, policy, Strategy({
            DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=200),),
            DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=200), OrderIntent("BBB", Side.BUY, shares=300)),
        }), observers=(reader,))
        fills = [item for item in reader.updates if item.trade is not None and item.trading_date == DAYS[2]]
        self.assertEqual([item.trade.side for item in fills if item.trade is not None], [Side.SELL, Side.BUY])
        self.assertLess(fills[0].pre_state.available_cash, 3003)
        self.assertGreaterEqual(fills[1].pre_state.available_cash, 3003)
        self.assertEqual(fills[1].pre_state.cash_book.reserved, 40)
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.positions, {"BBB": 300})
        self.assertEqual(account.cash, 1153)

    def test_entry_rejects_conflicting_hook_calendar_and_coverage(self):
        snapshot, scope, facts, coverage = fixture()
        for extra in ({"observer": Reader()}, {"quantity_rule_resolver": object()},
                      {"account_actions_provider": object()}, {"execution_calendar": DAYS}):
            policy = make_policy(snapshot, scope, facts, coverage)
            with self.subTest(extra=tuple(extra)), self.assertRaisesRegex(ValueError, "duplicate hook"):
                run(snapshot, scope, facts, coverage, policy, Strategy({}), **extra)
        policy = make_policy(snapshot, scope, facts, coverage)
        with self.assertRaisesRegex(ValueError, "coverage assertions"):
            run(snapshot, scope, facts, replace(coverage, quantity_facts_complete=False), policy, Strategy({}))

    def test_imported_99_receipt_cannot_become_funded_while_100_control_can(self):
        snapshot, scope, facts, coverage = fixture()
        for amount in ("99", "100"):
            with self.subTest(amount=amount):
                opening, record, sold, paid = (date(2023, 12, day) for day in (4, 5, 6, 7))
                state = TaxExecutionState.open(opening, (OpeningPosition("acct", "AAA", "history",
                    (TaxLot("acct", "AAA", "lot", opening, 100, 100, "lot-source"),), True, True, "history-source"),))
                for fact, day in ((DividendEvent("acct", "AAA", "prior", record, "1", None, "prior-source"), record),
                                  (DayClose("record", record, (PositionCoverage("acct", "AAA", 100, True, "record-source", True),)), record),
                                  (FillFact("acct", "AAA", "sell", sold, "sell", 100, "sell-source"), sold),
                                  (DayClose("sold", sold, (PositionCoverage("acct", "AAA", 0, True, "sold-source", True),)), sold),
                                  (DividendReceipt("acct", "AAA", "receipt", "prior", paid, amount, "receipt-source"), paid),
                                  (DayClose("paid", paid, (PositionCoverage("acct", "AAA", 0, True, "paid-source", True),)), paid)):
                    state = advance_tax(state, fact, as_of=day, known_on=day, availability_source="history-clock",
                                        next_execution_day=day.replace(day=day.day + 1))
                policy = make_policy(snapshot, scope, facts, coverage, state=state)
                result = run(snapshot, scope, facts, coverage, policy, Strategy({}))
                self.assertEqual(result.provenance["tax_cash_status"], "UNRESOLVED" if amount == "99" else "FUNDED")
                if amount == "99":
                    self.assertIn("receipt_entitlement_amount_mismatch", result.provenance["tax_cash_issues"])

    def test_mixed_and_rights_positive_are_not_delegated(self):
        for snapshot, scope, facts, coverage in (fixture(share="1"), fixture(table="right_issue")):
            with self.subTest(event=snapshot.descriptors[0].event_id):
                policy = make_policy(snapshot, scope, facts, coverage)
                self.assertFalse(policy.declarations)
                result = run(snapshot, scope, facts, coverage, policy, Strategy({}))
                self.assertEqual(result.provenance["tax_cash_status"], "FUNDED")
                policy = make_policy(snapshot, scope, facts, coverage)
                with self.assertRaises(ValueError):
                    run(snapshot, scope, facts, coverage, policy,
                        Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=100),)}))

    def test_late_knowledge_is_not_a_tax_delegation_at_record_time(self):
        snapshot, scope, facts, coverage = fixture(announced=20240107)
        policy = make_policy(snapshot, scope, facts, coverage)
        with self.assertRaisesRegex(ValueError, "knowledge_not_available|coverage|UNRESOLVED|unknown"):
            run(snapshot, scope, facts, coverage, policy,
                Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=100),)}))

    def test_source_coverage_is_never_promoted_to_verified(self):
        snapshot, scope, facts, coverage = fixture()
        coverage = replace(coverage, ca_events_complete=False, quantity_facts_complete=True)
        policy = make_policy(snapshot, scope, facts, coverage)
        result = run(snapshot, scope, facts, coverage, policy, Strategy({}))
        close = policy.tax_state.ledger.closes[-1].coverage[0]
        self.assertFalse(close.dividend_events_complete)
        self.assertTrue(close.quantity_facts_complete)
        self.assertEqual(result.provenance["source_completeness"], "caller_claim_only")
        self.assertEqual(result.provenance["tax_cash_status"], "UNRESOLVED")

    def test_explicit_matching_v2_binding_closes_without_implicit_upgrade(self):
        snapshot, scope, facts, coverage = fixture()
        binding = CalendarBinding()
        policy = make_policy(snapshot, scope, facts, coverage, calendar=binding)
        strategy = Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=100),)})
        result = run(snapshot, scope, facts, coverage, policy, strategy, calendar_binding=binding)
        self.assertEqual(result.provenance["tax_calendar_binding"], binding.digest)
        self.assertEqual(calendar_binding_for(policy.tax_state), binding)
        self.assertEqual(policy.tax_state.ledger.receipts[0].actual_amount, 100)
        self.assertEqual(result.provenance["formal_actual"], "false")

    def test_calendar_binding_requires_explicit_matching_v2_policy(self):
        snapshot, scope, facts, coverage = fixture()
        binding = CalendarBinding()
        cases = ((None, binding, "mismatch"), (binding, None, "explicit expected"),
                 (binding, CalendarBinding(source_references=("synthetic-mismatch-only",)), "mismatch"),
                 (None, object(), "exact registered"))
        for state_binding, expected, message in cases:
            with self.subTest(state_binding=state_binding, expected=expected):
                policy = make_policy(snapshot, scope, facts, coverage, calendar=state_binding)
                before = policy.tax_state
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    run(snapshot, scope, facts, coverage, policy, Strategy({}), calendar_binding=expected)
                self.assertIs(policy.tax_state, before)

    def test_full_sale_retains_record_entitlement_and_liability(self):
        snapshot, scope, facts, coverage = fixture()
        policy = make_policy(snapshot, scope, facts, coverage)
        strategy = Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=100),),
                             DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=100),)})
        result = run(snapshot, scope, facts, coverage, policy, strategy)
        account = result.final_account_state
        assert account is not None
        self.assertFalse(account.positions)
        self.assertEqual(account.cash, 4078)  # 4000 - 1001 + 999 + 100 gross - 20 tax.
        self.assertEqual(account.cash_book.reserved, 0)
        self.assertEqual(policy.tax_state.ledger.receipts[0].actual_amount, 100)
        self.assertEqual(policy.tax_state.groups[0].status, "PAID")

    def test_guard_record_zero_is_safe_but_unknown_positive_is_rejected(self):
        snapshot, scope, facts, coverage = fixture(gross=None)
        policy = make_policy(snapshot, scope, facts, coverage)
        result = run(snapshot, scope, facts, coverage, policy, Strategy({}))
        self.assertEqual(result.provenance["tax_cash_status"], "FUNDED")
        self.assertTrue(all(item.dividend_events_complete for close in policy.tax_state.ledger.closes for item in close.coverage))
        self.assertFalse(policy.declarations)
        policy = make_policy(snapshot, scope, facts, coverage)
        later = run(snapshot, scope, facts, coverage, policy,
                    Strategy({DAYS[1]: (OrderIntent("AAA", Side.BUY, shares=100),)}))
        self.assertEqual(later.provenance["tax_cash_status"], "FUNDED")
        later_account = later.final_account_state
        assert later_account is not None
        self.assertEqual(later_account.positions, {"AAA": 100})
        policy = make_policy(snapshot, scope, facts, coverage)
        with self.assertRaisesRegex(ValueError, "cash_amount_unknown|unresolved_positive|unresolved_guard|unbounded tax coverage"):
            run(snapshot, scope, facts, coverage, policy,
                Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=100),)}))

    def test_known_zero_cash_without_declaration_does_not_create_unknown_tax(self):
        snapshot, scope, facts, coverage = fixture(gross="0")
        policy = make_policy(snapshot, scope, facts, coverage)
        result = run(snapshot, scope, facts, coverage, policy,
                     Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=100),)}))
        self.assertEqual(result.provenance["tax_cash_status"], "FUNDED")
        self.assertFalse(policy.declarations)
        self.assertFalse(policy.tax_state.groups)
        self.assertTrue(all(item.dividend_events_complete for close in policy.tax_state.ledger.closes for item in close.coverage))

    def test_partial_sale_keeps_full_record_entitlement_and_actual_cash_closes(self):
        snapshot, scope, facts, coverage = fixture()
        policy = make_policy(snapshot, scope, facts, coverage)
        strategy = Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=200),), DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=100),)})
        readers = (Reader(), Reader(), Reader())
        result = run(snapshot, scope, facts, coverage, policy, strategy, observers=readers)
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.cash, 3177)
        self.assertEqual(account.positions["AAA"], 100)
        self.assertEqual(policy.tax_state.ledger.receipts[0].actual_amount, 200)
        self.assertEqual(policy.tax_state.groups[0].status, "PAID")
        self.assertEqual(account.cash_book.reserved, 20)
        self.assertEqual(result.account_snapshots[-1].nav, 4177)
        self.assertEqual(strategy.views[-1][1], account.available_cash)
        self.assertEqual(account.available_cash, 3157)  # One live reserve, not two deductions.
        updates = readers[0].updates
        self.assertTrue(updates)
        self.assertTrue(all(a is b is c for a, b, c in zip(*(reader.updates for reader in readers), strict=True)))
        self.assertEqual(int(result.provenance["occupancy_updates"]), len(updates))
        plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        added, seen = [], set()
        for update in updates:
            added.extend(set(update.post_state.processed_action_operations) - seen)
            seen.update(update.post_state.processed_action_operations)
        self.assertCountEqual(added, [operation.operation_id for operation in plan.operations])
        payment = next(update for update in updates if update.pre_state.cash_receivables and not update.post_state.cash_receivables)
        self.assertEqual(payment.post_state.cash - payment.pre_state.cash, 200)
        self.assertEqual(sum(item.amount for item in payment.pre_state.cash_receivables.values()), 200)
        debits = [record for record in policy.tax_state.cash_records if record.operation.kind == CashOperationKind.DEBIT]
        self.assertEqual(sum(record.applied_amount for record in debits), 20)
        self.assertEqual(tuple(policy.tax_state.cash_records), tuple(account.cash_book.ledger.values()))
        buy = next(update for update in updates if update.trade is not None and update.trade.side == Side.BUY)
        self.assertEqual(buy.pre_state.cash_book.reserved, 40)
        self.assertEqual(buy.post_state.available_cash, 1958)
