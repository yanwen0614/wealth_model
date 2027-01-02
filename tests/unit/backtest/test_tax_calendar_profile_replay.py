"""Candidate-only synthetic fact replay, recovery and public core cash journal checks."""
import copy
import unittest
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from backtest_core.contracts.cash import CashOperation, CashOperationKind
from backtest_core.contracts.cash_policy import CashPhase, CashPolicyContext
from backtest_core.engine.cash import apply_cash_operation
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import StatutoryTaxCashPolicy, plan_policy_cash
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import (
    OWNER,
    RESERVATION,
    TaxExecutionState,
    TaxExecutionStateV2,
    advance_tax,
    apply_tax_plan,
    prepare_tax_plan,
    reconcile_tax_cash_journal,
    tax_cash_source,
)
from backtest_core.ext.ashare_ca.tax_ledger.contracts import (
    CalendarBinding,
    DayClose,
    DividendEvent,
    DividendReceipt,
    FillFact,
    LedgerSnapshot,
    LedgerSnapshotV2,
    OpeningPosition,
    PositionCoverage,
    TaxLot,
    canonical,
)
from backtest_core.ext.ashare_ca.tax_ledger.ledger import HoldingTaxLedger
from backtest_core.ext.ashare_ca.tax_ledger.serialization import (
    checkpoint,
    checkpoint_v2,
    validated_snapshot,
    validated_snapshot_v2,
)

from tests.unit.backtest.test_tax_cash_policy import Orders, fixture_clock, run_full
from tests.unit.backtest.test_tax_execution import cash


def closing(on, shares):
    return DayClose(str(on), on, (PositionCoverage("acct", "AAA", shares, True, "fixture-close", True),))


def commit(state, fact, *, next_day=None):
    if type(fact) is DayClose:
        return advance_tax(state, fact, as_of=fact.settlement_date, next_execution_day=next_day)
    on = fact.record_date if type(fact) is DividendEvent else (
        fact.actual_date if type(fact) is DividendReceipt else fact.settlement_date)
    return advance_tax(state, fact, as_of=on, known_on=on, availability_source="synthetic-fixture-clock")


def entitled(binding: CalendarBinding | None = CalendarBinding(), *, receipt="100", clean: bool | None = True):
    lot = TaxLot("acct", "AAA", "original-lot", date(2024, 1, 31), 100, 100, "original-source")
    opening = OpeningPosition("acct", "AAA", "opening", (lot,), True, clean, "original-source")
    state = TaxExecutionState.open(date(2024, 1, 31), (opening,), calendar_binding=binding)
    state = commit(state, DividendEvent("acct", "AAA", "div", date(2024, 2, 1), "1", date(2024, 2, 5), "fixture-ca"))
    state = commit(state, closing(date(2024, 2, 1), 100), next_day=date(2024, 2, 2))
    state = commit(state, DividendReceipt("acct", "AAA", "receipt", "div", date(2024, 2, 5), receipt, "fixture-receipt"))
    return commit(state, closing(date(2024, 2, 5), 100), next_day=date(2024, 2, 6))


def sold(state):
    state = commit(state, FillFact("acct", "AAA", "sell-one", date(2024, 2, 29), "sell", 40, "fixture-fill"))
    state = commit(state, closing(date(2024, 2, 29), 60), next_day=date(2024, 3, 1))
    state = commit(state, FillFact("acct", "AAA", "sell-two", date(2024, 3, 1), "sell", 60, "fixture-fill"))
    return commit(state, closing(date(2024, 3, 1), 0), next_day=date(2024, 3, 4))


class CandidateReplayTests(unittest.TestCase):
    def test_unpaid_status_requires_accepted_complete_debit(self):
        state = sold(entitled())
        self.assertFalse(state.cash_records)
        with self.assertRaisesRegex(ValueError, "PAID.*accepted"):
            replace(state, groups=tuple(replace(group, status="PAID") for group in state.groups))

    def test_payment_day_must_strictly_follow_disposal(self):
        state = sold(entitled())
        for offset in (-1, 0):
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "payment day.*follow"):
                replace(state, groups=tuple(replace(group, payment_day=group.disposal_day + timedelta(days=offset))
                                            for group in state.groups))

    def test_strict_following_day_pays_only_prior_disposal_and_keeps_legitimate_paid(self):
        state = sold(entitled())
        state = replace(state, groups=tuple(replace(group, payment_day=group.disposal_day + timedelta(days=1))
                                            for group in state.groups))
        account = cash()
        on = date(2024, 3, 1)
        account, state = apply_tax_plan(state, account, prepare_tax_plan(state, account, on))
        self.assertEqual(account.cash, 92)
        self.assertEqual({group.disposal_day for group in state.groups if group.status == "PAID"}, {date(2024, 2, 29)})
        self.assertEqual(account.cash_book.liability_value, 6)
        on = date(2024, 3, 2)
        account, state = apply_tax_plan(state, account, prepare_tax_plan(state, account, on))
        self.assertEqual(account.cash, 86)
        self.assertEqual({group.status for group in replace(state).groups}, {"PAID"})
        context = CashPolicyContext(account, CashPhase.BEFORE_OPEN_ORDERS, on)
        plan = plan_policy_cash(state, context, known_asof=datetime(2024, 3, 2, 9, 30, tzinfo=UTC))
        self.assertEqual(plan.operations, ())
        self.assertTrue(plan.cash_funded)

    def test_zero_amount_candidate_requires_accepted_zero_debit(self):
        state = entitled()
        on = date(2025, 2, 3)
        state = commit(state, FillFact("acct", "AAA", "zero-tax-sale", on, "sell", 100, "fixture-fill"))
        state = commit(state, closing(on, 0), next_day=date(2025, 2, 4))
        self.assertEqual(state.groups[0].payable_cents, 0)
        with self.assertRaisesRegex(ValueError, "PAID.*accepted"):
            replace(state, groups=(replace(state.groups[0], status="PAID"),))
        account = cash()
        account, paid = apply_tax_plan(state, account, prepare_tax_plan(state, account, date(2025, 2, 4)))
        self.assertEqual(account.cash, 100)
        self.assertEqual(paid.groups[0].status, "PAID")
        self.assertTrue(any(record.accepted and record.operation.kind == CashOperationKind.DEBIT
                            and record.operation.amount == 0 for record in paid.cash_records))
        self.assertEqual(replace(paid), paid)

    def test_partial_and_rejected_debits_remain_unpaid_then_complete_from_actual_journal(self):
        state = sold(entitled())
        group = next(item for item in state.groups if item.disposal_day == date(2024, 3, 1))
        self.assertEqual(group.payable_cents, 600)
        on = date(2024, 3, 4)
        account = cash(2)
        instructions = ((CashOperationKind.RECOGNIZE_LIABILITY, 6), (CashOperationKind.RESERVE, 2),
                        (CashOperationKind.DEBIT, 2), (CashOperationKind.DEBIT, 4))
        for index, (kind, amount) in enumerate(instructions):
            operation = CashOperation(OWNER, f"{state.profile}:partial:{index}", kind, amount, "fixture",
                                      tax_cash_source(state), None if kind == CashOperationKind.RECOGNIZE_LIABILITY else RESERVATION,
                                      None if kind == CashOperationKind.RESERVE else group.group_id)
            account, record = apply_cash_operation(account, operation, owner=OWNER, trading_date=on,
                                                    phase=CashPhase.BEFORE_OPEN_ORDERS)
            self.assertEqual(record.accepted, index != 3)
        partial = reconcile_tax_cash_journal(state, account, as_of=on, reserve_upper_cents=1200)
        self.assertNotIn("PAID", {item.status for item in partial.groups})
        self.assertTrue(partial.pending_cash_operations)
        with self.assertRaisesRegex(ValueError, "PAID.*accepted"):
            replace(partial, groups=tuple(replace(item, status="PAID") if item.group_id == group.group_id else item
                                          for item in partial.groups))
        context = CashPolicyContext(account, CashPhase.BEFORE_OPEN_ORDERS, on)
        clock = datetime(2024, 3, 4, 9, 30, tzinfo=UTC)
        unpaid = plan_policy_cash(partial, context, known_asof=clock)
        self.assertEqual(unpaid.reserve_upper_cents, 1200)
        self.assertFalse(unpaid.cash_funded)
        # Explicit synthetic cash replenishment; actual accepted/rejected core records remain intact.
        account = replace(account, cash=100, available_cash=100)
        plan = plan_policy_cash(partial, replace(context, state=account), known_asof=clock)
        for operation in plan.operations:
            account, _ = apply_cash_operation(account, operation, owner=OWNER, trading_date=on,
                                               phase=CashPhase.BEFORE_OPEN_ORDERS)
        complete = reconcile_tax_cash_journal(partial, account, as_of=on, reserve_upper_cents=0)
        self.assertEqual(account.cash, 88)
        self.assertEqual({item.status for item in replace(complete).groups}, {"PAID"})
        self.assertTrue(any(not item.accepted for item in complete.cash_records))
        self.assertFalse(complete.pending_cash_operations)
        self.assertFalse(plan_policy_cash(complete, replace(context, state=account), known_asof=clock).operations)

    def test_candidate_daily_net_zero_then_fifo_matches_default_quantities(self):
        states = []
        for binding in (None, CalendarBinding()):
            lots = (TaxLot("acct", "AAA", "older", date(2024, 1, 30), 100, 100, "original-source"),
                    TaxLot("acct", "AAA", "newer", date(2024, 1, 31), 200, 200, "original-source"))
            opening = OpeningPosition("acct", "AAA", "opening", lots, True, True, "original-source")
            state = TaxExecutionState.open(date(2024, 1, 31), (opening,), calendar_binding=binding)
            state = commit(state, DividendEvent("acct", "AAA", "div", date(2024, 2, 1), "1", None, "fixture-ca"))
            state = commit(state, closing(date(2024, 2, 1), 300), next_day=date(2024, 2, 2))
            for side in ("sell", "buy"):
                state = commit(state, FillFact("acct", "AAA", side, date(2024, 2, 2), side, 100, "fixture-fill"))
            state = commit(state, closing(date(2024, 2, 2), 300), next_day=date(2024, 2, 5))
            self.assertEqual(state.ledger.disposals, ())
            state = commit(state, FillFact("acct", "AAA", "net-sell", date(2024, 3, 1), "sell", 150, "fixture-fill"))
            state = commit(state, closing(date(2024, 3, 1), 150), next_day=date(2024, 3, 4))
            states.append(state)
        legacy, candidate = states
        self.assertEqual(candidate.ledger.lots, legacy.ledger.lots)
        self.assertEqual(candidate.ledger.disposals, legacy.ledger.disposals)
        self.assertEqual({item.lot_id: item.shares for item in candidate.ledger.disposals}, {"older": 100, "newer": 50})
        self.assertEqual([item.rate for item in candidate.ledger.obligations], [Decimal("0.1"), Decimal("0.1")])

    def test_real_synthetic_wrapper_binds_profile_provenance_and_journal(self):
        state = sold(entitled())
        binding = CalendarBinding()
        ledger = validated_snapshot_v2(checkpoint_v2(state.ledger, expected_calendar_binding=binding),
                                       expected_calendar_binding=binding)
        policy = StatutoryTaxCashPolicy(
            replace(state, ledger=ledger), account_id="acct", declarations=(), phase_clock=fixture_clock,
            settlement_day=lambda trade: trade.execution_time.date(), settlement_source="fixture-same-day",
            next_execution_day=lambda on: on + timedelta(days=1))
        result = run_full(policy, Orders({}), capital=100, dates=(date(2024, 3, 4), date(2024, 3, 5)))
        self.assertEqual(result.provenance["tax_calendar_scope"], binding.profile)
        self.assertEqual(result.provenance["tax_calendar_binding"], binding.digest)
        self.assertEqual(result.provenance["tax_execution_profile"], state.profile)
        self.assertEqual(result.provenance["formal_actual"], "false")
        self.assertEqual(result.provenance["tax_cash_status"], "FUNDED")
        self.assertIsNotNone(result.final_account_state)
        assert result.final_account_state is not None
        self.assertEqual(result.final_account_state.cash, 86)
        self.assertEqual({group.status for group in policy.tax_state.groups}, {"PAID"})

    def test_bound_restore_then_close_and_cash_payment(self):
        state = entitled()
        assert type(state.ledger) is LedgerSnapshotV2
        binding = state.ledger.calendar_binding
        payload = checkpoint_v2(state.ledger, expected_calendar_binding=binding)
        restored = HoldingTaxLedger(state.ledger.as_of_date, calendar_binding=binding)
        restored.restore_v2(payload, expected_calendar_binding=binding)
        state = sold(replace(state, ledger=restored.snapshot()))
        self.assertEqual(sorted((item.shares, item.rate) for item in state.ledger.obligations),
                         [(40, Decimal("0.2")), (60, Decimal("0.1"))])
        self.assertEqual(sum(item.shares for item in state.ledger.disposals), 100)
        self.assertEqual(state.ledger.lots[0].remaining_shares, 0)
        self.assertFalse(state.ledger.formal_actual)
        account = cash()
        account, state = apply_tax_plan(state, account, prepare_tax_plan(state, account, date(2024, 3, 4)))
        self.assertEqual(account.cash, 86)
        self.assertEqual({group.status for group in state.groups}, {"PAID"})
        self.assertEqual(account.cash_book.liability_value, 0)
        again = reconcile_tax_cash_journal(state, account, as_of=date(2024, 3, 4), reserve_upper_cents=0)
        self.assertEqual({group.status for group in again.groups}, {"PAID"})

    def test_policy_plan_actual_journal_and_cross_binding_rejection(self):
        state = sold(entitled())
        assert type(state.ledger) is LedgerSnapshotV2
        on = date(2024, 3, 4)
        account = cash()
        context = CashPolicyContext(account, CashPhase.BEFORE_OPEN_ORDERS, on)
        clock = datetime(2024, 3, 4, 9, 30, tzinfo=UTC)
        plan = plan_policy_cash(state, context, known_asof=clock)
        self.assertEqual(plan.reserve_upper_cents, 0)
        self.assertFalse(plan.issues)
        for operation in plan.operations:
            self.assertIn(state.ledger.calendar_binding.digest, operation.source)
            account, _ = apply_cash_operation(account, operation, owner=OWNER, trading_date=on,
                                               phase=CashPhase.BEFORE_OPEN_ORDERS)
        observed = reconcile_tax_cash_journal(state, account, as_of=on, reserve_upper_cents=0)
        self.assertEqual(account.cash, 86)
        self.assertEqual({group.status for group in observed.groups}, {"PAID"})
        other_binding = replace(CalendarBinding(), source_references=("other explicit research fixture",))
        other = sold(entitled(other_binding))
        self.assertNotEqual({group.group_id for group in state.groups}, {group.group_id for group in other.groups})
        with self.assertRaises(ValueError):
            reconcile_tax_cash_journal(other, account, as_of=on, reserve_upper_cents=0)
        with self.assertRaises(ValueError):
            plan_policy_cash(other, replace(context, state=account), known_asof=clock)
        with self.assertRaises(ValueError):
            replace(other, cash_records=observed.cash_records)
        legacy = sold(entitled(None))
        self.assertTrue(all(group.status == "UNRESOLVED" for group in legacy.groups))
        with self.assertRaises(ValueError):
            reconcile_tax_cash_journal(legacy, account, as_of=on, reserve_upper_cents=0)

    def test_checkpoint_and_constructor_binding_attacks(self):
        state = entitled()
        binding = CalendarBinding()
        other = replace(binding, source_references=("different reference",))
        payload = checkpoint_v2(state.ledger, expected_calendar_binding=binding)
        for target in (payload, state.ledger):
            with self.assertRaises(ValueError):
                validated_snapshot_v2(target, expected_calendar_binding=other)
            with self.assertRaises(ValueError):
                validated_snapshot(target)
        with self.assertRaises(ValueError):
            checkpoint(state.ledger)
        for changes in ({"calendar_binding": None}, {"calendar_binding": other}, {"calendar_digest": "forged"},
                        {"schema": "tax_ledger_v1"}, {"formal_actual": True}):
            with self.assertRaises(ValueError):
                replace(state.ledger, **changes)
        for key in ("calendar_binding", "calendar_digest"):
            altered = copy.deepcopy(payload)
            del altered[key]
            with self.assertRaises(ValueError):
                validated_snapshot_v2(altered, expected_calendar_binding=binding)
        altered = copy.deepcopy(payload)
        altered["lots"][0]["remaining_shares"] = 99
        with self.assertRaises(ValueError):
            validated_snapshot_v2(altered, expected_calendar_binding=binding)
        with self.assertRaises(ValueError):
            TaxExecutionState(state.profile, state.ledger, state.as_of)
        with self.assertRaises(ValueError):
            replace(state, profile="statutory_personal_a_full_cash_v1")
        with self.assertRaises(ValueError):
            replace(state, ledger=LedgerSnapshot(state.ledger.as_of_date))
        with self.assertRaises(ValueError):
            TaxExecutionStateV2(state.profile, LedgerSnapshot(state.ledger.as_of_date), state.as_of)
        self.assertIsInstance(state.ledger, LedgerSnapshotV2)

    def test_legacy_unknown_not_upgraded_and_inputs_retained_on_fresh_replay(self):
        legacy = sold(entitled(None))
        before = canonical(legacy.ledger)
        candidate = sold(entitled())
        self.assertEqual(legacy.ledger.openings, candidate.ledger.openings)
        self.assertEqual(legacy.ledger.fills, candidate.ledger.fills)
        self.assertEqual(legacy.ledger.receipts, candidate.ledger.receipts)
        self.assertEqual(legacy.fact_inputs, candidate.fact_inputs)
        self.assertEqual(legacy.ledger.disposals, candidate.ledger.disposals)
        self.assertEqual(legacy.ledger.lots, candidate.ledger.lots)
        self.assertTrue(any("special_calendar_unconfirmed" in item.issues for item in legacy.ledger.obligations))
        self.assertTrue(all(item.status == "DETAIL" for item in candidate.ledger.obligations))
        with self.assertRaises(ValueError):
            validated_snapshot_v2(checkpoint(legacy.ledger), expected_calendar_binding=CalendarBinding())
        self.assertEqual(canonical(legacy.ledger), before)

    def test_receipt_99_and_unknown_history_remain_unfunded(self):
        for state in (sold(entitled(receipt="99")), sold(entitled(clean=None))):
            on = date(2024, 3, 4)
            context = CashPolicyContext(cash(), CashPhase.BEFORE_OPEN_ORDERS, on)
            plan = plan_policy_cash(state, context, known_asof=datetime(2024, 3, 4, 9, 30, tzinfo=UTC))
            self.assertIsNone(plan.reserve_upper_cents)
            self.assertTrue(plan.issues)
            self.assertFalse(prepare_tax_plan(state, cash(), on).cash_funded)

    def test_forged_obligations_and_cross_binding_groups_rejected(self):
        state = sold(entitled())
        payload = checkpoint_v2(state.ledger, expected_calendar_binding=CalendarBinding())
        altered = copy.deepcopy(payload)
        altered["obligations"][0]["rate"] = {"decimal": "0e0"}
        with self.assertRaises(ValueError):
            validated_snapshot_v2(altered, expected_calendar_binding=CalendarBinding())
        other = sold(entitled(replace(CalendarBinding(), source_references=("another source",))))
        with self.assertRaises(ValueError):
            replace(state, groups=other.groups)
        with self.assertRaises(ValueError):
            replace(state, groups=())
        with self.assertRaises(ValueError):
            replace(state, groups=(*state.groups, state.groups[0]))
