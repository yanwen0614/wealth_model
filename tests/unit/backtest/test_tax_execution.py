"""Synthetic ledger and core 0.2.1 cash primitive checks; no runner claim."""

import unittest
from dataclasses import replace
from datetime import date
from decimal import Decimal, localcontext

from backtest_core.contracts.account import AccountState
from backtest_core.contracts.cash import CashOperation, CashOperationKind, cash_key
from backtest_core.engine.account import account_nav
from backtest_core.engine.cash import apply_cash_operation
from backtest_core.ext.ashare_ca.tax_exec import tax_execution as execution
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import (
    TaxExecutionState,
    accept_tax_plan,
    apply_tax_plan,
    prepare_tax_plan,
)
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import (
    advance_tax as commit_tax,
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


def day(month, number):
    return date(2024, month, number)


def cash(amount: float = 100):
    return AccountState(amount, amount, {}, {}, {}, {})


def close(on, shares):
    return DayClose(str(on), on, (PositionCoverage("acct", "AAA", shares, True, "eod", True),))


def advance_tax(state, fact, **kwargs):
    """Fixtures assert each event is known on its record day, not before it."""
    if isinstance(fact, DayClose):
        return commit_tax(state, fact, as_of=fact.settlement_date, **kwargs)
    on = fact.record_date if isinstance(fact, DividendEvent) else (
        fact.settlement_date if isinstance(fact, FillFact) else fact.actual_date
    )
    return commit_tax(state, fact, as_of=on, known_on=on, availability_source="synthetic_fixture_clock", **kwargs)


def initial(acquired=day(1, 2), shares=100):
    lot = TaxLot("acct", "AAA", "opening-lot", acquired, shares, shares, "opening")
    opening = OpeningPosition("acct", "AAA", "opening", (lot,), True, True, "opening")
    return TaxExecutionState.open(day(1, 30), (opening,))


def entitled(gross="1", acquired=day(1, 2)):
    state = initial(acquired)
    state = advance_tax(state, DividendEvent("acct", "AAA", "div", day(2, 1), gross, day(2, 5), "ca"))
    return advance_tax(state, close(day(2, 1), 100), next_execution_day=day(2, 2))


def disposed(gross="1", sell=40):
    state = entitled(gross)
    state = advance_tax(state, FillFact("acct", "AAA", "fill", day(2, 2), "sell", sell, "real-fill"))
    return advance_tax(state, close(day(2, 2), 100 - sell), next_execution_day=day(2, 5))


class TaxExecutionTests(unittest.TestCase):
    def test_prepare_is_pure_and_reserve_does_not_reduce_nav(self):
        state = entitled()
        account = cash()
        plan = prepare_tax_plan(state, account, day(2, 2))
        self.assertEqual(state, entitled())
        self.assertEqual(account.cash, 100)
        updated, committed = apply_tax_plan(state, account, plan)
        self.assertEqual(updated.cash, 100)
        self.assertEqual(account_nav(updated, {}), 100)
        self.assertEqual(updated.available_cash, 80)
        self.assertEqual(updated.cash_book.liability_value, 0)
        self.assertEqual(committed.ledger, state.ledger)
        replay_cash, replay_tax = apply_tax_plan(committed, updated, plan)
        self.assertIs(replay_cash, updated)
        self.assertIs(replay_tax, committed)

    def test_group_sum_ceil_once_oracle_independent_of_decimal_context(self):
        lots = tuple(TaxLot("acct", "AAA", f"lot{i}", day(1, i + 2), shares, shares, "src")
                     for i, shares in enumerate((1, 2)))
        opening = OpeningPosition("acct", "AAA", "op", lots, True, True, "src")
        state = TaxExecutionState.open(day(1, 30), (opening,))
        state = advance_tax(state, DividendEvent("acct", "AAA", "div", day(2, 1), "0.011", None, "ca"))
        state = advance_tax(state, close(day(2, 1), 3), next_execution_day=day(2, 2))
        state = advance_tax(state, FillFact("acct", "AAA", "sold", day(2, 6), "sell", 3, "fill"))
        with localcontext() as context:
            context.prec = 2
            state = advance_tax(state, close(day(2, 6), 0), next_execution_day=day(2, 7))
        self.assertEqual(len(state.groups), 1)
        group = state.groups[0]
        self.assertEqual(len(group.obligation_ids), 2)
        self.assertEqual(group.unrounded_tax, Decimal("0.0033"))
        self.assertEqual(group.payable_cents, 1)
        self.assertEqual(sorted(Decimal(str(item.unrounded_tax)) for item in state.ledger.obligations),
                         [Decimal("0.0011"), Decimal("0.0022")])

    def test_special_calendar_keeps_uncertainty_and_never_debits(self):
        state = entitled(acquired=day(1, 29))
        state = advance_tax(state, FillFact("acct", "AAA", "s", day(2, 6), "sell", 100, "fill"))
        state = advance_tax(state, close(day(2, 6), 0), next_execution_day=day(2, 7))
        group = state.groups[0]
        self.assertEqual(group.status, "UNRESOLVED")
        self.assertEqual(group.possible_rates, (Decimal("0"), Decimal("0.1"), Decimal("0.2")))
        self.assertEqual(group.upper_cents, 2000)
        plan = prepare_tax_plan(state, cash(), day(2, 7))
        self.assertEqual(plan.required_reserve_cents, 2000)
        self.assertFalse(any(op.kind == CashOperationKind.DEBIT for op in plan.operations))

    def test_unknown_history_is_not_resolved_by_twenty_percent_bound(self):
        state = entitled()
        unknown = replace(state.ledger.openings[0], tax_history_clean=None)
        state = TaxExecutionState.open(day(1, 30), (unknown,))
        state = advance_tax(state, DividendEvent("acct", "AAA", "div", day(2, 1), "1", None, "ca"))
        state = advance_tax(state, close(day(2, 1), 100), next_execution_day=day(2, 2))
        state = advance_tax(state, FillFact("acct", "AAA", "s", day(2, 6), "sell", 100, "fill"))
        state = advance_tax(state, close(day(2, 6), 0), next_execution_day=day(2, 7))
        self.assertEqual(state.groups[0].possible_rates, ())
        self.assertIsNone(state.groups[0].upper_cents)
        self.assertFalse(prepare_tax_plan(state, cash(), day(2, 7)).cash_funded)

    def test_fill_duplicate_conflict_and_stale_plan(self):
        state = entitled()
        fill = FillFact("acct", "AAA", "s", day(2, 2), "sell", 40, "actual")
        state = advance_tax(state, fill)
        self.assertEqual(state, advance_tax(state, fill))
        with self.assertRaisesRegex(ValueError, "conflict"):
            advance_tax(state, replace(fill, shares=41))
        plan = prepare_tax_plan(state, cash(), day(2, 2))
        with self.assertRaisesRegex(ValueError, "stale"):
            apply_tax_plan(state, cash(101), plan)

    def test_core_precision_failure_is_preserved_without_epsilon(self):
        state = initial(shares=1)
        state = advance_tax(state, DividendEvent("acct", "AAA", "div", day(2, 1), "0.00001", None, "ca"))
        state = advance_tax(state, close(day(2, 1), 1), next_execution_day=day(2, 2))
        account = cash(1e15)
        plan = prepare_tax_plan(state, account, day(2, 2))
        self.assertFalse(plan.cash_funded)
        self.assertIn("amount_below_cash_precision", plan.issues)
        account, state = apply_tax_plan(state, account, plan)
        self.assertTrue(state.pending_cash_operations)
        self.assertEqual(account.available_cash, 1e15)

    def test_liability_then_debit_no_double_nav_deduction(self):
        state = disposed()
        account, state = apply_tax_plan(state, cash(), prepare_tax_plan(state, cash(), day(2, 2)))
        self.assertEqual(state.groups[0].rate, Decimal("0.2"))
        self.assertEqual(account_nav(account, {}), 92)
        self.assertEqual(state.groups[0].status, "DETERMINED")
        plan = prepare_tax_plan(state, account, day(2, 5))
        self.assertEqual(state.groups[0].status, "DETERMINED")
        account, state = apply_tax_plan(state, account, plan)
        self.assertEqual(account.cash, 92)
        self.assertEqual(account_nav(account, {}), 92)
        self.assertEqual(state.groups[0].status, "PAID")

    def test_net_fifo_partial_disposal_multiple_events(self):
        state = entitled()
        state = advance_tax(state, DividendEvent("acct", "AAA", "div2", day(2, 2), "2", None, "ca2"))
        state = advance_tax(state, close(day(2, 2), 100), next_execution_day=day(2, 5))
        for identifier, side, shares in (("s", "sell", 70), ("b", "buy", 20)):
            state = advance_tax(state, FillFact("acct", "AAA", identifier, day(2, 6), side, shares, identifier))
        self.assertEqual(state.ledger.lots[0].remaining_shares, 100)
        state = advance_tax(state, close(day(2, 6), 50), next_execution_day=day(2, 7))
        self.assertEqual([lot.remaining_shares for lot in state.ledger.lots], [50])
        self.assertEqual(len(state.ledger.disposals), 1)
        self.assertEqual(state.ledger.disposals[0].shares, 50)
        self.assertEqual(sorted(group.payable_cents for group in state.groups if group.payable_cents is not None), [500, 1000])
        self.assertEqual([item.remaining_shares for item in state.ledger.allocations], [50, 50])

    def test_receipt_is_actual_fact_not_planned_date_or_cash_difference(self):
        state = entitled()
        plan = prepare_tax_plan(state, cash(1000), day(2, 5))
        self.assertEqual(state.ledger.receipts, ())
        self.assertFalse(any(op.kind == CashOperationKind.DEBIT for op in plan.operations))
        receipt = DividendReceipt("acct", "AAA", "receipt", "div", day(2, 6), "100", "ca-paid-event")
        actual = advance_tax(state, receipt)
        self.assertEqual(actual.seen_fact_ids, ("receipt",))
        self.assertEqual(advance_tax(actual, receipt), actual)
        with self.assertRaisesRegex(ValueError, "conflict"):
            advance_tax(actual, replace(receipt, actual_amount="99"))
        with self.assertRaisesRegex(ValueError, "event-level"):
            advance_tax(state, replace(receipt, source_id=None))

    def test_failed_id_replay_and_new_attempt_after_cash_arrives(self):
        state = disposed(sell=100)
        account = cash(1)
        plan = prepare_tax_plan(state, account, day(2, 5))
        account, state = apply_tax_plan(state, account, plan)
        self.assertEqual(state.groups[0].status, "UNDERFUNDED")
        failed = next(record for record in state.cash_records if record.operation.kind == CashOperationKind.DEBIT)
        self.assertFalse(failed.accepted)
        funded = replace(account, cash=101, available_cash=101)
        replayed, old_record = apply_cash_operation(funded, failed.operation, owner=failed.operation.owner,
                                                  trading_date=day(2, 6), phase="replay")
        self.assertIs(replayed, funded)
        self.assertEqual(old_record, failed)
        with self.assertRaisesRegex(ValueError, "payload conflict"):
            apply_cash_operation(funded, replace(failed.operation, amount=9), owner=failed.operation.owner,
                                 trading_date=day(2, 6), phase="replay")
        new_plan = prepare_tax_plan(state, funded, day(2, 6))
        new_debit = next(op for op in new_plan.operations if op.kind == CashOperationKind.DEBIT)
        self.assertNotEqual(new_debit.operation_id, failed.operation.operation_id)
        account, paid = apply_tax_plan(state, funded, new_plan)
        self.assertEqual(paid.groups[0].status, "PAID")
        self.assertIn(failed, paid.cash_records)
        self.assertEqual(account.cash, 81)

    def test_external_owner_reservation_not_released_or_spent(self):
        external = CashOperation("other", "op", CashOperationKind.RESERVE, 99, "external", "external", "hold")
        account, _ = apply_cash_operation(cash(), external, owner="other", trading_date=day(2, 1), phase="external")
        state = entitled()
        plan = prepare_tax_plan(state, account, day(2, 2))
        self.assertFalse(plan.cash_funded)
        self.assertGreater(plan.shortfall_cents, 0)
        account, _ = apply_tax_plan(state, account, plan)
        self.assertEqual(account.cash_book.reservations[cash_key("other", "hold")], 99)
        self.assertEqual(account.cash, 100)

    def test_future_fact_prefix_control_and_explicit_knowledge(self):
        state = entitled()
        baseline = prepare_tax_plan(state, cash(), day(2, 2))
        future = (
            FillFact("acct", "AAA", "future-fill", day(3, 1), "sell", 100, "real-fill"),
            DividendReceipt("acct", "AAA", "future-receipt", "div", day(3, 1), "100", "ca-receipt"),
            DividendEvent("acct", "AAA", "future-unknown-ca", day(3, 1), None, None, None),
        )
        for fact in future:
            state = commit_tax(state, fact, as_of=day(2, 1), known_on=day(3, 1),
                               availability_source="synthetic_fixture_clock")
        prefix = prepare_tax_plan(state, cash(), day(2, 2))
        self.assertEqual(prefix.operations, baseline.operations)
        self.assertEqual(prefix.required_reserve_cents, baseline.required_reserve_cents)
        self.assertEqual(state.ledger, baseline.base_tax.ledger)
        self.assertEqual(state.seen_fact_ids, ())
        self.assertEqual(len(state.pending_facts), 3)
        before, _ = apply_tax_plan(baseline.base_tax, cash(), baseline)
        after, _ = apply_tax_plan(state, cash(), prefix)
        self.assertEqual(before, after)
        self.assertEqual(account_nav(before, {}), account_nav(after, {}))
        with self.assertRaisesRegex(ValueError, "known_on"):
            commit_tax(state, future[0], as_of=day(2, 1))

    def test_preknown_future_fill_does_not_become_actual_until_occurrence(self):
        state = entitled()
        future = FillFact("acct", "AAA", "future", day(3, 1), "sell", 100, "fill")
        queued = commit_tax(state, future, as_of=day(2, 1), known_on=day(2, 1),
                            availability_source="synthetic_fixture_clock")
        self.assertEqual(queued.ledger, state.ledger)
        self.assertEqual(queued.ledger.fills, ())
        self.assertEqual(prepare_tax_plan(queued, cash(), day(2, 2)).operations,
                         prepare_tax_plan(state, cash(), day(2, 2)).operations)

    def test_no_paid_state_without_actual_core_journal(self):
        state = disposed()
        plan = prepare_tax_plan(state, cash(), day(2, 5))
        self.assertEqual(state.groups[0].status, "DETERMINED")
        with self.assertRaisesRegex(ValueError, "actual core cash receipt"):
            accept_tax_plan(state, plan, cash())

    def test_zero_rate_can_be_paid_only_by_accepted_zero_debit(self):
        state = entitled(acquired=date(2022, 1, 2))
        state = advance_tax(state, FillFact("acct", "AAA", "s", day(2, 6), "sell", 100, "fill"))
        state = advance_tax(state, close(day(2, 6), 0), next_execution_day=day(2, 7))
        self.assertEqual(state.groups[0].payable_cents, 0)
        account, state = apply_tax_plan(state, cash(), prepare_tax_plan(state, cash(), day(2, 7)))
        self.assertEqual(state.groups[0].status, "PAID")
        self.assertEqual(account.cash, 100)
        self.assertTrue(any(record.accepted and record.operation.kind == CashOperationKind.DEBIT
                            for record in state.cash_records))

    def test_future_disposal_rounding_reserve_bound_covers_split_groups(self):
        state = entitled(gross="0.001")
        plan = prepare_tax_plan(state, cash(), day(2, 2))
        # 100 future one-share disposal groups can each ceil to 1 cent.
        self.assertEqual(plan.required_reserve_cents, 100)
        self.assertGreaterEqual(plan.required_reserve_cents, 100 * 1)

    def test_unreceived_dividend_is_not_own_cash_and_shortfall_persists(self):
        state = entitled()
        plan = prepare_tax_plan(state, cash(1), day(2, 2))
        self.assertFalse(plan.cash_funded)
        self.assertEqual(plan.shortfall_cents, 2000)
        account, state = apply_tax_plan(state, cash(1), plan)
        self.assertEqual(account.cash, 1)
        self.assertEqual(account.available_cash, 1)
        self.assertEqual(state.shortfall_cents, 2000)
        self.assertEqual(state.ledger.receipts, ())

    def test_queued_inputs_must_be_processed_when_cutoff_reaches_them(self):
        state = entitled()
        future = FillFact("acct", "AAA", "future", day(3, 1), "sell", 100, "fill")
        state = commit_tax(state, future, as_of=day(2, 1), known_on=day(3, 1),
                           availability_source="synthetic_fixture_clock")
        with self.assertRaisesRegex(ValueError, "advance actual fact clock"):
            prepare_tax_plan(state, cash(), day(3, 1))
        state = commit_tax(state, close(day(3, 1), 0), as_of=day(3, 1), next_execution_day=day(3, 4))
        self.assertEqual(state.pending_facts, ())
        self.assertEqual(state.seen_fact_ids, ("future",))
        with self.assertRaisesRegex(ValueError, "cutoff"):
            prepare_tax_plan(state, cash(), day(2, 2))

    def test_event_id_is_local_to_account_code_not_global(self):
        openings = tuple(OpeningPosition("acct", code, f"opening-{code}", (), True, True, "opening")
                         for code in ("AAA", "BBB"))
        state = TaxExecutionState.open(day(1, 30), openings)
        for code in ("AAA", "BBB"):
            event = DividendEvent("acct", code, "shared-event", day(2, 1), "1", None, "ca")
            state = advance_tax(state, event)
            self.assertEqual(advance_tax(state, event), state)
        self.assertEqual({(event.code, event.event_id) for event in state.ledger.dividends},
                         {("AAA", "shared-event"), ("BBB", "shared-event")})
        with self.assertRaisesRegex(ValueError, "conflict"):
            advance_tax(state, replace(event, source_id="changed-source"))
        for code in ("AAA", "BBB"):
            fill = FillFact("acct", code, "shared-fill", day(2, 1), "buy", 100, "real-fill")
            state = advance_tax(state, fill)
            self.assertEqual(advance_tax(state, fill), state)
        self.assertEqual({(fill.code, fill.fact_id) for fill in state.ledger.fills},
                         {("AAA", "shared-fill"), ("BBB", "shared-fill")})

    def test_same_local_id_is_valid_across_event_fill_and_receipt_collections(self):
        state = initial()
        event = DividendEvent("acct", "AAA", "shared-id", day(2, 1), "1", None, "ca")
        state = advance_tax(state, event)
        fill = FillFact("acct", "AAA", "shared-id", day(2, 1), "sell", 1, "real-fill")
        receipt = DividendReceipt("acct", "AAA", "shared-id", "shared-id", day(2, 1), "100", "paid-ca")
        state = advance_tax(state, fill)
        state = advance_tax(state, receipt)
        self.assertEqual(len(state.ledger.dividends), 1)
        self.assertEqual(len(state.ledger.fills), 1)
        self.assertEqual(len(state.ledger.receipts), 1)
        for fact in (fill, receipt):
            self.assertEqual(advance_tax(state, fact), state)
        with self.assertRaisesRegex(ValueError, "conflict"):
            advance_tax(state, replace(fill, shares=2))
        with self.assertRaisesRegex(ValueError, "knowledge conflict"):
            commit_tax(state, receipt, as_of=day(2, 1), known_on=day(2, 1),
                       availability_source="changed-clock-evidence")

    def test_real_phase_journal_partial_debits_and_account_tail(self):
        state = disposed(sell=100)
        group = state.groups[0]
        account = replace(cash(), positions={"AAA": 100}, locked={"AAA": 100},
                          cost={"AAA": 10}, last_marks={"AAA": 10})

        def operation(identifier, kind, amount):
            return CashOperation(execution.OWNER, identifier, kind, amount, "fixture", f'["{execution.PROFILE}","acct"]',
                                 execution.RESERVATION if kind != CashOperationKind.RECOGNIZE_LIABILITY else None,
                                 group.group_id if kind != CashOperationKind.RESERVE else None)

        for instruction in (operation("recognize", CashOperationKind.RECOGNIZE_LIABILITY, 20),
                            operation("reserve", CashOperationKind.RESERVE, 20),
                            operation("part", CashOperationKind.DEBIT, 5)):
            account, record = apply_cash_operation(account, instruction, owner=execution.OWNER,
                                                   trading_date=day(2, 5), phase="after_order")
            self.assertTrue(record.accepted)
        reconciled = execution.reconcile_tax_cash_journal(state, account, as_of=day(2, 5), reserve_upper_cents=1500)
        self.assertEqual(state.groups[0].status, "DETERMINED")
        self.assertNotEqual(reconciled.groups[0].status, "PAID")
        self.assertEqual(account.locked["AAA"], 100)
        self.assertEqual(sum(record.operation.amount for record in reconciled.cash_records
                             if record.accepted and record.operation.kind == CashOperationKind.DEBIT), 5)
        account, _ = apply_cash_operation(account, operation("rest", CashOperationKind.DEBIT, 15),
                                          owner=execution.OWNER, trading_date=day(2, 6), phase="before_open_orders")
        paid = execution.reconcile_tax_cash_journal(reconciled, account, as_of=day(2, 6), reserve_upper_cents=0)
        self.assertEqual(paid.groups[0].status, "PAID")
        self.assertEqual(execution.reconcile_tax_cash_journal(paid, account, as_of=day(2, 6), reserve_upper_cents=0), paid)
        self.assertEqual(prepare_tax_plan(paid, account, day(2, 6)).operations, ())
        self.assertEqual(account_nav(account, {}), 1080)

    def test_journal_unknown_upper_and_unknown_liability_are_explicit(self):
        state = disposed(sell=100)
        unknown = execution.reconcile_tax_cash_journal(state, cash(), as_of=day(2, 5), reserve_upper_cents=None)
        self.assertIsNone(unknown.required_reserve_cents)
        self.assertIsNone(unknown.shortfall_cents)
        self.assertIn("reserve_upper_unknown", unknown.cash_issues)
        instruction = CashOperation(execution.OWNER, "unknown", CashOperationKind.RECOGNIZE_LIABILITY,
                                    20, "fixture", f'["{execution.PROFILE}","acct"]', liability_id="not-a-known-group")
        account, _ = apply_cash_operation(cash(), instruction, owner=execution.OWNER,
                                          trading_date=day(2, 5), phase="before_open_orders")
        with self.assertRaisesRegex(ValueError, "unknown tax liability"):
            execution.reconcile_tax_cash_journal(state, account, as_of=day(2, 5), reserve_upper_cents=2000)

    def test_reconcile_failed_reserve_new_attempt_and_bound_account_source(self):
        state = entitled()
        source = f'["{execution.PROFILE}","acct"]'
        instruction = CashOperation(execution.OWNER, "failed-reserve", CashOperationKind.RESERVE,
                                    20, "fixture", source, execution.RESERVATION)
        account, failed = apply_cash_operation(cash(1), instruction, owner=execution.OWNER,
                                               trading_date=day(2, 5), phase="before_open_orders")
        self.assertFalse(failed.accepted)
        underfunded = execution.reconcile_tax_cash_journal(state, account, as_of=day(2, 5), reserve_upper_cents=2000)
        self.assertEqual(underfunded.shortfall_cents, 2000)
        funded = replace(account, cash=101, available_cash=101)
        retry = replace(instruction, operation_id="new-attempt")
        funded, accepted = apply_cash_operation(funded, retry, owner=execution.OWNER,
                                                trading_date=day(2, 5), phase="before_decision")
        self.assertTrue(accepted.accepted)
        reconciled = execution.reconcile_tax_cash_journal(underfunded, funded, as_of=day(2, 5), reserve_upper_cents=2000)
        self.assertEqual(reconciled.shortfall_cents, 0)
        self.assertEqual(len(reconciled.cash_records), 2)
        self.assertIn(failed, reconciled.cash_records)
        self.assertEqual(reconciled.pending_cash_operations, ())
        alien = replace(instruction, operation_id="another-account", source=f'["{execution.PROFILE}","other-account"]')
        alien_cash, _ = apply_cash_operation(cash(), alien, owner=execution.OWNER,
                                             trading_date=day(2, 5), phase="after_order")
        with self.assertRaisesRegex(ValueError, "identity/source"):
            execution.reconcile_tax_cash_journal(state, alien_cash, as_of=day(2, 5), reserve_upper_cents=2000)

    def test_reconcile_rejects_unknown_reservation_forged_balance_and_fractional_payment(self):
        state = disposed(sell=100)
        source = f'["{execution.PROFILE}","acct"]'
        alien = CashOperation(execution.OWNER, "alien-reserve", CashOperationKind.RESERVE, 1,
                              "fixture", source, "unknown-reservation")
        account, _ = apply_cash_operation(cash(), alien, owner=execution.OWNER,
                                          trading_date=day(2, 5), phase="before_decision")
        with self.assertRaisesRegex(ValueError, "unknown tax reservation"):
            execution.reconcile_tax_cash_journal(state, account, as_of=day(2, 5), reserve_upper_cents=2000)
        group = state.groups[0]
        recognize = CashOperation(execution.OWNER, "known", CashOperationKind.RECOGNIZE_LIABILITY,
                                  20, "fixture", source, liability_id=group.group_id)
        account, _ = apply_cash_operation(cash(), recognize, owner=execution.OWNER,
                                          trading_date=day(2, 5), phase="before_decision")
        forged = replace(account, cash_book=replace(account.cash_book,
                         liabilities={cash_key(execution.OWNER, group.group_id): 7}))
        with self.assertRaisesRegex(ValueError, "recognition journal conflicts"):
            execution.reconcile_tax_cash_journal(state, forged, as_of=day(2, 5), reserve_upper_cents=2000)
        fractional = CashOperation(execution.OWNER, "fraction", CashOperationKind.DEBIT, 0.001,
                                   "fixture", source, liability_id=group.group_id)
        account, record = apply_cash_operation(account, fractional, owner=execution.OWNER,
                                               trading_date=day(2, 5), phase="after_order")
        self.assertTrue(record.accepted)
        with self.assertRaisesRegex(ValueError, "integer cents"):
            execution.reconcile_tax_cash_journal(state, account, as_of=day(2, 5), reserve_upper_cents=2000)
