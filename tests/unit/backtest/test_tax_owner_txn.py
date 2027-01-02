"""Owner provenance and original publication points; deterministic in-memory fixtures."""
import unittest
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch

from backtest_core.contracts.account import AccountState
from backtest_core.contracts.account_actions import CashReceivable
from backtest_core.contracts.cash_policy import BuyPreview, CashPhase, CashPolicyContext
from backtest_core.contracts.enums import Side
from backtest_core.contracts.execution_feedback import ExecutionPhase, ExecutionUpdate
from backtest_core.contracts.order import OrderIntent
from backtest_core.ext.ashare_ca.tax_exec import tax_cash_policy as core_policy_module
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import (
    KnownTaxFact,
    TaxExecutionState,
    advance_tax,
    prepare_tax_plan,
)
from backtest_core.ext.ashare_ca.tax_ledger.contracts import (
    CalendarBinding,
    CAQuantityBinding,
    DayClose,
    DividendEvent,
    DividendReceipt,
    FillFact,
    OpeningPosition,
    PositionCoverage,
    TaxLot,
    canonical,
)
from backtest_core.ext.ashare_ca.tax_ledger.ledger import HoldingTaxLedger

from tests.unit.backtest.test_tax_cash_policy import FIRST, LAST, RECORD, Orders, empty_state, policy_for, run_full


def initial(binding=None):
    lot = TaxLot("acct", "AAA", "old", date(2024, 1, 2), 100, 100, "opening")
    return TaxExecutionState.open(date(2024, 1, 30), (
        OpeningPosition("acct", "AAA", "opening", (lot,), True, True, "opening"),), calendar_binding=binding)


def closing(on, shares):
    return DayClose(f"close-{on}", on, (PositionCoverage("acct", "AAA", shares, True, "eod", True),))


def owner_step(policy, fact, **kwargs):
    _, advance, publish = policy._begin_feedback()
    candidate = advance(policy.tax_state, fact, **kwargs)
    publish(candidate)
    return candidate


def account(shares=100, *, receivable=False):
    cash = AccountState(1000, 1000, {"AAA": shares} if shares else {}, {}, {"AAA": 10}, {"AAA": 10})
    return replace(cash, cash_receivables={"r": CashReceivable("div", "AAA", 100, LAST)}) if receivable else cash


def update(cash, on=FIRST):
    return ExecutionUpdate("event", 1, ExecutionPhase.SNAPSHOT, on,
                           None, None, None, None, None, cash, cash, 0, {})


def published(policy):
    return policy.tax_state, policy._work_ledger, policy._work_state


class OwnerProvenanceTests(unittest.TestCase):
    def test_public_and_owner_full_state_canonical_and_plan_each_commit_v1_v2(self):
        for binding in (None, CalendarBinding()):
            with self.subTest(binding=binding):
                public = initial(binding)
                policy = policy_for(public)
                facts = ((DividendEvent("acct", "AAA", "div", FIRST, "1", RECORD, "ca"), FIRST, None),
                         (closing(FIRST, 100), FIRST, RECORD),
                         (FillFact("acct", "AAA", "sell", RECORD, "sell", 40, "fill"), RECORD, None),
                         (closing(RECORD, 60), RECORD, LAST),
                         (DividendReceipt("acct", "AAA", "receipt", "div", LAST, "100", "receipt"), LAST, None),
                         (closing(LAST, 60), LAST, LAST + timedelta(days=1)))
                for fact, on, following in facts:
                    options = {"as_of": on, "next_execution_day": following} if isinstance(fact, DayClose) else {
                        "as_of": on, "known_on": on, "availability_source": "fixture-clock"}
                    public = advance_tax(public, fact, **options)
                    actual = owner_step(policy, fact, **options)
                    self.assertEqual(actual, public)
                    self.assertEqual(canonical(actual.ledger), canonical(public.ledger))
                    self.assertEqual(prepare_tax_plan(actual, account(60), on), prepare_tax_plan(public, account(60), on))
                duplicate = facts[-2][0]
                options = {"as_of": LAST, "known_on": LAST, "availability_source": "fixture-clock"}
                self.assertEqual(owner_step(policy, duplicate, **options), advance_tax(public, duplicate, **options))
                before = published(policy)
                for step in (lambda: advance_tax(public, replace(duplicate, actual_amount="99"), **options),  # noqa: B023 - invoked synchronously before the loop advances
                             lambda: owner_step(policy, replace(duplicate, actual_amount="99"), **options)):  # noqa: B023 - invoked synchronously before the loop advances
                    with self.assertRaises(ValueError) as caught:
                        step()
                    self.assertEqual(str(caught.exception), "fact ID payload/knowledge conflict")
                self.assertEqual(published(policy), before)

    def test_first_restore_then_owner_reuse_and_foreign_values_full_restore(self):
        policy = policy_for()
        original = HoldingTaxLedger.restore
        calls = []
        def counted(ledger, payload):
            calls.append(payload)
            return original(ledger, payload)
        def buy(target, identifier):
            return owner_step(target, FillFact("acct", "AAA", identifier, FIRST, "buy", 100, "fill"),
                              as_of=FIRST, known_on=FIRST, availability_source="fixture-clock")
        with patch.object(HoldingTaxLedger, "restore", counted):
            buy(policy, "one")
            self.assertEqual(len(calls), 1)
            old_ledger = policy._work_ledger
            buy(policy, "two")
            self.assertEqual(len(calls), 1)
            self.assertIsNot(policy._work_ledger, old_ledger)
            policy._state = replace(policy.tax_state)
            buy(policy, "three")
            self.assertEqual(len(calls), 2)
            policy._state = replace(policy.tax_state, ledger=replace(policy.tax_state.ledger))
            buy(policy, "four")
            self.assertEqual(len(calls), 3)
            foreign = policy_for(policy.tax_state)
            buy(foreign, "five")
            self.assertEqual(len(calls), 4)
            self.assertIsNot(foreign._work_ledger, policy._work_ledger)
            self.assertIs(foreign.tax_state.ledger, foreign._work_ledger.snapshot())

    def test_cross_account_and_hostile_foreign_ledger_cannot_use_owner(self):
        policy = policy_for(initial())
        owner_step(policy, FillFact("acct", "AAA", "first", FIRST, "buy", 100, "fill"),
                   as_of=FIRST, known_on=FIRST, availability_source="clock")
        owner = policy._work_ledger
        self.assertTrue(policy.tax_state.ledger.lots)
        corrupt = replace(policy.tax_state.ledger, lots=())
        policy._state = replace(policy.tax_state, ledger=corrupt)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            owner_step(policy, closing(FIRST, 200), as_of=FIRST, next_execution_day=RECORD)
        self.assertIs(policy._work_ledger, owner)
        policy._state = TaxExecutionState.open(date(2024, 1, 30), (
            OpeningPosition("other", "AAA", "other", (), True, True, "opening"),))
        with self.assertRaisesRegex(ValueError, "one declared securities account"):
            owner_step(policy, closing(FIRST, 0), as_of=FIRST, next_execution_day=RECORD)
        self.assertIs(policy._work_ledger, owner)

    def test_second_pending_failure_discards_unpublished_ledger_but_preserves_aux_order(self):
        policy = policy_for()
        first = FillFact("acct", "AAA", "one", FIRST, "buy", 100, "fill")
        conflict = replace(first, shares=200)
        policy._state = replace(policy.tax_state, pending_facts=(
            KnownTaxFact(first, FIRST, "clock"), KnownTaxFact(conflict, FIRST, "clock")))
        policy.on_update(update(account(0)))
        before = published(policy)
        cash = account(0, receivable=True)
        context = CashPolicyContext(cash, CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS, FIRST)
        with self.assertRaisesRegex(ValueError, "fact ID payload conflict"):
            policy.operations_for(context)
        self.assertEqual(published(policy), before)
        self.assertEqual(before[0].ledger.fills, ())
        self.assertTrue(policy._observer_active)
        self.assertIn("r", policy._receivables)
        self.assertIsNone(policy._pending_close)

        with self.assertRaisesRegex(ValueError, "fact ID payload conflict"):
            policy.operations_for(context)
        self.assertEqual(published(policy), before)

    def test_private_fork_preserves_v1_v2_calendar_and_does_not_mutate_parent(self):
        for binding in (None, CalendarBinding()):
            state = initial(binding)
            ledger = HoldingTaxLedger(state.ledger.as_of_date, calendar_binding=binding)
            if binding is None:
                ledger.restore(state.ledger)
            else:
                ledger.restore_v2(state.ledger, expected_calendar_binding=binding)
            before = ledger.snapshot()
            fork = ledger._fork()
            self.assertIs(fork.snapshot(), before)
            fork.add_dividend(DividendEvent("acct", "AAA", "div", FIRST, "1", None, "ca"))
            self.assertIs(ledger.snapshot(), before)
            self.assertNotEqual(canonical(fork.snapshot()), canonical(before))
            if binding is not None:
                foreign = CalendarBinding(source_references=("other-source",))
                with self.assertRaisesRegex(ValueError, "calendar binding"):
                    fork.restore_v2(before, expected_calendar_binding=foreign)
                with self.assertRaisesRegex(ValueError, "profile/calendar mismatch"):
                    replace(state, profile="foreign")


class PublicationTests(unittest.TestCase):
    def test_operations_quantity_failure_after_close_does_not_publish_or_set_pending_close(self):
        policy = policy_for(initial())
        cash = account(receivable=True)
        policy.on_update(update(cash))
        before = published(policy)
        context = CashPolicyContext(cash, CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS, FIRST)
        original = policy._quantity_feedback
        calls = []
        def fail_second(*args, **kwargs):
            candidate = original(*args, **kwargs)
            calls.append(candidate)
            if len(calls) == 2:
                raise RuntimeError("after-close-quantity")
            return candidate
        with patch.object(policy, "_quantity_feedback", fail_second):
            with self.assertRaisesRegex(RuntimeError, "after-close-quantity"):
                policy.operations_for(context)
        self.assertEqual(published(policy), before)
        self.assertIsNone(policy._pending_close)
        self.assertIn("r", policy._receivables)
        policy.operations_for(context)
        self.assertEqual(len(policy.tax_state.ledger.closes), 1)

    def test_operations_local_view_failure_keeps_pending_close_and_captured_receivable(self):
        policy = policy_for(initial())
        cash = account(receivable=True)
        policy.on_update(update(cash))
        before = published(policy)
        context = CashPolicyContext(cash, CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS, FIRST)
        with patch.object(policy, "_local_view", side_effect=RuntimeError("local-view")):
            with self.assertRaisesRegex(RuntimeError, "local-view"):
                policy.operations_for(context)
        self.assertEqual(published(policy), before)
        self.assertEqual(policy._pending_close, FIRST)
        self.assertIn("r", policy._receivables)
        policy.operations_for(context)
        self.assertEqual(len(policy.tax_state.ledger.closes), 1)
        self.assertIs(policy._work_state, policy.tax_state)
        self.assertIs(policy._work_ledger.snapshot(), policy.tax_state.ledger)

    def quantity_policy(self):
        state = advance_tax(initial(), closing(FIRST, 100), as_of=FIRST, next_execution_day=RECORD)
        policy = policy_for(state)
        binding = CAQuantityBinding("acct", "AAA", "capital", "TEST_ONLY capital source",
            "record", "create", "list", FIRST, RECORD, LAST, datetime(2024, 2, 1, tzinfo=UTC),
            "exempt_capitalization", "share_premium", "exempt_no_tax_basis", "inherit_parent",
            "reject_noninteger", "single_parent_only", "a" * 64, "b" * 64, True)
        policy.quantity_bindings = (binding,)
        cash = replace(account(receivable=True), processed_action_operations=frozenset({"record"}),
                       record_positions={"record": 100})
        return policy, cash

    def test_on_update_local_view_failure_preserves_already_published_quantity_then_continues(self):
        policy, cash = self.quantity_policy()
        policy._pending_close = FIRST
        before = policy.tax_state
        with patch.object(policy, "_local_view", side_effect=RuntimeError("after-quantity")):
            with self.assertRaisesRegex(RuntimeError, "after-quantity"):
                policy.on_update(update(cash))
        self.assertIsNot(policy.tax_state, before)
        self.assertEqual([fact.stage for fact in policy.tax_state.ledger.ca_facts], ["record"])
        self.assertIs(policy._work_state, policy.tax_state)
        self.assertIs(policy._work_ledger.snapshot(), policy.tax_state.ledger)
        self.assertEqual(policy._pending_close, FIRST)
        self.assertTrue(policy._observer_active)
        self.assertIn("r", policy._receivables)
        quantity = canonical(policy.tax_state.ledger)
        policy.on_update(update(cash))
        self.assertEqual(canonical(policy.tax_state.ledger), quantity)
        self.assertIs(policy._work_state, policy.tax_state)
        self.assertIsNone(policy._pending_close)

    def test_quantity_method_failure_discards_unpublished_draft_but_keeps_early_aux(self):
        policy, cash = self.quantity_policy()
        before = published(policy)
        original = HoldingTaxLedger.add_ca_fact
        def fail_after_add(ledger, fact):
            original(ledger, fact)
            raise RuntimeError("quantity-unpublished")
        with patch.object(HoldingTaxLedger, "add_ca_fact", fail_after_add):
            with self.assertRaisesRegex(RuntimeError, "quantity-unpublished"):
                policy.on_update(update(cash))
        self.assertEqual(published(policy), before)
        self.assertTrue(policy._observer_active)
        self.assertIn("r", policy._receivables)
        policy.on_update(update(cash))
        self.assertEqual(len(policy.tax_state.ledger.ca_facts), 1)
        self.assertIs(policy._work_state, policy.tax_state)

    def test_preflight_is_pure_including_existing_owner(self):
        policy = policy_for()
        owner_step(policy, FillFact("acct", "AAA", "buy", FIRST, "buy", 100, "fill"),
                   as_of=FIRST, known_on=FIRST, availability_source="clock")
        before = (published(policy), dict(policy._receivables), policy._pending_close, policy._observer_active)
        preview = BuyPreview(OrderIntent("AAA", Side.BUY, shares=100), RECORD,
            datetime(2024, 2, 5, 9, 30, tzinfo=UTC), "preview", 100, 10, 1000, 0, 0, 0, 1000, 0)
        for phase in (CashPhase.BEFORE_OPEN_ORDERS, CashPhase.BEFORE_DECISION, CashPhase.BEFORE_BUY_COMMIT):
            context = CashPolicyContext(account(), phase, RECORD,
                buy_preview=preview if phase == CashPhase.BEFORE_BUY_COMMIT else None)
            with patch.object(policy, "_begin_feedback", side_effect=AssertionError("preflight-created-owner")):
                policy.operations_for(context)
            self.assertEqual((published(policy), dict(policy._receivables), policy._pending_close, policy._observer_active), before)


@dataclass(frozen=True)
class StubResult:
    provenance: dict


class FinalValidationTests(unittest.TestCase):
    def test_wrapper_success_always_independently_restores_v1_v2_without_replacing_owner(self):
        for binding in (None, CalendarBinding()):
            state = TaxExecutionState.open(date(2024, 1, 30), empty_state().ledger.openings, calendar_binding=binding)
            policy = policy_for(state)
            calls = []
            name = "restore" if binding is None else "restore_v2"
            original = getattr(HoldingTaxLedger, name)
            def counted(ledger, payload, **kwargs):
                calls.append((ledger, payload, kwargs))  # noqa: B023 - patch calls synchronously within this loop iteration
                return original(ledger, payload, **kwargs)  # noqa: B023 - patch calls synchronously within this loop iteration
            with patch.object(core_policy_module, "run_account_backtest_from_orders", return_value=StubResult({})) as core:
                with patch.object(HoldingTaxLedger, name, counted):
                    result = run_full(policy, Orders({}), dates=(FIRST,))
            self.assertEqual(core.call_count, 1)
            self.assertEqual(len(calls), 1)
            self.assertIs(calls[0][1], state.ledger)
            self.assertIsNot(calls[0][0], policy._work_ledger)
            self.assertEqual(canonical(calls[0][0].snapshot()), canonical(state.ledger))
            self.assertIs(policy.tax_state, state)
            self.assertEqual(result.provenance["formal_actual"], "false")

    def test_final_validator_failure_prevents_success_result_after_core_return(self):
        policy = policy_for()
        before = published(policy)
        with patch.object(core_policy_module, "run_account_backtest_from_orders", return_value=StubResult({})) as core:
            with patch.object(HoldingTaxLedger, "restore", side_effect=ValueError("final-verifier")):
                with self.assertRaisesRegex(ValueError, "final-verifier"):
                    run_full(policy, Orders({}), dates=(FIRST,))
        self.assertEqual(core.call_count, 1)
        self.assertEqual(published(policy), before)
