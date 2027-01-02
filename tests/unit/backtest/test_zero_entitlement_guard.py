"""TEST_ONLY zero entitlement guards; synthetic callbacks do not certify economics."""
import unittest
from datetime import datetime
from types import SimpleNamespace

from backtest_core.contracts import Side
from backtest_core.contracts.account import AccountState
from backtest_core.contracts.account_actions import CashReceivable, ShareEntitlement
from backtest_core.contracts.cash_policy import CashPhase, CashPolicyContext
from backtest_core.contracts.execution_feedback import ExecutionPhase, ExecutionUpdate
from backtest_core.contracts.order import OrderIntent
from backtest_core.ext.ashare_ca.ca_core.context import CorporateActionContext
from backtest_core.ext.ashare_ca.ca_core.tax_delegation import CashTaxDelegation, build_tax_delegation_plan
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import known_guard_actions
from backtest_core.ext.ashare_ca.tax_ledger.contracts import canonical

from tests.unit.backtest.test_tax_ca_delegation import DAYS, SH, fixture
from tests.unit.backtest.test_tax_ca_runner import Reader, Strategy, make_policy, run


def setup():
    snapshot, scope, facts, coverage = fixture(gross="0.02", share="0.1")
    plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
    policy = make_policy(snapshot, scope, facts, coverage)
    return snapshot, scope, facts, coverage, plan, policy


def account(guard, *, recorded=None, held=0, entitlement=False, receivable=False, processed=True):
    return AccountState(cash=4000, available_cash=4000, positions={"AAA": held} if held else {},
        locked={"AAA": held} if held else {}, cost={}, last_marks={},
        processed_action_operations=(guard.record.operation_id,) if processed else (),
        record_positions={} if recorded is None else {guard.record.operation_id: recorded},
        unlisted_entitlements={"prior-share": ShareEntitlement(guard.event_id, "AAA", 10, DAYS[-1])} if entitlement else {},
        cash_receivables={"prior-cash": CashReceivable(guard.event_id, "AAA", 2, DAYS[-1])} if receivable else {})


def update(state, day=DAYS[1]):
    return ExecutionUpdate(event_id="TEST_ONLY-update", sequence_no=1, phase=ExecutionPhase.SNAPSHOT,
        trading_date=day, episode_id=None, order_id=None, attempt_id=None, fill_id=None, trade=None,
        pre_state=state, post_state=state, cash_delta=0)


class ZeroEntitlementGuardTests(unittest.TestCase):
    def test_processed_zero_requires_no_existing_rights(self):
        guard = setup()[4].guard_records[0]
        self.assertTrue(guard.zero_proven(account(guard, recorded=0)))
        self.assertFalse(guard.zero_proven(account(guard, recorded=0, entitlement=True)))
        self.assertFalse(guard.zero_proven(account(guard, recorded=0, receivable=True)))

    def test_missing_unprocessed_invalid_and_locked_are_not_zero(self):
        guard = setup()[4].guard_records[0]
        for state in (account(guard), account(guard, recorded=0, processed=False), account(guard, recorded=100, held=100)):
            self.assertFalse(guard.zero_proven(state))
        for raw in (False, "0", float("nan"), float("inf"), -1):
            bad = SimpleNamespace(processed_action_operations=(guard.record.operation_id,),
                record_positions={guard.record.operation_id: raw}, unlisted_entitlements={}, cash_receivables={})
            self.assertFalse(guard.zero_proven(bad))

    def test_pending_record_does_not_reserve_or_mutate_preflight(self):
        *_, plan, policy = setup()
        guard = plan.guard_records[0]
        state = account(guard, processed=False)
        before = canonical(policy.tax_state.ledger)
        context = CashPolicyContext(state, CashPhase.BEFORE_OPEN_ORDERS, DAYS[1])
        self.assertEqual(policy.operations_for(context), ())
        self.assertEqual(canonical(policy.tax_state.ledger), before)
        self.assertEqual(known_guard_actions(state, (guard,), DAYS[0]), (set(), set()))

    def test_missing_due_record_hard_stops_before_decision_and_end_of_day(self):
        *_, plan, policy = setup()
        state = account(plan.guard_records[0], processed=False)
        for phase in (CashPhase.BEFORE_DECISION, CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS):
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                policy.operations_for(CashPolicyContext(state, phase, DAYS[1]))

    def test_observer_pending_then_unknown_without_current_position(self):
        snapshot, _, _, _, plan, _ = setup()
        delegate = CashTaxDelegation(plan, observer_cutoff=lambda u: datetime.combine(u.trading_date, datetime.min.time(), SH), clock_source="TEST_ONLY")
        state = account(plan.guard_records[0], processed=False)
        early = update(state)
        delegate.observe_update(early)
        self.assertFalse(delegate.unresolved_position_exposure(snapshot.descriptors[0], early))
        delegate.observer_cutoff = lambda u: datetime.combine(u.trading_date, datetime.min.time(), SH).replace(hour=16)
        same_day_close = update(state)
        delegate.observe_update(same_day_close)
        self.assertTrue(delegate.unresolved_position_exposure(snapshot.descriptors[0], same_day_close))
        late = update(state, DAYS[2])
        delegate.observe_update(late)
        self.assertTrue(delegate.unresolved_position_exposure(snapshot.descriptors[0], late))

    def test_zero_record_with_unlisted_remains_unresolved_in_observer(self):
        snapshot, _, _, _, plan, _ = setup()
        delegate = CashTaxDelegation(plan, observer_cutoff=lambda u: datetime(2024, 1, 5, 16, tzinfo=SH), clock_source="TEST_ONLY")
        actual = update(account(plan.guard_records[0], recorded=0, entitlement=True))
        delegate.observe_update(actual)
        self.assertTrue(delegate.unresolved_position_exposure(snapshot.descriptors[0], actual))

    def test_positive_record_is_not_erased_by_later_sale(self):
        snapshot, _, _, _, plan, _ = setup()
        delegate = CashTaxDelegation(plan, observer_cutoff=lambda u: datetime(2024, 1, 5, 16, tzinfo=SH), clock_source="TEST_ONLY")
        actual = update(account(plan.guard_records[0], recorded=100))
        delegate.observe_update(actual)
        self.assertTrue(delegate.unresolved_position_exposure(snapshot.descriptors[0], actual))

    def test_unknown_zero_event_allows_post_record_buy_without_ca_entries(self):
        snapshot, scope, facts, coverage, plan, policy = setup()
        reader = Reader()
        result = run(snapshot, scope, facts, coverage, policy,
            Strategy({DAYS[1]: (OrderIntent("AAA", Side.BUY, shares=100),)}), observers=(reader,))
        final = result.final_account_state
        self.assertEqual(final.positions["AAA"], 100)
        self.assertEqual(final.cash, 4000 - sum(t.amount + t.commission + t.stamp_tax + t.transfer_fee for t in result.trades))
        self.assertEqual(final.processed_action_operations, (plan.guard_records[0].record.operation_id,))
        self.assertFalse(final.cash_receivables or final.unlisted_entitlements or final.cash_book.ledger)
        self.assertFalse(policy.tax_state.ledger.dividends or policy.tax_state.ledger.receipts or policy.tax_state.groups)
        self.assertEqual(result.provenance["formal_actual"], "false")
        self.assertTrue(any(u.post_state.record_positions.get(plan.guard_records[0].record.operation_id) == 0 for u in reader.updates))

    def test_unknown_positive_core_record_stops(self):
        snapshot, scope, facts, coverage, _, policy = setup()
        with self.assertRaises(ValueError):
            run(snapshot, scope, facts, coverage, policy, Strategy({DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=100),)}))

    def test_authorized_zero_cash_stage_checks_existing_rights(self):
        from tests.unit.backtest.test_tax_ca_runner import ObserverClock
        snapshot, scope, facts, coverage = fixture(gross="0.02")
        plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        policy = make_policy(snapshot, scope, facts, coverage)
        delegate = CashTaxDelegation(plan, observer_cutoff=ObserverClock(), clock_source="TEST_ONLY")
        delegate.attach_policy(policy)
        context = CorporateActionContext(plan.snapshot, period_id=scope.period_id, reset_anchor=scope.window_start,
            empty_reset=True, strict_tax=True, window_end=scope.window_end, cash_tax_delegate=delegate)
        record = delegate.record_operation(snapshot.descriptors[0])
        fake_guard = SimpleNamespace(record=record, event_id=record.event_id)
        context.post_state = account(fake_guard, recorded=0, entitlement=True)
        with self.assertRaises(ValueError):
            delegate.operations_for_day(context, DAYS[2])
