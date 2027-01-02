"""Synthetic source plan and per-event tax delegation checks."""
import hashlib
import json
import math
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType
from zoneinfo import ZoneInfo

from backtest_core.contracts.account import AccountState
from backtest_core.contracts.account_actions import CashPayment, CashReceivable, CreateCashReceivable
from backtest_core.ext.ashare_ca.ca_core.context import CorporateActionContext
from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import CorporateActionSnapshot, descriptor_from_row
from backtest_core.ext.ashare_ca.ca_core.tax_binding import BindingScope, CashSourceFact
from backtest_core.ext.ashare_ca.ca_core.tax_delegation import (
    CashTaxDelegation,
    SourceCoverage,
    build_tax_delegation_plan,
)
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import (
    TaxExecutionState,
    advance_tax,
    receipt_amount_matches_entitlement,
    receipt_entitlement_issues,
)
from backtest_core.ext.ashare_ca.tax_ledger.contracts import (
    DayClose,
    DividendReceipt,
    FillFact,
    OpeningPosition,
    PositionCoverage,
    TaxLot,
)

SH = ZoneInfo("Asia/Shanghai")
DAYS = (date(2024, 1, 4), date(2024, 1, 5), date(2024, 1, 8), date(2024, 1, 9), date(2024, 1, 10))


def fixture(*, gross: str | None = "1", implemented=True, code="AAA", row_id=7, share="0", table="dividend", announced=20240102):
    row = {"id": row_id, "证券代码": code, "公告日期": announced, "方案进度": "fixture",
           "股权登记日": 20240105, "除权除息日": 20240108, "派息日": 20240109,
           "红股上市日": None, "每股派息税前": gross, "每股送转": share,
           "每股送股比例": "0", "每股转增比例": "0"}
    row["_row_hash"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    descriptor = descriptor_from_row(row, table=table, file_sha256="a" * 64)
    snapshot = CorporateActionSnapshot((descriptor,), MappingProxyType({"fixture": "a" * 64}), "b" * 64, MappingProxyType({}))
    scope = BindingScope("acct", "window", DAYS[0], DAYS[-1], "fixture-source-window")
    fact = CashSourceFact(scope, descriptor.event_id, code, table, "a" * 64, row["_row_hash"],
                          None if gross is None else Decimal(gross), "original", implemented, "implementation",
                          datetime.strptime(str(announced), "%Y%m%d").replace(tzinfo=SH) + timedelta(days=1), "announcement")
    coverage = SourceCoverage(scope, "source-coverage", True, True)
    return snapshot, scope, (fact,), coverage


class TaxBinary64ConsistencyTests(unittest.TestCase):
    def history(self, sold=100):
        from tests.unit.backtest.test_tax_ca_runner import make_policy
        snapshot, scope, facts, coverage = fixture(gross="0.07")
        state = TaxExecutionState.open(date(2024, 1, 3), (OpeningPosition("acct", "AAA", "opening", (
            TaxLot("acct", "AAA", "lot1", date(2024, 1, 2), 100, 100, "lot-source"),
            TaxLot("acct", "AAA", "lot2", date(2024, 1, 2), 200, 200, "lot-source")), True, True, "opening-source"),))
        declaration = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts).binding.declarations[0]
        for fact, day in ((declaration.event, DAYS[1]),
                          (DayClose("record", DAYS[1], (PositionCoverage("acct", "AAA", 300, True, "close-source", True),)), DAYS[1]),
                          (FillFact("acct", "AAA", "sold", DAYS[2], "sell", sold, "fill-source"), DAYS[2]),
                          (DayClose("sold", DAYS[2], (PositionCoverage("acct", "AAA", 300-sold, True, "close-source", True),)), DAYS[2])):
            state = advance_tax(state, fact, as_of=day, known_on=day, availability_source="fixture-clock", next_execution_day=DAYS[3])
        return state, make_policy(snapshot, scope, facts, coverage, state=state), declaration

    def test_predicate_accepts_exact_and_only_the_prescribed_float_not_a_neighbourhood(self):
        mechanical = 300.0 * 0.07
        for amount in (Decimal("21"), Decimal(str(mechanical)), Decimal(str(math.nextafter(mechanical, -math.inf)))):
            self.assertTrue(receipt_amount_matches_entitlement(amount, Decimal("0.07"), 300))
        for amount in (math.nextafter(mechanical, math.inf), math.nextafter(21.0, -math.inf), 20, 22):
            self.assertFalse(receipt_amount_matches_entitlement(Decimal(str(amount)), Decimal("0.07"), 300))
        self.assertTrue(receipt_amount_matches_entitlement(Decimal("100"), Decimal("0.50"), 200))
        self.assertFalse(receipt_amount_matches_entitlement(Decimal("99"), Decimal("0.50"), 200))

    def test_high_precision_collision_only_disables_mechanical_branch(self):
        source = Decimal("0.070000000000000001")
        self.assertEqual(float(source), 0.07)
        self.assertFalse(receipt_amount_matches_entitlement(Decimal(str(300.0*float(source))), source, 300))
        self.assertTrue(receipt_amount_matches_entitlement(Decimal("21.000000000000000300"), source, 300))
        for amount, gross, shares in ((Decimal("NaN"), Decimal("0.07"), 300),
                                      (Decimal("21"), Decimal("Infinity"), 300),
                                      (Decimal("21"), Decimal("0.07"), -300),
                                      (Decimal("21"), Decimal("0.07"), True)):
            self.assertFalse(receipt_amount_matches_entitlement(amount, gross, shares))
        shares = 2**53+1
        self.assertFalse(receipt_amount_matches_entitlement(Decimal(str(float(shares)*0.07)), Decimal("0.07"), shares))
        snapshot, scope, facts, _ = fixture(gross="0.07")
        with self.assertRaises(ValueError):
            build_tax_delegation_plan(snapshot, scope=scope, source_facts=(replace(facts[0], original_gross=source),))

    def test_missing_or_conflicting_history_never_grants_mechanical_credit(self):
        state, _, declaration = self.history()
        receipt = DividendReceipt("acct", "AAA", "actual", declaration.event.event_id, DAYS[3], str(300.0*0.07), "source")
        ledger = replace(state.ledger, receipts=(receipt,))
        self.assertEqual(receipt_entitlement_issues(ledger), ())
        event, allocation, close = ledger.dividends[0], ledger.allocations[0], ledger.closes[0]
        cases = [replace(ledger, receipts=(replace(receipt, actual_amount=Decimal(str(math.nextafter(300.0*0.07, math.inf)))),)),
                 replace(ledger, receipts=(replace(receipt, actual_amount=Decimal("14")),)),
                 replace(ledger, receipts=(replace(receipt, source_id=None),)),
                 replace(ledger, receipts=(replace(receipt, account_id="OTHER"),)),
                 replace(ledger, receipts=(replace(receipt, code="OTHER"),)),
                 replace(ledger, receipts=(replace(receipt, event_id="OTHER"),)),
                 replace(ledger, dividends=(replace(event, source_id=None),)),
                 replace(ledger, allocations=ledger.allocations[1:]),
                 replace(ledger, allocations=(replace(allocation, source_id="core-payment:unproved"), *ledger.allocations[1:])),
                 replace(ledger, allocations=(replace(allocation, gross_per_share="0.08"), *ledger.allocations[1:])),
                 replace(ledger, closes=(replace(close, coverage=(replace(close.coverage[0], quantity_facts_complete=None),)), *ledger.closes[1:]))]
        for index, candidate in enumerate(cases):
            with self.subTest(index=index): self.assertTrue(receipt_entitlement_issues(candidate))

    def test_actual_receipt_rejects_net_gross_pending_quantity_and_identity_tampering(self):
        from backtest_core.contracts.cash_policy import CashPhase, CashPolicyContext

        from tests.unit.backtest.test_tax_ca_observers import update
        changes = ({}, {"amount": math.nextafter(300.0*0.07, math.inf), "gross_amount": math.nextafter(300.0*0.07, math.inf)},
                   {"amount": 20.000000000000004, "withheld_amount": 1}, {"gross_amount": math.nextafter(300.0*0.07, math.inf)},
                   {"instrument_id": "OTHER"}, {"event_id": "OTHER"}, {"pending": math.nextafter(300.0*0.07, math.inf)},
                   {"quantity": 299}, {"rcv_id": "wrong-id"}, {"payment_id": "wrong-payment"})
        for fields in changes:
            with self.subTest(fields=fields):
                state, policy, declaration = self.history()
                fields = dict(fields)
                amount, quantity = fields.pop("pending", 300.0*0.07), fields.pop("quantity", 300)
                key = fields.pop("rcv_id", declaration.receivable_operation_id)
                payment = fields.pop("payment_id", declaration.payment_operation_id)
                assert isinstance(key, str) and isinstance(payment, str)
                assert isinstance(quantity, (int, float)) and isinstance(amount, (int, float))
                actual = replace(CashReceivable(declaration.cash_event_id, "AAA", 300.0*0.07, DAYS[3]), **fields)
                pre = AccountState(10000, 10000, {}, {}, {}, {}, cash_receivables={key: actual},
                                   record_positions={declaration.record_operation_id: quantity},
                                   processed_action_operations=(declaration.record_operation_id, key))
                policy.on_update(replace(update(pre), trading_date=DAYS[3]))
                post = replace(pre, cash_receivables={}, pending_cash={payment: amount},
                               processed_action_operations=(*pre.processed_action_operations, payment))
                context = CashPolicyContext(post, CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS, DAYS[3], phase_event_id="actual")
                if fields or key != declaration.receivable_operation_id or quantity != 300 or amount != 300.0*0.07:
                    with self.assertRaises(ValueError): policy._actual_receipts(state, context)
                else:
                    observed = policy._actual_receipts(state, context)
                    if payment != declaration.payment_operation_id:
                        self.assertFalse(observed.ledger.receipts)
                    else:
                        self.assertEqual(observed.ledger.receipts[0].actual_amount, Decimal("21.000000000000004"))

    def test_multiple_lots_reconcile_registered_total_after_partial_or_full_sale(self):
        from backtest_core.ext.ashare_ca.tax_ledger.serialization import checkpoint, validated_snapshot
        for sold in (100, 300):
            with self.subTest(sold=sold):
                state, _, declaration = self.history(sold)
                receipt = DividendReceipt("acct", "AAA", "observed", declaration.event.event_id, DAYS[3],
                                          str(300.0*0.07), "caller-evidence-not-authentication")
                state = advance_tax(state, receipt, as_of=DAYS[3], known_on=DAYS[3], availability_source="fixture-clock")
                ledger = state.ledger
                self.assertEqual(receipt_entitlement_issues(ledger), ())
                self.assertEqual(sum(item.registered_shares for item in ledger.allocations), 300)
                self.assertEqual(sum(item.remaining_shares for item in ledger.allocations), 300-sold)
                encoded = checkpoint(ledger)
                restored = validated_snapshot(json.loads(json.dumps(encoded)))
                self.assertEqual(checkpoint(restored), encoded)
                self.assertEqual(restored.receipts[0].actual_amount, Decimal("21.000000000000004"))
                with self.assertRaises(ValueError):
                    advance_tax(state, replace(receipt, actual_amount=Decimal("21")), as_of=DAYS[3],
                                known_on=DAYS[3], availability_source="fixture-clock")


class TaxSameDayGuardTests(unittest.TestCase):
    def context(self, transform=lambda operations: operations, *, receivables=None, processed=()):
        from tests.unit.backtest.test_tax_ca_observers import update
        from tests.unit.backtest.test_tax_ca_runner import ObserverClock, make_policy, same_day_fixture
        snapshot, scope, facts, coverage = same_day_fixture()
        plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        plan = replace(plan, operations=tuple(transform(plan.operations)))
        delegate = CashTaxDelegation(plan, observer_cutoff=ObserverClock(), clock_source="synthetic-guard-clock")
        delegate.attach_policy(make_policy(snapshot, scope, facts, coverage))
        context = CorporateActionContext(plan.snapshot, period_id=scope.period_id, reset_anchor=scope.window_start,
                                         window_end=scope.window_end, empty_reset=True, cash_tax_delegate=delegate)
        record = delegate.record_operation(snapshot.descriptors[0])
        assert record is not None
        state = AccountState(10000, 10000, {"AAA": 400}, {}, {"AAA": 10}, {"AAA": 10},
                             record_positions={record.operation_id: 400},
                             processed_action_operations=(record.operation_id, *processed), cash_receivables=receivables or {})
        context.on_update(replace(update(state), trading_date=DAYS[2]))
        return context, plan

    def test_only_preceding_correctly_linked_same_day_stage_satisfies_guard(self):
        invalid = ({"operation_id": "wrong-id"}, {"instrument_id": "OTHER"},
                   {"record_operation_id": "wrong-record"}, {"cash_per_share": 0.49},
                   {"withheld_cash_per_share": 0.01}, {"pay_date": DAYS[3]},
                   {"effective_date": DAYS[3], "pay_date": DAYS[3]})
        transforms = [lambda ops: tuple(op for op in ops if not isinstance(op, CreateCashReceivable)),
                      lambda ops: (ops[0], ops[2], ops[1])]
        transforms.extend(lambda ops, fields=fields: tuple(replace(op, **fields) if isinstance(op, CreateCashReceivable) else op for op in ops)
                          for fields in invalid)
        for index, transform in enumerate(transforms):
            with self.subTest(index=index):
                context, _ = self.context(transform)
                with self.assertRaisesRegex(ValueError, "missing_cash_ex"):
                    context.account_actions_for_day(DAYS[2])

    def test_actual_valid_receivable_and_processed_payment_remain_supported(self):
        _, plan = self.context()
        declaration = plan.binding.declarations[0]
        identifier = declaration.receivable_operation_id
        assert identifier is not None
        actual = CashReceivable(declaration.cash_event_id, "AAA", 200, DAYS[2])
        without_stage = lambda ops: tuple(op for op in ops if not isinstance(op, CreateCashReceivable))
        context, _ = self.context(without_stage, receivables={identifier: actual}, processed=(identifier,))
        self.assertIsInstance(context.account_actions_for_day(DAYS[2])[0], CashPayment)
        paid = declaration.payment_operation_id
        assert paid is not None
        context, _ = self.context(without_stage, processed=(paid,))
        self.assertEqual(context.account_actions_for_day(DAYS[2])[0].operation_id, paid)

    def test_actual_missing_wrong_id_or_wrong_economics_do_not_satisfy_guard(self):
        _, plan = self.context()
        declaration = plan.binding.declarations[0]
        identifier = declaration.receivable_operation_id
        assert identifier is not None
        actual = CashReceivable(declaration.cash_event_id, "AAA", 200, DAYS[2])
        cases = (("wrong-id", actual, (identifier,)), (identifier, actual, ()),
                 (identifier, replace(actual, instrument_id="OTHER"), (identifier,)),
                 (identifier, replace(actual, event_id="other-event"), (identifier,)),
                 (identifier, replace(actual, amount=199, gross_amount=199), (identifier,)),
                 (identifier, replace(actual, amount=199, withheld_amount=1), (identifier,)),
                 (identifier, replace(actual, pay_date=DAYS[3]), (identifier,)))
        for key, entry, processed in cases:
            with self.subTest(key=key, entry=entry, processed=processed):
                context, _ = self.context(lambda ops: tuple(op for op in ops if not isinstance(op, CreateCashReceivable)),
                                          receivables={key: entry}, processed=processed)
                with self.assertRaisesRegex(ValueError, "missing_cash_ex"):
                    context.account_actions_for_day(DAYS[2])

    def test_other_event_preceding_stage_cannot_supply_the_payment(self):
        context, plan = self.context()
        payment = next(op for op in plan.operations if isinstance(op, CashPayment))
        stage = next(op for op in plan.operations if isinstance(op, CreateCashReceivable))
        delegate = context.cash_tax_delegate
        self.assertFalse(delegate._payment_has_receivable(context, plan.snapshot.descriptors[0], payment,
                                                         (replace(stage, event_id="other-event"),), 400))


class TaxDelegationTests(unittest.TestCase):
    def test_default_context_still_rejects_positive_tax_unknown(self):
        from backtest_core.contracts.account import AccountState
        from backtest_core.ext.ashare_ca.ca_core.context import CorporateActionContext

        from tests.unit.backtest.test_tax_ca_observers import update
        snapshot, scope, _, _ = fixture()
        context = CorporateActionContext(snapshot, period_id=scope.period_id, reset_anchor=DAYS[0], empty_reset=True)
        record = context.guard_record_operation(snapshot.descriptors[0])
        assert record is not None
        state = AccountState(100, 100, {"AAA": 100}, {}, {"AAA": 1}, {"AAA": 1},
                             record_positions={record.operation_id: 100}, processed_action_operations=(record.operation_id,))
        with self.assertRaisesRegex(ValueError, "tax_unknown"):
            context.on_update(update(state))

    def test_delegate_requires_actual_provider_record_and_attached_unchanged_policy(self):
        from backtest_core.contracts.account import AccountState
        from backtest_core.ext.ashare_ca.ca_core.tax_delegation import CashTaxDelegation

        from tests.unit.backtest.test_tax_ca_observers import update
        from tests.unit.backtest.test_tax_ca_runner import ObserverClock, make_policy
        snapshot, scope, facts, coverage = fixture()
        plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        delegate = CashTaxDelegation(plan, observer_cutoff=ObserverClock(), clock_source="synthetic")
        item = snapshot.descriptors[0]
        record = delegate.record_operation(item)
        assert record is not None
        state = AccountState(100, 100, {"AAA": 100}, {}, {"AAA": 1}, {"AAA": 1})
        event = update(state)
        delegate.observe_update(event)
        self.assertEqual(delegate.decision(item, state, event).status, "UNRESOLVED")
        policy = make_policy(snapshot, scope, facts, coverage)
        delegate.attach_policy(policy)
        for identifier, expected in (("other-record", "UNRESOLVED"), (record.operation_id, "DELEGATED_FULL_CASH")):
            actual = replace(state, record_positions={identifier: 100}, processed_action_operations=(identifier,))
            event = update(actual, sequence=2)
            delegate.observe_update(event)
            self.assertEqual(delegate.decision(item, actual, event).status, expected)
        self.assertEqual(delegate.decision(replace(item, file_sha256="c" * 64), actual, event).status, "UNRESOLVED")
        policy.declarations = ()
        self.assertEqual(delegate.decision(item, actual, event).status, "UNRESOLVED")
        with self.assertRaisesRegex(ValueError, "single-use"):
            delegate.attach_policy(policy)

    def test_plan_detaches_input_row_and_rejects_bad_source_identity(self):
        snapshot, scope, facts, _ = fixture()
        row = dict(snapshot.descriptors[0].raw_row)
        snapshot = replace(snapshot, descriptors=(replace(snapshot.descriptors[0], raw_row=row),))
        plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        row["每股派息税前"] = "2"
        self.assertEqual(plan.snapshot.descriptors[0].raw_row["每股派息税前"], "1")
        with self.assertRaises(ValueError):
            build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)

    def test_plan_uses_public_exact_operations_and_retains_unknown(self):
        snapshot, scope, facts, _ = fixture()
        plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        self.assertEqual(len(plan.binding.declarations), 1)
        expected = tuple(op for day in DAYS for op in snapshot.provider.account_operations_for_day(day, period_id=scope.period_id))
        self.assertEqual(plan.operations, expected)
        self.assertEqual(plan.guard_records, ())
        snapshot, scope, facts, _ = fixture(gross=None)
        unresolved = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        self.assertEqual(unresolved.binding.covered_event_ids, ())
        self.assertEqual(len(unresolved.guard_records), 1)
        assert unresolved.guard_records[0].record is not None
        self.assertEqual(unresolved.guard_records[0].record.event_id, snapshot.descriptors[0].event_id)
