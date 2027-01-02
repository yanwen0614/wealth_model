"""TEST_ONLY explicit aggregate bases; no asserted real bonus-share tax basis."""
import hashlib
import json
import unittest
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction

from backtest_core.contracts import Side
from backtest_core.contracts.account import AccountState
from backtest_core.contracts.cash import CashBook, CashOperationKind, cash_key
from backtest_core.contracts.cash_policy import CashPhase, CashPolicyContext
from backtest_core.contracts.order import OrderIntent
from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import descriptor_from_row
from backtest_core.ext.ashare_ca.ca_core.tax_delegation import build_tax_delegation_plan
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import (
    OWNER,
    RESERVATION,
    StatutoryTaxCashPolicy,
    plan_policy_cash,
)
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import TaxExecutionState, receipt_entitlement_issues
from backtest_core.ext.ashare_ca.tax_ledger import contracts as c
from backtest_core.ext.ashare_ca.tax_ledger.serialization import (
    checkpoint,
    checkpoint_v2,
    validated_snapshot,
    validated_snapshot_v2,
)

from tests.unit.backtest.test_tax_ca_delegation import DAYS, SH, fixture
from tests.unit.backtest.test_tax_ca_runner import Reader, Strategy, make_policy, phase_clock, run


def mixed(cash="0.02", base="0.08", bonus="0.05", capital="0.1", *, delayed=False, multi=False, calendar=None):
    snapshot, scope, facts, coverage = fixture(gross=cash)
    row = dict(snapshot.descriptors[0].raw_row)
    del row["_row_hash"]
    row.update({"每股送转": str(Decimal(bonus) + Decimal(capital)), "每股送股比例": bonus,
                "每股转增比例": capital, "红股上市日": 20240110 if delayed or multi else 20240108})
    if multi:
        row.update({"股权登记日": 20240108, "除权除息日": 20240109, "派息日": 20240110})
    row["_row_hash"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    item = descriptor_from_row(row, table="dividend", file_sha256="a" * 64)
    snapshot = replace(snapshot, descriptors=(item,))
    values = {"taxable_base_per_record_share": Decimal(base), "taxable_base_source": "TEST_ONLY aggregate disclosure",
              "taxable_base_rule": "disclosed_aggregate_per_record_share", "taxable_base_unit": "per_record_share",
              "tax_allocation_rule": "TEST_ONLY_proportional_at_create_v1", "tax_allocation_source": "TEST_ONLY:proportional_income_oracle_v1",
              "tax_allocation_stage": "create", "test_only": True}
    fact = replace(facts[0], event_id=item.event_id, row_sha256=row["_row_hash"], **values)
    prefix, e = f"{scope.period_id}:{item.event_id}", item.event
    q = c.CAQuantityBindingV2(scope.account_id, "AAA", item.event_id, "TEST_ONLY components",
        f"{prefix}:record:{e.record_date}", f"{prefix}:share-ex:{e.ex_date}", f"{prefix}:share-list:{e.listing_date}",
        e.record_date, e.ex_date, e.listing_date, datetime(2024, 1, 3, tzinfo=SH), "disclosed_aggregate",
        "UNKNOWN", "disclosed_aggregate_per_record_share", "inherit_parent", "reject_noninteger",
        "per_parent_integer", "a" * 64, row["_row_hash"], True,
        bonus_ratio=Decimal(bonus), capitalization_ratio=Decimal(capital), component_unit="per_record_share", **values)
    plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=(fact,), quantity_bindings=(q,), allow_test_only_mixed=True)
    state = TaxExecutionState.open(date(2024, 1, 3),
        (c.OpeningPosition("acct", "AAA", "empty", (), True, True, "TEST_ONLY"),), calendar_binding=calendar)
    policy = StatutoryTaxCashPolicy(state, account_id="acct", declarations=plan.binding.declarations,
        phase_clock=phase_clock, settlement_day=lambda trade: trade.execution_time.date(), settlement_source="TEST_ONLY",
        next_execution_day=lambda day: next(d for d in (*DAYS, date(2024, 1, 11)) if d > day),
        guard_records=plan.guard_records, source_coverage_id=coverage.source_id, ca_source_complete=True,
        quantity_source_complete=True, quantity_bindings=(q,))
    return snapshot, scope, (fact,), coverage, q, policy


def execute(parts, *, multi=False, sell=100):
    snapshot, scope, facts, coverage, q, policy = parts
    orders = {DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=200 if multi else 300),)}
    if multi:
        orders[DAYS[1]] = (OrderIntent("AAA", Side.BUY, shares=100),)
    if sell:
        orders[DAYS[2] if multi else DAYS[1]] = (OrderIntent("AAA", Side.SELL, shares=sell),)
    reader = Reader()
    result = run(snapshot, scope, facts, coverage, policy, Strategy(orders), observers=(reader,),
                 quantity_bindings=(q,), calendar_binding=getattr(policy.tax_state.ledger, "calendar_binding", None),
                 allow_test_only_mixed=True, capital=10000)
    return result, reader


class MixedDeliveryTests(unittest.TestCase):
    def test_unknown_capital_source_explicit_disclosed_base(self):
        parts = mixed(cash="0.149971", base="0.149971", bonus="0", capital="0.6")
        result, _ = execute(parts)
        ledger = parts[-1].tax_state.ledger
        self.assertEqual(parts[-2].capital_source, "UNKNOWN")
        self.assertEqual(result.final_account_state.positions["AAA"], 380)
        self.assertEqual(ledger.receipts[0].actual_amount, Decimal(str(300 * .149971)))
        self.assertEqual(parts[-1].tax_state.groups[0].payable_cents, 188)
        self.assertEqual(result.provenance["mixed_ca_allocation_scope"], "TEST_ONLY")

    def test_cash_only_C_tax_only_B_partial_sale_reserve(self):
        parts = mixed()
        result, _ = execute(parts)
        state, account = parts[-1].tax_state, result.final_account_state
        self.assertEqual(state.ledger.receipts[0].actual_amount, Decimal("6"))
        self.assertEqual(state.groups[0].payable_cents, 140)
        self.assertIsNone(state.groups[0].unrounded_tax)
        self.assertGreaterEqual(Fraction(str(account.cash_book.reserved)), Fraction("4.9"))
        self.assertLess(Fraction(str(account.cash_book.reserved)), Fraction("4.91"))
        self.assertEqual(account.positions["AAA"], 245)
        self.assertEqual(receipt_entitlement_issues(state.ledger), ())

    def test_multiple_parent_integer_children_age_and_fifo(self):
        parts = mixed(multi=True)
        result, _ = execute(parts, multi=True)
        ledger, q = parts[-1].tax_state.ledger, parts[-2]
        children = [lot for lot in ledger.lots if lot.source_id == q.digest]
        self.assertEqual(sorted((lot.acquired_settlement_date, lot.admitted_shares) for lot in children),
                         [(DAYS[1], 30), (DAYS[2], 15)])
        self.assertEqual(ledger.disposals[0].shares, 100)
        self.assertEqual(next(l for l in ledger.lots if l.lot_id == ledger.disposals[0].lot_id).acquired_settlement_date, DAYS[1])
        self.assertEqual(result.final_account_state.positions["AAA"], 245)
        combined = mixed(multi=True)
        combined_result, _ = execute(combined, multi=True, sell=300)
        self.assertEqual(combined_result.final_account_state.positions["AAA"], 45)
        self.assertEqual(len(combined[-1].tax_state.groups), 1)
        self.assertEqual(combined[-1].tax_state.groups[0].payable_cents, 418)

    def test_delayed_listing_preserves_captured_parent(self):
        parts = mixed(delayed=True)
        result, reader = execute(parts)
        q, ledger = parts[-2], parts[-1].tax_state.ledger
        self.assertTrue(any(q.create_id in u.post_state.unlisted_entitlements for u in reader.updates))
        self.assertEqual(next(f for f in ledger.ca_facts if f.stage == "list").settlement_date, DAYS[-1])
        self.assertEqual(result.final_account_state.positions["AAA"], 245)

    def test_v1_v2_calendar_roundtrip_and_all_stage_replay(self):
        for calendar in (None, c.CalendarBinding()):
            parts = mixed(calendar=calendar, delayed=True)
            execute(parts)
            ledger = parts[-1].tax_state.ledger
            encoded = checkpoint(ledger) if calendar is None else checkpoint_v2(ledger, expected_calendar_binding=calendar)
            restored = validated_snapshot(encoded) if calendar is None else validated_snapshot_v2(encoded, expected_calendar_binding=calendar)
            self.assertEqual(c.canonical(restored), c.canonical(ledger))
            self.assertIs(type(restored.dividends[0]), c.DividendEventV2)
            self.assertTrue(all(type(a) is c.DividendAllocationV2 for a in restored.allocations))
            self.assertEqual({f.stage for f in restored.ca_facts}, {"record", "create", "list"})

    def test_missing_wrong_source_base_or_unit_rejects_whole_event(self):
        parts = mixed()
        snapshot, scope, facts, _, q, _ = parts
        for changes in ({"taxable_base_per_record_share": None}, {"taxable_base_source": None},
                        {"taxable_base_unit": "per_new_share"}, {"taxable_base_rule": "UNKNOWN"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bad = replace(facts[0], **changes)
                build_tax_delegation_plan(snapshot, scope=scope, source_facts=(bad,), quantity_bindings=(q,), allow_test_only_mixed=True)
        guarded = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        self.assertFalse(guarded.binding.declarations)
        self.assertEqual(len(guarded.guard_records), 1)

    def test_component_fractional_rejected_without_floor(self):
        parts = mixed(bonus="0.001", capital="0.099", multi=True)
        with self.assertRaises(ValueError):
            execute(parts, multi=True)

    def test_preflight_pure_and_core_single_cash_and_share_application(self):
        parts = mixed()
        policy = parts[-1]
        before = c.canonical(policy.tax_state.ledger)
        account = AccountState(cash=10000, available_cash=10000, positions={}, locked={}, cost={}, last_marks={})
        policy.operations_for(CashPolicyContext(account, CashPhase.BEFORE_OPEN_ORDERS, DAYS[0]))
        self.assertEqual(c.canonical(policy.tax_state.ledger), before)
        for held, expected in ((6.000000000000001, None), (6.009999999999, None),
                               (5.999999999999999, CashOperationKind.RESERVE), (6.01, CashOperationKind.RELEASE)):
            local = AccountState(cash=10000, available_cash=10000-held, positions={"AAA": 300}, locked={}, cost={}, last_marks={},
                record_positions={parts[-2].record_id: 300}, processed_action_operations=(parts[-2].record_id,),
                cash_book=CashBook(reservations={cash_key(OWNER, RESERVATION): held}))
            context = CashPolicyContext(local, CashPhase.BEFORE_DECISION, DAYS[1])
            plan = plan_policy_cash(policy.tax_state, context, declarations=policy.declarations,
                known_asof=datetime(2024, 1, 5, 15, tzinfo=SH), quantity_bindings=(parts[-2],), source_coverage_complete=True)
            self.assertEqual(plan.reserve_upper_cents, 600)
            self.assertFalse(plan.failures)
            self.assertEqual(len(plan.operations), 0 if expected is None else 1)
            if expected is not None:
                self.assertEqual((plan.operations[0].kind, plan.operations[0].amount), (expected, .01))
            self.assertEqual(c.canonical(policy.tax_state.ledger), before)
        result, reader = execute(parts)
        self.assertEqual(len(policy.tax_state.ledger.receipts), 1)
        self.assertEqual(len([lot for lot in policy.tax_state.ledger.lots if lot.source_id == parts[-2].digest]), 1)
        transitions = [u for u in reader.updates if parts[-2].create_id not in u.pre_state.processed_action_operations
                       and parts[-2].create_id in u.post_state.processed_action_operations]
        self.assertEqual(len(transitions), 1)
        trades_cash = sum((-1 if t.side == Side.BUY else 1) * t.amount - t.commission - t.stamp_tax - t.transfer_fee for t in result.trades)
        self.assertAlmostEqual(result.final_account_state.cash, 10000 + trades_cash + 6 - 1.4)
        snapshot, scope, facts, coverage = fixture(gross="0.02")
        cash_policy = make_policy(snapshot, scope, facts, coverage)
        run(snapshot, scope, facts, coverage, cash_policy, Strategy({
            DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=300),),
            DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=100),),
        }), capital=10000)
        self.assertIs(type(cash_policy.tax_state.ledger.dividends[0]), c.DividendEvent)
        self.assertTrue(all(type(a) is c.DividendAllocation for a in cash_policy.tax_state.ledger.allocations))
        self.assertEqual(cash_policy.tax_state.groups[0].unrounded_tax, Decimal("0.4"))
        self.assertFalse(cash_policy.tax_state.ledger.ca_facts)

    def test_test_only_requires_explicit_opt_in_and_allocation_source(self):
        snapshot, scope, facts, _, q, _ = mixed()
        with self.assertRaises(ValueError):
            build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts, quantity_bindings=(q,))
        for changes in ({"tax_allocation_source": "UNKNOWN"}, {"tax_allocation_rule": "inherit_parent"},
                        {"tax_allocation_stage": "record"}, {"test_only": False}, {"component_unit": "per_new_share"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(q, **changes)

    def test_exact_income_oracle_conservation_stage_restore_and_zero_rate_release(self):
        from backtest_core.ext.ashare_ca.tax_ledger.ledger import HoldingTaxLedger
        for acquired in (date(2024, 1, 2), date(2020, 1, 2)):
            parts = mixed(base="0.12", bonus="0.5", capital="0", delayed=True)
            q, event = parts[-2], parts[-1].declarations[0].event
            ledger = HoldingTaxLedger(date(2024, 1, 3))
            parent = c.TaxLot("acct", "AAA", "a-parent", acquired, 100, 100, "TEST_ONLY parent")
            ledger.seed_opening(c.OpeningPosition("acct", "AAA", "opening", (parent,), True, True, "TEST_ONLY"))
            ledger.add_dividend(event)
            def close(on, shares, ledger=ledger):
                ledger.close_day(c.DayClose(str(on), on, (c.PositionCoverage("acct", "AAA", shares, True, "TEST_ONLY", True),)))
            def restore(ledger=ledger):
                before = c.canonical(ledger.snapshot())
                ledger.restore(checkpoint(ledger.snapshot()))
                self.assertEqual(c.canonical(ledger.snapshot()), before)
            close(q.record_date, 100)
            ledger.add_ca_fact(c.CAQuantityFact(q, "record", q.record_date, 100, (parent,)))
            restore()
            created = c.CAQuantityFact(q, "create", q.effect_date, 50, (parent,))
            ledger.add_ca_fact(created)
            ledger.add_ca_fact(created)
            restore()
            self.assertEqual(sorted(Fraction(a.income_numerator, a.income_denominator) for a in ledger.snapshot().allocations), [4, 8])
            close(q.effect_date, 100)
            ledger.add_ca_fact(c.CAQuantityFact(q, "list", q.listing_date, 50, (parent,)))
            close(q.listing_date, 150)
            restore()
            held, released = 150, Fraction(0)
            for on, sold, expected in ((date(2024, 1, 11), 40, Fraction("3.2")), (date(2024, 1, 12), 60, Fraction("4.8")),
                                      (date(2024, 1, 15), 20, Fraction("1.6")), (date(2024, 1, 16), 30, Fraction("2.4"))):
                ledger.add_fill(c.FillFact("acct", "AAA", str(on), on, "sell", sold, "TEST_ONLY"))
                held -= sold
                close(on, held)
                obligation = next(o for o in ledger.snapshot().obligations if o.disposal_date == on)
                self.assertEqual(Fraction(obligation.income_numerator, obligation.income_denominator), expected)
                released += expected
                outstanding = sum(Fraction(a.income_numerator, a.income_denominator) for a in ledger.snapshot().allocations)
                self.assertEqual(outstanding + released, 12)
                if acquired.year == 2020:
                    self.assertEqual(obligation.unrounded_tax, 0)
                restore()
            damaged = checkpoint(ledger.snapshot())
            damaged["allocations"][0]["record_parent_id"] = "wrong-parent"
            with self.assertRaises(ValueError):
                validated_snapshot(damaged)
            damaged = checkpoint(ledger.snapshot())
            damaged["allocations"][0]["released_income_numerator"] += 1
            with self.assertRaises(ValueError):
                validated_snapshot(damaged)
