"""TEST_ONLY synthetic core feedback; no source data, training or actual tax certification."""
import hashlib
import json
import unittest
from dataclasses import replace
from datetime import datetime

from backtest_core.contracts import Side
from backtest_core.contracts.account import AccountState
from backtest_core.contracts.cash_policy import CashPhase, CashPolicyContext
from backtest_core.contracts.order import OrderIntent
from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import descriptor_from_row
from backtest_core.ext.ashare_ca.ca_core.tax_delegation import build_tax_delegation_plan
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import StatutoryTaxCashPolicy
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import TaxExecutionState
from backtest_core.ext.ashare_ca.tax_ledger.contracts import (
    CalendarBinding,
    CAQuantityBinding,
    OpeningPosition,
    canonical,
    stable_id,
)
from backtest_core.ext.ashare_ca.tax_ledger.ledger import HoldingTaxLedger
from backtest_core.ext.ashare_ca.tax_ledger.serialization import (
    checkpoint,
    checkpoint_v2,
    validated_snapshot,
    validated_snapshot_v2,
)

from tests.unit.backtest.test_tax_ca_delegation import DAYS, SH, fixture
from tests.unit.backtest.test_tax_ca_runner import Reader, Strategy, phase_clock, run


def setup(listing, calendar):
    snapshot, scope, _, coverage = fixture(gross="0", share="0.1")
    row = dict(snapshot.descriptors[0].raw_row)
    del row["_row_hash"]
    row["红股上市日"], row["每股转增比例"] = int(listing.strftime("%Y%m%d")), "0.1"
    row["_row_hash"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    item = descriptor_from_row(row, table="dividend", file_sha256="a" * 64)
    snapshot = replace(snapshot, descriptors=(item,))
    prefix = f"{scope.period_id}:{item.event_id}"
    q = CAQuantityBinding(scope.account_id, "AAA", item.event_id, "TEST_ONLY explicit premium-capital source",
        f"{prefix}:record:{DAYS[1]}", f"{prefix}:share-ex:{DAYS[2]}", f"{prefix}:share-list:{listing}",
        DAYS[1], DAYS[2], listing, datetime(2024, 1, 3, tzinfo=SH), "exempt_capitalization", "share_premium",
        "exempt_no_tax_basis", "inherit_parent", "reject_noninteger", "single_parent_only", "a" * 64, row["_row_hash"], True)
    plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=(), quantity_bindings=(q,))
    state = TaxExecutionState.open(DAYS[0].replace(day=3),
        (OpeningPosition(scope.account_id, "AAA", "empty", (), True, True, "TEST_ONLY"),), calendar_binding=calendar)
    policy = StatutoryTaxCashPolicy(state, account_id=scope.account_id, declarations=plan.binding.declarations,
        phase_clock=phase_clock, settlement_day=lambda trade: trade.execution_time.date(), settlement_source="TEST_ONLY",
        next_execution_day=lambda day: next(d for d in (*DAYS, DAYS[-1].replace(day=11)) if d > day),
        guard_records=plan.guard_records, source_coverage_id=coverage.source_id, ca_source_complete=True,
        quantity_source_complete=True, quantity_bindings=(q,))
    return snapshot, scope, coverage, q, policy


class CALotBridgeTests(unittest.TestCase):
    def test_parameterized_authoritative_feedback(self):
        for calendar in (None, CalendarBinding()):
            for listing in (DAYS[2], DAYS[3]):
                with self.subTest(calendar=calendar, listing=listing):
                    snapshot, scope, coverage, q, policy = setup(listing, calendar)
                    before = canonical(policy.tax_state.ledger)
                    original = policy.tax_state
                    account = AccountState(cash=4000, available_cash=4000, positions={}, locked={}, cost={}, last_marks={})
                    policy.operations_for(CashPolicyContext(account, CashPhase.BEFORE_OPEN_ORDERS, DAYS[0]))
                    self.assertIs(policy.tax_state, original)
                    self.assertNotIn("ca_facts", checkpoint(original.ledger) if calendar is None else checkpoint_v2(original.ledger, expected_calendar_binding=calendar))
                    reader = Reader()
                    result = run(snapshot, scope, (), coverage, policy, Strategy({
                        DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=300),),
                        DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=100),),
                    }), observers=(reader,), quantity_bindings=(q,), calendar_binding=calendar)
                    ledger = policy.tax_state.ledger
                    self.assertNotEqual(before, canonical(ledger))
                    self.assertEqual({f.stage for f in ledger.ca_facts}, {"record", "create", "list"})
                    self.assertEqual(sorted(f.shares for f in ledger.ca_facts), [30, 30, 300])
                    child = next(l for l in ledger.lots if l.source_id == q.digest)
                    parent = next(l for l in ledger.lots if l.source_id != q.digest)
                    self.assertEqual((parent.remaining_shares, child.remaining_shares), (200, 30))
                    self.assertEqual(child.acquired_settlement_date, DAYS[1])
                    self.assertEqual(child.lot_id, stable_id("ca_lot", q.digest, parent.lot_id))
                    self.assertEqual(result.final_account_state.positions["AAA"], 230)
                    self.assertTrue(all(c.tax_detail_complete for c in ledger.coverage))
                    self.assertEqual(result.provenance["formal_actual"], "false")
                    self.assertTrue(any(q.create_id in u.post_state.unlisted_entitlements for u in reader.updates))
                    self.assertTrue(any(q.list_id in u.post_state.processed_action_operations and not u.post_state.unlisted_entitlements for u in reader.updates))
                    rebuilt = HoldingTaxLedger(ledger.as_of_date, calendar_binding=calendar)
                    if calendar is None:
                        encoded = checkpoint(ledger)
                        restored = validated_snapshot(encoded)
                        rebuilt.restore(encoded)
                    else:
                        encoded = checkpoint_v2(ledger, expected_calendar_binding=calendar)
                        restored = validated_snapshot_v2(encoded, expected_calendar_binding=calendar)
                        rebuilt.restore_v2(encoded, expected_calendar_binding=calendar)
                    self.assertEqual(canonical(restored), canonical(ledger))
                    for fact in ledger.ca_facts:
                        rebuilt.add_ca_fact(fact)
                    self.assertEqual(canonical(rebuilt.snapshot()), canonical(ledger))
                    with self.assertRaises(ValueError):
                        rebuilt.add_ca_fact(replace(ledger.ca_facts[0], shares=ledger.ca_facts[0].shares + 1))
                    for name in ("tax_class", "capital_source", "tax_basis_rule", "age_rule", "fractional_rule", "allocation_rule"):
                        with self.subTest(unknown=name), self.assertRaises(ValueError):
                            replace(q, **{name: "UNKNOWN"})
                    with self.assertRaises(ValueError):
                        replace(ledger.ca_facts[0], shares=0.5)
                    with self.assertRaises(ValueError):
                        replace(q, implementation_confirmed=None)
                    bad = replace(ledger, lots=tuple(replace(l, remaining_shares=29) if l == child else l for l in ledger.lots))
                    with self.assertRaises(ValueError):
                        if calendar is None:
                            validated_snapshot(bad)
                        else:
                            validated_snapshot_v2(bad, expected_calendar_binding=calendar)
