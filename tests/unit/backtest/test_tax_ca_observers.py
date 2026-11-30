"""Public update fanout identity, exceptions and full occupancy union oracles."""
import unittest
from datetime import date

from backtest_core.contracts.account import AccountState
from backtest_core.contracts.account_actions import CashReceivable, ShareEntitlement
from backtest_core.contracts.enums import Side
from backtest_core.contracts.execution_feedback import ActiveOrderSnapshot, ExecutionPhase, ExecutionUpdate

from backtest.cnn_adapter.execution_ledger import CompositeObserver
from backtest.cnn_adapter.tax_ca_runner import ExposureAudit, assemble_tax_observers


def update(state=None, *, active=None, sequence=1):
    state = state or AccountState(100, 100, {}, {}, {}, {})
    return ExecutionUpdate(f"event-{sequence}", sequence, ExecutionPhase.SNAPSHOT, date(2024, 1, 5),
                           None, None, None, None, None, state, state, 0, active or {})


class Collector:
    def __init__(self, name, events, error=None):
        self.name, self.events, self.error = name, events, error
        self.delegate: object | None = None
    def on_update(self, event):
        self.events.append((self.name, event))
        if self.error is not None:
            raise self.error


class TaxCAObserverTests(unittest.TestCase):
    def test_transparent_three_receivers_keep_same_update_and_order(self):
        events = []
        policy, reader, context = (Collector(name, events) for name in ("policy", "reader", "context"))
        audit = ExposureAudit()
        fanout = assemble_tax_observers(policy, audit, (reader,), context)
        first, second = update(), update(sequence=2)
        fanout.on_update(first); fanout.on_update(second)
        self.assertEqual([name for name, _ in events], ["policy", "reader", "context"] * 2)
        self.assertTrue(all(event is first for _, event in events[:3]))
        self.assertTrue(all(event is second for _, event in events[3:]))
        self.assertEqual(len(audit.records), 2)

    def test_exception_propagates_without_context_or_duplicate_registration(self):
        events, error = [], RuntimeError("observer-sentinel")
        policy, reader, context = Collector("policy", events), Collector("reader", events, error), Collector("context", events)
        with self.assertRaises(RuntimeError) as raised:
            assemble_tax_observers(policy, ExposureAudit(), (reader,), context).on_update(update())
        self.assertIs(raised.exception, error)
        self.assertEqual([name for name, _ in events], ["policy", "reader"])
        for extras in ((policy,), (CompositeObserver((reader,)),)):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                assemble_tax_observers(policy, ExposureAudit(), extras, context)
        context.delegate = reader
        with self.assertRaisesRegex(ValueError, "subdelegation"):
            assemble_tax_observers(policy, ExposureAudit(), (), context)

    def test_cash_is_not_a_slot_and_entitlement_active_buy_union_is_checked(self):
        positions = {f"S{i}": 100 for i in range(9)}
        state = AccountState(100, 100, positions, {"S0": 100}, {code: 1 for code in positions},
                             {code: 1 for code in positions},
                             cash_receivables={"cash": CashReceivable("cash-event", "CASH_ONLY", 100, date(2024, 1, 8))},
                             unlisted_entitlements={"unlisted": ShareEntitlement("share", "UNLISTED", 1, date(2024, 1, 8))})
        audit = ExposureAudit()
        audit.on_update(update(state))
        self.assertEqual(len(audit.records[0].codes), 10)
        self.assertNotIn("CASH_ONLY", audit.records[0].codes)
        active = {"buy": ActiveOrderSnapshot("buy", None, "NEW", Side.BUY, None),
                  "sell": ActiveOrderSnapshot("sell", None, "S0", Side.SELL, 100)}
        with self.assertRaisesRegex(ValueError, "exceeds 10"):
            ExposureAudit().on_update(update(state, active=active))

    def test_same_code_position_lock_and_buy_deduplicate_and_updates_are_not_hidden(self):
        state = AccountState(100, 100, {"S": 100}, {"S": 100}, {"S": 1}, {"S": 1})
        event = update(state, active={"buy": ActiveOrderSnapshot("buy", None, "S", Side.BUY, 100)})
        audit = ExposureAudit()
        audit.on_update(event)
        self.assertEqual(audit.records[0].codes, ("S",))
        with self.assertRaisesRegex(ValueError, "duplicate authoritative"):
            audit.on_update(event)
