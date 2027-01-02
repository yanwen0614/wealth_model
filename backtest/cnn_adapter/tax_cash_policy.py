"""Compatibility shim re-exporting ``backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy``."""

from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.ext.ashare_ca.tax_exec import tax_cash_policy as _core
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import (
    OWNER,
    RESERVATION,
    DividendDeclaration,
    GuardRecordMapping,
    PolicyCashPlan,
    StatutoryTaxCashPolicy,
    TaxExecutionState,
    advance_tax,
    calendar_binding_for,
    ceil_cents,
    known_guard_actions,
    plan_policy_cash,
    quantity_actions,
    receipt_amount_matches_entitlement,
    receipt_entitlement_issues,
    reconcile_tax_cash_journal,
    tax_cash_source,
)

__all__ = [
    "OWNER",
    "RESERVATION",
    "DividendDeclaration",
    "GuardRecordMapping",
    "PolicyCashPlan",
    "StatutoryTaxCashPolicy",
    "TaxExecutionState",
    "advance_tax",
    "calendar_binding_for",
    "ceil_cents",
    "known_guard_actions",
    "plan_policy_cash",
    "quantity_actions",
    "receipt_amount_matches_entitlement",
    "receipt_entitlement_issues",
    "reconcile_tax_cash_journal",
    "run_tax_account_backtest",
    "tax_cash_source",
]

_ORIGINAL_RUN_ACCOUNT_BACKTEST = run_account_backtest_from_orders


def run_tax_account_backtest(
    *, policy, execution_config, portfolio_config, observer_fanout=None, **kwargs,
):
    """Delegate while honouring local patches of ``run_account_backtest_from_orders``."""
    current = run_account_backtest_from_orders
    if current is _ORIGINAL_RUN_ACCOUNT_BACKTEST:
        return _core.run_tax_account_backtest(
            policy=policy, execution_config=execution_config, portfolio_config=portfolio_config,
            observer_fanout=observer_fanout, **kwargs,
        )
    previous = _core.run_account_backtest_from_orders
    _core.run_account_backtest_from_orders = current
    try:
        return _core.run_tax_account_backtest(
            policy=policy, execution_config=execution_config, portfolio_config=portfolio_config,
            observer_fanout=observer_fanout, **kwargs,
        )
    finally:
        _core.run_account_backtest_from_orders = previous
