"""兼容 shim：显式重新导出 backtest_core.ext.ashare_ca.ca_core.context。"""

from backtest_core.ext.ashare_ca.ca_core.context import (
    AccountState,
    ActionDescriptor,
    Any,
    CashPayment,
    CorporateActionContext,
    CorporateActionOperation,
    CorporateActionSnapshot,
    CreateCashReceivable,
    CreateShareEntitlement,
    ExecutionUpdate,
    Fraction,
    ListShareEntitlement,
    Protocol,
    RecordPosition,
    TaxPolicy,
    UpdateDelegate,
    annotations,
    date,
)

__all__ = [
    "AccountState", "ActionDescriptor", "Any", "CashPayment", "CorporateActionContext",
    "CorporateActionOperation", "CorporateActionSnapshot", "CreateCashReceivable",
    "CreateShareEntitlement", "ExecutionUpdate", "Fraction", "ListShareEntitlement", "Protocol",
    "RecordPosition", "TaxPolicy", "UpdateDelegate", "annotations", "date",
]
