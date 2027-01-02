"""兼容 shim：显式重新导出 backtest_core.ext.ashare_ca.ca_core.corporate_actions。"""

from backtest_core.ext.ashare_ca.ca_core.corporate_actions import (
    ActionKind,
    CashPayment,
    CorporateActionEvent,
    CorporateActionLedger,
    CorporateActionProjection,
    CorporateActionProvider,
    CreateCashReceivable,
    CreateShareEntitlement,
    ListShareEntitlement,
    Literal,
    Mapping,
    MappingProxyType,
    RecordPosition,
    Sequence,
    TaxPolicy,
    ZoneInfo,
    annotations,
    asdict,
    dataclass,
    date,
    datetime,
    hashlib,
    isfinite,
    json,
)

__all__ = [
    "ActionKind", "CashPayment", "CorporateActionEvent", "CorporateActionLedger",
    "CorporateActionProjection", "CorporateActionProvider", "CreateCashReceivable",
    "CreateShareEntitlement", "ListShareEntitlement", "Literal", "Mapping", "MappingProxyType",
    "RecordPosition", "Sequence", "TaxPolicy", "ZoneInfo", "annotations", "asdict", "dataclass",
    "date", "datetime", "hashlib", "isfinite", "json",
]
