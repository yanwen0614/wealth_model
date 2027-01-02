"""兼容 shim：显式重新导出 backtest_core.ext.ashare_ca.ca_core.tax_binding。"""

from backtest_core.ext.ashare_ca.ca_core.tax_binding import (
    ActionDescriptor,
    ActionStream,
    BindingScope,
    BoundCashEvent,
    CashPayment,
    CashSourceFact,
    CorporateActionOperation,
    CorporateActionProvider,
    CreateCashReceivable,
    Decimal,
    DividendDeclaration,
    DividendEvent,
    DividendEventV2,
    RecordPosition,
    Sequence,
    TaxBindingResult,
    ZoneInfo,
    _descriptor,  # noqa: F401
    bind_tax_declarations,
    dataclass,
    date,
    datetime,
    descriptor_from_row,
    json,
    mixed_basis,
    replace,
    text,
    time,
    timedelta,
    validate_mixed_basis,
)

__all__ = [
    "ActionDescriptor", "ActionStream", "BindingScope", "BoundCashEvent", "CashPayment",
    "CashSourceFact", "CorporateActionOperation", "CorporateActionProvider",
    "CreateCashReceivable", "Decimal", "DividendDeclaration", "DividendEvent", "DividendEventV2",
    "RecordPosition", "Sequence", "TaxBindingResult", "ZoneInfo", "bind_tax_declarations",
    "dataclass", "date", "datetime", "descriptor_from_row", "json", "mixed_basis", "replace",
    "text", "time", "timedelta", "validate_mixed_basis",
]
