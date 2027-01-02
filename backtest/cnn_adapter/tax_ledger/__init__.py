"""兼容 shim：显式重新导出 backtest_core.ext.ashare_ca.tax_ledger。"""

from backtest_core.ext.ashare_ca.tax_ledger import (
    FORMAL_ACTUAL,
    POLICY_RECORD_START,
    SCHEMA_VERSION,
    CoverageResult,
    DayClose,
    Disposal,
    DividendAllocation,
    DividendEvent,
    DividendReceipt,
    FillFact,
    HoldingTaxLedger,
    LedgerSnapshot,
    OpeningPosition,
    PositionCoverage,
    TaxLot,
    TaxObligation,
    checkpoint,
    classify_holding,
)

__all__ = [
    "FORMAL_ACTUAL", "POLICY_RECORD_START", "SCHEMA_VERSION", "CoverageResult", "DayClose",
    "Disposal", "DividendAllocation", "DividendEvent", "DividendReceipt", "FillFact",
    "HoldingTaxLedger", "LedgerSnapshot", "OpeningPosition", "PositionCoverage", "TaxLot",
    "TaxObligation", "checkpoint", "classify_holding",
]
