"""兼容 shim：显式重新导出 backtest_core.ext.ashare_ca.tax_ledger.calendar。"""

from backtest_core.ext.ashare_ca.tax_ledger.calendar import (
    POLICY_RECORD_START,
    CalendarBinding,
    Decimal,
    classify_holding,
    classify_holding_for,
    date,
    day,
    monthrange,
    optional_day,
)

__all__ = [
    "CalendarBinding", "Decimal", "POLICY_RECORD_START", "classify_holding", "classify_holding_for",
    "date", "day", "monthrange", "optional_day",
]
