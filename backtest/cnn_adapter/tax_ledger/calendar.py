"""Confirmed 101 policy and deliberately narrow ordinary calendar support."""

from datetime import date
from decimal import Decimal

from .contracts import day, optional_day

POLICY_RECORD_START = date(2015, 9, 9)


def classify_holding(record_date: date, acquired: date | None, disposed: date) -> tuple[Decimal | None, tuple[str, ...]]:
    day(record_date, "record_date")
    day(disposed, "disposed")
    optional_day(acquired, "acquired")
    if record_date < POLICY_RECORD_START:
        return None, ("policy_record_date_unsupported",)
    if acquired is None:
        return None, ("acquisition_date_unknown",)
    if disposed < acquired or record_date < acquired or disposed < record_date:
        return None, ("inconsistent_holding_dates",)
    if acquired.day > 28 or disposed.day > 28 or acquired.year == 9999:
        return None, ("special_calendar_unconfirmed",)
    month = date(acquired.year + (acquired.month == 12), acquired.month % 12 + 1, acquired.day)
    year = date(acquired.year + 1, acquired.month, acquired.day)
    rate = "0.2" if disposed <= month else "0.1" if disposed <= year else "0"
    return Decimal(rate), ()
