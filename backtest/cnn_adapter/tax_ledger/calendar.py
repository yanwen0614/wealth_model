"""Conservative default dates and explicit candidate corresponding-day interpretation."""

from calendar import monthrange
from datetime import date
from decimal import Decimal

from .contracts import CalendarBinding, day, optional_day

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


def classify_holding_for(binding: CalendarBinding, record_date: date, acquired: date | None,
                         disposed: date) -> tuple[Decimal | None, tuple[str, ...]]:
    """Research corresponding-day interpretation; no holiday roll or official oracle claim."""
    if type(binding) is not CalendarBinding:
        raise ValueError("explicit CalendarBinding required")
    binding.__post_init__()
    day(record_date, "record_date")
    day(disposed, "disposed")
    optional_day(acquired, "acquired")
    if record_date < POLICY_RECORD_START:
        return None, ("policy_record_date_unsupported",)
    if acquired is None:
        return None, ("acquisition_date_unknown",)
    if disposed < acquired or record_date < acquired or disposed < record_date:
        return None, ("inconsistent_holding_dates",)
    if acquired.year == 9999:
        return None, ("special_calendar_unconfirmed",)
    month_year = acquired.year + (acquired.month == 12)
    month_number = acquired.month % 12 + 1
    month = date(month_year, month_number, min(acquired.day, monthrange(month_year, month_number)[1]))
    year = date(acquired.year + 1, acquired.month,
                min(acquired.day, monthrange(acquired.year + 1, acquired.month)[1]))
    return Decimal("0.2" if disposed <= month else "0.1" if disposed <= year else "0"), ()
