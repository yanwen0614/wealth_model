"""按策略时钟裁剪的 raw 输入；趋势截止 T−1，定价只接受 fresh T。"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from math import isfinite
from types import MappingProxyType

from backtest.cnn_adapter.common import SHANGHAI_TZ


def positive(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(value) and value > 0


@dataclass(frozen=True)
class DailyInput:
    price: float | None
    weak: bool | None
    ca_dates: tuple[date, ...]
    audit: Mapping


class DynamicInputs:
    def __init__(self, calendar: Sequence[date], *, ca_lookup: Callable,
                 fee_estimator: Callable, fee_identity: Mapping, source_identity: Mapping):
        days = tuple(calendar)
        if not days or any(type(day) is not date for day in days) or days != tuple(sorted(set(days))):
            raise ValueError("a complete strictly increasing market calendar is required")
        if not callable(ca_lookup) or not callable(fee_estimator) or not fee_identity or not source_identity:
            raise ValueError("explicit as-of CA, fee model and source identities are required")
        self.calendar = days
        self.index = {day: index for index, day in enumerate(days)}
        self.ca_lookup = ca_lookup
        self.fee_estimator = fee_estimator
        self.fee_identity = MappingProxyType(dict(fee_identity))
        self.source_identity = MappingProxyType(dict(source_identity))

    def effective_ca(self, day):
        result = {}
        for code, effective in self.ca_lookup(day):
            if type(effective) is not date or effective > day or not isinstance(code, str) or not code:
                raise ValueError("CA lookup violated its as-of boundary")
            result.setdefault(code, set()).add(effective)
        return {code: tuple(sorted(dates)) for code, dates in result.items()}

    def at(self, day, signal_time, codes, market, positions):
        self.validate_clock(day, signal_time)
        index = self.index[day]
        required = self.calendar[max(0, index - 20):index]
        start = required[0] if required else day
        requested = tuple(sorted(set(codes)))
        bars = market.get_bars(requested, start, day)
        if set(bars) != set(requested):
            raise ValueError("market view omitted requested keys")
        ca = self.effective_ca(day)
        return self._facts(day, requested, required, start, bars, ca, positions)

    @staticmethod
    def validate_clock(day, signal_time):
        if not isinstance(signal_time, datetime) or signal_time.tzinfo is None:
            raise ValueError("a timezone-aware close signal is required")
        local = signal_time.astimezone(SHANGHAI_TZ)
        if local.date() != day or local.time() < time(15):
            raise ValueError("fresh T close cannot be used before T close")

    @staticmethod
    def _facts(day, requested, required, start, bars, ca, positions):
        result = {}
        for code in requested:
            rows = {}
            for bar in bars[code]:
                if bar.instrument_id != code or not start <= bar.trading_date <= day:
                    raise ValueError("raw source violated code/date cutoff")
                if bar.trading_date in rows:
                    raise ValueError("duplicate raw trading date")
                rows[bar.trading_date] = bar
            valid = lambda bar: (bar is not None and bar.is_trading and bar.market_state_known and positive(bar.close))
            quote = rows.get(day)
            price = float(quote.close) if quote is not None and valid(quote) else None
            if price is not None and code in positions and positions[code].price != price:
                raise ValueError(f"fresh T raw/view mark mismatch: {code} {day}")
            crossed = any(start <= event <= day for event in ca.get(code, ()))
            closes = [float(rows[d].close) for d in required if valid(rows.get(d))]
            weak = (closes[-1] < sum(closes) / 20 if len(required) == len(closes) == 20 and not crossed else None)
            audit = {"decision_day": day.isoformat(), "requested_start": start.isoformat(),
                     "requested_end": day.isoformat(), "trend_end": required[-1].isoformat() if required else None,
                     "required_trend_dates": [d.isoformat() for d in required], "trend_valid": weak is not None,
                     "observed_trend_dates": [d.isoformat() for d in required if valid(rows.get(d))],
                     "fresh_quote_day": day.isoformat() if price is not None else None,
                     "fresh_raw_close": price, "view_mark": positions[code].price if code in positions else None,
                     "ca_crossed": crossed, "effective_ca_dates": [d.isoformat() for d in ca.get(code, ())]}
            result[code] = DailyInput(price, weak, ca.get(code, ()), MappingProxyType(audit))
        return result

    def reference_cost(self, day, code, shares, price):
        if type(shares) is not int or shares < 0 or not positive(price):
            raise ValueError("invalid reference quantity/price")
        if not shares:
            return 0.0
        fee = self.fee_estimator(day, code, shares, price)
        if isinstance(fee, bool) or not isinstance(fee, (int, float)) or not isfinite(fee) or fee < 0:
            raise ValueError("fee estimate must be finite and nonnegative")
        total = shares * price + fee
        if not isfinite(total):
            raise ValueError("nonfinite reference commitment")
        return total

    def affordable(self, day, code, price, budget, *, maximum=None, lot=100):
        if not positive(price) or isinstance(budget, bool) or not isfinite(budget) or budget < 0:
            raise ValueError("invalid reference budget")
        high = int(budget / price) // lot
        if maximum is not None:
            high = min(high, maximum // lot)
        low = 0
        while low < high:
            middle = (low + high + 1) // 2
            if self.reference_cost(day, code, middle * lot, price) <= budget:
                low = middle
            else:
                high = middle - 1
        return low * lot
