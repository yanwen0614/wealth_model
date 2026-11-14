"""事件目标与已发意图；账户资产始终由 core 拥有。"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from math import isfinite


def feedback_fingerprint(update):
    def plain(value):
        if is_dataclass(value):
            return {item.name: plain(getattr(value, item.name)) for item in fields(value)}
        if isinstance(value, Mapping):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (date, datetime)):
            return value.isoformat()
        if isinstance(value, Enum):
            return plain(value.value)
        if isinstance(value, (set, frozenset)):
            return sorted(plain(item) for item in value)
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if hasattr(value, '__dict__'):
            return plain(vars(value))
        return value

    return hashlib.sha256(json.dumps(plain(update), sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class DynamicPolicy:
    confirmation_days: int = 3
    policy_version: str = field(default="dynamic_position_v1", init=False)
    entry_rank: int = field(default=10, init=False)
    exit_rank: int = field(default=600, init=False)
    entry_weight: float = field(default=0.05, init=False)
    confirmed_weight: float = field(default=0.10, init=False)
    profit_threshold: float = field(default=0.10, init=False)
    trend_days: int = field(default=20, init=False)
    weak_days: int = field(default=2, init=False)
    lot_size: int = field(default=100, init=False)
    max_holdings: int = field(default=10, init=False)

    def __post_init__(self):
        if type(self.confirmation_days) is not int or self.confirmation_days not in (2, 3, 4):
            raise ValueError("confirmation_days must be primary 3 or its fixed neighbours 2/4")

    def identity(self):
        return {**asdict(self), "portfolio_top_n": 10, "fresh_mark": "raw_T_equals_view_v1",
                "ca": "invalidate_nonzero_no_add_v1", "retry": "terminal_new_id_v1",
                "terminal": "single_book_zero_target_v1", "half": "sell_floor_half_lot_v1",
                "confirmation": "first_positive_fill_close_v1", "budget": "fees_in_reference_v1"}


@dataclass
class TargetCycle:
    code: str
    cycle_id: str
    started: date
    stage: str = "PROBE"
    target: int | None = 0
    version: int = 0
    first_fill: date | None = None
    upgraded: bool = False
    trimmed: bool = False
    ca_blocked: bool = False
    confirmation_count: int = 0
    weak_count: int = 0
    last_index: int | None = None
    basis: dict = field(default_factory=dict)

    def set_target(self, stage, quantity, reason, **basis):
        self.stage, self.target = stage, quantity
        self.version += 1
        self.basis = {"reason": reason, **basis}

    def counts(self, day, index, eligible, weak):
        adjacent = self.last_index == index - 1
        self.confirmation_count = ((self.confirmation_count if adjacent else 0) + 1
            if self.first_fill is not None and day >= self.first_fill and eligible else 0)
        self.weak_count = (self.weak_count if adjacent else 0) + 1 if weak is True else 0
        self.last_index = index

    def invalidate_ca(self):
        self.ca_blocked = True
        if self.target != 0:
            self.target = None
            self.version += 1
            self.basis = {"reason": "ca_nonzero_target_invalidated"}


@dataclass
class PendingIntent:
    code: str
    side: str
    shares: int
    commitment: float
    target_version: int
    order_id: str
    terminal: bool = False
    filled: int = 0
    fills: set[str] = field(default_factory=set)
    submitted: bool = False
    terminal_status: str | None = None
    fill_cash_deltas: list[float] = field(default_factory=list)


class DynamicTargetBook:
    def __init__(self):
        self.cycles: dict[str, TargetCycle] = {}
        self.intents: dict[str, PendingIntent] = {}
        self._serial = 0
        self._events: dict[str, tuple[int, str]] = {}
        self._sequence = 0

    def start(self, code, day):
        if code in self.cycles:
            raise ValueError("cycle already exists")
        self._serial += 1
        cycle = TargetCycle(code, f"dynamic:{day}:{code}:{self._serial}", day)
        self.cycles[code] = cycle
        return cycle

    def pending(self, code):
        return tuple(item for item in self.intents.values() if item.code == code and not item.terminal)

    @property
    def commitments(self):
        return sum(item.commitment for item in self.intents.values() if not item.terminal)

    @property
    def pending_buy_codes(self):
        return {item.code for item in self.intents.values() if item.side == "buy" and not item.terminal}

    def reserve(self, code, side, shares, commitment):
        if self.pending(code) or type(shares) is not int or shares <= 0:
            raise ValueError("invalid or overlapping intent")
        if (side not in ("buy", "sell") or isinstance(commitment, bool) or not isfinite(commitment)
                or commitment < 0 or (side == "sell" and commitment != 0) or (side == "buy" and commitment == 0)):
            raise ValueError("invalid intent side or reference commitment")
        cycle = self.cycles[code]
        self._serial += 1
        order_id = f"{cycle.cycle_id}:v{cycle.version}:order:{self._serial}"
        item = PendingIntent(code, side, shares, commitment, cycle.version, order_id)
        self.intents[order_id] = item
        return item

    def on_update(self, update):
        fingerprint = feedback_fingerprint(update)
        prior = self._events.get(update.event_id)
        if prior is not None:
            if prior != (update.sequence_no, fingerprint):
                raise ValueError("contradictory duplicate execution event")
            return False
        if update.sequence_no <= self._sequence:
            raise ValueError("execution sequence moved backwards")
        self._events[update.event_id] = (update.sequence_no, fingerprint)
        self._sequence = update.sequence_no
        for order_id in update.active_orders:
            if order_id not in self.intents or self.intents[order_id].terminal:
                raise ValueError(f"unmanaged active order: {order_id}")
        if update.phase.value == "snapshot":
            return True
        item = self.intents.get(update.order_id)
        if item is None or item.terminal:
            raise ValueError(f"unmanaged or already terminal order: {update.order_id}")
        if update.phase.value != "submitted" and not item.submitted:
            raise ValueError("fill/terminal arrived before SUBMITTED")
        if update.phase.value == "fill":
            trade = update.trade
            if trade is None or trade.instrument_id != item.code or trade.side.value != item.side:
                raise ValueError("fill identity differs from intent")
            if update.fill_id in item.fills or trade.shares <= 0:
                raise ValueError("duplicate or nonpositive fill")
            item.fills.add(update.fill_id)
            item.filled += trade.shares
            item.fill_cash_deltas.append(update.cash_delta)
            if item.filled > item.shares:
                raise ValueError("fill exceeds requested shares")
            cycle = self.cycles[item.code]
            if item.side == "buy" and cycle.first_fill is None:
                cycle.first_fill = update.trading_date
        elif update.phase.value == "terminal":
            if update.order_status not in ("filled", "partial", "rejected"):
                raise ValueError("unsupported terminal status")
            if ((update.order_status == "rejected" and item.filled != 0)
                    or (update.order_status != "rejected" and item.filled == 0)
                    or (update.order_status == "filled" and item.filled != item.shares)):
                raise ValueError("terminal status contradicts actual fills")
            item.terminal = True
            item.terminal_status = update.order_status
        elif update.phase.value == "submitted":
            if item.submitted:
                raise ValueError("order submitted twice")
            item.submitted = True
        else:
            raise ValueError("unsupported execution phase")
        return True
