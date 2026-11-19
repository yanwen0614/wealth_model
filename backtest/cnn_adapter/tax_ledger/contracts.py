"""Immutable tax facts and quantity records; no cash account or tax payment operations."""

import json
import re
from dataclasses import dataclass, fields
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256

SCHEMA_VERSION = "tax_ledger_v1"
FORMAL_ACTUAL = False
CALENDAR_PROFILE = "gregorian_corresponding_day_clamp_v1"
CALENDAR_INTERPRETATION = (
    "Candidate model interpretation, not an exact CSDC oracle; direct original-date +1/+12 months "
    "with target-month-end clamp (including leap days) is a research model convention."
)
CALENDAR_REFERENCES = ("财税〔2012〕85号：自然年（月）持股期限条款",
                       "财税〔2015〕101号：股息红利差别化个人所得税",
                       "民法典第二百零二条：年月期间一般对应日解释")
MAX_DIGITS = 128
MAX_EXPONENT = 128


def text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def day(value: object, name: str) -> None:
    if type(value) is not date:
        raise ValueError(f"{name} must be a calendar date")


def quantity(value: object) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("shares must be a nonnegative integer")


def decimal_parts(value: Decimal | str) -> tuple[int, int]:
    if not isinstance(value, (Decimal, str)):
        raise ValueError("amount must be Decimal or decimal string, never float")  # noqa: TRY004
    if isinstance(value, str):
        match = re.fullmatch(r"\+?(\d+)(?:\.(\d*))?(?:[eE]([+-]?\d+))?", value)
        if len(value) > 300 or match is None:
            raise ValueError("unsupported decimal spelling")
        whole, fraction, power = match.groups()
        digits = whole + (fraction or "")
        exponent = int(power or "0") - len(fraction or "")
    else:
        if not value.is_finite() or (value.is_signed() and not value.is_zero()):
            raise ValueError("amount must be finite and nonnegative")
        parts = value.as_tuple()
        digits = "".join(map(str, parts.digits))
        exponent = int(parts.exponent)
    if len(digits) > 256 or abs(exponent) > 256:
        raise ValueError("unsupported decimal representation range")
    coefficient = int(digits)
    if coefficient == 0:
        return 0, 0
    while coefficient % 10 == 0:
        coefficient //= 10
        exponent += 1
    if len(str(coefficient)) > MAX_DIGITS or abs(exponent) > MAX_EXPONENT:
        raise ValueError("unsupported decimal coefficient/exponent range")
    return coefficient, exponent


def decimal_value(value: Decimal | str) -> Decimal:
    coefficient, exponent = decimal_parts(value)
    return Decimal((0, tuple(map(int, str(coefficient))), exponent))


def decimal_wire(value: Decimal) -> str:
    coefficient, exponent = decimal_parts(value)
    return f"{coefficient}e{exponent}"


def exact_tax(gross: Decimal | str, shares: int, rate: Decimal | str) -> Decimal:
    quantity(shares)
    a, ae = decimal_parts(gross)
    b, be = decimal_parts(rate)
    return decimal_value(f"{a * shares * b}e{ae + be}")


MIXED_BASIS_FIELDS = ("taxable_base_per_record_share", "taxable_base_source", "taxable_base_rule", "taxable_base_unit",
                      "tax_allocation_rule", "tax_allocation_source", "tax_allocation_stage", "test_only")


def mixed_basis(record: object) -> dict:
    return {name: getattr(record, name) for name in MIXED_BASIS_FIELDS}


def validate_mixed_basis(record: object) -> None:
    amount = decimal_value(getattr(record, "taxable_base_per_record_share"))
    object.__setattr__(record, "taxable_base_per_record_share", amount)
    source = getattr(record, "taxable_base_source")
    text(source, "explicit aggregate taxable income source")
    if source.strip().upper() in ("UNKNOWN", "UNCONFIRMED"):
        raise ValueError("aggregate taxable income source unknown")
    expected = ("disclosed_aggregate_per_record_share", "per_record_share", "TEST_ONLY_proportional_at_create_v1",
                "TEST_ONLY:proportional_income_oracle_v1", "create", True)
    actual = tuple(getattr(record, name) for name in MIXED_BASIS_FIELDS[2:])
    if actual != expected or getattr(record, "test_only") is not True:
        raise ValueError("unsupported income allocation source/rule/unit/stage; only explicit TEST_ONLY oracle exists")


def rational(record: object, prefix: str = "income") -> Fraction:
    numerator, denominator = getattr(record, prefix + "_numerator"), getattr(record, prefix + "_denominator")
    if type(numerator) is not int or type(denominator) is not int or numerator < 0 or denominator <= 0:
        raise ValueError("income requires nonnegative integer numerator and positive denominator")
    if max(len(str(numerator)), len(str(denominator))) > 512:
        raise ValueError("income representation exceeds supported range")
    value = Fraction(numerator, denominator)
    if (value.numerator, value.denominator) != (numerator, denominator):
        raise ValueError("income rational must be reduced")
    return value


def rational_fields(value: Fraction, prefix: str = "income") -> dict[str, int]:
    return {prefix + "_numerator": value.numerator, prefix + "_denominator": value.denominator}


def exact_decimal(value: Fraction) -> Decimal | None:
    """Return only terminating exact decimals; repeating amounts remain rational."""
    denominator, twos, fives = value.denominator, 0, 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        return None
    power = max(twos, fives)
    return decimal_value(f"{value.numerator * 2 ** (power - twos) * 5 ** (power - fives)}e{-power}")


def rational_cents(value: Fraction) -> int:
    return (value.numerator * 100 + value.denominator - 1) // value.denominator


def stable_id(namespace: str, *parts: str) -> str:
    payload = json.dumps(parts, ensure_ascii=True, separators=(",", ":"))
    return f"{namespace}:{sha256(payload.encode('utf-8')).hexdigest()}"


def identity(record: object) -> None:
    for name in ("account_id", "code"):
        text(getattr(record, name), name)
    source_id = getattr(record, "source_id", None)
    if source_id is not None:
        text(source_id, "source_id")


def optional_day(value: date | None, name: str) -> None:
    if value is not None:
        day(value, name)


@dataclass(frozen=True, slots=True)
class TaxLot:
    account_id: str
    code: str
    lot_id: str
    acquired_settlement_date: date | None
    admitted_shares: int
    remaining_shares: int
    source_id: str | None

    def __post_init__(self) -> None:
        identity(self)
        text(self.lot_id, "lot_id")
        optional_day(self.acquired_settlement_date, "acquired_settlement_date")
        quantity(self.admitted_shares)
        quantity(self.remaining_shares)
        if self.remaining_shares > self.admitted_shares:
            raise ValueError("remaining shares exceed admitted shares")


@dataclass(frozen=True, slots=True)
class OpeningPosition:
    account_id: str
    code: str
    opening_id: str
    lots: tuple[TaxLot, ...]
    quantity_complete: bool
    tax_history_clean: bool | None
    source_id: str | None

    def __post_init__(self) -> None:
        identity(self)
        text(self.opening_id, "opening_id")
        checked_tuple(self, "lots", TaxLot)
        if type(self.quantity_complete) is not bool or type(self.tax_history_clean) not in (bool, type(None)):
            raise ValueError("coverage declarations require bool or explicit unknown")
        for lot in self.lots:
            if key(lot) != key(self) or lot.admitted_shares != lot.remaining_shares:
                raise ValueError("opening lot must match account/code and have no ledger dispositions")
        if len({lot.lot_id for lot in self.lots}) != len(self.lots):
            raise ValueError("duplicate opening lot ID")


@dataclass(frozen=True, slots=True)
class FillFact:
    account_id: str
    code: str
    fact_id: str
    settlement_date: date
    side: str
    shares: int
    source_id: str | None
    origin: str = "ordinary_market_trade"

    def __post_init__(self) -> None:
        identity(self)
        text(self.fact_id, "fact_id")
        day(self.settlement_date, "settlement_date")
        quantity(self.shares)
        text(self.origin, "origin")
        if self.side not in ("buy", "sell") or self.shares == 0:
            raise ValueError("fill requires buy/sell and positive shares")


@dataclass(frozen=True, slots=True)
class DividendEvent:
    account_id: str
    code: str
    event_id: str
    record_date: date
    gross_per_share: Decimal | str | None
    pay_date: date | None
    source_id: str | None

    def __post_init__(self) -> None:
        identity(self)
        text(self.event_id, "event_id")
        day(self.record_date, "record_date")
        optional_day(self.pay_date, "pay_date")
        if self.pay_date is not None and self.pay_date < self.record_date:
            raise ValueError("planned pay date precedes record date")
        if self.gross_per_share is not None:
            object.__setattr__(self, "gross_per_share", decimal_value(self.gross_per_share))


@dataclass(frozen=True, slots=True, kw_only=True)
class DividendEventV2(DividendEvent):
    taxable_base_per_record_share: Decimal | str
    taxable_base_source: str
    taxable_base_rule: str
    taxable_base_unit: str
    tax_allocation_rule: str
    tax_allocation_source: str
    tax_allocation_stage: str
    test_only: bool

    def __post_init__(self) -> None:
        DividendEvent.__post_init__(self)
        if self.gross_per_share is None or self.source_id is None:
            raise ValueError("V2 requires explicit actual cash and event source")
        validate_mixed_basis(self)


def key(record: object) -> tuple[str, str]:
    return getattr(record, "account_id"), getattr(record, "code")


def checked_tuple(record: object, name: str, kind: type) -> None:
    raw = getattr(record, name)
    allowed = {DividendEvent: (DividendEvent, DividendEventV2),
               DividendAllocation: (DividendAllocation, DividendAllocationV2),
               TaxObligation: (TaxObligation, TaxObligationV2)}.get(kind, (kind,))
    if not isinstance(raw, (tuple, list)) or any(type(item) not in allowed for item in raw):
        raise ValueError(f"{name} requires a sequence of {kind.__name__}")
    object.__setattr__(record, name, tuple(raw))


@dataclass(frozen=True, slots=True)
class DividendReceipt:
    account_id: str
    code: str
    fact_id: str
    event_id: str
    actual_date: date
    actual_amount: Decimal | str
    source_id: str | None

    def __post_init__(self) -> None:
        identity(self)
        text(self.fact_id, "fact_id")
        text(self.event_id, "event_id")
        day(self.actual_date, "actual_date")
        object.__setattr__(self, "actual_amount", decimal_value(self.actual_amount))


@dataclass(frozen=True, slots=True)
class PositionCoverage:
    account_id: str
    code: str
    observed_shares: int | None
    dividend_events_complete: bool | None
    source_id: str | None
    quantity_facts_complete: bool | None = None

    def __post_init__(self) -> None:
        identity(self)
        if self.observed_shares is not None:
            quantity(self.observed_shares)
        if type(self.dividend_events_complete) not in (bool, type(None)):
            raise ValueError("dividend coverage must be bool or unknown")
        if type(self.quantity_facts_complete) not in (bool, type(None)):
            raise ValueError("quantity fact coverage must be bool or unknown")


@dataclass(frozen=True, slots=True)
class DayClose:
    close_id: str
    settlement_date: date
    coverage: tuple[PositionCoverage, ...] | list[PositionCoverage]

    def __post_init__(self) -> None:
        text(self.close_id, "close_id")
        day(self.settlement_date, "settlement_date")
        checked_tuple(self, "coverage", PositionCoverage)
        if len({key(item) for item in self.coverage}) != len(self.coverage):
            raise ValueError("duplicate account/code coverage")
        object.__setattr__(self, "coverage", tuple(sorted(self.coverage, key=key)))


@dataclass(frozen=True, slots=True)
class Disposal:
    account_id: str
    code: str
    disposal_id: str
    lot_id: str
    settlement_date: date
    shares: int

    def __post_init__(self) -> None:
        identity(self)
        text(self.disposal_id, "disposal_id")
        text(self.lot_id, "lot_id")
        day(self.settlement_date, "settlement_date")
        quantity(self.shares)
        if self.shares == 0:
            raise ValueError("disposal must be positive")


@dataclass(frozen=True, slots=True)
class DividendAllocation:
    account_id: str
    code: str
    allocation_id: str
    event_id: str
    lot_id: str
    record_date: date
    registered_shares: int
    disposed_shares: int
    remaining_shares: int
    gross_per_share: Decimal | str | None
    pay_date: date | None
    source_id: str | None

    def __post_init__(self) -> None:
        identity(self)
        for name in ("allocation_id", "event_id", "lot_id"):
            text(getattr(self, name), name)
        day(self.record_date, "record_date")
        optional_day(self.pay_date, "pay_date")
        for value in (self.registered_shares, self.disposed_shares, self.remaining_shares):
            quantity(value)
        if self.registered_shares != self.disposed_shares + self.remaining_shares:
            raise ValueError("allocation quantities do not conserve shares")
        if self.gross_per_share is not None:
            object.__setattr__(self, "gross_per_share", decimal_value(self.gross_per_share))


@dataclass(frozen=True, slots=True, kw_only=True)
class DividendAllocationV2(DividendAllocation):
    taxable_base_per_record_share: Decimal | str
    taxable_base_source: str
    taxable_base_rule: str
    taxable_base_unit: str
    tax_allocation_rule: str
    tax_allocation_source: str
    tax_allocation_stage: str
    test_only: bool
    record_parent_id: str
    record_parent_shares: int
    admitted_shares: int
    income_numerator: int
    income_denominator: int
    released_income_numerator: int
    released_income_denominator: int

    def __post_init__(self) -> None:
        identity(self)
        for name in ("allocation_id", "event_id", "lot_id", "record_parent_id"):
            text(getattr(self, name), name)
        day(self.record_date, "record_date")
        optional_day(self.pay_date, "pay_date")
        for amount in (self.admitted_shares, self.record_parent_shares, self.registered_shares,
                       self.disposed_shares, self.remaining_shares):
            quantity(amount)
        if self.admitted_shares != self.disposed_shares + self.remaining_shares:
            raise ValueError("V2 lot allocation shares do not conserve")
        if self.registered_shares != (self.record_parent_shares if self.lot_id == self.record_parent_id else 0):
            raise ValueError("registered old shares cannot be attributed to child")
        object.__setattr__(self, "gross_per_share", decimal_value(self.gross_per_share))
        validate_mixed_basis(self)
        rational(self)
        rational(self, "released_income")
        if self.remaining_shares == 0 and rational(self):
            raise ValueError("disposed allocation cannot retain income")


@dataclass(frozen=True, slots=True)
class TaxObligation:
    account_id: str
    code: str
    obligation_id: str
    disposal_id: str
    allocation_id: str
    shares: int
    acquired_date: date | None
    disposal_date: date
    rate: Decimal | str | None
    unrounded_tax: Decimal | str | None
    status: str
    issues: tuple[str, ...]

    def __post_init__(self) -> None:
        identity(self)
        for name in ("obligation_id", "disposal_id", "allocation_id"):
            text(getattr(self, name), name)
        quantity(self.shares)
        optional_day(self.acquired_date, "acquired_date")
        day(self.disposal_date, "disposal_date")
        checked_tuple(self, "issues", str)
        if self.status not in ("DETAIL", "UNRESOLVED"):
            raise ValueError("unknown obligation status")
        for name in ("rate", "unrounded_tax"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, decimal_value(value))
        if self.rate not in (None, Decimal("0"), Decimal("0.1"), Decimal("0.2")):
            raise ValueError("unsupported rate")
        if self.status == "DETAIL" and (self.issues or self.rate is None or (self.unrounded_tax is None and type(self) is TaxObligation)):
            raise ValueError("DETAIL requires known rate/amount without gaps")
        if self.status == "UNRESOLVED" and (not self.issues or self.unrounded_tax is not None):
            raise ValueError("UNRESOLVED requires gaps and no reliable tax amount")


@dataclass(frozen=True, slots=True, kw_only=True)
class TaxObligationV2(TaxObligation):
    income_numerator: int
    income_denominator: int
    tax_numerator: int | None
    tax_denominator: int | None

    def __post_init__(self) -> None:
        TaxObligation.__post_init__(self)
        income = rational(self)
        if self.status == "DETAIL":
            tax = rational(self, "tax")
            if self.rate is None or tax != income * Fraction(self.rate) or self.unrounded_tax != exact_decimal(tax):
                raise ValueError("released income/rate/exact tax mismatch")
        elif self.tax_numerator is not None or self.tax_denominator is not None:
            raise ValueError("unresolved tax cannot supply a reliable rational tax")


@dataclass(frozen=True, slots=True)
class CoverageResult:
    account_id: str
    code: str
    settlement_date: date
    quantity_complete: bool
    tax_detail_complete: bool
    issues: tuple[str, ...]

    def __post_init__(self) -> None:
        identity(self)
        day(self.settlement_date, "settlement_date")
        checked_tuple(self, "issues", str)
        if type(self.quantity_complete) is not bool or type(self.tax_detail_complete) is not bool:
            raise ValueError("result coverage must be bool")


@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    as_of_date: date
    openings: tuple[OpeningPosition, ...] = ()
    fills: tuple[FillFact, ...] = ()
    dividends: tuple[DividendEvent, ...] = ()
    receipts: tuple[DividendReceipt, ...] = ()
    closes: tuple[DayClose, ...] = ()
    lots: tuple[TaxLot, ...] = ()
    disposals: tuple[Disposal, ...] = ()
    allocations: tuple[DividendAllocation, ...] = ()
    obligations: tuple[TaxObligation, ...] = ()
    coverage: tuple[CoverageResult, ...] = ()
    schema: str = SCHEMA_VERSION
    formal_actual: bool = False
    ca_facts: tuple["CAQuantityFact", ...] = ()

    def __post_init__(self) -> None:
        day(self.as_of_date, "as_of_date")
        if (type(self) is LedgerSnapshot and self.schema != SCHEMA_VERSION) or self.formal_actual is not False:
            raise ValueError("unsupported schema or formal_actual")
        kinds = (OpeningPosition, FillFact, DividendEvent, DividendReceipt, DayClose,
                 TaxLot, Disposal, DividendAllocation, TaxObligation, CoverageResult)
        names = ("openings", "fills", "dividends", "receipts", "closes", "lots",
                 "disposals", "allocations", "obligations", "coverage")
        for name, kind in zip(names, kinds, strict=True):
            checked_tuple(self, name, kind)
        checked_tuple(self, "ca_facts", CAQuantityFact)


type LedgerRecord = (
    TaxLot | OpeningPosition | FillFact | DividendEvent | DividendReceipt | PositionCoverage
    | DayClose | Disposal | DividendAllocation | TaxObligation | CoverageResult | LedgerSnapshot | CalendarBinding
    | CAQuantityBinding | CAQuantityFact | DividendEventV2 | DividendAllocationV2 | TaxObligationV2 | CAQuantityBindingV2
)


RECORD_TYPES: dict[str, type[LedgerRecord]] = {cls.__name__: cls for cls in (
    TaxLot, OpeningPosition, FillFact, DividendEvent, DividendReceipt, PositionCoverage,
    DayClose, Disposal, DividendAllocation, TaxObligation, CoverageResult, LedgerSnapshot,
    DividendEventV2, DividendAllocationV2, TaxObligationV2,
)}


def wire(value: object) -> object:
    """A new tree of JSON primitives; decimal encoding never performs arithmetic."""
    if type(value).__name__ in RECORD_TYPES and type(value) is RECORD_TYPES[type(value).__name__]:
        return {"type": type(value).__name__, **{
            field.name: wire(getattr(value, field.name)) for field in fields(value)
            if field.name != "ca_facts" or getattr(value, field.name)
        }}
    if isinstance(value, Decimal):
        return {"decimal": decimal_wire(value)}
    if type(value) is date:
        return {"date": value.isoformat()}
    if type(value) is datetime:
        return {"datetime": value.isoformat()}
    if isinstance(value, tuple):
        return [wire(item) for item in value]
    if value is None or type(value) in (str, int, bool):
        return value
    raise ValueError(f"unsupported checkpoint value: {type(value).__name__}")


def canonical(value: object) -> str:
    return json.dumps(wire(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True, slots=True)
class CalendarBinding:
    profile: str = CALENDAR_PROFILE
    version: str = "1"
    source_references: tuple[str, ...] = CALENDAR_REFERENCES
    interpretation: str = CALENDAR_INTERPRETATION

    def __post_init__(self) -> None:
        if self.profile != CALENDAR_PROFILE or self.version != "1" or self.interpretation != CALENDAR_INTERPRETATION:
            raise ValueError("unsupported calendar profile/version/interpretation")
        if type(self.source_references) is not tuple or not self.source_references:
            raise ValueError("calendar source references must be a nonempty immutable tuple")
        for reference in self.source_references:
            text(reference, "calendar source reference")

    @property
    def digest(self) -> str:
        return stable_id("calendar_binding", canonical(self))


@dataclass(frozen=True, slots=True, kw_only=True)
class LedgerSnapshotV2(LedgerSnapshot):
    calendar_binding: CalendarBinding
    calendar_digest: str
    schema: str = "tax_ledger_v2_calendar"

    def __post_init__(self) -> None:
        if type(self.calendar_binding) is not CalendarBinding:
            raise ValueError("V2 requires explicit CalendarBinding")
        self.calendar_binding.__post_init__()
        if self.calendar_digest != self.calendar_binding.digest or self.schema != "tax_ledger_v2_calendar":
            raise ValueError("V2 calendar binding commitment mismatch")
        LedgerSnapshot.__post_init__(self)


RECORD_TYPES.update(CalendarBinding=CalendarBinding, LedgerSnapshotV2=LedgerSnapshotV2)


@dataclass(frozen=True, slots=True)
class CAQuantityBinding:
    account_id: str
    code: str
    event_id: str
    source_id: str
    record_id: str
    create_id: str
    list_id: str
    record_date: date
    effect_date: date
    listing_date: date
    known_asof: datetime
    tax_class: str
    capital_source: str
    tax_basis_rule: str
    age_rule: str
    fractional_rule: str
    allocation_rule: str
    file_sha256: str
    row_sha256: str
    implementation_confirmed: bool
    version: str = "ca_quantity_binding_v1"

    def __post_init__(self) -> None:
        self._validate_identity()
        rules = (self.tax_class, self.capital_source, self.tax_basis_rule, self.age_rule, self.fractional_rule, self.allocation_rule)
        if rules != ("exempt_capitalization", "share_premium", "exempt_no_tax_basis", "inherit_parent", "reject_noninteger", "single_parent_only") or self.version != "ca_quantity_binding_v1":
            raise ValueError("unsupported or unknown quantity tax/age/fractional rules")

    def _validate_identity(self) -> None:
        for name in ("account_id", "code", "event_id", "source_id", "record_id", "create_id", "list_id", "file_sha256", "row_sha256"):
            text(getattr(self, name), name)
        for name in ("record_date", "effect_date", "listing_date"):
            day(getattr(self, name), name)
        if not self.record_date < self.effect_date <= self.listing_date or len({self.record_id, self.create_id, self.list_id}) != 3:
            raise ValueError("quantity stage dates/identities invalid")
        if type(self.known_asof) is not datetime or self.known_asof.utcoffset() is None:
            raise ValueError("quantity knowledge requires an aware source clock")
        if self.implementation_confirmed is not True:
            raise ValueError("quantity implementation confirmation unknown")

    @property
    def digest(self) -> str:
        return stable_id("ca_quantity_binding", canonical(self))


@dataclass(frozen=True, slots=True, kw_only=True)
class CAQuantityBindingV2(CAQuantityBinding):
    taxable_base_per_record_share: Decimal | str
    taxable_base_source: str
    taxable_base_rule: str
    taxable_base_unit: str
    tax_allocation_rule: str
    tax_allocation_source: str
    tax_allocation_stage: str
    test_only: bool
    bonus_ratio: Decimal | str
    capitalization_ratio: Decimal | str
    component_unit: str
    version: str = "ca_quantity_binding_v2_income"

    def __post_init__(self) -> None:
        self._validate_identity()
        validate_mixed_basis(self)
        for name in ("bonus_ratio", "capitalization_ratio"):
            object.__setattr__(self, name, decimal_value(getattr(self, name)))
        rules = (self.tax_class, self.tax_basis_rule, self.age_rule, self.fractional_rule, self.allocation_rule, self.component_unit)
        if rules != ("disclosed_aggregate", "disclosed_aggregate_per_record_share", "inherit_parent",
                     "reject_noninteger", "per_parent_integer", "per_record_share") or self.version != "ca_quantity_binding_v2_income":
            raise ValueError("unknown V2 quantity component/age/fractional rule")
        text(self.capital_source, "capital source explicitly declared, including UNKNOWN")
        if not self.bonus_ratio and not self.capitalization_ratio:
            raise ValueError("V2 quantity binding requires an explicit positive component")


@dataclass(frozen=True, slots=True)
class CAQuantityFact:
    binding: CAQuantityBinding
    stage: str
    settlement_date: date
    shares: int
    parent_lots: tuple[TaxLot, ...]

    def __post_init__(self) -> None:
        if type(self.binding) not in (CAQuantityBinding, CAQuantityBindingV2) or self.stage not in ("record", "create", "list"):
            raise ValueError("explicit quantity binding and stage required")
        self.binding.__post_init__()
        expected = {"record": self.binding.record_date, "create": self.binding.effect_date, "list": self.binding.listing_date}
        if type(self.settlement_date) is not date or self.settlement_date != expected[self.stage]:
            raise ValueError("quantity stage date mismatch")
        quantity(self.shares)
        checked_tuple(self, "parent_lots", TaxLot)

    @property
    def account_id(self) -> str:
        return self.binding.account_id

    @property
    def code(self) -> str:
        return self.binding.code

    @property
    def fact_id(self) -> str:
        return getattr(self.binding, {"record": "record_id", "create": "create_id", "list": "list_id"}[self.stage])


RECORD_TYPES.update(CAQuantityBinding=CAQuantityBinding, CAQuantityBindingV2=CAQuantityBindingV2, CAQuantityFact=CAQuantityFact)
