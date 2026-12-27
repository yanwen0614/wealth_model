"""原始价执行状态派生：把「原始日线 + ST 名册 + 除权参考」组合成 core 的 verified_states。

为什么要这一层：``CnnRawMarketDataProvider`` 只认显式传入的已核验状态（缺键 → core 按
unknown 拒绝交易），而 ``CnnMarketDataProvider`` 是拿后复权价自算涨跌停。后复权判定在
**分网格**上做 ``_to_cents`` 量化：因子越大，0.01 元的网格在真实价上越细，开盘价落在
「后复权涨停」还是「原始涨停」会分叉（审计实测 F5 有 356 个 code-day 原始已封板却被
放行）。因子在比值上相消并不等于在两个独立舍入的网格上等价，所以涨跌停必须回到
**原始价网格**判定。

除权日不能直接用原始前收：送转/派息当日价格本身跳空，按原始前收判会误判跌停并禁止
卖出。因此 ``ex_references`` 提供按实际复权跳变反推的除权参考价
（``前收 / 观测因子跳变``），来源见 ``walkforward_actions.load_event_bundle``。

ST 名册覆盖限制（显式声明，不隐藏）：``history_status`` 是**异常事件子集**而非全市场逐日
面板——quant 侧只写入 abnormal_mask 命中的行（ST/停牌/除权/退市风险/非标准涨跌幅），
无事件日仅以 ``记录类型='touch'`` 水位行推进 per-code 增量进度。因此「名册缺该 code-day」
既可能是「当日非 ST」，也可能是「该 code 当日未查询/未落库」，两者在库里不可区分。

``st_policy="roster"`` 采用**闭世界假设**（名册外一律判 ``known=True, st=False``）。
该假设**无法验证**：ST 家数稳定、已观察 ST 段无缺口、极端跳空少，都只能说明已观察集合
内部自洽，不能证明名册未漏股票；未触及 5% 涨跌停的 ST 股票也无法用价格反证。因此
roster 路径产出的 ``state_coverage="assumed_closed_world"`` /
``st_verification="unverifiable"`` / ``formal_acceptance="hypothesis_only"``，
**不解除正式执行门禁**，只能作为假设性机制回测。

``st_policy="strict"`` 保留 fail-closed 语义（名册缺日一律 ``st_known=False`` → core 拒单），
unknown 会逐键原样传到 core；它同样不构成正式验收（大量缺记录状态下无法可靠判 known），
但不会把缺失伪装成正常。未来拿到可靠全市场面板应新增策略而非改这两个分支的语义。
"""

from __future__ import annotations

import math
import sqlite3
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backtest.cnn_adapter.market import (
    _MAIN_BOARD_PCT,
    _ST_PCT,
    _TICK,
    _finite_decimal,
    _limit_price,
    _market_and_pct,
    _to_cents,
)

__all__ = ["RawExecutionStateLookup", "StRoster", "load_st_roster"]

_ROSTER_HISTORY_DAYS = 400
# 按代码缓存派生状态与原始日线。分红除权季单折触达代码数可超过 512（F6 实测 563），
# 旧上限会让 LRU 在跨臂循环扫描时全程抖动、每臂重复读 561 个原始 parquet 并重算状态；
# 历史只保留日历日（见 _read_raw），单代码占用显著缩小，上限提高到 4096 仍保持内存可控。
_HISTORY_CACHE_CODES = 4096
_RAW_BYTES_CACHE_MAX = 1024
_SQLITE_IN_CHUNK = 30_000 if sqlite3.sqlite_version_info >= (3, 32, 0) else 900

# 状态门禁口径（写入 backtest.json 的 execution.states_gate，供评审消费）。
# roster 是闭世界假设：只能出「假设性机制回测」，不得据此宣布正式执行验收通过。
_STATE_GATE_BY_POLICY: dict[str, dict[str, str]] = {
    "roster": {
        "state_coverage": "assumed_closed_world",
        "st_verification": "unverifiable",
        "formal_acceptance": "hypothesis_only",
        "gate_reason": (
            "history_status 是异常事件子集（无事件日只有 touch 水位行），"
            "名册外 code-day 无法区分「非 ST」与「未被查询」；"
            "roster 把未观测当成已知非 ST，属假设不是验证"
        ),
    },
    "strict": {
        "state_coverage": "sparse_event_subset",
        "st_verification": "unverifiable",
        "formal_acceptance": "blocked_by_unknown_state",
        "gate_reason": (
            "strict 把名册缺日原样传 unknown 给 core 拒单；"
            "覆盖不足以把大量缺记录 code-day 判成 known，故不能解除门禁"
        ),
    },
}


def _to_day(value: int) -> date:
    return date(value // 10000, value // 100 % 100, value % 100)


def _day_from_value(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if type(value) is date:
        return value
    return pd.Timestamp(value).date()


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) else value
    number = float(value)
    return None if math.isnan(number) else number


@dataclass(frozen=True)
class StRoster:
    """窗口相关的 ST/停牌记录（含窗口前置历史）。

    除 ST/停牌日集合外，另记录**正向证据口径**：库里显式存在的行（无论 ST=0 还是 1）
    才构成「该 code-day 被查询过」的证据；名册外 code-day 没有任何正向证据。
    这些计数只用于披露覆盖率，不改变 ``is_st`` 语义。
    """

    st_days: Mapping[str, frozenset[date]]
    suspended_days: Mapping[str, frozenset[date]]
    covered_codes: frozenset[str]
    source: str
    row_count: int
    requested_codes: int = 0
    requested_code_set: frozenset[str] = frozenset()
    recorded_code_days: int = 0
    recorded_non_st_code_days: int = 0
    recorded_st_code_days: int = 0
    recorded_days: Mapping[str, frozenset[date]] = field(default_factory=dict)

    def is_st(self, code: str, day: date, *, policy: str) -> tuple[bool, bool]:
        """返回 ``(st_flag, st_known)``；``policy`` 决定名册缺日是否视为已知非 ST。

        ``roster`` 是**闭世界假设**：名册缺日返回 ``(False, True)`` 把「未观测」当成
        「已知非 ST」，这是假设不是验证；``strict`` 返回 ``(False, False)`` 把 unknown
        原样交给 core 拒单。
        """
        if day in self.st_days.get(code, frozenset()):
            return True, True
        if policy == "strict":
            # 名册缺日无法证明「非 ST」，按 unknown 交给 core 拒绝（fail-closed）。
            return False, False
        return False, True

    def has_positive_evidence(self, code: str, day: date) -> bool:
        """该 code-day 是否有库内真实行（非 touch）证明「被查询过」。

        只有 ``True`` 才说明这天的 ST=0 是观测结果；``False`` 说明 roster 的
        「非 ST」判定是闭世界假设。本方法只用于统计披露，不影响 ``is_st``。
        """
        return day in self.recorded_days.get(code, frozenset())


def load_st_roster(
    db_path: str | Path,
    *,
    codes: Collection[str],
    start: date,
    end: date,
    history_days: int = _ROSTER_HISTORY_DAYS,
) -> StRoster:
    """读取窗口及前置历史的 ST/停牌记录；库或表缺失显式失败。

    返回值里的 ``recorded_*`` 计数是**正向证据**口径：只有库里真实存在的行才说明该
    code-day 被查询过；``recorded_code_days`` 远小于 ``requested_codes × 交易日数``
    正是「这不是全市场面板」的量化披露。缺行不参与任何推断。
    """
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"status db missing: {path}")
    lo = int((start - timedelta(days=history_days)).strftime("%Y%m%d"))
    hi = int(end.strftime("%Y%m%d"))
    st_days: dict[str, set[date]] = {}
    suspended: dict[str, set[date]] = {}
    recorded: dict[str, set[date]] = {}
    covered: set[str] = set()
    rows = 0
    st_rows = 0
    non_st_rows = 0
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        columns = {row[1] for row in connection.execute(
            "PRAGMA table_info(history_status)")}
        # 记录类型 缺失（旧库/最小夹具）时按「全部视为真实行」处理：
        # 该列只用于区分 touch 水位，不参与 ST 判定本身。
        has_record_type = "记录类型" in columns
        record_expr = "记录类型" if has_record_type else "NULL"
        wanted = sorted(codes)
        for offset in range(0, len(wanted), _SQLITE_IN_CHUNK):
            part = wanted[offset:offset + _SQLITE_IN_CHUNK]
            marks = ",".join("?" * len(part))
            cursor = connection.execute(
                "select 证券代码, 交易日期, 是否ST, 是否停牌, "
                f"{record_expr} from history_status "
                f"where 交易日期 between ? and ? and 证券代码 in ({marks}) "
                "order by 证券代码, 交易日期",
                [lo, hi, *part],
            )
            for code, day_value, st, susp, record_type in cursor:
                code = str(code)
                covered.add(code)
                rows += 1
                day = _to_day(int(day_value))
                if int(st or 0) == 1:
                    st_rows += 1
                    st_days.setdefault(code, set()).add(day)
                elif record_type is None:
                    # 真实事件行（因停牌/除权等异常标志入库）自带显式 ST=0，
                    # 是该 code-day「被查询过且非 ST」的正向证据；touch 行只是水位。
                    non_st_rows += 1
                    recorded.setdefault(code, set()).add(day)
                if int(susp or 0) == 1:
                    suspended.setdefault(code, set()).add(day)
    finally:
        connection.close()
    return StRoster(
        st_days={code: frozenset(days) for code, days in st_days.items()},
        suspended_days={code: frozenset(days) for code, days in suspended.items()},
        covered_codes=frozenset(covered),
        source=str(path),
        row_count=rows,
        requested_codes=len(set(codes)),
        requested_code_set=frozenset(codes),
        recorded_code_days=rows,
        recorded_non_st_code_days=non_st_rows,
        recorded_st_code_days=st_rows,
        recorded_days={code: frozenset(days) for code, days in recorded.items()},
    )


@dataclass
class _RawCodeHistory:
    """单代码原始日线：日期 → 开盘价 / 前一有效收盘 / 是否有合法 bar。"""

    opens: dict[date, float] = field(default_factory=dict)
    prev_close: dict[date, float] = field(default_factory=dict)
    has_bar: set[date] = field(default_factory=set)


class RawExecutionStateLookup(Mapping):
    """``(code, day) -> verified_states`` 惰性映射（按代码内存态缓存，LRU 上限）。

    core 逐键 ``get`` 取值；未查询的代码永不读盘，因此回测只付实际成交候选与持仓
    标的的 IO（全量预处理需要 5,000 × 110 code-day 各扫一遍原始价）。
    """

    def __init__(
        self,
        raw_market_path: str | Path,
        *,
        calendar: Sequence[date],
        roster: StRoster | None = None,
        st_policy: str = "roster",
        ex_references: Mapping[tuple[str, date], float] | None = None,
        raw_bytes_cache: OrderedDict[Path, bytes] | None = None,
    ) -> None:
        """``ex_references[(code, ex_date)] = multiplier``（原始前收 ÷ 该值 = 除权参考价）。"""
        if st_policy not in ("roster", "strict"):
            raise ValueError(f"st_policy must be 'roster' or 'strict', got {st_policy!r}")
        if not calendar:
            raise ValueError("calendar must not be empty")
        self.path = Path(raw_market_path)
        self._path_is_dir = self.path.is_dir()
        self.calendar = tuple(calendar)
        self._calendar_set = frozenset(self.calendar)
        self.roster = roster
        self.st_policy = st_policy
        self.ex_references = dict(ex_references or {})
        self._raw_bytes_cache = raw_bytes_cache
        self._histories: OrderedDict[str, _RawCodeHistory] = OrderedDict()
        self._states: OrderedDict[str, dict[date, dict[str, Any]]] = OrderedDict()
        self.stats: dict[str, int] = {
            "codes_loaded": 0, "code_days_derived": 0, "st_true": 0, "st_unknown": 0,
            "st_assumed_non_st": 0, "st_observed_non_st": 0,
            "suspended_missing_bar": 0, "suspension_flag_conflict": 0,
            "limit_known": 0, "limit_unknown": 0, "ex_date_reference_used": 0,
            "limit_up_days": 0, "limit_down_days": 0, "raw_file_missing": 0,
        }

    def __getitem__(self, key: tuple[str, date]) -> Mapping[str, Any]:
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def __iter__(self):
        raise TypeError("RawExecutionStateLookup 是惰性映射，不支持整表遍历")

    def __len__(self) -> int:
        raise TypeError("RawExecutionStateLookup 长度未定义（惰性映射）")

    def get(self, key: tuple[str, date], default=None):
        code, day = key
        states = self._states.get(code)
        if states is None:
            states = self._derive_code(code)
            self._states[code] = states
            if len(self._states) > _HISTORY_CACHE_CODES:
                self._states.popitem(last=False)
        else:
            self._states.move_to_end(code)
        return states.get(day, default)

    def _history_for(self, code: str) -> _RawCodeHistory:
        history = self._histories.get(code)
        if history is not None:
            self._histories.move_to_end(code)
            return history
        history = self._read_raw(code)
        self._histories[code] = history
        self.stats["codes_loaded"] += 1
        if len(self._histories) > _HISTORY_CACHE_CODES:
            self._histories.popitem(last=False)
        return history

    def _derive_code(self, code: str) -> dict[date, dict[str, Any]]:
        history = self._history_for(code)
        states = {day: self._state_for(code, day, history) for day in self.calendar}
        self.stats["code_days_derived"] += len(states)
        return states

    def _read_raw(self, code: str) -> _RawCodeHistory:
        source = self.path / f"{code}.parquet" if self._path_is_dir else self.path
        result = _RawCodeHistory()
        try:
            if self._path_is_dir:
                data = self._raw_bytes_cache.get(source) if self._raw_bytes_cache is not None else None
                if data is not None:
                    self._raw_bytes_cache.move_to_end(source)
                else:
                    data = source.read_bytes()
                    if self._raw_bytes_cache is not None:
                        self._raw_bytes_cache[source] = data
                        self._raw_bytes_cache.move_to_end(source)
                        while len(self._raw_bytes_cache) > _RAW_BYTES_CACHE_MAX:
                            self._raw_bytes_cache.popitem(last=False)
                table = pq.read_table(pa.BufferReader(data), columns=["kline_time", "open", "close"])
            else:
                table = pq.read_table(source, columns=["kline_time", "open", "close"])
        except FileNotFoundError:
            self.stats["raw_file_missing"] += 1
            return result
        if table.num_rows == 0:
            return result
        raw_times = table.column("kline_time").to_pylist()
        raw_opens = table.column("open").to_pylist()
        raw_closes = table.column("close").to_pylist()
        days = [_day_from_value(value) for value in raw_times]
        if any(days[i] < days[i - 1] for i in range(1, len(days))):
            ordered = sorted(zip(days, raw_opens, raw_closes), key=lambda item: item[0])
            row_iter = ordered
        else:
            row_iter = zip(days, raw_opens, raw_closes)
        calendar_set = self._calendar_set
        last_close: float | None = None
        for day, open_value, close_value in row_iter:
            open_price = _optional_float(open_value)
            close_price = _optional_float(close_value)
            if day in calendar_set:
                if (open_price is not None and open_price > 0
                        and close_price is not None and close_price > 0):
                    result.has_bar.add(day)
                    result.opens[day] = open_price
                    if last_close is not None:
                        result.prev_close[day] = last_close
            if close_price is not None and close_price > 0:
                last_close = close_price
        return result

    def _reference_price(self, code: str, day: date, prev_close: float | None) -> float | None:
        """除权参考价：原始前收 ÷ 观测复权跳变；无事件或无法观测则用原始前收。"""
        if prev_close is None:
            return None
        multiplier = self.ex_references.get((code, day))
        if multiplier is None or multiplier <= 0:
            return prev_close
        value = (Decimal(str(prev_close)) / Decimal(str(multiplier))).quantize(
            _TICK, rounding=ROUND_HALF_UP)
        if value <= 0:
            return prev_close
        self.stats["ex_date_reference_used"] += 1
        return float(value)

    def _state_for(self, code: str, day: date, history: _RawCodeHistory) -> dict[str, Any]:
        has_bar = day in history.has_bar
        if not has_bar:
            self.stats["suspended_missing_bar"] += 1
        st_flag, st_known = ((False, False) if self.roster is None
                             else self.roster.is_st(code, day, policy=self.st_policy))
        if self.roster is not None and has_bar and day in self.roster.suspended_days.get(code, frozenset()):
            self.stats["suspension_flag_conflict"] += 1
        if st_flag:
            self.stats["st_true"] += 1
        elif st_known:
            # 区分「库内显式 ST=0」（观测）与「名册缺日按闭世界假设判非 ST」（假设）。
            if self.roster is not None and self.roster.has_positive_evidence(code, day):
                self.stats["st_observed_non_st"] += 1
            else:
                self.stats["st_assumed_non_st"] += 1
        if not st_known:
            self.stats["st_unknown"] += 1
        opening = history.opens.get(day)
        reference = self._reference_price(code, day, history.prev_close.get(day))
        market_and_pct = _market_and_pct(code)
        limit_up = limit_down = False
        limit_known = False
        if has_bar and opening is not None and reference is not None and market_and_pct is not None:
            market, board_pct = market_and_pct
            pct = _ST_PCT if (st_flag and board_pct == _MAIN_BOARD_PCT) else board_pct
            reference_decimal = _finite_decimal(reference)
            opening_decimal = _finite_decimal(opening)
            if reference_decimal is not None and reference_decimal > 0 and opening_decimal is not None:
                min_tick = market == "SZ"
                up_price = _limit_price(reference_decimal, pct, up=True, min_tick_rule=min_tick)
                down_price = _limit_price(reference_decimal, pct, up=False, min_tick_rule=min_tick)
                limit_up = _to_cents(opening_decimal) >= _to_cents(up_price)
                limit_down = _to_cents(opening_decimal) <= _to_cents(down_price)
                limit_known = True
        self.stats["limit_known" if limit_known else "limit_unknown"] += 1
        if limit_up:
            self.stats["limit_up_days"] += 1
        if limit_down:
            self.stats["limit_down_days"] += 1
        return {
            "market_state": "trading" if has_bar else "suspended",
            "st_known": st_known,
            "reference_known": reference is not None,
            "limit_known": limit_known,
            "limit_up": limit_up,
            "limit_down": limit_down,
            "absolute_limit_up_price": None,
            "absolute_limit_down_price": None,
        }

    def diagnose(self, *, calendar: Sequence[date]) -> dict[str, Any]:
        """名册与派生状态诊断（写入 backtest.json 供复核）。

        除计数外，`states_gate` 是**门禁口径声明**：roster 只有假设性效力，
        strict 因覆盖不足被 unknown 阻塞；两者都不构成正式执行验收。
        假设/观测规模按**整段日历 × 全部候选代码**静态统计（不依赖回测实际触达），
        因此刚构建上下文时也已是完整规模。
        """
        gate = dict(_STATE_GATE_BY_POLICY[self.st_policy])
        gate["st_policy"] = self.st_policy
        observed_st = observed_non_st = assumed_non_st = 0
        roster_summary: dict[str, Any] = {"st_policy": self.st_policy}
        if self.roster is not None:
            per_day: dict[date, int] = {}
            for days in self.roster.st_days.values():
                for day in days:
                    per_day[day] = per_day.get(day, 0) + 1
            counts = [per_day.get(day, 0) for day in calendar]
            roster_summary.update({
                "source": self.roster.source,
                "row_count": self.roster.row_count,
                "codes_with_rows": len(self.roster.covered_codes),
                "st_codes": len(self.roster.st_days),
                "suspended_codes": len(self.roster.suspended_days),
                "daily_st_min": min(counts) if counts else 0,
                "daily_st_max": max(counts) if counts else 0,
                "requested_codes": self.roster.requested_codes,
                "requested_code_days": self.roster.requested_codes * len(calendar),
                "recorded_code_days": self.roster.recorded_code_days,
                "recorded_non_st_code_days": self.roster.recorded_non_st_code_days,
                "recorded_st_code_days": self.roster.recorded_st_code_days,
                # 正向证据覆盖率：分母是「请求代码 × 窗口交易日」，不是全市场面板。
                "recorded_code_day_coverage": (
                    self.roster.recorded_code_days / (self.roster.requested_codes * len(calendar))
                    if self.roster.requested_codes and calendar else 0.0),
                "coverage_interpretation": (
                    "history_status 只存异常事件行 + per-code touch 水位；"
                    "recorded_code_days 是库内真实行数，缺行不可解释为正常"),
            })
            calendar_set = frozenset(calendar)
            codes = self.roster.requested_code_set or self.roster.covered_codes
            for code in codes:
                st_days = self.roster.st_days.get(code, frozenset())
                recorded = self.roster.recorded_days.get(code, frozenset())
                # ST 日按观测处理（库内 ST=1 行即正向证据）；非 ST 日只有库内显式
                # 真实行才算观测，其余全部落进闭世界假设桶。
                observed_st += len(st_days & calendar_set)
                observed_non_st += len(recorded & calendar_set)
            requested_code_days = self.roster.requested_codes * len(calendar)
            assumed_non_st = requested_code_days - observed_st - observed_non_st
        gate["observed_st_code_days"] = observed_st
        gate["observed_non_st_code_days"] = observed_non_st
        gate["assumed_non_st_code_days"] = assumed_non_st
        gate["touched_observed_non_st_code_days"] = self.stats["st_observed_non_st"]
        gate["touched_assumed_non_st_code_days"] = self.stats["st_assumed_non_st"]
        # 门禁是否阻塞由**口径**决定，不由计数决定：两条分支都没有可验证的全市场面板，
        # 因此正式执行验收恒未通过（计数只用于披露假设规模）。
        gate["blocking"] = True
        return {"states": dict(self.stats), "roster": roster_summary,
                "states_gate": gate, "ex_reference_events": len(self.ex_references)}
