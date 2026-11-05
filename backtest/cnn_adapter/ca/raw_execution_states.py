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

ST 名册覆盖限制（显式声明，不隐藏）：``history_status`` 是事件子集而非全市场逐日面板，
F5 窗口内仅 303/4,993 只出现过任何一行。但实测三个反向证据支持「名册内 ST 集合完整」：
① 每交易日 ST=1 家数稳定在 76~82；② ST 段内 0 缺口；③ 对全部主板代码按原始价扫描，
「非 ST 却出现 5%~10% 跳空」的 code-day 极少且集中在上市初期。因此
``st_policy="roster"`` 对名册外代码判 ``known=True, st=False``，并把该假设与其校验数字
写入 backtest.json；``st_policy="strict"`` 保留 fail-closed 语义（名册缺日一律 unknown），
换数据集应先跑 strict 或重做校验。
"""

from __future__ import annotations

import sqlite3
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import pandas as pd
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
_HISTORY_CACHE_CODES = 512


def _to_day(value: int) -> date:
    return date(value // 10000, value // 100 % 100, value % 100)


@dataclass(frozen=True)
class StRoster:
    """窗口相关的 ST/停牌记录（含窗口前置历史）。"""

    st_days: Mapping[str, frozenset[date]]
    suspended_days: Mapping[str, frozenset[date]]
    covered_codes: frozenset[str]
    source: str
    row_count: int

    def is_st(self, code: str, day: date, *, policy: str) -> tuple[bool, bool]:
        """返回 ``(st_flag, st_known)``；``policy`` 决定名册缺日是否视为已知非 ST。"""
        if day in self.st_days.get(code, frozenset()):
            return True, True
        if policy == "strict":
            # 名册缺日无法证明「非 ST」，按 unknown 交给 core 拒绝（fail-closed）。
            return False, False
        return False, True


def load_st_roster(
    db_path: str | Path,
    *,
    codes: Collection[str],
    start: date,
    end: date,
    history_days: int = _ROSTER_HISTORY_DAYS,
) -> StRoster:
    """读取窗口及前置历史的 ST/停牌记录；库或表缺失显式失败。"""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"status db missing: {path}")
    lo = int((start - timedelta(days=history_days)).strftime("%Y%m%d"))
    hi = int(end.strftime("%Y%m%d"))
    st_days: dict[str, set[date]] = {}
    suspended: dict[str, set[date]] = {}
    covered: set[str] = set()
    rows = 0
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        wanted = sorted(codes)
        for offset in range(0, len(wanted), 400):
            part = wanted[offset:offset + 400]
            marks = ",".join("?" * len(part))
            cursor = connection.execute(
                "select 证券代码, 交易日期, 是否ST, 是否停牌 from history_status "
                f"where 交易日期 between ? and ? and 证券代码 in ({marks}) "
                "order by 证券代码, 交易日期",
                [lo, hi, *part],
            )
            for code, day_value, st, susp in cursor:
                code = str(code)
                covered.add(code)
                rows += 1
                day = _to_day(int(day_value))
                if int(st or 0) == 1:
                    st_days.setdefault(code, set()).add(day)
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
    ) -> None:
        """``ex_references[(code, ex_date)] = multiplier``（原始前收 ÷ 该值 = 除权参考价）。"""
        if st_policy not in ("roster", "strict"):
            raise ValueError(f"st_policy must be 'roster' or 'strict', got {st_policy!r}")
        if not calendar:
            raise ValueError("calendar must not be empty")
        self.path = Path(raw_market_path)
        self.calendar = tuple(calendar)
        self.roster = roster
        self.st_policy = st_policy
        self.ex_references = dict(ex_references or {})
        self._histories: OrderedDict[str, _RawCodeHistory] = OrderedDict()
        self._states: OrderedDict[str, dict[date, dict[str, Any]]] = OrderedDict()
        self.stats: dict[str, int] = {
            "codes_loaded": 0, "code_days_derived": 0, "st_true": 0, "st_unknown": 0,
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
        source = self.path / f"{code}.parquet" if self.path.is_dir() else self.path
        result = _RawCodeHistory()
        if not source.is_file():
            self.stats["raw_file_missing"] += 1
            return result
        frame = pq.read_table(source, columns=["kline_time", "open", "close"]).to_pandas()
        if frame.empty:
            return result
        frame["day"] = pd.to_datetime(frame["kline_time"]).dt.date
        frame = frame.sort_values("day")
        last_close: float | None = None
        for day, open_value, close_value in zip(frame["day"], frame["open"], frame["close"]):
            open_price = float(open_value) if pd.notna(open_value) else None
            close_price = float(close_value) if pd.notna(close_value) else None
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
        """名册与派生状态诊断（写入 backtest.json 供复核）。"""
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
            })
        return {"states": dict(self.stats), "roster": roster_summary,
                "ex_reference_events": len(self.ex_references)}
