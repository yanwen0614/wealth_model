"""滚动验证原始价执行上下文：ST 名册 + 除权参考价 + 可执行公司行动。

价格基准（D1）：执行价/估值/整手/涨跌停网格全部取原始价 ``Z:/dev/kline/day``。后复权
在「分」网格上量化后与原始价格网格不等价（因子越大网格越细），审计实测 F5 有 356 个
code-day 原始已封板却被放行，因此改用原始价 + 显式 verified_states。

公司行动（D7）：原始价撮合使分红送转成为**必须**入账的项目——送转当日价格腰斩而股数
不变会直接摧毁 NAV。本模块用 ``forward_factor`` 的**观测跳变**作为经济事实来源：

    m_obs = cum_factor[ex] / cum_factor[上一事件]

``m_obs`` 是价格实际跳变的倒数（前收 ÷ 除权参考），与 train parquet 的后复权口径同源。
``dividend`` 表只提供现金金额与日期；若表内比例与 ``m_obs`` 矛盾（例如「重整管理人」
送转行），以 ``m_obs`` 反推送转比例并记录分歧。送转比例量化到 0.01（A 股持仓为 100 股
整数倍，只有 0.01 网格能保证 core 要求的整数股），误差 ≤0.01 股/100 股。

这不是把税收等同零：现金分红按**税前**入账（``pretax``），红利税缺口如实写进诊断，
与审计 D7 的结论一致。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from backtest.cnn_adapter.ca.corporate_actions import CorporateActionEvent, CorporateActionProvider
from backtest.cnn_adapter.ca.raw_execution_states import StRoster, load_st_roster

__all__ = [
    "ActionBundle",
    "audit_raw_limit_fills",
    "build_execution_calendar",
    "load_action_bundle",
]

# 表内公式与观测跳变的容许差：现金分红只有分位量化误差（实测 p95=0.00086），
# 「重整管理人」伪送转行的偏差 ≥0.49；0.01 是安全分界。
_MULTIPLIER_TOLERANCE = 0.01
# 送转比例量化网格：0.01 ⇒ 任意 100 股整数倍持仓得到的送转股均为整数（core 要求）。
_RATIO_GRID = 0.01


def _to_day(value: Any) -> date:
    number = int(value)
    return date(number // 10000, number // 100 % 100, number % 100)


def _optional_day(value: Any) -> date | None:
    """pandas 把 SQL NULL 读成 NaN（float 列），必须显式识别而不是 int(NaN)。"""
    if value is None or pd.isna(value):
        return None
    return _to_day(value)


def _sha256_text(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ActionBundle:
    """一次回测所需的原始价执行上下文。"""

    roster: StRoster | None
    provider: CorporateActionProvider | None
    ex_references: Mapping[tuple[str, date], float]
    diagnostics: Mapping[str, Any]
    events: tuple[CorporateActionEvent, ...] = field(default_factory=tuple)


def _factor_events(
    connection: sqlite3.Connection,
    codes: Collection[str],
    start: date,
    end: date,
) -> dict[tuple[str, date], float]:
    """``(code, ex_date) -> m_obs``；只在 ``[start, end]`` 内产出事件。

    取数必须回溯到该代码**全部**历史因子行：窗口首日附近的事件，其「上一事件」
    可能远早于窗口（实测隔 2~7 年），按时间窗截断会丢掉 ``previous`` 从而漏事件。
    全库 forward_factor 仅 6.2 万行，按代码读取代价可忽略。
    """
    hi = int(end.strftime("%Y%m%d"))
    wanted = sorted(codes)
    by_code: dict[str, list[tuple[date, float]]] = {}
    for offset in range(0, len(wanted), 400):
        part = wanted[offset:offset + 400]
        marks = ",".join("?" * len(part))
        cursor = connection.execute(
            "select 证券代码, 交易日期, cum_factor from forward_factor "
            f"where 交易日期 <= ? and 证券代码 in ({marks}) "
            "order by 证券代码, 交易日期",
            [hi, *part],
        )
        for code, day_value, cum in cursor:
            if cum is None or float(cum) <= 0:
                continue
            by_code.setdefault(str(code), []).append((_to_day(day_value), float(cum)))
    multipliers: dict[tuple[str, date], float] = {}
    for code, series in by_code.items():
        previous: float | None = None
        for day, cum in series:
            if previous is not None and previous > 0 and start <= day <= end:
                multipliers[(code, day)] = cum / previous
            previous = cum
    return multipliers


def _raw_window(raw_dir: Path, code: str, day: date) -> tuple[float | None, bool]:
    """``(前一有效收盘, 当日是否有合法 bar)``；不读未来行。"""
    path = raw_dir / f"{code}.parquet"
    if not path.is_file():
        return None, False
    frame = pq.read_table(path, columns=["kline_time", "open", "close"]).to_pandas()
    if frame.empty:
        return None, False
    frame["day"] = pd.to_datetime(frame["kline_time"]).dt.date
    frame = frame.sort_values("day")
    prev_close: float | None = None
    has_bar = False
    for row_day, open_value, close_value in zip(frame["day"], frame["open"], frame["close"]):
        if row_day >= day:
            if row_day == day:
                has_bar = bool(pd.notna(open_value) and float(open_value) > 0
                               and pd.notna(close_value) and float(close_value) > 0)
            break
        if pd.notna(close_value) and float(close_value) > 0:
            prev_close = float(close_value)
    return prev_close, has_bar


def _quantize_ratio(value: float) -> float | None:
    """送转比例量化到 0.01（四舍五入）：任意 100 股整数倍持仓得到整数股。

    A 股持仓恒为 100 股整数倍，0.01 是能保证 core「送转股必须为整数」的粗网格；
    量化误差 ≤0.005 股/100 股（≤0.005%），远小于 0.01 元价格网格的影响。
    """
    if value is None or not (value > 0):
        return None
    steps = int(value / _RATIO_GRID + 0.5)
    ratio = steps * _RATIO_GRID
    return round(ratio, 2) if ratio > 0 else None


def load_action_bundle(
    *,
    db_path: str | Path,
    raw_dir: str | Path,
    codes: Collection[str],
    start: date,
    end: date,
    include_corporate_actions: bool = True,
) -> ActionBundle:
    """装配原始价执行上下文（名册 + 除权参考 + 已核事件）。"""
    db = Path(db_path)
    raw = Path(raw_dir)
    if not db.is_file():
        raise FileNotFoundError(f"status db missing: {db}")
    if not raw.is_dir():
        raise FileNotFoundError(f"raw market dir missing: {raw}")
    roster = load_st_roster(db, codes=codes, start=start, end=end)
    connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        multipliers = _factor_events(connection, codes, start, end)
        wanted = sorted(codes)
        rows: list[pd.Series] = []
        for offset in range(0, len(wanted), 400):
            part = wanted[offset:offset + 400]
            marks = ",".join("?" * len(part))
            frame = pd.read_sql_query(
                "select * from dividend where 除权除息日 between ? and ? "
                f"and 证券代码 in ({marks}) and 方案进度 = '3' order by 除权除息日, id",
                connection,
                params=[int(start.strftime("%Y%m%d")), int(end.strftime("%Y%m%d")), *part],
            )
            if not frame.empty:
                rows.extend(row for _, row in frame.iterrows())
    finally:
        connection.close()

    admitted: list[CorporateActionEvent] = []
    rejected: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    divergences: list[dict[str, Any]] = []

    def reject(row: Mapping[str, Any], reason: str) -> None:
        reasons[reason] = reasons.get(reason, 0) + 1
        rejected.append({"id": int(row["id"]), "code": str(row["证券代码"]),
                         "ex_date": int(row["除权除息日"]), "reason": reason,
                         "dividend_object": row.get("分红对象"),
                         "table_total": row.get("每股送转"),
                         "cash": row.get("每股派息税前")})

    for row in rows:
        if not include_corporate_actions:
            continue
        code = str(row["证券代码"])
        ex = _to_day(row["除权除息日"])
        record = _optional_day(row["股权登记日"])
        if record is None:
            reject(row, "record_date_missing")
            continue
        if record < start:
            # 账户从锚点日起空仓，登记日早于锚点 ⇒ 除权日必然无持仓，不产生权益。
            reject(row, "record_before_account_start")
            continue
        cash = float(row["每股派息税前"] or 0.0)
        table_total = float(row["每股送转"] or 0.0)
        if not cash and not table_total:
            continue
        pay = _optional_day(row["派息日"])
        listing = _optional_day(row["红股上市日"])
        if cash and pay is None:
            reject(row, "pay_date_missing")
            continue
        if record > ex:
            reject(row, "record_after_ex")
            continue
        observed = multipliers.get((code, ex))
        if observed is None:
            reject(row, "factor_jump_unavailable")
            continue
        prev_close, has_bar = _raw_window(raw, code, ex)
        if not has_bar:
            reject(row, "ex_date_not_trading")
            continue
        if prev_close is None or prev_close <= 0 or prev_close <= cash:
            reject(row, "prev_close_invalid")
            continue
        # 观测跳变反推送转比例：m = prev*(1+r)/(prev-cash) ⇒ r = m*(prev-cash)/prev - 1
        ratio_from_factor = observed * (prev_close - cash) / prev_close - 1.0
        expected = prev_close * (1.0 + table_total) / (prev_close - cash)
        table_consistent = abs(expected - observed) <= _MULTIPLIER_TOLERANCE
        ratio = table_total if table_consistent else max(ratio_from_factor, 0.0)
        if not table_consistent:
            divergences.append({"id": int(row["id"]), "code": code,
                                "ex_date": ex.isoformat(),
                                "dividend_object": row.get("分红对象"),
                                "table_total": table_total,
                                "factor_implied_total": round(ratio_from_factor, 6),
                                "observed_multiplier": round(observed, 6)})
        if ratio and (listing is None or listing < ex):
            reject(row, "listing_date_missing")
            continue
        rounded_ratio = _quantize_ratio(ratio) if ratio else None
        if ratio and rounded_ratio is None:
            reject(row, "share_ratio_below_grid")
            continue
        payload = {str(key): row[key] for key in row.index if key != "_row_hash"}
        admitted.append(CorporateActionEvent(
            event_id=f"dividend:{row['id']}", instrument_id=code,
            kind="capitalization" if rounded_ratio else "cash_dividend",
            source_table="dividend", source_row_id=str(row["id"]),
            source_snapshot_hash=_sha256_text(payload),
            source_version="walkforward_raw_validated_v1",
            record_date=record, ex_date=ex, pay_date=pay, listing_date=listing,
            gross_cash_per_share=cash if cash else None,
            share_ratio=rounded_ratio,
            ratio_denominator=1 if rounded_ratio else None,
            rounding_rule="round_0.01" if rounded_ratio else None,
            announced_date=_optional_day(row["公告日期"]),
        ))

    provider = CorporateActionProvider(tuple(admitted)) if include_corporate_actions else None
    diagnostics = {
        "dividend_rows_in_window": len(rows),
        "factor_jump_events": len(multipliers),
        "admitted_events": len(admitted),
        "admitted_cash_events": sum(1 for e in admitted if e.gross_cash_per_share),
        "admitted_share_events": sum(1 for e in admitted if e.share_ratio),
        "table_ratio_divergences": len(divergences),
        "divergence_sample": divergences[:20],
        "rejected_events": len(rejected),
        "rejected_reasons": reasons,
        "rejected_sample": rejected[:20],
        "share_ratio_grid": _RATIO_GRID,
        "corporate_action_tax": "pretax（红利税缺口未计，见审计 D7）",
        "corporate_actions_enabled": include_corporate_actions,
    }
    return ActionBundle(roster=roster, provider=provider, ex_references=multipliers,
                        diagnostics=diagnostics, events=tuple(admitted))


def build_execution_calendar(
    index_dates: Sequence[Any],
    *,
    signal_start: date,
    signal_end: date,
    buffer_days: int = 3,
) -> tuple[date, ...]:
    """锚点日 + 信号交易日 + 期末 ``buffer_days`` 个交易日。

    锚点日（信号首日之前最后一个交易日）只承载「初始资金」这个账面事实，不出信号；
    期末 buffer 供 E 日之后清仓成交（全跌停时如实留仓，不伪造成交）。
    """
    days = sorted({pd.Timestamp(value).date() for value in index_dates})
    before = [day for day in days if day < signal_start]
    if not before:
        raise ValueError(f"index calendar has no anchor day before {signal_start}")
    after = [day for day in days if day > signal_end]
    if len(after) < buffer_days:
        raise ValueError(f"index calendar has only {len(after)} days after {signal_end}, "
                         f"need {buffer_days}")
    inside = [day for day in days if signal_start <= day <= signal_end]
    return tuple([before[-1], *inside, *after[:buffer_days]])


def audit_raw_limit_fills(
    trades: Sequence[Any],
    *,
    states: Any,
) -> dict[str, Any]:
    """逐笔复核成交是否落在原始价封板开盘日（D5 回归闸门，不依赖引擎内部状态）。"""
    from backtest_core.contracts.enums import Side

    filled = [trade for trade in trades
              if getattr(trade.status, "value", trade.status) in ("filled", "forced_exit")]
    detail: list[dict[str, Any]] = []
    up_buys = down_sells = 0
    for trade in filled:
        state = states.get((trade.instrument_id, trade.execution_time.date()))
        if state is None:
            continue
        if state.get("limit_up"):
            up_buys += int(trade.side is Side.BUY)
        if state.get("limit_down"):
            down_sells += int(trade.side is Side.SELL)
        if (trade.side is Side.BUY and state.get("limit_up")) or (
                trade.side is Side.SELL and state.get("limit_down")):
            detail.append({"date": trade.execution_time.date().isoformat(),
                           "code": trade.instrument_id, "side": trade.side.value,
                           "shares": trade.shares, "price": trade.execution_price,
                           "limit_up": bool(state.get("limit_up")),
                           "limit_down": bool(state.get("limit_down"))})
    return {"filled": len(filled), "illegal_fills": len(detail),
            "limit_up_fills": up_buys, "limit_down_fills": down_sells,
            "detail": detail[:20]}
