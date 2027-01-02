"""滚动验证原始价执行上下文：ST 名册 + 除权参考价 + 可执行公司行动。

价格基准（D1）：执行价/估值/整手/涨跌停网格全部取原始价 ``Z:/dev/kline/day``。后复权
在「分」网格上量化后与原始价格网格不等价（因子越大网格越细），审计实测 F5 有 356 个
code-day 原始已封板却被放行，因此改用原始价 + 显式 verified_states。

公司行动（D7）：原始价撮合使分红送转成为**必须**入账的项目——送转当日价格腰斩而股数
不变会直接摧毁 NAV。权益来源只有 ``dividend`` 表（``方案进度='3'``），复权因子的观测
跳变 ``m_obs = cum_factor[ex] / cum_factor[上一事件]`` **只用于异常检测，不生成权益**：

- 表内比例与 ``m_obs`` 一致 → 按表内比例入账；
- 不一致（含「重整管理人」等非全体股东分配）→ **隔离**该行并列入
  ``isolated_events``，绝不自动改写为因子反推值。因子反推会把重整/定向分配等
  非全体股东的权益错记到二级市场持仓上，属于凭空生成权益。

送转比例的量化误差口径（review 修正）：``_RATIO_GRID=0.01`` 是唯一能保证
「任意 100 股整数倍持仓 × 比例 = 整数股」的网格，因此保留；但误差上限是
**0.005 比例/股**，即 100 股持仓最多 **0.5 股**（不是旧注释写的 0.005 股），
且随持仓线性放大。本模块因此逐事件报告 ``max_abs_share_error_per_100=0.5``、
``impact_shares_at_100_lot`` 与 ``quantization_note``，并给出合法股数
``floor(持仓 × 表内比例)`` 供复核；引擎侧实际入账数可与该合法数对账。

税务口径（review 修正前的分支二：显式标注，不实现差别化个税）：现金分红按**税前
总额**入账（``pretax``）。本项目未实现股息红利差别化个税（持股 >1 年免税、
1 月–1 年 10%、<1 月 20%），因此 ``raw + 历史交易费用`` **不等于完整税后结果**；
输出里以 ``dividend_tax_status`` / ``tax_completeness`` 显式声明，禁止把结果命名为
「税后」。
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from backtest_core.ext.ashare_ca.ashare_io.raw_execution_states import StRoster, load_st_roster
from backtest_core.ext.ashare_ca.ca_core.corporate_actions import CorporateActionEvent, CorporateActionProvider

__all__ = [
    "ActionBundle",
    "audit_raw_limit_fills",
    "build_execution_calendar",
    "legal_entitlement_shares",
    "load_action_bundle",
    "quantization_share_gap",
    "ratio_float_exactness",
]

# 表内公式与观测跳变的容许差：现金分红只有分位量化误差（实测 p95=0.00086），
# 「重整管理人」伪送转行的偏差 ≥0.49；0.01 是安全分界。超差只隔离，不反推。
_MULTIPLIER_TOLERANCE = 0.01
# 送转比例量化网格：0.01 ⇒ 任意 100 股整数倍持仓得到的送转股均为整数（core 要求）。
# 代价是比例误差 ≤0.005，即 100 股持仓最多 0.5 股误差（随持仓线性放大）。
_RATIO_GRID = 0.01
# 比例误差 ≤0.005/股 → 100 股持仓最多 0.5 股（不是 0.005 股），并随持仓线性放大。
_MAX_ABS_SHARE_ERROR_PER_LOT = (_RATIO_GRID / 2.0) * 100.0  # = 0.5 股/100 股
_QUANTIZATION_NOTE = (
    "比例量化到 0.01：误差上限 0.005 比例/股，100 股持仓最多 0.5 股；"
    "合法股数=floor(登记持仓×表内比例)，引擎入账按 0.01 比例计算，二者需对账"
)


_SQLITE_IN_CHUNK = 30_000 if sqlite3.sqlite_version_info >= (3, 32, 0) else 900
_RAW_PREFETCH_WORKERS = 8


def _to_day(value: Any) -> date:
    number = int(value)
    return date(number // 10000, number // 100 % 100, number % 100)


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
    for offset in range(0, len(wanted), _SQLITE_IN_CHUNK):
        part = wanted[offset:offset + _SQLITE_IN_CHUNK]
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


def _read_raw_series(raw_dir: Path, code: str) -> list[tuple[date, float | None, float | None]] | None:
    """单次读取原始日线为按日期升序的 ``(day, open, close)`` 列表；缺失返回 ``None``。"""
    path = raw_dir / f"{code}.parquet"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    table = pq.read_table(pa.BufferReader(data), columns=["kline_time", "open", "close"])
    if table.num_rows == 0:
        return []
    days = [_day_from_value(value) for value in table.column("kline_time").to_pylist()]
    opens = [_optional_float(value) for value in table.column("open").to_pylist()]
    closes = [_optional_float(value) for value in table.column("close").to_pylist()]
    series = list(zip(days, opens, closes))
    if any(days[i] < days[i - 1] for i in range(1, len(days))):
        series.sort(key=lambda item: item[0])
    return series


def _raw_window_from_series(
    series: list[tuple[date, float | None, float | None]] | None,
    day: date,
) -> tuple[float | None, bool]:
    if not series:
        return None, False
    prev_close: float | None = None
    has_bar = False
    for row_day, open_value, close_value in series:
        if row_day >= day:
            if row_day == day:
                has_bar = bool(open_value is not None and open_value > 0
                               and close_value is not None and close_value > 0)
            break
        if close_value is not None and close_value > 0:
            prev_close = close_value
    return prev_close, has_bar


def _raw_window(raw_dir: Path, code: str, day: date) -> tuple[float | None, bool]:
    """``(前一有效收盘, 当日是否有合法 bar)``；不读未来行。"""
    return _raw_window_from_series(_read_raw_series(raw_dir, code), day)


def _quantize_ratio(value: float) -> float | None:
    """送转比例量化到 0.01（四舍五入）：任意 100 股整数倍持仓得到整数股。

    0.01 是能保证 core「送转股必须为整数」的粗网格；比例误差上限 0.005，
    对应 **100 股持仓最多 0.5 股**（旧注释误写 0.005 股），并随持仓线性放大。
    合法股数是 ``floor(登记持仓 × 表内比例)``；量化的入账比例会让两者出现
    上述量级差异，因此诊断里同时给出误差与影响。
    """
    if value is None or not (value > 0):
        return None
    steps = int(value / _RATIO_GRID + 0.5)
    ratio = steps * _RATIO_GRID
    return round(ratio, 2) if ratio > 0 else None


def legal_entitlement_shares(record_shares: int, ratio: float) -> int:
    """按账户舍入规则计算合法送转股数：``floor(登记持仓 × 比例)``（不足 1 股舍去）。

    送转后持仓不再是 100 的整数倍（如 100 股 10 送 1 变成 110 股），因此不能用
    「持仓恒为 100 整数倍」推导；必须以真实登记股数逐账户计算。
    """
    if record_shares < 0 or ratio < 0:
        raise ValueError("record_shares and ratio must be non-negative")
    return int(record_shares * ratio + 1e-9)


def quantization_share_gap(record_shares: int, table_ratio: float,
                           quantized_ratio: float | None) -> dict[str, float | int | None]:
    """量化比例相对表内比例造成的股数差（正数=量化后多给）。"""
    if quantized_ratio is None:
        return {"record_shares": int(record_shares), "legal_shares": 0,
                "quantized_shares": 0, "gap_shares": None}
    legal = legal_entitlement_shares(record_shares, table_ratio)
    quantized = legal_entitlement_shares(record_shares, quantized_ratio)
    return {"record_shares": int(record_shares), "legal_shares": legal,
            "quantized_shares": quantized, "gap_shares": quantized - legal}


def ratio_float_exactness(ratio: float, *, max_lots: int = 20_000) -> dict[str, Any]:
    """检查 ``比例 × (100·k)`` 在 float64 下是否恒为整数（k=1..max_lots）。

    为什么需要：core 在红股上市日要求 ``shares * shares_per_share`` **精确**为整数
    （``float.is_integer()``），而浮点乘法不保证，例如 ``0.17 * 300 ==
    51.00000000000001``。本函数把这类比例与首个失败手数登记出来，供复核与对账；
    它不改变入账比例，也不生成权益。
    """
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio!r}")
    failing: list[int] = []
    for k in range(1, int(max_lots) + 1):
        shares = 100 * k
        if not (shares * ratio).is_integer():
            failing.append(shares)
            if len(failing) >= 8:
                break
    return {
        "ratio": ratio,
        "max_lots_checked": int(max_lots),
        "float_exact_for_all_checked_lots": not failing,
        "first_failing_lots": failing,
        "note": ("浮点乘法不保证整数股；失败手数的除权事件需在入账前按登记持仓"
                 "重算合法股数"),
    }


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
        code_chunk_index = {code: idx // 400 for idx, code in enumerate(wanted)}
        rows: list[pd.Series] = []
        if wanted:
            cursor = connection.execute(
                "select * from dividend where 除权除息日 between ? and ? "
                "and 方案进度 = '3' order by 除权除息日, id",
                [int(start.strftime("%Y%m%d")), int(end.strftime("%Y%m%d"))],
            )
            col_names = [desc[0] for desc in cursor.description]
            code_col = col_names.index("证券代码")
            by_chunk: dict[int, list[tuple[Any, ...]]] = {}
            for raw_row in cursor:
                chunk_idx = code_chunk_index.get(str(raw_row[code_col]))
                if chunk_idx is not None:
                    by_chunk.setdefault(chunk_idx, []).append(raw_row)
            # 按原 400 代码分片各自建 DataFrame，保持 pandas 列类型推断及 source_snapshot_hash 逐位不变。
            for chunk_idx in sorted(by_chunk):
                frame = pd.DataFrame.from_records(by_chunk[chunk_idx], columns=col_names)
                rows.extend(row for _, row in frame.iterrows())
    finally:
        connection.close()

    # 预取所有需要核验除权参考价的唯一证券原价日线，避免串行 SMB 往返。
    raw_series_cache: dict[str, list[tuple[date, float | None, float | None]] | None] = {}
    if include_corporate_actions and rows:
        needed_codes: set[str] = set()
        for row in rows:
            record = _optional_day(row["股权登记日"])
            ex = _to_day(row["除权除息日"])
            if record is None or record < start or record > ex:
                continue
            cash = float(row["每股派息税前"] or 0.0)
            table_total = float(row["每股送转"] or 0.0)
            if (not cash and not table_total) or (cash and _optional_day(row["派息日"]) is None):
                continue
            code = str(row["证券代码"])
            if (code, ex) in multipliers:
                needed_codes.add(code)
        sorted_needed = sorted(needed_codes)
        if len(sorted_needed) > 1:
            with ThreadPoolExecutor(max_workers=min(_RAW_PREFETCH_WORKERS, len(sorted_needed))) as pool:
                loaded = list(pool.map(lambda c: _read_raw_series(raw, c), sorted_needed))
            raw_series_cache = dict(zip(sorted_needed, loaded))
        elif sorted_needed:
            code = sorted_needed[0]
            raw_series_cache[code] = _read_raw_series(raw, code)

    admitted: list[CorporateActionEvent] = []
    rejected: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    isolated: list[dict[str, Any]] = []
    quantization: list[dict[str, Any]] = []

    def reject(row: Mapping[str, Any], reason: str) -> None:
        reasons[reason] = reasons.get(reason, 0) + 1
        rejected.append({"id": int(row["id"]), "code": str(row["证券代码"]),
                         "ex_date": int(row["除权除息日"]), "reason": reason,
                         "dividend_object": row.get("分红对象"),
                         "table_total": row.get("每股送转"),
                         "cash": row.get("每股派息税前")})

    def isolate(row: Mapping[str, Any], *, observed: float, factor_implied: float,
                table_total: float, prev_close: float) -> None:
        """表内比例与复权跳变矛盾：只记录异常证据，不生成任何权益。"""
        reasons["table_ratio_conflict_isolated"] = reasons.get("table_ratio_conflict_isolated", 0) + 1
        isolated.append({
            "id": int(row["id"]), "code": str(row["证券代码"]),
            "ex_date": _to_day(row["除权除息日"]).isoformat(),
            "dividend_object": row.get("分红对象"),
            "table_total": table_total,
            "cash_pretax_per_share": float(row.get("每股派息税前") or 0.0),
            "observed_multiplier": round(observed, 6),
            "factor_implied_total": round(factor_implied, 6),
            "prev_close": prev_close,
            "isolation_reason": "table_ratio_conflicts_with_factor_jump",
            "action": ("no_entitlement_generated: 复权跳变只作异常检测，"
                       "重整/非全体股东分配需人工复核受益范围"),
        })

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
        if code in raw_series_cache:
            prev_close, has_bar = _raw_window_from_series(raw_series_cache[code], ex)
        else:
            prev_close, has_bar = _raw_window(raw, code, ex)
        if not has_bar:
            reject(row, "ex_date_not_trading")
            continue
        if prev_close is None or prev_close <= 0 or prev_close <= cash:
            reject(row, "prev_close_invalid")
            continue
        # 观测跳变反推送转比例仅用于**校验**：m = prev*(1+r)/(prev-cash) ⇒ r = m*(prev-cash)/prev - 1
        ratio_from_factor = observed * (prev_close - cash) / prev_close - 1.0
        expected = prev_close * (1.0 + table_total) / (prev_close - cash)
        if abs(expected - observed) > _MULTIPLIER_TOLERANCE:
            isolate(row, observed=observed, factor_implied=ratio_from_factor,
                    table_total=table_total, prev_close=prev_close)
            continue
        ratio = table_total
        if ratio and (listing is None or listing < ex):
            reject(row, "listing_date_missing")
            continue
        rounded_ratio = _quantize_ratio(ratio) if ratio else None
        if ratio and rounded_ratio is None:
            reject(row, "share_ratio_below_grid")
            continue
        if rounded_ratio:
            quantization.append({
                "id": int(row["id"]), "code": code, "ex_date": ex.isoformat(),
                "table_ratio": ratio, "quantized_ratio": rounded_ratio,
                "max_abs_share_error_per_100_shares": round(_MAX_ABS_SHARE_ERROR_PER_LOT, 6),
                "float_exactness": ratio_float_exactness(rounded_ratio),
                "quantization_note": _QUANTIZATION_NOTE,
            })
        payload = {str(key): row[key] for key in row.index if key != "_row_hash"}
        admitted.append(CorporateActionEvent(
            event_id=f"dividend:{row['id']}", instrument_id=code,
            kind="capitalization" if rounded_ratio else "cash_dividend",
            source_table="dividend", source_row_id=str(row["id"]),
            source_snapshot_hash=_sha256_text(payload),
            source_version="walkforward_raw_validated_v2",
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
        # 表内比例与复权跳变冲突的事件：只隔离，不生成权益（旧实现会用因子反推替代源记录）。
        "table_ratio_conflicts_isolated": len(isolated),
        "isolated_events": isolated,
        "rejected_events": len(rejected),
        "rejected_reasons": reasons,
        "rejected_sample": rejected[:20],
        "share_ratio_grid": _RATIO_GRID,
        "share_ratio_quantization": {
            "grid": _RATIO_GRID,
            "max_abs_ratio_error": _RATIO_GRID / 2.0,
            "max_abs_share_error_per_100_shares": _MAX_ABS_SHARE_ERROR_PER_LOT,
            "note": _QUANTIZATION_NOTE,
            "events": quantization,
        },
        "dividend_tax_status": "pretax",
        "dividend_tax_policy_implemented": "none（未实现股息红利差别化个税）",
        "tax_completeness": "raw_plus_historical_fees_is_not_complete_after_tax",
        "tax_note": ("现金分红按税前总额入账；持股 >1 年免税、1 月–1 年 10%、<1 月 20% "
                     "的差别化个税未实现，故「原始价 + 历史交易费用」不等于完整税后结果"),
        "corporate_action_tax": "pretax（红利税缺口未计，见审计 D7）",
        "corporate_actions_enabled": include_corporate_actions,
        # 状态源事实：history_status 是异常事件子集（quant 侧 abnormal_mask 过滤后
        # 才落库，无事件日只有 touch 水位行），不是全市场逐日面板。
        "status_source_semantics": "sparse_event_subset_plus_touch_watermark",
        "status_rows_in_window": roster.row_count,
        "status_requested_codes": roster.requested_codes,
        "status_codes_with_rows": len(roster.covered_codes),
        "status_missing_row_meaning": (
            "缺行既可能是当日非 ST，也可能是该 code-day 未查询/未落库；"
            "两者在库内不可区分"),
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
