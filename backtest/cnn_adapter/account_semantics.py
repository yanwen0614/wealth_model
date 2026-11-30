"""账户收益口径拆解：账面 NAV、已实现损益、现金、未实现资产、陈旧估值与退市/停牌资产。

为什么需要这一层：``total_return`` 用含持仓市值的 NAV 计算，是标准**账面总收益**口径，
本身正确；错误发生在把 NAV 解释成「已全部兑现」，或在跨折重置时把余仓当成下一折现金。
因此这里不提供「收益只认已实现现金」的替代口径，而是把同一账户拆成可审计分项：

- ``nav_total_return``：账面总收益（NAV 口径，正确估值）；
- ``cash_only_total_return``：同一净值基线下的纯现金口径，仅作差额对照，
  **不是**正确估值（期末持仓按零估值）；
- ``realized_pnl``：已平仓损益（逐笔按**快照成本基准**结转、含交易费用、不含现金分红）；
- ``cash_balance`` / ``unrealized_market_value`` / ``unlisted_value``；
- ``stale_marks``：使用非当日价格的持仓（距最后有效收盘的天数）；
- ``delisted_or_suspended``：估值日无有效 bar 的持仓（退市/停牌），单列；
- ``missing_marks``：连历史有效价都没有、被引擎剔除出 NAV 的持仓。

已实现损益为什么从快照成本算而不是重放买卖：送转上市会把股数加到持仓上、现金分红会
改现金，只重放订单会把合法卖出误判为「无持仓卖出」，也会漏掉零成本红股。快照的
``PositionSnapshot.cost`` 是引擎维护的每股均价（含买入费用），因此逐笔
``(成交价 − 卖出前快照成本) × 股数 − 费用`` 与 core ``SellResult.realized_pnl`` 同口径，
且对送转/分红天然免疫。无对应前序快照的卖出单独计数，不静默按 0 成本处理。

估值规则（可审计，不静默）：持仓优先用当日 close；无当日 close 时沿用最近一次有效
mark（引擎 ``last_marks``），并在本模块标注 ``valuation_status="stale_mark"`` 与
``days_stale``。无任何 mark 的持仓引擎会剔除出 NAV 并告警，此处不二次估值。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from backtest_core.contracts.account import AccountSnapshot
from backtest_core.contracts.enums import EventStatus, Side
from backtest_core.contracts.events import TradeEvent

__all__ = ["build_account_semantics", "realized_pnl_from_trades"]

# 陈旧估值回溯上限：退市/长停持仓可能连续数月无 bar，超过上限记 days_stale=None。
DEFAULT_STALE_LOOKBACK = 250
_PRICE_REL_TOLERANCE = 1e-8
_FILLED = frozenset({EventStatus.FILLED, EventStatus.FORCED_EXIT})


@dataclass(frozen=True)
class _ReplayResult:
    realized_pnl: float
    trade_fees: float
    resolved_sells: int
    unresolved_sells: int


def _snapshot_before(
    snapshots: Sequence[AccountSnapshot], day: date,
) -> AccountSnapshot | None:
    """执行日开盘前可见的最近收盘快照（严格早于执行日）。"""
    for snapshot in reversed(snapshots):
        if snapshot.date < day:
            return snapshot
    return None


def realized_pnl_from_trades(
    trades: Sequence[TradeEvent],
    snapshots: Sequence[AccountSnapshot],
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> _ReplayResult:
    """逐笔计算区间已实现损益：``(成交价 − 卖出前快照成本) × 股数 − 费用``。

    ``snapshots`` 必须覆盖卖出日之前的收盘状态（传全历史快照即可；分段时用
    ``start_date`` 过滤报告区间，成本基准仍取真实前序快照）。
    缺前序快照的卖出计入 ``unresolved_sells``，不按 0 成本折算成虚假盈利。
    """
    realized = 0.0
    fees = 0.0
    resolved = 0
    unresolved = 0
    for event in sorted(
        (item for item in trades if item.status in _FILLED),
        key=lambda item: (item.execution_time, item.instrument_id, item.side.value),
    ):
        total_fee = event.commission + event.stamp_tax + event.transfer_fee
        day = event.execution_time.date()
        if start_date is not None and day <= start_date:
            continue
        if end_date is not None and day > end_date:
            continue
        fees += total_fee
        if event.side is not Side.SELL:
            continue
        prior = _snapshot_before(snapshots, day)
        position = None if prior is None else prior.positions.get(event.instrument_id)
        if position is None or position.cost <= 0:
            unresolved += 1
            continue
        realized += (float(event.execution_price or 0.0) - float(position.cost)) * event.shares
        realized -= total_fee
        resolved += 1
    return _ReplayResult(realized_pnl=realized, trade_fees=fees,
                         resolved_sells=resolved, unresolved_sells=unresolved)


def _resolve_mark(
    market: Any, calendar: Sequence[date], code: str, day: date, max_lookback: int,
) -> tuple[float | None, date | None, bool]:
    """回溯最近有效收盘：返回 ``(close, price_date, same_day_bar)``。

    ``same_day_bar`` 表示 ``day`` 当日是否有可交易 bar（无则大概率停牌/退市）。
    """
    bar = market.get_bar(code, day)
    if bar is not None and getattr(bar, "is_trading", False) \
            and bar.close is not None and bar.close > 0:
        return float(bar.close), day, True
    end = None
    for index, item in enumerate(calendar):
        if item == day:
            end = index
            break
    if end is None:
        return None, None, False
    stop = max(0, end - int(max_lookback))
    for index in range(end - 1, stop - 1, -1):
        candidate = calendar[index]
        prior = market.get_bar(code, candidate)
        if prior is not None and getattr(prior, "is_trading", False) \
                and prior.close is not None and prior.close > 0:
            return float(prior.close), candidate, False
    return None, None, False


def _position_detail(
    snapshot: AccountSnapshot,
    *,
    market: Any,
    calendar: Sequence[date] | None,
    max_lookback: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], float]:
    """拆出余仓明细、陈旧估值、退市/停牌资产、缺价剔除项与未实现市值合计。"""
    residual: list[dict[str, Any]] = []
    stale: list[dict[str, Any]] = []
    delisted: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    unrealized = 0.0
    for code in sorted(snapshot.positions):
        position = snapshot.positions[code]
        if position.shares <= 0:
            continue
        market_value = position.market_value
        if market_value is None:
            entry = {
                "code": code, "shares": int(position.shares), "price": None,
                "market_value": None, "pct_of_nav": None,
                "valuation_status": "missing_mark_excluded_from_nav",
                "days_stale": None,
            }
            residual.append(entry)
            missing.append(entry)
            continue
        unrealized += float(market_value)
        price = float(position.price) if position.price is not None else None
        days_stale: int | None = None
        status = "unverified_no_market_provider"
        if market is not None and calendar:
            close, price_date, same_day = _resolve_mark(market, calendar, code, snapshot.date, max_lookback)
            if same_day and close is not None and price is not None \
                    and abs(close - price) <= max(1e-9, _PRICE_REL_TOLERANCE * close):
                status = "same_day_close"
            elif close is not None and price_date is not None:
                status = "stale_mark"
                days_stale = sum(1 for item in calendar if price_date < item <= snapshot.date)
                stale.append({
                    "code": code, "price_used": price, "price_date": price_date.isoformat(),
                    "days_stale": int(days_stale), "market_value": float(market_value),
                })
            else:
                status = "no_price_history"
            if status in ("stale_mark", "no_price_history"):
                delisted.append({
                    "code": code, "shares": int(position.shares),
                    "market_value": float(market_value),
                    "reason": ("price_fallback" if status == "stale_mark"
                               else "no_valid_price_history"),
                    "valuation_status": status, "days_stale": days_stale,
                })
        residual.append({
            "code": code, "shares": int(position.shares), "price": price,
            "market_value": float(market_value),
            "pct_of_nav": float(market_value) / float(snapshot.nav) if snapshot.nav else None,
            "valuation_status": status, "days_stale": days_stale,
        })
    residual.sort(key=lambda item: (-(item["market_value"] or 0.0), item["code"]))
    delisted.sort(key=lambda item: (-item["market_value"], item["code"]))
    return residual, stale, delisted, missing, unrealized


def build_account_semantics(
    snapshots: Sequence[AccountSnapshot],
    *,
    initial_capital: float,
    trades: Sequence[TradeEvent] = (),
    basis_snapshots: Sequence[AccountSnapshot] | None = None,
    market: Any = None,
    calendar: Sequence[date] | None = None,
    max_lookback: int = DEFAULT_STALE_LOOKBACK,
    warnings: Sequence[str] = (),
    label: str = "main",
    segment_start: date | None = None,
    nav_baseline: float | None = None,
) -> dict[str, Any]:
    """账户口径拆解（纯报告，不修改任何估值）。

    ``market`` 提供 ``get_bar(code, day)`` 时用于区分「当日 close」与「沿用陈旧 mark」；
    缺省时陈旧状态记 ``unverified_no_market_provider``，不假装已验证。
    ``segment_start``（不含）只影响已实现损益的报告区间；``basis_snapshots`` 传全历史
    快照，使分段账户仍能取到真实卖出前成本。
    ``nav_baseline`` 用于分段账户（如缓冲期）：段首账面 NAV 不是 ``initial_capital``。
    ``cash_only_total_return`` 的分母始终取**同一净值基线**——它回答「若期末持仓按零
    估值会怎样」，因此不能用期末现金除以段首现金（段首现金可能只是零钱）。
    """
    if not snapshots:
        return {"label": label, "basis": "nav_marked", "valuation_policy": "no_snapshots",
                "note": "无账户快照，无法拆解收益口径"}
    last = snapshots[-1]
    nav_start = float(initial_capital if nav_baseline is None else nav_baseline)
    nav_return = float(last.nav) / nav_start - 1.0
    cash_return = float(last.cash) / nav_start - 1.0
    history = tuple(basis_snapshots) if basis_snapshots is not None else tuple(snapshots)
    replay = realized_pnl_from_trades(
        trades, history, start_date=segment_start, end_date=last.date,
    )
    residual, stale, delisted, missing, unrealized = _position_detail(
        last, market=market, calendar=calendar, max_lookback=max_lookback,
    )
    return {
        "label": label,
        "basis": "nav_marked",
        "valuation_policy": "same_day_close_else_last_valid_mark",
        "valuation_note": ("NAV 含未实现持仓市值，是正确账面总收益；"
                           "cash_only_total_return 是同一基线下的零估值对照，不是正确估值"),
        "start_date": snapshots[0].date.isoformat(),
        "end_date": last.date.isoformat(),
        "initial_capital": float(initial_capital),
        "nav_baseline": nav_start,
        "segment_start": None if segment_start is None else segment_start.isoformat(),
        "nav": float(last.nav),
        "nav_total_return": nav_return,
        "cash_only_total_return": cash_return,
        "book_vs_cash_gap_pp": (nav_return - cash_return) * 100.0,
        "realized_pnl": replay.realized_pnl,
        "trade_fees": replay.trade_fees,
        "realized_pnl_method": "per_sell_price_minus_prior_snapshot_cost_times_shares_minus_fees",
        "realized_sells_resolved": replay.resolved_sells,
        "realized_sells_unresolved": replay.unresolved_sells,
        "cash_balance": float(last.cash),
        "unrealized_market_value": unrealized,
        "unlisted_value": float(
            sum(float(item.market_value) for item in last.unlisted_entitlements.values())
        ),
        "receivables_value": float(last.receivables_value),
        "gross_cash_dividends_paid": float(last.gross_cash_dividends_paid),
        "withheld_cash_dividends_paid": float(last.withheld_cash_dividends_paid),
        "residual_positions": residual,
        "residual_count": sum(1 for item in residual if item["shares"] > 0),
        "residual_total_market_value": float(unrealized),
        "residual_pct_of_nav": float(unrealized) / float(last.nav) if last.nav else 0.0,
        "stale_marks": stale,
        "stale_mark_count": len(stale),
        "delisted_or_suspended": delisted,
        "delisted_or_suspended_count": len(delisted),
        "missing_marks": missing,
        "nav_excluded_position_warnings": sum(
            1 for item in warnings if "excluded from NAV" in item
        ),
        "residual_is_cash": False,
    }
