"""F1 单折执行路径归因：固定同一份预测，只变执行/费用口径。

三组对照（同一 ``preds.npz``、同一 seed、同一测试窗）：

- ``A``：原始价 + 历史费率（当前 D0 口径，复算基准）
- ``B``：原始价 + 静态费率（隔离费用策略）
- ``C``：后复权 + 静态费率（旧执行链路，仅机制对照；**不叠加 raw 权益账务**）
- ``D``：后复权 + 历史费率（补充正交格，用于把价格轴与费用轴分开）
- ``E``：后复权 + 静态费率 + 期末仅估值不清仓（补充格，隔离「清算策略」）

C 组按 ``price_basis=adjusted`` 走旧的 train parquet 链路：没有原始价执行上下文，
也就没有 ST 名册、涨跌停状态与公司行动账务。复权价已隐含分红送转，因此 C 组
不得再叠加任何 raw 权益，否则重复计权。D 组与 C 同链路，只换费用解析方式。
E 组与 C 同链路，只把 ``final_liquidation`` 从 ``force`` 改成 ``mark``。

只做第一层（执行路径），不训练、不写 data/training/config。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from backtest_core.contracts.config import ExecutionConfig

from backtest.engine import benchmark_index_nav, nav_metrics
from scripts.research.neighborhood_validation import INITIAL_CAPITAL, load_index, slice_window
from scripts.research.walkforward_eval import (
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_POSIX,
    DEFAULT_INDEX_DIR_WIN,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    MAX_HOLDINGS,
    PRIMARY_TARGET,
    TERMINAL_BUFFER_DAYS,
    _run_fold_backtest,
    annualized_from_total_return,
    benchmark_window,
    build_fold_execution_context,
    declared_aligned_annual,
)
from scripts.research.walkforward_folds import get_fold
from scripts.run_backtest import load_preds

__all__ = ["GROUP_SPECS", "attribute_fold", "main"]

FOLD = "F1"
# ``context`` 走原始价执行链路；False 走旧后复权链路（不接受 raw 权益）。
# A/B/C 是任务指定的三组；D/E/H 补齐剩余可执行格。
# 原始价链路的 ``final_liquidation`` 由 ``validate_terminal_execution`` 硬性要求
# ``mark``（期末 buffer 负责清仓），因此该链路不存在 ``force`` 格，价格轴与清算轴
# 无法完全正交 —— 这一点必须写在结论里，不能假装是纯价格效应。
GROUP_SPECS: dict[str, dict[str, Any]] = {
    "A": {"price_basis": "raw", "fee_mode": "historical", "context": True,
          "final_liquidation": "mark", "role": "current D0 baseline"},
    "B": {"price_basis": "raw", "fee_mode": "static", "context": True,
          "final_liquidation": "mark", "role": "fee isolation"},
    "C": {"price_basis": "adjusted", "fee_mode": "static", "context": False,
          "final_liquidation": "force", "role": "old chain mechanism control"},
    "D": {"price_basis": "adjusted", "fee_mode": "historical", "context": False,
          "final_liquidation": "force", "role": "fee axis on old chain"},
    "E": {"price_basis": "adjusted", "fee_mode": "static", "context": False,
          "final_liquidation": "mark", "role": "liquidation axis on old chain"},
    "H": {"price_basis": "adjusted", "fee_mode": "historical", "context": False,
          "final_liquidation": "mark", "role": "adjusted/historical/mark corner"},
}

# 每组对照回答什么问题；顺序即报告顺序。括号内写明被固定的另外两轴。
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("A", "B", "费用 historical→static（raw/mark 固定）"),
    ("C", "E", "清算 force→mark（adjusted/static 固定）"),
    ("C", "D", "费用 static→historical（adjusted/force 固定）"),
    ("E", "H", "费用 static→historical（adjusted/mark 固定）"),
    ("B", "E", "价格 raw→adjusted（static/mark 固定，两轴唯一正交格）"),
    ("A", "H", "价格 raw→adjusted（historical/mark 固定）"),
    ("B", "C", "任务指定机制对照（价格 + 清算同时变）"),
    ("A", "C", "整条旧链路对照（任务指定 A vs C）"),
)

_FILLED = frozenset({"filled", "forced_exit"})
_REJECT_PRIORITY = (
    "limit_up", "limit_down", "suspended", "missing_price", "locked_position",
    "zero_lot", "insufficient_cash", "capacity_exceeded", "no_next_trading_day",
)


def _status(trade: Any) -> str:
    return str(getattr(trade.status, "value", trade.status))


def _reason(trade: Any) -> str | None:
    value = getattr(trade, "reason", None)
    return None if value is None else str(getattr(value, "value", value))


def _side(trade: Any) -> str:
    return str(getattr(trade.side, "value", trade.side))


def _split_window(outcome: Any, evaluation_end: date | None) -> tuple[list[Any], list[Any]]:
    """切出「主评估段」快照与成交：原始价链路要剔除锚点日与期末 buffer。"""
    provenance = outcome.provenance
    anchor = provenance.get("anchor_date")
    anchor_day = date.fromisoformat(anchor) if anchor else None
    snapshots = [
        snap for snap in outcome.result.account_snapshots
        if (anchor_day is None or snap.date > anchor_day)
        and (evaluation_end is None or snap.date <= evaluation_end)
    ]
    trades = [
        trade for trade in outcome.result.trades
        if evaluation_end is None or trade.execution_time.date() <= evaluation_end
    ]
    return snapshots, trades


def _nav_path(group: Mapping[str, Any]) -> dict[str, float]:
    """按交易日给出 NAV（首日 = 100 万初始资金，其后为收盘市值）。"""
    path = {"__initial__": INITIAL_CAPITAL}
    for day in group["days"]:
        path[day] = float(group["snapshots"][day].nav)
    return path


def _path_analysis(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """同一信号、同一交易日的两条 NAV 路径：分叉起点、逐月缺口、终值缺口。

    「首日缺口」是建仓执行差异（价格口径/整手/涨停放行），其后为路径累积
    （持仓不同 → 后续换手、费用、分红暴露都不同）。
    """
    left_days = list(left["days"])
    right_days = list(right["days"])
    shared = [day for day in left_days if day in set(right_days)]
    if not shared:
        return {"shared_days": 0}
    left_nav = _nav_path(left)
    right_nav = _nav_path(right)
    first_day = shared[0]
    gaps = {day: left_nav[day] - right_nav[day] for day in shared}
    first_nonzero = next((day for day in shared if abs(gaps[day]) > 1e-6), None)
    month_end: dict[str, float] = {}
    for day in shared:
        month_end[day[:7]] = gaps[day]

    def _ret(nav: Mapping[str, float], day: str) -> float:
        return float(nav[day] / INITIAL_CAPITAL - 1.0)

    split_day = first_nonzero or first_day
    return {
        "shared_days": len(shared),
        "left_days": len(left_days),
        "right_days": len(right_days),
        "first_shared_day": first_day,
        "first_nonzero_gap_day": first_nonzero,
        # 首日建仓差异（价格口径 → 整手 → 现金残差）
        "first_gap_pct": float(gaps[split_day] / INITIAL_CAPITAL),
        # 建仓之后的路径累积（持仓不同 → 后续换手/费用/分红暴露不同）
        "gap_after_first_day_pct": float(
            (gaps[shared[-1]] - gaps[split_day]) / INITIAL_CAPITAL),
        "end_gap_pct": float(gaps[shared[-1]] / INITIAL_CAPITAL),
        "left_end_return": _ret(left_nav, shared[-1]),
        "right_end_return": _ret(right_nav, shared[-1]),
        "return_gap_pp": float((_ret(left_nav, shared[-1])
                                - _ret(right_nav, shared[-1])) * 100.0),
        "month_end_gap_pct": {month: float(value / INITIAL_CAPITAL)
                              for month, value in sorted(month_end.items())},
    }


def _corporate_action_accounting(provider: Any, snapshots: Mapping[str, Any]) -> dict[str, Any]:
    """按组实际持仓核查权益是否真的落到账上。

    现金分红归**股权登记日**收盘持仓，送转归除权日持仓。只有当日确实持有的代码
    才算该组暴露；否则事件存在但账户未参与，收益差中公司行动贡献为 0。
    """
    if provider is None:
        return {"applicable": False}
    shares_on = {
        day: {code: int(position.shares)
              for code, position in snap.positions.items() if position.shares > 0}
        for day, snap in snapshots.items()
    }
    cash_events: list[dict[str, Any]] = []
    share_events: list[dict[str, Any]] = []
    for event in provider.events:
        code = event.instrument_id
        record_key = (event.record_date or event.ex_date).isoformat()
        ex_key = event.ex_date.isoformat()
        held_record = shares_on.get(record_key, {}).get(code, 0)
        held_ex = shares_on.get(ex_key, {}).get(code, 0)
        if event.kind == "cash_dividend" and held_record > 0:
            cash_events.append({
                "event_id": event.event_id, "code": code,
                "record_date": record_key, "ex_date": ex_key,
                "shares_on_record_date": held_record,
                "gross_cash_per_share": event.gross_cash_per_share,
                "gross_cash_amount": float(
                    held_record * float(event.gross_cash_per_share or 0.0)),
            })
        if event.kind in ("bonus", "capitalization") and held_ex > 0:
            share_events.append({
                "event_id": event.event_id, "code": code, "ex_date": ex_key,
                "shares_on_ex_date": held_ex,
                "share_ratio": event.share_ratio,
            })
    return {
        "applicable": True,
        "admitted_event_count": len(provider.events),
        "cash_event_count": len(cash_events),
        "share_event_count": len(share_events),
        "cash_events": cash_events,
        "share_events": share_events,
    }


def _daily_attribution(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """把两组 NAV 的逐日收益差拆成「持仓选择」「权重」「同一标的收益差」。

    用前一日收盘持仓权重与当日价格变动解释账面收益；开盘成交造成的日内收益
    落在残差里（工具不重建盘中路径，残差显式保留而不硬分摊）。
    """
    shared = [day for day in left["days"] if day in set(right["days"])]
    if len(shared) < 2:
        return {"shared_days": len(shared)}
    left_nav = _nav_path(left)
    right_nav = _nav_path(right)
    selection = same_name = 0.0
    daily_gap: list[dict[str, Any]] = []
    for prev, day in zip(shared, shared[1:]):
        lh = left["holdings_by_day"].get(prev, {})
        rh = right["holdings_by_day"].get(prev, {})
        lp = left["px_by_day"]
        rp = right["px_by_day"]
        lnav, rnav = left_nav[prev], right_nav[prev]
        lw = {code: shares * lp[prev][code] / lnav
              for code, shares in lh.items() if code in lp.get(prev, {})}
        rw = {code: shares * rp[prev][code] / rnav
              for code, shares in rh.items() if code in rp.get(prev, {})}
        codes = set(lw) | set(rw)
        day_sel = day_same = 0.0
        for code in codes:
            l_has = code in lp.get(day, {}) and code in lp.get(prev, {})
            r_has = code in rp.get(day, {}) and code in rp.get(prev, {})
            lr = lp[day][code] / lp[prev][code] - 1.0 if l_has else None
            rr = rp[day][code] / rp[prev][code] - 1.0 if r_has else None
            wl, wr = lw.get(code, 0.0), rw.get(code, 0.0)
            if lr is None and rr is None:
                continue
            if lr is None:
                # 只有右组持有：全部归持仓选择（左组权重 0）
                day_sel -= wr * rr
                continue
            if rr is None:
                day_sel += wl * lr
                continue
            # 双侧都持有：权重差归选择，权重均值 × 收益差归同名收益差
            day_sel += (wl - wr) * (lr + rr) / 2.0
            day_same += ((wl + wr) / 2.0) * (lr - rr)
        actual = (left_nav[day] / lnav) - (right_nav[day] / rnav)
        explained = day_sel + day_same
        selection += day_sel
        same_name += day_same
        daily_gap.append({
            "date": day, "actual": actual, "selection": day_sel,
            "same_name": day_same, "residual": actual - explained,
            "overlap": len(set(lw) & set(rw)),
            "left_names": len(lw), "right_names": len(rw),
        })
    total_actual = sum(item["actual"] for item in daily_gap)
    top = sorted(daily_gap, key=lambda item: -abs(item["actual"]))[:10]
    return {
        "shared_days": len(shared),
        "cumulative_actual_gap": total_actual,
        "selection_total": selection,
        "same_name_total": same_name,
        "residual_total": total_actual - selection - same_name,
        "mean_overlap_names": float(np.mean([item["overlap"] for item in daily_gap])),
        "mean_left_names": float(np.mean([item["left_names"] for item in daily_gap])),
        "mean_right_names": float(np.mean([item["right_names"] for item in daily_gap])),
        "top_days": top,
    }


def _audit_illegal_fills(group: Mapping[str, Any], states: Any | None) -> dict[str, Any]:
    """用原始价交易状态复核成交：封板买入/封板卖出/停牌成交都算违规。

    A/B 组本身就跑在原始状态上，本审计是自证；C–H 组跑在复权链路上，
    本审计检查其是否真的「封板放行」。
    """
    if states is None:
        return {"applicable": False}
    limit_up_buys = limit_down_sells = suspended_fills = 0
    unknown_state = 0
    details: list[dict[str, Any]] = []
    for day, fills in group["fills_by_day"].items():
        for fill in fills:
            state = states.get((fill["code"], date.fromisoformat(day)))
            if state is None:
                unknown_state += 1
                continue
            if fill["side"] == "buy" and state.get("limit_up"):
                limit_up_buys += 1
                details.append({**fill, "date": day, "violation": "limit_up_buy"})
            if fill["side"] == "sell" and state.get("limit_down"):
                limit_down_sells += 1
                details.append({**fill, "date": day, "violation": "limit_down_sell"})
            if state.get("suspended"):
                suspended_fills += 1
                details.append({**fill, "date": day, "violation": "suspended_fill"})
    return {
        "applicable": True,
        "limit_up_buys": limit_up_buys,
        "limit_down_sells": limit_down_sells,
        "suspended_fills": suspended_fills,
        "state_unknown_fills": unknown_state,
        "details": details,
    }


def _deployment(group: Mapping[str, Any]) -> dict[str, Any]:
    """资金投放节奏：首日与前期现金比，衡量整手取整造成的空仓。"""
    snapshots = [group["snapshots"][day] for day in group["days"] if day in group["snapshots"]]
    ratios = [float(snap.cash / snap.nav) for snap in snapshots if snap.nav > 0]
    # 「首日」= 第一笔成交日（信号首日的次日开盘）
    fill_days = sorted(group["fills_by_day"])
    first_fill_day = fill_days[0] if fill_days else None
    first_fill_ratio = None
    if first_fill_day in group["snapshots"]:
        snap = group["snapshots"][first_fill_day]
        first_fill_ratio = float(snap.cash / snap.nav) if snap.nav > 0 else None
    return {
        "first_fill_day": first_fill_day,
        "first_fill_cash_ratio": first_fill_ratio,
        "avg_cash_ratio_first_20_days": (
            float(np.mean(ratios[:20])) if ratios else 0.0),
        "days_cash_above_10pct": int(sum(1 for value in ratios if value > 0.10)),
        "days_with_zero_positions": int(sum(
            1 for day in group["days"]
            if not group["holdings_by_day"].get(day))),
    }


def _extract_group(outcome: Any, evaluation_end: date | None) -> dict[str, Any]:
    snapshots, trades = _split_window(outcome, evaluation_end)
    days = [snap.date.isoformat() for snap in snapshots]

    fills_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejects_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reject_counter: Counter[str] = Counter()
    fee_totals = {"commission": 0.0, "stamp_tax": 0.0, "transfer_fee": 0.0,
                  "slippage_cost": 0.0}
    fee_by_day: dict[str, float] = defaultdict(float)
    fill_count = 0
    lot_violations = 0
    for trade in trades:
        day = trade.execution_time.date().isoformat()
        status = _status(trade)
        reason = _reason(trade)
        fees = (float(trade.commission) + float(trade.stamp_tax)
                + float(trade.transfer_fee) + float(trade.slippage_cost))
        fee_by_day[day] += fees
        if status in _FILLED:
            fill_count += 1
            if trade.shares % 100 != 0:
                lot_violations += 1
            for key in fee_totals:
                fee_totals[key] += float(getattr(trade, key))
            fills_by_day[day].append({
                "code": trade.instrument_id, "side": _side(trade),
                "shares": int(trade.shares), "amount": float(trade.amount),
                "price": None if trade.execution_price is None
                else float(trade.execution_price),
                "fees": fees, "status": status,
            })
        else:
            key = reason or status
            reject_counter[key] += 1
            rejects_by_day[day].append({
                "code": trade.instrument_id, "side": _side(trade),
                "status": status, "reason": reason,
            })

    holdings = [sum(1 for position in snap.positions.values() if position.shares > 0)
                for snap in snapshots]
    cash_ratios = [float(snap.cash / snap.nav) for snap in snapshots if snap.nav > 0]
    invested_ratios = [
        float(sum(float(position.market_value or 0.0) for position in snap.positions.values())
              / snap.nav) for snap in snapshots if snap.nav > 0
    ]
    holdings_by_day = {
        snap.date.isoformat(): {
            code: int(position.shares)
            for code, position in sorted(snap.positions.items()) if position.shares > 0
        } for snap in snapshots
    }
    # 逐日逐股 mark 价，用于把 NAV 缺口拆成「共同持仓权重差」与「标的差异」。
    prices_by_day = {
        snap.date.isoformat(): {
            code: float(position.price)
            for code, position in sorted(snap.positions.items())
            if position.shares > 0 and position.price is not None
        } for snap in snapshots
    }
    semantics = dict(outcome.account_semantics or {})
    evaluation = dict(outcome.account_evaluation)
    dividends_paid = 0.0
    withheld_paid = 0.0
    if snapshots:
        dividends_paid = float(snapshots[-1].gross_cash_dividends_paid)
        withheld_paid = float(snapshots[-1].withheld_cash_dividends_paid)

    return {
        "days": days,
        "periods": max(len(days) - 1, 0),
        "snapshots": {snap.date.isoformat(): snap for snap in snapshots},
        "fills_by_day": dict(fills_by_day),
        "rejects_by_day": dict(rejects_by_day),
        "reject_counts": dict(sorted(reject_counter.items())),
        "reject_total": int(sum(reject_counter.values())),
        "fill_count": fill_count,
        "lot_violations": lot_violations,
        "fee_totals": fee_totals,
        "fees_total": float(sum(fee_totals.values())),
        "fee_by_day": dict(fee_by_day),
        "avg_holdings": float(np.mean(holdings)) if holdings else 0.0,
        "peak_holdings": int(max(holdings) if holdings else 0),
        "holdings_by_day": holdings_by_day,
        "px_by_day": prices_by_day,
        "skipped_counts": dict(outcome.result.skipped_counts or {}),
        "warnings": list(outcome.result.warnings or ()),
        "avg_cash_ratio": float(np.mean(cash_ratios)) if cash_ratios else 0.0,
        "avg_invested_ratio": float(np.mean(invested_ratios)) if invested_ratios else 0.0,
        "max_cash_ratio": float(max(cash_ratios)) if cash_ratios else 0.0,
        "div_gross_paid": dividends_paid,
        "div_withheld_paid": withheld_paid,
        "evaluation": evaluation,
        "semantics": semantics,
        "provenance": dict(outcome.provenance),
        "config_hash": outcome.config_hash,
        "outcome": outcome,
    }


def _nav_series(group: Mapping[str, Any]) -> tuple[list[float], list[str]]:
    navs = [INITIAL_CAPITAL] + [
        float(group["snapshots"][day].nav) for day in group["days"]]
    return navs, list(group["days"])


def _total_return(group: Mapping[str, Any]) -> float:
    navs, _ = _nav_series(group)
    return float(navs[-1] / navs[0] - 1.0)


def _first_divergence(left: Mapping[str, Any], right: Mapping[str, Any],
                      key: str) -> dict[str, Any] | None:
    """按日比较成交（``key='fills'``）或费用（``key='fees'``）的最早分叉日。"""
    all_days = sorted(set(left["days"]) | set(right["days"]))
    for day in all_days:
        if key == "fees":
            lhs = left["fee_by_day"].get(day, 0.0)
            rhs = right["fee_by_day"].get(day, 0.0)
            if abs(lhs - rhs) > 1e-9:
                return {"date": day, "left": lhs, "right": rhs}
            continue
        lhs = sorted((item["code"], item["side"], item["shares"], round(item["amount"], 6))
                     for item in left["fills_by_day"].get(day, []))
        rhs = sorted((item["code"], item["side"], item["shares"], round(item["amount"], 6))
                     for item in right["fills_by_day"].get(day, []))
        if lhs != rhs:
            return {"date": day, "left": lhs, "right": rhs}
    return None


def _day_detail(group: Mapping[str, Any], day: str,
                states: Any | None = None) -> dict[str, Any]:
    snap = group["snapshots"].get(day)
    not_multiple = 0
    positions = []
    if snap is not None:
        for code, position in sorted(snap.positions.items()):
            if position.shares <= 0:
                continue
            if position.shares % 100 != 0:
                not_multiple += 1
            state = None if states is None else states.get((code, snap.date))
            positions.append({
                "code": code, "shares": int(position.shares),
                "price": None if position.price is None else float(position.price),
                "market_value": None if position.market_value is None
                else float(position.market_value),
                "cost": float(position.cost),
                "limit_up": None if state is None else bool(state.get("limit_up")),
                "limit_down": None if state is None else bool(state.get("limit_down")),
                "suspended": None if state is None else bool(state.get("suspended")),
            })
    return {
        "date": day,
        "cash": None if snap is None else float(snap.cash),
        "nav": None if snap is None else float(snap.nav),
        "positions": positions,
        "holding_count": len(positions),
        "shares_not_lot_multiple": not_multiple,
        "fees": group["fee_by_day"].get(day, 0.0),
        "fills": group["fills_by_day"].get(day, []),
        "rejects": group["rejects_by_day"].get(day, []),
    }


def _isolated_conflict_exposure(context: Any, snapshots: Mapping[str, Any]) -> dict[str, Any]:
    """检查被隔离的权益冲突事件是否真的涉及期末前持仓（暴露即风险）。"""
    if context is None:
        return {"applicable": False}
    actions = dict(context.diagnostics.get("actions") or {})
    isolated = actions.get("isolated_events") or []
    held_by_day: dict[str, set[str]] = defaultdict(set)
    for day, snap in snapshots.items():
        for code, position in snap.positions.items():
            if position.shares > 0:
                held_by_day[code].add(day)
    rows = []
    for event in isolated:
        code = event.get("code")
        ex_date = event.get("ex_date")
        held_days = sorted(held_by_day.get(code, set()))
        if not held_days:
            rows.append({"code": code, "ex_date": ex_date, "held_any_day": False})
            continue
        exposed = ex_date in held_days or any(day >= ex_date for day in held_days)
        rows.append({
            "code": code, "ex_date": ex_date, "held_any_day": True,
            "held_on_ex_date": ex_date in held_days,
            "exposed_after_event": exposed,
            "first_held_day": held_days[0], "last_held_day": held_days[-1],
        })
    return {
        "applicable": True,
        "isolated_count": len(isolated),
        "exposed_count": sum(1 for row in rows if row.get("exposed_after_event")),
        "held_on_ex_date_count": sum(1 for row in rows if row.get("held_on_ex_date")),
        "rows": rows,
    }


def attribute_fold(*, parquet: str, preds_path: str, out: str,
                   index_dir: str | None = None,
                   raw_market_dir: str = DEFAULT_RAW_MARKET_DIR,
                   status_db: str = DEFAULT_STATUS_DB,
                   fold_name: str = FOLD) -> dict[str, Any]:
    fold = get_fold(fold_name)
    preds = load_preds(preds_path)
    cache, days = slice_window(preds, fold.test_start, fold.test_end)
    resolved_index_dir = index_dir or (
        DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX)
    index_dates, index_close = load_index(resolved_index_dir, DEFAULT_BENCHMARK)
    bench_declared = benchmark_window(index_dates, index_close,
                                      fold.test_start, fold.test_end)
    bench_actual = benchmark_window(index_dates, index_close,
                                    str(days[0]), str(days[-1]))
    print(f"[{fold.name}] 信号 {len(days)} 天 {days[0]}~{days[-1]} | "
          f"声明窗基准 {bench_declared['cumulative']:+.4%} | "
          f"实际窗基准 {bench_actual['cumulative']:+.4%}", flush=True)

    context = None
    # 两种价格链路各自建一次上下文/校准，且都只跑主参数点 100/500。
    print("[context] 构造原始价执行上下文（日历 + 名册 + 公司行动）...", flush=True)
    context = build_fold_execution_context(
        cache, fold_name=fold.name, index_dates=index_dates,
        raw_market_dir=raw_market_dir, status_db=status_db,
        st_policy="roster", corporate_actions=True,
    )
    actions = dict(context.diagnostics.get("actions") or {})

    groups: dict[str, dict[str, Any]] = {}
    for name, spec in GROUP_SPECS.items():
        liquidation = spec.get("final_liquidation", "mark")
        print(f"[{name}] price_basis={spec['price_basis']} fee_mode={spec['fee_mode']} "
              f"context={spec['context']} liquidation={liquidation} | {spec['role']}",
              flush=True)
        extra: dict[str, Any] = {}
        group_context = context if spec["context"] else None
        if group_context is not None:
            # 原始价链路的 ExecutionConfig 挂在上下文里，按组替换而不是重复传参。
            group_context = replace(
                group_context,
                execution_config=ExecutionConfig(final_liquidation=liquidation))
        else:
            extra["execution_config"] = ExecutionConfig(final_liquidation=liquidation)
        outcome = _run_fold_backtest(
            cache, parquet=parquet, mode="target",
            context=group_context,
            raw_market_dir=raw_market_dir, fee_mode=spec["fee_mode"],
            target_size=PRIMARY_TARGET[0], sell_buffer=PRIMARY_TARGET[1],
            **extra,
        )
        evaluation_end = outcome.evaluation_date
        groups[name] = _extract_group(outcome, evaluation_end)
        groups[name]["price_basis"] = spec["price_basis"]
        groups[name]["fee_mode"] = spec["fee_mode"]
        groups[name]["context"] = spec["context"]
        groups[name]["final_liquidation"] = liquidation
        groups[name]["role"] = spec["role"]
        total = _total_return(groups[name])
        print(f"  [{name}] 累计={total:+.4%} "
              f"年化={annualized_from_total_return(total, groups[name]['periods']):+.4%} "
              f"成交={groups[name]['fill_count']} 拒单={groups[name]['reject_total']} "
              f"费用={groups[name]['fees_total']:.2f}", flush=True)

    bench_cum_same_window = bench_actual["cumulative"]
    bench_cum_declared = bench_declared["cumulative"]

    summary: dict[str, Any] = {}
    for name, group in groups.items():
        total = _total_return(group)
        periods = group["periods"]
        annual = annualized_from_total_return(total, periods)
        aligned = declared_aligned_annual(total, bench_declared)
        semantics = group["semantics"]
        evaluation = group["evaluation"]
        # 公司行动只在原始价链路入账；后复权链路的价格已隐含权益变动。
        action_accounting = (
            _corporate_action_accounting(context.actions, group["snapshots"])
            if group["context"] else {"applicable": False})
        illegal_fills = _audit_illegal_fills(group, context.states)
        deployment = _deployment(group)
        summary[name] = {
            "price_basis": group["price_basis"],
            "fee_mode": group["fee_mode"],
            "context": group["context"],
            "final_liquidation": group["final_liquidation"],
            "role": group["role"],
            "start": group["days"][0] if group["days"] else None,
            "end": group["days"][-1] if group["days"] else None,
            "periods": periods,
            "nav_total_return": float(semantics.get("nav_total_return", total)),
            "cash_only_total_return": float(semantics.get("cash_only_total_return", 0.0)),
            "realized_pnl": float(semantics.get("realized_pnl", 0.0)),
            "unrealized_market_value": float(
                semantics.get("unrealized_market_value", 0.0)),
            "cash_balance": float(semantics.get("cash_balance", 0.0)),
            "book_vs_cash_gap_pp": float(semantics.get("book_vs_cash_gap_pp", 0.0)),
            "annualized_return": annual,
            "annualized_return_aligned": aligned,
            "excess_declared": annual - float(bench_declared["annual"]),
            "excess_align": aligned - float(bench_declared["annual"]),
            "total_return": total,
            "cumulative_excess_same_window": total - bench_cum_same_window,
            "cumulative_excess_declared": total - bench_cum_declared,
            "turnover": float(evaluation.get("turnover", 0.0)),
            "sharpe": float(evaluation.get("sharpe", 0.0)),
            "max_drawdown": float(evaluation.get("max_drawdown", 0.0)),
            "fill_count": group["fill_count"],
            "reject_counts": group["reject_counts"],
            "reject_total": group["reject_total"],
            "avg_holdings": group["avg_holdings"],
            "peak_holdings": group["peak_holdings"],
            "avg_cash_ratio": group["avg_cash_ratio"],
            "avg_invested_ratio": group["avg_invested_ratio"],
            "max_cash_ratio": group["max_cash_ratio"],
            "lot_violations": group["lot_violations"],
            "fee_totals": group["fee_totals"],
            "fees_total": group["fees_total"],
            "gross_cash_dividends_paid": group["div_gross_paid"],
            "withheld_cash_dividends_paid": group["div_withheld_paid"],
            "residual_count": int(semantics.get("residual_count", 0)),
            "residual_total_market_value": float(
                semantics.get("residual_total_market_value", 0.0)),
            "stale_mark_count": int(semantics.get("stale_mark_count", 0)),
            "action_accounting": action_accounting,
            "illegal_fills": illegal_fills,
            "deployment": deployment,
            "skipped_counts": group["skipped_counts"],
            "warning_count": len(group["warnings"]),
            "config_hash": group["config_hash"],
        }

    divergence: dict[str, Any] = {}
    path_analysis: dict[str, Any] = {}
    contrasts: list[dict[str, Any]] = []
    for left, right, label in CONTRASTS:
        pair = f"{left}_vs_{right}"
        fills = _first_divergence(groups[left], groups[right], "fills")
        fees = _first_divergence(groups[left], groups[right], "fees")
        detail_day = (fills or fees or {}).get("date")
        divergence[pair] = {
            "first_fill_divergence": fills,
            "first_fee_divergence": fees,
            "day_detail": (
                {name: _day_detail(groups[name], detail_day, context.states)
                 for name in (left, right)}
                if detail_day else None),
        }
        path = _path_analysis(groups[left], groups[right])
        path["label"] = label
        path["daily"] = _daily_attribution(groups[left], groups[right])
        path_analysis[pair] = path
        contrasts.append({
            "pair": pair, "label": label,
            "left": left, "right": right,
            "left_total_return": summary[left]["total_return"],
            "right_total_return": summary[right]["total_return"],
            "total_return_delta_pp": float(
                (summary[left]["total_return"] - summary[right]["total_return"]) * 100.0),
            "annual_delta_pp": float(
                (summary[left]["annualized_return"]
                 - summary[right]["annualized_return"]) * 100.0),
            "first_gap_pct": path.get("first_gap_pct"),
            "gap_after_first_day_pct": path.get("gap_after_first_day_pct"),
            "end_gap_pct": path.get("end_gap_pct"),
            "first_fill_divergence_date": (fills or {}).get("date"),
            "fees_delta": float(summary[left]["fees_total"] - summary[right]["fees_total"]),
            "fills_delta": int(summary[left]["fill_count"] - summary[right]["fill_count"]),
            "rejects_delta": int(summary[left]["reject_total"]
                                 - summary[right]["reject_total"]),
            "realized_pnl_delta": float(summary[left]["realized_pnl"]
                                        - summary[right]["realized_pnl"]),
            "unrealized_delta": float(summary[left]["unrealized_market_value"]
                                      - summary[right]["unrealized_market_value"]),
        })

    conflict_exposure = _isolated_conflict_exposure(context, groups["A"]["snapshots"])

    payload = {
        "fold": fold.as_dict(),
        "preds": preds_path,
        "parquet": parquet,
        "benchmark": {
            "index": DEFAULT_BENCHMARK,
            "declared": bench_declared,
            "actual": bench_actual,
            "annual_252_basis": float(nav_metrics(
                benchmark_index_nav(index_dates, index_close, days))["annual"]),
        },
        "execution_context": {
            "calendar_start": context.diagnostics.get("calendar_start"),
            "calendar_end": context.diagnostics.get("calendar_end"),
            "calendar_days": context.diagnostics.get("calendar_days"),
            "terminal_buffer_days": TERMINAL_BUFFER_DAYS,
            "universe_codes": context.diagnostics.get("universe_codes"),
            "actions": actions,
            "roster": context.diagnostics.get("roster"),
            "states_gate": context.diagnostics.get("states_gate"),
        },
        "isolated_conflict_exposure": conflict_exposure,
        "holdings_timeline": {
            name: group["holdings_by_day"] for name, group in groups.items()},
        "groups": summary,
        "contrasts": contrasts,
        "divergence": divergence,
        "path_analysis": path_analysis,
        "max_holdings_constraint": MAX_HOLDINGS,
        "primary_target": list(PRIMARY_TARGET),
    }
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n归因结果已保存: {out_path}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="F1 执行路径归因（A/B/C 三组 + D/E/H 补充格）")
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--preds", required=True)
    parser.add_argument("--out", default="tmp/f1attr/attribution.json")
    parser.add_argument("--index-dir", default=None)
    parser.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    parser.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    parser.add_argument("--fold", default=FOLD,
                        help="折名（默认 F1）；F6 等单折归因复用同一脚本")
    args = parser.parse_args(argv)
    attribute_fold(parquet=args.parquet, preds_path=args.preds, out=args.out,
                   index_dir=args.index_dir, raw_market_dir=args.raw_market_dir,
                   status_db=args.status_db, fold_name=args.fold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
