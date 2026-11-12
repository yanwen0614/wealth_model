"""股息红利差别化个税**事后重算**（只读 ledger + 分红源库，不改引擎）。

现状：引擎只有 ``pretax`` 与 ``cash_dividend_20pct_stress``（按毛股息固定 20% 预扣的
压力情景），没有任何持股期概念。本脚本在**不改回测引擎**的前提下，用
``ledger.jsonl`` 的逐笔成交重建每只代码的 FIFO 持仓批次，对每个现金分红事件按
「买入日 → 除权除息日」的自然日数分档：

    ≤30 天 → 20%；31~365 天 → 10%；>365 天 → 0%

分红明细来源（与引擎同源，``scripts/research/walkforward_actions.load_action_bundle``
用的是同一张表同一过滤条件）：

    库：``Z:/dev/quant_data_dev.db``（``--db`` 可覆盖）
    表：``dividend``
    过滤：``方案进度 = '3'``（实施），``除权除息日`` 落在 ledger 覆盖窗内
    关键列：``证券代码`` / ``股权登记日`` / ``除权除息日`` / ``派息日`` /
            ``每股派息税前`` / ``每股送转`` / ``分红对象``

**口径与边界（必读）**

分红资格用**股权登记日收盘后**的持仓（引擎在登记日 ``RecordPosition``）。持股期按
``ex_date - buy_date`` 的自然日计。引擎 ``isolated_events``（表内比例与复权跳变矛盾、
不会入账）同样剔除，差额在 ``gross_engine_isolated`` 单列；非成交的股数增加（送股/
转增）只能在 ``post_state.positions`` 跳变处观测，记为**新批次**（买入日=入账日）。

本脚本产出的是**事后重算的近似值**，不是正式税后资金预算
（``is_formal_after_tax_budget=false``、``approximation=fifo_from_ledger_execution_time``）。
五条边界同时写在报告 JSON 的 ``boundaries`` 字段里：

1. 仅 20%/10%/0% 三档，未建模股票股利个税（面值 1 元/股应税）。
2. FIFO 由 ledger 成交时间重建，**无 ledger 的折不可重算**。
3. 未建模限售股/国家股差异税率、退市清算、跨折持仓交接。
4. 真实规则是卖出时按转让持股期扣缴；除权日口径**系统性高估税负**（十折实测
   8,783.62 vs 卖出日口径 6,414.25）。
5. 真实税收改变可用现金 → 可能改变买入路径，二阶路径效应未验证。

结果只是**事后重算**，不进入任何回测产物，也不写 ``logs/``。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

__all__ = [
    "APPROXIMATION",
    "BOUNDARIES",
    "DEFAULT_DB",
    "DividendEvent",
    "FifoBook",
    "IS_FORMAL_AFTER_TAX_BUDGET",
    "TaxLot",
    "compute_event_tax",
    "decision_impact",
    "load_dividend_events",
    "load_ledger_rows",
    "main",
    "replay_ledger",
    "tax_rate_for_holding_days",
]

DEFAULT_DB = "Z:/dev/quant_data_dev.db"
DAYS_PER_YEAR = 242
# 这是事后重算的近似值，不是 objective 要求的「税后真实资金预算」。
IS_FORMAL_AFTER_TAX_BUDGET = False
APPROXIMATION = "fifo_from_ledger_execution_time"
BOUNDARIES: tuple[str, ...] = (
    "仅 20%/10%/0% 三档，未建模股票股利个税（面值 1 元/股应税）",
    "FIFO 由 ledger 成交时间重建，无 ledger 的折不可重算",
    "未建模限售股/国家股差异税率、退市清算、跨折持仓交接",
    "真实规则是卖出时按转让持股期扣缴；除权日口径系统性高估税负"
    "（十折实测 8783.62 vs 卖出日口径 6414.25）",
    "真实税收改变可用现金 → 可能改变买入路径，二阶路径效应未验证",
)
BRACKETS: tuple[tuple[str, float], ...] = (
    ("le_30d", 0.20),
    ("d31_to_365", 0.10),
    ("gt_365d", 0.00),
)


def tax_rate_for_holding_days(days: int) -> float:
    """持股期（自然日）→ 税率：≤30 天 20%，31~365 天 10%，>365 天 0%。"""
    if days < 0:
        raise ValueError(f"holding days must be non-negative, got {days!r}")
    if days <= 30:
        return 0.20
    if days <= 365:
        return 0.10
    return 0.0


def bracket_for_holding_days(days: int) -> str:
    if days <= 30:
        return "le_30d"
    if days <= 365:
        return "d31_to_365"
    return "gt_365d"


@dataclass
class TaxLot:
    """一个 FIFO 批次：买入日 + 剩余股数。"""

    buy_date: date
    shares: float

    def __post_init__(self) -> None:
        if self.shares < 0:
            raise ValueError(f"lot shares must be non-negative, got {self.shares!r}")


@dataclass
class FifoBook:
    """按代码维护 FIFO 批次；只重建持仓时点，不复制账户现金。"""

    _lots: dict[str, list[TaxLot]] = field(default_factory=dict)

    def codes(self) -> set[str]:
        return {code for code, lots in self._lots.items() if lots}

    def buy(self, code: str, day: date, shares: float) -> None:
        if shares <= 0:
            raise ValueError(f"{code} {day}: buy shares must be positive, got {shares!r}")
        self._lots.setdefault(code, []).append(TaxLot(buy_date=day, shares=float(shares)))

    def sell(self, code: str, day: date, shares: float) -> None:
        """FIFO 扣减；不足额即 fail-closed（不静默当空仓）。"""
        if shares <= 0:
            raise ValueError(f"{code} {day}: sell shares must be positive, got {shares!r}")
        lots = self._lots.get(code, [])
        available = sum(lot.shares for lot in lots)
        if available + 1e-9 < shares:
            raise ValueError(
                f"{code} {day}: sell {shares} exceeds rebuilt FIFO holdings {available}")
        remaining = float(shares)
        while remaining > 1e-12:
            lot = lots[0]
            take = min(lot.shares, remaining)
            lot.shares -= take
            remaining -= take
            if lot.shares <= 1e-12:
                lots.pop(0)

    def add_grant(self, code: str, day: date, shares: float) -> None:
        """送股/转增等非成交增股：作为**新批次**入账，买入日取入账日。

        股票股利的持股期自取得日重新起算，因此不得并入老批次（并进去会把持有期
        算长、把税算低）。``day`` 取 ledger 观测到股数跳变的那一天（送转上市/入账日）。
        """
        if shares <= 0:
            raise ValueError(f"{code} {day}: grant shares must be positive, got {shares!r}")
        self._lots.setdefault(code, []).append(TaxLot(buy_date=day, shares=float(shares)))

    def shares(self, code: str) -> float:
        return sum(lot.shares for lot in self._lots.get(code, []))

    def lots(self, code: str) -> list[TaxLot]:
        return [TaxLot(buy_date=lot.buy_date, shares=lot.shares)
                for lot in self._lots.get(code, []) if lot.shares > 0]

    def snapshot(self) -> dict[str, list[TaxLot]]:
        return {code: self.lots(code) for code in sorted(self.codes())}


@dataclass(frozen=True)
class DividendEvent:
    """``dividend`` 表的一行现金分红（只保留重算所需字段）。"""

    row_id: int
    code: str
    record_date: date
    ex_date: date
    pay_date: date | None
    cash_per_share: float
    dividend_object: str | None


def _to_date(value: Any) -> date | None:
    if value is None:
        return None
    number = int(value)
    return date(number // 10000, number // 100 % 100, number % 100)


def load_dividend_events(db_path: str | Path, *, start: date, end: date,
                         codes: Iterable[str] | None = None) -> list[DividendEvent]:
    """读 ``dividend`` 表：``方案进度='3'`` 且除权除息日落在 ``[start, end]``。

    与 ``walkforward_actions.load_action_bundle`` 同表同过滤，保证与引擎看到的
    事件集合一致；``codes`` 给定时额外收窄（只关心重算涉及的代码）。
    """
    db = Path(db_path)
    if not db.is_file():
        raise FileNotFoundError(f"dividend source db missing: {db}")
    connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        sql = (
            "select id, 证券代码, 股权登记日, 除权除息日, 派息日, 每股派息税前, 分红对象"
            " from dividend where 方案进度 = '3' and 除权除息日 between ? and ?"
        )
        params: list[Any] = [int(start.strftime("%Y%m%d")), int(end.strftime("%Y%m%d"))]
        wanted = sorted(set(codes)) if codes is not None else []
        rows = connection.execute(sql, params).fetchall()
    finally:
        connection.close()
    wanted_set = set(wanted)
    events: list[DividendEvent] = []
    for row_id, code, record, ex, pay, cash, obj in rows:
        code = str(code)
        if wanted_set and code not in wanted_set:
            continue
        record_day, ex_day = _to_date(record), _to_date(ex)
        if record_day is None or ex_day is None or not cash or float(cash) <= 0:
            continue
        events.append(DividendEvent(
            row_id=int(row_id), code=code, record_date=record_day, ex_date=ex_day,
            pay_date=_to_date(pay), cash_per_share=float(cash),
            dividend_object=None if obj is None else str(obj),
        ))
    return sorted(events, key=lambda item: (item.ex_date, item.code, item.row_id))


def load_ledger_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError(  # noqa: TRY004 - 输入契约错误统一用 ValueError
                f"{path}:{line_number}: ledger row must be a JSON object")
        rows.append(payload)
    if not rows:
        raise ValueError(f"{path}: ledger is empty (缺证据不等于无分红)")
    return rows


def _positions(row: Mapping[str, Any], field_name: str) -> dict[str, float]:
    state = row.get(field_name)
    if not isinstance(state, Mapping):
        raise ValueError(  # noqa: TRY004 - 输入契约错误统一用 ValueError
            f"ledger row missing {field_name}: {row.get('event_id')}")
    positions = state.get("positions")
    if not isinstance(positions, Mapping):
        raise ValueError(  # noqa: TRY004 - 输入契约错误统一用 ValueError
            f"ledger row {field_name} missing positions: {row.get('event_id')}")
    return {str(code): float(shares) for code, shares in positions.items()}


def replay_ledger(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[FifoBook, list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, list[TaxLot]]]]:
    """按 ``sequence_no`` 顺序重放成交，重建 FIFO 批次与每日收盘快照。

    ``ledger.jsonl`` 的 ``trade`` 只覆盖买卖；送股/转增等非成交的股数变化只能从
    ``post_state.positions`` 的跳变恢复。因此**每一步都与 ledger 的持仓对账**：

    - 超出重建值的正差额 → 记为 grant（新批次，买入日=入账日），并记录来源；
    - 低于重建值的负差额 → 无成交却减仓，属证据不自洽，直接 raise（不猜）。

    返回 ``(book, grants, trades, snapshots)``；``snapshots[day]`` 是该交易日**最后一条**
    ledger 行之后的 FIFO 明细，即登记日收盘持仓口径。
    """
    ordered = sorted(rows, key=lambda row: int(row.get("sequence_no", 0)))
    book = FifoBook()
    grants: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    snapshots: dict[str, dict[str, list[TaxLot]]] = {}
    for row in ordered:
        day = date.fromisoformat(str(row["trading_date"]))
        trade = row.get("trade")
        if isinstance(trade, Mapping):
            code = str(trade["instrument_id"])
            shares = float(trade["shares"])
            side = str(trade["side"])
            if side == "buy":
                book.buy(code, day, shares)
            elif side == "sell":
                book.sell(code, day, shares)
            else:
                raise ValueError(f"{day} {code}: unsupported trade side {side!r}")
            trades.append({"date": day.isoformat(), "code": code, "side": side,
                           "shares": shares, "execution_time": trade.get("execution_time")})
        post = _positions(row, "post_state")
        for code, expected in post.items():
            actual = book.shares(code)
            diff = expected - actual
            if diff > 1e-6:
                if isinstance(trade, Mapping) and str(trade["instrument_id"]) == code:
                    raise ValueError(
                        f"{day} {code}: trade row already explains the position, "
                        f"residual grant {diff} is ambiguous")
                book.add_grant(code, day, diff)
                grants.append({"date": day.isoformat(), "code": code, "shares": diff,
                               "phase": row.get("phase")})
            elif diff < -1e-6:
                raise ValueError(
                    f"{day} {code}: ledger positions {expected} below rebuilt FIFO {actual} "
                    "without a matching trade")
        snapshots[day.isoformat()] = book.snapshot()
    return book, grants, trades, snapshots


@dataclass(frozen=True)
class LotTax:
    """单个批次在某次分红上的应税明细。"""

    buy_date: date
    shares: float
    holding_days: int
    rate: float
    bracket: str
    gross: float
    withheld: float


def compute_event_tax(event: DividendEvent, lots: Sequence[TaxLot]) -> dict[str, Any]:
    """按 FIFO 批次把一次分红拆到三个持股期档位并计算预扣税。"""
    details: list[LotTax] = []
    for lot in lots:
        if lot.shares <= 0:
            continue
        holding_days = (event.ex_date - lot.buy_date).days
        rate = tax_rate_for_holding_days(holding_days)
        gross = lot.shares * event.cash_per_share
        details.append(LotTax(
            buy_date=lot.buy_date, shares=lot.shares, holding_days=holding_days,
            rate=rate, bracket=bracket_for_holding_days(holding_days),
            gross=gross, withheld=gross * rate,
        ))
    gross_total = sum(item.gross for item in details)
    withheld_total = sum(item.withheld for item in details)
    by_bracket: dict[str, dict[str, float]] = {}
    for name, rate in BRACKETS:
        items = [item for item in details if item.bracket == name]
        shares = sum(item.shares for item in items)
        gross = sum(item.gross for item in items)
        by_bracket[name] = {
            "rate": rate,
            "shares": shares,
            "gross": gross,
            "withheld": sum(item.withheld for item in items),
            "share_pct": (shares / sum(i.shares for i in details)) if details else 0.0,
            "gross_pct": (gross / gross_total) if gross_total else 0.0,
        }
    weighted_rate = (withheld_total / gross_total) if gross_total else 0.0
    return {
        "row_id": event.row_id,
        "code": event.code,
        "record_date": event.record_date.isoformat(),
        "ex_date": event.ex_date.isoformat(),
        "pay_date": None if event.pay_date is None else event.pay_date.isoformat(),
        "cash_per_share": event.cash_per_share,
        "dividend_object": event.dividend_object,
        "lots": [
            {
                "buy_date": item.buy_date.isoformat(),
                "shares": item.shares,
                "holding_days": item.holding_days,
                "rate": item.rate,
                "bracket": item.bracket,
                "gross": item.gross,
                "withheld": item.withheld,
            }
            for item in details
        ],
        "shares_total": sum(item.shares for item in details),
        "gross": gross_total,
        "withheld_holding_period": withheld_total,
        "withheld_20flat": gross_total * 0.20,
        "weighted_rate": weighted_rate,
        "by_bracket": by_bracket,
    }


def decision_impact(*, total_return: float, periods: int, nav_baseline: float,
                    withheld: float, benchmark_annual: float) -> dict[str, Any]:
    """用事后税负替代 20% 静态情景，重算税后累计/年化与 #1/#2 账面判定。

    ``after_tax_total = total_return − withheld / nav_baseline``；
    ``after_tax_annual = (1 + after_tax_total) ** (242/periods) − 1``（与既有
    税后静态上界文档同一换算，分母固定 ``nav_baseline``）。
    """
    if nav_baseline <= 0:
        raise ValueError(f"nav_baseline must be positive, got {nav_baseline!r}")
    if periods <= 0:
        raise ValueError(f"periods must be positive, got {periods!r}")
    after_total = total_return - withheld / nav_baseline
    after_annual = (1.0 + after_total) ** (DAYS_PER_YEAR / periods) - 1.0
    pretax_annual = (1.0 + total_return) ** (DAYS_PER_YEAR / periods) - 1.0
    return {
        "total_return": total_return,
        "after_tax_total": after_total,
        "pretax_annual": pretax_annual,
        "after_tax_annual": after_annual,
        "benchmark_annual": benchmark_annual,
        "c1_after_tax_annual_ge_0": after_annual >= 0.0,
        "c1_changed": (pretax_annual >= 0.0) != (after_annual >= 0.0),
        "after_tax_excess": after_annual - benchmark_annual,
        "c2_after_tax_excess_gt_0": after_annual - benchmark_annual > 0.0,
    }



def _lots_at(snapshots: Mapping[str, Mapping[str, list[TaxLot]]], day: str,
             code: str) -> list[TaxLot]:
    """取 ``day`` 当日（或之前最近交易日）收盘后的该代码批次。"""
    candidates = [key for key in snapshots if key <= day]
    if not candidates:
        return []
    return list(snapshots[max(candidates)].get(code, []))


def analyze_fold(*, ledger_path: str | Path, db_path: str | Path,
                 backtest_path: str | Path | None = None) -> dict[str, Any]:
    """单个折的重算：FIFO 重建 → 分红事件 → 三档税负 → 判决影响。"""
    rows = load_ledger_rows(ledger_path)
    _book, grants, trades, snapshots = replay_ledger(rows)
    days = sorted({date.fromisoformat(str(row["trading_date"])) for row in rows})
    start, end = days[0], days[-1]
    # 代码全集必须取「窗口内曾持有过」的代码，不能用 book.codes()（那是期末仍在仓的）。
    held_codes: set[str] = set()
    for state in snapshots.values():
        held_codes.update(state)
    events = load_dividend_events(db_path, start=start, end=end, codes=held_codes)

    payload = None if backtest_path is None else json.loads(
        Path(backtest_path).read_text(encoding="utf-8"))
    isolated: set[tuple[str, str]] = set()
    if payload is not None:
        actions = payload.get("execution", {}).get("actions", {})
        for item in actions.get("isolated_events", []) or []:
            isolated.add((str(item.get("code")), str(item.get("ex_date"))))

    event_reports: list[dict[str, Any]] = []
    for event in events:
        lots = _lots_at(snapshots, event.record_date.isoformat(), event.code)
        if not lots:
            continue
        report = compute_event_tax(event, lots)
        report["record_date_has_snapshot"] = event.record_date.isoformat() in snapshots
        report["paid_in_window"] = bool(
            event.pay_date is not None and start <= event.pay_date <= end)
        report["engine_isolated"] = (event.code, event.ex_date.isoformat()) in isolated
        event_reports.append(report)


    gross_total = sum(item["gross"] for item in event_reports)
    withheld_hp_all = sum(item["withheld_holding_period"] for item in event_reports)
    withheld_flat_all = gross_total * 0.20
    paid_reports = [item for item in event_reports if item["paid_in_window"]]
    # 引擎隔离（表内比例与复权跳变矛盾）的事件不会入账，重算也不得计其税负。
    admitted = [item for item in event_reports if not item.get("engine_isolated")]
    gross_admitted = sum(item["gross"] for item in admitted)
    withheld_hp = sum(item["withheld_holding_period"] for item in admitted)
    withheld_flat = gross_admitted * 0.20
    isolated_reports = [item for item in event_reports if item.get("engine_isolated")]

    brackets = {name: {"rate": rate, "shares": 0.0, "gross": 0.0, "withheld": 0.0}
                for name, rate in BRACKETS}
    for item in admitted:
        for name, bucket in item["by_bracket"].items():
            brackets[name]["shares"] += bucket["shares"]
            brackets[name]["gross"] += bucket["gross"]
            brackets[name]["withheld"] += bucket["withheld"]
    shares_all = sum(item["shares_total"] for item in admitted)
    for name, bucket in brackets.items():
        bucket["share_pct"] = (bucket["shares"] / shares_all) if shares_all else 0.0
        bucket["gross_pct"] = (bucket["gross"] / gross_admitted) if gross_admitted else 0.0

    ledger_cash = 0.0
    for row in rows:
        if row.get("trade") is None and abs(float(row.get("cash_delta") or 0.0)) > 1e-9:
            ledger_cash += float(row["cash_delta"])

    result: dict[str, Any] = {
        "is_formal_after_tax_budget": IS_FORMAL_AFTER_TAX_BUDGET,
        "approximation": APPROXIMATION,
        "boundaries": list(BOUNDARIES),
        "ledger": str(ledger_path),
        "db": str(db_path),
        "window": {"start": start.isoformat(), "end": end.isoformat(),
                   "trading_days": len(days)},
        "n_trades": len(trades),
        "n_grant_rows": len(grants),
        "grants": grants,
        "events": event_reports,
        "gross": gross_admitted,
        "gross_all_events": gross_total,
        "gross_engine_isolated": gross_total - gross_admitted,
        "withheld_20flat": withheld_flat,
        "withheld_holding_period": withheld_hp,
        "delta_vs_20flat": withheld_hp - withheld_flat,
        "weighted_rate": (withheld_hp / gross_admitted) if gross_admitted else 0.0,
        "by_bracket": brackets,
        "gross_paid_in_window": sum(item["gross"] for item in paid_reports),
        "gross_paid_in_window_admitted": sum(
            item["gross"] for item in paid_reports if not item.get("engine_isolated")),
        "paid_event_count": len(paid_reports),
        "isolated_events": [
            {"code": item["code"], "ex_date": item["ex_date"],
             "gross": item["gross"], "withheld_holding_period": item["withheld_holding_period"]}
            for item in isolated_reports
        ],
        "withheld_holding_period_all_events": withheld_hp_all,
        "withheld_20flat_all_events": withheld_flat_all,
        "ledger_nontrade_cash_total": ledger_cash,
    }
    if payload is not None:
        target = payload["primary"]["target"]
        semantics = target["account_semantics"]
        gross_recorded = float(semantics["gross_cash_dividends_paid"])
        result["reconciliation"] = {
            "backtest_gross_cash_dividends_paid": gross_recorded,
            "recomputed_gross_paid_in_window": result["gross_paid_in_window"],
            "recomputed_gross_paid_in_window_admitted": result["gross_paid_in_window_admitted"],
            "recomputed_gross_engine_admitted": gross_admitted,
            "recomputed_gross_engine_isolated": result["gross_engine_isolated"],
            "ledger_nontrade_cash_total": ledger_cash,
            "diff_vs_paid_in_window": result["gross_paid_in_window"] - gross_recorded,
            "diff_vs_paid_in_window_admitted": (
                result["gross_paid_in_window_admitted"] - gross_recorded),
            "diff_vs_engine_admitted": gross_admitted - gross_recorded,
            "diff_ledger_vs_recorded": ledger_cash - gross_recorded,
        }
        result["decision"] = decision_impact(
            total_return=float(target["total_return"]),
            periods=int(target["periods"]),
            nav_baseline=float(semantics["nav_baseline"]),
            withheld=withheld_hp,
            benchmark_annual=float(target["benchmark_declared_annual"]),
        )
        result["decision_20flat"] = decision_impact(
            total_return=float(target["total_return"]),
            periods=int(target["periods"]),
            nav_baseline=float(semantics["nav_baseline"]),
            withheld=withheld_flat,
            benchmark_annual=float(target["benchmark_declared_annual"]),
        )
    return result



def render_report(result: Mapping[str, Any]) -> str:
    lines: list[str] = []
    window = result["window"]
    lines.append(f"窗口 {window['start']} ~ {window['end']}（{window['trading_days']} 个交易日）")
    lines.append(f"成交 {result['n_trades']} 笔；非成交增股 {result['n_grant_rows']} 行")
    lines.append(
        f"性质：is_formal_after_tax_budget={result['is_formal_after_tax_budget']}  "
        f"approximation={result['approximation']}（事后重算近似，非正式税后资金预算）")
    lines.append("")
    header = f"{'除权日':<12}{'代码':<11}{'登记日':<12}{'每股':>8}{'股数':>10}{'毛股息':>12}{'持股期税':>12}{'20%静态':>12}"
    lines.append(header)
    for item in result["events"]:
        lines.append(
            f"{item['ex_date']:<12}{item['code']:<11}{item['record_date']:<12}"
            f"{item['cash_per_share']:>8.4f}{item['shares_total']:>10.0f}"
            f"{item['gross']:>12.2f}{item['withheld_holding_period']:>12.2f}"
            f"{item['withheld_20flat']:>12.2f}")
    lines.append("")
    lines.append(
        f"合计（引擎已隔离事件除外）：gross={result['gross']:.2f}  "
        f"withheld_20flat={result['withheld_20flat']:.2f}  "
        f"withheld_holding_period={result['withheld_holding_period']:.2f}  "
        f"差值={result['delta_vs_20flat']:+.2f}  加权税率={result['weighted_rate']:.4%}")
    if result["gross_engine_isolated"]:
        lines.append(
            f"  引擎隔离事件：gross={result['gross_engine_isolated']:.2f}（"
            f"重算税 {result['withheld_holding_period_all_events'] - result['withheld_holding_period']:.2f}，"
            "未计入，因引擎不入账该权益）")
    lines.append("")
    lines.append("持股期分档：")
    for name, bucket in result["by_bracket"].items():
        lines.append(
            f"  {name:<11} rate={bucket['rate']:.0%}  "
            f"股数={bucket['shares']:.0f} ({bucket['share_pct']:.1%})  "
            f"金额={bucket['gross']:.2f} ({bucket['gross_pct']:.1%})  "
            f"税={bucket['withheld']:.2f}")
    if "reconciliation" in result:
        rec = result["reconciliation"]
        lines.append("")
        lines.append(
            f"对账：重算窗内实付毛股息={rec['recomputed_gross_paid_in_window']:.2f}"
            f"（其中引擎已入账 {rec['recomputed_gross_paid_in_window_admitted']:.2f}）  "
            f"ledger 非成交现金合计={rec['ledger_nontrade_cash_total']:.2f}  "
            f"backtest 记录={rec['backtest_gross_cash_dividends_paid']:.2f}")
        lines.append(
            f"  差(实付-记录)={rec['diff_vs_paid_in_window']:+.2f}  "
            f"差(实付且引擎已入账-记录)={rec['diff_vs_paid_in_window_admitted']:+.2f}  "
            f"差(ledger 现金-记录)={rec['diff_ledger_vs_recorded']:+.2f}")
    for label in ("decision_20flat", "decision"):
        if label not in result:
            continue
        dec = result[label]
        lines.append(
            f"{label}: after_tax_total={dec['after_tax_total']:.6f}  "
            f"after_tax_annual={dec['after_tax_annual']:.6%}  "
            f"#1={'PASS' if dec['c1_after_tax_annual_ge_0'] else 'FAIL'}  "
            f"#2={'PASS' if dec['c2_after_tax_excess_gt_0'] else 'FAIL'}")
    lines.append("")
    lines.append("边界：")
    for index, boundary in enumerate(result["boundaries"], 1):
        lines.append(f"  {index}. {boundary}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="股息红利差别化个税事后重算（只读）")
    parser.add_argument("--ledger", required=True, help="ledger.jsonl 路径")
    parser.add_argument("--backtest", default=None, help="同折 backtest.json（可选，用于对账与判决）")
    parser.add_argument("--db", default=DEFAULT_DB, help="分红源库（dividend 表）")
    parser.add_argument("--json-out", default=None, help="JSON 明细输出路径（建议 tmp/）")
    args = parser.parse_args(argv)
    result = analyze_fold(ledger_path=args.ledger, db_path=args.db,
                          backtest_path=args.backtest)
    print(render_report(result))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
