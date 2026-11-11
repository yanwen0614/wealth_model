"""第一门（退化逐日逐笔复现）的比对原语：只读产物文件，不跑任何回测。

为什么单独成模块：第一门的判据是「逐日 NAV 逐位一致 + 逐笔成交一致 + 逐日候选集
等价 + 逐日退出判定等价」。这些比对必须能被独立复核，因此全部做成纯函数——
输入是两臂落盘的 ``nav.jsonl`` / ``ledger.jsonl``，输出是结构化差异清单；
冻结口径（IEEE-754 位模式、``LAYER2_FIELDS`` 多重集、``SUBMITTED`` 意图）都在这里
一次性写死，避免驱动脚本各自实现一套而漂移。

三条口径（与冻结 note E 第 1 门一致）：

1. **NAV**：按 ``struct.pack('>d')`` 的位模式比较，不用 ``isclose``。任何 1 ULP 漂移、
   ``-0.0``/``0.0`` 差异都会被暴露；不提供容差参数。
2. **成交**：成交事件的对账复用 ``execution_ledger.compare_trade_events``（层 2 的
   15 字段多重集），因此这里不重新投影字段，只提供「哪两个产物互比」的编排。
3. **意图**：``ledger.jsonl`` 的 ``SUBMITTED`` 行携带该执行日**整批**订单
   （``active_orders``：instrument_id / side / remaining_shares）。两臂都从同一格式
   取证，不做跨层推断身份；买入只比标的集合（现金单的 ``remaining_shares`` 为 None），
   卖出比 ``(标的, 请求股数)`` 多重集。
"""
from __future__ import annotations

import json
import struct
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from backtest.cnn_adapter.execution_ledger import compare_trade_events, load_ledger

__all__ = [
    "band_equivalence",
    "compare_intents",
    "compare_orders",
    "compare_nav",
    "compare_trades",
    "load_intent_rows",
    "load_nav_rows",
    "load_jsonl",
    "occupied_codes_at_decision",
]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读 ``*.jsonl``；空行跳过，非法 JSON 显式报错并带行号。"""
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise TypeError(  # noqa: TRY004
                f"{path}:{line_number} must be a JSON object, got {type(payload).__name__}")
        rows.append(dict(payload))
    return rows


def _nav_bits(value: Any) -> str:
    """``float`` 的 IEEE-754 双精度位模式（大端 hex），用于「逐位一致」判定。"""
    return struct.pack(">d", float(value)).hex()


def load_nav_rows(path: str | Path) -> list[dict[str, Any]]:
    """读逐日 NAV 行；缺 ``date``/``nav`` 显式报错（不静默跳过整日）。"""
    rows = load_jsonl(path)
    for index, row in enumerate(rows, 1):
        if "date" not in row or "nav" not in row:
            raise ValueError(f"{path}: row {index} missing date/nav: {sorted(row)}")
    return rows


def compare_nav(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]],
                *, label: str = "main") -> dict[str, Any]:
    """逐日 NAV 位模式比较；返回差异清单（空即逐日逐位一致）。"""
    left_dates = [str(row["date"]) for row in left]
    right_dates = [str(row["date"]) for row in right]
    mismatches: list[dict[str, Any]] = []
    if left_dates != right_dates:
        missing_right = [day for day in left_dates if day not in set(right_dates)]
        missing_left = [day for day in right_dates if day not in set(left_dates)]
        extra = {
            "kind": "date_series",
            "missing_in_right": missing_right[:20],
            "missing_in_left": missing_left[:20],
            "n_left": len(left_dates),
            "n_right": len(right_dates),
        }
        if missing_right or missing_left:
            mismatches.append(extra)
        else:
            mismatches.append({**extra, "kind": "date_order"})
    by_date_right = {str(row["date"]): row for row in right}
    for row in left:
        day = str(row["date"])
        other = by_date_right.get(day)
        if other is None:
            continue
        left_bits = _nav_bits(row["nav"])
        right_bits = _nav_bits(other["nav"])
        if left_bits != right_bits:
            mismatches.append({
                "kind": "nav_bits",
                "date": day,
                "left_nav": float(row["nav"]),
                "right_nav": float(other["nav"]),
                "left_bits": left_bits,
                "right_bits": right_bits,
                "abs_diff": abs(float(row["nav"]) - float(other["nav"])),
            })
        for field in ("cash", "positions"):
            if field in row and field in other and row[field] != other[field]:
                mismatches.append({"kind": f"{field}_mismatch", "date": day,
                                   "left": row[field], "right": other[field]})
    return {
        "label": label,
        "ok": not mismatches,
        "n_days_left": len(left_dates),
        "n_days_right": len(right_dates),
        "n_nav_mismatch": sum(1 for item in mismatches if item["kind"] == "nav_bits"),
        "first_mismatch": mismatches[0] if mismatches else None,
        "mismatches": mismatches[:200],
    }


def compare_trades(*, left_raw: str | Path, right_parquet: str | Path | Iterable[Any],
                   label: str = "trades") -> dict[str, Any]:
    """跨臂成交比较：``left_raw``（A 臂 ``trades_raw.jsonl``）↔ ``right`` 的 15 字段多重集.

    ``right_parquet`` 可以是 ``ResultStore`` 目录、``trades.parquet`` 路径，
    或已读出的 ``TradeEvent`` 序列；比较字段与重复计数由
    ``execution_ledger.compare_trade_events`` 固定，本函数只做编排与结果整形。
    """
    outcome = compare_trade_events(left_raw, right_parquet)
    return {
        "label": label,
        "ok": outcome.ok,
        "left_count": outcome.raw_count,
        "right_count": outcome.parquet_count,
        "left_only": outcome.raw_only,
        "right_only": outcome.parquet_only,
        "field_differences": list(outcome.field_differences),
        "errors": list(outcome.errors),
    }


def load_intent_rows(ledger_path: str | Path) -> dict[str, dict[str, Any]]:
    """从 ``ledger.jsonl`` 的 ``SUBMITTED`` 行重建逐执行日意图。

    返回 ``{执行日 ISO: {"buy": [标的...], "sell": [[标的, 请求股数]...]}}``。
    同一执行日的多行按 ``order_id`` 去重合并（``active_orders`` 是该批订单快照，
    多行重复携带同一批，不能把重复计数当成多张订单）。
    """
    merged: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in load_ledger(ledger_path):
        if str(row.get("phase")) != "submitted":
            continue
        day = str(row.get("trading_date"))
        bucket = merged.setdefault(day, {})
        for order_id, snapshot in dict(row.get("active_orders") or {}).items():
            bucket.setdefault(str(order_id), snapshot)
    intents: dict[str, dict[str, Any]] = {}
    for day, orders in merged.items():
        buys = sorted({str(item["instrument_id"]) for item in orders.values()
                       if str(item.get("side")) == "buy"})
        sells = sorted((str(item["instrument_id"]),
                        None if item.get("remaining_shares") is None else int(item["remaining_shares"]))
                       for item in orders.values() if str(item.get("side")) == "sell")
        intents[day] = {"buy": buys, "sell": sells}
    return intents


def compare_intents(left: Mapping[str, Mapping[str, Any]],
                    right: Mapping[str, Mapping[str, Any]],
                    *, label: str = "intents") -> dict[str, Any]:
    """逐执行日比较买入候选集与卖出判定（标的多重集 + 请求股数）。"""
    mismatches: list[dict[str, Any]] = []
    for day in sorted(set(left) | set(right)):
        left_row = left.get(day, {"buy": [], "sell": []})
        right_row = right.get(day, {"buy": [], "sell": []})
        if list(left_row["buy"]) != list(right_row["buy"]):
            mismatches.append({"kind": "buy_candidates", "date": day,
                               "left": list(left_row["buy"]), "right": list(right_row["buy"])})
        if [tuple(item) for item in left_row["sell"]] != [tuple(item) for item in right_row["sell"]]:
            mismatches.append({"kind": "sell_decisions", "date": day,
                               "left": [list(item) for item in left_row["sell"]],
                               "right": [list(item) for item in right_row["sell"]]})
    return {
        "label": label,
        "ok": not mismatches,
        "n_days": len(set(left) | set(right)),
        "n_buy_intents": sum(len(row["buy"]) for row in left.values()),
        "n_sell_intents": sum(len(row["sell"]) for row in left.values()),
        "n_mismatch": len(mismatches),
        "first_mismatch": mismatches[0] if mismatches else None,
        "mismatches": mismatches[:200],
    }


def occupied_codes_at_decision(ledger_path: str | Path) -> dict[str, frozenset[str]]:
    """逐信号日的**决策时**占用集（只从 ledger 的权威 ``post_state`` 重建）。

    引擎每交易日的顺序是：开盘前 SNAPSHOT → 执行昨日排程订单（SUBMITTED/FILL/TERMINAL）
    → 收盘信号调策略 → 收盘 SNAPSHOT。因此「策略看到的状态」是当日**最后一条非 SNAPSHOT
    事件**的 ``post_state``；当日没有订单执行时退回该日第一条 SNAPSHOT。

    占用定义与 ``ExecutionOccupancy`` 逐项一致：持仓 > 0 ∪ 冻结 > 0 ∪ 未上市权益 > 0。
    这一步是 B.2 运行期断言的事实来源，不依赖任何一臂策略的内部状态。
    """
    snapshots: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    last_action: dict[str, tuple[int, Mapping[str, Any]]] = {}
    for row in load_ledger(ledger_path):
        day = str(row.get("trading_date"))
        sequence_no = int(row.get("sequence_no"))
        post_state = row.get("post_state") or {}
        if str(row.get("phase")) == "snapshot":
            snapshots.setdefault(day, []).append((sequence_no, post_state))
        elif day not in last_action or sequence_no > last_action[day][0]:
            last_action[day] = (sequence_no, post_state)
    occupied: dict[str, frozenset[str]] = {}
    for day in set(snapshots) | set(last_action):
        if day in last_action:
            state = last_action[day][1]
        else:
            state = min(snapshots[day], key=lambda item: item[0])[1]
        codes = {str(code) for code, shares in dict(state.get("positions") or {}).items()
                 if float(shares) > 0}
        codes.update(str(code) for code, shares in dict(state.get("locked") or {}).items()
                     if float(shares) > 0)
        codes.update(str(item.get("instrument_id"))
                     for item in dict(state.get("unlisted_entitlements") or {}).values()
                     if float(item.get("shares") or 0.0) > 0)
        occupied[day] = frozenset(codes)
    return occupied


def band_equivalence(*, occupied: Mapping[str, frozenset[str]],
                     ranking: Any, entry_band: int, max_holdings: int,
                     required_days: Sequence[str]) -> dict[str, Any]:
    """B.2 运行期断言：``candidates(前 entry_band) [:slots] == candidates(前 100)[:slots]``。

    ``ranking(day_iso)`` 返回该日**全截面**按 exp_ret 降序、并列按代码升序的代码列表
    （与 ``CnnTargetOrderStrategy`` / ``BatchedOrdersStrategy`` 同一排序）。

    ``required_days`` 是**必须覆盖的完整日集合**：其中每一天都必须在 ``occupied`` 里
    有占用事实（即使是空集也必须显式存在）。缺任何一天即 ``status="incomplete"``，
    记入 ``missing_days``——「逐日」判据不允许静默跳过某天仍判通过；``required_days``
    为空时同样 ``status="incomplete"``（没有可断言的日子不等于断言成立）。

    三态 ``status`` 严格区分：

    - ``"pass"``：证据完整（``n_days_checked == len(required_days) > 0``）且无差异；
    - ``"fail"``：证据完整但存在候选集差异；
    - ``"incomplete"``：证据不完整（缺日 / 要求日为空 / 未覆盖）；
      ``ok`` 恒为 ``False``，**不得与 fail 混同，更不得当作通过**。
    """
    reference_band = 100
    if entry_band > reference_band:
        raise ValueError(f"entry_band must be <= {reference_band} for this assertion")
    mismatches: list[dict[str, Any]] = []
    missing_days: list[str] = []
    checked_days = 0
    days = [str(day) for day in required_days]
    for day in sorted(days):
        codes = list(ranking(day))
        held = occupied.get(day)
        if held is None:
            missing_days.append(day)
            continue
        checked_days += 1
        slots = max(max_holdings - len(held), 0)
        wide = [code for code in codes[:reference_band] if code not in held][:slots]
        narrow = [code for code in codes[:entry_band] if code not in held][:slots]
        if wide != narrow:
            mismatches.append({"date": day, "slots": slots, "occupied": sorted(held),
                               "from_100": wide, "from_band": narrow})
    n_required = len(days)
    if n_required == 0:
        status, reason = "incomplete", "empty_required_days"
    elif missing_days:
        status, reason = "incomplete", "missing_occupied_evidence"
    elif checked_days != n_required:
        status, reason = "incomplete", "incomplete_coverage"
    elif mismatches:
        status, reason = "fail", "candidate_set_mismatch"
    else:
        status, reason = "pass", None
    return {
        "status": status,
        "reason": reason,
        "ok": status == "pass",
        "entry_band": entry_band,
        "reference_band": reference_band,
        "n_days_required": n_required,
        "n_days_checked": checked_days,
        "n_missing_days": len(missing_days),
        "missing_days": missing_days[:100],
        "evidence_complete": bool(n_required and not missing_days
                                  and checked_days == n_required),
        "n_mismatch": len(mismatches),
        "first_mismatch": mismatches[0] if mismatches else None,
        "mismatches": mismatches[:100],
    }


def _order_key(row: Mapping[str, Any]) -> tuple:
    """订单证据行 → 多重集键（预算按位模式，股数/状态/费用按值）。"""
    cash_bits = row.get("cash_amount_bits")
    return (
        str(row.get("instrument_id")),
        str(row.get("side")),
        cash_bits,
        None if row.get("requested_shares") is None else int(row["requested_shares"]),
        int(row.get("filled_shares") or 0),
        str(row.get("status")),
        None if row.get("reason") is None else str(row["reason"]),
        float(row.get("fees") or 0.0),
    )


def compare_orders(left: Sequence[Mapping[str, Any]],
                   right: Sequence[Mapping[str, Any]],
                   *, label: str = "orders") -> dict[str, Any]:
    """逐单多重集比较（**预算的 IEEE-754 位模式**是关键字段）。

    为什么不仅比成交：同日多单现金竞争时，``usable / n`` 的求和顺序不同会导致
    「总额 > 可用现金」的判定不同，退化臂会整体缩放预算。缩放量可能只有 1 ULP，
    经整手取整后**股数不变**——只看成交无法发现这类漂移。这里把
    ``cash_amount`` 的位模式纳入键，把「预算一致但股数一致」与「预算不一致」
    区分开。
    """
    left_counter = Counter(_order_key(row) for row in left)
    right_counter = Counter(_order_key(row) for row in right)
    left_only = left_counter - right_counter
    right_only = right_counter - left_counter
    diff_fields = ("instrument_id", "side", "cash_amount_bits", "requested_shares",
                   "filled_shares", "status", "reason", "fees")
    details: list[str] = []
    for key, count in left_only.items():
        details.append("left_only: " + ", ".join(
            f"{name}={value!r}" for name, value in zip(diff_fields, key, strict=True)) + f" x{count}")
    for key, count in right_only.items():
        details.append("right_only: " + ", ".join(
            f"{name}={value!r}" for name, value in zip(diff_fields, key, strict=True)) + f" x{count}")
    return {
        "label": label,
        "ok": not left_only and not right_only,
        "left_count": len(left),
        "right_count": len(right),
        "left_only": sum(left_only.values()),
        "right_only": sum(right_only.values()),
        "details": details[:200],
    }
