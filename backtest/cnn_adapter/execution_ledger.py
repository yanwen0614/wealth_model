"""执行证据骨架：observer 扇出、可重放 ledger、原始 TradeEvent 全字段旁路、两层对账。

为什么需要：core 的 ``ExecutionUpdate`` 是成交事实的唯一权威来源，但 ``trades.parquet``
（``TRADE_ARROW_SCHEMA``）只有 15 列、**不含** ``order_id``/``episode_id``/``fill_id``；
而 ``SKIPPED``/``LOCKED``/``ZERO_LOT`` 等未成交事件只存在于 ``result.trades``。因此证据
必须分两层，且不得跨层推断身份（设计 note E 第 5 门）：

- **层 1（有 ID，一对一）**：旁路 ``ledger.jsonl``（``ExecutionUpdate``）↔
  ``EvaluationResult.order_results``。按 ``order_id`` 对齐；有 ``OrderResult`` 的订单必须
  恰好一条去重 ``TERMINAL``；比对 ``status`` / ``filled_shares`` / ``fees``。
- **层 2（无 ID，多重集）**：旁路 ``trades_raw.jsonl``（``result.trades`` 的原始
  ``TradeEvent`` 全字段）↔ ``ResultStore`` 的 ``trades.parquet``。按完整记录多重集比对，
  保留重复与 status，**不依赖 ``order_id``**（core 只给 FILLED/FORCED_EXIT 补 id）。

本模块提供：

- :class:`CompositeObserver`：按注册顺序扇出；任一 observer 抛错立即传播（不吞异常）。
- :class:`ExecutionLedgerObserver`：写 ``ledger.jsonl``，按 ``(event_id, sequence_no)``
  去重（SNAPSHOT 的 order_id/fill_id 均为 ``None``，用后者会吞掉每日状态），FILL 另按
  ``fill_id`` 去重。每行含状态摘要（cash/positions/locked/未上市权益/在途订单），使
  SNAPSHOT 可用于核对权益占用与 QUEUED 订单。

**重放能力边界（必读）**：本文件是「可审计骨架」，不是完整可重放器。已能支撑
「层 1 / 层 2 对账」与「逐日占用、QUEUED 订单、权益变化的核对」；**尚不能**仅凭本文件
重跑一遍回测，因为缺少：账务动作输入流（公司行动事件、费用 resolver 的输入）、
行情 bar 快照、以及策略侧订单意图（``OrderIntent`` 原始记录）。这些缺口在正式用于
验收前必须补齐或由外部输入一并归档，不得声称「已可完整重放」。
- :func:`load_ledger` / :func:`verify_ledger`：结构校验 + 层 1 对账。
- :func:`write_raw_trades` / :func:`load_raw_trades`：``TradeEvent`` 全字段旁路。
- :func:`compare_trade_events`：层 2 多重集对账（返回逐字段差异）。

本模块只读 core 契约，不接触行情/模型，可在无 GPU、无 parquet 的纯单测中运行。
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

from backtest_core.contracts import ExecutionPhase, ExecutionUpdate, TradeEvent

__all__ = [
    "CompositeObserver",
    "ExecutionLedgerObserver",
    "LAYER2_FIELDS",
    "LedgerVerification",
    "RAW_TRADE_FIELDS",
    "TradeEventComparison",
    "compare_trade_events",
    "ledger_row",
    "load_ledger",
    "load_raw_trades",
    "raw_trade_record",
    "state_summary",
    "verify_ledger",
    "write_raw_trades",
]

LEDGER_FILENAME = "ledger.jsonl"
RAW_TRADES_FILENAME = "trades_raw.jsonl"

# 与 core ``_trade_row`` 的 15 列相比，这里额外保留身份与拒绝原因（含 None 值）。
RAW_TRADE_FIELDS: tuple[str, ...] = tuple(field.name for field in fields(TradeEvent))
_RAW_DATETIME_FIELDS = frozenset({"signal_time", "execution_time"})
_RAW_ENUM_FIELDS = frozenset({"side", "status", "reason"})

# 层 2 投影字段：与 ``TRADE_ARROW_SCHEMA`` 一一对应，顺序即契约。
LAYER2_FIELDS: tuple[str, ...] = (
    "signal_time",
    "execution_time",
    "instrument_id",
    "side",
    "shares",
    "base_price",
    "execution_price",
    "amount",
    "commission",
    "stamp_tax",
    "transfer_fee",
    "slippage_cost",
    "participation",
    "status",
    "reason",
)


def _observer_on_update(observer: object, label: str):
    """observer 契约校验：回调必须可调用；缺回调显式失败而不是静默丢弃事件。"""
    callback = getattr(observer, "on_update", None)
    if not callable(callback):
        raise TypeError(f"{label} must expose a callable on_update, got {type(observer).__name__}")
    return callback


class CompositeObserver:
    """多个 ``ExecutionObserver`` 的顺序扇出；异常不吞、不重排、不短路后续注册。"""

    __slots__ = ("_observers",)

    def __init__(self, observers: Sequence[object]) -> None:
        if isinstance(observers, (str, bytes)) or not isinstance(observers, Sequence):
            raise TypeError(f"observers must be a sequence, got {type(observers).__name__}")
        resolved = tuple(observers)
        if not resolved:
            raise ValueError("observers must not be empty; pass None instead of an empty fan-out")
        for index, observer in enumerate(resolved):
            _observer_on_update(observer, f"observers[{index}]")
        self._observers = resolved

    @property
    def observers(self) -> tuple[object, ...]:
        return self._observers

    def on_update(self, update: ExecutionUpdate) -> None:
        # 顺序回调：先注册先执行；某个 observer 抛错即停止并向上传播（引擎中止）。
        for observer in self._observers:
            observer.on_update(update)

    def __len__(self) -> int:
        return len(self._observers)


def state_summary(state: Any) -> dict[str, Any]:
    """``AccountState`` 关键字段摘要：现金/持仓/冻结/未上市权益（供 SNAPSHOT 核对占用）。

    只读、只取值；不复制账户、不推断 NAV（``AccountState`` 没有 NAV，NAV 由
    ``AccountSnapshot`` 在收盘估值时给出）。
    """
    if state is None:
        return {}
    positions = getattr(state, "positions", {})
    locked = getattr(state, "locked", {})
    entitlements = getattr(state, "unlisted_entitlements", {})
    return {
        "cash": float(getattr(state, "cash", 0.0)),
        "available_cash": float(getattr(state, "available_cash", 0.0)),
        "positions": {str(code): float(shares) for code, shares in dict(positions).items()},
        "locked": {str(code): float(shares) for code, shares in dict(locked).items()},
        "cost": {str(code): float(value) for code, value in dict(getattr(state, "cost", {})).items()},
        "last_marks": {str(code): float(value)
                       for code, value in dict(getattr(state, "last_marks", {})).items()},
        "unlisted_entitlements": {
            str(key): {"instrument_id": str(item.instrument_id), "shares": float(item.shares)}
            for key, item in dict(entitlements).items()
        },
    }


def _active_orders_summary(active_orders: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for order_id, item in dict(active_orders or {}).items():
        summary[str(order_id)] = {
            "instrument_id": str(item.instrument_id),
            "side": item.side.value,
            "remaining_shares": item.remaining_shares,
            "status": str(item.status),
            "episode_id": item.episode_id,
        }
    return summary


def _serialize_trade(trade: TradeEvent | None) -> dict[str, Any] | None:
    if trade is None:
        return None
    return raw_trade_record(trade)


def ledger_row(update: ExecutionUpdate) -> dict[str, Any]:
    """单条更新 → 可 JSON 序列化的证据行（字段固定，便于逐列核对）。

    含 ``pre_state`` / ``post_state`` / ``active_orders``：SNAPSHOT 的账户摘要可用于
    验证送转权益占用与 QUEUED 订单（``active_orders`` 里的 ``LEG_QUEUED``），
    TERMINAL 的摘要用于核对清算卖出的持仓变化。
    """
    return {
        "phase": update.phase.value,
        "event_id": update.event_id,
        "sequence_no": int(update.sequence_no),
        "trading_date": update.trading_date.isoformat(),
        "episode_id": update.episode_id,
        "order_id": update.order_id,
        "attempt_id": update.attempt_id,
        "fill_id": update.fill_id,
        "trade": _serialize_trade(update.trade),
        "status": update.order_status,
        "reason": update.reason,
        "cash_delta": float(update.cash_delta),
        "pre_state": state_summary(update.pre_state),
        "post_state": state_summary(update.post_state),
        "active_orders": _active_orders_summary(update.active_orders),
    }


class ExecutionLedgerObserver:
    """把 ``ExecutionUpdate`` 追加写入 ``ledger.jsonl`` 的可重放证据 observer。

    去重键是 ``(event_id, sequence_no)``：core 的 SNAPSHOT 事件 order_id/fill_id 均为
    ``None``，用三元组 ``(order_id, fill_id, phase)`` 去重会把每日状态全部合并成一条。
    FILL 事件另有 ``fill_id`` 维度去重（同一成交重复投递只记一次）。
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self._path.open("w", encoding="utf-8", newline="\n")
        self._seen_keys: set[tuple[str, int]] = set()
        self._seen_fill_ids: set[str] = set()
        self._written = 0
        self._skipped = 0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def written_count(self) -> int:
        return self._written

    @property
    def skipped_duplicate_count(self) -> int:
        return self._skipped

    def on_update(self, update: ExecutionUpdate) -> None:
        key = (update.event_id, int(update.sequence_no))
        if key in self._seen_keys:
            self._skipped += 1
            return
        if update.phase is ExecutionPhase.FILL:
            if update.fill_id is None:
                raise ValueError("fill phase requires fill_id before ledger insert")
            if update.fill_id in self._seen_fill_ids:
                self._skipped += 1
                return
            self._seen_fill_ids.add(update.fill_id)
        self._seen_keys.add(key)
        self._handle.write(json.dumps(ledger_row(update), ensure_ascii=False) + "\n")
        self._written += 1

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def __enter__(self) -> ExecutionLedgerObserver:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def load_ledger(path: str | Path) -> list[dict[str, Any]]:
    """读取 ``ledger.jsonl``；空行跳过，坏行显式失败（不静默丢证据）。"""
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
    return rows


@dataclass(frozen=True)
class LedgerVerification:
    """ledger 校验结果；``errors`` 为空即通过。"""

    event_count: int
    errors: tuple[str, ...]
    phases: Mapping[str, int]
    order_alignment: Mapping[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _order_id_of(order_result: Any) -> str | None:
    """``OrderResult`` → ``order_id``；core 允许订单无 id（未挂 observer 的旧调用）。"""
    order = getattr(order_result, "order", None)
    order_id = getattr(order, "order_id", None)
    return order_id if isinstance(order_id, str) and order_id.strip() else None


def _status_value(value: Any) -> str | None:
    return None if value is None else str(getattr(value, "value", value))


def _derive_run_id(rows: Sequence[Mapping[str, Any]]) -> str | None:
    """从 ``event_id``（``{run_id}:execution:{n}``）还原 run_id，用于清算订单白名单。"""
    for row in rows:
        event_id = row.get("event_id")
        if isinstance(event_id, str) and ":execution:" in event_id:
            return event_id.rsplit(":execution:", 1)[0]
    return None


def _liquidation_code(order_id: str, run_id: str | None) -> tuple[str, bool] | None:
    """``{run_id}:liquidation:{date}:{code}[:locked]`` → ``(code, is_locked_suffix)``。"""
    if not run_id:
        return None
    prefix = f"{run_id}:liquidation:"
    if not order_id.startswith(prefix):
        return None
    parts = order_id[len(prefix):].split(":")
    if len(parts) < 2 or not parts[1]:
        return None
    return parts[1], len(parts) >= 3 and parts[2] == "locked"


def _position_of(state: Mapping[str, Any] | None, key: str, code: str) -> float:
    if not isinstance(state, Mapping):
        return 0.0
    bucket = state.get(key)
    if not isinstance(bucket, Mapping):
        return 0.0
    value = bucket.get(code, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _is_whitelisted_liquidation(terminal: Mapping[str, Any],
                                fills_by_order: Mapping[str, list[dict[str, Any]]],
                                run_id: str | None) -> bool:
    """系统强平订单白名单：**必须**核对 FILL 事件与账户状态，不能只看 id 前缀。

    core 的 ``_liquidate_positions`` 发 TERMINAL 但不写 ``OrderResult``（`account_runner`），
    因此这类孤立终态是合法路径。判定：
    - 可卖部分（``order_status`` 为 filled/partial）：同 ``order_id`` 必须有一条 SELL FILL，
      且该 FILL 的 ``pre_state.positions[code] > post_state.positions[code]``（确实减仓）；
    - 冻结部分（``order_status == "locked"``）：``order_id`` 必须带 ``:locked`` 后缀、
      ``reason == "locked_position"``，且 ``post_state`` 里该标的同时有持仓与冻结数量。
    其余任何孤立终态一律判错。
    """
    order_id = terminal.get("order_id")
    if not isinstance(order_id, str):
        return False
    parsed = _liquidation_code(order_id, run_id)
    if parsed is None:
        return False
    code, locked_suffix = parsed
    status = _status_value(terminal.get("status"))
    if status == "locked":
        if not locked_suffix or terminal.get("reason") != "locked_position":
            return False
        post = terminal.get("post_state")
        return (_position_of(post, "positions", code) > 0.0
                and _position_of(post, "locked", code) > 0.0)
    if status in ("filled", "partial"):
        if locked_suffix:
            return False
        for fill in fills_by_order.get(order_id, ()):
            trade = fill.get("trade")
            if not isinstance(trade, Mapping):
                continue
            if _status_value(trade.get("side")) != "sell":
                continue
            if str(trade.get("instrument_id")) != code:
                continue
            before = _position_of(fill.get("pre_state"), "positions", code)
            after = _position_of(fill.get("post_state"), "positions", code)
            if before > after:
                return True
        return False
    return False


def _ledger_order_index(rows: Sequence[Mapping[str, Any]]) -> tuple[
        dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    fills: dict[str, list[dict[str, Any]]] = defaultdict(list)
    terminals: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        order_id = row.get("order_id")
        if not isinstance(order_id, str) or not order_id:
            continue
        phase = row.get("phase")
        if phase == ExecutionPhase.FILL.value:
            fills[order_id].append(row)
        elif phase == ExecutionPhase.TERMINAL.value:
            terminals[order_id].append(row)
    return fills, terminals


def _fill_totals(fills: Sequence[Mapping[str, Any]]) -> tuple[int, float]:
    """按 ``fill_id`` 去重后的成交股数与四项现金费用合计。"""
    seen: set[str] = set()
    shares = 0
    fees = 0.0
    for row in fills:
        fill_id = row.get("fill_id")
        if fill_id is None or fill_id in seen:
            continue
        seen.add(str(fill_id))
        trade = row.get("trade")
        if not isinstance(trade, Mapping):
            continue
        shares += int(trade.get("shares", 0))
        for name in ("commission", "stamp_tax", "transfer_fee", "slippage_cost"):
            fees += float(trade.get(name, 0.0) or 0.0)
    return shares, fees


def _verify_order_alignment(rows: Sequence[Mapping[str, Any]],
                            expected_trades: Sequence[Any]) -> tuple[dict[str, int], list[str]]:
    """层 1：``ledger`` ↔ ``OrderResult`` 一对一核对。

    规则（设计 note E 第 5 门）：
    - 有 ``OrderResult`` 的 ``order_id`` 必须**恰好一条**去重 TERMINAL（0 条与 >1 条都错，
      「至多一条」会放过 TERMINAL 全丢）；
    - ``TERMINAL.status`` 必须等于 ``OrderResult.status``；
    - 该订单 ``fill_id`` 去重后的 ``Σ trade.shares`` 必须等于 ``OrderResult.filled_shares``；
    - ``Σ(commission+stamp_tax+transfer_fee+slippage_cost)`` 必须等于 ``OrderResult.fees``；
    - 无 ``order_id`` 的 ``OrderResult`` 计入 ``unalignable`` 并报错；
    - 无 ``OrderResult`` 的 TERMINAL 只允许系统强平（白名单核对 FILL 与账户状态），
      其余一律报错。
    """
    fills_by_order, terminals_by_order = _ledger_order_index(rows)
    run_id = _derive_run_id(rows)
    errors: list[str] = []
    stats = {
        "expected_orders": 0,
        "aligned": 0,
        "unalignable": 0,
        "orphan_terminals": 0,
        "whitelisted_liquidation": 0,
        "status_mismatch": 0,
        "shares_mismatch": 0,
        "fees_mismatch": 0,
    }
    seen_order_ids: set[str] = set()
    for order_result in expected_trades:
        order_id = _order_id_of(order_result)
        if order_id is None:
            stats["unalignable"] += 1
            errors.append("OrderResult without order_id cannot be aligned to a TERMINAL event")
            continue
        if order_id in seen_order_ids:
            errors.append(f"duplicate OrderResult for order_id {order_id!r}")
            continue
        seen_order_ids.add(order_id)
        stats["expected_orders"] += 1
        terminals = terminals_by_order.get(order_id, ())
        if not terminals:
            errors.append(f"order_id {order_id!r} has OrderResult but no TERMINAL event in ledger")
            continue
        if len(terminals) > 1:
            errors.append(
                f"order_id {order_id!r} has {len(terminals)} TERMINAL events, expected exactly 1")
            continue
        terminal = terminals[0]
        terminal_status = _status_value(terminal.get("status"))
        expected_status = _status_value(getattr(order_result, "status", None))
        if terminal_status != expected_status:
            stats["status_mismatch"] += 1
            errors.append(
                f"order_id {order_id!r} status mismatch: TERMINAL={terminal_status!r} "
                f"OrderResult={expected_status!r}")
        shares, fees = _fill_totals(fills_by_order.get(order_id, ()))
        expected_shares = int(getattr(order_result, "filled_shares", 0))
        if shares != expected_shares:
            stats["shares_mismatch"] += 1
            errors.append(
                f"order_id {order_id!r} filled_shares mismatch: ledger={shares} "
                f"OrderResult={expected_shares}")
        expected_fees = float(getattr(order_result, "fees", 0.0) or 0.0)
        if not math.isclose(fees, expected_fees, rel_tol=1e-9, abs_tol=1e-6):
            stats["fees_mismatch"] += 1
            errors.append(
                f"order_id {order_id!r} fees mismatch: ledger={fees!r} "
                f"OrderResult={expected_fees!r}")
        stats["aligned"] += 1
    for order_id, terminals in terminals_by_order.items():
        if order_id in seen_order_ids:
            continue
        for terminal in terminals:
            if _is_whitelisted_liquidation(terminal, fills_by_order, run_id):
                stats["whitelisted_liquidation"] += 1
                continue
            stats["orphan_terminals"] += 1
            status = _status_value(terminal.get("status"))
            errors.append(
                f"order_id {order_id!r} has TERMINAL(status={status!r}) but no OrderResult, "
                "and it is not a verified system-liquidation order")
    return stats, errors


def verify_ledger(path: str | Path,
                  expected_trades: Sequence[Any] | None = None) -> LedgerVerification:
    """校验结构；传入 ``expected_trades``（core ``OrderResult`` 序列）时再执行层 1 对账。

    结构部分：``sequence_no`` 从 1 连续、``event_id`` 唯一、FILL 的 ``fill_id`` 唯一。
    层 1 部分见 :func:`_verify_order_alignment`。
    """
    rows = load_ledger(path)
    errors: list[str] = []
    seen_event_ids: set[str] = set()
    seen_fill_ids: set[str] = set()
    phases: dict[str, int] = {}
    for index, row in enumerate(rows, 1):
        try:
            sequence_no = int(row["sequence_no"])
            event_id = str(row["event_id"])
            phase = str(row["phase"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"row {index} missing required ledger fields: {exc}")
            continue
        phases[phase] = phases.get(phase, 0) + 1
        if sequence_no != index:
            errors.append(f"row {index} sequence_no {sequence_no} is not contiguous")
        if event_id in seen_event_ids:
            errors.append(f"row {index} duplicate event_id {event_id!r}")
        seen_event_ids.add(event_id)
        if phase == ExecutionPhase.FILL.value:
            fill_id = row.get("fill_id")
            if not fill_id:
                errors.append(f"row {index} fill phase without fill_id")
            elif fill_id in seen_fill_ids:
                errors.append(f"row {index} duplicate fill_id {fill_id!r}")
            else:
                seen_fill_ids.add(str(fill_id))
    alignment: dict[str, int] = {}
    if expected_trades is not None:
        if isinstance(expected_trades, (str, bytes)):
            raise TypeError("expected_trades must be a sequence of OrderResult, not a string")
        alignment, alignment_errors = _verify_order_alignment(rows, tuple(expected_trades))
        errors.extend(alignment_errors)
    return LedgerVerification(event_count=len(rows), errors=tuple(errors),
                              phases=dict(sorted(phases.items())),
                              order_alignment=dict(sorted(alignment.items())))


def raw_trade_record(trade: TradeEvent) -> dict[str, Any]:
    """``TradeEvent`` → 全字段可 JSON 记录（枚举写 value，datetime 写 ISO 字符串）。"""
    if not isinstance(trade, TradeEvent):
        raise ValueError(f"trade must be a TradeEvent, got {trade!r}")  # noqa: TRY004
    record: dict[str, Any] = {}
    for name in RAW_TRADE_FIELDS:
        value = getattr(trade, name)
        if name in _RAW_DATETIME_FIELDS:
            record[name] = value.isoformat()
        elif name in _RAW_ENUM_FIELDS:
            record[name] = None if value is None else value.value
        else:
            record[name] = value
    return record


def write_raw_trades(path: str | Path, trades: Iterable[TradeEvent]) -> int:
    """写 ``trades_raw.jsonl``：全部状态（含 skipped/locked）都落盘，返回行数。

    **jsonl 为骨架期格式**：无 schema 版本、无列类型契约，只保证「全字段 + 一行一事件」。
    转 parquet 需显式 bump schema 版本（并同步读侧），因为 ``TRADE_ARROW_SCHEMA`` 只有
    15 列，加身份列属于破坏性变更；在那之前不要用本文件替代 ``trades.parquet``。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for trade in trades:
            handle.write(json.dumps(raw_trade_record(trade), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_raw_trades(path: str | Path) -> list[dict[str, Any]]:
    """读取 ``trades_raw.jsonl``：返回原始字典行（保留 status/reason/身份列）。"""
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
    return rows


# -- 层 2：原始 TradeEvent 多重集 ↔ ResultStore parquet ----------------------

Layer2Tuple = tuple[Any, ...]


def _raw_layer2_tuple(record: Mapping[str, Any]) -> Layer2Tuple:
    """jsonl 行 → 层 2 投影元组；时间从 ISO 串还原为 tz-aware ``datetime``。"""
    values: list[Any] = []
    for name in LAYER2_FIELDS:
        if name not in record:
            raise ValueError(f"raw trade record missing layer-2 field {name!r}")
        value = record[name]
        if name in _RAW_DATETIME_FIELDS:
            values.append(datetime.fromisoformat(value))
        elif name == "shares":
            values.append(int(value))
        elif name in ("instrument_id", "side", "status"):
            values.append(str(value))
        elif name == "reason":
            values.append(None if value is None else str(value))
        else:
            values.append(None if value is None else float(value))
    return tuple(values)


def _event_layer2_tuple(trade: TradeEvent) -> Layer2Tuple:
    """``TradeEvent`` → 层 2 投影元组（枚举取 value，与 parquet 读回一致）。"""
    values: list[Any] = []
    for name in LAYER2_FIELDS:
        value = getattr(trade, name)
        if name in _RAW_ENUM_FIELDS:
            values.append(None if value is None else value.value)
        elif name == "shares":
            values.append(int(value))
        elif name == "instrument_id":
            values.append(str(value))
        else:
            values.append(value)
    return tuple(values)


def _read_result_trades(path: str | Path) -> list[TradeEvent]:
    """从 ``ResultStore`` 目录或 ``trades.parquet`` 文件读回 ``TradeEvent``。"""
    from backtest_core.io import ResultStore

    source = Path(path)
    directory = source if source.is_dir() else source.parent
    return list(ResultStore(directory).read_trades(directory))


@dataclass(frozen=True)
class TradeEventComparison:
    """层 2 多重集对账结果；``errors`` 为空即完全一致。"""

    raw_count: int
    parquet_count: int
    raw_only: int
    parquet_only: int
    field_differences: tuple[str, ...]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _tuple_mapping(values: Layer2Tuple) -> dict[str, Any]:
    return dict(zip(LAYER2_FIELDS, values, strict=True))


def _group_key(values: Layer2Tuple) -> tuple[str, str]:
    mapping = _tuple_mapping(values)
    return str(mapping["instrument_id"]), str(mapping["side"])


def _describe_diff(left: Layer2Tuple, right: Layer2Tuple) -> str:
    left_map = _tuple_mapping(left)
    right_map = _tuple_mapping(right)
    field_notes = [
        f"{name}: raw={left_map[name]!r} parquet={right_map[name]!r}"
        for name in LAYER2_FIELDS if left_map[name] != right_map[name]
    ]
    return "; ".join(field_notes) if field_notes else "no field differs (duplicate count mismatch)"


def _pair_layer2_differences(raw_only: Sequence[Layer2Tuple],
                             parquet_only: Sequence[Layer2Tuple]) -> tuple[list[str], list[str]]:
    """在 ``(instrument_id, side)`` 分组内按序配对，逐字段列出差异。"""
    raw_groups: dict[tuple[str, str], list[Layer2Tuple]] = defaultdict(list)
    parquet_groups: dict[tuple[str, str], list[Layer2Tuple]] = defaultdict(list)
    for item in raw_only:
        raw_groups[_group_key(item)].append(item)
    for item in parquet_only:
        parquet_groups[_group_key(item)].append(item)
    differences: list[str] = []
    unmatched: list[str] = []
    for key in sorted(set(raw_groups) | set(parquet_groups)):
        raw_items = sorted(raw_groups.get(key, ()), key=repr)
        parquet_items = sorted(parquet_groups.get(key, ()), key=repr)
        for index in range(min(len(raw_items), len(parquet_items))):
            differences.append(
                f"{key[0]}/{key[1]}: {_describe_diff(raw_items[index], parquet_items[index])}")
        for leftover in raw_items[len(parquet_items):]:
            unmatched.append(f"missing in parquet: {_tuple_mapping(leftover)!r}")
        for leftover in parquet_items[len(raw_items):]:
            unmatched.append(f"unexpected in parquet: {_tuple_mapping(leftover)!r}")
    return differences, unmatched


def compare_trade_events(raw_path: str | Path,
                         parquet: str | Path | Iterable[TradeEvent]) -> TradeEventComparison:
    """层 2：``trades_raw.jsonl`` ↔ ``ResultStore`` parquet 的完整记录多重集对账。

    两边都来自同一批 ``TradeEvent``（``write_raw_trades`` 与 ``ResultStore.write`` 的输入），
    因此必须**逐位一致**——这是验证「旁路采集无损」的手段。比对字段固定为
    ``LAYER2_FIELDS``（与 ``TRADE_ARROW_SCHEMA`` 一一对应），用 ``Counter`` 保留重复计数，
    **不使用** ``(side, instrument_id, execution_time)`` 唯一化（同日同码同向可有多张订单）。

    ``parquet`` 可以是 ``ResultStore`` 目录、``trades.parquet`` 路径，或已读出的
    ``TradeEvent`` 序列（纯单测用）。
    """
    raw_records = load_raw_trades(raw_path)
    raw_tuples = [_raw_layer2_tuple(record) for record in raw_records]
    if isinstance(parquet, (str, Path)):
        parquet_events = _read_result_trades(parquet)
    else:
        parquet_events = list(parquet)
    parquet_tuples = [_event_layer2_tuple(event) for event in parquet_events]

    raw_counter = Counter(raw_tuples)
    parquet_counter = Counter(parquet_tuples)
    raw_only_counter = raw_counter - parquet_counter
    parquet_only_counter = parquet_counter - raw_counter
    errors: list[str] = []
    if raw_only_counter or parquet_only_counter:
        differences, unmatched = _pair_layer2_differences(
            list(raw_only_counter.elements()), list(parquet_only_counter.elements()))
        errors.extend(f"field difference: {item}" for item in differences)
        errors.extend(unmatched)
    return TradeEventComparison(
        raw_count=len(raw_tuples),
        parquet_count=len(parquet_tuples),
        raw_only=sum(raw_only_counter.values()),
        parquet_only=sum(parquet_only_counter.values()),
        field_differences=tuple(errors),
        errors=tuple(errors),
    )
