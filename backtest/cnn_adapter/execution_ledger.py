"""执行证据骨架：observer 扇出、可重放 ledger、原始 TradeEvent 全字段旁路、两层对账。

实现依据：docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md
（678 行审定稿，sha256=ad7536b6f9310b4fd093af0b291a0a179802e59c4ee5dbd5e9f2e820794a68b0）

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
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date, datetime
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


# 强平 order_id 的严格尾部：``<YYYY-MM-DD>:<code>[:locked]``，不允许多余后缀。
_LIQUIDATION_TAIL = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2}):(?P<code>[^:]+?)(?P<locked>:locked)?$")


def _parse_iso_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _parse_liquidation_order_id(order_id: Any, run_id: str | None,
                                trading_date: Any) -> tuple[str, bool] | None:
    """严格解析强平 ``order_id``：``{run_id}:liquidation:<YYYY-MM-DD>:<code>[:locked]``。

    与「只看前缀」不同，这里要求：
    - 前缀必须与 ledger 推导出的 ``run_id`` 完全一致；
    - 尾部必须**恰好**是 ISO 日期 + 代码 + 可选 ``:locked``，任何多余段（如
      ``:unexpected:suffix``）都拒绝；
    - 日期必须可被 ``date.fromisoformat`` 解析且能原样回写（拒绝 ``2026-1-2`` 之类）；
    - 日期必须等于该事件的 ``trading_date``（来源日与事件日一致）。
    """
    if not run_id or not isinstance(order_id, str):
        return None
    prefix = f"{run_id}:liquidation:"
    if not order_id.startswith(prefix):
        return None
    match = _LIQUIDATION_TAIL.match(order_id[len(prefix):])
    if match is None:
        return None
    raw_date = match.group("date")
    parsed_date = _parse_iso_date(raw_date)
    if parsed_date is None or parsed_date.isoformat() != raw_date:
        return None
    event_date = _parse_iso_date(trading_date)
    if event_date is None or event_date != parsed_date:
        return None
    return match.group("code"), match.group("locked") is not None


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
    """系统强平订单白名单：来源 ID 全结构 + 事件日 + 状态 + 数量四重核对。

    core 的 ``_liquidate_positions`` 发 TERMINAL 但不写 ``OrderResult``
    （``account_runner`` 两次 ``_notify_observer``），因此这类孤立终态是合法路径。
    放行条件（任一不满足即判错）：

    1. **来源**：``order_id`` 严格符合 ``{run_id}:liquidation:<date>:<code>[:locked]``，
       无多余后缀，且 ``<date>`` 等于该 TERMINAL 的 ``trading_date``；
    2. **可卖腿**（``order_status ∈ {filled, partial}``）：
       - 无 ``:locked`` 后缀，``attempt_id == f"{order_id}:attempt:1"``；
       - 该 ``order_id`` **恰好一条** FILL，且 ``attempt_id``/``fill_id`` 也符合 core
         命名（``...:attempt:1`` / ``...:attempt:1:fill:1``）；
       - FILL 的 ``status`` 与 ``reason`` 均为 ``forced_exit``（普通 filled SELL 不能
         冒充强平），``side=sell``、``instrument_id=code``、``execution_time`` 日期等于
         强平日；
       - ``pre_state.positions[code] - post_state.positions[code] == trade.shares``；
       - TERMINAL 的 ``post_state`` 必须等于该 FILL 的 ``post_state``（状态链不断裂）；
    3. **冻结腿**（``order_status == "locked"``）：
       - 必须带 ``:locked`` 后缀，``reason == "locked_position"``，``attempt_id is None``，
         且**没有**任何 FILL；
       - ``pre_state``/``post_state`` 的持仓必须相同且为正（core 不卖出冻结仓），
         且 ``0 < locked[code] <= positions[code]``。
    """
    order_id = terminal.get("order_id")
    if not isinstance(order_id, str):
        return False
    parsed = _parse_liquidation_order_id(order_id, run_id, terminal.get("trading_date"))
    if parsed is None:
        return False
    code, locked_suffix = parsed
    status = _status_value(terminal.get("status"))
    attempt_id = terminal.get("attempt_id")
    fills = fills_by_order.get(order_id, ())

    if status == "locked":
        if not locked_suffix or terminal.get("reason") != "locked_position":
            return False
        if attempt_id is not None or fills:
            return False
        held_pre = _position_of(terminal.get("pre_state"), "positions", code)
        held_post = _position_of(terminal.get("post_state"), "positions", code)
        locked_post = _position_of(terminal.get("post_state"), "locked", code)
        return held_pre > 0.0 and held_post == held_pre and 0.0 < locked_post <= held_post

    if status in ("filled", "partial"):
        if locked_suffix or attempt_id != f"{order_id}:attempt:1":
            return False
        if len(fills) != 1:
            return False
        fill = fills[0]
        if fill.get("trading_date") != terminal.get("trading_date"):
            return False
        if fill.get("attempt_id") != f"{order_id}:attempt:1":
            return False
        if str(fill.get("fill_id")) != f"{order_id}:attempt:1:fill:1":
            return False
        trade = fill.get("trade")
        if not isinstance(trade, Mapping):
            return False
        if _status_value(trade.get("status")) != "forced_exit":
            return False
        if _status_value(trade.get("reason")) != "forced_exit":
            return False
        if _status_value(trade.get("side")) != "sell":
            return False
        if str(trade.get("instrument_id")) != code:
            return False
        shares = trade.get("shares")
        if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
            return False
        execution_time = _parse_iso_datetime(trade.get("execution_time"))
        event_date = _parse_iso_date(terminal.get("trading_date"))
        if execution_time is None or event_date is None or execution_time.date() != event_date:
            return False
        held_pre = _position_of(fill.get("pre_state"), "positions", code)
        held_post = _position_of(fill.get("post_state"), "positions", code)
        if held_pre - held_post != shares:
            return False
        if terminal.get("post_state") != fill.get("post_state"):
            return False
        return True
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


def _unique_fills(fills: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """按 ``fill_id`` 去重后的 FILL 行（保持首次出现顺序）。"""
    seen: set[str] = set()
    unique: list[Mapping[str, Any]] = []
    for row in fills:
        fill_id = row.get("fill_id")
        if fill_id is None or str(fill_id) in seen:
            continue
        seen.add(str(fill_id))
        unique.append(row)
    return unique


def _order_identity(order_result: Any) -> tuple[str | None, str | None, str | None]:
    """``OrderResult`` → ``(instrument_id, side, order_id)``（值域与 ledger 同形）。"""
    order = getattr(order_result, "order", None)
    if order is None:
        return None, None, None
    return (str(getattr(order, "instrument_id", "") or "") or None,
            _status_value(getattr(order, "side", None)),
            _order_id_of(order_result))


def _verify_fill_details(order_id: str, order_result: Any,
                         fills: Sequence[Mapping[str, Any]],
                         errors: list[str], stats: dict[str, int]) -> None:
    """逐笔核对 FILL 的身份与价格（层 2 相等**不能**替代表征这一层的错配）。

    「同 ``order_id`` 但 ``instrument_id``/``side`` 不同、或价格被改成另一个数」在层 2
    里可能是自洽的（两边一致地错），只有层 1 能发现——所以这里必须逐笔检查：

    - ``instrument_id`` 与 ``side`` 必须等于该订单自身（``OrderResult.order``）；
    - 每笔 FILL 的 ``execution_price`` 必须为正且等于 ``OrderResult.fill_price``
      （多笔部分成交时取最后一笔，与 core 的 ``outcome.fill_price`` 语义一致）；
    - ``amount`` 必须等于 ``shares × execution_price``（容差 1e-6）；
    - FILL 的 ``status`` 必须是成交类（``filled``/``forced_exit``），
      ``reason`` 只能为 ``None``/``forced_exit``；
    - 买入侧 ``Σ -cash_delta`` 与卖出侧 ``Σ cash_delta`` 按方向核对净现金：
      买入 = ``amount + commission + stamp_tax + transfer_fee``，
      卖出 = ``amount - (commission + stamp_tax + transfer_fee)``。
      ``slippage_cost`` 已内嵌成交价（``amount = shares × execution_price``），
      **不**再单独从现金里扣一次；它只用于与 ``OrderResult.fees`` 对账。
    """
    instrument_id, side, _ = _order_identity(order_result)
    unique = _unique_fills(fills)
    cash_total = 0.0
    amount_total = 0.0
    cash_fee_total = 0.0
    last_price: float | None = None
    for row in unique:
        trade = row.get("trade")
        if not isinstance(trade, Mapping):
            errors.append(f"order_id {order_id!r} FILL without trade payload")
            stats["fill_detail_mismatch"] += 1
            continue
        fill_id = row.get("fill_id")
        trade_instrument = str(trade.get("instrument_id") or "") or None
        trade_side = _status_value(trade.get("side"))
        if trade_instrument != instrument_id or trade_side != side:
            stats["fill_detail_mismatch"] += 1
            errors.append(
                f"order_id {order_id!r} fill {fill_id!r} identity mismatch: "
                f"ledger=({trade_instrument!r}, {trade_side!r}) "
                f"OrderResult=({instrument_id!r}, {side!r})")
        fill_status = _status_value(trade.get("status"))
        fill_reason = _status_value(trade.get("reason"))
        if fill_status not in ("filled", "forced_exit") or fill_reason not in (None, "forced_exit"):
            stats["fill_detail_mismatch"] += 1
            errors.append(
                f"order_id {order_id!r} fill {fill_id!r} is not a real fill: "
                f"status={fill_status!r} reason={fill_reason!r}")
        price = trade.get("execution_price")
        if not isinstance(price, (int, float)) or isinstance(price, bool) or not price > 0:
            stats["fill_detail_mismatch"] += 1
            errors.append(f"order_id {order_id!r} fill {fill_id!r} has invalid execution_price {price!r}")
            continue
        last_price = float(price)
        shares = trade.get("shares")
        amount = trade.get("amount")
        if isinstance(shares, int) and not isinstance(shares, bool) and isinstance(amount, (int, float)):
            if not math.isclose(float(amount), shares * last_price, rel_tol=1e-9, abs_tol=1e-6):
                stats["fill_detail_mismatch"] += 1
                errors.append(
                    f"order_id {order_id!r} fill {fill_id!r} amount mismatch: "
                    f"ledger={amount!r} shares×price={shares * last_price!r}")
            amount_total += float(amount)
        cash_delta = row.get("cash_delta")
        if isinstance(cash_delta, (int, float)) and not isinstance(cash_delta, bool):
            cash_total += -float(cash_delta) if side == "buy" else float(cash_delta)
        for name in ("commission", "stamp_tax", "transfer_fee"):
            cash_fee_total += float(trade.get(name, 0.0) or 0.0)
    expected_price = getattr(order_result, "fill_price", None)
    if unique and expected_price is not None:
        if last_price is None or not math.isclose(last_price, float(expected_price),
                                                 rel_tol=1e-9, abs_tol=1e-6):
            stats["fill_detail_mismatch"] += 1
            errors.append(
                f"order_id {order_id!r} fill price mismatch: ledger={last_price!r} "
                f"OrderResult={expected_price!r}")
    elif unique and expected_price is None:
        stats["fill_detail_mismatch"] += 1
        errors.append(f"order_id {order_id!r} has FILL events but OrderResult.fill_price is None")
    if unique:
        # core：apply_buy 扣 amount+三项费用；apply_sell 收 amount-三项费用。
        # slippage_cost 已内嵌 execution_price，不参与现金公式（否则会二次扣减）。
        expected_cash = (amount_total + cash_fee_total if side == "buy"
                         else amount_total - cash_fee_total)
        if not math.isclose(cash_total, expected_cash, rel_tol=1e-9, abs_tol=1e-6):
            stats["cash_mismatch"] += 1
            formula = "amount+fees" if side == "buy" else "amount-fees"
            errors.append(
                f"order_id {order_id!r} cash mismatch ({side}): ledger={cash_total!r} "
                f"{formula}={expected_cash!r} (amount={amount_total!r}, "
                f"cash_fees={cash_fee_total!r})")


def _verify_order_alignment(rows: Sequence[Mapping[str, Any]],
                            expected_trades: Sequence[Any]) -> tuple[dict[str, int], list[str]]:
    """层 1：``ledger`` ↔ ``OrderResult`` 一对一核对。

    规则（设计 note E 第 5 门）：
    - 有 ``OrderResult`` 的 ``order_id`` 必须**恰好一条**去重 TERMINAL（0 条与 >1 条都错，
      「至多一条」会放过 TERMINAL 全丢）；
    - ``TERMINAL.status`` 必须等于 ``OrderResult.status``；
    - **逐笔**核对 FILL 的 ``instrument_id`` / ``side`` / ``execution_price`` / ``amount``
      / 净 ``cash_delta``（见 :func:`_verify_fill_details`）——层 2 相等不能代替这一层；
      净现金按方向计算：买入 ``amount + 三项费用``，卖出 ``amount - 三项费用``
    - 该订单 ``fill_id`` 去重后的 ``Σ trade.shares`` 必须等于 ``OrderResult.filled_shares``；
    - ``Σ(commission+stamp_tax+transfer_fee+slippage_cost)`` 必须等于 ``OrderResult.fees``；
    - 无 ``order_id`` 的 ``OrderResult`` 计入 ``unalignable`` 并报错；
    - 无 ``OrderResult`` 的 TERMINAL 只允许系统强平（白名单核对来源/事件日/FILL/状态），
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
        "fill_detail_mismatch": 0,
        "cash_mismatch": 0,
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
        own_fills = fills_by_order.get(order_id, ())
        _verify_fill_details(order_id, order_result, own_fills, errors, stats)
        shares, fees = _fill_totals(own_fills)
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
