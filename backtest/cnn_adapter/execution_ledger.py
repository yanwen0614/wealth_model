"""执行反馈证据骨架：observer 扇出、可重放 ledger、原始 TradeEvent 全字段落盘。

为什么需要：core 的 ``ExecutionUpdate`` 是成交事实的唯一权威来源，但现有链路只把
``TradeEvent`` 的 15 列写进 ``trades.parquet``（``TRADE_ARROW_SCHEMA`` 不含
episode/order/attempt/fill/sequence 身份，且 status=skipped/locked 的拒绝原因虽然
保留，却无法与订单尝试对齐）。分批实验需要「按事件重放」与「按订单尝试核对」两层
证据，故本模块提供：

- :class:`CompositeObserver`：按注册顺序把同一 ``ExecutionUpdate`` 扇出给多个
  observer；任一 observer 抛错立即向上传播（core 契约要求异常中止引擎），不吞异常。
- :class:`ExecutionLedgerObserver`：把每条更新写成 ``ledger.jsonl`` 一行，并按
  ``(event_id, sequence_no)`` 去重（SNAPSHOT 的 order_id/fill_id 均为 ``None``，
  按后两者去重会把每日状态快照全部吞掉），FILL 另按 ``fill_id`` 去重。
- :func:`load_ledger` / :func:`verify_ledger`：重放并校验 ``sequence_no`` 连续、
  ``event_id`` 唯一、FILL 的 ``fill_id`` 唯一；传入 ``expected_trades`` 时再按
  ``order_id`` 对齐订单裁决（已终态订单必须**恰好一条**去重 TERMINAL）。
- :func:`write_raw_trades` / :func:`load_raw_trades`：旁路保存 ``TradeEvent``
  **全字段**（含 status/reason/episode/order/fill/sequence），供后续按 status 分层
  核对；这不是 ``trades.parquet`` 的替代品，只是无损旁证。
- :func:`compare_raw_trades`：把 raw trades 与 ledger 按 ``order_id``（其值唯一确定
  side 与 instrument）拍平成 status 分层投影，逐层比对条数与 shares 合计。

本模块只读 core 契约，不接触行情/模型，可在无 GPU、无 parquet 的纯单测中运行。
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from backtest_core.contracts import ExecutionPhase, ExecutionUpdate, TradeEvent

__all__ = [
    "CompositeObserver",
    "ExecutionLedgerObserver",
    "LedgerVerification",
    "RAW_TRADE_FIELDS",
    "RawTradeComparison",
    "compare_raw_trades",
    "ledger_row",
    "load_ledger",
    "load_raw_trades",
    "raw_trade_record",
    "verify_ledger",
    "write_raw_trades",
]

LEDGER_FILENAME = "ledger.jsonl"
RAW_TRADES_FILENAME = "trades_raw.jsonl"

# 与 core ``_trade_row`` 的 15 列相比，这里额外保留身份与拒绝原因（含 None 值）。
RAW_TRADE_FIELDS: tuple[str, ...] = tuple(field.name for field in fields(TradeEvent))
_RAW_DATETIME_FIELDS = frozenset({"signal_time", "execution_time"})
_RAW_ENUM_FIELDS = frozenset({"side", "status", "reason"})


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


def _serialize_trade(trade: TradeEvent | None) -> dict[str, Any] | None:
    if trade is None:
        return None
    return raw_trade_record(trade)


def ledger_row(update: ExecutionUpdate) -> dict[str, Any]:
    """单条更新 → 可 JSON 序列化的证据行（字段固定，便于逐列核对）。"""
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


def _verify_order_alignment(rows: Sequence[Mapping[str, Any]],
                            expected_trades: Sequence[Any]) -> tuple[dict[str, int], list[str]]:
    """按 ``order_id`` 对齐「core 订单裁决」与「ledger TERMINAL 事件」。

    规则（设计 note 第 3 轮）：已终态的订单必须**恰好一条去重 TERMINAL**；
    「至多一条」会放过缺失终态——那正是分批实验最需要发现的漏报。

    方向性是单向的：core 有 ``OrderResult`` → ledger 必须有且仅有一条 TERMINAL。
    反向（ledger 有 TERMINAL 但无 ``OrderResult``）只计入 ``orphan_terminals``
    **诊断计数**，不算错误——core 的尾日清算会发 TERMINAL 事件但不写
    ``result.order_results``（``account_runner._liquidate_positions``），那是引擎既有
    行为而不是观察者漏挂。``order_id`` 为空的 ``OrderResult`` 无法对齐，计入
    ``unalignable`` 并报错（不静默跳过）。
    """
    terminal_by_order: dict[str, int] = {}
    for row in rows:
        if row.get("phase") != ExecutionPhase.TERMINAL.value:
            continue
        order_id = row.get("order_id")
        if not isinstance(order_id, str) or not order_id.strip():
            continue
        terminal_by_order[order_id] = terminal_by_order.get(order_id, 0) + 1

    errors: list[str] = []
    stats = {"expected_orders": 0, "aligned": 0, "unalignable": 0, "orphan_terminals": 0}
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
        count = terminal_by_order.get(order_id, 0)
        if count == 0:
            errors.append(f"order_id {order_id!r} has OrderResult but no TERMINAL event in ledger")
        elif count > 1:
            errors.append(f"order_id {order_id!r} has {count} TERMINAL events, expected exactly 1")
        else:
            stats["aligned"] += 1
    stats["orphan_terminals"] = sum(
        1 for order_id in terminal_by_order if order_id not in seen_order_ids)
    return stats, errors


def verify_ledger(path: str | Path,
                  expected_trades: Sequence[Any] | None = None) -> LedgerVerification:
    """校验结构；传入 ``expected_trades``（core ``OrderResult`` 序列）时再校验订单对齐。

    结构部分：``sequence_no`` 从 1 连续、``event_id`` 唯一、FILL 的 ``fill_id`` 唯一。
    对齐部分（单向）：每个有 ``order_id`` 的 ``OrderResult`` 在 ledger 中恰好一条 TERMINAL。
    ledger 里 core 未回报的 TERMINAL（如尾日清算，core 不写 ``order_results``）只计入
    ``orphan_terminals`` 诊断计数，不判错。详见 :func:`_verify_order_alignment`。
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


# 可严格比对的两层：``filled``（条数 + shares）与 ``rejected``（条数）。
#
# 为什么不是用户口径的四层（SKIPPED/LOCKED/PARTIAL/FILLED）逐层严格比对：
# 两边能表达的粒度不对称，严格比对会必然失败——
#   * ledger 的非 FILL 事件只带 ``order_status``（``OrderStatus``：filled/partial/
#     rejected），**不带** ``TradeEvent.status``。core 把 SKIPPED 与 LOCKED 都归为
#     ``OrderStatus.REJECTED``（``account_runner._blocked_order`` + ``_reject_limit_order``），
#     因此从 ledger 无法无损还原 skipped/locked 的区分（除非硬编码 reason 码表）。
#   * ``PARTIAL`` 是 ``OrderStatus`` 而非 ``TradeEvent.status``；一个容量截断的部分成交
#     在 raw 里是一条 ``FILLED`` 事件（shares 为实际成交量），**不会**出现 partial 状态。
#     所以把 partial 当作 raw 侧的一层恒为 0，比对毫无意义。
# 故 raw trades 是「按 status 分层」的权威来源，ledger 只在其能表达的粒度上核对：
#   filled   : raw(filled+forced_exit) ↔ ledger(FILL)
#   rejected : raw(skipped+locked)     ↔ ledger(TERMINAL 且 order_status ∈ rejected/locked)
# 逐状态明细（raw 4 层 / ledger 4 种 order_status）作为 ``detail`` 一并返回，供人工核对。
COMPARED_LAYERS: tuple[str, ...] = ("filled", "rejected")

_FILLED_RAW_STATUSES = frozenset({"filled", "forced_exit"})
_REJECTED_RAW_STATUSES = frozenset({"skipped", "locked"})
# ledger 侧用 ``"<phase>:<status>"`` 键，避免 TERMINAL(filled) 与 FILL(filled) 混算。
_FILLED_LEDGER_KEYS = frozenset({"fill:filled", "fill:forced_exit"})
_REJECTED_LEDGER_KEYS = frozenset({"terminal:rejected", "terminal:locked"})


@dataclass(frozen=True)
class RawTradeComparison:
    """``trades_raw`` 与 ``ledger`` 的分层投影比对结果。

    ``compared`` 是严格比对的两层（``filled`` / ``rejected``），值为
    ``{layer: (raw_count, raw_shares, ledger_count, ledger_shares)}``；
    ``raw_detail`` / ``ledger_detail`` 是两侧各自的逐状态明细（不参与判定）。
    ``errors`` 为空即通过。
    """

    compared: Mapping[str, tuple[int, int, int, int]]
    raw_detail: Mapping[str, tuple[int, int]]
    ledger_detail: Mapping[str, tuple[int, int]]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _accumulate(buckets: dict[str, list[int]], layer: str, shares: int) -> None:
    buckets.setdefault(layer, [0, 0])
    buckets[layer][0] += 1
    buckets[layer][1] += shares


def _raw_detail(records: Iterable[Mapping[str, Any]]) -> dict[str, tuple[int, int]]:
    """raw 侧逐 ``TradeEvent.status`` 明细；缺 ``order_id`` 的记录显式失败。"""
    buckets: dict[str, list[int]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"records must be mappings, got {type(record).__name__}")
        if record.get("order_id") is None:
            raise ValueError("raw record without 'order_id' cannot be compared by order")
        status = record.get("status")
        if not isinstance(status, str) or not status:
            raise ValueError(f"raw record has invalid status {status!r}")
        shares = record.get("shares")
        if isinstance(shares, bool) or not isinstance(shares, int) or shares < 0:
            raise ValueError(f"raw 'shares' must be a non-negative int, got {shares!r}")
        _accumulate(buckets, status, shares)
    return {key: (count, total) for key, (count, total) in buckets.items()}


def _ledger_detail(records: Iterable[Mapping[str, Any]]) -> dict[str, tuple[int, int]]:
    """ledger 侧明细，键为 ``"<phase>:<status>"``（FILL 取 ``trade.status``）。

    带 phase 前缀是必须的：``TERMINAL(filled)`` 与 ``FILL(filled)`` 的 status 字面量相同，
    不区分相位会把同一次成交数两遍。
    """
    buckets: dict[str, list[int]] = {}
    for row in records:
        if not isinstance(row, Mapping):
            raise TypeError(f"ledger rows must be mappings, got {type(row).__name__}")
        phase = row.get("phase")
        if not isinstance(phase, str) or not phase:
            raise ValueError(f"ledger row has invalid phase {phase!r}")
        if phase == ExecutionPhase.FILL.value:
            trade = row.get("trade")
            if not isinstance(trade, Mapping):
                raise ValueError("ledger fill row without trade payload")
            status = trade.get("status")
            shares = trade.get("shares")
        else:
            status = row.get("status") or "none"
            shares = 0
        if not isinstance(status, str) or not status:
            raise ValueError(f"ledger row has invalid status {status!r}")
        if isinstance(shares, bool) or not isinstance(shares, int) or shares < 0:
            raise ValueError(f"ledger 'shares' must be a non-negative int, got {shares!r}")
        _accumulate(buckets, f"{phase}:{status}", shares)
    return {key: (count, total) for key, (count, total) in buckets.items()}


def _fold(detail: Mapping[str, tuple[int, int]], keys: Iterable[str]) -> tuple[int, int]:
    count = 0
    shares = 0
    for key in keys:
        bucket = detail.get(key)
        if bucket is not None:
            count += bucket[0]
            shares += bucket[1]
    return count, shares


def _identity_triples(records: Iterable[Mapping[str, Any]],
                      *, side_key: str, code_key: str) -> dict[str, tuple[str, str]]:
    """``order_id → (side, code)``；同一订单出现两种 (side, code) 视为证据不一致。

    ``order_id`` 在 core 中唯一确定一次订单尝试，因此 ``(order_id, side, code)`` 分组
    等价于按 ``order_id`` 分组；这个函数只用于把「分组键自相矛盾」的情况显式暴露。
    """
    triples: dict[str, tuple[str, str]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"records must be mappings, got {type(record).__name__}")
        order_id = record.get("order_id")
        if not isinstance(order_id, str) or not order_id:
            raise ValueError("record without 'order_id' cannot be grouped by (order_id, side, code)")
        pair = (str(record.get(side_key)), str(record.get(code_key)))
        previous = triples.get(order_id)
        if previous is not None and previous != pair:
            raise ValueError(
                f"order_id {order_id!r} maps to both {previous!r} and {pair!r}; "
                "evidence is inconsistent")
        triples[order_id] = pair
    return triples


def compare_raw_trades(raw_path: str | Path, ledger_path: str | Path) -> RawTradeComparison:
    """按状态分层比对 ``trades_raw.jsonl`` 与 ``ledger.jsonl`` 的条数与 shares 合计。

    严格比对两层（见模块常量 ``COMPARED_LAYERS`` 的注释说明粒度不对称的原因）：

    - ``filled``：raw 的 ``filled/forced_exit`` ↔ ledger 的 ``FILL`` 事件（条数 + shares）；
    - ``rejected``：raw 的 ``skipped/locked`` ↔ ledger 的 ``TERMINAL`` 且
      ``order_status ∈ {rejected, locked}``（条数）。

    逐状态明细（raw 的 4 种 ``TradeEvent.status``、ledger 的 4 种 ``order_status``）在
    ``raw_detail`` / ``ledger_detail`` 里返回，供人工核对 SKIPPED/LOCKED/PARTIAL 的分布；
    它们不参与判定，因为 ledger 无法无损还原 skipped↔locked，而 PARTIAL 只存在于
    ``OrderStatus``。

    分组键：``(order_id, side, code)``。``order_id`` 在 core 中唯一确定一次订单尝试，
    故该分组等价于按 ``order_id`` 分组；两侧都先校验「同一 ``order_id`` 的 side/code
    自相矛盾」并显式失败，防止把错配证据当成一致。
    """
    raw_rows = load_raw_trades(raw_path)
    ledger_rows = load_ledger(ledger_path)
    raw_triples = _identity_triples(raw_rows, side_key="side", code_key="instrument_id")
    ledger_triples = _identity_triples(
        [row["trade"] for row in ledger_rows if isinstance(row.get("trade"), Mapping)],
        side_key="side", code_key="instrument_id")
    shared = sorted(set(raw_triples) & set(ledger_triples))
    identity_errors = [
        f"order_id {order_id!r} identifies {raw_triples[order_id]!r} in raw but "
        f"{ledger_triples[order_id]!r} in ledger"
        for order_id in shared if raw_triples[order_id] != ledger_triples[order_id]
    ]
    raw_detail = _raw_detail(raw_rows)
    ledger_detail = _ledger_detail(ledger_rows)
    compared: dict[str, tuple[int, int, int, int]] = {
        "filled": (*_fold(raw_detail, _FILLED_RAW_STATUSES),
                   *_fold(ledger_detail, _FILLED_LEDGER_KEYS)),
        "rejected": (*_fold(raw_detail, _REJECTED_RAW_STATUSES),
                     *_fold(ledger_detail, _REJECTED_LEDGER_KEYS)),
    }
    errors: list[str] = list(identity_errors)
    for layer in COMPARED_LAYERS:
        raw_count, raw_shares, ledger_count, ledger_shares = compared[layer]
        if (raw_count, raw_shares) != (ledger_count, ledger_shares):
            errors.append(
                f"layer {layer!r} mismatch: raw={(raw_count, raw_shares)!r} "
                f"ledger={(ledger_count, ledger_shares)!r}")
    return RawTradeComparison(
        compared=dict(compared),
        raw_detail=dict(sorted(raw_detail.items())),
        ledger_detail=dict(sorted(ledger_detail.items())),
        errors=tuple(errors),
    )
