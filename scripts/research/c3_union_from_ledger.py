"""判据 #3 只读校验：从 ``ledger.jsonl`` 重建逐日占用并集。

占用定义与 ``ExecutionOccupancy``（``backtest/cnn_adapter/occupancy.py``）逐项一致：

    occupied = {code : positions[code] > 0}
             ∪ {code : locked[code] > 0}
             ∪ {instrument_id : unlisted_entitlements[*].shares > 0}

判据 #3 要求任意交易日 **并集峰值 ≤ 10**。``ledger.jsonl`` 的 ``post_state`` 是唯一
可核的原始证据，因此这里只读 ledger、不重跑引擎、不读行情。

三个口径分别给出（互相不可替代，必须一起看）：

- ``row_post_state``：每条 ledger 行的 ``post_state``（事件粒度，含同日多条）；
- ``all_states_pre_post``：额外展开 ``pre_state``，与「pre+post 共 2N 个状态」的既有
  记账口径对齐；
- ``daily_decision``：**策略看到的每日状态**——当日最后一条非 SNAPSHOT 事件的
  ``post_state``；当日没有订单执行时退回该日第一条 SNAPSHOT 的 ``post_state``
  （与 ``scripts/research/gate1_compare.py`` 的 ``occupied_codes_at_decision`` 同语义）。

用法::

    python -m scripts.research.c3_union_from_ledger --ledger logs/.../F1/ledger.jsonl
    python -m scripts.research.c3_union_from_ledger --ledger ... --json-out tmp/c3.json

**本脚本自包含**：不 import ``gate1_compare``（避免研究脚本互相依赖）。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "MAX_HOLDINGS",
    "load_ledger",
    "occupied_codes",
    "state_counts",
    "summarize_ledger",
]

MAX_HOLDINGS = 10


def load_ledger(path: str | Path) -> list[dict[str, Any]]:
    """读 ``ledger.jsonl``；空行跳过，坏行显式失败（不静默丢证据）。"""
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
    return rows


def _positive_codes(bucket: Any) -> set[str]:
    """``{code: shares}`` → ``shares > 0`` 的 code 集合（缺字段按 0 处理）。"""
    if not isinstance(bucket, Mapping):
        return set()
    codes: set[str] = set()
    for code, shares in bucket.items():
        try:
            if float(shares) > 0.0:
                codes.add(str(code))
        except (TypeError, ValueError):
            continue
    return codes


def _entitlement_codes(bucket: Any) -> set[str]:
    """未上市权益：``shares > 0`` 的 ``instrument_id`` 集合（按 code 去重）。"""
    if not isinstance(bucket, Mapping):
        return set()
    codes: set[str] = set()
    for item in bucket.values():
        if not isinstance(item, Mapping):
            continue
        try:
            shares = float(item.get("shares") or 0.0)
        except (TypeError, ValueError):
            continue
        if shares > 0.0:
            code = item.get("instrument_id")
            if code is not None:
                codes.add(str(code))
    return codes


def occupied_codes(state: Any) -> frozenset[str]:
    """单个 ``post_state``/``pre_state`` → 占用 code 集合（并集口径）。"""
    if not isinstance(state, Mapping):
        return frozenset()
    codes = _positive_codes(state.get("positions"))
    codes |= _positive_codes(state.get("locked"))
    codes |= _entitlement_codes(state.get("unlisted_entitlements"))
    return frozenset(codes)


def state_counts(state: Any) -> dict[str, Any]:
    """单状态分量计数：positions / locked / 权益的**正股数** code 个数与并集。"""
    if not isinstance(state, Mapping):
        return {"positions": 0, "locked": 0, "entitlements": 0, "union": 0}
    positions = _positive_codes(state.get("positions"))
    locked = _positive_codes(state.get("locked"))
    entitlements = _entitlement_codes(state.get("unlisted_entitlements"))
    union = positions | locked | entitlements
    return {
        "positions": len(positions),
        "locked": len(locked),
        "entitlements": len(entitlements),
        "union": len(union),
    }


def _scope(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """一组 ``(label, state)`` → 峰值/超限计数/退化计数与逐状态明细。"""
    states: list[dict[str, Any]] = []
    peak = 0
    peak_labels: list[str] = []
    over: list[str] = []
    not_equal_positions = 0
    for label, state in pairs:
        counts = state_counts(state)
        counts["label"] = label
        states.append(counts)
        if counts["union"] > peak:
            peak = counts["union"]
            peak_labels = [label]
        elif counts["union"] == peak:
            peak_labels.append(label)
        if counts["union"] > MAX_HOLDINGS:
            over.append(label)
        if counts["union"] != counts["positions"]:
            not_equal_positions += 1
    return {
        "n_states": len(states),
        "peak_union": int(peak),
        "n_union_gt_max_holdings": len(over),
        "union_gt_max_holdings_labels": over,
        "n_union_ne_positions": int(not_equal_positions),
        "peak_labels": peak_labels[:20],
        "states": states,
    }


def _daily_decision_states(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, Any]]:
    """逐交易日决策时状态（gate1_compare 同语义）。"""
    snapshots: dict[str, list[tuple[int, Any]]] = {}
    last_action: dict[str, tuple[int, Any]] = {}
    for row in rows:
        day = str(row.get("trading_date"))
        sequence_no = int(row.get("sequence_no"))
        state = row.get("post_state") or {}
        if str(row.get("phase")) == "snapshot":
            snapshots.setdefault(day, []).append((sequence_no, state))
        elif day not in last_action or sequence_no > last_action[day][0]:
            last_action[day] = (sequence_no, state)
    pairs: list[tuple[str, Any]] = []
    for day in sorted(set(snapshots) | set(last_action)):
        if day in last_action:
            pairs.append((day, last_action[day][1]))
        else:
            pairs.append((day, min(snapshots[day], key=lambda item: item[0])[1]))
    return pairs


def summarize_ledger(ledger_path: str | Path) -> dict[str, Any]:
    """``ledger.jsonl`` → 三个口径的并集统计（JSON 可序列化）。"""
    rows = load_ledger(ledger_path)
    row_post = _scope([(f"row[{i}]", row.get("post_state") or {})
                       for i, row in enumerate(rows)])
    all_states: list[tuple[str, Any]] = []
    for i, row in enumerate(rows):
        all_states.append((f"row[{i}].pre", row.get("pre_state") or {}))
        all_states.append((f"row[{i}].post", row.get("post_state") or {}))
    pre_post = _scope(all_states)
    daily = _scope(_daily_decision_states(rows))
    phases: dict[str, int] = {}
    for row in rows:
        phase = str(row.get("phase"))
        phases[phase] = phases.get(phase, 0) + 1
    return {
        "ledger": str(ledger_path),
        "event_count": len(rows),
        "phases": dict(sorted(phases.items())),
        "max_holdings": MAX_HOLDINGS,
        "scope_row_post_state": row_post,
        "scope_all_states_pre_post": pre_post,
        "scope_daily_decision": daily,
    }


def _print_summary(report: Mapping[str, Any]) -> None:
    print(f"ledger: {report['ledger']}")
    print(f"事件数: {report['event_count']}  阶段分布: {report['phases']}")
    titles = {
        "scope_row_post_state": "逐事件 post_state",
        "scope_all_states_pre_post": "全部 pre+post 状态",
        "scope_daily_decision": "逐日决策时状态",
    }
    for key, title in titles.items():
        scope = report[key]
        print(f"\n[{title}] 状态数={scope['n_states']}")
        print(f"  并集峰值={scope['peak_union']}"
              f"（判据 #3 上限 {report['max_holdings']}）")
        print(f"  union > {report['max_holdings']} 的状态数="
              f"{scope['n_union_gt_max_holdings']}")
        print(f"  union != positions 的状态数={scope['n_union_ne_positions']}")
        peak_examples = scope["peak_labels"][:3]
        if peak_examples:
            print(f"  峰值状态示例: {peak_examples}")
        over = scope["union_gt_max_holdings_labels"]
        if over:
            print(f"  超限状态: {over[:10]}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="从 ledger.jsonl 重建判据 #3 的占用并集（只读）")
    parser.add_argument("--ledger", required=True, help="ledger.jsonl 路径")
    parser.add_argument("--json-out", default=None,
                        help="可选：把完整报告（含逐状态明细）写到该 JSON 路径")
    args = parser.parse_args(argv)
    ledger = Path(args.ledger)
    if not ledger.is_file():
        print(f"[error] ledger 不存在: {ledger}", file=sys.stderr)
        return 2
    report = summarize_ledger(ledger)
    _print_summary(report)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON 报告已写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
