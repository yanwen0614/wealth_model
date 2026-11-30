"""判据 #3 只读校验：从 ``ledger.jsonl`` 重建逐日占用并集（fail-closed）。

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

**有效性（validity）语义**——只有 ``validity == "ok"`` 时峰值才有意义：

- ``ok``：每个事件的 ``pre_state`` / ``post_state`` 都完整（含三个 bucket，允许空
  字典 ``{}``），且所有 ``shares`` 都是有限非负数；
- ``empty``：ledger 有 0 个事件。空证据**不能**当作「并集 0、合规」；
- ``incomplete``：缺必要字段、bucket 类型错误、``shares`` 为字符串/NaN/inf/负数、
  正股权益缺 ``instrument_id`` 等。``problems`` 逐条列出行号与字段。

``validity != "ok"`` 时三个 scope 的 ``peak_union`` / ``n_union_gt_max_holdings`` /
``n_union_ne_positions`` 一律为 ``None``（不是 0），``states`` 为空，CLI 退出码为 3。
调用方**不得**把缺失的证据读成「并集 0」。

用法::

    python -m scripts.research.c3_union_from_ledger --ledger logs/.../F1/ledger.jsonl
    python -m scripts.research.c3_union_from_ledger --ledger ... --json-out tmp/c3.json

**本脚本自包含**：不 import ``gate1_compare``（避免研究脚本互相依赖）。

**边界**：``validity == "ok"`` 只证明「这份 ledger 自身结构完整」，**不**证明 ledger
对该 fold / 日期范围 / 策略配置的覆盖完整；峰值只是给定该覆盖范围的条件性统计。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "LedgerValidationError",
    "MAX_HOLDINGS",
    "load_ledger",
    "occupied_codes",
    "state_counts",
    "summarize_ledger",
    "validate_rows",
]

MAX_HOLDINGS = 10

STATE_BUCKETS = ("positions", "locked", "unlisted_entitlements")
STATE_FIELDS = ("pre_state", "post_state")


class LedgerValidationError(ValueError):
    """ledger 证据不完整或非法（fail-closed，不静默当空仓）。"""


def _invalid(where: str, reason: str) -> LedgerValidationError:
    return LedgerValidationError(f"{where}: {reason}")


def load_ledger(path: str | Path) -> list[dict[str, Any]]:
    """读 ``ledger.jsonl``；空行跳过，坏行/非对象行显式失败（不静默丢证据）。"""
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


def _share_value(where: str, value: Any) -> float:
    """``shares`` 必须是有限非负数值；字符串/NaN/inf/负数/布尔一律显式失败。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid(where, f"shares must be a number, got {type(value).__name__} {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise _invalid(where, f"shares must be finite, got {number!r}")
    if number < 0.0:
        raise _invalid(where, f"shares must be >= 0, got {number!r}")
    return number


def _bucket_items(bucket: Any, *, where: str) -> Mapping[Any, Any]:
    if not isinstance(bucket, Mapping):
        raise _invalid(where, f"must be an object, got {type(bucket).__name__}")
    return bucket


def _positive_codes(bucket: Any, *, where: str) -> set[str]:
    """``{code: shares}`` → ``shares > 0`` 的 code 集合（零股合法，不算占用）。"""
    codes: set[str] = set()
    for code, shares in _bucket_items(bucket, where=where).items():
        if _share_value(f"{where}[{code!r}]", shares) > 0.0:
            codes.add(str(code))
    return codes


def _entitlement_codes(bucket: Any, *, where: str) -> set[str]:
    """未上市权益：``shares > 0`` 的 ``instrument_id`` 集合（按 code 去重）。"""
    codes: set[str] = set()
    for key, item in _bucket_items(bucket, where=where).items():
        item_where = f"{where}[{key!r}]"
        if not isinstance(item, Mapping):
            raise _invalid(item_where, f"must be an object, got {type(item).__name__}")
        if "shares" not in item:
            raise _invalid(f"{item_where}.shares", "missing")
        if _share_value(f"{item_where}.shares", item["shares"]) <= 0.0:
            continue
        code = item.get("instrument_id")
        if not isinstance(code, str) or not code:
            raise _invalid(
                f"{item_where}.instrument_id",
                "missing or not a non-empty string while shares > 0")
        codes.add(code)
    return codes


def _occupied_components(state: Any, *, where: str) -> tuple[set[str], set[str], set[str]]:
    if not isinstance(state, Mapping):
        raise _invalid(where, f"state must be an object, got {type(state).__name__}")
    missing = [bucket for bucket in STATE_BUCKETS if bucket not in state]
    if missing:
        raise _invalid(where, f"missing bucket(s): {', '.join(missing)}")
    positions = _positive_codes(state["positions"], where=f"{where}.positions")
    locked = _positive_codes(state["locked"], where=f"{where}.locked")
    entitlements = _entitlement_codes(
        state["unlisted_entitlements"], where=f"{where}.unlisted_entitlements")
    return positions, locked, entitlements


def occupied_codes(state: Any, *, where: str = "state") -> frozenset[str]:
    """单个 ``post_state``/``pre_state`` → 占用 code 集合（并集口径）。"""
    positions, locked, entitlements = _occupied_components(state, where=where)
    return frozenset(positions | locked | entitlements)


def state_counts(state: Any, *, where: str = "state") -> dict[str, Any]:
    """单状态分量计数：positions / locked / 权益的**正股数** code 个数与并集。"""
    positions, locked, entitlements = _occupied_components(state, where=where)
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
        counts = state_counts(state, where=label)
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
        "valid": True,
        "n_states": len(states),
        "peak_union": int(peak),
        "n_union_gt_max_holdings": len(over),
        "union_gt_max_holdings_labels": over,
        "n_union_ne_positions": int(not_equal_positions),
        "peak_labels": peak_labels[:20],
        "states": states,
    }


def _invalid_scope() -> dict[str, Any]:
    """``validity != "ok"`` 时的 scope 占位：统计量一律 ``None``，不伪装成 0。"""
    return {
        "valid": False,
        "n_states": 0,
        "peak_union": None,
        "n_union_gt_max_holdings": None,
        "union_gt_max_holdings_labels": [],
        "n_union_ne_positions": None,
        "peak_labels": [],
        "states": [],
    }


def _daily_decision_states(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, Any]]:
    """逐交易日决策时状态（gate1_compare 同语义；调用前须已通过结构校验）。"""
    snapshots: dict[str, list[tuple[int, Any]]] = {}
    last_action: dict[str, tuple[int, Any]] = {}
    for row in rows:
        day = str(row["trading_date"])
        sequence_no = int(row["sequence_no"])
        state = row["post_state"]
        if str(row["phase"]) == "snapshot":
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


def _row_problems(index: int, row: Mapping[str, Any]) -> list[str]:
    """单行结构问题（收集全部问题，不短路）。合法空 bucket ``{}`` 不算问题。"""
    where = f"row[{index}]"
    problems: list[str] = []
    trading_date = row.get("trading_date")
    if not isinstance(trading_date, str) or not trading_date:
        problems.append(f"{where}.trading_date: missing or not a non-empty string")
    sequence_no = row.get("sequence_no")
    if isinstance(sequence_no, bool) or not isinstance(sequence_no, int):
        problems.append(f"{where}.sequence_no: missing or not an integer")
    phase = row.get("phase")
    if not isinstance(phase, str) or not phase:
        problems.append(f"{where}.phase: missing or not a non-empty string")
    for field in STATE_FIELDS:
        if field not in row:
            problems.append(f"{where}.{field}: missing")
            continue
        state = row[field]
        state_where = f"{where}.{field}"
        if not isinstance(state, Mapping):
            problems.append(
                f"{state_where}: must be an object, got {type(state).__name__}")
            continue
        for bucket in STATE_BUCKETS:
            if bucket not in state:
                problems.append(f"{state_where}.{bucket}: missing")
                continue
            try:
                if bucket == "unlisted_entitlements":
                    _entitlement_codes(state[bucket], where=f"{state_where}.{bucket}")
                else:
                    _positive_codes(state[bucket], where=f"{state_where}.{bucket}")
            except LedgerValidationError as exc:
                problems.append(str(exc))
    return problems


def validate_rows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """逐行结构校验；返回全部问题（空列表 = 结构完整）。"""
    problems: list[str] = []
    for index, row in enumerate(rows):
        problems.extend(_row_problems(index, row))
    return problems


def _phase_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    phases: dict[str, int] = {}
    for row in rows:
        phase = str(row.get("phase"))
        phases[phase] = phases.get(phase, 0) + 1
    return dict(sorted(phases.items()))


def _invalid_report(
    ledger_path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    validity: str,
    problems: list[str],
) -> dict[str, Any]:
    return {
        "ledger": str(ledger_path),
        "validity": validity,
        "problems": problems,
        "event_count": len(rows),
        "phases": _phase_counts(rows),
        "max_holdings": MAX_HOLDINGS,
        "scope_row_post_state": _invalid_scope(),
        "scope_all_states_pre_post": _invalid_scope(),
        "scope_daily_decision": _invalid_scope(),
    }


def summarize_ledger(ledger_path: str | Path) -> dict[str, Any]:
    """``ledger.jsonl`` → 三个口径的并集统计（JSON 可序列化）。

    ``validity != "ok"`` 时统计量为 ``None``；只有 ``validity == "ok"`` 才能解读峰值。
    """
    rows = load_ledger(ledger_path)
    if not rows:
        return _invalid_report(
            ledger_path, rows, "empty",
            ["ledger has 0 events: empty evidence cannot be read as peak_union=0"])
    problems = validate_rows(rows)
    if problems:
        return _invalid_report(ledger_path, rows, "incomplete", problems)
    row_post = _scope([(f"row[{i}]", row["post_state"]) for i, row in enumerate(rows)])
    all_states: list[tuple[str, Any]] = []
    for i, row in enumerate(rows):
        all_states.append((f"row[{i}].pre", row["pre_state"]))
        all_states.append((f"row[{i}].post", row["post_state"]))
    pre_post = _scope(all_states)
    daily = _scope(_daily_decision_states(rows))
    return {
        "ledger": str(ledger_path),
        "validity": "ok",
        "problems": [],
        "event_count": len(rows),
        "phases": _phase_counts(rows),
        "max_holdings": MAX_HOLDINGS,
        "scope_row_post_state": row_post,
        "scope_all_states_pre_post": pre_post,
        "scope_daily_decision": daily,
    }


def _print_summary(report: Mapping[str, Any]) -> None:
    print(f"ledger: {report['ledger']}")
    print(f"validity: {report['validity']}  事件数: {report['event_count']}"
          f"  阶段分布: {report['phases']}")
    if report["validity"] != "ok":
        print(f"  问题数: {len(report['problems'])}（validity != ok，峰值不可解读）")
        for problem in report["problems"][:10]:
            print(f"  - {problem}")
        if len(report["problems"]) > 10:
            print(f"  ... 其余 {len(report['problems']) - 10} 条见 --json-out")
        return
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
        description="从 ledger.jsonl 重建判据 #3 的占用并集（只读，fail-closed）")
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
    if report["validity"] != "ok":
        print(f"[error] validity={report['validity']}：该 ledger 不构成判据 #3 证据",
              file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
