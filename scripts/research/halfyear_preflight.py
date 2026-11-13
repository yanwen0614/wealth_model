"""half_year 十折汇总预检（只读）。

扫描 ``<out_root>/F*/backtest.json``，逐折核对：

- 训练窗是否为半年（``half_year_train_start(train_end) == train_start``）；
- ``train_protocol`` 是否与请求一致；
- 账面代理三判据（年化≥0 / 超额>0 / peak≤10）；
- 退市/陈旧估值归零后的 #1/#2 敏感性（把 stale 持仓市值从 ``total_return`` 中减去）。

本脚本**只读**：不写 ``summary.json``、不改任何产物。缺折时明确拒绝给出
「联合判据通过」结论；即使折齐，输出也只是**账面代理口径**，不是正式税后判据，
也不含判据 #3 的并集口径证据。

税务口径支持范围：本工具**只解释已知口径**（``pretax`` /
``cash_dividend_20pct_stress``），对 ``execution.actions.dividend_tax_status`` /
``dividend_tax_policy`` **不做任何推断或换算**。非默认口径折会在报告中显式列出，
其账面数字只能按该压力情景读。以下三种情形视为**不可安全解释**并阻断联合判定
（``book_proxy_joint_ok=False``，结论只写「不可判定」）：

- 折间口径不一致（各折口径不同，账面数字无单一口径语义）；
- 单折自相矛盾（顶层 ``dividend_tax_policy`` 与
  ``execution.actions.dividend_tax_status`` 不一致）；
- 口径取值未知（不在已知口径集合内）。

用法：
  python -m scripts.research.halfyear_preflight \\
      --out-root logs/walkforward_v2_halfyear --train-protocol half_year
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from scripts.research.walkforward_folds import TRAIN_PROTOCOLS, half_year_train_start
from scripts.research.walkforward_folds_v2 import (
    ACCEPTANCE_FOLD_NAMES_V2,
    MIN_PASS_FOLDS_V2,
)

__all__ = ["format_report", "main", "scan"]

# 与 scripts.research.walkforward_eval.STRATEGY_DAYS_PER_YEAR 同值。此处不 import
# 该模块，避免为本只读预检引入回测/训练链的重依赖。
STRATEGY_DAYS_PER_YEAR = 242
MAX_HOLDINGS = 10

_UNKNOWN = "unknown"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _annualize(total_return: float, periods: int,
               days_per_year: int = STRATEGY_DAYS_PER_YEAR) -> float | None:
    """累计收益 → 年化（与 ``walkforward_eval.annualized_from_total_return`` 同式）。"""
    if periods < 1 or not math.isfinite(total_return):
        return None
    growth = 1.0 + float(total_return)
    if growth <= 0.0:
        return -1.0
    return float(growth ** (days_per_year / periods) - 1.0)


def _stale_market_value(target: dict[str, Any]) -> tuple[float | None, str]:
    """返回 (stale 持仓市值合计, 明细状态)。

    明细优先取 ``account_semantics.stale_marks``；缺失时回退
    ``account_semantics.delisted_or_suspended``。两条都拿不到市值时状态为
    ``"unknown"``，调用方不得据此假定归零结果。
    """
    semantics = target.get("account_semantics")
    if not isinstance(semantics, dict):
        return None, "unknown"
    for key in ("stale_marks", "delisted_or_suspended"):
        items = semantics.get(key)
        if not isinstance(items, list):
            continue
        total = 0.0
        ok = True
        for item in items:
            if not isinstance(item, dict) or not _is_number(item.get("market_value")):
                ok = False
                break
            total += float(item["market_value"])
        if ok:
            return total, "ok"
    return None, "unknown"


def _check_half_year(fold: dict[str, Any]) -> tuple[bool, str | None, str | None]:
    """返回 (是否半年窗, 期望 train_start, 实际 train_start)。"""
    train_start = fold.get("train_start")
    train_end = fold.get("train_end")
    if not (isinstance(train_start, str) and isinstance(train_end, str)):
        return False, None, train_start if isinstance(train_start, str) else None
    try:
        expected = half_year_train_start(train_end)
    except (TypeError, ValueError):
        return False, None, train_start
    return expected == train_start, expected, train_start


# 与 walkforward_eval.DEFAULT_DIVIDEND_TAX_POLICY 同值（本工具不 import 回测链）。
DEFAULT_DIVIDEND_TAX_POLICY = "pretax"
# 本工具能安全解释的税口径取值；不在此集合内的记录一律视为不可解释。
KNOWN_DIVIDEND_TAX_POLICIES = ("pretax", "cash_dividend_20pct_stress")


def _recorded_tax_policy(payload: dict[str, Any]) -> str | None:
    """折产物记录的税务口径原文（顶层优先，否则 execution.actions）。

    两处都缺返回 ``None``（本工具不把它追认成 pretax：只标注「未声明」）。
    两处都存在且不一致返回 ``"conflict"``（显式标注，不任选其一）。
    """
    top = payload.get("dividend_tax_policy")
    execution = payload.get("execution")
    actions = execution.get("actions") if isinstance(execution, dict) else None
    status = actions.get("dividend_tax_status") if isinstance(actions, dict) else None
    if top is not None and status is not None and str(top) != str(status):
        return "conflict"
    if top is not None:
        return str(top)
    if status is not None:
        return str(status)
    return None


def _fold_record(name: str, payload: dict[str, Any],
                 train_protocol: str) -> dict[str, Any]:
    fold = payload.get("fold") if isinstance(payload.get("fold"), dict) else {}
    target = payload.get("primary", {}).get("target", {})
    if not isinstance(target, dict):
        target = {}

    half_year_ok, expected_start, actual_start = _check_half_year(fold)
    recorded_protocol = payload.get("train_protocol")
    protocol_ok = recorded_protocol == train_protocol

    annual = target.get("annualized_return")
    excess = target.get("excess")
    peak = target.get("peak_holdings")
    total_return = target.get("total_return")
    bench_annual = target.get("benchmark_declared_annual")
    periods = target.get("periods")
    stale_count = target.get("stale_mark_count")
    delisted_count = target.get("delisted_or_suspended_count")

    annual = float(annual) if _is_number(annual) else None
    excess = float(excess) if _is_number(excess) else None
    total_return = float(total_return) if _is_number(total_return) else None
    bench_annual = float(bench_annual) if _is_number(bench_annual) else None
    peak = int(peak) if isinstance(peak, int) and not isinstance(peak, bool) else None
    periods = int(periods) if isinstance(periods, int) and not isinstance(periods, bool) else None
    stale_count = int(stale_count) if isinstance(stale_count, int) and not isinstance(stale_count, bool) else None
    delisted_count = (int(delisted_count)
                      if isinstance(delisted_count, int) and not isinstance(delisted_count, bool)
                      else None)

    c1 = annual is not None and annual >= 0.0
    c2 = excess is not None and excess > 0.0
    c3 = peak is not None and peak <= MAX_HOLDINGS
    book_pass = bool(annual is not None and excess is not None and peak is not None
                     and c1 and c2 and c3)

    stale_mv: float | None = None
    stale_detail = "none"
    zeroed_c1: bool | None = None
    zeroed_c2: bool | None = None
    zeroed_total: float | None = None
    zeroed_annual: float | None = None
    zeroed_excess: float | None = None
    if stale_count and stale_count > 0:
        stale_mv, stale_detail = _stale_market_value(target)
        if stale_detail == "ok":
            semantics = target.get("account_semantics") or {}
            nav_baseline = semantics.get("nav_baseline")
            if not _is_number(nav_baseline) or float(nav_baseline) <= 0.0:
                stale_detail = "unknown"
            elif total_return is None or periods is None:
                stale_detail = "unknown"
            else:
                zeroed_total = total_return - float(stale_mv) / float(nav_baseline)
                zeroed_annual = _annualize(zeroed_total, periods)
                if zeroed_annual is None or bench_annual is None:
                    stale_detail = "unknown"
                    zeroed_total = None
                    zeroed_annual = None
                else:
                    zeroed_excess = zeroed_annual - bench_annual
                    zeroed_c1 = zeroed_annual >= 0.0
                    zeroed_c2 = zeroed_excess > 0.0
    elif stale_count == 0:
        # 无 stale 持仓：归零不改变任何数字，敏感性判定与账面一致。
        zeroed_c1, zeroed_c2 = c1, c2

    return {
        "fold": name,
        "train_protocol": recorded_protocol,
        "dividend_tax_policy": _recorded_tax_policy(payload),
        "protocol_ok": protocol_ok,
        "half_year_ok": half_year_ok,
        "expected_train_start": expected_start,
        "train_start": actual_start,
        "train_end": fold.get("train_end"),
        "annualized_return": annual,
        "excess": excess,
        "peak_holdings": peak,
        "total_return": total_return,
        "benchmark_declared_annual": bench_annual,
        "periods": periods,
        "stale_mark_count": stale_count,
        "delisted_or_suspended_count": delisted_count,
        "book_c1": bool(c1),
        "book_c2": bool(c2),
        "book_c3": bool(c3),
        "book_pass": book_pass,
        "stale_market_value": stale_mv,
        "stale_detail": stale_detail,
        "zeroed_total_return": zeroed_total,
        "zeroed_annualized_return": zeroed_annual,
        "zeroed_excess": zeroed_excess,
        "zeroed_c1": zeroed_c1,
        "zeroed_c2": zeroed_c2,
        "zeroed_pass": (bool(zeroed_c1 and zeroed_c2 and c3)
                        if zeroed_c1 is not None and zeroed_c2 is not None else None),
    }


def scan(out_root: str | Path, *, expected_folds: tuple[str, ...] | None = None,
         train_protocol: str = "half_year") -> dict[str, Any]:
    """只读扫描 ``out_root`` 下的 ``F*/backtest.json``，返回预检报告。"""
    if train_protocol not in TRAIN_PROTOCOLS:
        raise ValueError(f"未知训练协议 {train_protocol!r}，可选 {list(TRAIN_PROTOCOLS)}")
    root = Path(out_root)
    names = tuple(expected_folds) if expected_folds is not None else ACCEPTANCE_FOLD_NAMES_V2

    folds: list[dict[str, Any]] = []
    present: list[str] = []
    for name in names:
        path = root / name / "backtest.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("evaluation_scope", "full_grid") != "full_grid":
            raise ValueError(f"{path}: partial evaluation scope; full grid/stability unmeasured")
        folds.append(_fold_record(name, payload, train_protocol))
        present.append(name)

    missing = [name for name in names if name not in present]
    book_pass_folds = [item["fold"] for item in folds if item["book_pass"]]
    zero_pass_folds = [item["fold"] for item in folds if item["zeroed_pass"] is True]
    zero_unknown_folds = [item["fold"] for item in folds
                          if (item["stale_mark_count"] or 0) > 0
                          and item["zeroed_pass"] is None and item["stale_detail"] != "none"]
    non_half_year_folds = [item["fold"] for item in folds if not item["half_year_ok"]]
    protocol_mismatch_folds = [item["fold"] for item in folds if not item["protocol_ok"]]
    # 税口径：本工具只解释已知口径。非默认/未声明/自相矛盾/未知取值一律显式披露；
    # 其中「自相矛盾」「未知取值」「折间不一致」都是不可安全解释，必须阻断联合判定。
    declared_tax = {item["fold"]: item["dividend_tax_policy"] for item in folds}
    tax_conflict_folds = [name for name, policy in declared_tax.items()
                          if policy == "conflict"]
    unknown_tax_policy_folds = [name for name, policy in declared_tax.items()
                                if policy is not None and policy != "conflict"
                                and policy not in KNOWN_DIVIDEND_TAX_POLICIES]
    non_default_tax_folds = [name for name, policy in declared_tax.items()
                             if policy is not None
                             and policy not in (DEFAULT_DIVIDEND_TAX_POLICY, "conflict")
                             and name not in unknown_tax_policy_folds]
    undeclared_tax_folds = [name for name, policy in declared_tax.items()
                            if policy is None]
    distinct_declared = {policy for policy in declared_tax.values()
                         if policy is not None and policy != "conflict"}
    mixed_tax_policy = len(distinct_declared) > 1

    warnings: list[str] = []
    for item in folds:
        if not item["protocol_ok"]:
            warnings.append(
                f"{item['fold']}: train_protocol={item['train_protocol']!r} "
                f"≠ 请求 {train_protocol!r}")
        if not item["half_year_ok"]:
            warnings.append(
                f"{item['fold']}: 训练窗非半年（train_start={item['train_start']!r}，"
                f"期望 {item['expected_train_start']!r}）")
    for name in non_default_tax_folds:
        warnings.append(
            f"{name}: 税务口径 {declared_tax[name]!r} 非默认 pretax；"
            f"本工具不做口径换算，其账面数字只能按该情景读")
    for name in undeclared_tax_folds:
        warnings.append(f"{name}: 产物未记录税务口径（本工具不追认为 pretax）")
    for name in tax_conflict_folds:
        warnings.append(f"{name}: 顶层 dividend_tax_policy 与 "
                        f"execution.actions.dividend_tax_status 自相矛盾")
    for name in unknown_tax_policy_folds:
        warnings.append(
            f"{name}: 税务口径 {declared_tax[name]!r} 不在已知口径 "
            f"{list(KNOWN_DIVIDEND_TAX_POLICIES)} 内，不可安全解释")
    if mixed_tax_policy:
        warnings.append(
            f"折间税务口径不一致 {sorted(distinct_declared)}：账面数字无单一口径语义")
    for name in zero_unknown_folds:
        warnings.append(f"{name}: stale_mark_count>0 但无明细则，归零敏感性 unknown")
    if missing:
        warnings.append(
            f"缺折 {missing}：折数不齐，不得据此宣称联合判据通过")

    optimistic = len(book_pass_folds) + len(missing)
    # 税口径不可安全解释的折不得参与联合判定：自相矛盾/未知取值直接阻断。
    tax_unresolved_folds = list(tax_conflict_folds) + [
        name for name in unknown_tax_policy_folds if name not in tax_conflict_folds]
    blocking = bool(non_half_year_folds or protocol_mismatch_folds
                    or tax_unresolved_folds)
    if missing:
        joint_conclusion = f"不可判定：缺折 {missing}（即使乐观上界达到阈值也不构成通过）"
    elif tax_conflict_folds:
        joint_conclusion = (
            f"不可判定：存在税口径自相矛盾的折 {tax_conflict_folds}"
            "（顶层 dividend_tax_policy 与 execution.actions.dividend_tax_status 不一致）")
    elif unknown_tax_policy_folds:
        joint_conclusion = (
            "不可判定：存在未知税口径的折 "
            + "、".join(f"{name}={declared_tax[name]!r}"
                       for name in unknown_tax_policy_folds)
            + f"（已知口径 {list(KNOWN_DIVIDEND_TAX_POLICIES)}）")
    elif mixed_tax_policy:
        joint_conclusion = (
            f"不可判定：折间税务口径不一致 {sorted(distinct_declared)}，"
            "账面数字无单一口径语义")
    elif blocking:
        joint_conclusion = (
            "不可判定：训练窗/协议校验未通过 "
            f"（非半年 {non_half_year_folds}，协议不符 {protocol_mismatch_folds}）")
    elif len(book_pass_folds) >= MIN_PASS_FOLDS_V2:
        joint_conclusion = (
            f"账面代理口径达到 {len(book_pass_folds)}/{len(names)}"
            "（非正式税后判据，也不含判据 #3 的并集口径证据）")
    else:
        joint_conclusion = f"账面代理不通过：{len(book_pass_folds)}/{len(names)}"

    return {
        "out_root": str(root),
        "train_protocol": train_protocol,
        "dividend_tax_policy_declared": declared_tax,
        "known_tax_policies": list(KNOWN_DIVIDEND_TAX_POLICIES),
        "non_default_tax_policy_folds": non_default_tax_folds,
        "undeclared_tax_policy_folds": undeclared_tax_folds,
        "tax_policy_conflict_folds": tax_conflict_folds,
        "unknown_tax_policy_folds": unknown_tax_policy_folds,
        "tax_policy_mixed": mixed_tax_policy,
        "expected_folds": list(names),
        "folds_present": present,
        "missing_folds": missing,
        "folds": folds,
        "book_pass_folds": book_pass_folds,
        "book_pass_count": len(book_pass_folds),
        "zero_sensitivity_pass_folds": zero_pass_folds,
        "zero_sensitivity_pass_count": len(zero_pass_folds),
        "zero_sensitivity_unknown_folds": zero_unknown_folds,
        "non_half_year_folds": non_half_year_folds,
        "protocol_mismatch_folds": protocol_mismatch_folds,
        "blocking": blocking,
        "optimistic_upper_bound": f"{optimistic}/{len(names)}",
        "book_proxy_joint_ok": bool(
            not missing and not blocking and not mixed_tax_policy
            and len(book_pass_folds) >= MIN_PASS_FOLDS_V2),
        "joint_conclusion": joint_conclusion,
        "warnings": warnings,
    }


def _fmt_bool(value: bool | None) -> str:
    if value is None:
        return _UNKNOWN
    return "是" if value else "否"


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:+.2f}%" if value is not None else _UNKNOWN


def _fmt_pp(value: float | None) -> str:
    return f"{value * 100:+.2f}pp" if value is not None else _UNKNOWN


def format_report(report: dict[str, Any]) -> str:
    """把预检报告渲染为可读表格 + 汇总（纯文本，供 CLI 打印）。"""
    lines: list[str] = []
    lines.append(f"out_root: {report['out_root']}  train_protocol: {report['train_protocol']}")
    header = (f"{'折':<5} {'半年窗':<7} {'年化':>10} {'超额':>11} {'peak':>5} "
              f"{'stale':>6} {'退市':>5} {'#1':>3} {'#2':>3} {'#3':>3} "
              f"{'归零#1':>7} {'归零#2':>7}")
    lines.append(header)
    lines.append("-" * 96)
    for item in report["folds"]:
        stale = item["stale_mark_count"]
        delisted = item["delisted_or_suspended_count"]
        lines.append(
            f"{item['fold']:<5} {'是' if item['half_year_ok'] else '否':<7} "
            f"{_fmt_pct(item['annualized_return']):>10} "
            f"{_fmt_pp(item['excess']):>11} "
            f"{(str(item['peak_holdings']) if item['peak_holdings'] is not None else _UNKNOWN):>5} "
            f"{(str(stale) if stale is not None else _UNKNOWN):>6} "
            f"{(str(delisted) if delisted is not None else _UNKNOWN):>5} "
            f"{_fmt_bool(item['book_c1']):>3} {_fmt_bool(item['book_c2']):>3} "
            f"{_fmt_bool(item['book_c3']):>3} "
            f"{_fmt_bool(item['zeroed_c1']):>7} {_fmt_bool(item['zeroed_c2']):>7}")
    lines.append("-" * 96)
    lines.append(f"已完成折数: {len(report['folds_present'])}/{len(report['expected_folds'])} "
                 f"({report['folds_present']})")
    lines.append(f"缺折: {report['missing_folds']}")
    lines.append(f"账面通过折数: {report['book_pass_count']} "
                 f"({report['book_pass_folds']})")
    lines.append(f"归零敏感性通过折数: {report['zero_sensitivity_pass_count']} "
                 f"({report['zero_sensitivity_pass_folds']})")
    if report["zero_sensitivity_unknown_folds"]:
        lines.append(f"归零敏感性未知折: {report['zero_sensitivity_unknown_folds']}")
    declared_tax = report["dividend_tax_policy_declared"]
    lines.append("税务口径（本工具只解释 "
                 + " / ".join(report["known_tax_policies"])
                 + "，不做换算）: "
                 + ", ".join(f"{name}={policy or 'undeclared'}"
                             for name, policy in declared_tax.items()))
    if report["non_default_tax_policy_folds"]:
        lines.append(f"非 pretax 已知口径折: {report['non_default_tax_policy_folds']}")
    if report["undeclared_tax_policy_folds"]:
        lines.append(f"未声明税务口径折: {report['undeclared_tax_policy_folds']}")
    if report["tax_policy_conflict_folds"]:
        lines.append(f"税务口径自相矛盾折: {report['tax_policy_conflict_folds']}")
    if report["unknown_tax_policy_folds"]:
        lines.append(f"未知税务口径折: {report['unknown_tax_policy_folds']}")
        lines.append("[WARNING] 未知税口径：不可安全解释，联合判定被阻断")
    if report["tax_policy_mixed"]:
        lines.append("[WARNING] 折间税务口径不一致：账面数字无单一口径语义")
    lines.append(f"乐观上界: {report['optimistic_upper_bound']}")
    lines.append(f"结论: {report['joint_conclusion']}")
    if report["missing_folds"]:
        lines.append("[WARNING] 缺折：不得据此宣称联合判据通过")
    for warning in report["warnings"]:
        lines.append(f"[warning] {warning}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="half_year 十折汇总预检（只读）")
    parser.add_argument("--out-root", default="logs/walkforward_v2_halfyear",
                        help="产物根（默认 logs/walkforward_v2_halfyear）")
    parser.add_argument("--train-protocol", choices=list(TRAIN_PROTOCOLS),
                        default="half_year", help="期望训练协议（默认 half_year）")
    parser.add_argument("--fold", nargs="+", default=None,
                        help="期望折名（默认 v2 验收折 F1–F10）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = scan(args.out_root,
                  expected_folds=tuple(args.fold) if args.fold else None,
                  train_protocol=args.train_protocol)
    print(format_report(report))
    return 1 if report["blocking"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
