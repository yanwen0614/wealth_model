"""参数稳定性网格：18 点 × 8 折全量统计（只读，不重跑回测）。

数据源：`logs/walkforward_d0_fullcalendar_bt/{F}/backtest.json` 的 `grid.target`
（预注册网格，每折已落盘）。

用途：回答「换参数能否达标」。输出每个参数点与每一折的联合通过折数，
从而判定当前上限是否由参数决定。

用法：
    uv run --project . python tmp/grid_stability.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

BT_ROOT = Path("logs/walkforward_d0_fullcalendar_bt")
FOLDS = [f"F{i}" for i in range(1, 9)]
PASS_THRESHOLD = 7


def main() -> None:
    points: dict[tuple[int, int], dict] = {}
    fold_stats: dict[str, dict] = {}

    for fold in FOLDS:
        payload = json.loads(
            (BT_ROOT / fold / "backtest.json").read_text(encoding="utf-8"))
        rows = payload["grid"]["target"]
        fold_stats[fold] = {
            "joint": sum(1 for r in rows if r["total_return"] >= 0 and r["excess"] > 0),
            "nonneg": sum(1 for r in rows if r["total_return"] >= 0),
            "excess_pos": sum(1 for r in rows if r["excess"] > 0),
            "n_points": len(rows),
        }
        for row in rows:
            key = (int(row["target_size"]), int(row["sell_buffer"]))
            rec = points.setdefault(key, {"ret": [], "exc": [], "joint": 0})
            rec["ret"].append(float(row["total_return"]))
            rec["exc"].append(float(row["excess"]))
            if row["total_return"] >= 0 and row["excess"] > 0:
                rec["joint"] += 1

    rows_out = []
    for key in sorted(points):
        rec = points[key]
        rows_out.append({
            "target_size": key[0],
            "sell_buffer": key[1],
            "joint": rec["joint"],
            "nonneg": sum(1 for x in rec["ret"] if x >= 0),
            "mean_excess": sum(rec["exc"]) / len(rec["exc"]),
            "mean_return": sum(rec["ret"]) / len(rec["ret"]),
            "min_excess": min(rec["exc"]),
            "max_excess": max(rec["exc"]),
        })

    best_joint = max(r["joint"] for r in rows_out)
    best_nonneg = max(r["nonneg"] for r in rows_out)
    qualifying = [r for r in rows_out if r["joint"] >= PASS_THRESHOLD]

    print("=" * 78)
    print(f"{'target':>6} {'buffer':>6} {'joint':>7} {'nonneg':>7} "
          f"{'meanExc':>9} {'meanRet':>9}")
    print("-" * 78)
    for r in sorted(rows_out, key=lambda x: -x["joint"]):
        print(f"{r['target_size']:>6} {r['sell_buffer']:>6} "
              f"{r['joint']:>5}/8 {r['nonneg']:>5}/8 "
              f"{r['mean_excess']:>+9.4f} {r['mean_return']:>+9.4f}")

    print()
    print("=" * 78)
    print(f"参数点数            : {len(rows_out)}")
    print(f"最高联合通过折数    : {best_joint}/8")
    print(f"最高收益非负折数    : {best_nonneg}/8")
    print(f"达到 {PASS_THRESHOLD}/8 的点数       : {len(qualifying)}")
    dist = Counter(r["joint"] for r in rows_out)
    print(f"联合通过分布        : {dict(sorted(dist.items(), reverse=True))}")

    print()
    print("逐折 × 18 点通过率（定位瓶颈折）")
    print("-" * 78)
    print(f"{'fold':>5} {'joint':>7} {'nonneg':>8} {'exc+':>7}")
    for fold in FOLDS:
        s = fold_stats[fold]
        print(f"{fold:>5} {s['joint']:>5}/18 {s['nonneg']:>6}/18 "
              f"{s['excess_pos']:>5}/18")

    print()
    zero_joint = [f for f in FOLDS if fold_stats[f]["joint"] == 0]
    zero_exc = [f for f in FOLDS if fold_stats[f]["excess_pos"] == 0]
    print(f"在全部 18 点联合通过为 0 的折 : {zero_joint}")
    print(f"在全部 18 点超额全负的折      : {zero_exc}")
    print()
    if best_joint < PASS_THRESHOLD:
        print(f"判定：本预注册网格内无任何参数点达到 {PASS_THRESHOLD}/8。"
              "仅说明该离散网格未找到达标点，不外推到未测阈值。")

    out = {
        "source": "logs/walkforward_d0_fullcalendar_bt/{F}/backtest.json grid.target",
        "folds": FOLDS,
        "pass_threshold": PASS_THRESHOLD,
        "points": rows_out,
        "fold_stats": fold_stats,
        "best_joint": best_joint,
        "best_nonneg": best_nonneg,
        "n_qualifying": len(qualifying),
        "zero_joint_folds": zero_joint,
        "zero_excess_folds": zero_exc,
        "verdict": ("no_point_in_this_preregistered_grid_reaches_threshold"
                    if best_joint < PASS_THRESHOLD else "has_qualifying_point"),
        "scope": "仅限本预注册离散网格；不外推到未测阈值，不构成对策略结构的判定",
    }
    dest = Path("logs/grid_stability")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {dest / 'summary.json'}")


if __name__ == "__main__":
    main()
