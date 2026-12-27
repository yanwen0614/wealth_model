"""P4 #8 exit-threshold stability diagnostic from existing hparam/robust summaries.

Read-only: recomputes leave-one-out Spearman, per-fold threshold ranks, monotonicity,
zero-variance folds and threshold-grid spread from cached summaries and writes a
compact JSON. No backtests are run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

FOLDS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10")
SCALES = {
    "narrow": [990, 995, 998, 1000, 1002, 1005, 1010],
    "medium": [950, 975, 990, 1000, 1010, 1025, 1050],
    "wide": [700, 800, 900, 1000, 1100, 1200, 1300],
}


def _average_rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and abs(xs[j + 1] - xs[i]) < 1e-12:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(set(np.round(a, 12))) < 2 or len(set(np.round(b, 12))) < 2:
        return None
    return float(spearmanr(a, b).statistic)


def _analyze_scale(per_fold: dict, scale: str, grid: list[int]) -> dict:
    arr = np.array([
        [float(per_fold[fn]["thr_scales"][scale][str(t)]["excess"]) for t in grid]
        for fn in FOLDS
    ])
    loo = []
    for k in range(len(FOLDS)):
        others = np.delete(arr, k, axis=0)
        loo.append(_spearman(arr[k], others.mean(axis=0)))
    finite = [x for x in loo if x is not None]
    pairwise = []
    for i in range(len(FOLDS)):
        for j in range(i + 1, len(FOLDS)):
            rho = _spearman(arr[i], arr[j])
            if rho is not None:
                pairwise.append(rho)
    # threshold-index monotonicity and per-fold rank of 1000
    idx1000 = grid.index(1000)
    ranks = np.vstack([_average_rank(row) for row in arr])
    mono = []
    for row in arr:
        m = _spearman(np.arange(len(grid), dtype=float), row)
        mono.append(m)
    return {
        "grid": grid,
        "c8_loo_by_fold": {fn: (None if v is None else round(v, 4)) for fn, v in zip(FOLDS, loo)},
        "c8_defined_folds": len(finite),
        "c8_undefined_folds": [fn for fn, v in zip(FOLDS, loo) if v is None],
        "c8_defined_mean": round(float(np.mean(finite)), 4) if finite else None,
        "c8_formal_mean": round(float(np.mean(loo)), 4) if all(v is not None for v in loo) else None,
        "pairwise_fold_spearman_mean": round(float(np.mean(pairwise)), 4) if pairwise else None,
        "zero_variance_folds": [
            fn for fn, row in zip(FOLDS, arr)
            if len(set(np.round(row, 12))) < 2
        ],
        "mean_excess_by_threshold_pp": [round(float(x) * 100, 2) for x in arr.mean(axis=0)],
        "per_fold_range_pp": {fn: round(float(np.max(r) - np.min(r)) * 100, 2) for fn, r in zip(FOLDS, arr)},
        "mean_rank_of_1000": round(float(ranks[:, idx1000].mean()), 2),
        "rank_of_1000_by_fold": [round(float(x), 2) for x in ranks[:, idx1000]],
        "threshold_monotonicity_by_fold": {
            fn: (None if v is None else round(v, 3)) for fn, v in zip(FOLDS, mono)
        },
        "per_fold_distinct_values": [
            len(set(np.round(row, 12))) for row in arr
        ],
    }


def run(stage1_path: str, robust_path: str) -> dict:
    stage1 = json.loads(Path(stage1_path).read_text(encoding="utf-8"))
    robust = json.loads(Path(robust_path).read_text(encoding="utf-8"))
    out = {
        "stage1_b4060_p10_3seed": {
            s: _analyze_scale(stage1["per_fold"], s, g) for s, g in SCALES.items()
        },
        "robust_multiscale_reported": robust.get("multiscale_stability", {}),
    }
    # Also inspect turnover vs excess ordering from stage1 medium/wide.
    for s, g in SCALES.items():
        to_diff = []
        ex_diff = []
        for fn in FOLDS:
            pts = stage1["per_fold"][fn]["thr_scales"][s]
            base_to = float(pts["1000"]["turnover"])
            base_ex = float(pts["1000"]["excess"])
            for t in g:
                if t == 1000:
                    continue
                to_diff.append(float(pts[str(t)]["turnover"]) - base_to)
                ex_diff.append(float(pts[str(t)]["excess"]) - base_ex)
        if len(set(to_diff)) > 1 and len(set(ex_diff)) > 1:
            out.setdefault("turnover_vs_excess_change", {})[s] = {
                "spearman": round(float(spearmanr(to_diff, ex_diff).statistic), 4),
                "n_points": len(to_diff),
            }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4 #8 exit-threshold stability diagnostic")
    p.add_argument("--stage1", default="logs/research_cache_20261226/stage1_ranking_summary.json")
    p.add_argument("--robust", default="logs/b4060_robust_20261226/robust_summary.json")
    p.add_argument("--out", default="logs/p4_gates_20261227/c8_stability_diag.json")
    args = p.parse_args(argv)
    result = run(args.stage1, args.robust)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for s in SCALES:
        x = result["stage1_b4060_p10_3seed"][s]
        print(s, "defined_mean=", x["c8_defined_mean"], "formal=", x["c8_formal_mean"],
              "undef=", x["c8_undefined_folds"], "pairwise=", x["pairwise_fold_spearman_mean"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
