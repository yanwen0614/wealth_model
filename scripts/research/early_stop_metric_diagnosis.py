"""早停指标诊断：val 期指标能否预测 test 期表现（只读既有产物，不训练）。

口径：
- ``epoch_metrics.json``（或回退 ``training.log``）给出每个 epoch 的 ``val_rank_ic`` /
  ``val_loss``；``backtest.json`` 给出该折 test 期 target 年化。
- 若提供 ``--val-preds-root``（每折一个 ``val_preds.npz``，4 键
  ``exp_ret/true_ret/dates/codes``，与 test 同链路），再评估 val 期头部指标。
- 相关性一律用 Spearman；n=8 时用精确枚举置换（8! = 40320）给双侧 p 值，
  并给出 Bonferroni 校正值。

结论只描述测量结果，不改变任何默认参数。

用法：
  uv run --project . python -m scripts.research.early_stop_metric_diagnosis \
      --walkforward-root logs/walkforward_t1 --val-preds-root <dir>
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ACCEPTANCE_FOLDS = tuple(f"F{i}" for i in range(1, 9))
DIAGNOSTIC_FOLDS = ("F9", "F10")
MIN_CROSS_SECTION = 100
DECILES = 10
LOG_RE = re.compile(r"epoch (\d+)/\d+ .*val_loss=([0-9.eE+-]+) val_acc=([0-9.eE+-]+) "
                    r"val_rank_ic=([0-9.eE+-]+)")


def load_history(run_dir: Path) -> list[dict]:
    """epoch 级 val 指标：优先 epoch_metrics.json，缺失则解析 training.log。"""
    metrics = run_dir / "epoch_metrics.json"
    if metrics.is_file():
        payload = json.loads(metrics.read_text(encoding="utf-8"))
        return [{"epoch": int(row["epoch"]), "val_loss": float(row["val_loss"]),
                 "val_rank_ic": float(row["val_rank_ic"])} for row in payload["history"]]
    log = run_dir / "training.log"
    if not log.is_file():
        return []
    rows = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        found = LOG_RE.search(line)
        if found:
            rows.append({"epoch": int(found.group(1)), "val_loss": float(found.group(2)),
                         "val_rank_ic": float(found.group(4))})
    return rows


def load_test_annual(fold_dir: Path) -> float | None:
    path = fold_dir / "backtest.json"
    if not path.is_file():
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["primary"]["target"]["annual"])


def load_npz(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with np.load(path) as raw:
        return {key: np.asarray(raw[key]) for key in ("exp_ret", "true_ret", "dates")}


def head_metrics(cache: dict) -> dict:
    """逐日截面（≥100 只）统计：IC 均值、top-k 平均真收益、十分位单调性。"""
    order = np.argsort(cache["dates"], kind="stable")
    dates, exp, true = (cache["dates"][order], cache["exp_ret"][order],
                        cache["true_ret"][order])
    _uniq, starts = np.unique(dates, return_index=True)
    stops = np.append(starts[1:], len(dates))
    ics, per_k = [], {1: [], 10: [], 100: []}
    decile_monos = []
    for start, stop in zip(starts, stops):
        day_exp, day_true = exp[start:stop], true[start:stop]
        ok = np.isfinite(day_exp) & np.isfinite(day_true)
        if int(ok.sum()) < MIN_CROSS_SECTION:
            continue
        day_exp, day_true = day_exp[ok], day_true[ok]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ic = float(spearmanr(day_exp, day_true)[0])
        if np.isfinite(ic):
            ics.append(ic)
        ranked = np.argsort(-day_exp, kind="stable")
        for k, values in per_k.items():
            values.append(float(day_true[ranked[:k]].mean()))
        group_means = [float(day_true[group].mean())
                       for group in np.array_split(ranked, DECILES)]
        # 组序 = 预测排名从高到低；完美排序时组收益递减 → Spearman ≈ -1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mono = float(spearmanr(np.arange(DECILES), group_means)[0])
        if np.isfinite(mono):
            decile_monos.append(mono)

    def mean(values):
        finite = np.asarray([v for v in values if np.isfinite(v)])
        return float(finite.mean()) if len(finite) else float("nan")

    ic_arr = np.asarray(ics)
    ic_std = float(ic_arr.std(ddof=1)) if len(ic_arr) > 1 else 0.0
    return {
        "n_days": len(ics),
        "ic_mean": mean(ics),
        "icir": (mean(ics) / ic_std) if ic_std > 0 else float("nan"),
        "t1": mean(per_k[1]), "t10": mean(per_k[10]), "t100": mean(per_k[100]),
        "head_rev": mean(per_k[1]) - mean(per_k[100]),
        # 组序 = 预测排名由高到低；-1 = 收益随排名完美递减（理想），+1 = 头部反转
        "mono_decile": mean(decile_monos),
    }


def exact_perm_p(values: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """n 较小时精确枚举全部排列的 |Spearman| 双侧 p；否则退化为渐近 p。

    实现用秩向量 + 向量化 Pearson（避免逐排列调用 scipy）；n=8 时耗时 ~ms 级。
    """
    observed = abs(float(spearmanr(values, target)[0]))
    if len(target) > 9:
        return observed, float(spearmanr(values, target)[1])
    rank_x = rankdata(values).astype(np.float64)
    rank_y = rankdata(target).astype(np.float64)
    permutations = np.array(list(itertools.permutations(range(len(target)))), dtype=np.int64)
    permuted = rank_y[permutations]
    centered_x = rank_x - rank_x.mean()
    centered_y = permuted - permuted.mean(axis=1, keepdims=True)
    numerator = centered_y @ centered_x
    denominator = np.sqrt((centered_y ** 2).sum(axis=1) * (centered_x ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = np.abs(numerator / denominator)
    correlations = correlations[np.isfinite(correlations)]
    if not len(correlations):
        return observed, 1.0
    return observed, float((correlations >= observed - 1e-12).mean())


def report(label: str, values: dict[str, float], target: np.ndarray,
           folds: tuple[str, ...], bonferroni: int = 1) -> dict:
    """单指标 vs test 年化；缺折显式跳过（不把缺失当 0）。"""
    usable = [fold for fold in folds if fold in values and np.isfinite(values[fold])]
    if len(usable) < 3:
        print(f"  {label:<24} 有效样本 {len(usable)}，跳过")
        return {}
    arr = np.asarray([values[fold] for fold in usable], dtype=np.float64)
    idx = [folds.index(fold) for fold in usable]
    tgt = target[idx]
    abs_rho, p_value = exact_perm_p(arr, tgt)
    signed = float(spearmanr(arr, tgt)[0])
    print(f"  {label:<24} Spearman={signed:+.3f}  |rho|={abs_rho:.3f}  "
          f"p={p_value:.4f}  p_bonf={min(1.0, p_value * bonferroni):.3f}  n={len(arr)}")
    return {"rho": signed, "abs_rho": abs_rho, "p": p_value, "n": int(len(arr)),
            "p_bonferroni": min(1.0, p_value * bonferroni)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="早停指标诊断（只读产物，不训练）")
    parser.add_argument("--walkforward-root", default="logs/walkforward_t1",
                        help="包含 F1..F10 的 walkforward 输出根")
    parser.add_argument("--run-name", default="run_s42", help="每折训练子目录名")
    parser.add_argument("--val-preds-root", default=None,
                        help="每折 <root>/Fk/val_preds.npz（可选；缺则只做 epoch 级分析）")
    opts = parser.parse_args(argv)

    root = Path(opts.walkforward_root)
    folds = tuple(fold for fold in ACCEPTANCE_FOLDS
                  if (root / fold / "backtest.json").is_file())
    if len(folds) < 3:
        print(f"验收折不足（找到 {folds}），无法诊断")
        return 1
    annual = {fold: load_test_annual(root / fold) for fold in folds}
    history = {fold: load_history(root / fold / opts.run_name) for fold in folds}
    target = np.array([annual[fold] for fold in folds], dtype=np.float64)

    print("=" * 100)
    print("0. 数据完整性（epoch 级 val 指标 + test target 年化）")
    for fold in folds + tuple(f for f in DIAGNOSTIC_FOLDS if (root / f / "backtest.json").is_file()):
        rows = history.get(fold) or load_history(root / fold / opts.run_name)
        best = max(rows, key=lambda row: row["val_rank_ic"]) if rows else None
        print(f"  {fold}: epochs={len(rows)} "
              f"best_ep={best['epoch'] if best else '-'} "
              f"val_rank_ic={best['val_rank_ic'] if best else float('nan'):+.4f} "
              f"test_annual={annual.get(fold) or load_test_annual(root / fold)!r}")

    print("\n" + "=" * 100)
    print("1. best epoch 的 val_rank_ic vs test 年化（精确置换 p，n=8）")
    best_rank_ic = {fold: max(rows, key=lambda row: row["val_rank_ic"])["val_rank_ic"]
                    for fold in folds if (rows := history[fold])}
    report("val_rank_ic(best)", best_rank_ic, target, folds)

    print("\n" + "=" * 100)
    print("2. epoch 级口径（每个 epoch 的 val_rank_ic 与所在折 test 年化）")
    pooled_x, pooled_y, fold_mean_x, fold_mean_y = [], [], [], []
    for fold in folds:
        rows = history[fold]
        if not rows:
            continue
        values = np.array([row["val_rank_ic"] for row in rows])
        pooled_x.extend(values.tolist())
        pooled_y.extend([annual[fold]] * len(values))
        fold_mean_x.append(float(values.mean()))
        fold_mean_y.append(annual[fold])
    print(f"  池化 n={len(pooled_x)}: Spearman={float(spearmanr(pooled_x, pooled_y)[0]):+.3f} "
          f"p={float(spearmanr(pooled_x, pooled_y)[1]):.4f}")
    print(f"  折均值 n={len(fold_mean_x)}: Spearman={float(spearmanr(fold_mean_x, fold_mean_y)[0]):+.3f} "
          f"p={float(spearmanr(fold_mean_x, fold_mean_y)[1]):.4f}")
    spread = {fold: (max(r["val_rank_ic"] for r in history[fold])
                     - min(r["val_rank_ic"] for r in history[fold]))
              for fold in folds if len(history[fold]) > 1}
    report("val_rank_ic_spread", spread, target, folds)
    last_epoch = {fold: history[fold][-1]["val_rank_ic"] for fold in folds if history[fold]}
    report("val_rank_ic(last_ep)", last_epoch, target, folds)
    best_loss = {fold: min(history[fold], key=lambda row: row["val_loss"])["val_loss"]
                 for fold in folds if history[fold]}
    report("val_loss(best)", best_loss, target, folds)

    if opts.val_preds_root is None:
        print("\n（未提供 --val-preds-root，跳过 val 期头部指标）")
        return 0
    val_root = Path(opts.val_preds_root)
    val_metrics = {}
    for fold in folds:
        cache = load_npz(val_root / fold / "val_preds.npz")
        if cache is not None:
            val_metrics[fold] = head_metrics(cache)
    if not val_metrics:
        print(f"\n{val_root} 下没有可读的 val_preds.npz，跳过替代指标")
        return 0

    print("\n" + "=" * 100)
    print("3. 替代 val 指标 vs test 年化（best checkpoint 推理，Bonferroni ×10）")
    candidates = ("ic_mean", "icir", "t1", "t10", "t100", "head_rev", "mono_decile")
    for key in candidates:
        report(key, {fold: val_metrics[fold][key] for fold in val_metrics},
               target, folds, bonferroni=len(candidates))

    print("\n" + "=" * 100)
    print("4. 留一折稳健性（剔除任一折后的 Spearman，仅描述形状而非显著性）")
    for key in ("head_rev", "t1", "t10", "ic_mean", "mono_decile"):
        values = np.array([val_metrics[fold][key] for fold in folds], dtype=np.float64)
        loo = []
        for index in range(len(folds)):
            mask = np.ones(len(folds), dtype=bool)
            mask[index] = False
            loo.append(float(spearmanr(values[mask], target[mask])[0]))
        print(f"  {key:<12} [{min(loo):+.3f}, {max(loo):+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
