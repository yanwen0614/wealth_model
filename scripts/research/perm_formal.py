"""正式批次：F1-F8 x 种子 1001-1010 = 80 条置换路径（冻结预算）。

复用 tmp/perm6_run.py 的 run_one / prep_context，规则与主档一致。
主比较指标：评价窗累计 NAV 收益。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))


from scripts.research.perm6_run import run_one  # noqa: E402
from scripts.research.perm_restricted import build, validate  # noqa: E402

FOLDS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
SEEDS = tuple(range(1001, 1011))
OUT_ROOT = ROOT / "logs" / "permutation_formal"


def ensure_preds(fold: str, seed: int) -> tuple[Path, dict, dict]:
    d = OUT_ROOT / f"{fold}_seed{seed}"
    src = ROOT / "logs" / "walkforward_d0_fullcalendar" / fold / "preds.npz"
    dst = d / "preds_permuted.npz"
    if dst.exists():
        meta = json.loads(dst.with_suffix(".meta.json").read_text(encoding="utf-8"))
        val = json.loads((d / "validation.json").read_text(encoding="utf-8"))
        return dst, meta, val
    stats = build(src, dst, seed)
    v = validate(src, dst)
    d.mkdir(parents=True, exist_ok=True)
    (d / "validation.json").write_text(
        json.dumps(v, ensure_ascii=False, indent=2), encoding="utf-8")
    if not v.get("pass"):
        raise RuntimeError(f"{fold} seed{seed} 置换验算未通过: {v}")
    return dst, stats, v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=list(FOLDS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args(argv)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    t_all = time.perf_counter()

    for fold in args.folds:
        # 1) 真实路径经同一包装器核对冻结基线
        if not args.skip_real:
            real_dir = OUT_ROOT / f"{fold}_real"
            if not (real_dir / "metrics.json").exists():
                t0 = time.perf_counter()
                run_one(fold, ROOT / "logs" / "walkforward_d0_fullcalendar" / fold / "preds.npz",
                        "real", real_dir)
                el = time.perf_counter() - t0
                print(f"[real] {fold} done {el:.1f}s", flush=True)
            m = json.loads((real_dir / "metrics.json").read_text(encoding="utf-8"))
            results.append({"fold": fold, "label": "real",
                            "total_return": m["total_return"],
                            "annual": m["annual"], "periods": m["periods"]})

        # 2) 10 条置换路径
        for seed in args.seeds:
            d = OUT_ROOT / f"{fold}_seed{seed}"
            if (d / "metrics.json").exists():
                m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                results.append({"fold": fold, "label": f"seed{seed}",
                                "total_return": m["total_return"],
                                "annual": m["annual"], "periods": m["periods"]})
                print(f"[skip] {fold} seed{seed}", flush=True)
                continue
            preds, _meta, _val = ensure_preds(fold, seed)
            t0 = time.perf_counter()
            run_one(fold, preds, f"seed{seed}", d)
            el = time.perf_counter() - t0
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            results.append({"fold": fold, "label": f"seed{seed}",
                            "total_return": m["total_return"],
                            "annual": m["annual"], "periods": m["periods"]})
            print(f"[perm] {fold} seed{seed} ret={m['total_return']:+.4%} {el:.1f}s", flush=True)

        # 每折落盘一次进度
        (OUT_ROOT / "progress.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    total_el = time.perf_counter() - t_all
    summary = {"n_paths": len(results), "elapsed_sec": total_el, "results": results}
    (OUT_ROOT / "formal_raw.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ALL DONE {len(results)} paths in {total_el/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
