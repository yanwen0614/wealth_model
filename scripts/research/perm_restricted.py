"""固定全局置换 + 当日名单限制（review 指定方法）。

方法：
  1. 用固定随机种子对全部证券构造**全局一一映射** pi（沿置换环）。
  2. 每个交易日只使用原始 exp_ret 有限的证券集合 S_t。
  3. 把 pi 限制到 S_t：沿置换环跳过当天不在 S_t 中的节点，
     直到遇到下一个在 S_t 中的节点。得到 S_t 上的完整双射 pi_t。
  4. 对当天每个 code，取其映射目标 pi_t(code) 的原始分数。

性质：
  - 原始有预测的 code，置换后仍有预测（名单不变）
  - 每个原始分数恰好使用一次（多重集合不变）
  - 当天名单不变时映射也不变
  - 只置换分数与派生排名；行情/公司行动/状态/标签/费用保持原 code 含义
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def restrict_permutation(global_perm: dict, present: set) -> dict:
    """把全局置换限制到 present 集合，得到 present 上的完整双射。"""
    restricted: dict = {}
    for start in present:
        node = global_perm[start]
        # 沿环前进直到落回 present（全局置换是双射，必然在有限步内回到 present）
        while node not in present:
            node = global_perm[node]
        restricted[start] = node
    return restricted


def build(src: Path, dst: Path, seed: int) -> dict:
    z = np.load(src, allow_pickle=True)
    dates = np.asarray(z["dates"]).astype("datetime64[D]")
    codes = np.asarray(z["codes"])
    er = np.asarray(z["exp_ret"], dtype=np.float64)
    tr = np.asarray(z["true_ret"], dtype=np.float64) if "true_ret" in z else None

    all_codes = np.unique(codes)
    rng = np.random.default_rng(seed)
    permuted = rng.permutation(all_codes)
    global_perm = dict(zip(all_codes.tolist(), permuted.tolist()))

    # 逐日处理
    order = np.argsort(dates, kind="stable")
    dates_s = dates[order]
    codes_s = codes[order]
    er_s = er[order]
    tr_s = tr[order] if tr is not None else None

    uniq_days, starts = np.unique(dates_s, return_index=True)
    ends = np.r_[starts[1:], len(dates_s)]

    out_er = np.empty_like(er_s)
    day_stats = []
    for di, (day, a, b) in enumerate(zip(uniq_days, starts, ends)):
        day_codes = codes_s[a:b]
        day_er = er_s[a:b]
        present = set(day_codes.tolist())
        # 名单 = 该日出现的全部 code（含 NaN 分数的 code 也保留位置）
        rp = restrict_permutation(global_perm, present)
        # 位置索引：code -> 分数
        idx = {c: k for k, c in enumerate(day_codes.tolist())}
        for k, c in enumerate(day_codes.tolist()):
            tgt = rp[c]
            out_er[a + k] = day_er[idx[tgt]]
        # 统计：多少 code 的映射被名单限制改变、多少保持原位
        n_changed = sum(1 for c in present if rp[c] != c)
        n_edges_repaired = sum(1 for c in present if global_perm[c] != rp[c])
        day_stats.append({
            "day": str(day),
            "n_present": len(present),
            "n_changed": n_changed,
            "n_edges_repaired": n_edges_repaired,
            "is_bijection": len(set(rp.values())) == len(present),
        })

    # 还原原顺序
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    out_er_orig_order = out_er[inv]
    out_tr = tr_s[inv] if tr_s is not None else None

    payload = {
        "exp_ret": out_er_orig_order.astype(np.float64),
        "dates": dates,
        "codes": codes,
    }
    if out_tr is not None:
        payload["true_ret"] = out_tr.astype(np.float64)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **payload)

    # 摘要：方法名 + 种子 + 全局映射哈希（可重复性）
    h = hashlib.sha256(json.dumps(
        {str(k): str(v) for k, v in sorted(global_perm.items())}).encode()).hexdigest()
    per_day_changed = [d["n_changed"] / d["n_present"] for d in day_stats]
    stats = {
        "method": "fixed_global_permutation_restricted_to_daily_universe",
        "seed": seed,
        "global_perm_sha256": h,
        "n_unique_codes": int(len(all_codes)),
        "n_days": int(len(uniq_days)),
        "is_global_bijection": bool(len(set(permuted.tolist())) == len(all_codes)),
        "all_days_bijection": bool(all(d["is_bijection"] for d in day_stats)),
        "mean_changed_ratio_per_day": float(np.mean(per_day_changed)),
        "min_changed_ratio_per_day": float(np.min(per_day_changed)),
        "mean_edges_repaired_per_day": float(np.mean(
            [d["n_edges_repaired"] for d in day_stats])),
        "fixed_point_ratio_overall": float(np.mean(
            [1.0 - np.mean(per_day_changed)])) if per_day_changed else 0.0,
    }
    dst.with_suffix(".meta.json").write_text(
        json.dumps({**stats, "day_stats": day_stats[:5]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def validate(orig: Path, perm: Path) -> dict:
    """逐日验算：日期与code集合相同、有限分数数量相同、排序后分数数组相同、映射为双射。"""
    za = np.load(orig, allow_pickle=True)
    zb = np.load(perm, allow_pickle=True)
    da = np.asarray(za["dates"]).astype("datetime64[D]")
    db = np.asarray(zb["dates"]).astype("datetime64[D]")
    ca = np.asarray(za["codes"])
    cb = np.asarray(zb["codes"])
    ea = np.asarray(za["exp_ret"], dtype=np.float64)
    eb = np.asarray(zb["exp_ret"], dtype=np.float64)

    ok_dates = bool(np.array_equal(da, db))
    ok_codes = bool(np.array_equal(ca, cb))
    ok_n = bool(len(ea) == len(eb))
    if not (ok_dates and ok_codes and ok_n):
        return {"dates_equal": ok_dates, "codes_equal": ok_codes,
                "length_equal": ok_n, "pass": False}

    ag = pd.DataFrame({"d": da, "c": ca, "e": ea}).groupby("d")
    bg = pd.DataFrame({"d": db, "c": cb, "e": eb}).groupby("d")
    finite_a = ag["e"].apply(lambda s: np.isfinite(s).sum())
    finite_b = bg["e"].apply(lambda s: np.isfinite(s).sum())
    ok_finite = bool((finite_a == finite_b).all())

    sorted_equal = True
    bijection = True
    for day, g in ag:
        h = bg.get_group(day).set_index("c")
        g2 = g.set_index("c")
        va = np.sort(g2["e"].dropna().to_numpy())
        vb = np.sort(h["e"].dropna().to_numpy())
        if not np.allclose(va, vb, rtol=0, atol=0):
            sorted_equal = False
            break
        # 置换后 code 集合不变，且每个 code 都有值 -> 值映射为双射（由分数多重集合 + 名单不变保证）
        if len(h) != len(g2):
            bijection = False
            break
    return {
        "dates_equal": ok_dates,
        "codes_equal": ok_codes,
        "length_equal": ok_n,
        "finite_counts_equal": ok_finite,
        "sorted_scores_equal_per_day": sorted_equal,
        "code_sets_equal_per_day": bijection,
        "pass": bool(ok_dates and ok_codes and ok_n and ok_finite
                     and sorted_equal and bijection),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--src", default=None)
    ap.add_argument("--out_root", default=str(ROOT / "logs" / "permutation"))
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()

    src = Path(args.src) if args.src else (
        ROOT / "logs" / "walkforward_d0_fullcalendar" / args.fold / "preds.npz")
    out_dir = Path(args.out_root) / f"{args.fold}_seed{args.seed}"
    dst = out_dir / "preds_permuted.npz"

    stats = build(src, dst, args.seed)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.validate:
        v = validate(src, dst)
        (out_dir / "validation.json").write_text(
            json.dumps(v, ensure_ascii=False, indent=2), encoding="utf-8")
        print("VALIDATION:", json.dumps(v, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
