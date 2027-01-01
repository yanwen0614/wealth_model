"""打包并自检 `F1_rg_fs_v1` 配套快照增强候选封包（纯 CPU，低内存）。

严格对齐 `artifacts/baseline/b4060_robust_v2/` 的截止口径（`cutoff_date=2026-12-18`,
`guard_days=11`, `effective_label_end=2026-12-03`），在本地 `logs/full_validate_20270101/f1_full_5206/`
的 85 维 `F1_no_chip_vp` 截面秩矩阵上拟合 `Ridge(alpha=5e4)`，写入
`artifacts/candidates/f1_rg_fs_v1/{rg_f1_no_chip_vp.npz, manifest.json}`，并核验 SHA-256 与
`2026-12-18` 推理自检。不修改 `artifacts/baseline/b4060_robust_v2/`。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

BASE = Path(__file__).resolve().parents[2]
F1_DIR = BASE / "logs/full_validate_20270101/f1_full_5206"
BASE_MANIFEST = BASE / "artifacts/baseline/b4060_robust_v2/manifest.json"
OUT_DIR = BASE / "artifacts/candidates/f1_rg_fs_v1"

CUTOFF_INT = 20261218
GUARD_DAYS = 11
ALPHA = 5e4
W_CAP = 0.35


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode_u16_zero(q: np.ndarray) -> np.ndarray:
    x = q.astype(np.float32) * np.float32(1.0 / 65534.0) - np.float32(0.5)
    x[q == 65535] = np.float32(0.0)
    return x


def _fit_ridge_chunked(
    q_mm: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    alpha: float = ALPHA,
    chunk: int = 100_000,
) -> tuple[np.ndarray, np.ndarray, float]:
    n_tr = len(tr_idx)
    p = q_mm.shape[1]
    sum_x = np.zeros(p, dtype=np.float64)
    sum_y = float(y_tr.sum(dtype=np.float64))
    for st in range(0, n_tr, chunk):
        en = min(n_tr, st + chunk)
        xb = _decode_u16_zero(np.asarray(q_mm[tr_idx[st:en]]))
        sum_x += xb.sum(axis=0, dtype=np.float64)
    mu_x = sum_x / n_tr
    mu_y = sum_y / n_tr
    xtx = np.zeros((p, p), dtype=np.float64)
    xty = np.zeros(p, dtype=np.float64)
    for st in range(0, n_tr, chunk):
        en = min(n_tr, st + chunk)
        xc = _decode_u16_zero(np.asarray(q_mm[tr_idx[st:en]])).astype(np.float64) - mu_x
        yc = y_tr[st:en].astype(np.float64) - mu_y
        xtx += xc.T @ xc
        xty += xc.T @ yc
    xtx[np.diag_indices(p)] += alpha
    coef = np.linalg.solve(xtx, xty)
    return coef, mu_x, mu_y


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_dates = np.load(F1_DIR / "meta_date_int.npy")
    y10_r = np.load(F1_DIR / "y10_r.npy")
    base_r = np.load(F1_DIR / "base_r.npy")
    names = json.loads((F1_DIR / "f1_feature_names.json").read_text(encoding="utf-8"))
    f1_names: list[str] = names["f1_names"]
    assert len(f1_names) == 85, len(f1_names)

    uniq_dates = np.unique(meta_dates)
    cutoff_pos = int(np.searchsorted(uniq_dates, CUTOFF_INT, side="right")) - 1
    assert int(uniq_dates[cutoff_pos]) == CUTOFF_INT, f"cutoff {CUTOFF_INT} missing"
    # Match B4060_robust_v2: guard_days=11 -> latest train date = uniq_dates[cutoff_pos - 11]
    # Note B4060 manifest uses effective_label_end = 2026-12-03.
    eff_end_int = int(uniq_dates[cutoff_pos - GUARD_DAYS])
    assert eff_end_int == 20261203, f"expected 20261203 got {eff_end_int}"

    tr_mask = (meta_dates <= eff_end_int) & np.isfinite(y10_r) & np.isfinite(base_r)
    tr_idx = np.flatnonzero(tr_mask)
    y_tr = y10_r[tr_idx].astype(np.float32)

    q_f1 = np.load(F1_DIR / "q_f1.npy", mmap_mode="r")
    coef, mu_x, mu_y = _fit_ridge_chunked(q_f1, tr_idx, y_tr, alpha=ALPHA)

    model_path = OUT_DIR / "rg_f1_no_chip_vp.npz"
    np.savez_compressed(
        model_path,
        coef=coef.astype(np.float64),
        mu_x=mu_x.astype(np.float64),
        mu_y=np.array(mu_y, dtype=np.float64),
        alpha=np.array(ALPHA, dtype=np.float64),
        f1_names=np.array(f1_names),
        train_start=np.array(int(meta_dates[tr_idx].min()), dtype=np.int32),
        train_end=np.array(int(meta_dates[tr_idx].max()), dtype=np.int32),
        n_train=np.array(int(len(tr_idx)), dtype=np.int64),
    )

    # Self-check on 2026-12-18 cross-section
    chk_idx = np.flatnonzero(meta_dates == CUTOFF_INT)
    x_chk = _decode_u16_zero(np.asarray(q_f1[chk_idx])).astype(np.float64)
    pred_chk = (x_chk - mu_x) @ coef + mu_y
    assert len(chk_idx) > 3000 and np.isfinite(pred_chk).all(), "2026-12-18 self-check failed"

    # Quick sanity corr vs F13_POST OOS Ridge predictions on 2026-12-18
    f13_p = F1_DIR / "preds/F13_POST.npz"
    corr_oos = None
    if f13_p.exists():
        pz = np.load(f13_p, allow_pickle=True)
        d_p = np.asarray(pz["dates"]).astype("datetime64[D]").astype(str)
        c_p = np.asarray(pz["codes"]).astype(str)
        oos_r = np.asarray(pz["rg_F1_no_chip_vp_y"], dtype=np.float64)
        m_d = d_p == "2026-12-18"
        codes_all = np.array(names["codes"], dtype=str)
        meta_ci = np.load(F1_DIR / "meta_ci.npy")
        c_chk = codes_all[meta_ci[chk_idx]]
        map_oos = {c: v for c, v in zip(c_p[m_d], oos_r[m_d], strict=True)}
        pair_a, pair_b = [], []
        for cc, pv in zip(c_chk, pred_chk, strict=True):
            ov = map_oos.get(cc, np.nan)
            if np.isfinite(ov):
                pair_a.append(pv)
                pair_b.append(ov)
        if len(pair_a) > 100:
            corr_oos = float(np.corrcoef(pair_a, pair_b)[0, 1])

    model_sha = _sha256(model_path)
    base_sha = _sha256(BASE_MANIFEST)
    manifest: dict[str, Any] = {
        "bundle_name": "F1_rg_fs_v1",
        "role": "F9+ snapshot-enhanced candidate addon for B4060_robust_v2 (freeze for post-2026-12-18 forward test)",
        "created_date": "2027-01-01",
        "cutoff_date": "2026-12-18",
        "guard_days": GUARD_DAYS,
        "base_baseline_manifest": "artifacts/baseline/b4060_robust_v2/manifest.json",
        "base_baseline_manifest_sha256": base_sha,
        "model": {
            "type": "Ridge",
            "alpha": ALPHA,
            "n_features": 85,
            "feature_set": "F1_no_chip_vp (drops 4 raw chip/vp cols -> 5 derived cols)",
            "min_snapshot_cols": 21,
            "missing_fill": 0.0,
            "train_start": str(int(meta_dates[tr_idx].min())),
            "train_end": str(int(meta_dates[tr_idx].max())),
            "n_train": int(len(tr_idx)),
            "file": "rg_f1_no_chip_vp.npz",
            "sha256": model_sha,
        },
        "dynamic_weighting_policy": {
            "name": "free_scale_joint_ols",
            "formula": "y_r ~ b1*rb + b2*rr; w_t = clip(b2/(b1+b2), 0.0, 0.35)",
            "guard_days": GUARD_DAYS,
            "w_cap": W_CAP,
            "primary_window_days": 30,
            "primary_arm": "rg_fs_all_w30",
            "companion_window_days": 60,
            "companion_arm": "rg_fs_all_w60",
            "cold_start_min_days": {"w30": 15, "w60": 20},
            "cold_start_fallback_w": 0.0,
        },
        "self_check_2026_12_18": {
            "n_stocks": int(len(chk_idx)),
            "n_finite": int(np.isfinite(pred_chk).sum()),
            "pred_mean": round(float(pred_chk.mean()), 6),
            "pred_std": round(float(pred_chk.std()), 6),
            "pred_p10": round(float(np.percentile(pred_chk, 10)), 6),
            "pred_p90": round(float(np.percentile(pred_chk, 90)), 6),
            "corr_vs_f13_post_oos_ridge": None if corr_oos is None else round(corr_oos, 5),
        },
        "open_gates": [
            "st_verification=unverifiable",
            "holding_period_dividend_tax_ledger_pending (static 20% stress only)",
            "criterion_8_spearman_below_0.50",
            "F12_adjusted_fallback",
            "no_post_2026-12-18_forward_data (raw snapshots extracted through 2026-12-29)",
            "c_attn_quantiles_from_oos_test_folds_not_train_oof",
            "snapshot_history_starts_2024_01_02_only_covers_F9_plus",
            "partial_snapshot_coverage_on_2026_12_17_18 (3293/5176 stocks; F13_POST 98.60%)",
            "rg_fs_all_w30_w60_sharpe_med_slightly_below_base_on_radar_mean12",
        ],
        "files_sha256": {
            "rg_f1_no_chip_vp.npz": model_sha,
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "train_range": f"{manifest['model']['train_start']}..{manifest['model']['train_end']}",
        "n_train": manifest["model"]["n_train"],
        "model_bytes": model_path.stat().st_size,
        "sha256": model_sha,
        "self_check": manifest["self_check_2026_12_18"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
