"""Train-period expanding-window OOF calibration for radar 2 (``C_attn_lam050``).

Builds a shared library of strictly causal expanding-window ``C_attn_lam050``
models and their ``c_z_top100`` margin series, then derives per-fold calibration
quantiles for every evaluation fold (``F1..F13_POST``, ``OOD_1M``) using only
history dates inside that fold's training period (``<= val_end`` with ``guard=11``).

Strict causality contract (enforced by assertions in ``calibrate``):
  - Each library block predicts dates ``t >= S`` using a model whose training and
    early-stopping windows end at ``C <= S - 11`` trading days. The label horizon
    of every training/validation row ends no later than ``C``, so the model's
    latest information date is ``C <= t - 11`` for every predicted date ``t``.
  - Normalization statistics are fit only on that block's pre-validation training
    rows; early stopping only on its purged validation window.
  - A fold's calibration history keeps only library dates ``t <= val_end`` after
    applying ``guard=11`` to the fold's validation end. Every kept prediction
    therefore comes from a model with information cutoff ``<= t - 11`` and
    ``<= fold.val_end``; no test-fold prediction distribution is used.
  - The candidate manifest quantiles use the same library truncated at the
    bundle cutoff with ``guard=11``.

Outputs live under ``logs/p0_radar2_oof_20261227/`` (gitignored); the candidate
manifest is written under ``artifacts/candidates/b4060_robust_v2_oof/`` and does
not touch ``artifacts/baseline/b4060_robust_v2/``.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data.labels import rank_ic
from scripts.research.eval_cash_joint_rank import (
    P_STYLE_COLS,
    R_CASH_10D,
    CrossSectionalCashTransformer,
    PanelContext,
    _apply_norm,
    _fit_norm_stats,
    _sym_rank_loss,
)
from scripts.research.walkforward_b4060_pit import ALL_FOLDS, _get_fold
from scripts.research.walkforward_b4060_robust import GUARD_DAYS, _safe_bounds
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_PANEL_DIR = "tmp/new_data_20261226/panel_cache"
DEFAULT_TIER2E_PANEL = "logs/research_cache_20261226/tier2e_panel.parquet"
DEFAULT_OUT_ROOT = "logs/p0_radar2_oof_20261227"
DEFAULT_BASELINE_DIR = "artifacts/baseline/b4060_robust_v2"
DEFAULT_CANDIDATE_MANIFEST = "artifacts/candidates/b4060_robust_v2_oof/manifest.json"
DEFAULT_CUTOFF = "2026-12-18"
R2_SEEDS_3: tuple[int, ...] = (42, 123, 2024)
QUANTILES: tuple[int, ...] = (20, 40, 60, 80, 90)
NON_OVERLAP_FOLDS: tuple[str, ...] = (*FOLD_NAMES_V2, "F11", "F12", "F13_POST")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique_dates(pc: PanelContext) -> np.ndarray:
    return pc.uniq_dates.astype("datetime64[D]")


def _npy_header(path: Path) -> tuple[int, tuple[int, ...], int]:
    """Return ``(data_offset, shape, columns)`` for a C-order float32 .npy file."""
    with path.open("rb") as f:
        ver = np.lib.format.read_magic(f)
        if ver == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif ver == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            shape, fortran, dtype = np.lib.format._read_array_header(f, ver)  # noqa: SLF001
        offset = f.tell()
    if fortran or dtype != np.dtype("<f4") or len(shape) != 2:
        raise ValueError(f"Unsupported npy layout {path}: shape={shape} fortran={fortran} dtype={dtype}")
    return offset, tuple(int(x) for x in shape), int(shape[1])


class _RawPanelRows:
    """Sequential-file reader for X_*.npy rows without mmap working-set growth."""

    def __init__(self, pc: PanelContext) -> None:
        root = Path(pc.panel_dir)
        specs = [
            (root / "X_f71.npy", pc.c1),
            (root / "X_extra.npy", pc.c2 - pc.c1),
            (root / "X_pitfin.npy", pc.n_stock_cols - pc.c2),
        ]
        self.nrows = 0
        self.ncols = pc.n_stock_cols
        self.col_offsets: list[int] = []
        self._handles: list[tuple[Any, int, int]] = []
        col = 0
        for path, ncols in specs:
            offset, shape, file_cols = _npy_header(path)
            if file_cols != ncols:
                raise ValueError(f"Column mismatch {path}: {file_cols} != {ncols}")
            if self.nrows == 0:
                self.nrows = shape[0]
            elif shape[0] != self.nrows:
                raise ValueError(f"Row count mismatch {path}: {shape[0]} != {self.nrows}")
            self._handles.append((path.open("rb"), offset, ncols))
            self.col_offsets.append(col)
            col += ncols

    def close(self) -> None:
        for fh, _, _ in self._handles:
            fh.close()
        self._handles.clear()

    def read(self, a: int, b: int) -> np.ndarray:
        n = b - a
        out = np.empty((n, self.ncols), dtype=np.float32)
        for (fh, offset, ncols), col in zip(self._handles, self.col_offsets, strict=True):
            fh.seek(offset + a * ncols * 4)
            buf = np.fromfile(fh, dtype="<f4", count=n * ncols)
            if len(buf) != n * ncols:
                raise OSError(f"Short read rows [{a},{b}) cols {ncols}")
            out[:, col : col + ncols] = buf.reshape(n, ncols)
        return out

    def read_rows(self, idx: np.ndarray, chunk_rows: int = 131072) -> np.ndarray:
        """Read sorted row indices in bounded chunks (no full-file mmap touch)."""
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) > 1 and np.any(idx[1:] < idx[:-1]):
            raise ValueError("read_rows requires sorted indices")
        out = np.empty((len(idx), self.ncols), dtype=np.float32)
        for (fh, offset, ncols), col in zip(self._handles, self.col_offsets, strict=True):
            i = 0
            n_idx = len(idx)
            while i < n_idx:
                chunk_start = (int(idx[i]) // chunk_rows) * chunk_rows
                chunk_end = min(self.nrows, chunk_start + chunk_rows)
                j = int(np.searchsorted(idx, chunk_end, side="left"))
                if j <= i:
                    j = i + 1
                read_a = int(idx[i])
                read_b = int(idx[j - 1]) + 1
                fh.seek(offset + read_a * ncols * 4)
                buf = np.fromfile(fh, dtype="<f4", count=(read_b - read_a) * ncols)
                if len(buf) != (read_b - read_a) * ncols:
                    raise OSError(f"Short read cols {ncols} rows [{read_a},{read_b})")
                mat = buf.reshape(read_b - read_a, ncols)
                out[i:j, col : col + ncols] = mat[idx[i:j] - read_a]
                i = j
        return out


def _block_specs(pc: PanelContext, years: list[int], cutoff: str) -> list[dict[str, Any]]:
    ud = _unique_dates(pc)
    cutoff_d = np.datetime64(cutoff, "D")
    specs: list[dict[str, Any]] = []
    for year in years:
        s_i = int(np.searchsorted(ud, np.datetime64(f"{year}-10-01", "D"), side="left"))
        if s_i >= len(ud):
            continue
        if s_i - GUARD_DAYS < 0:
            raise ValueError(f"Not enough dates before block {year} for guard={GUARD_DAYS}")
        s_date = str(ud[s_i])
        c_date = str(ud[s_i - GUARD_DAYS])
        next_year = int(year) + 1
        n_i = int(np.searchsorted(ud, np.datetime64(f"{next_year}-10-01", "D"), side="left"))
        if year == years[-1] or n_i >= len(ud):
            # Last requested block: end at the bundle cutoff (or last panel date).
            e_i = int(np.searchsorted(ud, cutoff_d, side="right"))
            if e_i <= s_i:
                raise ValueError(f"Block {year} has no prediction dates before {cutoff}")
            pred_end_date = str(ud[min(e_i - 1, len(ud) - 1)])
        else:
            pred_end_date = str(ud[n_i - 1])
        val_end_d = pd.Timestamp(c_date)
        val_start_d = val_end_d - pd.DateOffset(months=6)
        train_end_d = val_start_d - pd.Timedelta(days=1)
        specs.append(
            {
                "year": int(year),
                "block_id": f"B{year}",
                "train_start_req": "2015-07-01",
                "train_end_req": train_end_d.strftime("%Y-%m-%d"),
                "val_start_req": val_start_d.strftime("%Y-%m-%d"),
                "val_end_req": val_end_d.strftime("%Y-%m-%d"),
                "prediction_start_req": s_date,
                "prediction_end_req": pred_end_date,
                "model_info_cutoff_date": c_date,
                "cutoff_gap_trading_days": int(GUARD_DAYS),
            }
        )
    return specs


def _train_block(
    pc: PanelContext,
    spec: dict[str, Any],
    out_root: Path,
    *,
    device: torch.device,
    d_model: int = 64,
    n_layers: int = 1,
    epochs: int = 12,
    n_sample: int = 512,
    batch_days: int = 16,
    lr: float = 1e-3,
    lam: float = 0.5,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bid = str(spec["block_id"])
    bdir = out_root / "library" / bid
    bdir.mkdir(parents=True, exist_ok=True)
    npz_path = bdir / "block.npz"
    meta_path = bdir / "meta.json"
    if npz_path.exists() and meta_path.exists():
        print(f"[radar2-oof] {bid}: cached, skip", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    tr_a, tr_b = _safe_bounds(pc.dates, spec["train_start_req"], spec["train_end_req"], GUARD_DAYS)
    va_a, va_b = _safe_bounds(pc.dates, spec["val_start_req"], spec["val_end_req"], GUARD_DAYS)
    prv_a = int(np.searchsorted(pc.dates, np.datetime64(spec["prediction_start_req"], "D"), side="left"))
    prv_b = int(np.searchsorted(pc.dates, np.datetime64(spec["prediction_end_req"], "D"), side="right"))

    tr_days = pc.range_day_indices(tr_a, tr_b, require_cash_label=True)
    va_days = pc.range_day_indices(va_a, va_b, require_cash_label=True)
    pr_days = pc.range_day_indices(prv_a, prv_b, require_cash_label=False)
    if len(tr_days) < 50 or len(va_days) < 20 or len(pr_days) == 0:
        raise ValueError(f"{bid}: insufficient days tr={len(tr_days)} va={len(va_days)} pr={len(pr_days)}")

    # Read rows via sequential file I/O instead of mmap slices/fancy indexing:
    # touching nearly all 7.5 GB of X_* through mmap inflates process working set
    # (~6.8 GB on the 2026 block) and starves free memory on the shared host.
    reader = _RawPanelRows(pc)

    # Fit normalization strictly on the block's pre-validation training segment.
    rng_np = np.random.default_rng(42)
    samp_idx = np.sort(rng_np.choice(np.arange(tr_a, tr_b), size=min(300_000, tr_b - tr_a), replace=False))
    xs_samp = reader.read_rows(samp_idx)
    q01_s, q99_s, mu_s, sd_s = _fit_norm_stats(xs_samp)
    del xs_samp
    gc.collect()
    q01_c, q99_c, mu_c, sd_c = _fit_norm_stats(pc.pstyle_by_day[tr_days])
    np.savez(
        bdir / "norm_stats.npz",
        q01_s=q01_s,
        q99_s=q99_s,
        mu_s=mu_s,
        sd_s=sd_s,
        q01_c=q01_c,
        q99_c=q99_c,
        mu_c=mu_c,
        sd_c=sd_c,
    )

    tr_buf_cap = 1024
    tr_xs: list[np.ndarray] = []
    tr_yr: list[np.ndarray] = []
    tr_y10: list[np.ndarray] = []
    tr_xc: list[np.ndarray] = []
    for d_i in tr_days:
        da, db = int(max(tr_a, pc.day_start[d_i])), int(min(tr_b, pc.day_end[d_i]))
        ok = np.flatnonzero(pc.ok_y[da:db])
        if len(ok) < 64:
            continue
        if len(ok) > tr_buf_cap:
            ok = np.sort(rng_np.choice(ok, size=tr_buf_cap, replace=False))
        x_d = reader.read(da, db)[ok]
        tr_xs.append(_apply_norm(x_d, q01_s, q99_s, mu_s, sd_s).astype(np.float16))
        tr_yr.append(pc.y_rank[da:db][ok].astype(np.float16))
        tr_y10.append(pc.y10[da:db][ok].astype(np.float16))
        tr_xc.append(_apply_norm(pc.pstyle_by_day[d_i], q01_c, q99_c, mu_c, sd_c))

    va_xs: list[np.ndarray] = []
    va_yr: list[np.ndarray] = []
    va_y10: list[np.ndarray] = []
    va_xc: list[np.ndarray] = []
    for d_i in va_days:
        da, db = int(max(va_a, pc.day_start[d_i])), int(min(va_b, pc.day_end[d_i]))
        ok = np.flatnonzero(pc.ok_y[da:db])
        if len(ok) < 64:
            continue
        x_d = reader.read(da, db)[ok]
        va_xs.append(_apply_norm(x_d, q01_s, q99_s, mu_s, sd_s).astype(np.float16))
        va_yr.append(pc.y_rank[da:db][ok])
        va_y10.append(pc.y10[da:db][ok])
        va_xc.append(_apply_norm(pc.pstyle_by_day[d_i], q01_c, q99_c, mu_c, sd_c))

    pr_xs: list[np.ndarray] = []
    pr_xc: list[np.ndarray] = []
    pr_offsets: list[tuple[int, int]] = []
    for d_i in pr_days:
        da, db = int(max(prv_a, pc.day_start[d_i])), int(min(prv_b, pc.day_end[d_i]))
        x_d = _apply_norm(reader.read(da, db), q01_s, q99_s, mu_s, sd_s).astype(np.float16)
        pr_xs.append(x_d)
        pr_xc.append(_apply_norm(pc.pstyle_by_day[d_i], q01_c, q99_c, mu_c, sd_c))
        pr_offsets.append((da - prv_a, db - prv_a))
    reader.close()

    n_tr_days = len(tr_xs)
    print(
        f"[radar2-oof] {bid} data ready ({time.perf_counter()-t0:.1f}s): "
        f"tr={n_tr_days}d va={len(va_xs)}d pr={len(pr_xs)}d "
        f"tr_rows={spec['train_start_req']}..{spec['train_end_req']} "
        f"val={spec['val_start_req']}..{spec['val_end_req']} "
        f"pred={spec['prediction_start_req']}..{spec['prediction_end_req']}",
        flush=True,
    )

    acc_s = np.zeros(prv_b - prv_a, dtype=np.float64)
    acc_c = np.zeros(len(pr_days), dtype=np.float64)
    best_eps: list[int] = []
    val_metrics: list[dict[str, float]] = []
    seed_files: dict[str, str] = {}

    for seed in R2_SEEDS_3:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = CrossSectionalCashTransformer(
            n_stock=pc.n_stock_cols,
            n_cash=len(P_STYLE_COLS),
            d_model=d_model,
            nhead=4,
            n_layers=n_layers,
            dropout=0.2,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        best_score = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        best_ep = 0
        best_vm: dict[str, float] = {}
        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n_tr_days)
            for st in range(0, n_tr_days, batch_days):
                b_idx = perm[st : st + batch_days]
                bs = len(b_idx)
                xb = np.zeros((bs, n_sample, pc.n_stock_cols), dtype=np.float32)
                yrb = np.zeros((bs, n_sample), dtype=np.float32)
                zb = np.zeros((bs, n_sample), dtype=np.float32)
                mb = np.zeros((bs, n_sample), dtype=bool)
                cb = np.empty((bs, len(P_STYLE_COLS)), dtype=np.float32)
                for j, di in enumerate(b_idx):
                    xd = tr_xs[di]
                    nd = len(xd)
                    if nd >= n_sample:
                        pick = rng.choice(nd, size=n_sample, replace=False)
                        xb[j] = xd[pick]
                        yrb[j] = tr_yr[di][pick]
                        zb[j] = (tr_y10[di][pick] > R_CASH_10D).astype(np.float32)
                        mb[j] = True
                    else:
                        xb[j, :nd] = xd
                        yrb[j, :nd] = tr_yr[di]
                        zb[j, :nd] = (tr_y10[di] > R_CASH_10D).astype(np.float32)
                        mb[j, :nd] = True
                    cb[j] = tr_xc[di]

                tx = torch.from_numpy(xb).to(device, non_blocking=True)
                tc = torch.from_numpy(cb).to(device, non_blocking=True)
                tyr = torch.from_numpy(yrb).to(device, non_blocking=True)
                tz = torch.from_numpy(zb).to(device, non_blocking=True)
                tm = torch.from_numpy(mb).to(device, non_blocking=True)
                pad_mask = torch.cat([torch.zeros((bs, 1), dtype=torch.bool, device=device), ~tm], dim=1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_sc, c_sc = model(tx, tc, key_padding_mask=pad_mask)
                    loss_rank = _sym_rank_loss(s_sc.float(), tyr, tm)
                    diff = 4.0 * (s_sc.float() - c_sc.float().unsqueeze(1))
                    bce = F.binary_cross_entropy_with_logits(diff[tm], tz[tm])
                    loss = loss_rank + lam * 0.25 * bce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep == 1 or ep % 2 == 0 or ep == epochs:
                model.eval()
                v_ics: list[float] = []
                v_bces: list[float] = []
                with torch.no_grad():
                    for xd, _yr, y10_d, xc_d in zip(va_xs, va_yr, va_y10, va_xc, strict=True):
                        tx = torch.from_numpy(xd.astype(np.float32)).unsqueeze(0).to(device)
                        tc = torch.from_numpy(xc_d).unsqueeze(0).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            s_sc, c_sc = model(tx, tc)
                        sn = s_sc.float().squeeze(0).cpu().numpy()
                        cn = float(c_sc.float().item())
                        v_ics.append(rank_ic(sn, y10_d))
                        z_d = (y10_d > R_CASH_10D).astype(np.float32)
                        df_t = torch.from_numpy(4.0 * (sn - cn))
                        v_bces.append(float(F.binary_cross_entropy_with_logits(df_t, torch.from_numpy(z_d)).item()))
                v_ic = float(np.nanmean(v_ics))
                v_bce = float(np.mean(v_bces))
                sel = v_ic - 0.05 * v_bce
                if sel > best_score:
                    best_score = sel
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_vm = {"val_ic": round(v_ic, 5), "val_bce": round(v_bce, 5)}

        assert best_state is not None
        ckpt = bdir / f"s{seed}.pt"
        torch.save(best_state, ckpt)
        seed_files[ckpt.name] = _sha256(ckpt)
        model.load_state_dict(best_state)
        model.eval()
        ps_seed = np.zeros(prv_b - prv_a, dtype=np.float64)
        pc_seed = np.zeros(len(pr_days), dtype=np.float64)
        with torch.no_grad():
            for j, (xd, xc_d, (o0, o1)) in enumerate(zip(pr_xs, pr_xc, pr_offsets, strict=True)):
                tx = torch.from_numpy(xd.astype(np.float32)).unsqueeze(0).to(device)
                tc = torch.from_numpy(xc_d).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_sc, c_sc = model(tx, tc)
                ps_seed[o0:o1] = s_sc.float().squeeze(0).cpu().numpy()
                pc_seed[j] = float(c_sc.float().item())
        acc_s += ps_seed / len(R2_SEEDS_3)
        acc_c += pc_seed / len(R2_SEEDS_3)
        best_eps.append(best_ep)
        val_metrics.append(best_vm)
        print(f"[radar2-oof] {bid} seed={seed} best_ep={best_ep} val={best_vm}", flush=True)
        del model, opt, sched, best_state
        torch.cuda.empty_cache()

    # Daily causal margin c_z_top100 = (cash_score - median(top100)) / std(all stocks).
    dates_out: list[str] = []
    z_out: list[float] = []
    cash_pct_out: list[float] = []
    cash_score_out: list[float] = []
    n_stocks_out: list[int] = []
    for j, d_i in enumerate(pr_days):
        o0, o1 = pr_offsets[j]
        sc_d = acc_s[o0:o1]
        if len(sc_d) == 0:
            continue
        top_k = min(100, len(sc_d))
        top_med = float(np.median(np.partition(sc_d, -top_k)[-top_k:]))
        std_d = float(np.std(sc_d))
        if not np.isfinite(std_d) or std_d < 1e-12:
            raise ValueError(f"{bid}: degenerate cross-sectional std on {pc.uniq_dates[d_i]}")
        cs = float(acc_c[j])
        dates_out.append(str(pc.uniq_dates[d_i]))
        z_out.append(float((cs - top_med) / std_d))
        cash_pct_out.append(float(np.mean(sc_d <= cs)))
        cash_score_out.append(cs)
        n_stocks_out.append(int(len(sc_d)))

    np.savez(
        npz_path,
        dates=np.asarray(dates_out, dtype="U10"),
        c_z_top100=np.asarray(z_out, dtype=np.float64),
        cash_pct=np.asarray(cash_pct_out, dtype=np.float64),
        cash_score=np.asarray(cash_score_out, dtype=np.float64),
        n_stocks=np.asarray(n_stocks_out, dtype=np.int64),
    )

    # Actual last row/date used by model training and early stopping.
    tr_last_date = str(pc.dates[tr_b - 1]) if tr_b > tr_a else None
    va_last_date = str(pc.dates[va_b - 1]) if va_b > va_a else None
    meta = {
        **spec,
        "n_train_days": int(n_tr_days),
        "n_val_days": int(len(va_xs)),
        "n_pred_days": int(len(dates_out)),
        "train_slice_dates": [str(pc.dates[tr_a]), tr_last_date],
        "val_slice_dates": [str(pc.dates[va_a]), va_last_date],
        "pred_slice_dates": [dates_out[0], dates_out[-1]],
        "last_train_sample_date": tr_last_date,
        "last_val_sample_date": va_last_date,
        "last_used_sample_date": va_last_date,
        "best_epochs": best_eps,
        "val_metrics": val_metrics,
        "seeds": list(R2_SEEDS_3),
        "recipe": "C_attn_lam050 (d=64, nhead=4, L=1, sym_rank + 0.5*0.25*BCE, 12 epochs, 3 seeds)",
        "files_sha256": {**seed_files, "norm_stats.npz": _sha256(bdir / "norm_stats.npz")},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[radar2-oof] {bid} DONE {meta['elapsed_sec']:.1f}s pred_days={len(dates_out)} "
        f"best_ep={best_eps} last_used={va_last_date}",
        flush=True,
    )

    del tr_xs, tr_yr, tr_y10, tr_xc, va_xs, va_yr, va_y10, va_xc, pr_xs, pr_xc
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def _guarded_cut_exclusive(pc: PanelContext, start: str, end: str) -> str:
    """Return the exclusive date bound after dropping ``guard`` dates from [start, end]."""
    i0 = int(np.searchsorted(pc.dates, np.datetime64(start, "D"), side="left"))
    i1 = int(np.searchsorted(pc.dates, np.datetime64(end, "D"), side="right"))
    uniq = np.unique(pc.dates[i0:i1])
    if len(uniq) <= GUARD_DAYS:
        raise ValueError(f"Window {start}..{end} too short for guard={GUARD_DAYS}")
    return str(np.datetime64(uniq[-GUARD_DAYS], "D"))


def _load_library(pc: PanelContext, out_root: Path, years: list[int]) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    all_dates: list[str] = []
    all_vals: list[float] = []
    metas: list[dict[str, Any]] = []
    for year in years:
        bdir = out_root / "library" / f"B{year}"
        meta = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
        d = np.load(bdir / "block.npz", allow_pickle=False)
        ds = [str(x) for x in d["dates"]]
        vals = [float(v) for v in d["c_z_top100"]]
        metas.append(meta)
        all_dates.extend(ds)
        all_vals.extend(vals)
    order = np.argsort(np.asarray(all_dates), kind="mergesort")
    dates = np.asarray(all_dates, dtype="U10")[order]
    vals = np.asarray(all_vals, dtype=np.float64)[order]
    if len(np.unique(dates)) != len(dates):
        raise ValueError("Duplicate OOF dates across library blocks")
    # Leak proof: map each date to its block's info cutoff and assert >= 11 trading-day gap.
    ud = _unique_dates(pc)
    date_to_uidx = {str(x): i for i, x in enumerate(ud)}
    cutoff_dates: list[str] = []
    for m in metas:
        c = str(m["model_info_cutoff_date"])
        s = str(m["prediction_start_req"])
        gap_dates = date_to_uidx[s] - date_to_uidx[c]
        if gap_dates < GUARD_DAYS:
            raise AssertionError(f"{m['block_id']}: cutoff gap {gap_dates} < {GUARD_DAYS}")
        # Every validation/train row plus label horizon ends <= model_info_cutoff_date.
        if str(m["last_used_sample_date"]) > c:
            raise AssertionError(f"{m['block_id']}: last_used_sample_date > cutoff")
    for dt_np in dates:
        dt = str(dt_np)
        matched = None
        for m in metas:
            if str(m["prediction_start_req"]) <= dt <= str(m["prediction_end_req"]):
                matched = m
                break
        if matched is None:
            raise AssertionError(f"OOF date {dt} not covered by any library block")
        c = str(matched["model_info_cutoff_date"])
        gap = date_to_uidx[dt] - date_to_uidx[c]
        if gap < GUARD_DAYS:
            raise AssertionError(f"{matched['block_id']}: OOF date {dt} gap {gap} < {GUARD_DAYS}")
        cutoff_dates.append(c)
    if len(cutoff_dates) != len(dates):
        raise AssertionError("Could not map every OOF date to a block")
    return dates, vals, metas


def calibrate(
    pc: PanelContext,
    out_root: Path,
    years: list[int],
    *,
    cutoff: str = DEFAULT_CUTOFF,
) -> dict[str, Any]:
    dates, vals, metas = _load_library(pc, out_root, years)
    quantiles: dict[str, dict[str, float]] = {}
    fold_meta: dict[str, Any] = {}
    ud = _unique_dates(pc)
    date_to_uidx = {str(x): i for i, x in enumerate(ud)}
    block_by_date: dict[str, dict[str, Any]] = {}
    for m in metas:
        for i, dt in enumerate(dates):
            if str(m["prediction_start_req"]) <= str(dt) <= str(m["prediction_end_req"]):
                block_by_date[str(dt)] = m

    for fn in ALL_FOLDS:
        fold = _get_fold(fn, "expanding")
        cut_ex = _guarded_cut_exclusive(pc, fold.train_start, fold.val_end)
        mask = dates < cut_ex
        hist_dates = dates[mask]
        hist_vals = vals[mask]
        if len(hist_vals) < 200:
            raise ValueError(f"{fn}: too few OOF history days {len(hist_vals)}")
        # Prove each selected prediction came from a model with info cutoff <= t - guard
        # and cutoff <= current fold val_end.
        min_gap = 10**9
        max_cutoff = ""
        for dt in hist_dates:
            m = block_by_date[str(dt)]
            c = str(m["model_info_cutoff_date"])
            gap = date_to_uidx[str(dt)] - date_to_uidx[c]
            if gap < GUARD_DAYS:
                raise AssertionError(f"{fn}: date {dt} model {m['block_id']} gap {gap}")
            if c > fold.val_end:
                raise AssertionError(f"{fn}: model cutoff {c} > fold.val_end {fold.val_end}")
            if gap < min_gap:
                min_gap = int(gap)
            if c > max_cutoff:
                max_cutoff = c
        q = {str(q): float(np.quantile(hist_vals, q / 100.0)) for q in QUANTILES}
        quantiles[fn] = q
        fold_meta[fn] = {
            "fold": fn,
            "train_start": fold.train_start,
            "val_end": fold.val_end,
            "test_start": fold.test_start,
            "test_end": fold.test_end,
            "history_cut_exclusive": cut_ex,
            "n_history_days": int(len(hist_vals)),
            "history_start": str(hist_dates[0]),
            "history_end": str(hist_dates[-1]),
            "blocks_used": sorted({str(block_by_date[str(dt)]["block_id"]) for dt in hist_dates}),
            "max_model_info_cutoff": max_cutoff,
            "min_pred_gap_trading_days": int(min_gap),
            "quantiles": q,
            "q20": q["20"],
            "q60": q["60"],
            "q90": q["90"],
        }

    cutoff_cut_ex = _guarded_cut_exclusive(pc, "2015-07-01", cutoff)
    cand_mask = dates < cutoff_cut_ex
    cand_vals = vals[cand_mask]
    cand_q = {str(q): float(np.quantile(cand_vals, q / 100.0)) for q in QUANTILES}
    calibration = {
        "cutoff_date": cutoff,
        "guard_days": GUARD_DAYS,
        "library_quantile_specs": {
            "quantile_method": "numpy.quantile linear on daily c_z_top100 OOF series",
            "blocks": [
                {
                    "block_id": m["block_id"],
                    "train_start_req": m["train_start_req"],
                    "train_end_req": m["train_end_req"],
                    "val_start_req": m["val_start_req"],
                    "val_end_req": m["val_end_req"],
                    "prediction_start_req": m["prediction_start_req"],
                    "prediction_end_req": m["prediction_end_req"],
                    "model_info_cutoff_date": m["model_info_cutoff_date"],
                    "last_used_sample_date": m["last_used_sample_date"],
                    "last_val_sample_date": m["last_val_sample_date"],
                    "n_pred_days": m["n_pred_days"],
                    "n_train_days": m["n_train_days"],
                    "n_val_days": m["n_val_days"],
                    "best_epochs": m["best_epochs"],
                    "val_metrics": m["val_metrics"],
                }
                for m in metas
            ],
        },
        "oof_series_dates": [str(x) for x in dates],
        "oof_series_values": [float(x) for x in vals],
        "fold_calibration": fold_meta,
        "candidate_manifest_quantiles": {
            "cut_exclusive": cutoff_cut_ex,
            "n_history_days": int(len(cand_vals)),
            "history_start": str(dates[cand_mask][0]),
            "history_end": str(dates[cand_mask][-1]),
            "quantiles": cand_q,
        },
        "oof_total_days": int(len(dates)),
    }
    cal_path = out_root / "calibration.json"
    cal_path.write_text(json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8")
    compact = {
        "cutoff_date": cutoff,
        "guard_days": GUARD_DAYS,
        "oof_total_days": int(len(dates)),
        "oof_range": [str(dates[0]), str(dates[-1])],
        "candidate_manifest_quantiles": calibration["candidate_manifest_quantiles"],
        "fold_meta": {
            fn: {
                k: fold_meta[fn][k]
                for k in (
                    "history_cut_exclusive",
                    "n_history_days",
                    "history_start",
                    "history_end",
                    "blocks_used",
                    "max_model_info_cutoff",
                    "min_pred_gap_trading_days",
                    "q20",
                    "q60",
                    "q90",
                )
            }
            for fn in ALL_FOLDS
        },
    }
    (out_root / "calibration_compact.json").write_text(
        json.dumps(compact, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[radar2-oof] calibration written -> {cal_path}")
    for fn in ALL_FOLDS:
        m = fold_meta[fn]
        print(
            f"  {fn:9s} n={m['n_history_days']:4d} {m['history_start']}..{m['history_end']} "
            f"q20={m['q20']:+.3f} q60={m['q60']:+.3f} q90={m['q90']:+.3f} "
            f"min_gap={m['min_pred_gap_trading_days']} max_cut={m['max_model_info_cutoff']}",
            flush=True,
        )
    return calibration


def _ramp(val: float, lo: float, hi: float, fl: float) -> float:
    if hi <= lo:
        return fl if val >= hi else 1.0
    if val <= lo:
        return 1.0
    if val >= hi:
        return fl
    return float(1.0 - (1.0 - fl) * ((val - lo) / (hi - lo)))


def write_candidate_manifest(
    pc: PanelContext,
    out_root: Path,
    *,
    baseline_dir: Path,
    candidate_path: Path,
    cutoff: str = DEFAULT_CUTOFF,
) -> dict[str, Any]:
    cal = json.loads((out_root / "calibration.json").read_text(encoding="utf-8"))
    base_manifest_path = baseline_dir / "manifest.json"
    manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    # Verify all production artifact digests without touching the baseline directory.
    checked = 0
    for sec in ("exp_fix100", "hy_fix60", "cash_rank_r1_def_es", "cash_radar_c_attn"):
        for rel, sha_exp in manifest[sec]["files_sha256"].items():
            got = _sha256(baseline_dir / rel)
            if got != sha_exp:
                raise ValueError(f"SHA-256 check failed for baseline {rel}")
            checked += 1

    cand_man = cal["candidate_manifest_quantiles"]
    old_r2 = manifest["cash_radar_c_attn"]
    old_quantiles = {str(k): float(v) for k, v in old_r2["causal_c_z_top100_quantiles"].items()}
    manifest["bundle_name"] = "B4060_robust_v2_oof_candidate"
    manifest["candidate_status"] = "pending_confirmation_not_production"
    manifest["base_manifest_dir"] = baseline_dir.as_posix()
    manifest["artifact_paths_relative_to"] = baseline_dir.as_posix()
    manifest["open_gates"] = [
        g for g in manifest.get("open_gates", []) if g != "c_attn_quantiles_from_oos_test_folds_not_train_oof"
    ] + ["candidate_manifest_not_promoted_to_production_baseline"]
    old_r2["quantile_source"] = (
        "train-period expanding-window OOF c_z_top100 library; per-fold fold calibration <= val_end (guard=11), "
        f"manifest series truncated at cutoff {cutoff} with guard=11"
    )
    old_r2["quantile_history_days"] = int(cand_man["n_history_days"])
    old_r2["quantile_history_range"] = [cand_man["history_start"], cand_man["history_end"]]
    old_r2["causal_c_z_top100_quantiles"] = {str(k): float(v) for k, v in cand_man["quantiles"].items()}
    old_r2["candidate_calibration_meta"] = {
        "cutoff_date": cutoff,
        "guard_days": GUARD_DAYS,
        "cut_exclusive": cand_man["cut_exclusive"],
        "n_history_days": cand_man["n_history_days"],
        "library_blocks": [
            b["block_id"] for b in cal["library_quantile_specs"]["blocks"]
        ],
        "per_fold_oof_meta_path": (out_root / "calibration.json").as_posix(),
        "production_baseline_untouched": True,
    }
    smoke = manifest.get("smoke_check", {})
    if "r2_c_z_top100" in smoke:
        r1_pred = float(smoke["r1_pred_cash_rank"])
        r2_cz = float(smoke["r2_c_z_top100"])
        q1 = manifest["cash_rank_r1_def_es"]["purged_oof_quantiles"]
        q2 = old_r2["causal_c_z_top100_quantiles"]
        presets: dict[str, Any] = {}
        for pname, lo_k, hi_k, fl in (
            ("q20_q90_f00", "20", "90", 0.0),
            ("q60_q90_f00", "60", "90", 0.0),
            ("q20_q90_f50", "20", "90", 0.5),
        ):
            e1 = _ramp(r1_pred, float(q1[lo_k]), float(q1[hi_k]), fl)
            e2 = _ramp(r2_cz, float(q2[lo_k]), float(q2[hi_k]), fl)
            presets[pname] = {
                "r1_exp": round(e1, 4),
                "r2_exp": round(e2, 4),
                "cautious_min_exp": round(min(e1, e2), 4),
            }
        smoke["presets"] = presets
        smoke["recommended_exposure"] = presets[manifest["strategy"]["exposure_policy"]["preset"]]["cautious_min_exp"]
        smoke["quantile_source"] = "candidate_train_oof"
        manifest["smoke_check"] = smoke

    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[radar2-oof] candidate manifest -> {candidate_path} "
        f"(sha256_verified={checked}, old_q20={old_quantiles['20']:.3f}, "
        f"new_q20={old_r2['causal_c_z_top100_quantiles']['20']:.3f})",
        flush=True,
    )
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description="Train-period expanding-window OOF calibration for C_attn_lam050")
    p.add_argument("--stage", choices=("library", "calibrate", "manifest", "all"), default="all")
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--tier2e-panel", default=DEFAULT_TIER2E_PANEL)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--years", nargs="+", type=int, default=list(range(2017, 2027)))
    p.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    p.add_argument("--baseline-dir", default=DEFAULT_BASELINE_DIR)
    p.add_argument("--candidate-manifest", default=DEFAULT_CANDIDATE_MANIFEST)
    args = p.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    pc = PanelContext(Path(args.panel_dir), Path(args.tier2e_panel))
    if args.stage in ("library", "all"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required to train C_attn_lam050 OOF library")
        device = torch.device("cuda")
        specs = _block_specs(pc, list(args.years), args.cutoff)
        for spec in specs:
            _train_block(pc, spec, out_root, device=device)
    if args.stage in ("calibrate", "all"):
        calibrate(pc, out_root, list(args.years), cutoff=args.cutoff)
    if args.stage in ("manifest", "all"):
        write_candidate_manifest(
            pc,
            out_root,
            baseline_dir=Path(args.baseline_dir),
            candidate_path=Path(args.candidate_manifest),
            cutoff=args.cutoff,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
