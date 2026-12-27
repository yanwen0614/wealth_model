"""Multi-horizon (H5 / H10 / H20) stock-picker fusion research pipeline.

Stages
------
``train``     Train H5, H20 and joint-label (mean of H5/H10/H20 daily centered
              ranks) XGBoost models on the 5,215-stock 170-column PIT panel with
              the exact fixed-tree recipe of the B4060_robust_v2 stock picker
              (``exp_fix100`` + ``hy_fix60``, 10 seeds, depth 5/6 alternating).
              Training uses a shared finite-label mask and strictly purged
              windows with ``guard=21`` trading days (covers the H20 label
              horizon ``t+1+20`` with zero boundary lookahead).  Label ranks are
              always computed on the full daily valid cross-section; optional
              ``--max-stocks-per-day N --sample-seed S`` applies a deterministic
              per-date no-replacement cap to training rows only.  Per fold the
              feature slice is read once in contiguous chunks and the resulting
              QuantileDMatrix is reused across the trained label variants via
              ``set_label``; trained models are serialized to ubj bytes and the
              QDM is released before chunked test prediction.
``screen``    Offline screening on representative or all folds: correlation
              with the baseline H10 score, offline RankIC against y5/y10/y20 and
              top-100 daily turnover proxy.  Screening never replaces the
              end-to-end ``backtest-core`` gate.
``backtest``  End-to-end ``backtest-core`` evaluation on the B4060_robust_v2
              dual-radar ``cautious_min`` (``exp_min``) exposures from
              ``logs/dual_radar_fusion_20261227/dual_radar_signals.json``:
              4 grids (``w40/w50 x t1000/t1200``) x 3 ramps x 14 folds.
``plateau``   No-exposure wide exit-threshold plateau (700..1300) on F1..F10 at
              ``w50`` for criterion #8 comparability against the published
              baseline wide-window value.
``summary``   Aggregate our backtest folds together with the existing baseline
              dual-radar folds into a same-scale comparison table + JSON.

Read-only baseline inputs: ``logs/b4060_robust_20261226`` (10-seed H10 raw
predictions and fold indices) and ``logs/dual_radar_fusion_20261227`` (baseline
``exp_min`` exposure maps and per-fold backtest results).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from scripts.research.walkforward_folds import Fold, half_year_train_start
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

DEFAULT_PANEL_DIR = "tmp/new_data_20261226/panel_cache"
DEFAULT_OUT_ROOT = "logs/selection_multihorizon_20261227"
DEFAULT_ROBUST_ROOT = "logs/b4060_robust_20261226"
DEFAULT_DUAL_DIR = "logs/dual_radar_fusion_20261227"
DEFAULT_NEW_PARQUET = (
    "Z:/prd/train_data/v14_panel_latest/"
    "train_data_v1_F61-f61148bf_20240101-20261218_ef9c359ab1d2.parquet"
)
DEFAULT_RAW_MARKET_DIR = "Z:/prd/kline/day"
DEFAULT_STATUS_DB = "Z:/prd/quant_data_prd.db"
DEFAULT_INDEX_DIR = "Z:/prd/kline_index/day"
DEFAULT_BENCHMARK = "000300.SH"
HORIZON_GUARD = 21  # H20 label reaches t+21 trading days; strict boundary purge.
SEEDS_10: tuple[int, ...] = (42, 123, 2024, 7, 99, 777, 11, 29, 53, 89)
WIDE_THRS: tuple[int, ...] = (700, 800, 900, 1000, 1100, 1200, 1300)
TAX_POLICY = "cash_dividend_20pct_stress"
ALL_GRIDS: tuple[tuple[str, float, int], ...] = (
    ("w40_t1000", 0.40, 1000),
    ("w40_t1200", 0.40, 1200),
    ("w50_t1000", 0.50, 1000),
    ("w50_t1200", 0.50, 1200),
)
RAMPS: tuple[tuple[str, str, str, float], ...] = (
    ("q20_q90_f50", "q20", "q90", 0.50),
    ("q20_q90_f00", "q20", "q90", 0.00),
    ("q60_q90_f00", "q60", "q90", 0.00),
)
EXTRA_FOLDS = {
    "F11": Fold("F11", "2015-07-01", "2025-03-31", "2025-04-01", "2025-09-30", "2025-10-01", "2026-03-31"),
    "F12": Fold("F12", "2015-07-01", "2025-09-30", "2025-10-01", "2026-03-31", "2026-04-01", "2026-09-30"),
    "F13_POST": Fold("F13_POST", "2015-07-01", "2026-03-31", "2026-04-01", "2026-09-30", "2026-10-08", "2026-12-18"),
    "OOD_1M": Fold("OOD_1M", "2015-07-01", "2026-04-30", "2026-05-01", "2026-11-02", "2026-11-19", "2026-12-18"),
}
ALL_FOLDS: tuple[str, ...] = (*FOLD_NAMES_V2, "F11", "F12", "F13_POST", "OOD_1M")


def _get_fold(name: str, proto: str) -> Fold:
    if name in EXTRA_FOLDS:
        f = EXTRA_FOLDS[name]
        if proto == "half_year":
            return Fold(f.name, half_year_train_start(f.train_end), f.train_end,
                        f.val_start, f.val_end, f.test_start, f.test_end)
        return f
    return get_fold_v2_for_protocol(name, proto)


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray, method: str = "average") -> np.ndarray:
    s = pd.Series(values, dtype=np.float64)
    r = s.groupby(dates, sort=False).rank(pct=True, method=method) - 0.5
    return r.to_numpy(dtype=np.float32)


def _rank_ic(scores: np.ndarray, future_ret: np.ndarray) -> float:
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(future_ret, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("rank_ic input contains NaN/Inf")
    xr = np.argsort(np.argsort(x)).astype(np.float64)
    yr = np.argsort(np.argsort(y)).astype(np.float64)
    xr -= xr.mean()
    yr -= yr.mean()
    denom = np.sqrt((xr ** 2).sum() * (yr ** 2).sum())
    return float((xr * yr).sum() / denom) if denom > 0 else 0.0


def _mean_ic(preds: np.ndarray, y: np.ndarray, dates: np.ndarray) -> float:
    ok = np.isfinite(preds) & np.isfinite(y)
    if not np.any(ok):
        return float("nan")
    df = pd.DataFrame({"d": dates[ok], "p": preds[ok], "y": y[ok]})
    ics = [_rank_ic(g["p"].to_numpy(), g["y"].to_numpy()) for _, g in df.groupby("d", sort=False) if len(g) >= 20]
    return float(np.mean(ics)) if ics else float("nan")


def _safe_bounds(dates: np.ndarray, start: str, end: str, guard: int = 21) -> tuple[int, int]:
    i0 = int(np.searchsorted(dates, np.datetime64(start, "D"), side="left"))
    i1 = int(np.searchsorted(dates, np.datetime64(end, "D"), side="right"))
    sd = dates[i0:i1]
    uniq = np.unique(sd)
    if len(uniq) <= guard:
        return i0, i0
    cut = uniq[-guard]
    j1 = int(np.searchsorted(dates, cut, side="left"))
    return i0, max(i0, min(i1, j1))


def _load_seed_preds(out_dir: Path, arm: str, fn: str, seeds: tuple[int, ...]) -> np.ndarray:
    d = out_dir / "raw_preds" / arm / fn
    acc = np.zeros_like(np.load(d / f"s{seeds[0]}.npy"), dtype=np.float64)
    for s in seeds:
        acc += np.load(d / f"s{s}.npy").astype(np.float64)
    return acc / len(seeds)


def _blend_rank_score(exp_pred: np.ndarray, hy_pred: np.ndarray, d_te: np.ndarray, w_exp: float) -> np.ndarray:
    re = _daily_centered_rank(exp_pred, d_te).astype(np.float64)
    rh = _daily_centered_rank(hy_pred, d_te).astype(np.float64)
    return _daily_centered_rank(w_exp * re + (1.0 - w_exp) * rh, d_te).astype(np.float64) * 0.05


def _spearman_avg(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    ra = pd.Series(a).rank(method="average").to_numpy(dtype=np.float64)
    rb = pd.Series(b).rank(method="average").to_numpy(dtype=np.float64)
    c = float(np.corrcoef(ra, rb)[0, 1])
    return c if np.isfinite(c) else None


def _build_liq_map(panel_dir: Path, days: np.ndarray, min_amt_pct: float, min_price: float) -> dict[Any, frozenset[str]]:
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates_all = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes_all = np.load(panel_dir / "codes.npy", mmap_mode="r")
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_pr = meta["extra_cols"].index("log_raw_price")
    j0 = int(np.searchsorted(dates_all, np.datetime64(str(days[0]), "D"), side="left"))
    j1 = int(np.searchsorted(dates_all, np.datetime64(str(days[-1]), "D"), side="right"))
    amt_pct = np.asarray(x_ext_m[j0:j1, i_amt], dtype=np.float64)
    pr_val = np.exp(np.asarray(x_ext_m[j0:j1, i_pr], dtype=np.float64))
    ok = (amt_pct >= min_amt_pct) & (pr_val >= min_price)
    allowed: dict[Any, set[str]] = {}
    for ds, c, flag in zip(np.asarray(dates_all[j0:j1]).astype(str), np.asarray(codes_all[j0:j1]).astype(str), ok, strict=True):
        if flag:
            allowed.setdefault(_date.fromisoformat(ds), set()).add(c)
    return {k: frozenset(v) for k, v in allowed.items()}

TRAIN_VARIANTS: tuple[str, ...] = ("h5", "h20", "joint")
TRAIN_ARMS: tuple[str, ...] = ("exp_fix100", "hy_fix60")
# Pre-registered finite fusion grid (no weight search).
FUSION_SPECS: dict[str, dict[str, float]] = {
    "fa_equal3": {"h5": 1.0 / 3.0, "h10": 1.0 / 3.0, "h20": 1.0 / 3.0},
    "fb_anchor": {"h5": 0.25, "h10": 0.50, "h20": 0.25},
    "fc_h5h10": {"h5": 0.50, "h10": 0.50},
    "fd_h10h20": {"h10": 0.50, "h20": 0.50},
}
JOINT_CANDIDATE = "fj_joint"
SCREEN_CANDIDATES: tuple[str, ...] = (*FUSION_SPECS, JOINT_CANDIDATE)


def _parse_seeds(text: str | None) -> tuple[int, ...]:
    if not text:
        return SEEDS_10
    vals = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not vals:
        raise ValueError("empty seeds")
    return vals


def _parse_list(text: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not text:
        return default
    vals = tuple(x.strip() for x in text.split(",") if x.strip())
    return vals or default


def _depth_for_seed(seed: int) -> int:
    return 5 if SEEDS_10.index(seed) % 2 == 0 else 6


try:
    import psutil as _psutil
except ImportError:  # optional diagnostics dependency
    _psutil = None


def _daily_sample_mask(
    dates: np.ndarray,
    candidates: np.ndarray,
    max_per_day: int,
    seed: int = 20261228,
) -> np.ndarray:
    """Deterministic per-day no-replacement subsample of valid-stock rows.

    Keeps at most ``max_per_day`` candidate rows per trading date, selected by a
    fixed per-date RNG seed; cross-sectional rank labels are still computed on
    the full daily valid universe before this training-row cap is applied.
    """
    if max_per_day <= 0:
        return candidates.copy()
    keep = np.zeros(len(dates), dtype=bool)
    n = len(dates)
    if n == 0:
        return keep
    if not np.all(dates[1:] >= dates[:-1]):
        order = np.argsort(dates, kind="stable")
        ds = dates[order]
        cs = candidates[order]
        cuts = np.flatnonzero(ds[1:] != ds[:-1]) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [n]))
        for day_idx, (s, e) in enumerate(zip(starts, ends, strict=True)):
            idx = np.flatnonzero(cs[s:e])
            if len(idx) <= max_per_day:
                keep[order[s:e][idx]] = True
            else:
                rng = np.random.default_rng(np.random.SeedSequence([seed, int(day_idx)]))
                pick = rng.choice(idx, size=max_per_day, replace=False)
                keep[order[s:e][pick]] = True
        return keep
    cuts = np.flatnonzero(dates[1:] != dates[:-1]) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [n]))
    for day_idx, (s, e) in enumerate(zip(starts, ends, strict=True)):
        idx = np.flatnonzero(candidates[s:e])
        if len(idx) <= max_per_day:
            keep[s + idx] = True
        else:
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(day_idx)]))
            pick = rng.choice(idx, size=max_per_day, replace=False)
            keep[s + pick] = True
    return keep


def _rss_mb() -> float:
    if _psutil is None:
        return float("nan")
    return _psutil.Process().memory_info().rss / 1e6


def _available_gb() -> float:
    if _psutil is None:
        return float("nan")
    return float(_psutil.virtual_memory().available) / 1e9


_X_FILES: tuple[str, ...] = ("X_f71.npy", "X_extra.npy", "X_pitfin.npy")


class _NpyRawReader:
    """Chunked raw ``.npy`` reader via ``seek`` + ``fromfile``.

    Reads contiguous row chunks without mapping the 7.5 GB panel into the
    process address space; OS file cache stays reclaimable and process RSS only
    includes the current chunk.
    """

    def __init__(self, panel_dir: Path) -> None:
        self.handles: dict[str, tuple[Any, int, int]] = {}
        for name in _X_FILES:
            f = (panel_dir / name).open("rb")
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                shape, fortran, dtype = np.lib.format._read_array_header(f, version)
            if fortran or dtype != np.dtype(np.float32) or len(shape) != 2:
                raise ValueError(f"unexpected npy format on {name}: {shape} {fortran} {dtype}")
            self.handles[name] = (f, f.tell(), int(shape[1]))
        self.total_cols = sum(cols for _, _, cols in self.handles.values())
        self.n_rows = int(shape[0])

    def cols(self, name: str) -> int:
        return self.handles[name][2]

    def read(self, name: str, start: int, n: int) -> np.ndarray:
        f, offset, cols = self.handles[name]
        f.seek(offset + start * cols * 4)
        arr = np.fromfile(f, dtype=np.float32, count=n * cols)
        if arr.size != n * cols:
            raise ValueError(f"short read on {name}: {arr.size} != {n * cols}")
        return arr.reshape(n, cols)

    def close(self) -> None:
        for f, _, _ in self.handles.values():
            f.close()
        self.handles.clear()


def _read_chunk_rows(
    reader: _NpyRawReader, start: int, n: int, mask: np.ndarray | None
) -> np.ndarray:
    k = int(np.count_nonzero(mask)) if mask is not None else n
    if k == 0:
        return np.empty((0, reader.total_cols), dtype=np.float32)
    out = np.empty((k, reader.total_cols), dtype=np.float32)
    c0 = 0
    for name in _X_FILES:
        cols = reader.cols(name)
        raw = reader.read(name, start, n)
        out[:, c0 : c0 + cols] = raw if mask is None else raw[mask]
        c0 += cols
    return out


def _load_rows_chunked(
    panel_dir: Path,
    a: int,
    b: int,
    mask: np.ndarray | None = None,
    chunk: int = 150_000,
) -> np.ndarray:
    """Load rows ``[a, b)`` with bounded transient memory (chunked raw reads)."""
    reader = _NpyRawReader(panel_dir)
    try:
        n_rows = int(np.count_nonzero(mask)) if mask is not None else (b - a)
        out = np.empty((n_rows, reader.total_cols), dtype=np.float32)
        pos = 0
        for s in range(a, b, chunk):
            e = min(b, s + chunk)
            m = None if mask is None else mask[s - a : e - a]
            part = _read_chunk_rows(reader, s, e - s, m)
            k = part.shape[0]
            if k:
                out[pos : pos + k] = part
            pos += k
        if pos != n_rows:
            raise ValueError(f"row count mismatch: wrote {pos} expected {n_rows}")
        return out
    finally:
        reader.close()


class _PanelQDMDataIter(xgb.DataIter):
    """Streaming DataIter for QuantileDMatrix with row-mask filtering.

    Yields contiguous raw chunks (float32) and the corresponding already-masked
    label slice.  Keeps peak memory at ``QuantileDMatrix + chunk``.
    """

    def __init__(
        self,
        reader: _NpyRawReader,
        a: int,
        b: int,
        mask: np.ndarray | None,
        labels_masked: np.ndarray,
        chunk: int = 150_000,
    ) -> None:
        super().__init__(cache_prefix=None, release_data=True)
        self.reader = reader
        self.a = a
        self.b = b
        self.mask = mask
        self.labels_masked = labels_masked
        self.chunk = int(chunk)
        self.pos = a
        self.seen = 0

    def reset(self) -> None:
        self.pos = self.a
        self.seen = 0

    def next(self, input_data: Any) -> bool:
        while self.pos < self.b:
            n = min(self.chunk, self.b - self.pos)
            s = self.pos - self.a
            m = None if self.mask is None else self.mask[s : s + n]
            k = int(np.count_nonzero(m)) if m is not None else n
            if k > 0:
                x_chunk = _read_chunk_rows(self.reader, self.pos, n, m)
                y_chunk = self.labels_masked[self.seen : self.seen + k]
                self.seen += k
                self.pos += n
                input_data(data=x_chunk, label=y_chunk)
                return True
            self.pos += n
        return False


def _fit_xgb_seed_booster(
    dtr: xgb.QuantileDMatrix,
    *,
    seed: int,
    max_depth: int,
    lr: float,
    num_round: int,
    mcw: float,
    reg_lambda: float,
    subsample: float,
    colsample: float,
    max_bin: int = 128,
) -> xgb.Booster:
    """Fixed-round GPU XGBoost fit; returns a CPU-predictable booster."""
    params: dict[str, Any] = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "max_bin": max_bin,
        "learning_rate": lr,
        "max_depth": max_depth,
        "subsample": subsample,
        "colsample_bytree": colsample,
        "reg_lambda": reg_lambda,
        "min_child_weight": mcw,
        "seed": seed,
    }
    bst = xgb.train(params, dtr, num_boost_round=num_round, verbose_eval=False)
    bst.set_param({"device": "cpu"})
    return bst


def _raw_dir(out_root: Path, robust_root: Path, variant: str) -> Path:
    if variant == "h10":
        return robust_root / "raw_preds"
    return out_root / "raw_preds" / variant


def _seed_dir(base: Path, arm: str, fn: str) -> Path:
    return base / arm / fn


def _load_ens(
    out_root: Path,
    robust_root: Path,
    variant: str,
    arm: str,
    fn: str,
    seeds: tuple[int, ...],
) -> np.ndarray:
    base = _raw_dir(out_root, robust_root, variant)
    if variant == "h10":
        return _load_seed_preds(robust_root, arm, fn, seeds)
    d = _seed_dir(base, arm, fn)
    acc = np.zeros_like(np.load(d / f"s{seeds[0]}.npy"), dtype=np.float64)
    for s in seeds:
        acc += np.load(d / f"s{s}.npy").astype(np.float64)
    return acc / len(seeds)


# ---------------------------------------------------------------------------
# Stage: train
# ---------------------------------------------------------------------------
def _rank_score(exp_pred: np.ndarray, hy_pred: np.ndarray, dates: np.ndarray, w_exp: float) -> np.ndarray:
    """Daily centered rank blend without the 0.05 score scaling (for fusion)."""
    re = _daily_centered_rank(exp_pred, dates).astype(np.float64)
    rh = _daily_centered_rank(hy_pred, dates).astype(np.float64)
    return _daily_centered_rank(w_exp * re + (1.0 - w_exp) * rh, dates).astype(np.float64)


def run_train(args: argparse.Namespace) -> None:
    t_all = time.perf_counter()
    panel_dir = Path(args.panel_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    folds = list(args.folds) if args.folds else list(ALL_FOLDS)
    seeds = _parse_seeds(args.seeds)
    variants = _parse_list(args.variants, TRAIN_VARIANTS)
    for v in variants:
        if v not in TRAIN_VARIANTS:
            raise ValueError(f"unknown train variant {v!r}")

    dates = np.load(panel_dir / "dates.npy")
    y5 = np.load(panel_dir / "y5.npy", mmap_mode="r")
    y10 = np.load(panel_dir / "y10.npy", mmap_mode="r")
    y20 = np.load(panel_dir / "y20.npy", mmap_mode="r")
    f5 = np.isfinite(y5)
    f10 = np.isfinite(y10)
    f20 = np.isfinite(y20)
    mask_all = f5 & f10 & f20
    max_per_day = int(getattr(args, "max_stocks_per_day", 0) or 0)
    sample_seed = int(getattr(args, "sample_seed", 20261228))
    if max_per_day > 0:
        train_mask = _daily_sample_mask(dates, mask_all, max_per_day, seed=sample_seed)
        print(
            f"[train] daily row cap={max_per_day} seed={sample_seed}: "
            f"valid={int(mask_all.sum()):,} -> kept={int(train_mask.sum()):,}",
            flush=True,
        )
    else:
        train_mask = mask_all

    t_lbl = time.perf_counter()
    need_h5 = "h5" in variants
    need_h20 = "h20" in variants
    need_joint = "joint" in variants
    need_r10 = need_joint
    r5 = r10 = r20 = rj = None
    if need_h5 or need_joint:
        r5 = np.full(len(y5), np.nan, dtype=np.float32)
        r5[f5] = _daily_centered_rank(np.asarray(y5[f5], dtype=np.float32), dates[f5])
    if need_r10:
        r10 = np.full(len(y5), np.nan, dtype=np.float32)
        r10[f10] = _daily_centered_rank(np.asarray(y10[f10], dtype=np.float32), dates[f10])
    if need_h20 or need_joint:
        r20 = np.full(len(y5), np.nan, dtype=np.float32)
        r20[f20] = _daily_centered_rank(np.asarray(y20[f20], dtype=np.float32), dates[f20])
    if need_joint:
        rj = np.full(len(y5), np.nan, dtype=np.float32)
        rj[mask_all] = ((r5[mask_all] + r10[mask_all] + r20[mask_all]) / 3.0).astype(np.float32)
    lab_map: dict[str, np.ndarray] = {}
    if need_h5:
        lab_map["h5"] = r5
    if need_h20:
        lab_map["h20"] = r20
    if need_joint:
        lab_map["joint"] = rj
    init_key = "joint" if "joint" in lab_map else variants[0]
    print(
        f"[train] labels ready in {time.perf_counter()-t_lbl:.1f}s | variants={variants} "
        f"finite y5/y10/y20/all={f5.sum():,}/{f10.sum():,}/{f20.sum():,}/{mask_all.sum():,}",
        flush=True,
    )

    meta_path = out_root / "train_meta.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    arm_cfg = {
        "exp_fix100": {"lr": 0.04, "num_round": 100, "colsample": 0.75, "proto": "expanding"},
        "hy_fix60": {"lr": 0.03, "num_round": 60, "colsample": 0.60, "proto": "half_year"},
    }
    chunk = int(getattr(args, "chunk", 150_000))
    reader = _NpyRawReader(panel_dir)
    try:
        run_cfg = {
            "folds": folds,
            "seeds": list(seeds),
            "variants": list(variants),
            "guard": HORIZON_GUARD,
            "max_stocks_per_day": max_per_day,
            "sample_seed": sample_seed,
            "shared_finite_mask": "finite(y5) & finite(y10) & finite(y20)",
            "train_rows_after_cap": int(train_mask.sum()),
        }
        (out_root / "train_run_config.json").write_text(
            json.dumps(run_cfg, indent=2), encoding="utf-8"
        )
        _run_train_folds(
            args, panel_dir, out_root, folds, seeds, variants,
            y5, y10, y20, train_mask, lab_map, init_key, meta, meta_path, arm_cfg, chunk, reader,
        )
    finally:
        reader.close()
    print(f"[train] stage elapsed {(time.perf_counter()-t_all)/60:.1f}m", flush=True)


def _run_train_folds(
    args: argparse.Namespace,
    panel_dir: Path,
    out_root: Path,
    folds: list[str],
    seeds: tuple[int, ...],
    variants: tuple[str, ...],
    y5: np.ndarray,
    y10: np.ndarray,
    y20: np.ndarray,
    mask_all: np.ndarray,
    lab_map: dict[str, np.ndarray],
    init_key: str,
    meta: dict[str, Any],
    meta_path: Path,
    arm_cfg: dict[str, dict[str, Any]],
    chunk: int,
    reader: _NpyRawReader,
) -> None:
    dates = np.load(panel_dir / "dates.npy")
    for fn in folds:
        expect_paths = [
            out_root / "raw_preds" / v / arm / fn / f"s{s}.npy"
            for v in variants
            for arm in TRAIN_ARMS
            for s in seeds
        ]
        if all(p.exists() for p in expect_paths):
            print(f"[train] {fn} already complete for {variants} seeds={len(seeds)}", flush=True)
            continue
        t_f = time.perf_counter()
        f_exp = _get_fold(fn, "expanding")
        te_a = int(np.searchsorted(dates, np.datetime64(f_exp.test_start, "D"), side="left"))
        te_b = int(np.searchsorted(dates, np.datetime64(f_exp.test_end, "D"), side="right"))
        d_te = dates[te_a:te_b]
        y5_te = np.asarray(y5[te_a:te_b], dtype=np.float64)
        y10_te = np.asarray(y10[te_a:te_b], dtype=np.float64)
        y20_te = np.asarray(y20[te_a:te_b], dtype=np.float64)

        fi_path = Path(args.robust_root) / "fold_index" / f"{fn}.npz"
        if fi_path.exists():
            fi = np.load(fi_path, allow_pickle=True)
            if len(fi["dates"]) != len(d_te) or not np.array_equal(
                np.asarray(fi["dates"]).astype("datetime64[D]"),
                np.asarray(d_te).astype("datetime64[D]"),
            ):
                raise ValueError(f"fold_index dates mismatch on {fn}")

        fold_meta = meta.setdefault(fn, {})
        pending: dict[tuple[str, str, int], bytes] = {}
        rows_by_arm: dict[str, int] = {}
        fit_secs: dict[tuple[str, str], float] = {}
        for arm in TRAIN_ARMS:
            cfg = arm_cfg[arm]
            fold_arm = _get_fold(fn, cfg["proto"])
            tr_a, tr_b = _safe_bounds(dates, fold_arm.train_start, fold_arm.train_end, HORIZON_GUARD)
            m_tr = mask_all[tr_a:tr_b]
            need_any = any(
                not (out_root / "raw_preds" / v / arm / fn / f"s{s}.npy").exists()
                for v in variants
                for s in seeds
            )
            if not need_any:
                continue
            t_d = time.perf_counter()
            rows_est = int(np.count_nonzero(m_tr))
            need_gb = rows_est * 960 / 1e9 + 0.8
            avail_gb = _available_gb()
            print(
                f"[train] {fn:8s} {arm:11s} rows={rows_est:,} "
                f"qdm_mem_est={need_gb:.2f}GB available={avail_gb:.2f}GB",
                flush=True,
            )
            if getattr(args, "require_free_gb", 0.0) and avail_gb < float(args.require_free_gb):
                raise RuntimeError(
                    f"available memory {avail_gb:.2f}GB < require_free_gb {args.require_free_gb:.2f}GB; abort before OOM"
                )
            y_init = np.asarray(lab_map[init_key][tr_a:tr_b][m_tr], dtype=np.float32)
            if not np.all(np.isfinite(y_init)):
                raise ValueError(f"non-finite init label on {fn} {arm}")
            it = _PanelQDMDataIter(reader, tr_a, tr_b, m_tr, y_init, chunk=chunk)
            dtr = xgb.QuantileDMatrix(it, max_bin=128)
            del it, y_init
            gc.collect()
            data_sec = time.perf_counter() - t_d
            rows_used = int(np.count_nonzero(m_tr))
            rows_by_arm[arm] = rows_used
            print(
                f"[train] {fn:8s} {arm:11s} rows={rows_used:,} data_qdm={data_sec:.1f}s "
                f"rss={_rss_mb():.0f}MB",
                flush=True,
            )
            for v in variants:
                need_v = any(
                    not (out_root / "raw_preds" / v / arm / fn / f"s{s}.npy").exists()
                    for s in seeds
                )
                if not need_v:
                    continue
                t_v = time.perf_counter()
                labels = np.asarray(lab_map[v][tr_a:tr_b][m_tr], dtype=np.float32)
                if not np.all(np.isfinite(labels)):
                    raise ValueError(f"non-finite label on {fn} {arm} {v}")
                dtr.set_label(labels)
                del labels
                seed_dir = out_root / "raw_preds" / v / arm / fn
                seed_dir.mkdir(parents=True, exist_ok=True)
                for s in seeds:
                    if (seed_dir / f"s{s}.npy").exists():
                        continue
                    bst = _fit_xgb_seed_booster(
                        dtr,
                        seed=s,
                        max_depth=_depth_for_seed(s),
                        lr=cfg["lr"],
                        num_round=cfg["num_round"],
                        mcw=150.0,
                        reg_lambda=30.0,
                        subsample=0.8,
                        colsample=cfg["colsample"],
                        max_bin=128,
                    )
                    pending[(v, arm, s)] = bytes(bst.save_raw("ubj"))
                    del bst
                fit_secs[(v, arm)] = time.perf_counter() - t_v
                print(
                    f"[train] {fn:8s} {arm:11s} {v:5s} fit {fit_secs[(v, arm)]:6.1f}s "
                    f"rss={_rss_mb():.0f}MB",
                    flush=True,
                )
            del dtr
            gc.collect()

        # Predict all newly trained boosters chunk-by-chunk after releasing QDM,
        # avoiding a persistent full test-feature matrix in RAM.
        if pending:
            t_p = time.perf_counter()
            boosters: dict[tuple[str, str, int], xgb.Booster] = {}
            for k, raw in pending.items():
                bst = xgb.Booster()
                bst.load_model(bytearray(raw))
                bst.set_param({"device": "cpu"})
                boosters[k] = bst
            del pending
            keys = list(boosters.keys())
            pred_buf = {k: np.empty(te_b - te_a, dtype=np.float32) for k in keys}
            for off in range(te_a, te_b, chunk):
                e = min(te_b, off + chunk)
                x_chunk = _read_chunk_rows(reader, off, e - off, None)
                for k in keys:
                    pred_buf[k][off - te_a : e - te_a] = boosters[k].inplace_predict(x_chunk).astype(
                        np.float32
                    )
                del x_chunk
            del boosters
            gc.collect()
            for k in keys:
                v, arm, s = k
                seed_dir = out_root / "raw_preds" / v / arm / fn
                seed_dir.mkdir(parents=True, exist_ok=True)
                np.save(seed_dir / f"s{s}.npy", pred_buf[k])
            del pred_buf
            gc.collect()
            print(
                f"[train] {fn:8s} predicted {len(keys)} models in {time.perf_counter()-t_p:.1f}s "
                f"rss={_rss_mb():.0f}MB",
                flush=True,
            )

        # Ensemble diagnostics over available seeds.
        for arm in TRAIN_ARMS:
            if arm not in rows_by_arm:
                continue
            for v in variants:
                seed_dir = out_root / "raw_preds" / v / arm / fn
                if not all((seed_dir / f"s{s}.npy").exists() for s in seeds):
                    continue
                t_v = time.perf_counter()
                ens = np.mean(
                    [np.load(seed_dir / f"s{s}.npy").astype(np.float64) for s in seeds], axis=0
                )
                fold_meta[f"{v}__{arm}"] = {
                    "rows": rows_by_arm[arm],
                    "n_seeds": len(seeds),
                    "fit_sec": round(fit_secs.get((v, arm), float("nan")), 2),
                    "ic_y10": round(_mean_ic(ens, y10_te, d_te), 5),
                    "ic_y5": round(_mean_ic(ens, y5_te, d_te), 5),
                    "ic_y20": round(_mean_ic(ens, y20_te, d_te), 5),
                }
                print(
                    f"[train] {fn:8s} {arm:11s} {v:5s} seeds={len(seeds)} "
                    f"IC10={fold_meta[f'{v}__{arm}']['ic_y10']:+.4f} "
                    f"IC5={fold_meta[f'{v}__{arm}']['ic_y5']:+.4f} "
                    f"IC20={fold_meta[f'{v}__{arm}']['ic_y20']:+.4f}",
                    flush=True,
                )
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                del ens
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"[train] {fn:8s} fold done in {time.perf_counter()-t_f:.1f}s "
            f"rss={_rss_mb():.0f}MB",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Helpers: candidate score composition
# ---------------------------------------------------------------------------
def _build_candidate_scores(
    out_root: Path,
    robust_root: Path,
    fn: str,
    d_te: np.ndarray,
    w_exp: float,
    seeds: tuple[int, ...],
    candidates: tuple[str, ...],
    need_base: bool = False,
    h10_seeds: tuple[int, ...] | None = None,
) -> dict[str, np.ndarray]:
    h10_seeds = h10_seeds or seeds
    need_joint = any(c == JOINT_CANDIDATE for c in candidates)
    need_h5 = any(c in FUSION_SPECS and FUSION_SPECS[c].get("h5", 0.0) != 0.0 for c in candidates)
    need_h20 = any(c in FUSION_SPECS and FUSION_SPECS[c].get("h20", 0.0) != 0.0 for c in candidates)
    need_h10 = (
        need_base
        or any(c == "base" or (c in FUSION_SPECS and FUSION_SPECS[c].get("h10", 0.0) != 0.0) for c in candidates)
    )
    h_scores: dict[str, np.ndarray] = {}
    if need_h10:
        pe = _load_ens(out_root, robust_root, "h10", "exp_fix100", fn, h10_seeds)
        ph = _load_ens(out_root, robust_root, "h10", "hy_fix60", fn, h10_seeds)
        h_scores["h10"] = _rank_score(pe, ph, d_te, w_exp)
    if need_h5:
        pe = _load_ens(out_root, robust_root, "h5", "exp_fix100", fn, seeds)
        ph = _load_ens(out_root, robust_root, "h5", "hy_fix60", fn, seeds)
        h_scores["h5"] = _rank_score(pe, ph, d_te, w_exp)
    if need_h20:
        pe = _load_ens(out_root, robust_root, "h20", "exp_fix100", fn, seeds)
        ph = _load_ens(out_root, robust_root, "h20", "hy_fix60", fn, seeds)
        h_scores["h20"] = _rank_score(pe, ph, d_te, w_exp)
    if need_joint:
        pe = _load_ens(out_root, robust_root, "joint", "exp_fix100", fn, seeds)
        ph = _load_ens(out_root, robust_root, "joint", "hy_fix60", fn, seeds)
        h_scores["joint"] = _rank_score(pe, ph, d_te, w_exp)

    out: dict[str, np.ndarray] = {}
    for c in candidates:
        if c == "base":
            out[c] = (h_scores["h10"] * 0.05).astype(np.float64)
        elif c == JOINT_CANDIDATE:
            out[c] = (h_scores["joint"] * 0.05).astype(np.float64)
        elif c in FUSION_SPECS:
            spec = FUSION_SPECS[c]
            acc = np.zeros(len(d_te), dtype=np.float64)
            for h, wt in spec.items():
                if wt != 0.0:
                    acc += float(wt) * h_scores[h]
            out[c] = (_daily_centered_rank(acc, d_te).astype(np.float64) * 0.05)
        else:
            raise ValueError(f"unknown candidate {c!r}")
    return out


def _daily_top_turnover(
    score: np.ndarray, dates: np.ndarray, codes: np.ndarray, top_k: int = 100
) -> tuple[float, float]:
    """Return (mean top-k daily replace rate, mean rank autocorr proxy).

    The rank autocorr proxy is the mean top-k overlap between consecutive days
    (1 - replace rate); returned separately for clarity.
    """
    order = np.argsort(dates, kind="stable")
    ds = dates[order]
    sc = score[order]
    cs = codes[order]
    cuts = np.flatnonzero(ds[1:] != ds[:-1]) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [len(ds)]))
    prev: set[str] | None = None
    replaces: list[float] = []
    for s, e in zip(starts, ends, strict=True):
        if e - s < top_k:
            continue
        k = top_k
        idx = np.argpartition(-sc[s:e], k - 1)[:k]
        cur = set(cs[s:e][idx].astype(str).tolist())
        if prev is not None:
            inter = len(prev & cur)
            replaces.append(1.0 - inter / float(k))
        prev = cur
    if not replaces:
        return float("nan"), float("nan")
    rate = float(np.mean(replaces))
    return rate, 1.0 - rate


# ---------------------------------------------------------------------------
# Stage: screen
# ---------------------------------------------------------------------------
def run_screen(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    panel_dir = Path(args.panel_dir)
    out_root = Path(args.out_root)
    robust_root = Path(args.robust_root)
    folds = list(args.folds) if args.folds else list(ALL_FOLDS)
    seeds = _parse_seeds(args.seeds)
    h10_seeds = _parse_seeds(args.h10_seeds) if getattr(args, "h10_seeds", None) else seeds
    candidates = _parse_list(args.candidates, SCREEN_CANDIDATES)
    w_exp = float(args.w_exp)

    dates_all = np.load(panel_dir / "dates.npy")
    codes_all = np.load(panel_dir / "codes.npy")
    y5_all = np.load(panel_dir / "y5.npy", mmap_mode="r")
    y10_all = np.load(panel_dir / "y10.npy", mmap_mode="r")
    y20_all = np.load(panel_dir / "y20.npy", mmap_mode="r")

    rows: list[dict[str, Any]] = []
    for fn in folds:
        f_exp = _get_fold(fn, "expanding")
        te_a = int(np.searchsorted(dates_all, np.datetime64(f_exp.test_start, "D"), side="left"))
        te_b = int(np.searchsorted(dates_all, np.datetime64(f_exp.test_end, "D"), side="right"))
        d = dates_all[te_a:te_b]
        c = codes_all[te_a:te_b]
        y5 = np.asarray(y5_all[te_a:te_b], dtype=np.float64)
        y10 = np.asarray(y10_all[te_a:te_b], dtype=np.float64)
        y20 = np.asarray(y20_all[te_a:te_b], dtype=np.float64)
        scores = _build_candidate_scores(
            out_root, robust_root, fn, d, w_exp, seeds, (*candidates, "base"), need_base=True,
            h10_seeds=h10_seeds,
        )
        base_score = scores["base"]
        base_ic10 = _mean_ic(base_score, y10, d)
        base_turn, base_keep = _daily_top_turnover(base_score, d, c)
        base_top = None

        for name, sc in scores.items():
            if name == "base":
                continue
            row: dict[str, Any] = {
                "fold": fn,
                "candidate": name,
                "n_rows": int(len(sc)),
                "ic_y10": _mean_ic(sc, y10, d),
                "ic_y5": _mean_ic(sc, y5, d),
                "ic_y20": _mean_ic(sc, y20, d),
                "base_ic_y10": base_ic10,
                "corr_base": float(np.corrcoef(sc, base_score)[0, 1]),
                "base_turnover_proxy": base_turn,
                "base_keep_proxy": base_keep,
            }
            turn, keep = _daily_top_turnover(sc, d, c)
            row["turnover_proxy"] = turn
            row["keep_proxy"] = keep
            row["turnover_delta_pct"] = (turn / base_turn - 1.0) * 100.0 if base_turn > 0 else float("nan")
            # Same-day top-100 overlap with baseline.
            if base_top is None:
                order = np.argsort(d, kind="stable")
                ds = d[order]
                bs = base_score[order]
                cc = c[order]
                cuts = np.flatnonzero(ds[1:] != ds[:-1]) + 1
                starts = np.concatenate(([0], cuts))
                ends = np.concatenate((cuts, [len(ds)]))
                base_top = []
                for s, e in zip(starts, ends, strict=True):
                    k = min(100, e - s)
                    idx = np.argpartition(-bs[s:e], k - 1)[:k]
                    base_top.append(set(cc[s:e][idx].astype(str).tolist()))
            order = np.argsort(d, kind="stable")
            ds = d[order]
            ssc = sc[order]
            cc = c[order]
            cuts = np.flatnonzero(ds[1:] != ds[:-1]) + 1
            starts = np.concatenate(([0], cuts))
            ends = np.concatenate((cuts, [len(ds)]))
            overlaps = []
            for bi, (s, e) in enumerate(zip(starts, ends, strict=True)):
                k = min(100, e - s)
                idx = np.argpartition(-ssc[s:e], k - 1)[:k]
                cur = set(cc[s:e][idx].astype(str).tolist())
                overlaps.append(len(cur & base_top[bi]) / float(k))
            row["top100_overlap_base"] = float(np.mean(overlaps))
            rows.append(row)
        print(
            f"[screen] {fn:8s} baseIC10={base_ic10:+.4f} baseTurn={base_turn:.3f} | "
            + " ".join(
                f"{name}:IC={next(r for r in rows if r['fold']==fn and r['candidate']==name)['ic_y10']:+.4f}"
                f"/corr={next(r for r in rows if r['fold']==fn and r['candidate']==name)['corr_base']:.3f}"
                f"/turn={next(r for r in rows if r['fold']==fn and r['candidate']==name)['turnover_proxy']:.3f}"
                for name in candidates
            ),
            flush=True,
        )

    df = pd.DataFrame(rows)
    agg: dict[str, Any] = {}
    for name, g in df.groupby("candidate", sort=False):
        agg[name] = {
            "mean_ic_y10": float(g["ic_y10"].mean()),
            "mean_ic_y5": float(g["ic_y5"].mean()),
            "mean_ic_y20": float(g["ic_y20"].mean()),
            "mean_corr_base": float(g["corr_base"].mean()),
            "max_corr_base": float(g["corr_base"].max()),
            "mean_turnover_proxy": float(g["turnover_proxy"].mean()),
            "mean_turnover_delta_pct": float(g["turnover_delta_pct"].mean()),
            "mean_top100_overlap_base": float(g["top100_overlap_base"].mean()),
            "folds": int(len(g)),
        }
    baseline = {
        "mean_ic_y10": float(df.groupby("fold")["base_ic_y10"].first().mean()),
        "mean_turnover_proxy": float(df.groupby("fold")["base_turnover_proxy"].first().mean()),
        "folds": int(df["fold"].nunique()),
    }
    payload = {
        "folds": folds,
        "seeds": list(seeds),
        "w_exp": w_exp,
        "baseline": baseline,
        "h10_seeds": list(h10_seeds),
        "aggregate": agg,
        "by_fold": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_json = out_root / f"screen_{args.tag}.json" if args.tag else out_root / "screen.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[screen] baseline IC10={baseline['mean_ic_y10']:+.4f} turn={baseline['mean_turnover_proxy']:.3f}")
    for name, a in agg.items():
        print(
            f"  {name:12s} IC10={a['mean_ic_y10']:+.4f} IC5={a['mean_ic_y5']:+.4f} "
            f"IC20={a['mean_ic_y20']:+.4f} corr={a['mean_corr_base']:.3f} "
            f"turn={a['mean_turnover_proxy']:.3f} ({a['mean_turnover_delta_pct']:+.1f}%) "
            f"ovl100={a['mean_top100_overlap_base']:.3f}"
        )
    print(f"[screen] saved {out_json} ({payload['elapsed_sec']}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage: backtest
# ---------------------------------------------------------------------------
def _load_exposure_maps(dual_dir: Path, fn: str) -> dict[str, dict[str, Any]]:
    sig = json.loads((dual_dir / "dual_radar_signals.json").read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for ramp, _, _, _ in RAMPS:
        raw = sig["exposures"][fn][ramp]["exp_min"]
        out[ramp] = {_date.fromisoformat(d): float(v) for d, v in raw.items()}
    return out


def _bt_fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    from scripts.research import walkforward_eval as wfe
    from scripts.research.eval_cash_policy_b4060 import _run_arm_on_fold
    from scripts.research.neighborhood_validation import load_index, slice_window

    (
        fn,
        out_root_s,
        robust_root_s,
        dual_dir_s,
        panel_dir_s,
        raw_dir,
        status_db,
        index_dir,
        dummy_pq,
        candidates,
        seeds,
        h10_seeds,
    ) = args
    out_root = Path(out_root_s)
    robust_root = Path(robust_root_s)
    panel_dir = Path(panel_dir_s)
    ckpt_dir = out_root / "bt_folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{fn}.json"
    results: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        results = json.loads(ckpt_path.read_text(encoding="utf-8"))
    expected = [
        f"{c}__{ramp}__{gtag}"
        for c in candidates
        for ramp, _, _, _ in RAMPS
        for gtag, _, _ in ALL_GRIDS
    ]
    if all(k in results for k in expected):
        return fn, results

    t0 = time.perf_counter()
    fold = _get_fold(fn, "expanding")
    te_a = int(np.searchsorted(np.load(panel_dir / "dates.npy", mmap_mode="r"), np.datetime64(fold.test_start, "D"), side="left"))
    te_b = int(np.searchsorted(np.load(panel_dir / "dates.npy", mmap_mode="r"), np.datetime64(fold.test_end, "D"), side="right"))
    dates_all = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes_all = np.load(panel_dir / "codes.npy", mmap_mode="r")
    d_te = np.asarray(dates_all[te_a:te_b])
    c_te = np.asarray(codes_all[te_a:te_b])
    y10_all = np.load(panel_dir / "y10.npy", mmap_mode="r")
    y_te = np.asarray(y10_all[te_a:te_b], dtype=np.float64)

    # Build execution context from the unmodified baseline w50 cache, exactly as
    # in eval_dual_radar_fusion._fold_worker.
    p_exp10 = _load_ens(out_root, robust_root, "h10", "exp_fix100", fn, h10_seeds)
    p_hy10 = _load_ens(out_root, robust_root, "h10", "hy_fix60", fn, h10_seeds)
    sc_b50 = _blend_rank_score(p_exp10, p_hy10, d_te, 0.50)
    c_b50, days = slice_window(
        {"exp_ret": sc_b50, "true_ret": y_te, "dates": d_te.astype("datetime64[us]"), "codes": c_te},
        fold.test_start,
        fold.test_end,
    )
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        c_b50,
        fold_name=fn,
        index_dates=idx_d,
        raw_market_dir=raw_dir,
        status_db=status_db,
        st_policy="roster",
        corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return liq_map.get(day, frozenset())

    exposures = _load_exposure_maps(Path(dual_dir_s), fn)

    # Compute candidate scores per (candidate, w_exp) grid weight.
    scores_by_w: dict[float, dict[str, np.ndarray]] = {}
    for gtag, w_exp, _thr in ALL_GRIDS:
        if w_exp not in scores_by_w:
            scores_by_w[w_exp] = _build_candidate_scores(
                out_root, robust_root, fn, d_te, w_exp, seeds, candidates, need_base=True,
                h10_seeds=h10_seeds,
            )

    for gtag, w_exp, thr in ALL_GRIDS:
        for c in candidates:
            if all(f"{c}__{ramp}__{gtag}" in results for ramp, _, _, _ in RAMPS):
                continue
            sc_full = scores_by_w[w_exp][c]
            cache, _ = slice_window(
                {
                    "exp_ret": sc_full,
                    "true_ret": y_te,
                    "dates": d_te.astype("datetime64[us]"),
                    "codes": c_te,
                },
                fold.test_start,
                fold.test_end,
            )
            for ramp, _, _, _ in RAMPS:
                key = f"{c}__{ramp}__{gtag}"
                r = _run_arm_on_fold(
                    cache=cache,
                    context=ctx,
                    dummy_pq=dummy_pq,
                    raw_market_dir=raw_dir,
                    b_dec=b_dec,
                    b_act=b_act,
                    n_days=len(days),
                    liq_lookup=_liq_fn,
                    arm_spec={
                        "name": key,
                        "threshold": thr,
                        "action_mode": "max_exposure",
                        "exposure_lookup": exposures[ramp],
                    },
                )
                results[key] = {
                    "total_return": float(r["total_return"]),
                    "annual": float(r["annual"]),
                    "bench_cum": float(b_dec["cumulative"]),
                    "excess": float(r["excess"]),
                    "sharpe": float(r["sharpe"]),
                    "mdd": float(r["mdd"]),
                    "stale": int(r["stale"]),
                    "turnover": float(r.get("turnover", float("nan"))),
                    "avg_exposure": float(r.get("avg_exposure", 1.0)),
                    "price_basis": str(r["price_basis"]),
                    "pass": bool(r["pass"]),
                }
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    tmp.replace(ckpt_path)
    print(f"[backtest] {fn:8s} done ({len(expected)} evals, {time.perf_counter()-t0:.1f}s)", flush=True)
    return fn, results


def run_backtest(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_root = Path(args.out_root)
    candidates = _parse_list(args.candidates, SCREEN_CANDIDATES)
    seeds = _parse_seeds(args.seeds)
    h10_seeds = _parse_seeds(args.h10_seeds) if getattr(args, "h10_seeds", None) else seeds
    folds = list(args.folds) if args.folds else list(ALL_FOLDS)
    tasks = [
        (
            fn,
            str(out_root),
            args.robust_root,
            args.dual_dir,
            args.panel_dir,
            args.raw_market_dir,
            args.status_db,
            args.index_dir,
            args.new_parquet,
            candidates,
            seeds,
            h10_seeds,
        )
        for fn in folds
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    if args.workers <= 1:
        for t in tasks:
            fn, res = _bt_fold_worker(t)
            by_fold[fn] = res
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_bt_fold_worker, t) for t in tasks]
            for fut in as_completed(futs):
                fn, res = fut.result()
                by_fold[fn] = res
                print(f"[backtest] fold task finished: {fn}", flush=True)
    print(f"[backtest] stage elapsed {time.perf_counter()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage: plateau (#8 wide exit-threshold stability)
# ---------------------------------------------------------------------------
def _plateau_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    from scripts.research import walkforward_eval as wfe
    from scripts.research.eval_cash_policy_b4060 import _run_arm_on_fold
    from scripts.research.neighborhood_validation import load_index, slice_window

    (fn, out_root_s, robust_root_s, panel_dir_s, raw_dir, status_db, index_dir, dummy_pq, candidates, seeds, h10_seeds) = args
    out_root = Path(out_root_s)
    robust_root = Path(robust_root_s)
    panel_dir = Path(panel_dir_s)
    ckpt_dir = out_root / "plateau_folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{fn}.json"
    results: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        results = json.loads(ckpt_path.read_text(encoding="utf-8"))
    expected = [f"{c}__w50_t{t}" for c in candidates for t in WIDE_THRS]
    if all(k in results for k in expected):
        return fn, results
    t0 = time.perf_counter()
    fold = _get_fold(fn, "expanding")
    dates_all = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes_all = np.load(panel_dir / "codes.npy", mmap_mode="r")
    te_a = int(np.searchsorted(dates_all, np.datetime64(fold.test_start, "D"), side="left"))
    te_b = int(np.searchsorted(dates_all, np.datetime64(fold.test_end, "D"), side="right"))
    d_te = np.asarray(dates_all[te_a:te_b])
    c_te = np.asarray(codes_all[te_a:te_b])
    y_te = np.asarray(np.load(panel_dir / "y10.npy", mmap_mode="r")[te_a:te_b], dtype=np.float64)
    p_exp10 = _load_ens(out_root, robust_root, "h10", "exp_fix100", fn, h10_seeds)
    p_hy10 = _load_ens(out_root, robust_root, "h10", "hy_fix60", fn, h10_seeds)
    sc_b50 = _blend_rank_score(p_exp10, p_hy10, d_te, 0.50)
    c_b50, days = slice_window(
        {"exp_ret": sc_b50, "true_ret": y_te, "dates": d_te.astype("datetime64[us]"), "codes": c_te},
        fold.test_start,
        fold.test_end,
    )
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        c_b50,
        fold_name=fn,
        index_dates=idx_d,
        raw_market_dir=raw_dir,
        status_db=status_db,
        st_policy="roster",
        corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return liq_map.get(day, frozenset())

    scores = _build_candidate_scores(
        out_root, robust_root, fn, d_te, 0.50, seeds, candidates, need_base=True, h10_seeds=h10_seeds
    )
    for c in candidates:
        cache, _ = slice_window(
            {"exp_ret": scores[c], "true_ret": y_te, "dates": d_te.astype("datetime64[us]"), "codes": c_te},
            fold.test_start,
            fold.test_end,
        )
        for thr in WIDE_THRS:
            key = f"{c}__w50_t{thr}"
            if key in results:
                continue
            r = _run_arm_on_fold(
                cache=cache,
                context=ctx,
                dummy_pq=dummy_pq,
                raw_market_dir=raw_dir,
                b_dec=b_dec,
                b_act=b_act,
                n_days=len(days),
                liq_lookup=_liq_fn,
                arm_spec={"name": key, "threshold": thr, "action_mode": "baseline"},
            )
            results[key] = {
                "total_return": float(r["total_return"]),
                "annual": float(r["annual"]),
                "bench_cum": float(b_dec["cumulative"]),
                "excess": float(r["excess"]),
                "sharpe": float(r["sharpe"]),
                "mdd": float(r["mdd"]),
                "stale": int(r["stale"]),
                "turnover": float(r.get("turnover", float("nan"))),
                "avg_exposure": float(r.get("avg_exposure", 1.0)),
                "price_basis": str(r["price_basis"]),
                "pass": bool(r["pass"]),
            }
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    tmp.replace(ckpt_path)
    print(f"[plateau] {fn:8s} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    return fn, results


def run_plateau(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_root = Path(args.out_root)
    candidates = _parse_list(args.candidates, ())
    seeds = _parse_seeds(args.seeds)
    h10_seeds = _parse_seeds(args.h10_seeds) if getattr(args, "h10_seeds", None) else seeds
    folds = list(args.folds) if args.folds else list(FOLD_NAMES_V2)
    tasks = [
        (
            fn,
            str(out_root),
            args.robust_root,
            args.panel_dir,
            args.raw_market_dir,
            args.status_db,
            args.index_dir,
            args.new_parquet,
            candidates,
            seeds,
            h10_seeds,
        )
        for fn in folds
    ]
    if args.workers <= 1:
        for t in tasks:
            _plateau_worker(t)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_plateau_worker, t) for t in tasks]
            for fut in as_completed(futs):
                fn, _res = fut.result()
                print(f"[plateau] fold task finished: {fn}", flush=True)
    print(f"[plateau] stage elapsed {time.perf_counter()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage: summary
# ---------------------------------------------------------------------------
def _wide_c8(by_fold: dict[str, dict[str, Any]], cand: str) -> dict[str, Any]:
    mat = []
    for fn in FOLD_NAMES_V2:
        row = [float(by_fold[fn][f"{cand}__w50_t{thr}"]["excess"]) for thr in WIDE_THRS]
        mat.append(row)
    arr = np.asarray(mat, dtype=np.float64)
    rhos: list[float] = []
    undef = 0
    for i in range(arr.shape[0]):
        mean_other = np.mean(np.delete(arr, i, axis=0), axis=0)
        rho = _spearman_avg(arr[i], mean_other)
        if rho is None:
            undef += 1
        else:
            rhos.append(rho)
    return {
        "thrs": list(WIDE_THRS),
        "c8_undef_folds": undef,
        "c8_defined_mean_rho": round(float(np.mean(rhos)), 4) if rhos else None,
        "c9_max_inner_range_pp": round(float(np.max(np.ptp(arr[:, 1:6], axis=1))) * 100, 2),
    }


def _load_fold_dict(out_root: Path, subdir: str, folds: list[str]) -> dict[str, dict[str, Any]]:
    out = {}
    for fn in folds:
        p = out_root / subdir / f"{fn}.json"
        if p.exists():
            out[fn] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _metrics_for_signal(by_fold: dict[str, dict[str, Any]], sig: str, folds: list[str]) -> dict[str, Any]:
    grids_out: dict[str, Any] = {}
    f10 = list(FOLD_NAMES_V2)
    for gtag, _, _ in ALL_GRIDS:
        missing = [fn for fn in folds if f"{sig}__{gtag}" not in by_fold.get(fn, {})]
        if missing:
            raise KeyError(f"missing {sig}__{gtag} on folds {missing[:5]}")
        rows = {fn: by_fold[fn][f"{sig}__{gtag}"] for fn in folds}
        pass10 = int(sum(bool(rows[fn]["pass"]) for fn in f10))
        ann_med = float(np.median([rows[fn]["annual"] for fn in f10]))
        sh_med = float(np.median([rows[fn]["sharpe"] for fn in f10]))
        mdd_med = float(np.median([rows[fn]["mdd"] for fn in f10]))
        exp_mean = float(np.mean([rows[fn]["avg_exposure"] for fn in f10]))
        turns = [rows[fn]["turnover"] for fn in f10 if np.isfinite(rows[fn]["turnover"])]
        turn_mean = float(np.mean(turns)) if turns else float("nan")
        worst_all = float(min(rows[fn]["total_return"] for fn in folds))
        grids_out[gtag] = {
            "pass10": pass10,
            "pass_map": "".join("P" if rows[fn]["pass"] else "." for fn in f10),
            "ann_med": ann_med,
            "sharpe_med": sh_med,
            "mdd_med": mdd_med,
            "exposure_mean": exp_mean,
            "turnover_mean": turn_mean,
            "worst": worst_all,
            "worst_fold": min(folds, key=lambda f: rows[f]["total_return"]),
            "F7_mdd": float(rows["F7"]["mdd"]),
            "F12_mdd": float(rows["F12"]["mdd"]),
            "F7_ret": float(rows["F7"]["total_return"]),
            "F11_ret": float(rows["F11"]["total_return"]),
            "F12_ret": float(rows["F12"]["total_return"]),
            "F13_POST": float(rows["F13_POST"]["total_return"]),
            "OOD_1M": float(rows["OOD_1M"]["total_return"]),
            "stale": int(sum(rows[fn]["stale"] for fn in folds)),
        }
    keys = ("pass10", "ann_med", "sharpe_med", "mdd_med", "exposure_mean", "turnover_mean", "F7_ret", "F11_ret", "F12_ret", "F13_POST", "OOD_1M")
    avg = {k: float(np.mean([grids_out[g][k] for g in grids_out])) for k in keys}
    avg["F7_mdd_max"] = float(max(grids_out[g]["F7_mdd"] for g in grids_out))
    avg["F12_mdd_max"] = float(max(grids_out[g]["F12_mdd"] for g in grids_out))
    avg["F7_mdd_w40_t1000"] = grids_out["w40_t1000"]["F7_mdd"]
    avg["F12_mdd_w40_t1000"] = grids_out["w40_t1000"]["F12_mdd"]
    avg["worst_all_grids"] = float(min(grids_out[g]["worst"] for g in grids_out))
    avg["stale"] = int(sum(grids_out[g]["stale"] for g in grids_out))
    return {"grids": grids_out, "avg4": avg}


def run_summary(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root)
    dual_dir = Path(args.dual_dir)
    robust_root = Path(args.robust_root)
    candidates = _parse_list(args.candidates, SCREEN_CANDIDATES)
    folds = list(ALL_FOLDS)
    dual_by_fold = _load_fold_dict(dual_dir, "folds", folds)
    our_by_fold = _load_fold_dict(out_root, "bt_folds", folds)
    plateau_by_fold = _load_fold_dict(out_root, "plateau_folds", list(FOLD_NAMES_V2))

    payload: dict[str, Any] = {"baseline": {}, "candidates": {}}
    for ramp, _, _, _ in RAMPS:
        payload["baseline"][ramp] = _metrics_for_signal(dual_by_fold, f"exp_min__{ramp}", folds)
    baseline_plateau = json.loads((robust_root / "robust_summary.json").read_text(encoding="utf-8"))
    payload["baseline"]["c8_wide"] = baseline_plateau.get("multiscale_stability", {}).get("f100_f60", {}).get("wide")

    for c in candidates:
        payload["candidates"][c] = {}
        for ramp, _, _, _ in RAMPS:
            sig_ramp = f"{c}__{ramp}"
            try:
                payload["candidates"][c][ramp] = _metrics_for_signal(our_by_fold, sig_ramp, folds)
            except KeyError as exc:
                payload["candidates"][c][ramp] = {"error": str(exc)}
        if plateau_by_fold and all(
            all(f"{c}__w50_t{t}" in plateau_by_fold.get(fn, {}) for t in WIDE_THRS)
            for fn in FOLD_NAMES_V2
        ):
            payload["candidates"][c]["c8_wide"] = _wide_c8(plateau_by_fold, c)
        else:
            payload["candidates"][c]["c8_wide"] = None
    out_json = out_root / "summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[summary] saved {out_json}")
    for ramp, _, _, _ in RAMPS:
        b = payload["baseline"][ramp]["avg4"]
        print(
            f"BASE  {ramp:12s} pass={b['pass10']:.2f} ann={b['ann_med']*100:+.1f}% "
            f"sh={b['sharpe_med']:+.2f} exp={b['exposure_mean']*100:.1f}% "
            f"worst={b['worst_all_grids']*100:+.2f}% F7mdd={b['F7_mdd_w40_t1000']*100:.1f}% "
            f"F12mdd={b['F12_mdd_w40_t1000']*100:.1f}% F13={b['F13_POST']*100:+.1f}% "
            f"OOD={b['OOD_1M']*100:+.1f}% turn={b['turnover_mean']:.2f}"
        )
        for c in candidates:
            d = payload["candidates"][c].get(ramp, {})
            if "avg4" not in d:
                print(f"  {c:12s} {ramp:12s} missing")
                continue
            a = d["avg4"]
            print(
                f"  {c:12s} {ramp:12s} pass={a['pass10']:.2f} ann={a['ann_med']*100:+.1f}% "
                f"sh={a['sharpe_med']:+.2f} exp={a['exposure_mean']*100:.1f}% "
                f"worst={a['worst_all_grids']*100:+.2f}% F7mdd={a['F7_mdd_w40_t1000']*100:.1f}% "
                f"F12mdd={a['F12_mdd_w40_t1000']*100:.1f}% F13={a['F13_POST']*100:+.1f}% "
                f"OOD={a['OOD_1M']*100:+.1f}% turn={a['turnover_mean']:.2f}"
            )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-horizon H5/H10/H20 stock selection research")
    p.add_argument("--stage", choices=("train", "screen", "backtest", "plateau", "summary"), required=True)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--robust-root", default=DEFAULT_ROBUST_ROOT)
    p.add_argument("--dual-dir", default=DEFAULT_DUAL_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--folds", nargs="+", default=None)
    p.add_argument("--seeds", default=None, help="comma-separated seed subset for new/horizon models")
    p.add_argument("--h10-seeds", default=None, help="comma-separated seed subset for existing H10 baseline preds")
    p.add_argument("--variants", default=None, help="comma-separated train variants")
    p.add_argument("--candidates", default=None, help="comma-separated candidate list")
    p.add_argument("--w-exp", type=float, default=0.40)
    p.add_argument("--tag", default="")
    p.add_argument("--chunk", type=int, default=150_000)
    p.add_argument("--require-free-gb", type=float, default=0.0)
    p.add_argument("--max-stocks-per-day", type=int, default=0,
                   help="deterministic per-date training-row cap (0=off)")
    p.add_argument("--sample-seed", type=int, default=20261228)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args(argv)
    if args.stage == "train":
        run_train(args)
    elif args.stage == "screen":
        run_screen(args)
    elif args.stage == "backtest":
        run_backtest(args)
    elif args.stage == "plateau":
        run_plateau(args)
    elif args.stage == "summary":
        run_summary(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
