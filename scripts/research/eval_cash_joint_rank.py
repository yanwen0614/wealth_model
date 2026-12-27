"""Joint [CASH]-as-a-candidate ranking experiments across 14 windows.

Integrates cash (repo annualized 1.1% => ``r_cash_10d = (1+0.011)**(10/242)-1``
≈ ``+0.0452%``) directly into cross-sectional ranking training rather than as
an exogenous post-hoc exposure gate, and evaluates exact **per-slot truncation**:
if day ``t`` ranks ``#1 A, #2 B, #3 C, #4 [CASH], #5 D, ...``, then ``#1..#3``
are still bought/held at ``fixed_nav`` unit size (``nav / 10`` each -> 30%
invested, 70% cash) while ``#5..`` are blocked from buying.

Three faithful joint architectures (all strictly ``guard=11``, ``<= val_end``):
  - Method A : Joint Pointwise XGBoost (``exp_fix100`` + ``hy_fix60``), comparing
               ``A1_cash_only`` (217 cols) vs ``A2_shared`` (205 cols, 12 mkt
               shared) and ``w_cash in {1, 100, 500}``, with tree-dump audit of
               ``is_cash`` / ``P_style_idx`` splits.
  - Method B : Joint Pairwise / Listwise LTR on GPU XGBoost (``rank:pairwise``,
               ``rank:ndcg``, and custom exact all-stocks-vs-[CASH] pairwise
               logistic + centered-rank MSE objective ``custom_pw``) with
               ``tau in {r_cash_10d, r_cash_10d + 0.0025}``.
  - Method C : End-to-end PyTorch permutation-equivariant Cross-Sectional
               Self-Attention with a learnable ``[CASH]`` token conditioned on
               ``P_style_idx`` (46 cols), trained with ``KL-ListNet + lam *
               BCE(stock - cash, y10 > r_cash_10d)`` for ``lam in {0.0, 0.2,
               0.5, 1.0}``.

All research outputs live under ``logs/cash_joint_rank_20261227/``. Does NOT
modify ``config/defaults.py``, ``train.py``, or ``backtest/cnn_adapter/``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from backtest_core.contracts import OrderIntent, Side
from backtest_core.contracts.protocols import AccountView, MarketView
from backtest_core.contracts.validation import ensure_calendar_date, ensure_tz_aware
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from backtest.cnn_adapter.runner import StrategyBuildRequest, StrategyBuildResult
from backtest.cnn_adapter.target_strategy import CnnTargetOrderStrategy
from data.labels import rank_ic
from scripts.research import walkforward_eval as wfe
from scripts.research.eval_cash_policy_tier2e import FEATURE_SETS
from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_b4060_pit import (
    DEFAULT_INDEX_DIR,
    DEFAULT_NEW_PARQUET,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    _get_fold,
)
from scripts.research.walkforward_b4060_robust import (
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _daily_centered_rank,
    _load_seed_preds,
    _mean_ic,
    _safe_bounds,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_PANEL_DIR = "D:/code/cnn_full_20260905/cnn/tmp/new_data_20261226/panel_cache"
DEFAULT_TIER2E_PANEL = "D:/code/cnn_full_20260905/cnn/logs/research_cache_20261226/tier2e_panel.parquet"
DEFAULT_BASE_ROOT = "D:/code/cnn_full_20260905/cnn/logs/b4060_robust_20261226"
DEFAULT_OUT_ROOT = "logs/cash_joint_rank_20261227"

PROBE_FOLDS: list[str] = ["F1", "F3", "F7", "F10", "F13_POST", "OOD_1M"]
P_STYLE_COLS: list[str] = list(FEATURE_SETS["P_style_idx"])

GUARD_DAYS = 11
R_CASH_ANN = 0.011
R_CASH_10D = (1.0 + R_CASH_ANN) ** (10.0 / 242.0) - 1.0
R_HURDLE_10D = R_CASH_10D + 0.0025
SEEDS_3: tuple[int, ...] = (42, 123, 2024)
SEEDS_5: tuple[int, ...] = (42, 123, 2024, 7, 99)


# ---------------------------------------------------------------------------
# Strategy: Exact per-slot [CASH] truncation
# ---------------------------------------------------------------------------
class CashJointTargetStrategy(CnnTargetOrderStrategy):
    """Per-slot ``[CASH]`` truncation overlay on ``CnnTargetOrderStrategy``.

    Modes:
      - ``cash_buy_cut``      : Block buying stocks with ``score <= cash_score``;
                                existing holdings sell only if ``rank > 1000``.
      - ``cash_buy_sell_cut`` : Same buy cut AND sell existing holdings with
                                ``score <= cash_score`` and
                                ``stock_rank >= cash_rank_all + sell_cash_buf_rank``.
    Always uses ``fixed_nav`` unit sizing (``nav / 10`` capped by
    ``available_cash / slots``) so empty slots stay in cash rather than being
    redistributed to fewer stocks.
    """

    def __init__(
        self,
        *args: Any,
        cash_score_lookup: Mapping[_date, float],
        cut_mode: str = "cash_buy_cut",
        sell_cash_buf_rank: int = 200,
        **kwargs: Any,
    ) -> None:
        if cut_mode not in ("cash_buy_cut", "cash_buy_sell_cut"):
            raise ValueError(f"Unsupported cut_mode: {cut_mode!r}")
        if sell_cash_buf_rank < 0:
            raise ValueError(f"sell_cash_buf_rank must be >= 0, got {sell_cash_buf_rank!r}")
        kwargs["buy_budget_denominator"] = "fixed_nav"
        super().__init__(*args, **kwargs)
        self._cash_score_lookup = cash_score_lookup
        self._cut_mode = cut_mode
        self._sell_cash_buf_rank = int(sell_cash_buf_rank)
        self._blocked_by_cash_buy = 0
        self._sold_by_cash_cut = 0

    def _cash_score_for(self, trading_date: _date) -> float:
        if trading_date not in self._cash_score_lookup:
            raise KeyError(f"Missing cash_score for {trading_date!r}")
        val = float(self._cash_score_lookup[trading_date])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite cash_score for {trading_date!r}: {val!r}")
        return val

    def _sell_orders_cash(
        self,
        account: AccountView,
        rank_map: dict[str, int],
        exp_map: dict[str, float],
        cash_score: float,
        cash_rank_all: int,
    ) -> list[OrderIntent]:
        orders = super()._sell_orders(account, rank_map, exp_map)
        if self._cut_mode != "cash_buy_sell_cut":
            return orders
        sell_codes = {o.instrument_id for o in orders}
        rank_limit = cash_rank_all + self._sell_cash_buf_rank
        for code in sorted(account.positions):
            if code in sell_codes:
                continue
            held = int(account.positions[code].shares)
            if held <= 0:
                continue
            rk = rank_map.get(code, 0)
            if rk <= 0:
                continue
            sc = exp_map.get(code)
            if sc is not None and sc <= cash_score and rk >= rank_limit:
                sell_codes.add(code)
                self._sold_by_cash_cut += 1
        out: list[OrderIntent] = []
        existing = {o.instrument_id: o for o in orders}
        for code in sorted(sell_codes):
            if code in existing:
                out.append(existing[code])
            else:
                out.append(OrderIntent(instrument_id=code, side=Side.SELL, shares=int(account.positions[code].shares)))
        return out

    def orders_for(
        self,
        *,
        trading_date: _date,
        signal_time: Any,
        account: AccountView,
        market: MarketView,
    ) -> tuple[OrderIntent, ...]:
        del market
        ensure_calendar_date(trading_date, "trading_date")
        ensure_tz_aware(signal_time, "signal_time")
        if signal_time.date() != trading_date:
            raise ValueError(f"signal_time {signal_time!r} != trading_date {trading_date!r}")
        available_set = getattr(self._adapter, "_available_dates_set", None)
        if available_set is None:
            available_set = set(self._adapter.available_dates)
        if trading_date not in available_set:
            raise ValueError(f"trading_date {trading_date!r} not in prediction cache")

        cash_score = self._cash_score_for(trading_date)
        rank_universe = self._resolve_opt(self._rank_universe_lookup, trading_date)
        buy_eligible = self._resolve_opt(self._buy_eligible_lookup, trading_date)
        ranked_pairs, order_list, rank_map, exp_map = self._adapter._ranked_cross_section(trading_date)
        if rank_universe is not None:
            filtered = tuple(item for item in ranked_pairs if item[0] in rank_universe)
            order_list = tuple(code for code, _ in filtered)
            rank_map = {code: pos + 1 for pos, code in enumerate(order_list)}
            exp_map = dict(filtered)

        # 1-indexed position of [CASH] among all stocks: ties go to [CASH] (strict >).
        n_above = 0
        for code in order_list:
            if exp_map[code] > cash_score:
                n_above += 1
            else:
                break
        cash_rank_all = n_above + 1

        raw_buy_band = order_list[: self._target_size]
        buy_band = [code for code in raw_buy_band if exp_map[code] > cash_score]
        self._blocked_by_cash_buy += len(raw_buy_band) - len(buy_band)

        sells = self._sell_orders_cash(account, rank_map, exp_map, cash_score, cash_rank_all)
        buys, skip_sb, skip_me, skip_u = self._buy_orders(account, buy_band, exp_map, buy_eligible)
        self._sell_order_count += len(sells)
        self._buy_order_count += len(buys)
        self._skipped_strong_buy_count += skip_sb
        self._skipped_min_edge_count += skip_me
        self._skipped_universe_count += skip_u
        return (*sells, *buys)

    @staticmethod
    def _resolve_opt(lookup: object, trading_date: _date) -> frozenset[str] | None:
        if lookup is None:
            return None
        if isinstance(lookup, Mapping):
            raw = lookup.get(trading_date)
        elif callable(lookup):
            raw = lookup(trading_date)
        else:
            raise TypeError(f"Unsupported lookup type: {type(lookup).__name__}")
        if raw is None:
            return frozenset()
        return frozenset(str(c) for c in raw)


# ---------------------------------------------------------------------------
# Panel & context utilities
# ---------------------------------------------------------------------------
class PanelContext:
    """Memory-efficient read-only accessor for the 11M x 170 stock panel + 46 P_style_idx."""

    def __init__(self, panel_dir: Path, tier2e_path: Path) -> None:
        self.panel_dir = panel_dir
        self.meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
        self.f71_cols: list[str] = list(self.meta["f71_cols"])
        self.extra_cols: list[str] = list(self.meta["extra_cols"])
        self.pit_cols: list[str] = list(self.meta["pit_cols"])
        self.c1 = len(self.f71_cols)
        self.c2 = self.c1 + len(self.extra_cols)
        self.n_stock_cols = self.c2 + len(self.pit_cols)

        self.dates = np.load(panel_dir / "dates.npy")
        self.codes = np.load(panel_dir / "codes.npy")
        self.y10 = np.load(panel_dir / "y10.npy").astype(np.float32)
        self.ok_y = np.isfinite(self.y10)
        self.x_f71 = np.load(panel_dir / "X_f71.npy", mmap_mode="r")
        self.x_extra = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
        self.x_pitfin = np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")

        # Precompute full-panel daily centered rank once (fast ~3s).
        self.y_rank = np.full(len(self.y10), np.nan, dtype=np.float32)
        self.y_rank[self.ok_y] = _daily_centered_rank(self.y10[self.ok_y], self.dates[self.ok_y])

        # Load tier2e P_style_idx aligned to unique panel dates.
        t2e = pd.read_parquet(tier2e_path, columns=["date", *P_STYLE_COLS])
        self.uniq_dates = np.unique(self.dates)
        self.uniq_date_strs = [str(d) for d in self.uniq_dates]
        t2e_idx = t2e.set_index("date").reindex(self.uniq_date_strs)
        self.pstyle_by_day = t2e_idx[P_STYLE_COLS].to_numpy(dtype=np.float32)
        self.date_to_day_idx = {d: i for i, d in enumerate(self.uniq_dates)}
        self.day_idx_all = np.searchsorted(self.uniq_dates, self.dates).astype(np.int32)

        # Map the 12 mkt_* columns that overlap with f71/extra so A2 avoids duplicate columns.
        self.mkt_stock_pos: list[int] = []
        self.mkt_pstyle_pos: list[int] = []
        self.extra_pstyle_pos: list[int] = []
        self.extra_pstyle_names: list[str] = []
        for j, col in enumerate(P_STYLE_COLS):
            if col in self.f71_cols:
                self.mkt_stock_pos.append(self.f71_cols.index(col))
                self.mkt_pstyle_pos.append(j)
            elif col in self.extra_cols:
                self.mkt_stock_pos.append(self.c1 + self.extra_cols.index(col))
                self.mkt_pstyle_pos.append(j)
            else:
                self.extra_pstyle_pos.append(j)
                self.extra_pstyle_names.append(col)

        self.mkt_stock_pos_arr = np.asarray(self.mkt_stock_pos, dtype=np.int64)
        self.mkt_pstyle_pos_arr = np.asarray(self.mkt_pstyle_pos, dtype=np.int64)
        self.extra_pstyle_pos_arr = np.asarray(self.extra_pstyle_pos, dtype=np.int64)

        # Exact day-level valid bounds and cash target labels for both thresholds.
        self.day_start = np.searchsorted(self.dates, self.uniq_dates, side="left")
        self.day_end = np.searchsorted(self.dates, self.uniq_dates, side="right")
        self.cash_y_rank = np.full(len(self.uniq_dates), np.nan, dtype=np.float32)
        self.cash_y_rank_hurdle = np.full(len(self.uniq_dates), np.nan, dtype=np.float32)
        self.cash_rank_real = np.full(len(self.uniq_dates), np.nan, dtype=np.float32)
        for i, (a, b) in enumerate(zip(self.day_start, self.day_end, strict=True)):
            ys = self.y10[a:b]
            ok = self.ok_y[a:b]
            n_ok = int(np.count_nonzero(ok))
            if n_ok < 20:
                continue
            yv = ys[ok]
            lt_c = int(np.count_nonzero(yv < R_CASH_10D))
            eq_c = int(np.count_nonzero(yv == R_CASH_10D))
            self.cash_y_rank[i] = float((lt_c + 0.5 * (eq_c + 1)) / (n_ok + 1) - 0.5)
            self.cash_rank_real[i] = float((lt_c + eq_c) / n_ok)
            lt_h = int(np.count_nonzero(yv < R_HURDLE_10D))
            eq_h = int(np.count_nonzero(yv == R_HURDLE_10D))
            self.cash_y_rank_hurdle[i] = float((lt_h + 0.5 * (eq_h + 1)) / (n_ok + 1) - 0.5)

    def feat_names(self, encoding: str) -> list[str]:
        stock_names = [*self.f71_cols, *self.extra_cols, *self.pit_cols]
        if encoding == "cash_only":
            return [*stock_names, "is_cash", *P_STYLE_COLS]
        if encoding == "shared":
            return [*stock_names, "is_cash", *self.extra_pstyle_names]
        raise ValueError(f"Unknown encoding: {encoding!r}")

    def load_stock_block(self, a: int, b: int, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is not None:
            n = int(np.count_nonzero(mask))
            out = np.empty((n, self.n_stock_cols), dtype=np.float32)
            out[:, : self.c1] = self.x_f71[a:b][mask]
            out[:, self.c1 : self.c2] = self.x_extra[a:b][mask]
            out[:, self.c2 :] = self.x_pitfin[a:b][mask]
            return out
        out = np.empty((b - a, self.n_stock_cols), dtype=np.float32)
        out[:, : self.c1] = self.x_f71[a:b]
        out[:, self.c1 : self.c2] = self.x_extra[a:b]
        out[:, self.c2 :] = self.x_pitfin[a:b]
        return out

    def build_cash_rows(self, day_indices: np.ndarray, encoding: str) -> np.ndarray:
        m = len(day_indices)
        pstyle = self.pstyle_by_day[day_indices]
        if encoding == "cash_only":
            out = np.full((m, self.n_stock_cols + 1 + len(P_STYLE_COLS)), np.nan, dtype=np.float32)
            out[:, self.n_stock_cols] = 1.0
            out[:, self.n_stock_cols + 1 :] = pstyle
            return out
        if encoding == "shared":
            out = np.full((m, self.n_stock_cols + 1 + len(self.extra_pstyle_pos)), np.nan, dtype=np.float32)
            out[:, self.mkt_stock_pos_arr] = pstyle[:, self.mkt_pstyle_pos_arr]
            out[:, self.n_stock_cols] = 1.0
            out[:, self.n_stock_cols + 1 :] = pstyle[:, self.extra_pstyle_pos_arr]
            return out
        raise ValueError(f"Unknown encoding: {encoding!r}")

    def augment_stock_block(self, x_stock: np.ndarray, day_idx_slice: np.ndarray, encoding: str) -> np.ndarray:
        n = x_stock.shape[0]
        if encoding == "cash_only":
            out = np.full((n, self.n_stock_cols + 1 + len(P_STYLE_COLS)), np.nan, dtype=np.float32)
            out[:, : self.n_stock_cols] = x_stock
            out[:, self.n_stock_cols] = 0.0
            return out
        if encoding == "shared":
            out = np.empty((n, self.n_stock_cols + 1 + len(self.extra_pstyle_pos)), dtype=np.float32)
            out[:, : self.n_stock_cols] = x_stock
            out[:, self.n_stock_cols] = 0.0
            out[:, self.n_stock_cols + 1 :] = self.pstyle_by_day[day_idx_slice][:, self.extra_pstyle_pos_arr]
            return out
        raise ValueError(f"Unknown encoding: {encoding!r}")

    def range_day_indices(self, a: int, b: int, *, require_cash_label: bool = True) -> np.ndarray:
        if b <= a:
            return np.zeros(0, dtype=np.int32)
        d0 = int(self.day_idx_all[a])
        d1 = int(self.day_idx_all[b - 1]) + 1
        days = np.arange(d0, d1, dtype=np.int32)
        if require_cash_label:
            days = days[np.isfinite(self.cash_y_rank[days])]
        return days


class _ChunkedPointwiseIter(xgb.DataIter):
    """Stream stock chunks + weighted [CASH] rows into GPU QuantileDMatrix with low host RAM."""

    def __init__(
        self,
        pc: PanelContext,
        a: int,
        b: int,
        encoding: str,
        w_cash: float,
        chunk_rows: int = 400_000,
    ) -> None:
        super().__init__(cache_prefix=None)
        self.pc = pc
        self.a = int(a)
        self.b = int(b)
        self.encoding = encoding
        self.w_cash = float(w_cash)
        self.chunk_rows = int(chunk_rows)
        self.day_indices = pc.range_day_indices(a, b, require_cash_label=True)
        self._pos = a
        self._cash_done = False
        self.n_stock_rows = 0
        self.n_cash_rows = len(self.day_indices)

    def reset(self) -> None:
        self._pos = self.a
        self._cash_done = False
        self.n_stock_rows = 0

    def next(self, input_data: Any) -> bool:
        while self._pos < self.b:
            e = min(self.b, self._pos + self.chunk_rows)
            mask = self.pc.ok_y[self._pos : e]
            if np.any(mask):
                x_s = self.pc.load_stock_block(self._pos, e, mask)
                d_s = self.pc.day_idx_all[self._pos : e][mask]
                x_aug = self.pc.augment_stock_block(x_s, d_s, self.encoding)
                y_s = self.pc.y_rank[self._pos : e][mask]
                w_s = np.ones(len(y_s), dtype=np.float32)
                self.n_stock_rows += len(y_s)
                self._pos = e
                input_data(data=x_aug, label=y_s, weight=w_s)
                return True
            self._pos = e
        if not self._cash_done and len(self.day_indices) > 0:
            self._cash_done = True
            x_c = self.pc.build_cash_rows(self.day_indices, self.encoding)
            y_c = self.pc.cash_y_rank[self.day_indices]
            w_c = np.full(len(y_c), self.w_cash, dtype=np.float32)
            input_data(data=x_c, label=y_c, weight=w_c)
            return True
        return False


def _audit_tree_splits(bst: xgb.Booster, feat_names: list[str], n_stock_cols: int) -> dict[str, Any]:
    """Count exact tree splits on is_cash, P_style_idx, and stock features."""
    pat = re.compile(r"\[(f\d+|<[^>]+>)[<>=]")
    root_pat = re.compile(r"^0:\[([^\s<\]]+)")
    dumps = bst.get_dump()
    is_cash_name = f"f{n_stock_cols}"
    c_is_cash = 0
    c_is_cash_root = 0
    c_style = 0
    c_style_root = 0
    c_stock = 0
    c_mkt_in_stock = 0
    mkt_set = set(P_STYLE_COLS)
    for tree in dumps:
        rm = root_pat.search(tree)
        if rm:
            rf = rm.group(1)
            if rf == is_cash_name:
                c_is_cash_root += 1
            elif rf.startswith("f"):
                idx = int(rf[1:])
                if idx > n_stock_cols or (idx < n_stock_cols and feat_names[idx] in mkt_set):
                    c_style_root += 1
        for line in tree.splitlines():
            m = pat.search(line)
            if not m:
                continue
            tok = m.group(1)
            if not tok.startswith("f"):
                continue
            idx = int(tok[1:])
            if idx == n_stock_cols:
                c_is_cash += 1
            elif idx > n_stock_cols:
                c_style += 1
            elif idx < n_stock_cols:
                if feat_names[idx] in mkt_set:
                    c_mkt_in_stock += 1
                else:
                    c_stock += 1
    tot = c_is_cash + c_style + c_mkt_in_stock + c_stock
    return {
        "n_trees": len(dumps),
        "total_splits": tot,
        "is_cash_splits": c_is_cash,
        "is_cash_root_trees": c_is_cash_root,
        "pstyle_extra_splits": c_style,
        "mkt12_stock_splits": c_mkt_in_stock,
        "pstyle_root_trees": c_style_root,
        "stock_splits": c_stock,
        "is_cash_share": round(c_is_cash / max(1, tot), 5),
        "pstyle_total_share": round((c_style + c_mkt_in_stock) / max(1, tot), 5),
    }


def _save_joint_preds(
    out_dir: Path,
    arm: str,
    fn: str,
    stock_preds: np.ndarray,
    cash_dates: np.ndarray,
    cash_scores: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> None:
    d = out_dir / "preds" / arm
    d.mkdir(parents=True, exist_ok=True)
    np.savez(
        d / f"{fn}.npz",
        stock_pred=stock_preds.astype(np.float32),
        cash_dates=cash_dates.astype("datetime64[us]"),
        cash_score=cash_scores.astype(np.float32),
    )
    if meta is not None:
        (d / f"{fn}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Method A: Joint Pointwise XGBoost
# ---------------------------------------------------------------------------
def run_method_a(
    pc: PanelContext,
    out_root: Path,
    folds: list[str],
    encodings: list[str],
    weights: list[float],
    seeds: tuple[int, ...],
) -> None:
    """Train Method A reusing one ``QuantileDMatrix`` per ``(enc, fold, proto)`` via ``set_weight``."""
    t_all = time.perf_counter()

    def _w_tag(w: float) -> str:
        return f"w{int(w)}" if float(w).is_integer() else f"w{w}"

    for enc in encodings:
        feat_names = pc.feat_names(enc)
        for fn in folds:
            need_w = [w for w in weights if not (out_root / "preds" / f"A_{enc}_{_w_tag(w)}" / f"{fn}.npz").exists()]
            if not need_w:
                print(f"[A_{enc}] {fn}: all weights cached, skip", flush=True)
                continue
            t_fold = time.perf_counter()
            f_exp = _get_fold(fn, "expanding")
            f_hy = _get_fold(fn, "half_year")
            te_a = int(np.searchsorted(pc.dates, np.datetime64(f_exp.test_start, "D"), side="left"))
            te_b = int(np.searchsorted(pc.dates, np.datetime64(f_exp.test_end, "D"), side="right"))
            te_days = pc.range_day_indices(te_a, te_b, require_cash_label=False)
            x_te_s = pc.augment_stock_block(pc.load_stock_block(te_a, te_b), pc.day_idx_all[te_a:te_b], enc)
            x_te_c = pc.build_cash_rows(te_days, enc)
            dte_s = xgb.DMatrix(x_te_s)
            dte_c = xgb.DMatrix(x_te_c)
            del x_te_s, x_te_c

            acc_s_w = {w: np.zeros(te_b - te_a, dtype=np.float64) for w in need_w}
            acc_c_w = {w: np.zeros(len(te_days), dtype=np.float64) for w in need_w}
            audits_w: dict[float, dict[str, Any]] = {w: {} for w in need_w}
            ic_parts_w: dict[float, dict[str, float]] = {w: {} for w in need_w}

            for sub_name, fold_obj, lr, n_rd, colsample in (
                ("exp_fix100", f_exp, 0.04, 100, 0.75),
                ("hy_fix60", f_hy, 0.03, 60, 0.60),
            ):
                tr_a, tr_b = _safe_bounds(pc.dates, fold_obj.train_start, fold_obj.train_end, GUARD_DAYS)
                it = _ChunkedPointwiseIter(pc, tr_a, tr_b, enc, need_w[0])
                dtr = xgb.QuantileDMatrix(it, max_bin=128)
                n_cash = it.n_cash_rows
                n_stock = int(dtr.num_row()) - n_cash
                assert n_stock > 0, (dtr.num_row(), n_cash)
                w_buf = np.ones(n_stock + n_cash, dtype=np.float32)

                for w_cash in need_w:
                    w_buf[n_stock:] = float(w_cash)
                    dtr.set_weight(w_buf)
                    ps_sub = np.zeros(te_b - te_a, dtype=np.float64)
                    pc_sub = np.zeros(len(te_days), dtype=np.float64)
                    for idx, s in enumerate(seeds):
                        params = {
                            "objective": "reg:squarederror",
                            "eval_metric": "rmse",
                            "tree_method": "hist",
                            "device": "cuda",
                            "max_bin": 128,
                            "learning_rate": lr,
                            "max_depth": 5 if idx % 2 == 0 else 6,
                            "subsample": 0.8,
                            "colsample_bytree": colsample,
                            "reg_lambda": 30.0,
                            "min_child_weight": 150.0,
                            "seed": s,
                        }
                        bst = xgb.train(params, dtr, num_boost_round=n_rd, verbose_eval=False)
                        ps_sub += bst.predict(dte_s).astype(np.float64)
                        pc_sub += bst.predict(dte_c).astype(np.float64)
                        if idx == 0:
                            audits_w[w_cash][sub_name] = _audit_tree_splits(bst, feat_names, pc.n_stock_cols)
                        del bst
                    ps_sub /= len(seeds)
                    pc_sub /= len(seeds)
                    ic_parts_w[w_cash][sub_name] = round(_mean_ic(ps_sub, pc.y10[te_a:te_b], pc.dates[te_a:te_b]), 5)
                    acc_s_w[w_cash] += 0.5 * ps_sub
                    acc_c_w[w_cash] += 0.5 * pc_sub
                del dtr, w_buf
                gc.collect()
            del dte_s, dte_c
            gc.collect()

            elapsed = round(time.perf_counter() - t_fold, 2)
            for w_cash in need_w:
                arm = f"A_{enc}_{_w_tag(w_cash)}"
                ic_b = _mean_ic(acc_s_w[w_cash], pc.y10[te_a:te_b], pc.dates[te_a:te_b])
                ac = acc_c_w[w_cash]
                meta = {
                    "arm": arm,
                    "fold": fn,
                    "encoding": enc,
                    "w_cash": w_cash,
                    "seeds": list(seeds),
                    "ic_blend": round(ic_b, 5),
                    "ic_parts": ic_parts_w[w_cash],
                    "cash_pred_mean": round(float(np.mean(ac)), 5),
                    "cash_pred_std": round(float(np.std(ac)), 5),
                    "cash_pred_min": round(float(np.min(ac)), 5),
                    "cash_pred_max": round(float(np.max(ac)), 5),
                    "cash_pred_unique": int(len(np.unique(np.round(ac, 6)))),
                    "tree_audit": audits_w[w_cash],
                    "fold_shared_elapsed_sec": elapsed,
                }
                _save_joint_preds(out_root, arm, fn, acc_s_w[w_cash], pc.uniq_dates[te_days], ac, meta)
                a_exp = audits_w[w_cash]["exp_fix100"]
                print(
                    f"[{arm:18s}] {fn:9s} ({elapsed:5.1f}s) IC={ic_b:.5f} "
                    f"cash_std={meta['cash_pred_std']:.4f} "
                    f"is_cash_sp={a_exp['is_cash_splits']}(r={a_exp['is_cash_root_trees']}) "
                    f"pstyle_sp={a_exp['pstyle_extra_splits']}+{a_exp['mkt12_stock_splits']}",
                    flush=True,
                )
    print(f"[Method A] done in {(time.perf_counter()-t_all)/60:.1f}m", flush=True)


# ---------------------------------------------------------------------------
# Method B: Joint Pairwise / Listwise LTR (GPU XGBoost)
# ---------------------------------------------------------------------------
def _make_anchored_rel(y10: np.ndarray, tau: float) -> np.ndarray:
    """7-level integer relevance strictly anchored at [CASH] = 3."""
    rel = np.empty(len(y10), dtype=np.float32)
    rel[y10 <= -0.10] = 0.0
    rel[(y10 > -0.10) & (y10 <= -0.03)] = 1.0
    rel[(y10 > -0.03) & (y10 <= tau)] = 2.0
    rel[(y10 > tau) & (y10 <= 0.05)] = 4.0
    rel[(y10 > 0.05) & (y10 <= 0.12)] = 5.0
    rel[y10 > 0.12] = 6.0
    return rel


def _build_ltr_arrays(
    pc: PanelContext,
    a: int,
    b: int,
    encoding: str,
    tau: float,
    *,
    mode: str,
    max_stocks_per_day: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build contiguous date-grouped arrays with 1 [CASH] row appended per valid day.

    Returns ``(X, y, qid, is_cash_mask, cash_day_map)`` where ``cash_day_map[i]``
    gives the row index of that day's ``[CASH]`` row (for custom pairwise obj).
    """
    day_indices = pc.range_day_indices(a, b, require_cash_label=True)
    rng = np.random.default_rng(seed)
    chunks_x: list[np.ndarray] = []
    chunks_y: list[np.ndarray] = []
    chunks_q: list[np.ndarray] = []
    chunks_ic: list[np.ndarray] = []
    chunks_cidx: list[np.ndarray] = []
    offset = 0
    for q_idx, d_i in enumerate(day_indices):
        da = int(max(a, pc.day_start[d_i]))
        db = int(min(b, pc.day_end[d_i]))
        ok_pos = np.flatnonzero(pc.ok_y[da:db]) + da
        if len(ok_pos) < 20:
            continue
        if max_stocks_per_day is not None and len(ok_pos) > max_stocks_per_day:
            ok_pos = np.sort(rng.choice(ok_pos, size=max_stocks_per_day, replace=False))
        # Contiguous or fancy load: use slices when no subsampling for speed.
        if max_stocks_per_day is None and len(ok_pos) == (db - da):
            xs = pc.load_stock_block(da, db)
            ys = pc.y10[da:db]
        elif max_stocks_per_day is None:
            m = pc.ok_y[da:db]
            xs = pc.load_stock_block(da, db, m)
            ys = pc.y10[da:db][m]
        else:
            rel_idx = ok_pos - da
            xs = np.empty((len(rel_idx), pc.n_stock_cols), dtype=np.float32)
            xs[:, : pc.c1] = pc.x_f71[da:db][rel_idx]
            xs[:, pc.c1 : pc.c2] = pc.x_extra[da:db][rel_idx]
            xs[:, pc.c2 :] = pc.x_pitfin[da:db][rel_idx]
            ys = pc.y10[ok_pos]
        d_arr = np.full(len(ys), d_i, dtype=np.int32)
        xs_aug = pc.augment_stock_block(xs, d_arr, encoding)
        xc = pc.build_cash_rows(np.array([d_i], dtype=np.int32), encoding)
        x_day = np.vstack([xs_aug, xc])
        n_s = len(ys)
        if mode == "custom_pw":
            chunks_y.append(np.concatenate([ys, np.array([tau], dtype=np.float32)]))
        else:
            y_s = _make_anchored_rel(ys, tau)
            y_day = np.empty(n_s + 1, dtype=np.float32)
            y_day[:n_s] = y_s
            y_day[n_s] = 3.0
            chunks_y.append(y_day)
        chunks_x.append(x_day)
        chunks_q.append(np.full(n_s + 1, q_idx, dtype=np.uint32))
        ic_day = np.zeros(n_s + 1, dtype=bool)
        ic_day[n_s] = True
        chunks_ic.append(ic_day)
        chunks_cidx.append(np.full(n_s + 1, offset + n_s, dtype=np.int32))
        offset += n_s + 1
    return (
        np.vstack(chunks_x),
        np.concatenate(chunks_y),
        np.concatenate(chunks_q),
        np.concatenate(chunks_ic),
        np.concatenate(chunks_cidx),
    )


def run_method_b(
    pc: PanelContext,
    out_root: Path,
    folds: list[str],
    variants: list[str],
    seeds: tuple[int, ...],
    *,
    encoding: str = "shared",
    max_exp_stocks: int = 1000,
) -> None:
    """Run Method B variants using ``shared`` (205 cols) or ``cash_only`` (217 cols).

    Subsampling ``max_exp_stocks`` (default 1000) stocks/day on expanding folds
    keeps host RAM low and avoids slow out-of-core ``DataIter`` quantization
    while retaining all ~2,500 trading dates intact.
    """
    t_all = time.perf_counter()
    feat_names = pc.feat_names(encoding)
    sfx = "_co" if encoding == "cash_only" else ""
    cfgs = {
        "B1_pw_cash": ("rank:pairwise", R_CASH_10D, "mean", 16),
        "B2_pw_hurdle": ("rank:pairwise", R_HURDLE_10D, "mean", 16),
        "B3_ndcg_cash": ("rank:ndcg", R_CASH_10D, "topk", 100),
        "B4_custom_pw_cash": ("custom_pw", R_CASH_10D, "exact", 0),
        "B5_custom_pw_hurdle": ("custom_pw", R_HURDLE_10D, "exact", 0),
    }

    for var in variants:
        obj_mode, tau, pair_method, n_pairs = cfgs[var]
        arm_name = f"{var}{sfx}"
        for fn in folds:
            out_npz = out_root / "preds" / arm_name / f"{fn}.npz"
            if out_npz.exists():
                print(f"[{arm_name}] {fn}: cached, skip", flush=True)
                continue
            t0 = time.perf_counter()
            f_exp = _get_fold(fn, "expanding")
            f_hy = _get_fold(fn, "half_year")
            te_a = int(np.searchsorted(pc.dates, np.datetime64(f_exp.test_start, "D"), side="left"))
            te_b = int(np.searchsorted(pc.dates, np.datetime64(f_exp.test_end, "D"), side="right"))
            te_days = pc.range_day_indices(te_a, te_b, require_cash_label=False)
            x_te_s = pc.augment_stock_block(pc.load_stock_block(te_a, te_b), pc.day_idx_all[te_a:te_b], encoding)
            x_te_c = pc.build_cash_rows(te_days, encoding)
            dte_s = xgb.DMatrix(x_te_s)
            dte_c = xgb.DMatrix(x_te_c)
            del x_te_s, x_te_c

            acc_s = np.zeros(te_b - te_a, dtype=np.float64)
            acc_c = np.zeros(len(te_days), dtype=np.float64)
            audits: dict[str, Any] = {}
            ic_parts: dict[str, float] = {}

            for sub_name, fold_obj, lr, n_rd, colsample, cap in (
                ("exp_fix100", f_exp, 0.04, 100, 0.75, max_exp_stocks),
                ("hy_fix60", f_hy, 0.03, 60, 0.60, None),
            ):
                tr_a, tr_b = _safe_bounds(pc.dates, fold_obj.train_start, fold_obj.train_end, GUARD_DAYS)
                x_tr, y_raw, qid, is_cash, c_idx = _build_ltr_arrays(
                    pc, tr_a, tr_b, encoding, tau,
                    mode="custom_pw" if obj_mode == "custom_pw" else "ltr",
                    max_stocks_per_day=cap,
                    seed=42,
                )
                if obj_mode == "custom_pw":
                    # Precompute centered-rank target per day + binary z = (y10 > tau).
                    stock_m = ~is_cash
                    y_rank_s = np.zeros(len(y_raw), dtype=np.float32)
                    y_rank_s[stock_m] = _daily_centered_rank(y_raw[stock_m], qid[stock_m])
                    z_beat = (y_raw > tau).astype(np.float32)
                    cash_rows_idx = np.flatnonzero(is_cash)
                    dtr = xgb.QuantileDMatrix(x_tr, label=y_rank_s, max_bin=128)
                    del x_tr
                    beta = 4.0
                    alpha_pair = 0.05
                    scale_g = alpha_pair * beta
                    scale_h = alpha_pair * (beta ** 2)

                    def _custom_obj(
                        preds: np.ndarray,
                        _dtrain: xgb.DMatrix,
                        _sm: np.ndarray = stock_m,
                        _yr: np.ndarray = y_rank_s,
                        _zb: np.ndarray = z_beat,
                        _cidx: np.ndarray = c_idx,
                        _cr: np.ndarray = cash_rows_idx,
                        _sg: float = scale_g,
                        _sh: float = scale_h,
                        _b: float = beta,
                    ) -> tuple[np.ndarray, np.ndarray]:
                        grad = np.zeros(len(preds), dtype=np.float32)
                        hess = np.zeros(len(preds), dtype=np.float32)
                        diff = np.clip(_b * (preds[_sm] - preds[_cidx[_sm]]), -20.0, 20.0)
                        prob = 1.0 / (1.0 + np.exp(-diff))
                        gp = _sg * (prob - _zb[_sm])
                        hp = np.maximum(_sh * prob * (1.0 - prob), 1e-4)
                        grad[_sm] = (preds[_sm] - _yr[_sm]) + gp
                        hess[_sm] = 1.0 + hp
                        # Exact negative sum over each day's stocks onto that day's [CASH] row!
                        np.add.at(grad, _cidx[_sm], -gp)
                        np.add.at(hess, _cidx[_sm], hp)
                        hess[_cr] = np.maximum(hess[_cr], 1.0)
                        return grad, hess
                else:
                    dtr = xgb.QuantileDMatrix(x_tr, label=y_raw, qid=qid, max_bin=128)
                    del x_tr
                    _custom_obj = None  # type: ignore[assignment]

                ps_sub = np.zeros(te_b - te_a, dtype=np.float64)
                pc_sub = np.zeros(len(te_days), dtype=np.float64)
                for idx, s in enumerate(seeds):
                    params: dict[str, Any] = {
                        "tree_method": "hist",
                        "device": "cuda",
                        "max_bin": 128,
                        "learning_rate": lr,
                        "max_depth": 5 if idx % 2 == 0 else 6,
                        "subsample": 0.8,
                        "colsample_bytree": colsample,
                        "reg_lambda": 30.0,
                        "min_child_weight": 150.0,
                        "seed": s,
                    }
                    if obj_mode != "custom_pw":
                        params["objective"] = obj_mode
                        params["lambdarank_pair_method"] = pair_method
                        params["lambdarank_num_pair_per_sample"] = n_pairs
                        if obj_mode == "rank:ndcg":
                            params["ndcg_exp_gain"] = False
                        bst = xgb.train(params, dtr, num_boost_round=n_rd, verbose_eval=False)
                    else:
                        params["base_score"] = 0.0
                        bst = xgb.train(params, dtr, num_boost_round=n_rd, obj=_custom_obj, verbose_eval=False)
                    ps_sub += bst.predict(dte_s).astype(np.float64)
                    pc_sub += bst.predict(dte_c).astype(np.float64)
                    if idx == 0:
                        audits[sub_name] = _audit_tree_splits(bst, feat_names, pc.n_stock_cols)
                    del bst
                ps_sub /= len(seeds)
                pc_sub /= len(seeds)
                ic_parts[sub_name] = round(_mean_ic(ps_sub, pc.y10[te_a:te_b], pc.dates[te_a:te_b]), 5)
                if obj_mode != "custom_pw":
                    # Align LTR sub-model logit scale per day using stock mean/std (preserving cash margin!).
                    d_te_s = pc.day_idx_all[te_a:te_b]
                    for j, di in enumerate(te_days):
                        m = d_te_s == di
                        if np.count_nonzero(m) < 2:
                            continue
                        mu_d = float(np.mean(ps_sub[m]))
                        sd_d = float(np.std(ps_sub[m]))
                        sd_d = sd_d if sd_d > 1e-8 else 1.0
                        ps_sub[m] = (ps_sub[m] - mu_d) / sd_d
                        pc_sub[j] = (pc_sub[j] - mu_d) / sd_d
                acc_s += 0.5 * ps_sub
                acc_c += 0.5 * pc_sub
                del dtr, y_raw, qid, is_cash, c_idx
                gc.collect()
            del dte_s, dte_c
            gc.collect()

            ic_b = _mean_ic(acc_s, pc.y10[te_a:te_b], pc.dates[te_a:te_b])
            meta = {
                "arm": arm_name,
                "fold": fn,
                "encoding": encoding,
                "objective": obj_mode,
                "tau": tau,
                "seeds": list(seeds),
                "ic_blend": round(ic_b, 5),
                "ic_parts": ic_parts,
                "cash_pred_mean": round(float(np.mean(acc_c)), 5),
                "cash_pred_std": round(float(np.std(acc_c)), 5),
                "cash_pred_unique": int(len(np.unique(np.round(acc_c, 6)))),
                "tree_audit": audits,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            _save_joint_preds(out_root, arm_name, fn, acc_s, pc.uniq_dates[te_days], acc_c, meta)
            ae = audits["exp_fix100"]
            print(
                f"[{arm_name:22s}] {fn:9s} ({meta['elapsed_sec']:5.1f}s) IC={ic_b:.5f} "
                f"cash_std={meta['cash_pred_std']:.4f} "
                f"is_cash_sp={ae['is_cash_splits']}(r={ae['is_cash_root_trees']}) "
                f"pstyle_sp={ae['pstyle_extra_splits']}+{ae['mkt12_stock_splits']}",
                flush=True,
            )
    print(f"[Method B] done in {(time.perf_counter()-t_all)/60:.1f}m", flush=True)


# ---------------------------------------------------------------------------
# Method C: End-to-End PyTorch Cross-Sectional Self-Attention ([CASH] token)
# ---------------------------------------------------------------------------
class CrossSectionalCashTransformer(nn.Module):
    """Permutation-equivariant set Transformer over stocks + 1 ``[CASH]`` token."""

    def __init__(self, n_stock: int = 170, n_cash: int = 46, d_model: int = 96, nhead: int = 4, n_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.stock_enc = nn.Sequential(
            nn.Linear(n_stock, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.cash_enc = nn.Sequential(
            nn.Linear(n_cash, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.cash_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cash_token, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d_model)
        self.score_head = nn.Linear(d_model, 1)

    def forward(self, x_stock: torch.Tensor, x_cash: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x_stock: [B, N, Fs], x_cash: [B, Fc]
        h_s = self.stock_enc(x_stock)
        h_c = self.cash_enc(x_cash).unsqueeze(1) + self.cash_token
        seq = torch.cat([h_c, h_s], dim=1)  # [B, 1+N, D]
        out = self.norm_out(self.encoder(seq, src_key_padding_mask=key_padding_mask))
        scores = self.score_head(out).squeeze(-1)  # [B, 1+N]
        return scores[:, 1:], scores[:, 0]


def _fit_norm_stats(x_sample: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit winsorization [q01, q99] + mean/std strictly on training fold sample."""
    q01 = np.nanquantile(x_sample, 0.01, axis=0).astype(np.float32)
    q99 = np.nanquantile(x_sample, 0.99, axis=0).astype(np.float32)
    q01 = np.where(np.isfinite(q01), q01, 0.0)
    q99 = np.where(np.isfinite(q99), q99, 0.0)
    xc = np.clip(x_sample, q01, q99)
    mu = np.nanmean(xc, axis=0).astype(np.float32)
    sd = np.nanstd(xc, axis=0).astype(np.float32)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    return q01, q99, mu, sd


def _apply_norm(x: np.ndarray, q01: np.ndarray, q99: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    fin = np.isfinite(x)
    out = np.clip(np.where(fin, x, mu), q01, q99)
    out = (out - mu) / sd
    out = np.where(fin, np.clip(out, -6.0, 6.0), 0.0)
    return out.astype(np.float32)


def _sym_rank_loss(logits: torch.Tensor, y_rank: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Symmetric cross-sectional rank loss: MSE(pred, y_rank) + 0.25 * (1 - PearsonCorr)."""
    m_f = mask.float()
    cnt = m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    # MSE per day on valid stocks
    mse = (((logits - y_rank) ** 2) * m_f).sum(dim=-1) / cnt.squeeze(-1)
    # Pearson correlation per day (directly optimizes RankIC without lottery-tail bias!)
    lm = (logits * m_f).sum(dim=-1, keepdim=True) / cnt
    ym = (y_rank * m_f).sum(dim=-1, keepdim=True) / cnt
    ld = (logits - lm) * m_f
    yd = (y_rank - ym) * m_f
    num = (ld * yd).sum(dim=-1)
    den = (ld.pow(2).sum(dim=-1).clamp_min(1e-8).sqrt() * yd.pow(2).sum(dim=-1).clamp_min(1e-8).sqrt())
    corr_loss = 1.0 - num / den
    return (mse + 0.25 * corr_loss).mean()


def run_method_c(
    pc: PanelContext,
    out_root: Path,
    folds: list[str],
    lambdas: list[float],
    seeds: tuple[int, ...],
    *,
    d_model: int = 96,
    n_layers: int = 2,
    epochs: int = 20,
    n_sample: int = 512,
    batch_days: int = 16,
    lr: float = 1e-3,
    tau: float = R_CASH_10D,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Method C")
    device = torch.device("cuda")
    t_all = time.perf_counter()

    for fn in folds:
        need = [lam for lam in lambdas if not (out_root / "preds" / f"C_attn_lam{int(round(lam*100)):03d}" / f"{fn}.npz").exists()]
        if not need:
            print(f"[Method C] {fn}: all cached, skip", flush=True)
            continue
        t_f = time.perf_counter()
        f_exp = _get_fold(fn, "expanding")
        tr_a, tr_b = _safe_bounds(pc.dates, f_exp.train_start, f_exp.train_end, GUARD_DAYS)
        va_a, va_b = _safe_bounds(pc.dates, f_exp.val_start, f_exp.val_end, GUARD_DAYS)
        te_a = int(np.searchsorted(pc.dates, np.datetime64(f_exp.test_start, "D"), side="left"))
        te_b = int(np.searchsorted(pc.dates, np.datetime64(f_exp.test_end, "D"), side="right"))

        tr_days = pc.range_day_indices(tr_a, tr_b, require_cash_label=True)
        va_days = pc.range_day_indices(va_a, va_b, require_cash_label=True)
        te_days = pc.range_day_indices(te_a, te_b, require_cash_label=False)

        # Fit normalization strictly on training-fold subsample (~300k stocks).
        rng_np = np.random.default_rng(42)
        samp_idx = np.sort(rng_np.choice(np.arange(tr_a, tr_b), size=min(300_000, tr_b - tr_a), replace=False))
        xs_samp = np.empty((len(samp_idx), pc.n_stock_cols), dtype=np.float32)
        xs_samp[:, : pc.c1] = pc.x_f71[samp_idx]
        xs_samp[:, pc.c1 : pc.c2] = pc.x_extra[samp_idx]
        xs_samp[:, pc.c2 :] = pc.x_pitfin[samp_idx]
        q01_s, q99_s, mu_s, sd_s = _fit_norm_stats(xs_samp)
        del xs_samp
        q01_c, q99_c, mu_c, sd_c = _fit_norm_stats(pc.pstyle_by_day[tr_days])

        # Pre-load & normalize train/val day buffers on CPU (float16 saves 50% RAM!).
        # Max ~10M * 170 * 2B = 3.4 GB; subsample up to 1024 valid stocks/day keeps train buffer <= 0.8 GB!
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
            x_d = np.empty((len(ok), pc.n_stock_cols), dtype=np.float32)
            x_d[:, : pc.c1] = pc.x_f71[da:db][ok]
            x_d[:, pc.c1 : pc.c2] = pc.x_extra[da:db][ok]
            x_d[:, pc.c2 :] = pc.x_pitfin[da:db][ok]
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
            x_d = np.empty((len(ok), pc.n_stock_cols), dtype=np.float32)
            x_d[:, : pc.c1] = pc.x_f71[da:db][ok]
            x_d[:, pc.c1 : pc.c2] = pc.x_extra[da:db][ok]
            x_d[:, pc.c2 :] = pc.x_pitfin[da:db][ok]
            va_xs.append(_apply_norm(x_d, q01_s, q99_s, mu_s, sd_s).astype(np.float16))
            va_yr.append(pc.y_rank[da:db][ok])
            va_y10.append(pc.y10[da:db][ok])
            va_xc.append(_apply_norm(pc.pstyle_by_day[d_i], q01_c, q99_c, mu_c, sd_c))

        te_xs: list[np.ndarray] = []
        te_xc: list[np.ndarray] = []
        te_offsets: list[tuple[int, int]] = []
        for d_i in te_days:
            da, db = int(max(te_a, pc.day_start[d_i])), int(min(te_b, pc.day_end[d_i]))
            x_d = _apply_norm(pc.load_stock_block(da, db), q01_s, q99_s, mu_s, sd_s).astype(np.float16)
            te_xs.append(x_d)
            te_xc.append(_apply_norm(pc.pstyle_by_day[d_i], q01_c, q99_c, mu_c, sd_c))
            te_offsets.append((da - te_a, db - te_a))

        n_tr_days = len(tr_xs)
        print(
            f"[Method C] {fn:9s} data ready ({time.perf_counter()-t_f:.1f}s): "
            f"tr={n_tr_days}d va={len(va_xs)}d te={len(te_xs)}d",
            flush=True,
        )

        for lam in need:
            arm = f"C_attn_lam{int(round(lam*100)):03d}"
            t_a = time.perf_counter()
            acc_s = np.zeros(te_b - te_a, dtype=np.float64)
            acc_c = np.zeros(len(te_days), dtype=np.float64)
            best_eps: list[int] = []
            val_metrics: list[dict[str, float]] = []

            for seed in seeds:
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
                                zb[j] = (tr_y10[di][pick] > tau).astype(np.float32)
                                mb[j] = True
                            else:
                                xb[j, :nd] = xd
                                yrb[j, :nd] = tr_yr[di]
                                zb[j, :nd] = (tr_y10[di] > tau).astype(np.float32)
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
                            if lam > 0.0:
                                diff = 4.0 * (s_sc.float() - c_sc.float().unsqueeze(1))
                                bce = F.binary_cross_entropy_with_logits(diff[tm], tz[tm])
                                loss = loss_rank + lam * 0.25 * bce
                            else:
                                loss = loss_rank
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    # Evaluate on val every 2 epochs (and epoch 1 / last epoch) for speed.
                    if ep == 1 or ep % 2 == 0 or ep == epochs:
                        model.eval()
                        v_ics: list[float] = []
                        v_bces: list[float] = []
                        with torch.no_grad():
                            for xd, yr_d, y10_d, xc_d in zip(va_xs, va_yr, va_y10, va_xc, strict=True):
                                tx = torch.from_numpy(xd.astype(np.float32)).unsqueeze(0).to(device)
                                tc = torch.from_numpy(xc_d).unsqueeze(0).to(device)
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                    s_sc, c_sc = model(tx, tc)
                                sn = s_sc.float().squeeze(0).cpu().numpy()
                                cn = float(c_sc.float().item())
                                v_ics.append(rank_ic(sn, y10_d))
                                if lam > 0.0:
                                    z_d = (y10_d > tau).astype(np.float32)
                                    df_t = torch.from_numpy(4.0 * (sn - cn))
                                    v_bces.append(float(F.binary_cross_entropy_with_logits(df_t, torch.from_numpy(z_d)).item()))
                        v_ic = float(np.nanmean(v_ics))
                        v_bce = float(np.mean(v_bces)) if v_bces else 0.0
                        # Fixed-epoch checkpointing (no noisy val-overfit picking) -> pick best val_ic for lam=0,
                        # balanced val_ic - 0.05*val_bce for lam>0.
                        sel = v_ic if lam == 0.0 else (v_ic - 0.05 * v_bce)
                        if sel > best_score:
                            best_score = sel
                            best_ep = ep
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            best_vm = {"val_ic": round(v_ic, 5), "val_bce": round(v_bce, 5)}

                assert best_state is not None
                model.load_state_dict(best_state)
                model.eval()
                ps_seed = np.zeros(te_b - te_a, dtype=np.float64)
                pc_seed = np.zeros(len(te_days), dtype=np.float64)
                with torch.no_grad():
                    for j, (xd, xc_d, (o0, o1)) in enumerate(zip(te_xs, te_xc, te_offsets, strict=True)):
                        tx = torch.from_numpy(xd.astype(np.float32)).unsqueeze(0).to(device)
                        tc = torch.from_numpy(xc_d).unsqueeze(0).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            s_sc, c_sc = model(tx, tc)
                        ps_seed[o0:o1] = s_sc.float().squeeze(0).cpu().numpy()
                        pc_seed[j] = float(c_sc.float().item())
                acc_s += ps_seed / len(seeds)
                acc_c += pc_seed / len(seeds)
                best_eps.append(best_ep)
                val_metrics.append(best_vm)
                del model, opt, sched, best_state
                torch.cuda.empty_cache()

            ic_te = _mean_ic(acc_s, pc.y10[te_a:te_b], pc.dates[te_a:te_b])
            meta = {
                "arm": arm,
                "fold": fn,
                "lambda_cash": lam,
                "tau": tau,
                "d_model": d_model,
                "n_layers": n_layers,
                "epochs": epochs,
                "best_epochs": best_eps,
                "val_metrics": val_metrics,
                "seeds": list(seeds),
                "ic_test": round(ic_te, 5),
                "cash_pred_mean": round(float(np.mean(acc_c)), 5),
                "cash_pred_std": round(float(np.std(acc_c)), 5),
                "elapsed_sec": round(time.perf_counter() - t_a, 2),
            }
            _save_joint_preds(out_root, arm, fn, acc_s, pc.uniq_dates[te_days], acc_c, meta)
            print(
                f"[{arm}] {fn:9s} ({meta['elapsed_sec']:5.1f}s) IC={ic_te:.5f} "
                f"best_ep={best_eps} cash_std={meta['cash_pred_std']:.4f}",
                flush=True,
            )

        del tr_xs, tr_yr, tr_y10, tr_xc, va_xs, va_yr, va_y10, va_xc, te_xs, te_xc
        gc.collect()
    print(f"[Method C] done in {(time.perf_counter()-t_all)/60:.1f}m", flush=True)


# ---------------------------------------------------------------------------
# Diagnostics & real backtest-core evaluation
# ---------------------------------------------------------------------------
def _compute_fold_diagnostics(
    stock_pred: np.ndarray,
    cash_dates: np.ndarray,
    cash_score: np.ndarray,
    d_te: np.ndarray,
    y_te: np.ndarray,
    b4060_pred: np.ndarray,
    b4060_y: np.ndarray,
    r_cash_real_map: dict[str, float],
) -> dict[str, Any]:
    d_str = d_te.astype("datetime64[D]").astype(str)
    cd_str = cash_dates.astype("datetime64[D]").astype(str)
    cs_map = {s: float(v) for s, v in zip(cd_str, cash_score, strict=True)}
    df = pd.DataFrame({
        "d": d_str,
        "p": stock_pred.astype(np.float64),
        "y": y_te.astype(np.float64),
        "bp": b4060_pred.astype(np.float64),
        "by": b4060_y.astype(np.float64),
    })
    cash_ranks: list[int] = []
    cash_pcts: list[float] = []
    real_pcts: list[float] = []
    b_top10_hi: list[float] = []
    b_top10_mid: list[float] = []
    b_top10_lo: list[float] = []
    m_top10_hi: list[float] = []
    m_top10_lo: list[float] = []
    ics_m: list[float] = []
    ics_b: list[float] = []
    aucs: list[float] = []

    for ds, g in df.groupby("d", sort=True):
        p = g["p"].to_numpy()
        y = g["y"].to_numpy()
        bp = g["bp"].to_numpy()
        by = g["by"].to_numpy()
        cs = cs_map[ds]
        n = len(p)
        rk_cash = int(np.count_nonzero(p > cs)) + 1
        # Higher cash_strength_pct (1 - (rk-1)/n) = more bearish = aligned with realized cash_rank_t!
        pct_cash = 1.0 - (rk_cash - 1) / max(1, n)
        cash_ranks.append(rk_cash)
        cash_pcts.append(pct_cash)
        if ds in r_cash_real_map and math.isfinite(r_cash_real_map[ds]):
            real_pcts.append(r_cash_real_map[ds])
        else:
            real_pcts.append(float("nan"))

        ok = np.isfinite(p) & np.isfinite(y)
        if np.count_nonzero(ok) >= 20:
            ics_m.append(rank_ic(p[ok], y[ok]))
            zt = (y[ok] > R_CASH_10D).astype(np.int32)
            if len(np.unique(zt)) == 2:
                aucs.append(float(roc_auc_score(zt, p[ok] - cs)))
        ok_b = np.isfinite(bp) & np.isfinite(by)
        if np.count_nonzero(ok_b) >= 20:
            ics_b.append(rank_ic(bp[ok_b], by[ok_b]))
        # Top-10 realized 10d return conditional on [CASH] rank bucket
        if np.any(np.isfinite(by)):
            b_ord = np.argsort(-bp)[:10]
            b_r10 = float(np.nanmean(by[b_ord]))
            if math.isfinite(b_r10):
                if rk_cash <= 10:
                    b_top10_hi.append(b_r10)
                elif rk_cash <= 100:
                    b_top10_mid.append(b_r10)
                else:
                    b_top10_lo.append(b_r10)
        if np.any(np.isfinite(y)):
            m_ord = np.argsort(-p)[:10]
            m_r10 = float(np.nanmean(y[m_ord]))
            if math.isfinite(m_r10):
                if rk_cash <= 10:
                    m_top10_hi.append(m_r10)
                elif rk_cash > 100:
                    m_top10_lo.append(m_r10)

    rks = np.asarray(cash_ranks, dtype=np.float64)
    cp_a = np.asarray(cash_pcts, dtype=np.float64)
    rp_a = np.asarray(real_pcts, dtype=np.float64)
    ok_r = np.isfinite(cp_a) & np.isfinite(rp_a)
    rho_cash = float(spearmanr(cp_a[ok_r], rp_a[ok_r])[0]) if ok_r.sum() >= 10 and np.std(cp_a[ok_r]) > 1e-12 else float("nan")
    return {
        "n_days": int(len(rks)),
        "ic_model": float(np.mean(ics_m)) if ics_m else float("nan"),
        "ic_b4060": float(np.mean(ics_b)) if ics_b else float("nan"),
        "mean_beat_cash_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "pct_eq_1": float(np.mean(rks == 1)),
        "pct_2_10": float(np.mean((rks >= 2) & (rks <= 10))),
        "pct_1_10": float(np.mean(rks <= 10)),
        "pct_11_100": float(np.mean((rks >= 11) & (rks <= 100))),
        "pct_101_1000": float(np.mean((rks >= 101) & (rks <= 1000))),
        "pct_gt_1000": float(np.mean(rks > 1000)),
        "pct_gt_100": float(np.mean(rks > 100)),
        "cash_rank_med": float(np.median(rks)),
        "cash_rank_p10": float(np.percentile(rks, 10)),
        "cash_rank_p90": float(np.percentile(rks, 90)),
        "rho_pred_vs_real_cash_rank": rho_cash,
        "b_top10_hi_list": b_top10_hi,
        "b_top10_mid_list": b_top10_mid,
        "b_top10_lo_list": b_top10_lo,
        "m_top10_hi_list": m_top10_hi,
        "m_top10_lo_list": m_top10_lo,
    }


def _extract_bt_metrics(outcome: Any, context: Any, b_dec: dict[str, Any], b_act: dict[str, Any], n_days: int, thr: int, pb: str) -> dict[str, Any]:
    snaps = outcome.result.account_snapshots
    if context is not None:
        s0, s1 = context.calendar[0], context.evaluation_end
        main_snaps = [s for s in snaps if s0 < s.date <= s1]
    else:
        main_snaps = list(snaps)
    exps: list[float] = []
    npos: list[int] = []
    for s in main_snaps:
        nav = float(s.nav)
        mv = sum(
            float(p.market_value) if p.market_value is not None else float(p.shares) * float(p.price or 0.0)
            for p in s.positions.values()
            if int(p.shares) > 0
        )
        exps.append(mv / nav if nav > 0.0 else 0.0)
        npos.append(sum(1 for p in s.positions.values() if int(p.shares) > 0))
    rec = wfe._record(
        dict(outcome.account_evaluation),
        benchmark_declared=b_dec,
        benchmark_actual=b_act,
        periods=n_days - 1,
        semantics=outcome.account_semantics,
        end_state=outcome.end_state,
        target_size=100,
        sell_buffer=thr - 100,
    )
    avg_exp = float(np.mean(exps)) if exps else 0.0
    cash_adj = float(rec["total_return"]) + (1.0 - avg_exp) * R_CASH_ANN * ((n_days - 1) / 242.0)
    return {
        "total_return": float(rec["total_return"]),
        "total_return_cash_adj": cash_adj,
        "annual": float(rec["annual"]),
        "bench_cum": float(b_dec["cumulative"]),
        "excess": float(rec["excess"]),
        "sharpe": float(rec["sharpe"]),
        "mdd": float(rec["max_drawdown"]),
        "turnover": float(rec["turnover"]),
        "stale": int(rec.get("stale_mark_count", 0)),
        "avg_exposure": avg_exp,
        "avg_n_pos": float(np.mean(npos)) if npos else 0.0,
        "price_basis": pb,
        "pass": bool(rec["total_return"] >= 0.0 and rec["excess"] > 0.0),
    }


def _run_one_joint_bt(
    *,
    cache: dict[str, Any],
    context: Any,
    dummy_pq: str,
    raw_dir: str,
    b_dec: dict[str, Any],
    b_act: dict[str, Any],
    n_days: int,
    liq_fn: Any,
    mode: str,
    cash_lookup: dict[_date, float] | None = None,
    sell_buf_rank: int = 200,
    thr: int = 1000,
    buy_denom: str = "actual",
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "target_size": 100,
        "sell_buffer": thr - 100,
        "buy_eligible_lookup": liq_fn,
        "buy_budget_denominator": "fixed_nav" if mode != "no_cash_cut" else buy_denom,
    }
    if mode != "no_cash_cut":
        assert cash_lookup is not None

        def _make_strat(req: StrategyBuildRequest) -> StrategyBuildResult:
            strat = CashJointTargetStrategy(
                req.adapter,
                target_size=req.target_size,
                sell_buffer=req.sell_buffer,
                buy_eligible_lookup=req.buy_eligible_lookup,
                occupancy=req.occupancy,
                cash_score_lookup=cash_lookup,
                cut_mode=mode,
                sell_cash_buf_rank=sell_buf_rank,
            )
            return StrategyBuildResult(
                strategy=strat,
                portfolio_top_n=req.target_size,
                strategy_config_identity={"cash_joint_mode": mode, "sell_cash_buf_rank": sell_buf_rank},
            )

        params["strategy_factory"] = _make_strat

    pb = "raw"
    used_ctx = context
    try:
        o = wfe._run_fold_backtest(
            cache, parquet=dummy_pq, mode="target", context=used_ctx, raw_market_dir=raw_dir, fee_mode="historical", **params
        )
    except ValueError as exc:
        if "valid range" not in str(exc):
            raise
        pb = "adjusted_fallback"
        used_ctx = None
        o = wfe._run_fold_backtest(
            cache, parquet=dummy_pq, mode="target", context=None, raw_market_dir=raw_dir, fee_mode="historical", **params
        )
    return _extract_bt_metrics(o, used_ctx, b_dec, b_act, n_days, thr, pb)


def _bt_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    (fn, out_root_s, base_root_s, panel_dir_s, tier2e_path_s, arms, sell_bufs, raw_dir, status_db, index_dir, dummy_pq) = args
    out_root = Path(out_root_s)
    base_root = Path(base_root_s)
    panel_dir = Path(panel_dir_s)
    fold = _get_fold(fn, "expanding")
    fi = np.load(base_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te = fi["dates"]
    c_te = fi["codes"]
    y_te = fi["true_ret"]

    # Realized cash_rank_t map for oracle correlation diagnostic.
    t2e_cr = pd.read_parquet(tier2e_path_s, columns=["date", "cash_rank_t"])
    r_cash_real_map = {str(d): float(v) for d, v in zip(t2e_cr["date"], t2e_cr["cash_rank_t"], strict=True)}

    b_exp = _load_seed_preds(base_root, "exp_fix100", fn, SEEDS_10)
    b_hy = _load_seed_preds(base_root, "hy_fix60", fn, SEEDS_10)
    b_sc = _blend_rank_score(b_exp, b_hy, d_te, 0.50)

    def _mk_cache(score: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        return slice_window({"exp_ret": score, "true_ret": y_te, "dates": d_te, "codes": c_te}, fold.test_start, fold.test_end)

    sample_cache, days = _mk_cache(b_sc)
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        sample_cache, fold_name=fn, index_dates=idx_d, raw_market_dir=raw_dir,
        status_db=status_db, st_policy="roster", corporate_actions=True, dividend_tax_policy=TAX_POLICY,
    )
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return liq_map.get(day, frozenset())

    bt_res: dict[str, dict[str, Any]] = {}
    diag_res: dict[str, dict[str, Any]] = {}

    # Always include exact B4060_robust full baseline check on this fold.
    bt_res["BASE_b4060_f100_f60_w50_t1000"] = _run_one_joint_bt(
        cache=sample_cache, context=ctx, dummy_pq=dummy_pq, raw_dir=raw_dir,
        b_dec=b_dec, b_act=b_act, n_days=len(days), liq_fn=_liq_fn, mode="no_cash_cut",
    )

    for arm in arms:
        npz_p = out_root / "preds" / arm / f"{fn}.npz"
        if not npz_p.exists():
            continue
        z = np.load(npz_p)
        sp = z["stock_pred"].astype(np.float64)
        cd = z["cash_dates"]
        cs = z["cash_score"].astype(np.float64)
        cash_lookup = {_date.fromisoformat(str(d)): float(v) for d, v in zip(cd.astype("datetime64[D]"), cs, strict=True)}
        cache_a, _ = _mk_cache(sp)

        diag_res[arm] = _compute_fold_diagnostics(sp, cd, cs, d_te, y_te, b_sc, y_te, r_cash_real_map)
        bt_res[f"{arm}__no_cash_cut"] = _run_one_joint_bt(
            cache=cache_a, context=ctx, dummy_pq=dummy_pq, raw_dir=raw_dir,
            b_dec=b_dec, b_act=b_act, n_days=len(days), liq_fn=_liq_fn, mode="no_cash_cut",
        )
        # Skip [CASH] truncation for pure neural control (lambda=0 => cash score untrained).
        if arm == "C_attn_lam000":
            continue
        bt_res[f"{arm}__buy_cut"] = _run_one_joint_bt(
            cache=cache_a, context=ctx, dummy_pq=dummy_pq, raw_dir=raw_dir,
            b_dec=b_dec, b_act=b_act, n_days=len(days), liq_fn=_liq_fn,
            mode="cash_buy_cut", cash_lookup=cash_lookup,
        )
        for sb in sell_bufs:
            bt_res[f"{arm}__buy_sell_b{sb}"] = _run_one_joint_bt(
                cache=cache_a, context=ctx, dummy_pq=dummy_pq, raw_dir=raw_dir,
                b_dec=b_dec, b_act=b_act, n_days=len(days), liq_fn=_liq_fn,
                mode="cash_buy_sell_cut", cash_lookup=cash_lookup, sell_buf_rank=sb,
            )
    return fn, bt_res, diag_res


def _summarize_bt(rows_map: dict[str, dict[str, Any]], fold_subset: list[str]) -> dict[str, Any]:
    rows = [rows_map[f] for f in fold_subset if f in rows_map]
    if not rows:
        return {}
    return {
        "n": len(rows),
        "pass": int(sum(r["pass"] for r in rows)),
        "pos_exc": int(sum(r["excess"] > 0 for r in rows)),
        "med_ann": float(np.median([r["annual"] for r in rows])),
        "med_exc": float(np.median([r["excess"] for r in rows])),
        "med_mdd": float(np.median([r["mdd"] for r in rows])),
        "med_sharpe": float(np.median([r["sharpe"] for r in rows])),
        "avg_exp": float(np.mean([r["avg_exposure"] for r in rows])),
        "avg_n_pos": float(np.mean([r["avg_n_pos"] for r in rows])),
        "avg_turnover": float(np.mean([r["turnover"] for r in rows])),
        "stale": int(sum(r["stale"] for r in rows)),
        "pass_map": "".join("P" if r["pass"] else "." for r in rows),
        "F11": round(rows_map["F11"]["total_return"] * 100, 2) if "F11" in rows_map else None,
        "F12": round(rows_map["F12"]["total_return"] * 100, 2) if "F12" in rows_map else None,
        "F13_POST": round(rows_map["F13_POST"]["total_return"] * 100, 2) if "F13_POST" in rows_map else None,
        "OOD_1M": round(rows_map["OOD_1M"]["total_return"] * 100, 2) if "OOD_1M" in rows_map else None,
    }


def _aggregate_diag(diag_by_fold: dict[str, dict[str, Any]], folds: list[str]) -> dict[str, Any]:
    rows = [diag_by_fold[f] for f in folds if f in diag_by_fold]
    if not rows:
        return {}
    weights = np.array([r["n_days"] for r in rows], dtype=np.float64)
    w_mean = lambda k: float(np.sum([r[k] * r["n_days"] for r in rows]) / np.sum(weights))  # noqa: E731
    b_hi = [x for r in rows for x in r["b_top10_hi_list"]]
    b_mid = [x for r in rows for x in r["b_top10_mid_list"]]
    b_lo = [x for r in rows for x in r["b_top10_lo_list"]]
    m_hi = [x for r in rows for x in r["m_top10_hi_list"]]
    m_lo = [x for r in rows for x in r["m_top10_lo_list"]]
    rhos = [r["rho_pred_vs_real_cash_rank"] for r in rows if math.isfinite(r["rho_pred_vs_real_cash_rank"])]
    return {
        "n_folds": len(rows),
        "total_days": int(np.sum(weights)),
        "ic_model": round(float(np.mean([r["ic_model"] for r in rows])), 5),
        "ic_b4060": round(float(np.mean([r["ic_b4060"] for r in rows])), 5),
        "ic_delta": round(float(np.mean([r["ic_model"] - r["ic_b4060"] for r in rows])), 5),
        "beat_cash_auc": round(float(np.nanmean([r["mean_beat_cash_auc"] for r in rows])), 4),
        "pct_eq_1": round(w_mean("pct_eq_1") * 100, 2),
        "pct_1_10": round(w_mean("pct_1_10") * 100, 2),
        "pct_11_100": round(w_mean("pct_11_100") * 100, 2),
        "pct_101_1000": round(w_mean("pct_101_1000") * 100, 2),
        "pct_gt_1000": round(w_mean("pct_gt_1000") * 100, 2),
        "pct_gt_100": round(w_mean("pct_gt_100") * 100, 2),
        "cash_rank_med": round(float(np.median([r["cash_rank_med"] for r in rows])), 1),
        "rho_pred_vs_real_cash_rank": round(float(np.mean(rhos)), 4) if rhos else None,
        "b_top10_r10_le10": round(float(np.mean(b_hi)) * 100, 3) if b_hi else None,
        "b_top10_n_le10": len(b_hi),
        "b_top10_r10_11_100": round(float(np.mean(b_mid)) * 100, 3) if b_mid else None,
        "b_top10_n_11_100": len(b_mid),
        "b_top10_r10_gt100": round(float(np.mean(b_lo)) * 100, 3) if b_lo else None,
        "b_top10_n_gt100": len(b_lo),
        "m_top10_r10_le10": round(float(np.mean(m_hi)) * 100, 3) if m_hi else None,
        "m_top10_r10_gt100": round(float(np.mean(m_lo)) * 100, 3) if m_lo else None,
    }


def run_backtest(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root)
    preds_dir = out_root / "preds"
    arms = args.arms if args.arms else sorted(p.name for p in preds_dir.iterdir() if p.is_dir())
    if not arms:
        raise RuntimeError(f"No trained arms found in {preds_dir}")
    t0 = time.perf_counter()
    tasks = [
        (fn, str(out_root), args.base_root, args.panel_dir, args.tier2e_panel,
         arms, args.sell_bufs, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet)
        for fn in args.folds
    ]
    by_fold_bt: dict[str, dict[str, dict[str, Any]]] = {}
    by_fold_dg: dict[str, dict[str, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_bt_worker, t) for t in tasks]):
            fn, bt_r, dg_r = fut.result()
            by_fold_bt[fn] = bt_r
            by_fold_dg[fn] = dg_r
            print(f"[bt] {fn:9s} done ({len(bt_r)} bt evals, {len(dg_r)} diags)", flush=True)

    # Also copy decoupled baselines from soft_floor_ladder.json for reference.
    decoupled: dict[str, Any] = {}
    sfl_path = Path(args.base_root) / "soft_floor_ladder.json"
    if sfl_path.exists():
        sfl = json.loads(sfl_path.read_text(encoding="utf-8"))
        for k in ("base_w50_t1000", "style_q60_q90_f00_w50_t1000", "style_q20_q90_f50_w50_t1000",
                  "style_q20_q90_f30_w50_t1000", "style_q20_q90_f00_w50_t1000",
                  "all5_q20_q90_f50_w50_t1000", "all5_q20_q90_f00_w50_t1000"):
            if k in sfl["summaries"]:
                decoupled[k] = sfl["summaries"][k]

    all_keys = sorted({k for fn in args.folds for k in by_fold_bt[fn]})
    by_arm_bt = {k: {fn: by_fold_bt[fn][k] for fn in args.folds if k in by_fold_bt[fn]} for k in all_keys}
    summaries_v2 = {k: _summarize_bt(v, FOLD_NAMES_V2) for k, v in by_arm_bt.items()}
    summaries_all = {k: _summarize_bt(v, args.folds) for k, v in by_arm_bt.items()}

    diag_agg: dict[str, Any] = {}
    for arm in arms:
        dmap = {fn: by_fold_dg[fn][arm] for fn in args.folds if arm in by_fold_dg[fn]}
        if dmap:
            diag_agg[arm] = {
                "all": _aggregate_diag(dmap, args.folds),
                "v2": _aggregate_diag(dmap, [f for f in FOLD_NAMES_V2 if f in dmap]),
                "per_fold": {
                    fn: {k: v for k, v in dv.items() if not k.endswith("_list")}
                    for fn, dv in dmap.items()
                },
            }

    tag = args.tag or ("full14" if len(args.folds) == 14 else f"sub{len(args.folds)}")
    out_json = out_root / f"summary_{tag}.json"
    out_json.write_text(
        json.dumps(
            {
                "folds": args.folds,
                "arms": arms,
                "sell_bufs": args.sell_bufs,
                "r_cash_10d": R_CASH_10D,
                "r_hurdle_10d": R_HURDLE_10D,
                "decoupled_ref": decoupled,
                "summaries_v2": summaries_v2,
                "summaries_selected": summaries_all,
                "diagnostics": diag_agg,
                "by_arm": by_arm_bt,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[bt] Done in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)
    for k in all_keys:
        s = summaries_v2[k] if len(args.folds) >= 10 else summaries_all[k]
        if not s:
            continue
        print(
            f"  {k:40s} {s['pass']:2d}/{s['n']:2d} pe={s['pos_exc']:2d} "
            f"ann={s['med_ann']*100:+6.1f}% exc={s['med_exc']*100:+6.1f}pp "
            f"mdd={s['med_mdd']*100:4.1f}% exp={s['avg_exp']*100:4.1f}% npos={s['avg_n_pos']:3.1f} "
            f"F13={s['F13_POST']} OOD={s['OOD_1M']}",
            flush=True,
        )
    print("\n--- DIAGNOSTICS ---")
    for arm, d in diag_agg.items():
        da = d["all"]
        print(
            f"  {arm:28s} IC={da['ic_model']:.5f}(d={da['ic_delta']:+.5f}) AUC={da['beat_cash_auc']:.4f} "
            f"c#1={da['pct_eq_1']:4.1f}% c<=10={da['pct_1_10']:4.1f}% 11-100={da['pct_11_100']:4.1f}% >100={da['pct_gt_100']:4.1f}% "
            f"rho={da['rho_pred_vs_real_cash_rank']} "
            f"B10(<=10)={da['b_top10_r10_le10']}({da['b_top10_n_le10']}) B10(>100)={da['b_top10_r10_gt100']}({da['b_top10_n_gt100']})",
            flush=True,
        )


def _transfer_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, list[float]]]]:
    (fn, out_root_s, base_root_s, panel_dir_s, arms, sell_bufs, raw_dir, status_db, index_dir, dummy_pq) = args
    out_root = Path(out_root_s)
    base_root = Path(base_root_s)
    panel_dir = Path(panel_dir_s)
    fold = _get_fold(fn, "expanding")
    fi = np.load(base_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]
    bp = _blend_rank_score(
        _load_seed_preds(base_root, "exp_fix100", fn, SEEDS_10),
        _load_seed_preds(base_root, "hy_fix60", fn, SEEDS_10),
        d_te,
        0.50,
    )
    cache, days = slice_window({"exp_ret": bp, "true_ret": y_te, "dates": d_te, "codes": c_te}, fold.test_start, fold.test_end)
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        cache, fold_name=fn, index_dates=idx_d, raw_market_dir=raw_dir,
        status_db=status_db, st_policy="roster", corporate_actions=True, dividend_tax_policy=TAX_POLICY,
    )
    lmap = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return lmap.get(day, frozenset())

    res: dict[str, dict[str, Any]] = {
        "BASE": _run_one_joint_bt(
            cache=cache, context=ctx, dummy_pq=dummy_pq, raw_dir=raw_dir,
            b_dec=b_dec, b_act=b_act, n_days=len(days), liq_fn=_liq_fn, mode="no_cash_cut",
        )
    }
    b10_buckets: dict[str, dict[str, list[float]]] = {}
    d_str = d_te.astype("datetime64[D]").astype(str)

    for arm in arms:
        npz_p = out_root / "preds" / arm / f"{fn}.npz"
        if not npz_p.exists():
            continue
        z = np.load(npz_p)
        sp, cd, cs = z["stock_pred"], z["cash_dates"], z["cash_score"]
        cs_map = {s: float(v) for s, v in zip(cd.astype("datetime64[D]").astype(str), cs, strict=True)}
        df_s = pd.DataFrame({"d": d_str, "p": sp, "bp": bp, "y": y_te})
        cash_b_lookup: dict[_date, float] = {}
        hi_r: list[float] = []
        mid_r: list[float] = []
        lo_r: list[float] = []
        for ds, g in df_s.groupby("d", sort=True):
            n_above = int(np.count_nonzero(g["p"].to_numpy() > cs_map[ds]))
            b_sorted = np.sort(g["bp"].to_numpy())[::-1]
            if n_above == 0:
                val = float(b_sorted[0]) + 1e-6
            elif n_above >= len(b_sorted):
                val = float(b_sorted[-1]) - 1e-6
            else:
                val = 0.5 * (float(b_sorted[n_above - 1]) + float(b_sorted[n_above]))
            cash_b_lookup[_date.fromisoformat(ds)] = val
            yy = g["y"].to_numpy()
            if np.any(np.isfinite(yy)):
                r10 = float(np.nanmean(yy[np.argsort(-g["bp"].to_numpy())[:10]]))
                if math.isfinite(r10):
                    rk = n_above + 1
                    if rk <= 10:
                        hi_r.append(r10)
                    elif rk <= 100:
                        mid_r.append(r10)
                    else:
                        lo_r.append(r10)
        b10_buckets[arm] = {"le10": hi_r, "mid": mid_r, "gt100": lo_r}
        res[f"{arm}_t__buy_cut"] = _run_one_joint_bt(
            cache=cache, context=ctx, dummy_pq=dummy_pq, raw_dir=raw_dir,
            b_dec=b_dec, b_act=b_act, n_days=len(days), liq_fn=_liq_fn,
            mode="cash_buy_cut", cash_lookup=cash_b_lookup,
        )
        for sb in sell_bufs:
            res[f"{arm}_t__buy_sell_b{sb}"] = _run_one_joint_bt(
                cache=cache, context=ctx, dummy_pq=dummy_pq, raw_dir=raw_dir,
                b_dec=b_dec, b_act=b_act, n_days=len(days), liq_fn=_liq_fn,
                mode="cash_buy_sell_cut", cash_lookup=cash_b_lookup, sell_buf_rank=sb,
            )
    return fn, res, b10_buckets


def run_transfer(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root)
    arms = args.arms or ["C_attn_lam050"]
    t0 = time.perf_counter()
    tasks = [
        (fn, str(out_root), args.base_root, args.panel_dir, arms, args.sell_bufs,
         args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet)
        for fn in args.folds
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    b10_agg: dict[str, dict[str, list[float]]] = {a: {"le10": [], "mid": [], "gt100": []} for a in arms}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_transfer_worker, t) for t in tasks]):
            fn, res, bkt = fut.result()
            by_fold[fn] = res
            for a, d in bkt.items():
                for bk in ("le10", "mid", "gt100"):
                    b10_agg[a][bk].extend(d[bk])
            print(f"[transfer] {fn:9s} done ({len(res)} evals)", flush=True)

    all_keys = sorted({k for fn in args.folds for k in by_fold[fn]})
    by_arm = {k: {fn: by_fold[fn][k] for fn in args.folds if k in by_fold[fn]} for k in all_keys}
    summaries_v2 = {k: _summarize_bt(v, [f for f in FOLD_NAMES_V2 if f in v]) for k, v in by_arm.items()}
    b10_summary = {
        a: {bk: {"mean_pct": round(float(np.mean(v)) * 100, 3) if v else None, "n_days": len(v)} for bk, v in d.items()}
        for a, d in b10_agg.items()
    }
    tag = args.tag or f"transfer_{len(args.folds)}"
    out_p = out_root / f"summary_{tag}.json"
    out_p.write_text(
        json.dumps({"folds": args.folds, "arms": arms, "b10_summary": b10_summary, "summaries_v2": summaries_v2, "by_arm": by_arm}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[transfer] Done in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)
    for a, bs in b10_summary.items():
        print(f"  B10[{a}]: <=10={bs['le10']} | 11-100={bs['mid']} | >100={bs['gt100']}", flush=True)
    for k in all_keys:
        s = summaries_v2[k]
        print(
            f"  {k:36s} {s['pass']:2d}/{s['n']:2d} {s['pass_map']} pe={s['pos_exc']:2d} "
            f"ann={s['med_ann']*100:+5.1f}% exc={s['med_exc']*100:+5.1f}pp mdd={s['med_mdd']*100:4.1f}% "
            f"sh={s['med_sharpe']:+.2f} exp={s['avg_exp']*100:4.1f}% "
            f"F11={s['F11']} F12={s['F12']} F13={s['F13_POST']} OOD={s['OOD_1M']}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Unit self-test for exact per-slot [CASH] truncation semantics
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    from types import SimpleNamespace

    from backtest.cnn_adapter.predictions import CnnPredictionAdapter

    td = _date(2024, 6, 3)
    st = datetime(2024, 6, 3, 7, 0, tzinfo=UTC)

    class _FakeAdapter(CnnPredictionAdapter):
        def __init__(self, pairs: list[tuple[str, float]]) -> None:
            self._pairs = tuple(sorted(pairs, key=lambda x: (-x[1], x[0])))
            self._available_dates_set = {td}

        @property
        def available_dates(self) -> tuple[_date, ...]:
            return (td,)

        def predictions_for_date(self, d: _date) -> tuple[Any, ...]:
            del d
            return ()

        def _ranked_cross_section(self, d: _date) -> tuple:
            del d
            order = tuple(c for c, _ in self._pairs)
            rmap = {c: i + 1 for i, c in enumerate(order)}
            emap = dict(self._pairs)
            return self._pairs, order, rmap, emap

    def _acct(nav: float, cash: float, pos: dict[str, int]) -> Any:
        return SimpleNamespace(
            nav=nav,
            available_cash=cash,
            positions={c: SimpleNamespace(shares=sh, price=10.0, market_value=sh * 10.0, cost=10.0) for c, sh in pos.items()},
            locked={},
        )

    # Rankings: A(0.9), B(0.8), C(0.7), [CASH](0.6), D(0.5), E(0.4)... plus rank 210 & rank 1001.
    pairs = [("A", 0.9), ("B", 0.8), ("C", 0.7), ("D", 0.5)]
    pairs += [(f"S{i:04d}", 0.4 - i * 1e-4) for i in range(1, 1005)]
    ad = _FakeAdapter(pairs)
    cmap = {td: 0.6}

    # 1. Empty account -> buys ONLY A, B, C, each exactly nav/10 = 100_000 (30% invested, 70% cash!)
    s1 = CashJointTargetStrategy(ad, target_size=100, sell_buffer=900, cash_score_lookup=cmap, cut_mode="cash_buy_cut")
    o1 = s1.orders_for(trading_date=td, signal_time=st, account=_acct(1_000_000.0, 1_000_000.0, {}), market=SimpleNamespace())
    assert [o.instrument_id for o in o1] == ["A", "B", "C"], o1
    assert all(abs(o.cash_amount - 100_000.0) < 1e-6 for o in o1), o1

    # 2. A already held -> buys B, C only, each nav/10 = 100_000 (total 30%!)
    o2 = s1.orders_for(trading_date=td, signal_time=st, account=_acct(1_000_000.0, 900_000.0, {"A": 10000}), market=SimpleNamespace())
    assert [o.instrument_id for o in o2] == ["B", "C"], o2
    assert all(abs(o.cash_amount - 100_000.0) < 1e-6 for o in o2), o2

    # 3. A illiquid (ineligible) -> buys ONLY B, C; D is NOT promoted past [CASH]!
    elig = frozenset(c for c, _ in pairs if c != "A")
    s3 = CashJointTargetStrategy(
        ad, target_size=100, sell_buffer=900, buy_eligible_lookup={td: elig}, cash_score_lookup=cmap, cut_mode="cash_buy_cut"
    )
    o3 = s3.orders_for(trading_date=td, signal_time=st, account=_acct(1_000_000.0, 1_000_000.0, {}), market=SimpleNamespace())
    assert [o.instrument_id for o in o3] == ["B", "C"], o3
    assert all(abs(o.cash_amount - 100_000.0) < 1e-6 for o in o3), o3

    # 4. [CASH] at #1 -> zero buys!
    s4 = CashJointTargetStrategy(ad, target_size=100, sell_buffer=900, cash_score_lookup={td: 1.0}, cut_mode="cash_buy_cut")
    o4 = s4.orders_for(trading_date=td, signal_time=st, account=_acct(1_000_000.0, 1_000_000.0, {}), market=SimpleNamespace())
    assert o4 == (), o4

    # 5. cash_buy_cut: held D (stock rank 4, below [CASH]) NOT sold; held S0997 (stock rank 1001) SOLD!
    o5 = s1.orders_for(
        trading_date=td, signal_time=st,
        account=_acct(1_000_000.0, 700_000.0, {"D": 10000, "S0997": 10000, "MISSING": 10000}),
        market=SimpleNamespace(),
    )
    sells5 = [o.instrument_id for o in o5 if o.side == Side.SELL]
    assert sells5 == ["S0997"], sells5

    # 6. cash_buy_sell_cut(buf=0): B kept, D (stock rank 4 >= cash_rank_all=4) SOLD, MISSING kept!
    s6 = CashJointTargetStrategy(
        ad, target_size=100, sell_buffer=900, cash_score_lookup=cmap, cut_mode="cash_buy_sell_cut", sell_cash_buf_rank=0
    )
    o6 = s6.orders_for(
        trading_date=td, signal_time=st,
        account=_acct(1_000_000.0, 700_000.0, {"B": 10000, "D": 10000, "MISSING": 10000}),
        market=SimpleNamespace(),
    )
    sells6 = [o.instrument_id for o in o6 if o.side == Side.SELL]
    assert sells6 == ["D"], sells6

    # 7. cash_buy_sell_cut(buf=200): D (rank 4 < 204) kept, S0200 (rank 204 >= 204) SOLD!
    s7 = CashJointTargetStrategy(
        ad, target_size=100, sell_buffer=900, cash_score_lookup=cmap, cut_mode="cash_buy_sell_cut", sell_cash_buf_rank=200
    )
    o7 = s7.orders_for(
        trading_date=td, signal_time=st,
        account=_acct(1_000_000.0, 700_000.0, {"D": 10000, "S0199": 10000, "S0200": 10000}),
        market=SimpleNamespace(),
    )
    sells7 = [o.instrument_id for o in o7 if o.side == Side.SELL]
    assert sells7 == ["S0200"], sells7

    # 8. Tree dump parser sanity
    class _MockBst:
        def get_dump(self) -> list[str]:
            return [
                "0:[f170<0.5] yes=1,no=2,missing=1\n\t1:[f171<0.1] yes=3,no=4\n\t\t3:leaf=0.1\n\t\t4:leaf=-0.1\n\t2:[f0<0.2] yes=5,no=6\n\t\t5:leaf=0\n\t\t6:leaf=0.2"
            ]

    fnames = [f"col{i}" for i in range(170)] + ["is_cash", *P_STYLE_COLS]
    aud = _audit_tree_splits(_MockBst(), fnames, 170)  # type: ignore[arg-type]
    assert aud["is_cash_splits"] == 1 and aud["is_cash_root_trees"] == 1 and aud["pstyle_extra_splits"] == 1 and aud["stock_splits"] == 1, aud

    print("[selftest] ALL 8 assertions PASSED!", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Joint [CASH]-as-a-candidate ranking experiments")
    p.add_argument("--stage", choices=("selftest", "method_a", "method_b", "method_c", "backtest", "transfer"), required=True)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--tier2e-panel", default=DEFAULT_TIER2E_PANEL)
    p.add_argument("--base-root", default=DEFAULT_BASE_ROOT)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--folds", nargs="+", default=PROBE_FOLDS)
    p.add_argument("--encodings", nargs="+", default=["cash_only", "shared"])
    p.add_argument("--w-cash", nargs="+", type=float, default=[1.0, 100.0, 500.0])
    p.add_argument("--variants", nargs="+", default=["B1_pw_cash", "B2_pw_hurdle", "B3_ndcg_cash", "B4_custom_pw_cash", "B5_custom_pw_hurdle"])
    p.add_argument("--b-encoding", choices=("shared", "cash_only"), default="shared")
    p.add_argument("--max-exp-stocks", type=int, default=1000)
    p.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.2, 0.5, 1.0])
    p.add_argument("--n-seeds", type=int, choices=(3, 5), default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--sell-bufs", nargs="+", type=int, default=[0, 200, 500])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tag", default=None)
    args = p.parse_args(argv)

    if args.stage == "selftest":
        run_selftest()
        return 0

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS_3 if args.n_seeds == 3 else SEEDS_5

    if args.stage == "backtest":
        run_backtest(args)
        return 0
    if args.stage == "transfer":
        run_transfer(args)
        return 0

    pc = PanelContext(Path(args.panel_dir), Path(args.tier2e_panel))
    if args.stage == "method_a":
        run_method_a(pc, out_root, args.folds, args.encodings, args.w_cash, seeds)
    elif args.stage == "method_b":
        run_method_b(pc, out_root, args.folds, args.variants, seeds, encoding=args.b_encoding, max_exp_stocks=args.max_exp_stocks)
    elif args.stage == "method_c":
        run_method_c(
            pc, out_root, args.folds, args.lambdas, seeds,
            d_model=args.d_model, n_layers=args.n_layers, epochs=args.epochs,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
