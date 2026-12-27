"""Causal return-correlation clustering to curb same-theme position crowding.

Research overlay on top of the sealed ``B4060_robust_v2`` stock picker
(10-seed ``exp_fix100 + hy_fix60`` full A-share pool) with the causal dual-radar
exposure signal ``exp_min``.  It never touches ``config/defaults.py`` /
``train.py`` / ``backtest/cnn_adapter`` defaults.

Causal clustering contract:
  - Daily stock returns are the panel ``ret_1d`` column (close-to-close return
    already available on trading date ``t``).
  - For signal date ``t``, clusters use only rows ``t-W+1 .. t`` (inclusive,
    ``W`` in {60, 120}) and NEVER any row ``> t``.
  - Missing returns inside the window are treated as 0 (suspended/no-trade);
    a stock with fewer than ``ceil(0.8 * W)`` observed returns, zero variance,
    absent from the panel, or any date with fewer than ``W`` panel history rows
    is a singleton (no cross-stock cap applied).
  - Clusters are built on the day's investment-relevant set
    ``buy_band (top 100 ranked names) union occupied positions`` using
    deterministic average-linkage hierarchical clustering on the correlation
    dissimilarity ``1 - corr`` cut at distance ``1 - threshold`` (average
    intra-cluster pairwise correlation ``>= threshold``).  Average linkage is
    used instead of threshold connected components to avoid single-linkage
    chaining into one giant cluster on high-correlation crisis days.
    Deterministic, independent of future data and of portfolio weights.

Strategy overlay:
  - New BUY candidates are skipped when their cluster already holds
    ``cluster_cap`` positions (existing occupied positions plus intra-batch
    reservations).  Existing holdings are never force-sold and the baseline
    sell / exit logic is unchanged.
  - Cluster skips behave like the existing ``buy_eligible`` universe filter:
    the candidate is skipped and the remaining candidates receive the budget
    according to the unchanged strategy budget rule.

Stages:
  - ``prep``      : cache compact ``date x code`` return matrix from panel.
  - ``screen``    : 14 folds x 4 grids on default tier ``q20_q90_f00`` for the
                    pre-registered small grid of (W, threshold, cap) combos.
  - ``full``      : 14 folds x 4 grids x 3 tiers for selected combos.
  - ``parity``    : run baseline ``exp_min`` arms (no cluster cap) on one fold
                    for exact parity check against dual-radar results.
  - ``summarize`` : aggregate cached results and print comparison tables.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from backtest.cnn_adapter.runner import StrategyBuildRequest, StrategyBuildResult
from backtest.cnn_adapter.target_strategy import _MAX_HOLDINGS
from scripts.research import walkforward_eval as wfe
from scripts.research.eval_cash_policy_b4060 import (
    CashPolicyTargetStrategy,
    _extract_curve,
)
from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_b4060_pit import (
    ALL_FOLDS,
    DEFAULT_INDEX_DIR,
    DEFAULT_NEW_PARQUET,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    _get_fold,
)
from scripts.research.walkforward_b4060_robust import (
    DEFAULT_OUT_ROOT,
    DEFAULT_PANEL_DIR,
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _load_seed_preds,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_SIGNALS = "logs/dual_radar_fusion_20261227/dual_radar_signals.json"
DEFAULT_DUAL_FOLDS = "logs/dual_radar_fusion_20261227/folds"
DEFAULT_OUT_DIR = "logs/def_corr_20261227"

ALL_GRIDS: tuple[tuple[str, float, int], ...] = (
    ("w40_t1000", 0.40, 1000),
    ("w40_t1200", 0.40, 1200),
    ("w50_t1000", 0.50, 1000),
    ("w50_t1200", 0.50, 1200),
)
ALL_TIERS: tuple[str, ...] = ("q20_q90_f50", "q20_q90_f00", "q60_q90_f00")
SCREEN_TIER = "q20_q90_f00"

# Pre-registered limited grid: fixed average-linkage correlation threshold
# 0.45 (chosen from cluster-size/binding diagnostics only, never returns),
# cap in {2,3}, lookback in {60,120} trading days.  No other search is run.
PREREGISTERED_COMBOS: tuple[dict[str, Any], ...] = (
    {"key": "w60_t045_c2", "window": 60, "threshold": 0.45, "cap": 2},
    {"key": "w60_t045_c3", "window": 60, "threshold": 0.45, "cap": 3},
    {"key": "w120_t045_c2", "window": 120, "threshold": 0.45, "cap": 2},
    {"key": "w120_t045_c3", "window": 120, "threshold": 0.45, "cap": 3},
)
MIN_OBS_RATIO = 0.80


# ---------------------------------------------------------------------------
# Return panel preparation / causal clustering
# ---------------------------------------------------------------------------

def prep_returns_panel(panel_dir: Path, out_dir: Path, force: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ret_path = out_dir / "ret_matrix.npy"
    dates_path = out_dir / "panel_dates.npy"
    codes_path = out_dir / "panel_codes.npy"
    meta_path = out_dir / "prep_meta.json"
    if not force and ret_path.exists() and dates_path.exists() and codes_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes = np.load(panel_dir / "codes.npy", mmap_mode="r")
    x_ext = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    col = meta["extra_cols"].index("ret_1d")
    ret = np.asarray(x_ext[:, col], dtype=np.float32)

    uniq_dates, date_inv = np.unique(np.asarray(dates), return_inverse=True)
    uniq_codes, code_inv = np.unique(np.asarray(codes).astype(str), return_inverse=True)
    mat = np.full((len(uniq_dates), len(uniq_codes)), np.nan, dtype=np.float32)
    mat[date_inv, code_inv] = ret
    np.save(ret_path, mat)
    np.save(dates_path, uniq_dates.astype("datetime64[D]"))
    np.save(codes_path, uniq_codes)
    info = {
        "source_panel": str(panel_dir),
        "ret_column": "ret_1d",
        "dates": int(len(uniq_dates)),
        "codes": int(len(uniq_codes)),
        "rows": int(len(ret)),
        "date_min": str(uniq_dates[0])[:10],
        "date_max": str(uniq_dates[-1])[:10],
        "nan_fraction": float(np.isnan(mat).mean()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[prep] {info}", flush=True)
    return info


class ReturnPanel:
    """Read-only compact returns matrix + lookup helpers."""

    def __init__(self, out_dir: Path) -> None:
        self.ret = np.load(out_dir / "ret_matrix.npy", mmap_mode="r")
        dates = np.load(out_dir / "panel_dates.npy")
        codes = np.load(out_dir / "panel_codes.npy")
        self.date_list = [str(d)[:10] for d in dates]
        self.code_list = [str(c) for c in codes]
        self.date_to_row = {d: i for i, d in enumerate(self.date_list)}
        self.code_to_col = {c: j for j, c in enumerate(self.code_list)}

    def cluster_labels(
        self,
        trading_date: _date | str,
        active_codes: list[str] | tuple[str, ...] | set[str],
        *,
        window: int,
        threshold: float,
        min_obs_ratio: float = MIN_OBS_RATIO,
    ) -> dict[str, Any]:
        """Return causal cluster label per active code (singletons get unique label)."""
        active = sorted({str(c) for c in active_codes})
        solo: dict[str, Any] = {c: ("solo", c) for c in active}
        ds = str(trading_date)[:10]
        row = self.date_to_row.get(ds)
        if row is None or row + 1 < window or len(active) < 2:
            return solo
        pairs: list[tuple[str, int]] = []
        for c in active:
            j = self.code_to_col.get(c)
            if j is not None:
                pairs.append((c, j))
        if len(pairs) < 2:
            return solo

        cols = [j for _, j in pairs]
        r = np.asarray(self.ret[row + 1 - window : row + 1, cols], dtype=np.float32)
        finite = np.isfinite(r)
        counts = finite.sum(axis=0)
        min_obs = max(1, int(math.ceil(min_obs_ratio * window)))
        x = np.where(finite, r, 0.0).astype(np.float32)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        ok = (counts >= min_obs) & np.isfinite(std) & (std > 1e-8)
        ok_idx = np.flatnonzero(ok)
        if len(ok_idx) < 2:
            return solo

        z = (x[:, ok_idx] - mean[ok_idx]) / std[ok_idx]
        corr = (z.T @ z) / float(window)
        corr = np.clip(corr, -1.0, 1.0).astype(np.float64)
        np.fill_diagonal(corr, 1.0)
        dist = np.clip(1.0 - corr, 0.0, 2.0)
        condensed = squareform(dist, checks=False)
        tree = linkage(condensed, method="average")
        memberships = fcluster(tree, t=1.0 - float(threshold), criterion="distance")
        labels = dict(solo)
        for local_i, global_col in enumerate(ok_idx):
            code = pairs[global_col][0]
            labels[code] = ("cluster", int(memberships[local_i]))
        return labels


# ---------------------------------------------------------------------------
# Strategy with same-cluster buy cap
# ---------------------------------------------------------------------------

class DefCorrTargetStrategy(CashPolicyTargetStrategy):
    """``CashPolicyTargetStrategy`` + same-cluster cap on new BUY candidates."""

    def __init__(
        self,
        *args: Any,
        return_panel: ReturnPanel | None = None,
        cluster_window: int = 60,
        cluster_threshold: float = 0.80,
        cluster_cap: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._return_panel = return_panel
        self._cluster_window = int(cluster_window)
        self._cluster_threshold = float(cluster_threshold)
        self._cluster_cap = int(cluster_cap)
        self._current_date: _date | None = None
        self._cluster_labels: dict[str, Any] | None = None
        self._skipped_cluster_count = 0

    @property
    def skipped_cluster_count(self) -> int:
        return self._skipped_cluster_count

    def _labels_for(
        self,
        buy_band: list[str] | tuple[str, ...],
        occupied: set[str],
    ) -> dict[str, Any]:
        if self._cluster_labels is None:
            if self._return_panel is None or self._current_date is None:
                self._cluster_labels = {}
            else:
                self._cluster_labels = self._return_panel.cluster_labels(
                    self._current_date,
                    list(buy_band) + sorted(occupied),
                    window=self._cluster_window,
                    threshold=self._cluster_threshold,
                )
        return self._cluster_labels

    @staticmethod
    def _label(labels: dict[str, Any], code: str) -> Any:
        return labels.get(code, ("solo", code))

    def orders_for(self, *, trading_date: _date, signal_time: Any, account: Any, market: Any):
        self._current_date = trading_date
        self._cluster_labels = None
        try:
            return super().orders_for(
                trading_date=trading_date, signal_time=signal_time, account=account, market=market
            )
        finally:
            self._current_date = None
            self._cluster_labels = None

    def _buy_orders_capped(
        self,
        account: Any,
        buy_band: list[str] | tuple[str, ...],
        exp_map: dict[str, float],
        buy_eligible: frozenset[str] | None,
        *,
        target_exp: float,
        headroom: float,
    ) -> tuple[list[Any], int, int, int]:
        from backtest_core.contracts import OrderIntent, Side

        candidates: list[str] = []
        pre_filter_candidates: list[str] = []
        skipped_strong_buy = 0
        skipped_min_edge = 0
        tail_size = math.ceil(len(buy_band) * self._min_edge_tail_ratio)
        tail_start = len(buy_band) - tail_size
        occupied = self._occupied_codes(account)
        labels = self._labels_for(buy_band, occupied)
        cluster_counts: Counter[Any] = Counter(self._label(labels, c) for c in occupied)
        for pos, code in enumerate(buy_band):
            if code in occupied:
                continue
            if self._strong_buy_threshold > 0.0 and exp_map[code] < self._strong_buy_threshold:
                skipped_strong_buy += 1
                continue
            if self._min_edge > 0.0 and pos >= tail_start and exp_map[code] < self._min_edge:
                skipped_min_edge += 1
                continue
            pre_filter_candidates.append(code)
            if buy_eligible is not None and code not in buy_eligible:
                continue
            cid = self._label(labels, code)
            if cluster_counts[cid] >= self._cluster_cap:
                self._skipped_cluster_count += 1
                continue
            cluster_counts[cid] += 1
            candidates.append(code)
        excluded_by_universe = (
            len(pre_filter_candidates) - len(candidates) if buy_eligible is not None else 0
        )
        slots = max(_MAX_HOLDINGS - len(occupied), 0)
        candidates = candidates[:slots]
        if not candidates:
            return [], skipped_strong_buy, skipped_min_edge, excluded_by_universe
        usable = min(float(account.available_cash), max(0.0, headroom))
        if usable <= 0.0 or not math.isfinite(usable):
            return [], skipped_strong_buy, skipped_min_edge, excluded_by_universe
        target_unit = target_exp * float(account.nav) / _MAX_HOLDINGS
        budget = max(0.0, min(target_unit, usable / len(candidates)))
        if budget <= 0.0:
            return [], skipped_strong_buy, skipped_min_edge, excluded_by_universe
        orders = [
            OrderIntent(instrument_id=code, side=Side.BUY, cash_amount=budget) for code in candidates
        ]
        return orders, skipped_strong_buy, skipped_min_edge, excluded_by_universe

    def _buy_orders(
        self,
        account: Any,
        buy_band: list[str] | tuple[str, ...],
        exp_map: dict[str, float],
        buy_eligible: frozenset[str] | None = None,
    ) -> tuple[list[Any], int, int, int]:
        from backtest_core.contracts import OrderIntent, Side

        if self._buy_budget_denominator != "actual":
            raise ValueError("DefCorrTargetStrategy only supports buy_budget_denominator='actual'")
        candidates: list[str] = []
        pre_filter_candidates: list[str] = []
        skipped_strong_buy = 0
        skipped_min_edge = 0
        tail_size = math.ceil(len(buy_band) * self._min_edge_tail_ratio)
        tail_start = len(buy_band) - tail_size
        occupied = self._occupied_codes(account)
        labels = self._labels_for(buy_band, occupied)
        cluster_counts: Counter[Any] = Counter(self._label(labels, c) for c in occupied)
        for pos, code in enumerate(buy_band):
            if code in occupied:
                continue
            if self._strong_buy_threshold > 0.0 and exp_map[code] < self._strong_buy_threshold:
                skipped_strong_buy += 1
                continue
            if self._min_edge > 0.0 and pos >= tail_start and exp_map[code] < self._min_edge:
                skipped_min_edge += 1
                continue
            pre_filter_candidates.append(code)
            if buy_eligible is not None and code not in buy_eligible:
                continue
            cid = self._label(labels, code)
            if cluster_counts[cid] >= self._cluster_cap:
                self._skipped_cluster_count += 1
                continue
            cluster_counts[cid] += 1
            candidates.append(code)
        excluded_by_universe = (
            len(pre_filter_candidates) - len(candidates) if buy_eligible is not None else 0
        )
        slots = max(_MAX_HOLDINGS - len(occupied), 0)
        candidates = candidates[:slots]
        if not candidates:
            return [], skipped_strong_buy, skipped_min_edge, excluded_by_universe
        usable = float(account.available_cash)
        if usable <= 0.0 or not math.isfinite(usable):
            return [], skipped_strong_buy, skipped_min_edge, excluded_by_universe
        budget = usable / len(candidates)
        orders = [
            OrderIntent(instrument_id=code, side=Side.BUY, cash_amount=budget) for code in candidates
        ]
        return orders, skipped_strong_buy, skipped_min_edge, excluded_by_universe


# ---------------------------------------------------------------------------
# Backtest arm runner (mirrors eval_cash_policy._run_arm_on_fold + cluster hook)
# ---------------------------------------------------------------------------

def _run_arm_on_fold(
    *,
    cache: dict[str, Any],
    context: Any,
    dummy_pq: str,
    raw_market_dir: str,
    b_dec: dict[str, Any],
    b_act: dict[str, Any],
    n_days: int,
    liq_lookup: Any,
    arm_spec: dict[str, Any],
    return_panel: ReturnPanel | None = None,
) -> dict[str, Any]:
    threshold = int(arm_spec.get("threshold", 1000))
    buy_denom = str(arm_spec.get("buy_budget_denominator", "actual"))
    extra_eligible = arm_spec.get("buy_eligible_override")
    effective_lookup = extra_eligible if extra_eligible is not None else liq_lookup
    stop_half = arm_spec.get("stop_half")
    stop_full = arm_spec.get("stop_full")
    exit_on_nonpositive = bool(arm_spec.get("exit_on_nonpositive", False))
    exit_threshold = float(arm_spec.get("exit_threshold", 0.0))
    strong_buy_threshold = float(arm_spec.get("strong_buy_threshold", 0.0))
    action_mode = str(arm_spec.get("action_mode", "baseline"))
    exposure_lookup = arm_spec.get("exposure_lookup")
    cluster = arm_spec.get("cluster")
    arm_name = str(arm_spec["name"])

    def _make_strategy(req: StrategyBuildRequest) -> StrategyBuildResult:
        if cluster is not None:
            strat = DefCorrTargetStrategy(
                req.adapter,
                target_size=req.target_size,
                sell_buffer=req.sell_buffer,
                exit_on_nonpositive=req.exit_on_nonpositive,
                exit_threshold=req.exit_threshold,
                strong_buy_threshold=req.strong_buy_threshold,
                min_edge=req.min_edge,
                min_edge_tail_ratio=req.min_edge_tail_ratio,
                stop_half=req.stop_half,
                stop_full=req.stop_full,
                occupancy=req.occupancy,
                rank_universe_lookup=req.rank_universe_lookup,
                buy_eligible_lookup=req.buy_eligible_lookup,
                buy_budget_denominator=req.buy_budget_denominator,
                action_mode=action_mode,
                exposure_lookup=exposure_lookup,
                return_panel=return_panel,
                cluster_window=int(cluster["window"]),
                cluster_threshold=float(cluster["threshold"]),
                cluster_cap=int(cluster["cap"]),
            )
        else:
            strat = CashPolicyTargetStrategy(
                req.adapter,
                target_size=req.target_size,
                sell_buffer=req.sell_buffer,
                exit_on_nonpositive=req.exit_on_nonpositive,
                exit_threshold=req.exit_threshold,
                strong_buy_threshold=req.strong_buy_threshold,
                min_edge=req.min_edge,
                min_edge_tail_ratio=req.min_edge_tail_ratio,
                stop_half=req.stop_half,
                stop_full=req.stop_full,
                occupancy=req.occupancy,
                rank_universe_lookup=req.rank_universe_lookup,
                buy_eligible_lookup=req.buy_eligible_lookup,
                buy_budget_denominator=req.buy_budget_denominator,
                action_mode=action_mode,
                exposure_lookup=exposure_lookup,
            )
        return StrategyBuildResult(
            strategy=strat,
            portfolio_top_n=req.target_size,
            strategy_config_identity={"def_corr_arm": arm_name, "action_mode": action_mode},
        )

    params: dict[str, Any] = {
        "target_size": 100,
        "sell_buffer": threshold - 100,
        "buy_eligible_lookup": effective_lookup,
        "buy_budget_denominator": buy_denom,
        "exit_on_nonpositive": exit_on_nonpositive,
        "exit_threshold": exit_threshold,
        "strong_buy_threshold": strong_buy_threshold,
        "stop_half": stop_half,
        "stop_full": stop_full,
    }
    if action_mode != "baseline":
        params["strategy_factory"] = _make_strategy

    pb = "raw"
    used_ctx = context
    try:
        outcome = wfe._run_fold_backtest(
            cache,
            parquet=dummy_pq,
            mode="target",
            context=used_ctx,
            raw_market_dir=raw_market_dir,
            fee_mode="historical",
            **params,
        )
    except ValueError as exc:
        if "valid range" not in str(exc):
            raise
        pb = "adjusted_fallback"
        used_ctx = None
        outcome = wfe._run_fold_backtest(
            cache,
            parquet=dummy_pq,
            mode="target",
            context=None,
            raw_market_dir=raw_market_dir,
            fee_mode="historical",
            **params,
        )

    curve = _extract_curve(outcome, used_ctx)
    rec = wfe._record(
        dict(outcome.account_evaluation),
        benchmark_declared=b_dec,
        benchmark_actual=b_act,
        periods=n_days - 1,
        semantics=outcome.account_semantics,
        end_state=outcome.end_state,
        target_size=100,
        sell_buffer=threshold - 100,
    )
    return {
        "total_return": float(rec["total_return"]),
        "annual": float(rec["annual"]),
        "bench_cum": float(b_dec["cumulative"]),
        "excess": float(rec["excess"]),
        "sharpe": float(rec["sharpe"]),
        "mdd": float(rec["max_drawdown"]),
        "turnover": float(rec["turnover"]),
        "stale": int(rec.get("stale_mark_count", 0)),
        "price_basis": pb,
        "pass": bool(rec["total_return"] >= 0.0 and rec["excess"] > 0.0),
        "avg_exposure": float(np.mean(curve["exposure"])) if curve["exposure"] else 0.0,
    }


# ---------------------------------------------------------------------------
# Fold worker
# ---------------------------------------------------------------------------

def _fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    (
        fn,
        out_dir_s,
        robust_root_s,
        panel_dir_s,
        raw_dir,
        status_db,
        index_dir,
        dummy_pq,
        combos,
        tiers,
        grid_names,
        include_base,
    ) = args
    out_dir = Path(out_dir_s)
    ckpt_dir = out_dir / "folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{fn}.json"
    existing: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        existing = json.loads(ckpt_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    sig_all = json.loads((out_dir / "signals_copy.json").read_text(encoding="utf-8"))
    fold_exps = sig_all["exposures"][fn]
    robust_root = Path(robust_root_s)
    panel_dir = Path(panel_dir_s)
    fold = _get_fold(fn, "expanding")
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]
    p_exp = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
    p_hy = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)
    scores = {
        0.40: _blend_rank_score(p_exp, p_hy, d_te, 0.40),
        0.50: _blend_rank_score(p_exp, p_hy, d_te, 0.50),
    }
    caches: dict[str, dict[str, Any]] = {}
    for gtag, wexp, _thr in ALL_GRIDS:
        if gtag not in grid_names:
            continue
        cache_w, days = slice_window(
            {
                "exp_ret": scores[wexp],
                "true_ret": y_te,
                "dates": d_te,
                "codes": c_te,
            },
            fold.test_start,
            fold.test_end,
        )
        caches[gtag] = {"cache": cache_w, "days": days}

    first_grid = next(iter(caches))
    days = caches[first_grid]["days"]
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        caches[first_grid]["cache"],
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

    return_panel = ReturnPanel(out_dir)
    queued: list[tuple[str, dict[str, Any]]] = []
    for gtag, _, thr in ALL_GRIDS:
        if gtag not in caches:
            continue
        for tier in tiers:
            raw_m = fold_exps[tier]["exp_min"]
            emap = {_date.fromisoformat(d): float(v) for d, v in raw_m.items()}
            base_key = f"base__{tier}__{gtag}"
            if include_base and base_key not in existing:
                queued.append(
                    (
                        base_key,
                        {
                            "name": base_key,
                            "threshold": thr,
                            "action_mode": "max_exposure",
                            "exposure_lookup": emap,
                            "cluster": None,
                        },
                    )
                )
            for combo in combos:
                key = f"{combo['key']}__{tier}__{gtag}"
                if key in existing:
                    continue
                queued.append(
                    (
                        key,
                        {
                            "name": key,
                            "threshold": thr,
                            "action_mode": "max_exposure",
                            "exposure_lookup": emap,
                            "cluster": {
                                "window": int(combo["window"]),
                                "threshold": float(combo["threshold"]),
                                "cap": int(combo["cap"]),
                            },
                        },
                    )
                )

    if queued:
        for key, spec in queued:
            cache = caches[key.rsplit("__", 1)[1]]
            r = _run_arm_on_fold(
                cache=cache["cache"],
                context=ctx,
                dummy_pq=dummy_pq,
                raw_market_dir=raw_dir,
                b_dec=b_dec,
                b_act=b_act,
                n_days=len(cache["days"]),
                liq_lookup=_liq_fn,
                arm_spec=spec,
                return_panel=return_panel if spec["cluster"] is not None else None,
            )
            existing[key] = r
        tmp_p = ckpt_path.with_suffix(".tmp")
        tmp_p.write_text(json.dumps(existing), encoding="utf-8")
        tmp_p.replace(ckpt_path)
    print(
        f"[bt] {fn:8s} queued={len(queued)} total={len(existing)} elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return fn, existing


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def _summarize_arm(by_fold: dict[str, dict[str, Any]], folds: tuple[str, ...]) -> dict[str, Any]:
    rows = [by_fold[f] for f in folds]
    turns = [r["turnover"] for r in rows if np.isfinite(r["turnover"])]
    return {
        "pass": int(sum(r["pass"] for r in rows)),
        "pe": int(sum(r["excess"] > 0 for r in rows)),
        "ann": float(np.median([r["annual"] for r in rows])),
        "exc": float(np.median([r["excess"] for r in rows])),
        "mdd": float(np.median([r["mdd"] for r in rows])),
        "sharpe": float(np.median([r["sharpe"] for r in rows])),
        "exp": float(np.mean([r["avg_exposure"] for r in rows])),
        "turn": float(np.mean(turns)) if turns else float("nan"),
        "worst10": float(min(r["total_return"] for r in rows)),
        "worst14": float(
            min(by_fold[f]["total_return"] for f in ALL_FOLDS if f in by_fold)
        ),
        "stale": int(sum(r["stale"] for r in rows)),
        "F7": float(by_fold["F7"]["total_return"]),
        "F7_mdd": float(by_fold["F7"]["mdd"]),
        "F8": float(by_fold["F8"]["total_return"]),
        "F8_mdd": float(by_fold["F8"]["mdd"]),
        "F11": float(by_fold["F11"]["total_return"]),
        "F12": float(by_fold["F12"]["total_return"]),
        "F12_mdd": float(by_fold["F12"]["mdd"]),
        "F13_POST": float(by_fold["F13_POST"]["total_return"]),
        "OOD_1M": float(by_fold["OOD_1M"]["total_return"]),
    }


def _mean_dict(items: list[dict[str, Any]]) -> dict[str, float]:
    num_keys = [k for k in items[0] if k != "stale"]
    out = {k: float(np.mean([it[k] for it in items])) for k in num_keys}
    out["stale"] = int(sum(it["stale"] for it in items))
    return out


def summarize_all(out_dir: Path, combos: list[dict[str, Any]], tiers: tuple[str, ...]) -> dict[str, Any]:
    fold_data: dict[str, dict[str, Any]] = {}
    for fn in ALL_FOLDS:
        p = out_dir / "folds" / f"{fn}.json"
        if p.exists():
            fold_data[fn] = json.loads(p.read_text(encoding="utf-8"))
    available = [fn for fn in ALL_FOLDS if fn in fold_data]
    per_grid: dict[str, dict[str, Any]] = {}
    for tier in tiers:
        for gtag, _, _ in ALL_GRIDS:
            for label, combo_key in [("base", None)] + [(c["key"], c["key"]) for c in combos]:
                key = f"base__{tier}__{gtag}" if combo_key is None else f"{combo_key}__{tier}__{gtag}"
                if not all(fn in fold_data and key in fold_data[fn] for fn in available):
                    continue
                if len(available) < len(ALL_FOLDS):
                    continue
                by_fold = {fn: fold_data[fn][key] for fn in ALL_FOLDS}
                per_grid[f"{label}__{tier}__{gtag}"] = _summarize_arm(by_fold, FOLD_NAMES_V2)
    # Aggregate per (label, tier) over grids, and per label over tiers/grids.
    agg: dict[str, Any] = {}
    labels = ["base"] + [c["key"] for c in combos]
    for label in labels:
        tier_means: dict[str, dict[str, Any]] = {}
        for tier in tiers:
            items = [
                per_grid[f"{label}__{tier}__{gtag}"]
                for gtag, _, _ in ALL_GRIDS
                if f"{label}__{tier}__{gtag}" in per_grid
            ]
            if len(items) == len(ALL_GRIDS):
                tier_means[tier] = _mean_dict(items)
        all_items = [
            per_grid[f"{label}__{tier}__{gtag}"]
            for tier in tiers
            for gtag, _, _ in ALL_GRIDS
            if f"{label}__{tier}__{gtag}" in per_grid
        ]
        agg[label] = {
            "tiers": tier_means,
            "all_mean": _mean_dict(all_items) if all_items else None,
            "n_cells": len(all_items),
        }
    payload = {
        "combos": combos,
        "tiers": list(tiers),
        "per_grid": per_grid,
        "aggregate": agg,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    print("\n=== TIER x LABEL (4-grid mean over F1..F10 + extras) ===")
    hdr = (
        f"{'label':14s} {'tier':13s} {'pass':>5s} {'ann':>7s} {'sh':>6s} {'exp':>6s} "
        f"{'turn':>5s} {'worst10':>8s} {'worst14':>8s} {'F7':>6s} {'F7md':>6s} "
        f"{'F8':>6s} {'F12':>6s} {'F12md':>6s} {'F13':>6s} {'OOD':>6s} {'stale':>5s}"
    )
    print(hdr)
    for label, block in payload["aggregate"].items():
        for tier, s in block["tiers"].items():
            print(
                f"{label:14s} {tier:13s} {s['pass']:5.2f} {s['ann']*100:+6.1f}% {s['sharpe']:+5.2f} "
                f"{s['exp']*100:5.1f}% {s['turn']:5.2f} {s['worst10']*100:+7.2f}% "
                f"{s['worst14']*100:+7.2f}% {s['F7']*100:+5.1f}% {s['F7_mdd']*100:5.1f}% "
                f"{s['F8']*100:+5.1f}% {s['F12']*100:+5.1f}% {s['F12_mdd']*100:5.1f}% "
                f"{s['F13_POST']*100:+5.1f}% {s['OOD_1M']*100:+5.1f}% {int(s['stale']):5d}"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _copy_signals(src: str, out_dir: Path) -> None:
    dst = out_dir / "signals_copy.json"
    if dst.exists():
        return
    text = Path(src).read_text(encoding="utf-8")
    dst.write_text(text, encoding="utf-8")


def _run_range(args: argparse.Namespace, combos: list[dict[str, Any]], tiers: tuple[str, ...],
               grid_names: tuple[str, ...], include_base: bool) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_returns_panel(Path(args.panel_dir), out_dir)
    _copy_signals(args.signals, out_dir)
    folds = tuple(args.folds.split(",")) if args.folds else tuple(ALL_FOLDS)
    tasks = [
        (
            fn,
            str(out_dir),
            args.robust_root,
            args.panel_dir,
            args.raw_market_dir,
            args.status_db,
            args.index_dir,
            args.new_parquet,
            combos,
            tiers,
            grid_names,
            include_base,
        )
        for fn in folds
    ]
    if args.workers <= 1:
        for t in tasks:
            _fold_worker(t)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_fold_worker, t) for t in tasks]
            for fut in as_completed(futs):
                fut.result()
    print(f"[run] done in {time.perf_counter()-t0:.1f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Causal return-correlation cluster cap on B4060_robust_v2")
    p.add_argument("--stage", choices=("prep", "screen", "full", "parity", "summarize"), default="summarize")
    p.add_argument("--combos", default=None, help="comma-separated combo keys (default: pre-registered)")
    p.add_argument("--tiers", default=None, help="comma-separated tiers")
    p.add_argument("--grids", default=None, help="comma-separated grid names")
    p.add_argument("--folds", default=None, help="comma-separated fold names")
    p.add_argument("--include-base", action="store_true")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--robust-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--signals", default=DEFAULT_SIGNALS)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--force-prep", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    if args.stage == "prep":
        prep_returns_panel(Path(args.panel_dir), out_dir, force=args.force_prep)
        return 0

    if args.stage == "summarize":
        combos = list(PREREGISTERED_COMBOS)
        if args.combos:
            want = {c.strip() for c in args.combos.split(",")}
            combos = [c for c in PREREGISTERED_COMBOS if c["key"] in want]
        tiers = tuple(ALL_TIERS)
        if args.tiers:
            tiers = tuple(t.strip() for t in args.tiers.split(","))
        payload = summarize_all(out_dir, combos, tiers)
        _print_summary(payload)
        return 0

    combo_map = {c["key"]: c for c in PREREGISTERED_COMBOS}
    if args.combos:
        keys = [k.strip() for k in args.combos.split(",")]
        combos = [combo_map[k] for k in keys]
    else:
        combos = list(PREREGISTERED_COMBOS)
    if args.tiers:
        tiers = tuple(t.strip() for t in args.tiers.split(","))
    else:
        tiers = (SCREEN_TIER,) if args.stage == "screen" else tuple(ALL_TIERS)
    if args.grids:
        want_g = {g.strip() for g in args.grids.split(",")}
        grid_names = tuple(g for g, _, _ in ALL_GRIDS if g in want_g)
    else:
        grid_names = tuple(g for g, _, _ in ALL_GRIDS)
    if args.stage == "parity":
        combos = []
        tiers = tuple(t.strip() for t in args.tiers.split(",")) if args.tiers else (SCREEN_TIER,)
        _run_range(args, combos, tiers, grid_names, include_base=True)
        return 0
    _run_range(args, combos, tiers, grid_names, include_base=bool(args.include_base))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
