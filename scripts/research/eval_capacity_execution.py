"""Capacity, execution-cost, cash-interest and volatility-weight research evaluation.

Runs the sealed ``B4060_robust_v2`` stock picker plus the causal ``exp_min``
(cautious-min dual radar) exposure policy through the real ``backtest-core``
account engine.  All experiments are research-side only: defaults in
``config/defaults.py``, ``train.py`` and the sealed baseline bundle are never
modified.  New artifacts go to ``logs/capacity_20261227/``.

Stages (each fold is checkpointed under ``<out_dir>/<stage>/folds/<fold>.json``):
  - ``probe``            : one-arm F1 parity probe against the published
                           ``logs/dual_radar_fusion_20261227/folds/F1.json``.
  - ``baseline``         : full 14 folds x 4 grids x 3 exposure ramps for
                           ``exp_min`` plus no-control ``base`` (for the
                           full-invested cash-interest comparison), with daily
                           cash-curve capture and 0-add-on parity check.
  - ``weighted``         : equal-weight ``fixed_nav`` control and causal
                           inverse-volatility weighted strategy, 3 ramps x
                           4 grids x 14 folds.
  - ``stress_default``   : capital / participation-cap / add-on-slippage /
                           T+2-delay scenarios on default ``q20_q90_f00``.
  - ``stress_balanced``  : same scenario set on balanced ``q60_q90_f00``.

Conventions (explicit for reporting):
  - Slippage add-on is round-trip: ``0.2%`` / ``0.5%`` means per-side extra
    ``0.1%`` / ``0.25%``, implemented as ``spread_floor = 0.0002 + addon`` on
    top of the engine's native sigma-ADV impact (``spread_rate =
    max(0.5*tick/price, spread_floor)``).
  - Participation cap uses the engine's causal ``p_cap * ADV20`` truncation
    (history through signal date T, execution T+1 open; excess remainder is
    skipped, never deferred).
  - T+2 delay relabels each signal to the next fold signal day (dropping the
    first and last forward rows) and shifts the exposure/buy-eligible maps
    identically, so decisions on D use only D-1 information and execute D+1.
  - 1.1% cash interest is a post-hoc exact recomputation on daily
    ``AccountSnapshot.cash`` at ``r = (1.011)**(1/242) - 1`` per trading-day
    period (prior-close cash lent at reverse repo; accrued interest compounds
    at the same rate, never changes stock trades).  The native 0% engine
    result stays the primary row; corrected metrics are added alongside.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
from backtest_core.contracts import OrderIntent, Side
from backtest_core.contracts.config import CostConfig
from backtest_core.evaluation import metrics as core_metrics

from backtest.cnn_adapter.historical_costs import build_cost_resolver
from backtest.cnn_adapter.runner import StrategyBuildResult, run_cnn_backtest
from scripts.research import walkforward_eval as wfe
from scripts.research.eval_cash_policy_b4060 import CashPolicyTargetStrategy
from scripts.research.eval_dual_radar_fusion import (
    ALL_GRIDS,
    RAMPS,
    _avg_summaries,
    _summarize_folds,
)
from scripts.research.neighborhood_validation import (
    COMMISSION,
    DEFAULT_BENCHMARK,
    load_index,
    slice_window,
)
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

DEFAULT_OUT_DIR = "logs/capacity_20261227"
DEFAULT_DUAL_SIGNALS = "logs/dual_radar_fusion_20261227/dual_radar_signals.json"
DEFAULT_DUAL_FOLDS = "logs/dual_radar_fusion_20261227/folds"

POLICY_SIGNAL = "exp_min"
STRESS_DEFAULT_RAMP = "q20_q90_f00"
STRESS_BALANCED_RAMP = "q60_q90_f00"
RAMP_NAMES = tuple(r[0] for r in RAMPS)

DEFAULT_CAPITAL = 1_000_000.0
BASE_SPREAD_FLOOR = 0.0002
SLIPPAGE_RT_SENSITIVITY = (("slip_side020", 0.0020), ("slip_side050", 0.0050))

# Volatility-weighted target strategy defaults.
VOL_WINDOW = 20
W_VOL_CLIP = (0.005, 0.08)
WEIGHT_MIN = 0.06
WEIGHT_MAX = 0.15

# Stress scenarios: cap, add-on per side (round-trip = 2*side), p_cap, lag T+2.
STRESS_SCENARIOS: dict[str, dict[str, Any]] = {
    "cap5m_native": {"initial_capital": 5_000_000.0, "addon_side": 0.0, "p_cap": 0.10, "lag": False},
    "cap20m_native": {"initial_capital": 20_000_000.0, "addon_side": 0.0, "p_cap": 0.10, "lag": False},
    "cap20m_pcap05": {"initial_capital": 20_000_000.0, "addon_side": 0.0, "p_cap": 0.05, "lag": False},
    "cap20m_pcap02": {"initial_capital": 20_000_000.0, "addon_side": 0.0, "p_cap": 0.02, "lag": False},
    "cap20m_pcap01": {"initial_capital": 20_000_000.0, "addon_side": 0.0, "p_cap": 0.01, "lag": False},
    "slip_rt020_1m": {"initial_capital": 1_000_000.0, "addon_side": 0.0010, "p_cap": 0.10, "lag": False},
    "slip_rt050_1m": {"initial_capital": 1_000_000.0, "addon_side": 0.0025, "p_cap": 0.10, "lag": False},
    "delay_t2_1m": {"initial_capital": 1_000_000.0, "addon_side": 0.0, "p_cap": 0.10, "lag": True},
    "combined_worst": {
        "initial_capital": 20_000_000.0, "addon_side": 0.0025, "p_cap": 0.01, "lag": True,
    },
}

CASH_INTEREST_ANNUAL = 0.011
TRADING_DAYS_PER_YEAR = 242
RISK_FREE_ANNUAL = 0.02


# ---------------------------------------------------------------------------
# Small pure helpers (unit-tested without data)
# ---------------------------------------------------------------------------

def bounded_inverse_vol_weights(
    raw_scores: list[float],
    *,
    lo: float = WEIGHT_MIN,
    hi: float = WEIGHT_MAX,
    total: float | None = None,
) -> list[float]:
    """Project inverse-vol scores onto ``lo <= w_i <= hi`` with target sum.

    ``total`` defaults to ``len(raw_scores) / 10`` so n<10 names keep the
    equal-weight ``n/10`` NAV budget and 10 names sum to 100% NAV.  Equal
    raw scores reproduce exact equal weights (10% each for n=10).
    """
    if not raw_scores:
        raise ValueError("raw_scores must be non-empty")
    if lo <= 0.0 or hi < lo:
        raise ValueError(f"invalid weight bounds: lo={lo}, hi={hi}")
    target = (len(raw_scores) / 10.0) if total is None else float(total)
    n = len(raw_scores)
    if target < lo * n - 1e-12 or target > hi * n + 1e-12:
        raise ValueError(f"target sum {target} infeasible for n={n}, bounds=[{lo},{hi}]")
    scores = []
    for s in raw_scores:
        if not isinstance(s, (int, float)) or not math.isfinite(float(s)) or float(s) <= 0.0:
            raise ValueError(f"raw_scores must be positive finite numbers, got {s!r}")
        scores.append(float(s))

    def weights_for(lam: float) -> list[float]:
        return [min(hi, max(lo, lam * s)) for s in scores]

    lo_lam, hi_lam = 0.0, 1.0
    while sum(weights_for(hi_lam)) < target:
        hi_lam *= 2.0
        if hi_lam > 1e18:
            break
    for _ in range(100):
        mid = 0.5 * (lo_lam + hi_lam)
        if sum(weights_for(mid)) < target:
            lo_lam = mid
        else:
            hi_lam = mid
    weights = weights_for(0.5 * (lo_lam + hi_lam))
    # Absorb binary-search residual into interior weights without violating bounds.
    residual = target - sum(weights)
    if abs(residual) > 1e-13:
        interior = [i for i, w in enumerate(weights) if lo + 1e-12 < w < hi - 1e-12]
        if interior:
            share = residual / len(interior)
            for i in interior:
                weights[i] = min(hi, max(lo, weights[i] + share))
        else:
            # All weights saturated; adjust first non-boundary direction if possible.
            if residual > 0:
                idx = next((i for i, w in enumerate(weights) if w < hi - 1e-12), None)
            else:
                idx = next((i for i, w in enumerate(weights) if w > lo + 1e-12), None)
            if idx is not None:
                weights[idx] = min(hi, max(lo, weights[idx] + residual))
    return weights


def _day_iso(value: Any) -> str:
    return str(np.datetime64(value, "D"))


def make_lag_cache(cache: dict[str, Any]) -> tuple[dict[str, Any], dict[_date, _date]]:
    """Shift every prediction row to the next unique signal date (T+2 execution).

    Rows from the final date cannot execute within the fold evaluation and are
    dropped; the first fold day carries no prediction, so no trades occur then.
    Returns the shifted cache and mapping ``new_date -> old_date``.
    """
    dates = np.asarray(cache["dates"])
    dates_d = dates.astype("datetime64[D]")
    uniq = np.unique(dates_d)
    if len(uniq) < 2:
        raise ValueError("lag cache requires at least two unique signal dates")
    uniq_iso = [_day_iso(d) for d in uniq]
    nxt = {uniq[i]: uniq[i + 1] for i in range(len(uniq) - 1)}
    keep = dates_d != uniq[-1]
    new_dates = np.array([nxt[d] for d in dates_d[keep]], dtype="datetime64[D]")
    out = {
        "exp_ret": np.asarray(cache["exp_ret"])[keep],
        "true_ret": np.asarray(cache["true_ret"])[keep],
        "dates": new_dates,
        "codes": np.asarray(cache["codes"])[keep],
    }
    lag_to_prev = {
        _date.fromisoformat(uniq_iso[i + 1]): _date.fromisoformat(uniq_iso[i])
        for i in range(len(uniq_iso) - 1)
    }
    return out, lag_to_prev


def _coerce_day_key(value: Any) -> _date:
    if isinstance(value, _date):
        return value
    return _date.fromisoformat(str(value)[:10])


def exposure_lookup_from_raw(raw_map: dict[str, Any]) -> dict[_date, float]:
    """Normalize JSON exposure map (ISO string keys) to Python date keys."""
    return {_coerce_day_key(k): float(v) for k, v in raw_map.items()}


def lag_exposure_map(raw_map: dict[Any, float], dates_unique: np.ndarray) -> dict[_date, float]:
    """Exposure on shifted signal day D_i equals original exposure on D_{i-1}."""
    norm = {_coerce_day_key(k): float(v) for k, v in raw_map.items()}
    days = [_coerce_day_key(_day_iso(d)) for d in dates_unique]
    out: dict[_date, float] = {}
    for i in range(1, len(days)):
        out[days[i]] = float(norm[days[i - 1]])
    return out


def add_cash_interest(
    navs: list[float],
    cashes: list[float],
    *,
    initial_capital: float,
    annual: float = CASH_INTEREST_ANNUAL,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> tuple[list[float], float]:
    """Add daily reverse-repo interest on prior-close cash to a NAV path.

    Inputs ``navs``/``cashes`` are the main evaluation snapshots (in order).
    One trading-day period precedes each snapshot: period 0 uses
    ``initial_capital`` as prior cash, period k>=1 uses snapshot k-1 cash.
    Accrued interest compounds at the same daily rate and never alters trades.
    Returns ``(corrected_nav_series_including_initial, total_interest_end)``.
    """
    if len(navs) != len(cashes):
        raise ValueError(f"navs ({len(navs)}) and cashes ({len(cashes)}) length mismatch")
    r = (1.0 + annual) ** (1.0 / periods_per_year) - 1.0
    interest = 0.0
    prev_cash = float(initial_capital)
    corrected: list[float] = []
    for nav, cash in zip(navs, cashes, strict=True):
        interest = interest * (1.0 + r) + prev_cash * r
        corrected.append(float(nav) + interest)
        prev_cash = float(cash)
    return [float(initial_capital), *corrected], interest


def recompute_interest_metrics(
    navs: list[float],
    cashes: list[float],
    *,
    initial_capital: float,
    annual: float = CASH_INTEREST_ANNUAL,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    annualization_periods: int | None = None,
) -> dict[str, float]:
    nav_full, total_interest = add_cash_interest(
        navs, cashes, initial_capital=initial_capital, annual=annual,
        periods_per_year=periods_per_year,
    )
    returns = core_metrics.period_returns(nav_full)
    total_ret = core_metrics.total_return(nav_full)
    n_periods = annualization_periods if annualization_periods is not None else len(nav_full) - 1
    if n_periods < 1 or not math.isfinite(total_ret):
        ann = 0.0
    elif 1.0 + total_ret <= 0.0:
        ann = -1.0
    else:
        ann = (1.0 + total_ret) ** (periods_per_year / n_periods) - 1.0
    return {
        "total_return": total_ret,
        "annual": float(ann),
        "mdd": core_metrics.max_drawdown(nav_full),
        "sharpe": core_metrics.sharpe_ratio(returns, RISK_FREE_ANNUAL, periods_per_year, 1),
        "total_interest": float(total_interest),
        "final_nav": float(nav_full[-1]),
    }


def build_variant_cost_resolver(*, addon_side: float = 0.0, p_cap: float | None = None):
    """Historical fee resolver with optional spread-floor add-on / p_cap override."""
    base_resolver = build_cost_resolver(commission=CostConfig(**COMMISSION))
    if addon_side == 0.0 and p_cap is None:
        return base_resolver
    spread_floor = BASE_SPREAD_FLOOR + float(addon_side) if addon_side > 0.0 else BASE_SPREAD_FLOOR

    def resolver(execution_date, instrument_id):
        cfg = base_resolver(execution_date, instrument_id)
        values = cfg.model_dump()
        if addon_side > 0.0:
            values["spread_floor"] = spread_floor
        if p_cap is not None:
            values["p_cap"] = float(p_cap)
        return CostConfig(**values)

    resolver.__qualname__ = (
        f"capacity_cost_resolver(addon={addon_side:.6g},pcap={p_cap if p_cap is not None else 'default'})"
    )
    return resolver


# ---------------------------------------------------------------------------
# Strategy: equal-weight control or causal inverse-vol weight
# ---------------------------------------------------------------------------

class WeightedVolTargetStrategy(CashPolicyTargetStrategy):
    """Causal inverse-volatility weighting on top of ``exp_min`` exposure control.

    Rules:
      - sells / trim below target exposure follow the parent strategy;
      - ideal target set = currently occupied codes + new buy candidates
        (up to 10 slots, existing holdings are not rebalanced);
      - each name's NAV weight is inverse 20d close-return volatility bounded
        to ``[6%, 15%]`` with total ``n_ideal/10`` (10 names sum 100%; fewer
        names keep the baseline ``n/10`` exposure and leave cash idle);
      - new buy budget = target_exposure * NAV * w_i, capped by usable cash
        (and headroom when exposure < 1) with proportional scaling if needed;
      - volatility uses only ``market.get_bars`` up to signal day T inclusive,
        clipped to ``[0.005, 0.08]``; missing/short history falls back to the
        cross-sectional median valid volatility (or 0.02 if none valid).
    """

    def __init__(
        self,
        *args: Any,
        vol_window: int = VOL_WINDOW,
        weight_min: float = WEIGHT_MIN,
        weight_max: float = WEIGHT_MAX,
        vol_clip: tuple[float, float] = W_VOL_CLIP,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._vol_window = int(vol_window)
        if self._vol_window < 2:
            raise ValueError("vol_window must be >= 2")
        self._weight_min = float(weight_min)
        self._weight_max = float(weight_max)
        self._vol_clip = (float(vol_clip[0]), float(vol_clip[1]))
        self._vol_cache: dict[tuple[str, _date], float | None] = {}
        self._call_market = None
        self._call_date: _date | None = None

    def orders_for(self, *, trading_date, signal_time, account, market):
        self._call_market = market
        self._call_date = trading_date
        try:
            return super().orders_for(
                trading_date=trading_date, signal_time=signal_time, account=account, market=market,
            )
        finally:
            self._call_market = None
            self._call_date = None

    def _causal_vol(self, code: str, market, trading_date: _date) -> float | None:
        key = (code, trading_date)
        if key in self._vol_cache:
            return self._vol_cache[key]
        out: float | None = None
        if market is not None:
            start = trading_date - timedelta(days=max(45, self._vol_window * 3))
            bars_map = market.get_bars([code], start, trading_date, interval="1d")
            bars = bars_map.get(code, ())
            closes = [
                float(bar.close) for bar in bars
                if bar.trading_date <= trading_date and bar.close is not None and float(bar.close) > 0.0
            ]
            if len(closes) >= 2:
                rets = [
                    math.log(closes[i] / closes[i - 1])
                    for i in range(1, len(closes))
                    if closes[i] > 0 and closes[i - 1] > 0
                ]
                if len(rets) >= min(self._vol_window, 5):
                    window = rets[-self._vol_window:]
                    mean = sum(window) / len(window)
                    var = sum((x - mean) ** 2 for x in window) / (len(window) - 1)
                    vol = math.sqrt(var)
                    if math.isfinite(vol) and vol > 0.0:
                        out = min(max(vol, self._vol_clip[0]), self._vol_clip[1])
        self._vol_cache[key] = out
        return out

    def _weighted_buy_orders(
        self,
        account,
        buy_band,
        exp_map: dict[str, float],
        buy_eligible: frozenset[str] | None,
        *,
        target_exp: float,
        headroom: float | None,
    ):
        candidates: list[str] = []
        skipped_strong_buy = 0
        skipped_min_edge = 0
        tail_size = math.ceil(len(buy_band) * self._min_edge_tail_ratio)
        tail_start = len(buy_band) - tail_size
        occupied = self._occupied_codes(account)
        for pos, code in enumerate(buy_band):
            if code in occupied:
                continue
            if self._strong_buy_threshold > 0.0 and exp_map[code] < self._strong_buy_threshold:
                skipped_strong_buy += 1
                continue
            if self._min_edge > 0.0 and pos >= tail_start and exp_map[code] < self._min_edge:
                skipped_min_edge += 1
                continue
            if buy_eligible is not None and code not in buy_eligible:
                continue
            candidates.append(code)
        slots = max(10 - len(occupied), 0)
        candidates = candidates[:slots]
        if not candidates:
            return [], skipped_strong_buy, skipped_min_edge, 0
        usable = float(account.available_cash)
        if headroom is not None:
            usable = min(usable, max(0.0, float(headroom)))
        if usable <= 0.0 or not math.isfinite(usable):
            return [], skipped_strong_buy, skipped_min_edge, 0

        ideal = [c for c in buy_band if c in occupied]
        for code in sorted(occupied):
            if code not in ideal:
                ideal.append(code)
        for code in candidates:
            if code not in ideal:
                ideal.append(code)
        ideal = ideal[:10]
        vols = [self._causal_vol(code, self._call_market, self._call_date) for code in ideal]
        valid = sorted(v for v in vols if v is not None)
        if valid:
            med = valid[len(valid) // 2] if len(valid) % 2 else 0.5 * (valid[len(valid) // 2 - 1] + valid[len(valid) // 2])
        else:
            med = 0.02
        filled_vols = [v if v is not None else med for v in vols]
        raw_scores = [1.0 / v for v in filled_vols]
        weights = bounded_inverse_vol_weights(
            raw_scores, lo=self._weight_min, hi=self._weight_max, total=len(ideal) / 10.0,
        )
        wmap = dict(zip(ideal, weights, strict=True))
        nav = float(account.nav)
        raw_budgets = [target_exp * nav * wmap[code] for code in candidates]
        total = sum(raw_budgets)
        if total <= 0.0 or not math.isfinite(total):
            return [], skipped_strong_buy, skipped_min_edge, 0
        if total > usable:
            scale = usable / total
            raw_budgets = [b * scale for b in raw_budgets]
        orders = [
            OrderIntent(instrument_id=code, side=Side.BUY, cash_amount=float(budget))
            for code, budget in zip(candidates, raw_budgets, strict=True)
            if budget > 0.0
        ]
        return orders, skipped_strong_buy, skipped_min_edge, 0

    def _buy_orders(self, account, buy_band, exp_map, buy_eligible=None):
        return self._weighted_buy_orders(
            account, buy_band, exp_map, buy_eligible, target_exp=1.0, headroom=None,
        )

    def _buy_orders_capped(self, account, buy_band, exp_map, buy_eligible, *, target_exp, headroom):
        return self._weighted_buy_orders(
            account, buy_band, exp_map, buy_eligible, target_exp=target_exp, headroom=headroom,
        )


# ---------------------------------------------------------------------------
# Fold loading, backtest wrapper and metrics extraction
# ---------------------------------------------------------------------------

def _load_fold_bundle(
    fn: str,
    *,
    robust_root: Path,
    panel_dir: Path,
    raw_dir: str,
    status_db: str,
    index_dir: str,
) -> dict[str, Any]:
    fold = _get_fold(fn, "expanding")
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]
    p_exp = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
    p_hy = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)
    scores = {}
    for wtag, w_exp in (("w40", 0.40), ("w50", 0.50)):
        sc = _blend_rank_score(p_exp, p_hy, d_te, w_exp)
        cache, days = slice_window(
            {"exp_ret": sc, "true_ret": y_te, "dates": d_te, "codes": c_te},
            fold.test_start, fold.test_end,
        )
        scores[wtag] = cache
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    context = wfe.build_fold_execution_context(
        scores["w50"],
        fold_name=fn,
        index_dates=idx_d,
        raw_market_dir=raw_dir,
        status_db=status_db,
        st_policy="roster",
        corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)
    return {
        "fold": fold,
        "days": days,
        "caches": scores,
        "context": context,
        "b_dec": b_dec,
        "b_act": b_act,
        "liq_map": liq_map,
    }


def _extract_curve_full(outcome: Any, context: Any) -> dict[str, Any]:
    snaps = outcome.result.account_snapshots
    if context is not None:
        start_after = context.calendar[0]
        end_at = context.evaluation_end
        main_snaps = [s for s in snaps if start_after < s.date <= end_at]
    else:
        main_snaps = list(snaps)
    out: dict[str, list[Any]] = {
        "dates": [], "nav": [], "cash": [], "available_cash": [],
        "cash_ratio": [], "exposure": [], "n_pos": [],
    }
    for s in main_snaps:
        nav = float(s.nav)
        pos_mv = sum(
            float(p.market_value) if p.market_value is not None else float(p.shares) * float(p.price or 0.0)
            for p in s.positions.values()
            if int(p.shares) > 0
        )
        n_pos = sum(1 for p in s.positions.values() if int(p.shares) > 0)
        out["dates"].append(s.date.isoformat())
        out["nav"].append(nav)
        out["cash"].append(float(s.cash))
        out["available_cash"].append(float(s.available_cash if s.available_cash is not None else s.cash))
        out["cash_ratio"].append(float(s.cash) / nav if nav > 0.0 else 0.0)
        out["exposure"].append(pos_mv / nav if nav > 0.0 else 0.0)
        out["n_pos"].append(n_pos)
    return out


def _execution_stats(trades: Any) -> dict[str, float]:
    n_orders = len(trades)
    filled = 0
    capacity_events = 0
    partial = 0
    filled_amount = 0.0
    slippage_cost = 0.0
    fees_total = 0.0
    parts: list[float] = []
    for ev in trades:
        status = str(ev.status.value if hasattr(ev.status, "value") else ev.status)
        reason = str(ev.reason.value if ev.reason is not None and hasattr(ev.reason, "value") else ev.reason)
        is_fill = status in ("filled", "forced_exit")
        if status == "partial":
            partial += 1
        if reason == "capacity_exceeded":
            capacity_events += 1
        if is_fill or status == "partial":
            if ev.shares and ev.shares > 0:
                filled += 1
                filled_amount += float(ev.amount)
                slippage_cost += float(ev.slippage_cost)
                fees_total += float(ev.commission) + float(ev.stamp_tax) + float(ev.transfer_fee)
                if ev.participation is not None:
                    parts.append(float(ev.participation))
    parts.sort()

    def _q(frac: float) -> float:
        if not parts:
            return float("nan")
        idx = min(len(parts) - 1, max(0, int(round(frac * (len(parts) - 1)))))
        return float(parts[idx])

    return {
        "n_trade_events": n_orders,
        "n_filled": filled,
        "n_capacity_events": capacity_events,
        "n_partial_fills": partial,
        "capacity_event_rate": float(capacity_events / n_orders) if n_orders else 0.0,
        "filled_amount": float(filled_amount),
        "slippage_cost": float(slippage_cost),
        "fees_total": float(fees_total),
        "participation_median": _q(0.5),
        "participation_p95": _q(0.95),
    }


def _run_fold_backtest_custom(
    *,
    cache: dict[str, Any],
    context: Any,
    dummy_pq: str,
    raw_dir: str,
    initial_capital: float,
    cost_resolver: Any,
    params: dict[str, Any],
) -> tuple[Any, Any]:
    """Mirror ``wfe._run_fold_backtest`` with capital/resolver/cache overrides."""
    def _invoke(used_ctx):
        if used_ctx is None:
            return run_cnn_backtest(
                pred_cache=cache, parquet_path=dummy_pq, mode="target",
                initial_capital=float(initial_capital),
                **COMMISSION,
                cost_config_resolver=cost_resolver,
                **params,
            )
        adapter_entry = used_ctx._adapter_cache.get(id(cache))
        if adapter_entry is not None and adapter_entry[0] is cache:
            _, adapter, fp = adapter_entry
        else:
            fp = wfe.npz_fingerprint(cache)
            adapter = used_ctx._adapter_by_fingerprint.get(fp)
            if adapter is None:
                adapter = wfe.CnnPredictionAdapter(
                    cache, model_name="cnn_transformer", checkpoint="unknown",
                    bins_version="unknown", eval_script_version="unknown",
                )
                if len(used_ctx._adapter_by_fingerprint) >= 4:
                    used_ctx._adapter_by_fingerprint.clear()
                used_ctx._adapter_by_fingerprint[fp] = adapter
            if len(used_ctx._adapter_cache) >= 4:
                used_ctx._adapter_cache.clear()
            used_ctx._adapter_cache[id(cache)] = (cache, adapter, fp)
        avail = adapter.available_dates
        raw_cache_key = (str(raw_dir), avail[0] if avail else None, avail[-1] if avail else None)
        raw_records_cache = used_ctx._raw_records_cache.setdefault(raw_cache_key, {})
        return run_cnn_backtest(
            pred_cache=cache, parquet_path=dummy_pq, mode="target",
            initial_capital=float(initial_capital),
            **COMMISSION,
            cost_config_resolver=cost_resolver,
            execution_calendar=used_ctx.calendar,
            evaluation_end=used_ctx.evaluation_end,
            raw_market_path=raw_dir,
            verified_execution_states=used_ctx.states,
            corporate_action_provider=used_ctx.actions,
            corporate_action_tax_policy=getattr(used_ctx, "dividend_tax_policy", wfe.DEFAULT_DIVIDEND_TAX_POLICY),
            execution_config=used_ctx.execution_config,
            period_id=used_ctx.period_id,
            prediction_adapter=adapter,
            raw_records_cache=raw_records_cache,
            raw_bytes_cache=used_ctx._raw_bytes_cache,
            data_fingerprint=fp,
            **params,
        )

    try:
        outcome = _invoke(context)
        return outcome, context
    except ValueError as exc:
        if "valid range" not in str(exc):
            raise
        return _invoke(None), None


def _run_arm_custom(
    *,
    fn: str,
    bundle: dict[str, Any],
    arm_spec: dict[str, Any],
    raw_dir: str,
    dummy_pq: str,
    save_curve: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    threshold = int(arm_spec.get("threshold", 1000))
    buy_denom = str(arm_spec.get("buy_budget_denominator", "actual"))
    action_mode = str(arm_spec.get("action_mode", "baseline"))
    strategy_kind = str(arm_spec.get("strategy_kind", "cash"))
    exposure_lookup = arm_spec.get("exposure_lookup")
    initial_capital = float(arm_spec.get("initial_capital", DEFAULT_CAPITAL))
    resolver = arm_spec["cost_resolver"]
    lag_flag = bool(arm_spec.get("lag", False))
    arm_name = str(arm_spec["name"])

    # Resolve cache explicitly from grid tag to avoid floating comparisons.
    gtag = str(arm_spec.get("gtag", ""))
    if gtag.startswith("w40"):
        cache = bundle["caches"]["w40"]
    elif gtag.startswith("w50"):
        cache = bundle["caches"]["w50"]

    days = bundle["days"]
    liq_map = bundle["liq_map"]
    if lag_flag:
        cache, lag_map = make_lag_cache(cache)
        base_liq = liq_map

        def liq_lookup(day: _date) -> frozenset[str]:
            prev = lag_map.get(day, day)
            return base_liq.get(prev, frozenset())
    else:
        def liq_lookup(day: _date) -> frozenset[str]:
            return liq_map.get(day, frozenset())

    effective_exposure = exposure_lookup
    if lag_flag and exposure_lookup is not None:
        uniq_dates = np.unique(bundle["caches"]["w40" if gtag.startswith("w40") else "w50"]["dates"])
        effective_exposure = lag_exposure_map(exposure_lookup, uniq_dates)

    def _make_factory():
        def _factory(req):
            strategy_kwargs = {
                "target_size": req.target_size,
                "sell_buffer": req.sell_buffer,
                "exit_on_nonpositive": req.exit_on_nonpositive,
                "exit_threshold": req.exit_threshold,
                "strong_buy_threshold": req.strong_buy_threshold,
                "min_edge": req.min_edge,
                "min_edge_tail_ratio": req.min_edge_tail_ratio,
                "stop_half": req.stop_half,
                "stop_full": req.stop_full,
                "occupancy": req.occupancy,
                "rank_universe_lookup": req.rank_universe_lookup,
                "buy_eligible_lookup": req.buy_eligible_lookup,
                "buy_budget_denominator": req.buy_budget_denominator,
                "action_mode": action_mode,
                "exposure_lookup": effective_exposure,
            }
            if strategy_kind == "weighted":
                strat = WeightedVolTargetStrategy(req.adapter, **strategy_kwargs)
            else:
                strat = CashPolicyTargetStrategy(req.adapter, **strategy_kwargs)
            return StrategyBuildResult(
                strategy=strat,
                portfolio_top_n=req.target_size,
                strategy_config_identity={
                    "capacity_arm": arm_name, "action_mode": action_mode,
                    "strategy_kind": strategy_kind,
                },
            )
        return _factory

    params: dict[str, Any] = {
        "target_size": 100,
        "sell_buffer": threshold - 100,
        "buy_eligible_lookup": liq_lookup,
        "buy_budget_denominator": buy_denom,
        "exit_on_nonpositive": bool(arm_spec.get("exit_on_nonpositive", False)),
        "exit_threshold": float(arm_spec.get("exit_threshold", 0.0)),
        "strong_buy_threshold": float(arm_spec.get("strong_buy_threshold", 0.0)),
        "stop_half": arm_spec.get("stop_half"),
        "stop_full": arm_spec.get("stop_full"),
    }
    if action_mode != "baseline" or strategy_kind != "cash":
        params["strategy_factory"] = _make_factory()

    outcome, used_ctx = _run_fold_backtest_custom(
        cache=cache, context=bundle["context"], dummy_pq=dummy_pq, raw_dir=raw_dir,
        initial_capital=initial_capital, cost_resolver=resolver, params=params,
    )
    pb = "raw" if used_ctx is not None else "adjusted_fallback"
    curve = _extract_curve_full(outcome, used_ctx)
    curve["record_periods"] = len(days) - 1
    rec = wfe._record(
        dict(outcome.account_evaluation),
        benchmark_declared=bundle["b_dec"],
        benchmark_actual=bundle["b_act"],
        periods=len(days) - 1,
        semantics=outcome.account_semantics,
        end_state=outcome.end_state,
        target_size=100,
        sell_buffer=threshold - 100,
    )
    row: dict[str, Any] = {
        "total_return": float(rec["total_return"]),
        "annual": float(rec["annual"]),
        "bench_cum": float(bundle["b_dec"]["cumulative"]),
        "bench_ann": float(bundle["b_dec"]["annual"]),
        "excess": float(rec["excess"]),
        "sharpe": float(rec["sharpe"]),
        "mdd": float(rec["max_drawdown"]),
        "turnover": float(rec["turnover"]),
        "stale": int(rec.get("stale_mark_count", 0)),
        "price_basis": pb,
        "pass": bool(rec["total_return"] >= 0.0 and rec["excess"] > 0.0),
        "avg_exposure": float(np.mean(curve["exposure"])) if curve["exposure"] else 0.0,
        "avg_cash_ratio": float(np.mean(curve["cash_ratio"])) if curve["cash_ratio"] else 0.0,
        "avg_n_pos": float(np.mean(curve["n_pos"])) if curve["n_pos"] else 0.0,
    }
    row.update(_execution_stats(outcome.result.trades))
    return row, (curve if save_curve else None)


# ---------------------------------------------------------------------------
# Stage definitions
# ---------------------------------------------------------------------------

def _scenario_specs(scenario_names: list[str] | None) -> dict[str, dict[str, Any]]:
    names = list(STRESS_SCENARIOS.keys()) if scenario_names is None else list(scenario_names)
    for name in names:
        if name not in STRESS_SCENARIOS:
            raise ValueError(f"unknown stress scenario {name!r}; known={sorted(STRESS_SCENARIOS)}")
    return {name: STRESS_SCENARIOS[name] for name in names}


def _arms_for_stage(
    stage: str,
    dual_exposures: dict[str, Any],
    scenarios: list[str] | None = None,
) -> list[dict[str, Any]]:
    arms: list[dict[str, Any]] = []
    base_resolver = build_variant_cost_resolver()
    if stage == "baseline":
        for gtag, _, _ in ALL_GRIDS:
            arms.append({
                "name": f"base__{gtag}", "gtag": gtag, "threshold": int(gtag.split("_t")[1]),
                "action_mode": "baseline", "strategy_kind": "cash", "cost_resolver": base_resolver,
                "initial_capital": DEFAULT_CAPITAL,
            })
        for rname in RAMP_NAMES:
            for gtag, _, _ in ALL_GRIDS:
                arms.append({
                    "name": f"{POLICY_SIGNAL}__{rname}__{gtag}", "gtag": gtag,
                    "threshold": int(gtag.split("_t")[1]), "action_mode": "max_exposure",
                    "strategy_kind": "cash",
                    "exposure_lookup": exposure_lookup_from_raw(dual_exposures[rname][POLICY_SIGNAL]),
                    "cost_resolver": base_resolver, "initial_capital": DEFAULT_CAPITAL,
                    "save_curve": True,
                })
        return arms
    if stage == "weighted":
        for prefix, strategy_kind, denom in (
            ("eq_fixed", "cash", "fixed_nav"),
            ("wvol", "weighted", "fixed_nav"),
        ):
            for rname in RAMP_NAMES:
                for gtag, _, _ in ALL_GRIDS:
                    arms.append({
                        "name": f"{prefix}__{rname}__{gtag}", "gtag": gtag,
                        "threshold": int(gtag.split("_t")[1]), "action_mode": "max_exposure",
                        "strategy_kind": strategy_kind, "buy_budget_denominator": denom,
                        "exposure_lookup": exposure_lookup_from_raw(dual_exposures[rname][POLICY_SIGNAL]),
                        "cost_resolver": base_resolver, "initial_capital": DEFAULT_CAPITAL,
                    })
        return arms
    if stage in ("stress_default", "stress_balanced"):
        ramp = STRESS_DEFAULT_RAMP if stage == "stress_default" else STRESS_BALANCED_RAMP
        for sname, spec in _scenario_specs(scenarios).items():
            resolver = build_variant_cost_resolver(
                addon_side=float(spec["addon_side"]), p_cap=float(spec["p_cap"]),
            )
            for gtag, _, _ in ALL_GRIDS:
                arms.append({
                    "name": f"{sname}__{gtag}", "gtag": gtag,
                    "threshold": int(gtag.split("_t")[1]), "action_mode": "max_exposure",
                    "strategy_kind": "cash",
                    "exposure_lookup": exposure_lookup_from_raw(dual_exposures[ramp][POLICY_SIGNAL]),
                    "cost_resolver": resolver, "initial_capital": float(spec["initial_capital"]),
                    "lag": bool(spec["lag"]),
                })
        return arms
    if stage == "probe":
        arms.append({
            "name": "exp_min__q20_q90_f00__w50_t1000", "gtag": "w50_t1000", "threshold": 1000,
            "action_mode": "max_exposure", "strategy_kind": "cash",
            "exposure_lookup": exposure_lookup_from_raw(dual_exposures[STRESS_DEFAULT_RAMP][POLICY_SIGNAL]),
            "cost_resolver": base_resolver, "initial_capital": DEFAULT_CAPITAL, "save_curve": True,
        })
        return arms
    raise ValueError(f"unknown stage: {stage}")


def _fold_task(task: dict[str, Any]) -> dict[str, Any]:
    fn = task["fn"]
    stage = task["stage"]
    out_dir = Path(task["out_dir"])
    fold_path = out_dir / stage / "folds" / f"{fn}.json"
    if fold_path.exists():
        existing = json.loads(fold_path.read_text(encoding="utf-8"))
        expected = set(task["arm_names"])
        if expected.issubset(existing.get("results", {}).keys()):
            return {"fold": fn, "reused": True, "n_arms": len(existing["results"])}

    t0 = time.perf_counter()
    bundle = _load_fold_bundle(
        fn,
        robust_root=Path(task["robust_root"]),
        panel_dir=Path(task["panel_dir"]),
        raw_dir=task["raw_dir"],
        status_db=task["status_db"],
        index_dir=task["index_dir"],
    )
    dual = json.loads(Path(task["dual_signals"]).read_text(encoding="utf-8"))
    exposures = dual["exposures"][fn]
    arm_specs = _arms_for_stage(stage, exposures, task.get("scenarios"))
    # Rebuild resolver objects inside worker (cannot pickle closures).
    for spec in arm_specs:
        if stage in ("stress_default", "stress_balanced"):
            sname = spec["name"].split("__")[0]
            sc = STRESS_SCENARIOS[sname]
            spec["cost_resolver"] = build_variant_cost_resolver(
                addon_side=float(sc["addon_side"]), p_cap=float(sc["p_cap"]),
            )
        else:
            spec["cost_resolver"] = build_variant_cost_resolver()

    results: dict[str, Any] = {}
    curves: dict[str, Any] = {}
    for spec in arm_specs:
        row, curve = _run_arm_custom(
            fn=fn, bundle=bundle, arm_spec=spec,
            raw_dir=task["raw_dir"], dummy_pq=task["new_parquet"],
            save_curve=bool(spec.get("save_curve", False)),
        )
        results[spec["name"]] = row
        if curve is not None:
            curves[spec["name"]] = curve

    fold_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"fold": fn, "stage": stage, "arms": len(results), "results": results, "curves": curves}
    tmp = fold_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(fold_path)
    del bundle, results, curves
    gc.collect()
    print(f"[cap] {stage} {fn} done ({len(arm_specs)} arms, {time.perf_counter()-t0:.1f}s)", flush=True)
    return {"fold": fn, "reused": False, "n_arms": len(arm_specs), "elapsed": time.perf_counter() - t0}


def _run_stage(args: argparse.Namespace) -> dict[str, Any]:
    stage = args.stage
    if stage == "probe":
        return _run_probe(args)
    out_dir = Path(args.out_dir)
    dual = json.loads(Path(args.dual_signals).read_text(encoding="utf-8"))
    # Validate scenario names and arm construction before any worker starts.
    sample_exposures = dual["exposures"][ALL_FOLDS[0]]
    probe_arms = _arms_for_stage(stage, sample_exposures, args.scenarios)
    arm_names = [a["name"] for a in probe_arms]
    tasks = []
    for fn in ALL_FOLDS:
        tasks.append({
            "stage": stage, "fn": fn, "arm_names": arm_names,
            "out_dir": args.out_dir,
            "robust_root": args.robust_root, "panel_dir": args.panel_dir,
            "raw_dir": args.raw_market_dir, "status_db": args.status_db,
            "index_dir": args.index_dir, "new_parquet": args.new_parquet,
            "dual_signals": args.dual_signals, "scenarios": args.scenarios,
        })
    if args.workers <= 1:
        for task in tasks:
            res = _fold_task(task)
            print(f"[cap] task done: {res}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_fold_task, t) for t in tasks]
            for fut in as_completed(futs):
                print(f"[cap] task done: {fut.result()}", flush=True)
    return _summarize_stage(stage, out_dir, args)


def _run_probe(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    t0 = time.perf_counter()
    stage = "probe"
    fn = args.probe_fold
    dual = json.loads(Path(args.dual_signals).read_text(encoding="utf-8"))
    exposures = dual["exposures"][fn]
    arm_specs = _arms_for_stage(stage, exposures)
    bundle = _load_fold_bundle(
        fn, robust_root=Path(args.robust_root), panel_dir=Path(args.panel_dir),
        raw_dir=args.raw_market_dir, status_db=args.status_db, index_dir=args.index_dir,
    )
    arm = arm_specs[0]
    row, curve = _run_arm_custom(
        fn=fn, bundle=bundle, arm_spec=arm, raw_dir=args.raw_market_dir,
        dummy_pq=args.new_parquet, save_curve=True,
    )
    ref_path = Path(args.dual_folds) / f"{fn}.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8")).get(arm["name"]) if ref_path.exists() else None
    diffs: dict[str, float] = {}
    if ref is not None:
        for key in ("total_return", "annual", "excess", "sharpe", "mdd", "turnover", "avg_exposure", "stale"):
            diffs[key] = abs(float(row[key]) - float(ref[key]))
    assert curve is not None
    orig_metrics = recompute_interest_metrics(
        curve["nav"], curve["cash"], initial_capital=DEFAULT_CAPITAL, annual=0.0,
        annualization_periods=curve["record_periods"],
    )
    corr_metrics = recompute_interest_metrics(
        curve["nav"], curve["cash"], initial_capital=DEFAULT_CAPITAL, annual=CASH_INTEREST_ANNUAL,
        annualization_periods=curve["record_periods"],
    )
    payload = {
        "stage": "probe", "fold": fn, "arm": arm["name"],
        "row": row, "reference": ref, "abs_diff": diffs,
        "curve_points": len(curve["nav"]),
        "interest_orig_check": orig_metrics,
        "interest_corrected": corr_metrics,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe_f1.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("fold", "arm", "abs_diff", "elapsed_sec")}, indent=2))
    if ref is not None and max(diffs.values()) > 1e-12:
        raise AssertionError(f"probe parity mismatch vs {ref_path}: max_diff={max(diffs.values())}")
    return payload


def _summarize_stage(stage: str, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    fold_dir = out_dir / stage / "folds"
    by_fold: dict[str, dict[str, Any]] = {}
    curves_by_fold: dict[str, dict[str, Any]] = {}
    for fn in ALL_FOLDS:
        p = fold_dir / f"{fn}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        by_fold[fn] = data["results"]
        curves_by_fold[fn] = data.get("curves", {})
    if not by_fold:
        print(f"[cap] no fold checkpoints found under {fold_dir}", flush=True)
        return {}
    first_keys = sorted(by_fold[ALL_FOLDS[0]].keys())
    summary: dict[str, Any] = {
        "stage": stage,
        "folds_present": sorted(by_fold.keys()),
        "arms": first_keys,
        "by_fold": by_fold,
    }
    if stage == "baseline":
        parity_diffs: list[float] = []
        mismatches: list[str] = []
        for fn, rows in by_fold.items():
            ref_p = Path(args.dual_folds) / f"{fn}.json"
            if not ref_p.exists():
                continue
            ref = json.loads(ref_p.read_text(encoding="utf-8"))
            for key, row in rows.items():
                if key not in ref:
                    continue
                for field in ("total_return", "annual", "excess", "sharpe", "mdd", "turnover",
                              "avg_exposure", "stale", "pass"):
                    a, b = row.get(field), ref[key].get(field)
                    if isinstance(b, bool) or isinstance(b, str):
                        if a != b:
                            mismatches.append(f"{fn}:{key}:{field}:{a}!={b}")
                    else:
                        parity_diffs.append(abs(float(a) - float(b)))
        summary["parity_vs_dual_radar_max_diff"] = max(parity_diffs) if parity_diffs else None
        summary["parity_mismatches"] = mismatches[:50]
        # Summary metrics by arm and grid, F1..F10 and strict F2..F10.
        f2_10 = tuple(f for f in FOLD_NAMES_V2 if f != "F1")
        grid_f1_10: dict[str, Any] = {}
        grid_f2_10: dict[str, Any] = {}
        for key in first_keys:
            arm_rows = {fn: by_fold[fn][key] for fn in by_fold if key in by_fold[fn]}
            grid_f1_10[key] = _summarize_folds(arm_rows, FOLD_NAMES_V2)
            grid_f2_10[key] = _summarize_folds(arm_rows, f2_10)
        summary["grid_f1_10"] = grid_f1_10
        summary["grid_f2_10"] = grid_f2_10
        # Mean across 4 grids per policy/ramp.
        mean4: dict[str, Any] = {}
        mean4["base"] = _avg_summaries([grid_f1_10[f"base__{g}"] for g, _, _ in ALL_GRIDS])
        for rname in RAMP_NAMES:
            mean4[rname] = _avg_summaries([
                grid_f1_10[f"{POLICY_SIGNAL}__{rname}__{g}"] for g, _, _ in ALL_GRIDS
            ])
        summary["mean4_f1_10"] = mean4
        # Interest recomputation on every saved curve (all 14 folds x 4 grids x ramps + base).
        interest_rows: list[dict[str, Any]] = []
        for fn, curves in curves_by_fold.items():
            for key, curve in curves.items():
                if not curve.get("nav"):
                    continue
                periods = int(curve.get("record_periods", len(curve["nav"]) - 1))
                orig = recompute_interest_metrics(
                    curve["nav"], curve["cash"], initial_capital=DEFAULT_CAPITAL, annual=0.0,
                    annualization_periods=periods,
                )
                corr = recompute_interest_metrics(
                    curve["nav"], curve["cash"], initial_capital=DEFAULT_CAPITAL,
                    annual=CASH_INTEREST_ANNUAL, annualization_periods=periods,
                )
                base_row = by_fold[fn][key]
                interest_rows.append({
                    "fold": fn, "arm": key,
                    "orig_engine": {k: float(base_row[k]) for k in ("total_return", "annual", "mdd", "sharpe")},
                    "orig_recomputed": {k: float(orig[k]) for k in ("total_return", "annual", "mdd", "sharpe")},
                    "corrected": {k: float(corr[k]) for k in ("total_return", "annual", "mdd", "sharpe")},
                    "delta_annual": float(corr["annual"] - orig["annual"]),
                    "delta_total_return": float(corr["total_return"] - orig["total_return"]),
                    "delta_mdd": float(corr["mdd"] - orig["mdd"]),
                    "delta_sharpe": float(corr["sharpe"] - orig["sharpe"]),
                    "total_interest": float(corr["total_interest"]),
                    "avg_cash_ratio": float(base_row["avg_cash_ratio"]),
                })
        summary["interest_rows"] = interest_rows
        (out_dir / "baseline_interest_rows.json").write_text(
            json.dumps(interest_rows, indent=1), encoding="utf-8",
        )
    elif stage == "weighted":
        f2_10 = tuple(f for f in FOLD_NAMES_V2 if f != "F1")
        grid_f1_10 = {}
        grid_f2_10 = {}
        for key in first_keys:
            arm_rows = {fn: by_fold[fn][key] for fn in by_fold if key in by_fold[fn]}
            grid_f1_10[key] = _summarize_folds(arm_rows, FOLD_NAMES_V2)
            grid_f2_10[key] = _summarize_folds(arm_rows, f2_10)
        summary["grid_f1_10"] = grid_f1_10
        summary["grid_f2_10"] = grid_f2_10
        mean12: dict[str, Any] = {}
        for prefix in ("eq_fixed", "wvol"):
            items = [
                grid_f1_10[f"{prefix}__{r}__{g}"]
                for r in RAMP_NAMES for g, _, _ in ALL_GRIDS
            ]
            mean12[prefix] = _avg_summaries(items)
        summary["mean12_f1_10"] = mean12
        base_summary_path = out_dir / "baseline" / "summary.json"
        if base_summary_path.exists():
            base_sum = json.loads(base_summary_path.read_text(encoding="utf-8"))
            summary["baseline_mean4_f1_10"] = base_sum.get("mean4_f1_10")
    else:
        f2_10 = tuple(f for f in FOLD_NAMES_V2 if f != "F1")
        grid_f1_10 = {}
        grid_f2_10 = {}
        for key in first_keys:
            arm_rows = {fn: by_fold[fn][key] for fn in by_fold if key in by_fold[fn]}
            grid_f1_10[key] = _summarize_folds(arm_rows, FOLD_NAMES_V2)
            grid_f2_10[key] = _summarize_folds(arm_rows, f2_10)
        summary["grid_f1_10"] = grid_f1_10
        summary["grid_f2_10"] = grid_f2_10
        by_scenario: dict[str, Any] = {}
        for key in first_keys:
            sname = key.split("__")[0]
            by_scenario.setdefault(sname, []).append(key)
        scen_summary: dict[str, Any] = {}
        for sname, keys in by_scenario.items():
            scen_summary[sname] = _avg_summaries([grid_f1_10[k] for k in keys])
        summary["scenario_summary_f1_10"] = scen_summary
        summary["scenarios"] = (
            STRESS_SCENARIOS if args.scenarios is None
            else {k: STRESS_SCENARIOS[k] for k in args.scenarios}
        )
    summary_path = out_dir / stage / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[cap] wrote {summary_path}", flush=True)
    if stage == "baseline":
        print(
            f"[cap] baseline parity max_diff={summary.get('parity_vs_dual_radar_max_diff')} "
            f"mismatches={len(summary.get('parity_mismatches', []))}",
            flush=True,
        )
        for name, s in summary["mean4_f1_10"].items():
            print(
                f"  {name:14s} pass={s['pass']:.2f} ann={s['ann']*100:+.1f}% "
                f"mdd={s['mdd']*100:.1f}% sh={s['sharpe']:+.2f} exp={s['exp']*100:.1f}%",
                flush=True,
            )
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Capacity / execution / cash-interest / vol-weight research backtest")
    p.add_argument(
        "--stage", choices=("probe", "baseline", "weighted", "stress_default", "stress_balanced"),
        default="probe",
    )
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--robust-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--dual-signals", default=DEFAULT_DUAL_SIGNALS)
    p.add_argument("--dual-folds", default=DEFAULT_DUAL_FOLDS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--probe-fold", default="F1")
    p.add_argument("--scenarios", default=None, help="comma-separated stress scenario names")
    args = p.parse_args()
    if args.scenarios:
        args.scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    if args.workers < 1:
        raise ValueError("workers must be >= 1")
    _run_stage(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
