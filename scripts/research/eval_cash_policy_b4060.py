"""Cash & exposure policy evaluation for B4060_p10 across 14 windows.

Evaluates whether B4060_p10 (5,215 stocks, 170-col PIT XGBoost blend) benefits
from explicit cash/exposure rules or trained cash-timing / stock-level auxiliary
heads while keeping the B_40exp_60hy cross-sectional ranking core intact.

Stages:
  - ``tier0``   : Build daily feature panel (2,788 dates), reproduce
                  B4060_p10_t1000 / t1200 via real ``backtest-core``, run
                  loss/drawdown attribution, ex-post oracle upper bounds, and
                  causal predictability audit.
  - ``tier1``   : Test rule-based risk switches (stop_half/full,
                  exit_on_nonpositive / strong_buy controls reflecting centered
                  rank scores, HS300 MA20/60/120, breadth/vol train-end
                  quantiles, own-NAV drawdown cooldown) via real backtests.
  - ``tier2ac`` : Train strictly walkforward (``guard=11``) daily market /
                  portfolio timing meta-models (Tier 2A) and crash-risk gates
                  (Tier 2C) on CPU and backtest hard/soft actions.
  - ``tier2b``  : Train decoupled stock-level auxiliary heads ``P(y10 > 0)`` and
                  ``P(y10 < -0.10)`` as buy filters (``pre_filter`` /
                  ``fixed_nav``) without altering B_40exp_60hy ranking.
  - ``thr1200`` : Re-run top candidate arms from Tiers 1 & 2 at ``thr=1200``.

This module lives strictly under ``scripts/research/`` and does NOT modify
``config/defaults.py``, ``train.py``, or ``backtest/cnn_adapter/`` defaults.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from backtest_core.contracts import OrderIntent, Side
from backtest_core.contracts.protocols import AccountView, MarketView
from backtest_core.contracts.validation import ensure_calendar_date, ensure_tz_aware
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from backtest.cnn_adapter.runner import StrategyBuildRequest, StrategyBuildResult
from backtest.cnn_adapter.target_strategy import _MAX_HOLDINGS, CnnTargetOrderStrategy
from scripts.research import walkforward_eval as wfe
from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_b4060_pit import (
    ALL_FOLDS,
    DEFAULT_INDEX_DIR,
    DEFAULT_NEW_PARQUET,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    _get_fold,
    _safe_slice,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_PANEL_DIR = "D:/code/cnn_full_20260905/cnn/tmp/new_data_20261226/panel_cache"
DEFAULT_PREDS_ROOT = "D:/code/cnn_full_20260905/cnn/logs"
DEFAULT_AUDIT_JSON = "D:/code/cnn_full_20260905/cnn/logs/audit_B4060_p10_1000/audit_p10.json"
DEFAULT_OUT_DIR = "logs/cash_policy_20261226"
TAX_POLICY = "cash_dividend_20pct_stress"
MIN_AMT_PCT = 0.10
MIN_PRICE = 2.0
HORIZON_DAYS = 10
GUARD_DAYS = 11

R_CASH_ANN = 0.011
R_CASH_10D = (1.0 + R_CASH_ANN) ** (10.0 / 242.0) - 1.0
R_HURDLE_10D = R_CASH_10D + 0.0025

MKT_COLS_F71 = [
    "mkt_breadth_up",
    "mkt_breadth_ma20",
    "mkt_dispersion",
    "mkt_mom_5d",
    "mkt_mom_10d",
    "mkt_mom_20d",
    "mkt_vol_20d",
    "mkt_turnover",
    "mkt_limit_up",
    "mkt_limit_down",
    "mkt_skew",
]

DAILY_BASE_FEATURES = [
    *MKT_COLS_F71,
    "mkt_breadth_ma60",
    "hs300_ret_5d",
    "hs300_ret_10d",
    "hs300_ret_20d",
    "hs300_ret_60d",
    "hs300_vs_ma20",
    "hs300_vs_ma60",
    "hs300_vs_ma120",
    "hs300_vol_20d",
    "cs_log_amt_20d_med",
    "cs_log_amt_20d_p10",
    "cs_turnover_20d_med",
    "cs_down_vol_20d_med",
    "cs_skew_ret_20d_med",
    "cs_pit_ep_med",
    "cs_pit_bm_med",
    "cs_pit_roe_med",
    "cs_pit_np_yoy_med",
    "p10ew_past_5d",
    "p10ew_past_10d",
    "p10ew_past_20d",
    "p10ew_vol_20d",
    "p10ew_dd_60d",
]

DAILY_PORTFOLIO_EXTRA_FEATURES = [
    "e3_e6_corr",
    "e3_e6_top100_jaccard",
    "top100_past_5d",
    "top100_past_10d",
    "top100_past_20d",
    "top100_vol_20d",
    "top100_dd_60d",
]


class CashPolicyTargetStrategy(CnnTargetOrderStrategy):
    """Causal cash/exposure overlay wrapping ``CnnTargetOrderStrategy``.

    Reads positions, cash, locks, and NAV solely from ``AccountView`` (no
    shadow positions/cash ledger). When ``dd_threshold`` is enabled, tracks only
    the running scalar ``peak_nav`` and integer ``cooldown_left`` observed from
    ``account.nav`` on prior/current signal dates (strictly causal).
    """

    def __init__(
        self,
        *args: Any,
        action_mode: str = "baseline",
        exposure_lookup: Mapping[_date, float] | Callable[[_date], float] | None = None,
        trim_deadband: float = 0.05,
        dd_threshold: float | None = None,
        dd_cooldown: int = 10,
        dd_action: str = "half",
        dd_recovery: str = "reset",
        dd_rebound_frac: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if action_mode not in (
            "baseline",
            "pause_buy",
            "max_exposure",
            "nav_drawdown",
            "dd_stack",
        ):
            raise ValueError(f"Unsupported action_mode: {action_mode!r}")
        if dd_action not in ("pause", "half", "flat"):
            raise ValueError(f"Unsupported dd_action: {dd_action!r}")
        if dd_recovery not in ("reset", "rebound"):
            raise ValueError(f"Unsupported dd_recovery: {dd_recovery!r}")
        if not (0.0 <= float(dd_rebound_frac) <= 1.0):
            raise ValueError(f"dd_rebound_frac must be in [0, 1], got {dd_rebound_frac!r}")
        self._action_mode = action_mode
        self._exposure_lookup = exposure_lookup
        self._trim_deadband = float(trim_deadband)
        self._dd_threshold = dd_threshold
        self._dd_cooldown = int(dd_cooldown)
        self._dd_action = dd_action
        self._dd_recovery = dd_recovery
        self._dd_rebound_frac = float(dd_rebound_frac)
        self._peak_nav = 0.0
        self._cooldown_left = 0
        self._dd_defending = False
        self._dd_trough_nav = 0.0
        self._dd_defense_peak = 0.0

    def _lookup_exposure(self, trading_date: _date) -> float:
        if self._exposure_lookup is None:
            return 1.0
        if isinstance(self._exposure_lookup, Mapping):
            raw = self._exposure_lookup.get(trading_date, 1.0)
        else:
            raw = self._exposure_lookup(trading_date)
        exp = float(raw)
        if not math.isfinite(exp):
            exp = 1.0
        return min(1.0, max(0.0, exp))

    def _rebound_satisfied(self, nav: float) -> bool:
        target = self._dd_trough_nav + self._dd_rebound_frac * (
            self._dd_defense_peak - self._dd_trough_nav
        )
        return nav >= target - 1e-12

    def _update_dd_stack(self, nav: float) -> bool:
        """Causal drawdown state machine for ``dd_stack`` (reads ``nav`` only).

        Returns True when the defensive action applies on this signal date.
        State starts fresh per fold (first observed NAV becomes the peak).
        ``reset`` reproduces the legacy ``nav_drawdown`` timing exactly;
        ``rebound`` requires NAV to recover ``dd_rebound_frac`` of the
        trigger-peak-to-trough drawdown after cooldown expiry.
        """
        if not self._dd_defending:
            if nav > self._peak_nav:
                self._peak_nav = nav
            dd = (1.0 - nav / self._peak_nav) if self._peak_nav > 0.0 else 0.0
            if self._dd_threshold is not None and dd > self._dd_threshold:
                self._dd_defending = True
                self._dd_trough_nav = nav
                self._dd_defense_peak = self._peak_nav
                self._cooldown_left = max(self._dd_cooldown - 1, 0)
                if self._dd_recovery == "reset" and self._cooldown_left == 0:
                    self._peak_nav = nav
                    self._dd_defending = False
                return True
            return False
        if nav < self._dd_trough_nav:
            self._dd_trough_nav = nav
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            if self._cooldown_left == 0 and self._dd_recovery == "reset":
                self._peak_nav = nav
                self._dd_defending = False
            elif (
                self._cooldown_left == 0
                and self._dd_recovery == "rebound"
                and self._rebound_satisfied(nav)
            ):
                self._peak_nav = nav
                self._dd_defending = False
            return True
        # Cooldown finished; only reachable for rebound recovery wait.
        if self._dd_recovery == "rebound" and self._rebound_satisfied(nav):
            self._peak_nav = nav
            self._dd_defending = False
            return False
        return True

    def _target_exposure(self, trading_date: _date, account: AccountView) -> tuple[str, float]:
        if self._action_mode == "baseline":
            return "baseline", 1.0
        if self._action_mode == "dd_stack":
            nav = float(account.nav)
            defending = self._update_dd_stack(nav)
            ramp = self._lookup_exposure(trading_date)
            if defending:
                if self._dd_action == "pause":
                    if ramp <= 0.0:
                        return "max_exposure", 0.0
                    if ramp < 1.0:
                        return "pause_trim", ramp
                    return "pause_buy", 0.0
                if self._dd_action == "flat":
                    return "max_exposure", 0.0
                return "max_exposure", min(0.5, ramp)
            if ramp >= 1.0:
                return "baseline", 1.0
            return "max_exposure", ramp
        if self._action_mode == "nav_drawdown":
            nav = float(account.nav)
            if nav > self._peak_nav:
                self._peak_nav = nav
            if self._cooldown_left > 0:
                self._cooldown_left -= 1
                if self._cooldown_left == 0:
                    # Reset reference peak after serving cooldown so flat/half
                    # stops can re-enter instead of locking permanently.
                    self._peak_nav = nav
                if self._dd_action == "pause":
                    return "pause_buy", 0.0
                return "max_exposure", 0.0 if self._dd_action == "flat" else 0.5
            dd = (1.0 - nav / self._peak_nav) if self._peak_nav > 0.0 else 0.0
            if self._dd_threshold is not None and dd > self._dd_threshold:
                self._cooldown_left = max(self._dd_cooldown - 1, 0)
                if self._cooldown_left == 0:
                    self._peak_nav = nav
                if self._dd_action == "pause":
                    return "pause_buy", 0.0
                return "max_exposure", 0.0 if self._dd_action == "flat" else 0.5
            return "baseline", 1.0
        if self._exposure_lookup is None:
            return "baseline", 1.0
        if isinstance(self._exposure_lookup, Mapping):
            raw = self._exposure_lookup.get(trading_date, 1.0)
        else:
            raw = self._exposure_lookup(trading_date)
        exp = float(raw)
        if not math.isfinite(exp):
            exp = 1.0
        exp = min(1.0, max(0.0, exp))
        if self._action_mode == "pause_buy":
            return ("pause_buy", 0.0) if exp < 1.0 else ("baseline", 1.0)
        return ("baseline", 1.0) if exp >= 1.0 else ("max_exposure", exp)

    def _buy_orders_capped(
        self,
        account: AccountView,
        buy_band: Sequence[str],
        exp_map: dict[str, float],
        buy_eligible: frozenset[str] | None,
        *,
        target_exp: float,
        headroom: float,
    ) -> tuple[list[OrderIntent], int, int, int]:
        candidates: list[str] = []
        pre_filter_candidates: list[str] = []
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
            pre_filter_candidates.append(code)
            if buy_eligible is not None and code not in buy_eligible:
                continue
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
        orders = [OrderIntent(instrument_id=code, side=Side.BUY, cash_amount=budget) for code in candidates]
        return orders, skipped_strong_buy, skipped_min_edge, excluded_by_universe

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

        mode, target_exp = self._target_exposure(trading_date, account)
        rank_universe = self._resolve_opt(self._rank_universe_lookup, trading_date)
        buy_eligible = self._resolve_opt(self._buy_eligible_lookup, trading_date)
        ranked_pairs, order_list, rank_map, exp_map = self._adapter._ranked_cross_section(trading_date)
        if rank_universe is not None:
            filtered = tuple(item for item in ranked_pairs if item[0] in rank_universe)
            order_list = tuple(code for code, _ in filtered)
            rank_map = {code: pos + 1 for pos, code in enumerate(order_list)}
            exp_map = dict(filtered)
        buy_band = order_list[: self._target_size]

        if mode in ("max_exposure", "pause_trim") and target_exp <= 0.0:
            sells = [
                OrderIntent(instrument_id=code, side=Side.SELL, shares=int(account.positions[code].shares))
                for code in sorted(account.positions)
                if int(account.positions[code].shares) > 0
            ]
            self._sell_order_count += len(sells)
            return tuple(sells)

        sells = self._sell_orders(account, rank_map, exp_map)

        if mode == "pause_buy":
            self._sell_order_count += len(sells)
            return tuple(sells)

        if mode in ("max_exposure", "pause_trim") and target_exp < 1.0:
            sell_map = {o.instrument_id: int(o.shares) for o in sells}
            locked = account.locked if isinstance(account.locked, dict) else {}
            pos_px: dict[str, float] = {}
            rem_shares: dict[str, int] = {}
            est_keep_mv = 0.0
            for code, pos in sorted(account.positions.items()):
                held = int(pos.shares)
                rem = held - sell_map.get(code, 0)
                if rem <= 0:
                    continue
                px = 0.0
                if pos.price is not None and float(pos.price) > 0.0:
                    px = float(pos.price)
                elif pos.market_value is not None and held > 0 and float(pos.market_value) > 0.0:
                    px = float(pos.market_value) / held
                if px > 0.0 and math.isfinite(px):
                    pos_px[code] = px
                    rem_shares[code] = rem
                    est_keep_mv += rem * px
            nav = float(account.nav)
            target_mv = target_exp * nav
            if est_keep_mv > target_mv * (1.0 + self._trim_deadband) and est_keep_mv > 0.0:
                frac = min(1.0, (est_keep_mv - target_mv) / est_keep_mv)
                for code, rem in rem_shares.items():
                    already = sell_map.get(code, 0)
                    held = int(account.positions[code].shares)
                    sellable = max(0, held - int(locked.get(code, 0) or 0) - already)
                    lot_trim = int(round((rem * frac) / 100.0)) * 100
                    if rem - lot_trim < 100 and sellable >= rem:
                        lot_trim = rem
                    add_sell = min(sellable, lot_trim)
                    if add_sell > 0:
                        sell_map[code] = already + add_sell
                merged_sells = [
                    OrderIntent(instrument_id=code, side=Side.SELL, shares=shares)
                    for code, shares in sorted(sell_map.items())
                    if shares > 0
                ]
                self._sell_order_count += len(merged_sells)
                return tuple(merged_sells)
            if mode == "pause_trim":
                self._sell_order_count += len(sells)
                return tuple(sells)
            buys, skip_sb, skip_me, skip_u = self._buy_orders_capped(
                account,
                buy_band,
                exp_map,
                buy_eligible,
                target_exp=target_exp,
                headroom=max(0.0, target_mv - est_keep_mv),
            )
            self._sell_order_count += len(sells)
            self._buy_order_count += len(buys)
            self._skipped_strong_buy_count += skip_sb
            self._skipped_min_edge_count += skip_me
            self._skipped_universe_count += skip_u
            return (*sells, *buys)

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


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    ok = np.isfinite(y_true) & np.isfinite(scores)
    yt = y_true[ok]
    sc = scores[ok]
    if len(yt) < 10 or len(np.unique(yt)) < 2:
        return float("nan")
    return float(roc_auc_score(yt, sc))


def _safe_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    ok = np.isfinite(y_true) & np.isfinite(probs)
    if ok.sum() < 10:
        return float("nan")
    return float(brier_score_loss(y_true[ok], np.clip(probs[ok], 0.0, 1.0)))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10 or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
        return float("nan")
    val = float(spearmanr(x[ok], y[ok])[0])
    return val if math.isfinite(val) else float("nan")


def _extract_curve(outcome: Any, context: Any) -> dict[str, Any]:
    snaps = outcome.result.account_snapshots
    if context is not None:
        start_after = context.calendar[0]
        end_at = context.evaluation_end
        main_snaps = [s for s in snaps if start_after < s.date <= end_at]
    else:
        main_snaps = list(snaps)
    dates: list[str] = []
    navs: list[float] = []
    cash_ratios: list[float] = []
    exposures: list[float] = []
    n_pos_list: list[int] = []
    for s in main_snaps:
        nav = float(s.nav)
        pos_mv = sum(
            float(p.market_value) if p.market_value is not None else float(p.shares) * float(p.price or 0.0)
            for p in s.positions.values()
            if int(p.shares) > 0
        )
        n_pos = sum(1 for p in s.positions.values() if int(p.shares) > 0)
        dates.append(s.date.isoformat())
        navs.append(nav)
        cash_ratios.append(float(s.cash) / nav if nav > 0.0 else 0.0)
        exposures.append(pos_mv / nav if nav > 0.0 else 0.0)
        n_pos_list.append(n_pos)
    return {
        "dates": dates,
        "nav": navs,
        "cash_ratio": cash_ratios,
        "exposure": exposures,
        "n_pos": n_pos_list,
    }


def _run_arm_on_fold(
    *,
    cache: dict[str, Any],
    context: Any,
    dummy_pq: str,
    raw_market_dir: str,
    b_dec: dict[str, Any],
    b_act: dict[str, Any],
    n_days: int,
    liq_lookup: Callable[[_date], frozenset[str]],
    arm_spec: dict[str, Any],
    return_curve: bool = False,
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
    dd_threshold = arm_spec.get("dd_threshold")
    dd_cooldown = int(arm_spec.get("dd_cooldown", 10))
    dd_action = str(arm_spec.get("dd_action", "half"))
    dd_recovery = str(arm_spec.get("dd_recovery", "reset"))
    dd_rebound_frac = float(arm_spec.get("dd_rebound_frac", 0.5))
    arm_name = str(arm_spec["name"])

    def _make_strategy(req: StrategyBuildRequest) -> StrategyBuildResult:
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
            dd_threshold=dd_threshold,
            dd_cooldown=dd_cooldown,
            dd_action=dd_action,
            dd_recovery=dd_recovery,
            dd_rebound_frac=dd_rebound_frac,
        )
        return StrategyBuildResult(
            strategy=strat,
            portfolio_top_n=req.target_size,
            strategy_config_identity={"cash_policy_arm": arm_name, "action_mode": action_mode},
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

    # Reuse walkforward_eval's fold context caches directly via run_cnn_backtest.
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
    out: dict[str, Any] = {
        "total_return": float(rec["total_return"]),
        "annual": float(rec["annual"]),
        "bench_cum": float(b_dec["cumulative"]),
        "bench_ann": float(b_dec["annual"]),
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
        "pct_days_low_exp": float(np.mean(np.asarray(curve["exposure"]) < 0.6)) if curve["exposure"] else 0.0,
        "pct_days_flat": float(np.mean(np.asarray(curve["exposure"]) < 0.05)) if curve["exposure"] else 0.0,
    }
    if return_curve:
        out["curve"] = curve
    return out


def _build_liq_map(
    panel_dir: Path,
    meta: dict[str, Any],
    dates_all: np.ndarray,
    codes_all: np.ndarray,
    start_day: str,
    end_day: str,
) -> dict[_date, frozenset[str]]:
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_pr = meta["extra_cols"].index("log_raw_price")
    j0 = int(np.searchsorted(dates_all, np.datetime64(start_day, "D"), side="left"))
    j1 = int(np.searchsorted(dates_all, np.datetime64(end_day, "D"), side="right"))
    amt_pct = np.asarray(x_ext_m[j0:j1, i_amt], dtype=np.float64)
    pr_val = np.exp(np.asarray(x_ext_m[j0:j1, i_pr], dtype=np.float64))
    ok = (amt_pct >= MIN_AMT_PCT) & (pr_val >= MIN_PRICE)
    allowed: dict[_date, set[str]] = {}
    d_slice = np.asarray(dates_all[j0:j1]).astype(str)
    c_slice = np.asarray(codes_all[j0:j1]).astype(str)
    for ds, code, flag in zip(d_slice, c_slice, ok, strict=True):
        if flag:
            allowed.setdefault(_date.fromisoformat(ds), set()).add(code)
    return {k: frozenset(v) for k, v in allowed.items()}


def _build_fold_context_bundle(
    fn: str,
    panel_dir: Path,
    preds_root: Path,
    raw_dir: str,
    status_db: str,
    index_dir: str,
    dummy_pq: str,
    *,
    force_fallback: bool = False,
) -> dict[str, Any]:
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates_all = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes_all = np.load(panel_dir / "codes.npy", mmap_mode="r")
    fold = _get_fold(fn, "expanding")
    npz_path = preds_root / "exp_blend_20261226" / "preds" / "B_40exp_60hy" / f"{fn}.npz"
    db = np.load(npz_path, allow_pickle=True)
    cache, days = slice_window(
        {k: db[k] for k in ("exp_ret", "true_ret", "dates", "codes")},
        fold.test_start,
        fold.test_end,
    )
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    context = None
    if not force_fallback:
        context = wfe.build_fold_execution_context(
            cache,
            fold_name=fn,
            index_dates=idx_d,
            raw_market_dir=raw_dir,
            status_db=status_db,
            st_policy="roster",
            corporate_actions=True,
            dividend_tax_policy=TAX_POLICY,
        )
    liq_map = _build_liq_map(panel_dir, meta, dates_all, codes_all, str(days[0]), str(days[-1]))
    return {
        "fold": fold,
        "cache": cache,
        "days": days,
        "idx_d": idx_d,
        "idx_c": idx_c,
        "b_dec": b_dec,
        "b_act": b_act,
        "context": context,
        "liq_map": liq_map,
        "dummy_pq": dummy_pq,
        "raw_market_dir": raw_dir,
    }


def _summarize_vs_baseline(
    arm_results: dict[str, dict[str, Any]],
    base_results: dict[str, dict[str, Any]],
    folds: Sequence[str] = FOLD_NAMES_V2,
) -> dict[str, Any]:
    rows = [arm_results[f] for f in folds if f in arm_results]
    b_rows = [base_results[f] for f in folds if f in base_results]
    if not rows or not b_rows:
        return {}
    n_pass = sum(int(r["pass"]) for r in rows)
    b_pass = sum(int(r["pass"]) for r in b_rows)
    n_pe = sum(int(r["excess"] > 0.0) for r in rows)
    b_pe = sum(int(r["excess"] > 0.0) for r in b_rows)
    med_ann = float(np.median([r["annual"] for r in rows]))
    b_med_ann = float(np.median([r["annual"] for r in b_rows]))
    med_exc = float(np.median([r["excess"] for r in rows]))
    b_med_exc = float(np.median([r["excess"] for r in b_rows]))
    med_mdd = float(np.median([r["mdd"] for r in rows]))
    b_med_mdd = float(np.median([r["mdd"] for r in b_rows]))
    med_sh = float(np.median([r["sharpe"] for r in rows]))
    b_med_sh = float(np.median([r["sharpe"] for r in b_rows]))
    cum_deltas = {f: arm_results[f]["total_return"] - base_results[f]["total_return"] for f in folds if f in arm_results and f in base_results}
    sum_delta = float(sum(cum_deltas.values()))
    sum_delta_ex_f2f3 = float(sum(v for k, v in cum_deltas.items() if k not in ("F2", "F3")))
    sum_delta_ex_f7 = float(sum(v for k, v in cum_deltas.items() if k != "F7"))
    comp_arm = float(np.prod([1.0 + arm_results[f]["total_return"] for f in folds if f in arm_results]) - 1.0)
    comp_base = float(np.prod([1.0 + base_results[f]["total_return"] for f in folds if f in base_results]) - 1.0)
    ex_f2f3_folds = [f for f in folds if f not in ("F2", "F3") and f in arm_results and f in base_results]
    comp_ex_f2f3_arm = float(np.prod([1.0 + arm_results[f]["total_return"] for f in ex_f2f3_folds]) - 1.0)
    comp_ex_f2f3_base = float(np.prod([1.0 + base_results[f]["total_return"] for f in ex_f2f3_folds]) - 1.0)
    return {
        "n_folds": len(rows),
        "pass": n_pass,
        "d_pass": n_pass - b_pass,
        "pass_map": "".join("P" if arm_results[f]["pass"] else "." for f in folds if f in arm_results),
        "pos_exc": n_pe,
        "d_pos_exc": n_pe - b_pe,
        "med_ann": med_ann,
        "d_med_ann": med_ann - b_med_ann,
        "med_exc": med_exc,
        "d_med_exc": med_exc - b_med_exc,
        "med_mdd": med_mdd,
        "d_med_mdd": med_mdd - b_med_mdd,
        "med_sharpe": med_sh,
        "d_med_sharpe": med_sh - b_med_sh,
        "comp_return": comp_arm,
        "d_comp_return": comp_arm - comp_base,
        "comp_ex_f2f3": comp_ex_f2f3_arm,
        "d_comp_ex_f2f3": comp_ex_f2f3_arm - comp_ex_f2f3_base,
        "sum_delta_cum": sum_delta,
        "sum_delta_ex_f2f3": sum_delta_ex_f2f3,
        "sum_delta_ex_f7": sum_delta_ex_f7,
        "avg_exposure": float(np.mean([r["avg_exposure"] for r in rows])),
        "avg_cash_ratio": float(np.mean([r["avg_cash_ratio"] for r in rows])),
        "stale": int(sum(r["stale"] for r in rows)),
        "extra_folds": {
            fn: {
                "cum": arm_results[fn]["total_return"],
                "d_cum": arm_results[fn]["total_return"] - base_results[fn]["total_return"],
                "mdd": arm_results[fn]["mdd"],
                "d_mdd": arm_results[fn]["mdd"] - base_results[fn]["mdd"],
                "pass": arm_results[fn]["pass"],
                "exp": arm_results[fn]["avg_exposure"],
            }
            for fn in ("F11", "F12", "F13_POST", "OOD_1M")
            if fn in arm_results and fn in base_results
        },
    }


def _load_daily_panel(out_dir: Path, panel_dir: Path, preds_root: Path, index_dir: str) -> pd.DataFrame:
    cache_path = out_dir / "daily_panel.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    t0 = time.perf_counter()
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates_all = np.load(panel_dir / "dates.npy")
    codes_all = np.load(panel_dir / "codes.npy")
    x71_m = np.load(panel_dir / "X_f71.npy", mmap_mode="r")
    xext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    xpit_m = np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")
    y10_m = np.load(panel_dir / "y10.npy", mmap_mode="r")

    mkt_idx = [meta["f71_cols"].index(c) for c in MKT_COLS_F71]
    i_b60 = meta["extra_cols"].index("mkt_breadth_ma60")
    i_ret1 = meta["extra_cols"].index("ret_1d")
    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_lamt = meta["extra_cols"].index("log_amt_20d")
    i_lpr = meta["extra_cols"].index("log_raw_price")
    i_to = meta["extra_cols"].index("turnover_20d")
    i_dv = meta["extra_cols"].index("down_vol_20d")
    i_sk = meta["extra_cols"].index("skew_ret_20d")
    i_ep = meta["pit_cols"].index("pit_ep")
    i_bm = meta["pit_cols"].index("pit_bm")
    i_roe = meta["pit_cols"].index("pit_roe_ann")
    i_npy = meta["pit_cols"].index("pit_np_yoy")

    uniq_dates, starts = np.unique(dates_all, return_index=True)
    ends = np.append(starts[1:], len(dates_all))

    rows: list[dict[str, Any]] = []
    # Also keep realized p10 daily ret_1d per day and date-level code mapping later.
    chunk_days = 180
    for c0 in range(0, len(uniq_dates), chunk_days):
        c1 = min(len(uniq_dates), c0 + chunk_days)
        r0 = int(starts[c0])
        r1 = int(ends[c1 - 1])
        x71_c = np.asarray(x71_m[r0:r1, mkt_idx], dtype=np.float64)
        ext_cols = [i_b60, i_ret1, i_amt, i_lamt, i_lpr, i_to, i_dv, i_sk]
        xext_c = np.asarray(xext_m[r0:r1, ext_cols], dtype=np.float64)
        pit_cols = [i_ep, i_bm, i_roe, i_npy]
        xpit_c = np.asarray(xpit_m[r0:r1, pit_cols], dtype=np.float64)
        y10_c = np.asarray(y10_m[r0:r1], dtype=np.float64)

        for k in range(c0, c1):
            a = int(starts[k]) - r0
            b = int(ends[k]) - r0
            rec: dict[str, Any] = {"date": pd.Timestamp(uniq_dates[k]).strftime("%Y-%m-%d")}
            for j, cname in enumerate(MKT_COLS_F71):
                rec[cname] = float(x71_c[a, j])
            rec["mkt_breadth_ma60"] = float(xext_c[a, 0])
            ret1 = xext_c[a:b, 1]
            amt_pct = xext_c[a:b, 2]
            lamt = xext_c[a:b, 3]
            pr = np.exp(xext_c[a:b, 4])
            to20 = xext_c[a:b, 5]
            dv20 = xext_c[a:b, 6]
            sk20 = xext_c[a:b, 7]
            y10_d = y10_c[a:b]
            p10 = (amt_pct >= MIN_AMT_PCT) & (pr >= MIN_PRICE)
            ok_r = p10 & np.isfinite(ret1)
            ok_y = p10 & np.isfinite(y10_d)
            rec["n_total"] = b - a
            rec["n_p10"] = int(p10.sum())
            rec["p10ew_ret_1d"] = float(np.mean(ret1[ok_r])) if ok_r.any() else float("nan")
            rec["y_p10ew_10d"] = float(np.mean(y10_d[ok_y])) if ok_y.any() else float("nan")
            rec["y_allew_10d"] = float(np.nanmean(y10_d)) if np.isfinite(y10_d).any() else float("nan")
            rec["cs_log_amt_20d_med"] = float(np.nanmedian(lamt))
            rec["cs_log_amt_20d_p10"] = float(np.nanpercentile(lamt[np.isfinite(lamt)], 10))
            rec["cs_turnover_20d_med"] = float(np.nanmedian(to20))
            rec["cs_down_vol_20d_med"] = float(np.nanmedian(dv20))
            rec["cs_skew_ret_20d_med"] = float(np.nanmedian(sk20))
            rec["cs_pit_ep_med"] = float(np.nanmedian(xpit_c[a:b, 0]))
            rec["cs_pit_bm_med"] = float(np.nanmedian(xpit_c[a:b, 1]))
            rec["cs_pit_roe_med"] = float(np.nanmedian(xpit_c[a:b, 2]))
            rec["cs_pit_np_yoy_med"] = float(np.nanmedian(xpit_c[a:b, 3]))
            rows.append(rec)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    # Strictly causal realized p10 equal-weight index (close-to-close from ret_1d).
    r_ew = df["p10ew_ret_1d"].fillna(0.0).to_numpy()
    ew_nav = np.cumprod(1.0 + np.clip(r_ew, -0.30, 0.30))
    ew_s = pd.Series(ew_nav)
    df["p10ew_past_5d"] = ew_s.pct_change(5)
    df["p10ew_past_10d"] = ew_s.pct_change(10)
    df["p10ew_past_20d"] = ew_s.pct_change(20)
    df["p10ew_vol_20d"] = pd.Series(r_ew).rolling(20, min_periods=10).std() * math.sqrt(252.0)
    df["p10ew_dd_60d"] = ew_s / ew_s.rolling(60, min_periods=10).max() - 1.0

    # HS300 features & future 10d target aligned with y10 (open[t+11]/open[t+1]-1 proxy via close[t+11]/close[t+1]-1).
    import pyarrow.parquet as pq

    idx_path = Path(index_dir) / f"{DEFAULT_BENCHMARK}.parquet"
    tbl = pq.read_table(idx_path, columns=["kline_time", "open", "close"])
    idf = pd.DataFrame(
        {
            "date": pd.to_datetime(tbl.column("kline_time").to_numpy()).strftime("%Y-%m-%d"),
            "hs300_open": np.asarray(tbl.column("open").to_numpy(), dtype=np.float64),
            "hs300_close": np.asarray(tbl.column("close").to_numpy(), dtype=np.float64),
        }
    ).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    idf["hs300_ret_1d"] = idf["hs300_close"].pct_change(1)
    idf["hs300_ret_5d"] = idf["hs300_close"].pct_change(5)
    idf["hs300_ret_10d"] = idf["hs300_close"].pct_change(10)
    idf["hs300_ret_20d"] = idf["hs300_close"].pct_change(20)
    idf["hs300_ret_60d"] = idf["hs300_close"].pct_change(60)
    for w in (20, 60, 120):
        ma = idf["hs300_close"].rolling(w, min_periods=w).mean()
        idf[f"hs300_ma{w}"] = ma
        idf[f"hs300_vs_ma{w}"] = idf["hs300_close"] / ma - 1.0
    idf["hs300_vol_20d"] = idf["hs300_ret_1d"].rolling(20, min_periods=10).std() * math.sqrt(252.0)
    # Match y10 open-to-open horizon: open[t+1+10]/open[t+1] - 1.
    idf["y_hs300_10d"] = idf["hs300_open"].shift(-11) / idf["hs300_open"].shift(-1) - 1.0
    idf["y_hs300_c2c_10d"] = idf["hs300_close"].shift(-10) / idf["hs300_close"] - 1.0
    df = df.merge(idf, on="date", how="left")

    # Model-derived daily features (E3/E6 disagreement + causal Top100 proxy) on test windows >= 2020-10-01.
    e3_dir = preds_root / "exp_fast_20261226" / "preds" / "E3_pit_exp"
    e6_dir = preds_root / "exp_fast_20261226" / "preds" / "E6_pit_hy"
    b_dir = preds_root / "exp_blend_20261226" / "preds" / "B_40exp_60hy"
    date_to_idx = {d: i for i, d in enumerate(df["date"].tolist())}
    row_date_map = {pd.Timestamp(u).strftime("%Y-%m-%d"): (int(s), int(e)) for u, s, e in zip(uniq_dates, starts, ends)}

    extra_cols_out = {
        "e3_e6_corr": np.full(len(df), np.nan),
        "e3_e6_top100_jaccard": np.full(len(df), np.nan),
        "top100_ret_1d_next": np.full(len(df), np.nan),
        "y_top100_10d": np.full(len(df), np.nan),
    }
    # Use non-overlapping windows F1..F12 + F13_POST (skip OOD_1M overlap).
    non_overlap_folds = [*FOLD_NAMES_V2, "F11", "F12", "F13_POST"]
    prev_top100_codes: dict[str, set[str]] = {}
    for fn in non_overlap_folds:
        pb = np.load(b_dir / f"{fn}.npz", allow_pickle=True)
        pe = np.load(e3_dir / f"{fn}.npz", allow_pickle=True)
        ph = np.load(e6_dir / f"{fn}.npz", allow_pickle=True)
        d_str = np.asarray(pb["dates"]).astype("datetime64[D]").astype(str)
        c_str = np.asarray(pb["codes"]).astype(str)
        sb = np.asarray(pb["exp_ret"], dtype=np.float64)
        yb = np.asarray(pb["true_ret"], dtype=np.float64)
        se = np.asarray(pe["exp_ret"], dtype=np.float64)
        sh = np.asarray(ph["exp_ret"], dtype=np.float64)
        order = np.argsort(d_str, kind="mergesort")
        d_str, c_str, sb, yb, se, sh = d_str[order], c_str[order], sb[order], yb[order], se[order], sh[order]
        ud, st = np.unique(d_str, return_index=True)
        en = np.append(st[1:], len(d_str))
        for ds, a, b in zip(ud, st, en):
            di = date_to_idx.get(str(ds))
            if di is None or str(ds) not in row_date_map:
                continue
            r0, r1 = row_date_map[str(ds)]
            p_codes = np.asarray(codes_all[r0:r1]).astype(str)
            amt_d = np.asarray(xext_m[r0:r1, i_amt], dtype=np.float64)
            pr_d = np.exp(np.asarray(xext_m[r0:r1, i_lpr], dtype=np.float64))
            ret1_d = np.asarray(xext_m[r0:r1, i_ret1], dtype=np.float64)
            p10_set = set(p_codes[(amt_d >= MIN_AMT_PCT) & (pr_d >= MIN_PRICE)].tolist())
            ret_map = dict(zip(p_codes.tolist(), ret1_d.tolist()))

            cs = c_str[a:b]
            mask = np.array([c in p10_set for c in cs], dtype=bool)
            if mask.sum() < 120:
                continue
            cs_m, sb_m, yb_m, se_m, sh_m = cs[mask], sb[a:b][mask], yb[a:b][mask], se[a:b][mask], sh[a:b][mask]
            extra_cols_out["e3_e6_corr"][di] = _safe_spearman(se_m, sh_m)
            t100_e = set(cs_m[np.argsort(-se_m)[:100]].tolist())
            t100_h = set(cs_m[np.argsort(-sh_m)[:100]].tolist())
            union_sz = len(t100_e | t100_h)
            extra_cols_out["e3_e6_top100_jaccard"][di] = len(t100_e & t100_h) / union_sz if union_sz else float("nan")
            t100_b_idx = np.argsort(-sb_m)[:100]
            t100_b = set(cs_m[t100_b_idx].tolist())
            prev_top100_codes[str(ds)] = t100_b
            yb_t = yb_m[t100_b_idx]
            if np.isfinite(yb_t).any():
                extra_cols_out["y_top100_10d"][di] = float(np.nanmean(yb_t))
            # Causal realized return on day t of day t-1's Top100 pool.
            if di > 0:
                prev_d = df["date"].iloc[di - 1]
                prev_pool = prev_top100_codes.get(prev_d)
                if prev_pool:
                    vals = [ret_map[c] for c in prev_pool if c in ret_map and math.isfinite(ret_map[c])]
                    if vals:
                        extra_cols_out["top100_ret_1d_next"][di] = float(np.mean(vals))

    for k, v in extra_cols_out.items():
        df[k] = v
    r_t100 = pd.Series(df["top100_ret_1d_next"])
    t100_nav = (1.0 + r_t100.fillna(0.0).clip(-0.30, 0.30)).cumprod()
    valid_t100 = r_t100.notna()
    t100_nav = t100_nav.where(valid_t100.cummax())
    df["top100_past_5d"] = t100_nav.pct_change(5)
    df["top100_past_10d"] = t100_nav.pct_change(10)
    df["top100_past_20d"] = t100_nav.pct_change(20)
    df["top100_vol_20d"] = r_t100.rolling(20, min_periods=10).std() * math.sqrt(252.0)
    df["top100_dd_60d"] = t100_nav / t100_nav.rolling(60, min_periods=10).max() - 1.0

    # Strict sanity flag: zero future leak into base features.
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"[prep] Built {cache_path}: {len(df)} dates ({time.perf_counter()-t0:.1f}s)", flush=True)
    return df


def _tier0_worker(args: tuple[str, str, str, str, str, str, str]) -> tuple[str, dict[str, Any]]:
    fn, panel_dir_s, preds_root_s, raw_dir, status_db, index_dir, dummy_pq = args
    bundle = _build_fold_context_bundle(
        fn, Path(panel_dir_s), Path(preds_root_s), raw_dir, status_db, index_dir, dummy_pq
    )
    out: dict[str, Any] = {}
    for thr in (1000, 1200):
        out[f"t{thr}"] = _run_arm_on_fold(
            cache=bundle["cache"],
            context=bundle["context"],
            dummy_pq=dummy_pq,
            raw_market_dir=raw_dir,
            b_dec=bundle["b_dec"],
            b_act=bundle["b_act"],
            n_days=len(bundle["days"]),
            liq_lookup=lambda d, m=bundle["liq_map"]: m.get(d, frozenset()),
            arm_spec={"name": f"base_t{thr}", "threshold": thr, "action_mode": "baseline"},
            return_curve=True,
        )
    return fn, out


def _loss_attribution_for_fold(
    curve: dict[str, Any],
    daily_df: pd.DataFrame,
    fn: str,
) -> dict[str, Any]:
    cdf = pd.DataFrame(
        {
            "date": curve["dates"],
            "nav": curve["nav"],
            "exposure": curve["exposure"],
            "cash_ratio": curve["cash_ratio"],
            "n_pos": curve["n_pos"],
        }
    ).merge(
        daily_df[["date", "hs300_close", "hs300_ret_1d", "p10ew_ret_1d", "mkt_breadth_ma20", "mkt_vol_20d", "mkt_mom_20d"]],
        on="date",
        how="left",
    )
    cdf["strat_ret"] = cdf["nav"].pct_change(1)
    # Day 0 return relative to initial capital 1,000,000.
    cdf.loc[0, "strat_ret"] = cdf.loc[0, "nav"] / 1_000_000.0 - 1.0
    cdf["style_spread"] = cdf["p10ew_ret_1d"] - cdf["hs300_ret_1d"]
    valid = cdf.dropna(subset=["strat_ret", "hs300_ret_1d"]).copy()
    rs = valid["strat_ret"].to_numpy()
    rm = valid["hs300_ret_1d"].to_numpy()
    rew = valid["p10ew_ret_1d"].fillna(0.0).to_numpy()

    beta_hs = float(np.cov(rs, rm)[0, 1] / np.var(rm)) if np.var(rm) > 1e-12 else float("nan")
    alpha_daily = float(np.mean(rs - beta_hs * rm)) if math.isfinite(beta_hs) else float("nan")
    beta_ew = float(np.cov(rs, rew)[0, 1] / np.var(rew)) if np.var(rew) > 1e-12 else float("nan")

    down_m = rm < 0.0
    up_m = rm > 0.0
    mkt_contrib_sum = float(np.sum(beta_hs * rm)) if math.isfinite(beta_hs) else float("nan")
    alpha_contrib_sum = float(np.sum(rs - beta_hs * rm)) if math.isfinite(beta_hs) else float("nan")
    down_days_strat_sum = float(np.sum(rs[down_m])) if down_m.any() else 0.0
    up_days_strat_sum = float(np.sum(rs[up_m])) if up_m.any() else 0.0

    # Peak-to-trough max drawdown attribution.
    navs = cdf["nav"].to_numpy()
    peaks = np.maximum.accumulate(navs)
    dds = 1.0 - navs / peaks
    trough_i = int(np.argmax(dds))
    peak_i = int(np.argmax(navs[: trough_i + 1])) if trough_i > 0 else 0
    mdd_slice = cdf.iloc[peak_i + 1 : trough_i + 1] if trough_i > peak_i else cdf.iloc[0:0]
    mdd_hs300 = float((1.0 + mdd_slice["hs300_ret_1d"].fillna(0.0)).prod() - 1.0) if len(mdd_slice) else 0.0
    mdd_p10ew = float((1.0 + mdd_slice["p10ew_ret_1d"].fillna(0.0)).prod() - 1.0) if len(mdd_slice) else 0.0
    mdd_strat = float(navs[trough_i] / navs[peak_i] - 1.0) if peaks[trough_i] > 0 else 0.0

    # Worst 10 days breakdown.
    worst_idx = np.argsort(rs)[:10]
    worst_mkt_down = int(np.sum(rm[worst_idx] < 0.0))
    worst_avg_rs = float(np.mean(rs[worst_idx]))
    worst_avg_rm = float(np.mean(rm[worst_idx]))
    worst_avg_rew = float(np.mean(rew[worst_idx]))
    worst_avg_vol20 = float(np.nanmean(valid["mkt_vol_20d"].to_numpy()[worst_idx]))
    worst_avg_breadth = float(np.nanmean(valid["mkt_breadth_ma20"].to_numpy()[worst_idx]))

    # Ex-post Oracle upper bounds (STRICTLY NON-TRADABLE).
    oracle_1d = float(np.prod(1.0 + np.maximum(rs, 0.0)) - 1.0)
    # 10-day non-overlapping Oracle blocks (closer to y10 horizon).
    block_rets = []
    for i0 in range(0, len(rs), HORIZON_DAYS):
        br = float(np.prod(1.0 + rs[i0 : i0 + HORIZON_DAYS]) - 1.0)
        block_rets.append(br)
    oracle_10d = float(np.prod([1.0 + max(br, 0.0) for br in block_rets]) - 1.0)
    oracle_10d_cash_frac = float(np.mean([br <= 0.0 for br in block_rets]))
    oracle_1d_cash_frac = float(np.mean(rs <= 0.0))

    # Random cash-out Monte Carlo (1,000 draws per cash fraction).
    rng = np.random.default_rng(42 + abs(hash(fn)) % 10_000)
    rand_stats: dict[str, dict[str, float]] = {}
    for cf in (0.10, 0.20, 0.30, 0.50):
        sims = []
        for _ in range(500):
            keep = rng.random(len(rs)) >= cf
            sims.append(float(np.prod(1.0 + rs * keep) - 1.0))
        rand_stats[f"cash_{int(cf*100)}"] = {
            "mean": float(np.mean(sims)),
            "p10": float(np.percentile(sims, 10)),
            "p90": float(np.percentile(sims, 90)),
        }

    # Causal correlation of top100_ret_1d_next proxy vs actual strat_ret.
    return {
        "fold": fn,
        "n_days": len(cdf),
        "total_return": float(navs[-1] / 1_000_000.0 - 1.0),
        "hs300_return": float((1.0 + valid["hs300_ret_1d"]).prod() - 1.0),
        "p10ew_return": float((1.0 + valid["p10ew_ret_1d"].fillna(0.0)).prod() - 1.0),
        "avg_exposure": float(cdf["exposure"].mean()),
        "avg_cash_ratio": float(cdf["cash_ratio"].mean()),
        "beta_hs300": beta_hs,
        "beta_p10ew": beta_ew,
        "alpha_daily_bp": alpha_daily * 1e4 if math.isfinite(alpha_daily) else float("nan"),
        "sum_r_strat": float(np.sum(rs)),
        "sum_beta_rm": mkt_contrib_sum,
        "sum_alpha_eps": alpha_contrib_sum,
        "sum_r_on_hs300_down_days": down_days_strat_sum,
        "sum_r_on_hs300_up_days": up_days_strat_sum,
        "mdd": float(np.max(dds)),
        "mdd_peak_date": str(cdf.loc[peak_i, "date"]),
        "mdd_trough_date": str(cdf.loc[trough_i, "date"]),
        "mdd_strat_cum": mdd_strat,
        "mdd_hs300_cum": mdd_hs300,
        "mdd_p10ew_cum": mdd_p10ew,
        "mdd_alpha_vs_p10ew": mdd_strat - mdd_p10ew,
        "worst10_mkt_down_count": worst_mkt_down,
        "worst10_avg_strat": worst_avg_rs,
        "worst10_avg_hs300": worst_avg_rm,
        "worst10_avg_p10ew": worst_avg_rew,
        "worst10_avg_vol20": worst_avg_vol20,
        "worst10_avg_breadth": worst_avg_breadth,
        "oracle_1d_cum": oracle_1d,
        "oracle_1d_cash_frac": oracle_1d_cash_frac,
        "oracle_10d_cum": oracle_10d,
        "oracle_10d_cash_frac": oracle_10d_cash_frac,
        "random_cash": rand_stats,
    }


def _causal_predictability_audit(daily_df: pd.DataFrame, base_curves: dict[str, dict[str, Any]]) -> dict[str, Any]:
    # Stitch actual B4060_p10_t1000 daily returns across non-overlapping windows.
    stitch_rows: list[pd.DataFrame] = []
    for fn in [*FOLD_NAMES_V2, "F11", "F12", "F13_POST"]:
        c = base_curves[fn]["t1000"]["curve"]
        nav = np.asarray(c["nav"], dtype=np.float64)
        ret = np.empty_like(nav)
        ret[0] = nav[0] / 1_000_000.0 - 1.0
        ret[1:] = nav[1:] / nav[:-1] - 1.0
        stitch_rows.append(pd.DataFrame({"date": c["dates"], "b4060_ret_1d": ret, "fold": fn}))
    st = pd.concat(stitch_rows, ignore_index=True).sort_values("date").drop_duplicates("date", keep="last")
    # Future 10-day realized NAV return from t+1 to t+11 (matching y10 open-to-open timing approx).
    b_nav = (1.0 + st["b4060_ret_1d"]).cumprod()
    st["y_b4060_10d"] = b_nav.shift(-10) / b_nav - 1.0
    mdf = daily_df.merge(st[["date", "b4060_ret_1d", "y_b4060_10d", "fold"]], on="date", how="left")

    # Correlation between top100 causal proxy and actual B4060 daily return.
    ok_p = mdf["top100_ret_1d_next"].notna() & mdf["b4060_ret_1d"].notna()
    proxy_corr = _safe_spearman(
        mdf.loc[ok_p, "top100_ret_1d_next"].to_numpy(),
        mdf.loc[ok_p, "b4060_ret_1d"].to_numpy(),
    )
    ok_yp = mdf["y_top100_10d"].notna() & mdf["y_b4060_10d"].notna()
    proxy_y10_corr = _safe_spearman(
        mdf.loc[ok_yp, "y_top100_10d"].to_numpy(),
        mdf.loc[ok_yp, "y_b4060_10d"].to_numpy(),
    )

    probe_cols = [
        "mkt_mom_5d",
        "mkt_mom_10d",
        "mkt_mom_20d",
        "mkt_breadth_up",
        "mkt_breadth_ma20",
        "mkt_breadth_ma60",
        "mkt_vol_20d",
        "mkt_dispersion",
        "mkt_turnover",
        "mkt_limit_up",
        "mkt_limit_down",
        "mkt_skew",
        "hs300_vs_ma20",
        "hs300_vs_ma60",
        "hs300_vs_ma120",
        "hs300_vol_20d",
        "p10ew_past_5d",
        "p10ew_past_20d",
        "p10ew_dd_60d",
        "cs_pit_ep_med",
    ]
    targets = [
        ("hs300_pos10", (mdf["y_hs300_10d"] > 0.0).astype(float).where(mdf["y_hs300_10d"].notna()), "y_hs300_10d"),
        ("p10ew_pos10", (mdf["y_p10ew_10d"] > 0.0).astype(float).where(mdf["y_p10ew_10d"].notna()), "y_p10ew_10d"),
        ("b4060_pos10", (mdf["y_b4060_10d"] > 0.0).astype(float).where(mdf["y_b4060_10d"].notna()), "y_b4060_10d"),
        ("b4060_neg5", (mdf["y_b4060_10d"] < -0.05).astype(float).where(mdf["y_b4060_10d"].notna()), "y_b4060_10d"),
    ]
    # Also compute expanding OOS AUC over F1..F13_POST (2020-10-01 .. 2026-12-18) using univariate feature sign learned strictly <= val_end.
    uni_stats: dict[str, dict[str, Any]] = {}
    for col in probe_cols:
        x_all = mdf[col].to_numpy(dtype=np.float64)
        c_res: dict[str, Any] = {}
        for tname, y_bin_s, y_cont_col in targets:
            yb = y_bin_s.to_numpy(dtype=np.float64)
            yc = yb if tname == "b4060_neg5" else mdf[y_cont_col].to_numpy(dtype=np.float64)
            # Full-sample descriptive IC/AUC (clearly labeled descriptive!).
            ic_full = _safe_spearman(x_all, yc)
            auc_raw = _safe_auc(yb, x_all)
            # For b4060 targets we compute raw AUC over test span; for market targets also expanding OOS AUC.
            oos_preds = []
            oos_true = []
            if tname in ("hs300_pos10", "p10ew_pos10"):
                for fn in [*FOLD_NAMES_V2, "F11", "F12", "F13_POST"]:
                    f = _get_fold(fn, "expanding")
                    tr_m = (mdf["date"] <= f.val_end).to_numpy()
                    tr_idx = np.flatnonzero(tr_m)
                    if len(tr_idx) <= GUARD_DAYS + 30:
                        continue
                    tr_idx = tr_idx[:-GUARD_DAYS]
                    te_m = ((mdf["date"] >= f.test_start) & (mdf["date"] <= f.test_end)).to_numpy()
                    ic_tr = _safe_spearman(x_all[tr_idx], yc[tr_idx])
                    sign = 1.0 if (not math.isfinite(ic_tr) or ic_tr >= 0.0) else -1.0
                    oos_preds.append(sign * x_all[te_m])
                    oos_true.append(yb[te_m])
            oos_auc = (
                _safe_auc(np.concatenate(oos_true), np.concatenate(oos_preds))
                if oos_preds
                else float("nan")
            )
            c_res[tname] = {"ic_full": ic_full, "auc_raw_full": auc_raw, "oos_signed_auc": oos_auc}
        uni_stats[col] = c_res

    return {
        "proxy_daily_ret_corr": proxy_corr,
        "proxy_y10_corr": proxy_y10_corr,
        "base_rates": {
            "hs300_pos10": float(np.nanmean((mdf["y_hs300_10d"] > 0.0).to_numpy()[mdf["y_hs300_10d"].notna()])),
            "p10ew_pos10": float(np.nanmean((mdf["y_p10ew_10d"] > 0.0).to_numpy()[mdf["y_p10ew_10d"].notna()])),
            "b4060_pos10": float(np.nanmean((mdf["y_b4060_10d"] > 0.0).to_numpy()[mdf["y_b4060_10d"].notna()])),
            "b4060_neg5": float(np.nanmean((mdf["y_b4060_10d"] < -0.05).to_numpy()[mdf["y_b4060_10d"].notna()])),
        },
        "univariate": uni_stats,
    }


def run_tier0(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_dir = Path(args.panel_dir)
    preds_root = Path(args.preds_root)
    daily_df = _load_daily_panel(out_dir, panel_dir, preds_root, args.index_dir)

    t0 = time.perf_counter()
    tasks = [
        (fn, str(panel_dir), str(preds_root), args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet)
        for fn in ALL_FOLDS
    ]
    curves: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_tier0_worker, t) for t in tasks]):
            fn, res = fut.result()
            curves[fn] = res
            r = res["t1000"]
            print(
                f"[tier0] {fn:9s} cum={r['total_return']*100:+6.2f}% exc={r['excess']*100:+6.2f}pp "
                f"mdd={r['mdd']*100:5.2f}% exp={r['avg_exposure']*100:5.1f}% cash={r['avg_cash_ratio']*100:4.1f}% "
                f"st={r['stale']} {r['price_basis']} {'P' if r['pass'] else 'F'}",
                flush=True,
            )

    # Verify exact reproduction vs audit_p10.json.
    audit_diff: dict[str, float] = {}
    audit_path = Path(args.audit_json)
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        for fn in ALL_FOLDS:
            if fn in audit.get("bt", {}) and "p10_t1000_main" in audit["bt"][fn]:
                ref = float(audit["bt"][fn]["p10_t1000_main"]["total_return"])
                got = float(curves[fn]["t1000"]["total_return"])
                audit_diff[fn] = got - ref
        max_abs_diff = max(abs(v) for v in audit_diff.values()) if audit_diff else float("nan")
        print(f"[tier0] Max abs diff vs audit_p10.json (p10_t1000_main): {max_abs_diff:.3e}", flush=True)
    else:
        max_abs_diff = float("nan")

    attribution = {fn: _loss_attribution_for_fold(curves[fn]["t1000"]["curve"], daily_df, fn) for fn in ALL_FOLDS}
    predictability = _causal_predictability_audit(daily_df, curves)

    base_t1000 = {fn: {k: v for k, v in curves[fn]["t1000"].items() if k != "curve"} for fn in ALL_FOLDS}
    base_t1200 = {fn: {k: v for k, v in curves[fn]["t1200"].items() if k != "curve"} for fn in ALL_FOLDS}
    summary = {
        "repro_max_abs_diff_vs_audit_p10": max_abs_diff,
        "repro_diffs": audit_diff,
        "baseline_t1000": base_t1000,
        "baseline_t1200": base_t1200,
        "summary_t1000_v2": _summarize_vs_baseline(base_t1000, base_t1000),
        "summary_t1200_v2": _summarize_vs_baseline(base_t1200, base_t1000),
        "attribution": attribution,
        "predictability": predictability,
    }
    (out_dir / "tier0_baseline_curves.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")
    (out_dir / "tier0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[tier0] Done in {time.perf_counter()-t0:.1f}s -> {out_dir / 'tier0_summary.json'}", flush=True)


def _tier1_arm_specs_for_fold(
    fn: str,
    daily_df: pd.DataFrame,
    threshold: int = 1000,
) -> list[dict[str, Any]]:
    fold = _get_fold(fn, "expanding")
    # Strict train-end cut for quantile thresholds (zero val/test peek).
    tr_df = daily_df[daily_df["date"] <= fold.train_end]
    q_b10 = float(np.nanpercentile(tr_df["mkt_breadth_ma20"].dropna(), 10))
    q_b20 = float(np.nanpercentile(tr_df["mkt_breadth_ma20"].dropna(), 20))
    q_v80 = float(np.nanpercentile(tr_df["mkt_vol_20d"].dropna(), 80))
    q_v90 = float(np.nanpercentile(tr_df["mkt_vol_20d"].dropna(), 90))

    d_all = [_date.fromisoformat(s) for s in daily_df["date"].tolist()]

    def _map_flag(bad_mask: np.ndarray, exp_val: float) -> dict[_date, float]:
        return {d: (exp_val if bool(flag) else 1.0) for d, flag in zip(d_all, bad_mask)}

    m_ma20 = (daily_df["hs300_close"] < daily_df["hs300_ma20"]).fillna(False).to_numpy()
    m_ma60 = (daily_df["hs300_close"] < daily_df["hs300_ma60"]).fillna(False).to_numpy()
    m_ma120 = (daily_df["hs300_close"] < daily_df["hs300_ma120"]).fillna(False).to_numpy()
    m_b10 = (daily_df["mkt_breadth_ma20"] < q_b10).fillna(False).to_numpy()
    m_b20 = (daily_df["mkt_breadth_ma20"] < q_b20).fillna(False).to_numpy()
    m_v80 = (daily_df["mkt_vol_20d"] > q_v80).fillna(False).to_numpy()
    m_v90 = (daily_df["mkt_vol_20d"] > q_v90).fillna(False).to_numpy()

    arms: list[dict[str, Any]] = [
        {"name": "baseline", "threshold": threshold, "action_mode": "baseline"},
        {"name": "fixed_nav_only", "threshold": threshold, "action_mode": "baseline", "buy_budget_denominator": "fixed_nav"},
        {"name": "stop_05_10", "threshold": threshold, "stop_half": 0.05, "stop_full": 0.10},
        {"name": "stop_08_15", "threshold": threshold, "stop_half": 0.08, "stop_full": 0.15},
        {"name": "stop_10_20", "threshold": threshold, "stop_half": 0.10, "stop_full": 0.20},
        {"name": "exit_nonpos_actual", "threshold": threshold, "exit_on_nonpositive": True, "exit_threshold": 0.0, "buy_budget_denominator": "actual"},
        {"name": "exit_nonpos_fixed_nav", "threshold": threshold, "exit_on_nonpositive": True, "exit_threshold": 0.0, "buy_budget_denominator": "fixed_nav"},
        {"name": "exit_rank90_fixed_nav", "threshold": threshold, "exit_on_nonpositive": True, "exit_threshold": 0.020, "buy_budget_denominator": "fixed_nav"},
        {"name": "strong_buy_024_fixed_nav", "threshold": threshold, "strong_buy_threshold": 0.024, "buy_budget_denominator": "fixed_nav"},
        # HS300 MA trend gating.
        {"name": "hs300_lt_ma20_pause", "threshold": threshold, "action_mode": "pause_buy", "exposure_lookup": _map_flag(m_ma20, 0.0)},
        {"name": "hs300_lt_ma20_half", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_ma20, 0.5)},
        {"name": "hs300_lt_ma20_flat", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_ma20, 0.0)},
        {"name": "hs300_lt_ma60_pause", "threshold": threshold, "action_mode": "pause_buy", "exposure_lookup": _map_flag(m_ma60, 0.0)},
        {"name": "hs300_lt_ma60_half", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_ma60, 0.5)},
        {"name": "hs300_lt_ma60_flat", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_ma60, 0.0)},
        {"name": "hs300_lt_ma120_pause", "threshold": threshold, "action_mode": "pause_buy", "exposure_lookup": _map_flag(m_ma120, 0.0)},
        {"name": "hs300_lt_ma120_half", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_ma120, 0.5)},
        {"name": "hs300_lt_ma120_flat", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_ma120, 0.0)},
        # Breadth MA20 gating (strict train-end quantiles).
        {"name": "breadth_p10_pause", "threshold": threshold, "action_mode": "pause_buy", "exposure_lookup": _map_flag(m_b10, 0.0), "meta_thr": q_b10},
        {"name": "breadth_p10_half", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_b10, 0.5), "meta_thr": q_b10},
        {"name": "breadth_p10_flat", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_b10, 0.0), "meta_thr": q_b10},
        {"name": "breadth_p20_pause", "threshold": threshold, "action_mode": "pause_buy", "exposure_lookup": _map_flag(m_b20, 0.0), "meta_thr": q_b20},
        {"name": "breadth_p20_half", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_b20, 0.5), "meta_thr": q_b20},
        {"name": "breadth_p20_flat", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_b20, 0.0), "meta_thr": q_b20},
        # Volatility 20d gating (strict train-end quantiles).
        {"name": "vol20_p80_pause", "threshold": threshold, "action_mode": "pause_buy", "exposure_lookup": _map_flag(m_v80, 0.0), "meta_thr": q_v80},
        {"name": "vol20_p80_half", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_v80, 0.5), "meta_thr": q_v80},
        {"name": "vol20_p80_flat", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_v80, 0.0), "meta_thr": q_v80},
        {"name": "vol20_p90_pause", "threshold": threshold, "action_mode": "pause_buy", "exposure_lookup": _map_flag(m_v90, 0.0), "meta_thr": q_v90},
        {"name": "vol20_p90_half", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_v90, 0.5), "meta_thr": q_v90},
        {"name": "vol20_p90_flat", "threshold": threshold, "action_mode": "max_exposure", "exposure_lookup": _map_flag(m_v90, 0.0), "meta_thr": q_v90},
        # Own-NAV drawdown cooldown (strict <= t account.nav).
        {"name": "dd8_pause_cd10", "threshold": threshold, "action_mode": "nav_drawdown", "dd_threshold": 0.08, "dd_cooldown": 10, "dd_action": "pause"},
        {"name": "dd8_half_cd10", "threshold": threshold, "action_mode": "nav_drawdown", "dd_threshold": 0.08, "dd_cooldown": 10, "dd_action": "half"},
        {"name": "dd12_pause_cd10", "threshold": threshold, "action_mode": "nav_drawdown", "dd_threshold": 0.12, "dd_cooldown": 10, "dd_action": "pause"},
        {"name": "dd12_half_cd10", "threshold": threshold, "action_mode": "nav_drawdown", "dd_threshold": 0.12, "dd_cooldown": 10, "dd_action": "half"},
        {"name": "dd12_flat_cd10", "threshold": threshold, "action_mode": "nav_drawdown", "dd_threshold": 0.12, "dd_cooldown": 10, "dd_action": "flat"},
    ]
    return arms


def _tier1_worker(args: tuple[str, str, str, str, str, str, str, str, int, list[str] | None]) -> tuple[str, dict[str, dict[str, Any]], dict[str, float]]:
    fn, out_dir_s, panel_dir_s, preds_root_s, raw_dir, status_db, index_dir, dummy_pq, thr, arm_filter = args
    daily_df = pd.read_parquet(Path(out_dir_s) / "daily_panel.parquet")
    bundle = _build_fold_context_bundle(
        fn, Path(panel_dir_s), Path(preds_root_s), raw_dir, status_db, index_dir, dummy_pq
    )
    arms = _tier1_arm_specs_for_fold(fn, daily_df, threshold=thr)
    if arm_filter is not None:
        keep = set(arm_filter)
        arms = [a for a in arms if a["name"] in keep]
    liq_fn = lambda d, m=bundle["liq_map"]: m.get(d, frozenset())  # noqa: E731
    res: dict[str, dict[str, Any]] = {}
    meta_thrs: dict[str, float] = {}
    for arm in arms:
        if "meta_thr" in arm:
            meta_thrs[arm["name"]] = float(arm["meta_thr"])
        res[arm["name"]] = _run_arm_on_fold(
            cache=bundle["cache"],
            context=bundle["context"],
            dummy_pq=dummy_pq,
            raw_market_dir=raw_dir,
            b_dec=bundle["b_dec"],
            b_act=bundle["b_act"],
            n_days=len(bundle["days"]),
            liq_lookup=liq_fn,
            arm_spec=arm,
        )
    return fn, res, meta_thrs


def run_tier1(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    t0 = time.perf_counter()
    tasks = [
        (fn, str(out_dir), args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1000, None)
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    thrs_by_fold: dict[str, dict[str, float]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_tier1_worker, t) for t in tasks]):
            fn, res, mth = fut.result()
            by_fold[fn] = res
            thrs_by_fold[fn] = mth
            print(f"[tier1] {fn:9s} finished {len(res)} arms", flush=True)

    arm_names = list(by_fold[FOLD_NAMES_V2[0]].keys())
    by_arm = {name: {fn: by_fold[fn][name] for fn in ALL_FOLDS} for name in arm_names}
    base = by_arm["baseline"]
    summaries = {name: _summarize_vs_baseline(by_arm[name], base) for name in arm_names}
    out = {"by_arm": by_arm, "summaries_v2": summaries, "train_end_quantiles": thrs_by_fold}
    (out_dir / "tier1_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[tier1] Done in {time.perf_counter()-t0:.1f}s ({len(arm_names)} arms x {len(ALL_FOLDS)} folds)", flush=True)
    for name in arm_names:
        s = summaries[name]
        print(
            f"  {name:26s} {s['pass']:2d}/10({s['d_pass']:+d}) pe={s['pos_exc']:2d} "
            f"ann={s['med_ann']*100:+5.1f}% exc={s['med_exc']*100:+5.1f}pp "
            f"mdd={s['med_mdd']*100:4.1f}% sh={s['med_sharpe']:+.2f} "
            f"exp={s['avg_exposure']*100:4.1f}% "
            f"F11={s['extra_folds']['F11']['cum']*100:+5.1f}% "
            f"F12={s['extra_folds']['F12']['cum']*100:+5.1f}% "
            f"F13={s['extra_folds']['F13_POST']['cum']*100:+5.1f}% "
            f"OOD={s['extra_folds']['OOD_1M']['cum']*100:+5.1f}%",
            flush=True,
        )


def _train_daily_meta_predictions(daily_df: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    import xgboost as xgb

    dates_s = daily_df["date"].to_numpy(dtype=str)
    X_base = daily_df[DAILY_BASE_FEATURES].to_numpy(dtype=np.float64)
    X_port = daily_df[[*DAILY_BASE_FEATURES, *DAILY_PORTFOLIO_EXTRA_FEATURES]].to_numpy(dtype=np.float64)
    y_p10_c = daily_df["y_p10ew_10d"].to_numpy(dtype=np.float64)
    y_hs_c = daily_df["y_hs300_10d"].to_numpy(dtype=np.float64)
    y_t100_c = daily_df["y_top100_10d"].to_numpy(dtype=np.float64)

    specs: list[dict[str, Any]] = [
        # Tier 2(A) timing models.
        {"name": "t2a_lr_p10_exp", "tier": "2A", "feat": "base", "model": "logreg", "window": "expanding", "target": "p10_pos"},
        {"name": "t2a_lr_p10_2y", "tier": "2A", "feat": "base", "model": "logreg", "window": "roll2y", "target": "p10_pos"},
        {"name": "t2a_lr_p10_hy", "tier": "2A", "feat": "base", "model": "logreg", "window": "half_year", "target": "p10_pos"},
        {"name": "t2a_ridge_p10_exp", "tier": "2A", "feat": "base", "model": "ridge", "window": "expanding", "target": "p10_cont"},
        {"name": "t2a_ridge_p10_2y", "tier": "2A", "feat": "base", "model": "ridge", "window": "roll2y", "target": "p10_cont"},
        {"name": "t2a_xgb_p10_exp", "tier": "2A", "feat": "base", "model": "xgb_cls", "window": "expanding", "target": "p10_pos"},
        {"name": "t2a_xgb_p10_2y", "tier": "2A", "feat": "base", "model": "xgb_cls", "window": "roll2y", "target": "p10_pos"},
        {"name": "t2a_xgb_p10_reg_exp", "tier": "2A", "feat": "base", "model": "xgb_reg", "window": "expanding", "target": "p10_cont"},
        {"name": "t2a_lr_hs_exp", "tier": "2A", "feat": "base", "model": "logreg", "window": "expanding", "target": "hs_pos"},
        {"name": "t2a_lr_hs_2y", "tier": "2A", "feat": "base", "model": "logreg", "window": "roll2y", "target": "hs_pos"},
        {"name": "t2a_ridge_hs_exp", "tier": "2A", "feat": "base", "model": "ridge", "window": "expanding", "target": "hs_cont"},
        {"name": "t2a_xgb_hs_exp", "tier": "2A", "feat": "base", "model": "xgb_cls", "window": "expanding", "target": "hs_pos"},
        # Portfolio-aware model family (B4060 Top100 proxy + E3/E6 disagreement, usable F3+ with guard=11).
        {"name": "t2a_port_lr_t100_exp", "tier": "2A_port", "feat": "port", "model": "logreg", "window": "expanding", "target": "t100_pos"},
        {"name": "t2a_port_ridge_t100_exp", "tier": "2A_port", "feat": "port", "model": "ridge", "window": "expanding", "target": "t100_cont"},
        # Tier 2(C) crash-risk gates (target: future 10d < -5%).
        {"name": "t2c_lr_p10_crash_exp", "tier": "2C", "feat": "base", "model": "logreg_bal", "window": "expanding", "target": "p10_neg5"},
        {"name": "t2c_lr_p10_crash_2y", "tier": "2C", "feat": "base", "model": "logreg_bal", "window": "roll2y", "target": "p10_neg5"},
        {"name": "t2c_xgb_p10_crash_exp", "tier": "2C", "feat": "base", "model": "xgb_cls", "window": "expanding", "target": "p10_neg5"},
        {"name": "t2c_lr_hs_crash_exp", "tier": "2C", "feat": "base", "model": "logreg_bal", "window": "expanding", "target": "hs_neg5"},
        {"name": "t2c_xgb_hs_crash_exp", "tier": "2C", "feat": "base", "model": "xgb_cls", "window": "expanding", "target": "hs_neg5"},
    ]

    def _get_target(name: str) -> tuple[np.ndarray, bool]:
        if name == "p10_pos":
            return np.where(np.isfinite(y_p10_c), (y_p10_c > 0.0).astype(np.float64), np.nan), True
        if name == "p10_cont":
            return y_p10_c, False
        if name == "hs_pos":
            return np.where(np.isfinite(y_hs_c), (y_hs_c > 0.0).astype(np.float64), np.nan), True
        if name == "hs_cont":
            return y_hs_c, False
        if name == "t100_pos":
            return np.where(np.isfinite(y_t100_c), (y_t100_c > 0.0).astype(np.float64), np.nan), True
        if name == "t100_cont":
            return y_t100_c, False
        if name == "p10_neg5":
            return np.where(np.isfinite(y_p10_c), (y_p10_c < -0.05).astype(np.float64), np.nan), True
        if name == "hs_neg5":
            return np.where(np.isfinite(y_hs_c), (y_hs_c < -0.05).astype(np.float64), np.nan), True
        raise ValueError(name)

    preds_store: dict[str, dict[str, Any]] = {}
    metrics_store: dict[str, Any] = {}

    for sp in specs:
        X_mat = X_base if sp["feat"] == "base" else X_port
        y_arr, is_cls = _get_target(sp["target"])
        per_fold: dict[str, dict[str, Any]] = {}
        all_te_pred = []
        all_te_y = []
        all_te_yc = []
        for fn in ALL_FOLDS:
            f = _get_fold(fn, "expanding")
            # Strictly end at val_end with guard=11 so EVERY training label settles <= val_end < test_start.
            tr_pool = np.flatnonzero(dates_s <= f.val_end)
            if len(tr_pool) <= GUARD_DAYS:
                continue
            tr_pool = tr_pool[:-GUARD_DAYS]
            if sp["window"] == "roll2y":
                tr_pool = tr_pool[-504:]
            elif sp["window"] == "half_year":
                tr_pool = tr_pool[-126:]
            tr_ok = tr_pool[np.isfinite(y_arr[tr_pool])]
            te_idx = np.flatnonzero((dates_s >= f.test_start) & (dates_s <= f.test_end))
            # Handle insufficient portfolio history (F1/F2): emit neutral passthrough.
            if len(tr_ok) < 60 or (is_cls and len(np.unique(y_arr[tr_ok])) < 2):
                per_fold[fn] = {
                    "dates": dates_s[te_idx].tolist(),
                    "pred": [0.5 if is_cls else 0.01] * len(te_idx),
                    "active": False,
                    "n_train": int(len(tr_ok)),
                    "tr_q20": 0.0,
                    "tr_q40": 0.0,
                    "tr_q80": 1.0,
                    "tr_q90": 1.0,
                    "tr_base_rate": float("nan"),
                    "tr_th_auto": 0.5 if is_cls else 0.0,
                }
                continue

            X_tr_raw = X_mat[tr_ok]
            X_te_raw = X_mat[te_idx]
            med = np.nanmedian(X_tr_raw, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            X_tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, med)
            X_te = np.where(np.isfinite(X_te_raw), X_te_raw, med)
            y_tr = y_arr[tr_ok]
            y_te = y_arr[te_idx]
            yc_te = y_p10_c[te_idx] if "p10" in sp["target"] else (y_hs_c[te_idx] if "hs" in sp["target"] else y_t100_c[te_idx])

            if sp["model"] in ("logreg", "logreg_bal"):
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_tr)
                X_te_s = sc.transform(X_te)
                cw = "balanced" if sp["model"] == "logreg_bal" else None
                clf = LogisticRegression(C=0.05, max_iter=1000, class_weight=cw, random_state=42)
                clf.fit(X_tr_s, y_tr.astype(int))
                # Use purged inner temporal 2-split for training quantile thresholds (avoid overfitting in-sample probs).
                tr_pred = np.full(len(y_tr), np.nan)
                mid = len(y_tr) // 2
                if mid >= 40 and len(np.unique(y_tr[:mid])) >= 2 and len(np.unique(y_tr[mid:])) >= 2:
                    sc_a = StandardScaler().fit(X_tr[:mid])
                    ca = LogisticRegression(C=0.05, max_iter=1000, class_weight=cw, random_state=42).fit(sc_a.transform(X_tr[:mid]), y_tr[:mid].astype(int))
                    tr_pred[mid:] = ca.predict_proba(sc_a.transform(X_tr[mid:]))[:, 1]
                    sc_b = StandardScaler().fit(X_tr[mid:])
                    cb = LogisticRegression(C=0.05, max_iter=1000, class_weight=cw, random_state=42).fit(sc_b.transform(X_tr[mid:]), y_tr[mid:].astype(int))
                    tr_pred[:mid] = cb.predict_proba(sc_b.transform(X_tr[:mid]))[:, 1]
                else:
                    tr_pred = clf.predict_proba(X_tr_s)[:, 1]
                te_pred = clf.predict_proba(X_te_s)[:, 1]
            elif sp["model"] == "ridge":
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_tr)
                X_te_s = sc.transform(X_te)
                reg = Ridge(alpha=100.0)
                reg.fit(X_tr_s, y_tr)
                tr_pred = reg.predict(X_tr_s)
                te_pred = reg.predict(X_te_s)
            elif sp["model"] == "xgb_cls":
                clf = xgb.XGBClassifier(
                    n_estimators=60,
                    max_depth=2,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_lambda=20.0,
                    min_child_weight=20.0,
                    tree_method="hist",
                    device="cpu",
                    n_jobs=4,
                    eval_metric="logloss",
                    random_state=42,
                )
                clf.fit(X_tr, y_tr.astype(int))
                tr_pred = clf.predict_proba(X_tr)[:, 1]
                te_pred = clf.predict_proba(X_te)[:, 1]
            elif sp["model"] == "xgb_reg":
                reg = xgb.XGBRegressor(
                    n_estimators=60,
                    max_depth=2,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_lambda=20.0,
                    min_child_weight=20.0,
                    tree_method="hist",
                    device="cpu",
                    n_jobs=4,
                    random_state=42,
                )
                reg.fit(X_tr, y_tr)
                tr_pred = reg.predict(X_tr)
                te_pred = reg.predict(X_te)
            else:
                raise ValueError(sp["model"])

            valid_tp = tr_pred[np.isfinite(tr_pred)]
            q20, q40, q80, q90 = [float(np.percentile(valid_tp, q)) for q in (20, 40, 80, 90)]
            tr_br = float(np.mean(y_tr))
            # Auto-selected threshold strictly on training predictions (25th pct for timing, 0.5 for balanced crash).
            tr_th_auto = q20 if is_cls and sp["tier"] != "2C" else (q80 if sp["tier"] == "2C" else 0.0)
            per_fold[fn] = {
                "dates": dates_s[te_idx].tolist(),
                "pred": [float(v) for v in te_pred],
                "active": True,
                "n_train": int(len(tr_ok)),
                "tr_q20": q20,
                "tr_q40": q40,
                "tr_q80": q80,
                "tr_q90": q90,
                "tr_base_rate": tr_br,
                "tr_th_auto": tr_th_auto,
                "fold_auc": _safe_auc(y_te, te_pred) if is_cls else float("nan"),
                "fold_brier": _safe_brier(y_te, te_pred) if is_cls else float("nan"),
                "fold_ic": _safe_spearman(te_pred, yc_te),
            }
            if fn in FOLD_NAMES_V2 or fn in ("F11", "F12", "F13_POST"):
                all_te_pred.append(te_pred)
                all_te_y.append(y_te)
                all_te_yc.append(yc_te)

        cat_p = np.concatenate(all_te_pred) if all_te_pred else np.array([])
        cat_y = np.concatenate(all_te_y) if all_te_y else np.array([])
        cat_yc = np.concatenate(all_te_yc) if all_te_yc else np.array([])
        preds_store[sp["name"]] = {"spec": sp, "folds": per_fold}
        metrics_store[sp["name"]] = {
            "tier": sp["tier"],
            "model": sp["model"],
            "window": sp["window"],
            "target": sp["target"],
            "oos_auc": _safe_auc(cat_y, cat_p) if is_cls else float("nan"),
            "oos_brier": _safe_brier(cat_y, cat_p) if is_cls else float("nan"),
            "oos_brier_base": float(np.nanmean((cat_y - np.nanmean(cat_y)) ** 2)) if (is_cls and len(cat_y)) else float("nan"),
            "oos_ic": _safe_spearman(cat_p, cat_yc),
            "oos_acc_05": float(np.nanmean(((cat_p >= 0.5) == (cat_y >= 0.5))[np.isfinite(cat_y)])) if (is_cls and sp["tier"] != "2C" and len(cat_y)) else float("nan"),
            "mean_tr_th_auto": float(np.nanmean([v["tr_th_auto"] for v in per_fold.values() if v["active"]])),
        }
        if sp["tier"] == "2C" and len(cat_p):
            thr_list = []
            for fn in [*FOLD_NAMES_V2, "F11", "F12", "F13_POST"]:
                if fn in per_fold and per_fold[fn]["active"]:
                    thr_list.extend([per_fold[fn]["tr_q80"]] * len(per_fold[fn]["pred"]))
            flag = cat_p >= np.asarray(thr_list)
            ok = np.isfinite(cat_y)
            metrics_store[sp["name"]]["oos_precision_top20"] = float(np.mean(cat_y[ok & flag])) if (ok & flag).any() else float("nan")
            metrics_store[sp["name"]]["oos_recall_top20"] = float(np.sum(cat_y[ok & flag]) / max(1.0, np.sum(cat_y[ok])))
            metrics_store[sp["name"]]["oos_crash_base_rate"] = float(np.mean(cat_y[ok]))
    return preds_store, metrics_store


def _tier2ac_worker(args: tuple[str, dict[str, Any], str, str, str, str, str, str, int]) -> tuple[str, dict[str, dict[str, Any]]]:
    fn, fold_arms_cfg, panel_dir_s, preds_root_s, raw_dir, status_db, index_dir, dummy_pq, thr = args
    bundle = _build_fold_context_bundle(
        fn, Path(panel_dir_s), Path(preds_root_s), raw_dir, status_db, index_dir, dummy_pq
    )
    liq_fn = lambda d, m=bundle["liq_map"]: m.get(d, frozenset())  # noqa: E731
    res: dict[str, dict[str, Any]] = {}
    for arm_name, cfg in fold_arms_cfg.items():
        exp_map = {_date.fromisoformat(k): float(v) for k, v in cfg["exposure_map"].items()}
        res[arm_name] = _run_arm_on_fold(
            cache=bundle["cache"],
            context=bundle["context"],
            dummy_pq=dummy_pq,
            raw_market_dir=raw_dir,
            b_dec=bundle["b_dec"],
            b_act=bundle["b_act"],
            n_days=len(bundle["days"]),
            liq_lookup=liq_fn,
            arm_spec={
                "name": arm_name,
                "threshold": thr,
                "action_mode": cfg["action_mode"],
                "exposure_lookup": exp_map,
            },
        )
    return fn, res


def _build_t2ac_arm_maps(preds_store: dict[str, dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Translate daily meta-model predictions into per-fold exposure maps."""
    arms_by_fold: dict[str, dict[str, dict[str, Any]]] = {fn: {} for fn in ALL_FOLDS}
    for fn in ALL_FOLDS:
        arms_by_fold[fn]["baseline"] = {"action_mode": "baseline", "exposure_map": {}}
    for mname, payload in preds_store.items():
        sp = payload["spec"]
        is_cls = sp["model"] in ("logreg", "logreg_bal", "xgb_cls")
        for fn in ALL_FOLDS:
            fp = payload["folds"].get(fn)
            if not fp or not fp["active"]:
                # Passthrough when insufficient history (e.g. portfolio proxy F1/F2).
                if sp["tier"] == "2C":
                    for suf, am in (("q80_half", "max_exposure"), ("q80_flat", "max_exposure"), ("q90_flat", "max_exposure")):
                        arms_by_fold[fn][f"{mname}__{suf}"] = {"action_mode": am, "exposure_map": {}}
                elif is_cls:
                    for suf, am in (("p50_pause", "pause_buy"), ("p50_flat", "max_exposure"), ("q20_flat", "max_exposure"), ("soft_q", "max_exposure")):
                        arms_by_fold[fn][f"{mname}__{suf}"] = {"action_mode": am, "exposure_map": {}}
                else:
                    for suf, am in (("neg_pause", "pause_buy"), ("neg_flat", "max_exposure"), ("q20_half", "max_exposure")):
                        arms_by_fold[fn][f"{mname}__{suf}"] = {"action_mode": am, "exposure_map": {}}
                continue

            dates_l = fp["dates"]
            preds = np.asarray(fp["pred"], dtype=np.float64)
            q20, q40, q80, q90 = fp["tr_q20"], fp["tr_q40"], fp["tr_q80"], fp["tr_q90"]
            if sp["tier"] == "2C":
                arms_by_fold[fn][f"{mname}__q80_half"] = {
                    "action_mode": "max_exposure",
                    "exposure_map": {d: (0.5 if p >= q80 else 1.0) for d, p in zip(dates_l, preds)},
                }
                arms_by_fold[fn][f"{mname}__q80_flat"] = {
                    "action_mode": "max_exposure",
                    "exposure_map": {d: (0.0 if p >= q80 else 1.0) for d, p in zip(dates_l, preds)},
                }
                arms_by_fold[fn][f"{mname}__q90_flat"] = {
                    "action_mode": "max_exposure",
                    "exposure_map": {d: (0.0 if p >= q90 else 1.0) for d, p in zip(dates_l, preds)},
                }
            elif is_cls:
                arms_by_fold[fn][f"{mname}__p50_pause"] = {
                    "action_mode": "pause_buy",
                    "exposure_map": {d: (0.0 if p < 0.50 else 1.0) for d, p in zip(dates_l, preds)},
                }
                arms_by_fold[fn][f"{mname}__p50_flat"] = {
                    "action_mode": "max_exposure",
                    "exposure_map": {d: (0.0 if p < 0.50 else 1.0) for d, p in zip(dates_l, preds)},
                }
                arms_by_fold[fn][f"{mname}__q20_flat"] = {
                    "action_mode": "max_exposure",
                    "exposure_map": {d: (0.0 if p < q20 else 1.0) for d, p in zip(dates_l, preds)},
                }
                arms_by_fold[fn][f"{mname}__soft_q"] = {
                    "action_mode": "max_exposure",
                    "exposure_map": {d: (0.0 if p < q20 else (0.5 if p < q40 else 1.0)) for d, p in zip(dates_l, preds)},
                }
            else:
                arms_by_fold[fn][f"{mname}__neg_pause"] = {
                    "action_mode": "pause_buy",
                    "exposure_map": {d: (0.0 if p < 0.0 else 1.0) for d, p in zip(dates_l, preds)},
                }
                arms_by_fold[fn][f"{mname}__neg_flat"] = {
                    "action_mode": "max_exposure",
                    "exposure_map": {d: (0.0 if p < 0.0 else 1.0) for d, p in zip(dates_l, preds)},
                }
                arms_by_fold[fn][f"{mname}__q20_half"] = {
                    "action_mode": "max_exposure",
                    "exposure_map": {d: (0.5 if p < q20 else 1.0) for d, p in zip(dates_l, preds)},
                }
    return arms_by_fold


def run_tier2ac(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    daily_df = pd.read_parquet(out_dir / "daily_panel.parquet")
    t0 = time.perf_counter()
    preds_store, metrics_store = _train_daily_meta_predictions(daily_df)
    print(f"[tier2ac] Trained {len(metrics_store)} daily meta-models in {time.perf_counter()-t0:.1f}s", flush=True)
    for name, m in metrics_store.items():
        extra = ""
        if m["tier"] == "2C":
            extra = f" prec20={m.get('oos_precision_top20', float('nan')):.3f} rec20={m.get('oos_recall_top20', float('nan')):.3f} br={m.get('oos_crash_base_rate', float('nan')):.3f}"
        print(
            f"  [OOS] {name:24s} auc={m['oos_auc']:.3f} brier={m['oos_brier']:.3f}(base {m['oos_brier_base']:.3f}) "
            f"ic={m['oos_ic']:+.3f} th={m['mean_tr_th_auto']:.3f}{extra}",
            flush=True,
        )

    arms_by_fold = _build_t2ac_arm_maps(preds_store)
    tasks = [
        (fn, arms_by_fold[fn], args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1000)
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_tier2ac_worker, t) for t in tasks]):
            fn, res = fut.result()
            by_fold[fn] = res
            print(f"[tier2ac] {fn:9s} backtested {len(res)} arms", flush=True)

    arm_names = list(by_fold[FOLD_NAMES_V2[0]].keys())
    by_arm = {name: {fn: by_fold[fn][name] for fn in ALL_FOLDS} for name in arm_names}
    base = by_arm["baseline"]
    summaries = {name: _summarize_vs_baseline(by_arm[name], base) for name in arm_names}
    out = {
        "model_metrics": metrics_store,
        "by_arm": by_arm,
        "summaries_v2": summaries,
    }
    (out_dir / "tier2ac_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (out_dir / "tier2ac_preds.json").write_text(json.dumps(preds_store), encoding="utf-8")
    print(f"[tier2ac] Backtests done in {time.perf_counter()-t1:.1f}s -> {out_dir / 'tier2ac_summary.json'}", flush=True)


def _load_panel_170_subset(panel_dir: Path, rows: np.ndarray) -> np.ndarray:
    return np.hstack(
        [
            np.asarray(np.load(panel_dir / "X_f71.npy", mmap_mode="r")[rows], dtype=np.float32),
            np.asarray(np.load(panel_dir / "X_extra.npy", mmap_mode="r")[rows], dtype=np.float32),
            np.asarray(np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")[rows], dtype=np.float32),
        ]
    )


def _sample_rows_by_day(idx: np.ndarray, dates_all: np.ndarray, max_per_day: int, seed: int) -> np.ndarray:
    if max_per_day <= 0 or len(idx) == 0:
        return idx
    rng = np.random.default_rng(seed)
    d = dates_all[idx]
    _, starts = np.unique(d, return_index=True)
    ends = np.append(starts[1:], len(idx))
    kept = []
    for a, b in zip(starts, ends):
        if b - a <= max_per_day:
            kept.append(idx[a:b])
        else:
            sel = rng.choice(b - a, size=max_per_day, replace=False)
            kept.append(idx[a + np.sort(sel)])
    return np.concatenate(kept)


def _train_tier2b_preds(
    panel_dir: Path,
    preds_root: Path,
    out_dir: Path,
    device: str,
    max_per_day_exp: int,
    max_per_day_hy: int,
    max_bin: int,
) -> dict[str, Any]:
    import xgboost as xgb

    t2b_dir = out_dir / "tier2b_preds"
    t2b_dir.mkdir(parents=True, exist_ok=True)
    dates = np.load(panel_dir / "dates.npy")
    codes = np.load(panel_dir / "codes.npy")
    y10_m = np.load(panel_dir / "y10.npy", mmap_mode="r")
    b_dir = preds_root / "exp_blend_20261226" / "preds" / "B_40exp_60hy"
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_pr = meta["extra_cols"].index("log_raw_price")

    fold_metrics: dict[str, dict[str, Any]] = {}
    all_stats: dict[str, dict[str, list[np.ndarray]]] = {
        "pos_all": {"y": [], "p": []},
        "pos_top100": {"y": [], "p": []},
        "tail_all": {"y": [], "p": []},
        "tail_top100": {"y": [], "p": []},
    }

    for fn in ALL_FOLDS:
        npz_out = t2b_dir / f"{fn}.npz"
        t0 = time.perf_counter()
        f_exp = _get_fold(fn, "expanding")
        i0 = int(np.searchsorted(dates, np.datetime64(f_exp.test_start, "D"), side="left"))
        i1 = int(np.searchsorted(dates, np.datetime64(f_exp.test_end, "D"), side="right"))
        te_rows = np.arange(i0, i1, dtype=np.int64)
        d_te = dates[te_rows]
        c_te = codes[te_rows]
        y_te = np.asarray(y10_m[te_rows], dtype=np.float64)

        if npz_out.exists():
            saved = np.load(npz_out, allow_pickle=True)
            p_pos = np.asarray(saved["p_pos"], dtype=np.float64)
            p_tail = np.asarray(saved["p_tail"], dtype=np.float64)
            elapsed = 0.0
        else:
            x_te = _load_panel_170_subset(panel_dir, te_rows)
            dte = xgb.DMatrix(x_te)
            del x_te

            preds_dict: dict[str, np.ndarray] = {}
            for target_name in ("pos", "tail"):
                arm_preds = {}
                for proto, mpd in (("expanding", max_per_day_exp), ("half_year", max_per_day_hy)):
                    fold = _get_fold(fn, proto)
                    tr_idx = _safe_slice(dates, fold.train_start, fold.train_end, GUARD_DAYS)
                    va_idx = _safe_slice(dates, fold.val_start, fold.val_end, GUARD_DAYS)
                    y_tr_raw = np.asarray(y10_m[tr_idx], dtype=np.float32)
                    tr_idx = tr_idx[np.isfinite(y_tr_raw)]
                    y_va_raw = np.asarray(y10_m[va_idx], dtype=np.float32)
                    va_idx = va_idx[np.isfinite(y_va_raw)]
                    tr_idx = _sample_rows_by_day(tr_idx, dates, mpd, seed=42)
                    va_idx = _sample_rows_by_day(va_idx, dates, mpd, seed=123)
                    y_tr_f = np.asarray(y10_m[tr_idx], dtype=np.float32)
                    y_va_f = np.asarray(y10_m[va_idx], dtype=np.float32)
                    if target_name == "pos":
                        y_tr_b = (y_tr_f > 0.0).astype(np.float32)
                        y_va_b = (y_va_f > 0.0).astype(np.float32)
                    else:
                        y_tr_b = (y_tr_f < -0.10).astype(np.float32)
                        y_va_b = (y_va_f < -0.10).astype(np.float32)
                    x_tr = _load_panel_170_subset(panel_dir, tr_idx)
                    x_va = _load_panel_170_subset(panel_dir, va_idx)
                    dtr = xgb.QuantileDMatrix(x_tr, label=y_tr_b, max_bin=max_bin)
                    dva = xgb.QuantileDMatrix(x_va, label=y_va_b, ref=dtr, max_bin=max_bin)
                    del x_tr, x_va
                    gc.collect()
                    params = {
                        "objective": "binary:logistic",
                        "eval_metric": "logloss",
                        "tree_method": "hist",
                        "device": device,
                        "max_bin": max_bin,
                        "learning_rate": 0.05,
                        "max_depth": 4,
                        "subsample": 0.8,
                        "colsample_bytree": 0.7,
                        "reg_lambda": 25.0,
                        "min_child_weight": 100.0,
                        "seed": 42,
                        "nthread": 8,
                    }
                    bst = xgb.train(
                        params,
                        dtr,
                        num_boost_round=300,
                        evals=[(dva, "val")],
                        early_stopping_rounds=25,
                        verbose_eval=False,
                    )
                    arm_preds[proto] = bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)).astype(np.float32)
                    del bst, dtr, dva
                    gc.collect()
                preds_dict[target_name] = 0.40 * arm_preds["expanding"] + 0.60 * arm_preds["half_year"]
            del dte
            gc.collect()
            p_pos = preds_dict["pos"].astype(np.float64)
            p_tail = preds_dict["tail"].astype(np.float64)
            np.savez(npz_out, dates=d_te, codes=c_te, p_pos=preds_dict["pos"], p_tail=preds_dict["tail"], y_te=y_te.astype(np.float32))
            elapsed = time.perf_counter() - t0

        # Evaluate overall and specifically inside B4060 p10 Top100.
        yb_pos = np.where(np.isfinite(y_te), (y_te > 0.0).astype(np.float64), np.nan)
        yb_tail = np.where(np.isfinite(y_te), (y_te < -0.10).astype(np.float64), np.nan)
        b_npz = np.load(b_dir / f"{fn}.npz", allow_pickle=True)
        b_scores = np.asarray(b_npz["exp_ret"], dtype=np.float64)
        b_dates = np.asarray(b_npz["dates"]).astype("datetime64[D]").astype(str)
        b_codes = np.asarray(b_npz["codes"]).astype(str)
        amt_te = np.asarray(x_ext_m[i0:i1, i_amt], dtype=np.float64)
        pr_te = np.exp(np.asarray(x_ext_m[i0:i1, i_pr], dtype=np.float64))
        p10_te = (amt_te >= MIN_AMT_PCT) & (pr_te >= MIN_PRICE)

        # Build fast lookup from B4060 top100 p10 per day.
        top100_mask = np.zeros(len(te_rows), dtype=bool)
        if len(b_scores) == len(te_rows):
            d_str = d_te.astype("datetime64[D]").astype(str)
            _, st = np.unique(d_str, return_index=True)
            en = np.append(st[1:], len(d_str))
            for a, b in zip(st, en):
                ok_d = np.flatnonzero(p10_te[a:b])
                if len(ok_d) == 0:
                    continue
                sub_s = b_scores[a:b][ok_d]
                sel = ok_d[np.argsort(-sub_s)[:100]]
                top100_mask[a + sel] = True
        else:
            # Align by (date, code) if shapes ever differ.
            b_map: dict[tuple[str, str], float] = dict(zip(zip(b_dates.tolist(), b_codes.tolist()), b_scores.tolist()))
            d_str = d_te.astype("datetime64[D]").astype(str)
            c_str = c_te.astype(str)
            aligned = np.array([b_map.get((ds, cs), -1e9) for ds, cs in zip(d_str, c_str)], dtype=np.float64)
            _, st = np.unique(d_str, return_index=True)
            en = np.append(st[1:], len(d_str))
            for a, b in zip(st, en):
                ok_d = np.flatnonzero(p10_te[a:b])
                if len(ok_d) == 0:
                    continue
                sel = ok_d[np.argsort(-aligned[a:b][ok_d])[:100]]
                top100_mask[a + sel] = True

        fold_metrics[fn] = {
            "pos_auc_all": _safe_auc(yb_pos, p_pos),
            "pos_auc_top100": _safe_auc(yb_pos[top100_mask], p_pos[top100_mask]),
            "pos_brier_all": _safe_brier(yb_pos, p_pos),
            "pos_pass50_top100": float(np.mean(p_pos[top100_mask] >= 0.50)) if top100_mask.any() else float("nan"),
            "pos_mean_top100": float(np.mean(p_pos[top100_mask])) if top100_mask.any() else float("nan"),
            "tail_auc_all": _safe_auc(yb_tail, p_tail),
            "tail_auc_top100": _safe_auc(yb_tail[top100_mask], p_tail[top100_mask]),
            "tail_brier_all": _safe_brier(yb_tail, p_tail),
            "tail_mean_top100": float(np.mean(p_tail[top100_mask])) if top100_mask.any() else float("nan"),
            "elapsed_s": elapsed,
        }
        if fn in FOLD_NAMES_V2 or fn in ("F11", "F12", "F13_POST"):
            all_stats["pos_all"]["y"].append(yb_pos)
            all_stats["pos_all"]["p"].append(p_pos)
            all_stats["pos_top100"]["y"].append(yb_pos[top100_mask])
            all_stats["pos_top100"]["p"].append(p_pos[top100_mask])
            all_stats["tail_all"]["y"].append(yb_tail)
            all_stats["tail_all"]["p"].append(p_tail)
            all_stats["tail_top100"]["y"].append(yb_tail[top100_mask])
            all_stats["tail_top100"]["p"].append(p_tail[top100_mask])
        print(
            f"[tier2b-train] {fn:9s} ({elapsed:4.1f}s) pos_auc={fold_metrics[fn]['pos_auc_all']:.3f}"
            f"(top100={fold_metrics[fn]['pos_auc_top100']:.3f}) "
            f"tail_auc={fold_metrics[fn]['tail_auc_all']:.3f}(top100={fold_metrics[fn]['tail_auc_top100']:.3f}) "
            f"pass50={fold_metrics[fn]['pos_pass50_top100']*100:4.1f}%",
            flush=True,
        )

    pooled = {}
    for k, d in all_stats.items():
        cy = np.concatenate(d["y"])
        cp = np.concatenate(d["p"])
        pooled[k] = {
            "auc": _safe_auc(cy, cp),
            "brier": _safe_brier(cy, cp),
            "base_rate": float(np.nanmean(cy)),
            "mean_pred": float(np.nanmean(cp)),
        }
    return {"device": device, "max_per_day_exp": max_per_day_exp, "max_per_day_hy": max_per_day_hy, "max_bin": max_bin, "per_fold": fold_metrics, "pooled": pooled}


def _tier2b_bt_worker(args: tuple[str, str, str, str, str, str, str, str, int]) -> tuple[str, dict[str, dict[str, Any]]]:
    fn, out_dir_s, panel_dir_s, preds_root_s, raw_dir, status_db, index_dir, dummy_pq, thr = args
    bundle = _build_fold_context_bundle(
        fn, Path(panel_dir_s), Path(preds_root_s), raw_dir, status_db, index_dir, dummy_pq
    )
    saved = np.load(Path(out_dir_s) / "tier2b_preds" / f"{fn}.npz", allow_pickle=True)
    d_str = np.asarray(saved["dates"]).astype("datetime64[D]").astype(str)
    c_str = np.asarray(saved["codes"]).astype(str)
    p_pos = np.asarray(saved["p_pos"], dtype=np.float64)
    p_tail = np.asarray(saved["p_tail"], dtype=np.float64)
    liq_map = bundle["liq_map"]

    def _build_filtered_map(mask: np.ndarray) -> dict[_date, frozenset[str]]:
        out: dict[_date, set[str]] = {}
        for ds, cs, fl in zip(d_str, c_str, mask):
            if fl:
                dt = _date.fromisoformat(ds)
                if cs in liq_map.get(dt, frozenset()):
                    out.setdefault(dt, set()).add(cs)
        return {k: frozenset(v) for k, v in out.items()}

    # Build Top100 mean P(y10>0) daily market gate from B4060 ranking.
    cache = bundle["cache"]
    p_map: dict[tuple[str, str], float] = dict(zip(zip(d_str.tolist(), c_str.tolist()), p_pos.tolist()))
    cd_str = np.asarray(cache["dates"]).astype("datetime64[D]").astype(str)
    cc_str = np.asarray(cache["codes"]).astype(str)
    c_scr = np.asarray(cache["exp_ret"], dtype=np.float64)
    top100_mean_p: dict[_date, float] = {}
    ud, st = np.unique(cd_str, return_index=True)
    en = np.append(st[1:], len(cd_str))
    for ds, a, b in zip(ud, st, en):
        dt = _date.fromisoformat(str(ds))
        lm = liq_map.get(dt, frozenset())
        pairs = [(c_scr[i], cc_str[i]) for i in range(a, b) if cc_str[i] in lm]
        pairs.sort(key=lambda x: -x[0])
        vals = [p_map[(str(ds), c)] for _, c in pairs[:100] if (str(ds), c) in p_map]
        if vals:
            top100_mean_p[dt] = float(np.mean(vals))

    liq_fn = lambda d, m=liq_map: m.get(d, frozenset())  # noqa: E731
    arms: list[dict[str, Any]] = [
        {"name": "baseline", "threshold": thr, "action_mode": "baseline"},
        {"name": "fixed_nav_only", "threshold": thr, "action_mode": "baseline", "buy_budget_denominator": "fixed_nav"},
    ]
    for p_th in (0.45, 0.50, 0.55):
        fm = _build_filtered_map(p_pos >= p_th)
        ffn = lambda d, m=fm: m.get(d, frozenset())  # noqa: E731
        tag = f"pos{int(round(p_th*100))}"
        arms.append({"name": f"{tag}_pre_filter", "threshold": thr, "buy_budget_denominator": "pre_filter", "buy_eligible_override": ffn})
        arms.append({"name": f"{tag}_fixed_nav", "threshold": thr, "buy_budget_denominator": "fixed_nav", "buy_eligible_override": ffn})
        arms.append({"name": f"{tag}_gate_flat", "threshold": thr, "action_mode": "max_exposure", "exposure_lookup": {d: (0.0 if v < p_th else 1.0) for d, v in top100_mean_p.items()}})
        arms.append({"name": f"{tag}_gate_pause", "threshold": thr, "action_mode": "pause_buy", "exposure_lookup": {d: (0.0 if v < p_th else 1.0) for d, v in top100_mean_p.items()}})
    for t_th in (0.20, 0.25, 0.30):
        fm = _build_filtered_map(p_tail <= t_th)
        ffn = lambda d, m=fm: m.get(d, frozenset())  # noqa: E731
        tag = f"tail{int(round(t_th*100))}"
        arms.append({"name": f"{tag}_pre_filter", "threshold": thr, "buy_budget_denominator": "pre_filter", "buy_eligible_override": ffn})
        arms.append({"name": f"{tag}_fixed_nav", "threshold": thr, "buy_budget_denominator": "fixed_nav", "buy_eligible_override": ffn})

    res: dict[str, dict[str, Any]] = {}
    for arm in arms:
        res[arm["name"]] = _run_arm_on_fold(
            cache=bundle["cache"],
            context=bundle["context"],
            dummy_pq=dummy_pq,
            raw_market_dir=raw_dir,
            b_dec=bundle["b_dec"],
            b_act=bundle["b_act"],
            n_days=len(bundle["days"]),
            liq_lookup=liq_fn,
            arm_spec=arm,
        )
    return fn, res


def run_tier2b(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    train_meta = _train_tier2b_preds(
        Path(args.panel_dir),
        Path(args.preds_root),
        out_dir,
        device=args.tier2b_device,
        max_per_day_exp=args.tier2b_mpd_exp,
        max_per_day_hy=args.tier2b_mpd_hy,
        max_bin=args.tier2b_max_bin,
    )
    print("\n[tier2b] Pooled OOS metrics:", json.dumps(train_meta["pooled"], indent=2), flush=True)

    t1 = time.perf_counter()
    tasks = [
        (fn, str(out_dir), args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1000)
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_tier2b_bt_worker, t) for t in tasks]):
            fn, res = fut.result()
            by_fold[fn] = res
            print(f"[tier2b-bt] {fn:9s} finished {len(res)} arms", flush=True)
    arm_names = list(by_fold[FOLD_NAMES_V2[0]].keys())
    by_arm = {name: {fn: by_fold[fn][name] for fn in ALL_FOLDS} for name in arm_names}
    base = by_arm["baseline"]
    summaries = {name: _summarize_vs_baseline(by_arm[name], base) for name in arm_names}
    out = {"train_meta": train_meta, "by_arm": by_arm, "summaries_v2": summaries}
    (out_dir / "tier2b_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[tier2b] Backtests done in {time.perf_counter()-t1:.1f}s -> {out_dir / 'tier2b_summary.json'}", flush=True)


def run_thr1200(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    # Collect explicit winner list from CLI or auto-select top arms from Tier 1 / 2 summaries.
    selected_t1 = list(args.t1_arms) if args.t1_arms else []
    selected_t2ac = list(args.t2ac_arms) if args.t2ac_arms else []
    selected_t2b = list(args.t2b_arms) if args.t2b_arms else []
    selected_t2d = list(args.t2d_arms) if args.t2d_arms else []

    out: dict[str, Any] = {}
    if selected_t1:
        tasks = [
            (fn, str(out_dir), args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1200, ["baseline", *selected_t1])
            for fn in ALL_FOLDS
        ]
        bf: dict[str, dict[str, dict[str, Any]]] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            for fut in as_completed([pool.submit(_tier1_worker, t) for t in tasks]):
                fn, res, _ = fut.result()
                bf[fn] = res
        arms = list(bf[FOLD_NAMES_V2[0]].keys())
        by_arm = {a: {fn: bf[fn][a] for fn in ALL_FOLDS} for a in arms}
        out["tier1_t1200"] = {"by_arm": by_arm, "summaries_v2": {a: _summarize_vs_baseline(by_arm[a], by_arm["baseline"]) for a in arms}}

    if selected_t2ac and (out_dir / "tier2ac_preds.json").exists():
        preds_store = json.loads((out_dir / "tier2ac_preds.json").read_text(encoding="utf-8"))
        arms_by_fold = _build_t2ac_arm_maps(preds_store)
        keep = {"baseline", *selected_t2ac}
        tasks2 = [
            (fn, {k: v for k, v in arms_by_fold[fn].items() if k in keep}, args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1200)
            for fn in ALL_FOLDS
        ]
        bf2: dict[str, dict[str, dict[str, Any]]] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks2))) as pool:
            for fut in as_completed([pool.submit(_tier2ac_worker, t) for t in tasks2]):
                fn, res = fut.result()
                bf2[fn] = res
        arms2 = list(bf2[FOLD_NAMES_V2[0]].keys())
        by_arm2 = {a: {fn: bf2[fn][a] for fn in ALL_FOLDS} for a in arms2}
        out["tier2ac_t1200"] = {"by_arm": by_arm2, "summaries_v2": {a: _summarize_vs_baseline(by_arm2[a], by_arm2["baseline"]) for a in arms2}}

    if selected_t2b and (out_dir / "tier2b_preds").exists():
        tasks3 = [
            (fn, str(out_dir), args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1200)
            for fn in ALL_FOLDS
        ]
        bf3: dict[str, dict[str, dict[str, Any]]] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks3))) as pool:
            for fut in as_completed([pool.submit(_tier2b_bt_worker, t) for t in tasks3]):
                fn, res = fut.result()
                bf3[fn] = {k: v for k, v in res.items() if k == "baseline" or k in selected_t2b}
        arms3 = list(bf3[FOLD_NAMES_V2[0]].keys())
        by_arm3 = {a: {fn: bf3[fn][a] for fn in ALL_FOLDS} for a in arms3}
        out["tier2b_t1200"] = {"by_arm": by_arm3, "summaries_v2": {a: _summarize_vs_baseline(by_arm3[a], by_arm3["baseline"]) for a in arms3}}

    if selected_t2d and (out_dir / "tier2d_preds.json").exists():
        preds_d = json.loads((out_dir / "tier2d_preds.json").read_text(encoding="utf-8"))
        arms_by_fold_d = _build_t2d_arm_maps(preds_d)
        keep_d = {"baseline", *selected_t2d}
        tasks_d = [
            (fn, {k: v for k, v in arms_by_fold_d[fn].items() if k in keep_d}, args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1200)
            for fn in ALL_FOLDS
        ]
        bf_d: dict[str, dict[str, dict[str, Any]]] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks_d))) as pool:
            for fut in as_completed([pool.submit(_tier2ac_worker, t) for t in tasks_d]):
                fn, res = fut.result()
                bf_d[fn] = res
        arms_d = list(bf_d[FOLD_NAMES_V2[0]].keys())
        by_arm_d = {a: {fn: bf_d[fn][a] for fn in ALL_FOLDS} for a in arms_d}
        out["tier2d_t1200"] = {"by_arm": by_arm_d, "summaries_v2": {a: _summarize_vs_baseline(by_arm_d[a], by_arm_d["baseline"]) for a in arms_d}}

    (out_dir / "thr1200_checks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[thr1200] Done -> {out_dir / 'thr1200_checks.json'}", flush=True)


def _load_or_build_cash_rank_daily(out_dir: Path, panel_dir: Path, preds_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache_path = out_dir / "cash_rank_daily.parquet"
    meta_path = out_dir / "cash_rank_meta.json"
    if cache_path.exists() and meta_path.exists():
        return pd.read_parquet(cache_path), json.loads(meta_path.read_text(encoding="utf-8"))
    if cache_path.exists():
        cdf = pd.read_parquet(cache_path)
    else:
        meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
        dates_all = np.load(panel_dir / "dates.npy")
        codes_all = np.load(panel_dir / "codes.npy")
        xext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
        y10_m = np.load(panel_dir / "y10.npy", mmap_mode="r")
        i_amt = meta["extra_cols"].index("cs_log_amt_20d")
        i_lpr = meta["extra_cols"].index("log_raw_price")
        uniq_dates, starts = np.unique(dates_all, return_index=True)
        ends = np.append(starts[1:], len(dates_all))
        rows = []
        for c0 in range(0, len(uniq_dates), 300):
            c1 = min(len(uniq_dates), c0 + 300)
            r0, r1 = int(starts[c0]), int(ends[c1 - 1])
            xext_c = np.asarray(xext_m[r0:r1, [i_amt, i_lpr]], dtype=np.float64)
            y10_c = np.asarray(y10_m[r0:r1], dtype=np.float64)
            for k in range(c0, c1):
                a, b = int(starts[k]) - r0, int(ends[k]) - r0
                ok = (xext_c[a:b, 0] >= MIN_AMT_PCT) & (np.exp(xext_c[a:b, 1]) >= MIN_PRICE) & np.isfinite(y10_c[a:b])
                yd = y10_c[a:b][ok]
                rows.append(
                    {
                        "date": pd.Timestamp(uniq_dates[k]).strftime("%Y-%m-%d"),
                        "cash_rank_t": float(np.mean(yd < R_CASH_10D)) if len(yd) else float("nan"),
                        "cash_rank_hurdle_t": float(np.mean(yd < R_HURDLE_10D)) if len(yd) else float("nan"),
                        "p10_y10_med": float(np.median(yd)) if len(yd) else float("nan"),
                        "p10_y10_p98": float(np.percentile(yd, 98)) if len(yd) else float("nan"),
                        "p10_n_valid_y": int(len(yd)),
                    }
                )
        row_date_map = {pd.Timestamp(u).strftime("%Y-%m-%d"): (int(s), int(e)) for u, s, e in zip(uniq_dates, starts, ends)}
        b_dir = preds_root / "exp_blend_20261226" / "preds" / "B_40exp_60hy"
        t_rows = []
        for fn in [*FOLD_NAMES_V2, "F11", "F12", "F13_POST"]:
            pb = np.load(b_dir / f"{fn}.npz", allow_pickle=True)
            d_str = np.asarray(pb["dates"]).astype("datetime64[D]").astype(str)
            c_str = np.asarray(pb["codes"]).astype(str)
            sb = np.asarray(pb["exp_ret"], dtype=np.float64)
            yb = np.asarray(pb["true_ret"], dtype=np.float64)
            order = np.argsort(d_str, kind="mergesort")
            d_str, c_str, sb, yb = d_str[order], c_str[order], sb[order], yb[order]
            ud, st = np.unique(d_str, return_index=True)
            en = np.append(st[1:], len(d_str))
            for ds, a, b in zip(ud, st, en):
                if str(ds) not in row_date_map:
                    continue
                r0, r1 = row_date_map[str(ds)]
                p_codes = np.asarray(codes_all[r0:r1]).astype(str)
                amt_d = np.asarray(xext_m[r0:r1, i_amt], dtype=np.float64)
                pr_d = np.exp(np.asarray(xext_m[r0:r1, i_lpr], dtype=np.float64))
                p10_set = set(p_codes[(amt_d >= MIN_AMT_PCT) & (pr_d >= MIN_PRICE)].tolist())
                mask = np.array([c in p10_set for c in c_str[a:b]], dtype=bool)
                if mask.sum() < 120:
                    continue
                sb_m, yb_m = sb[a:b][mask], yb[a:b][mask]
                idx_desc = np.argsort(-sb_m)
                y10_ok = yb_m[idx_desc[:10]]
                y10_ok = y10_ok[np.isfinite(y10_ok)]
                y100_ok = yb_m[idx_desc[:100]]
                y100_ok = y100_ok[np.isfinite(y100_ok)]
                t_rows.append(
                    {
                        "date": str(ds),
                        "fold": fn,
                        "top10_y10_mean": float(np.mean(y10_ok)) if len(y10_ok) else float("nan"),
                        "top10_y10_med": float(np.median(y10_ok)) if len(y10_ok) else float("nan"),
                        "top10_beat_cash_frac": float(np.mean(y10_ok > R_CASH_10D)) if len(y10_ok) else float("nan"),
                        "top100_y10_mean": float(np.mean(y100_ok)) if len(y100_ok) else float("nan"),
                        "top100_y10_med": float(np.median(y100_ok)) if len(y100_ok) else float("nan"),
                        "top100_beat_cash_frac": float(np.mean(y100_ok > R_CASH_10D)) if len(y100_ok) else float("nan"),
                        "pool_beat_cash_frac": float(np.mean(yb_m[np.isfinite(yb_m)] > R_CASH_10D)) if np.isfinite(yb_m).any() else float("nan"),
                    }
                )
        cdf = pd.DataFrame(rows).merge(pd.DataFrame(t_rows), on="date", how="left")
        cdf.to_parquet(cache_path, index=False)

    # Summarize bear-day empirical behavior.
    bear_stats: dict[str, Any] = {}
    for thr in (0.70, 0.80, 0.90):
        sub = cdf[(cdf["cash_rank_t"] > thr) & cdf["top10_y10_mean"].notna()]
        entry: dict[str, Any] = {
            "all": {
                "n": int(len(sub)),
                "t10_mean": float(sub["top10_y10_mean"].mean()) if len(sub) else float("nan"),
                "t10_med": float(sub["top10_y10_mean"].median()) if len(sub) else float("nan"),
                "t10_beat_cash": float((sub["top10_y10_mean"] > R_CASH_10D).mean()) if len(sub) else float("nan"),
                "t100_mean": float(sub["top100_y10_mean"].mean()) if len(sub) else float("nan"),
                "t100_med": float(sub["top100_y10_mean"].median()) if len(sub) else float("nan"),
                "t100_beat_cash": float((sub["top100_y10_mean"] > R_CASH_10D).mean()) if len(sub) else float("nan"),
            }
        }
        for fn in ("F3", "F4", "F13_POST"):
            sf = sub[sub["fold"] == fn]
            entry[fn] = {
                "n": int(len(sf)),
                "t10_mean": float(sf["top10_y10_mean"].mean()) if len(sf) else float("nan"),
                "t10_med": float(sf["top10_y10_mean"].median()) if len(sf) else float("nan"),
                "t10_beat_cash": float((sf["top10_y10_mean"] > R_CASH_10D).mean()) if len(sf) else float("nan"),
                "t100_mean": float(sf["top100_y10_mean"].mean()) if len(sf) else float("nan"),
                "t100_beat_cash": float((sf["top100_y10_mean"] > R_CASH_10D).mean()) if len(sf) else float("nan"),
            }
        bear_stats[f"gt_{int(thr*100)}"] = entry
    cr_meta = {
        "r_cash_ann": R_CASH_ANN,
        "r_cash_10d": R_CASH_10D,
        "r_hurdle_10d": R_HURDLE_10D,
        "cash_rank_quantiles": {
            str(q): float(np.nanpercentile(cdf["cash_rank_t"].dropna(), q))
            for q in (0, 10, 25, 50, 75, 80, 90, 95, 98, 99, 100)
        },
        "bear_stats": bear_stats,
    }
    meta_path.write_text(json.dumps(cr_meta, indent=2), encoding="utf-8")
    return cdf, cr_meta


def _apply_hysteresis(preds: np.ndarray, *, buy_thr: float, sell_thr: float, low_exp: float) -> list[float]:
    """Causal dual-threshold hysteresis: exit to ``low_exp`` when pred >= sell_thr, re-enter when pred <= buy_thr."""
    out: list[float] = []
    risk_off = False
    for p in preds:
        if not risk_off and p >= sell_thr:
            risk_off = True
        elif risk_off and p <= buy_thr:
            risk_off = False
        out.append(low_exp if risk_off else 1.0)
    return out


def _train_tier2d_models(daily_df: pd.DataFrame, cr_df: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    import xgboost as xgb
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    mdf = daily_df.merge(cr_df[["date", "cash_rank_t"]], on="date", how="left")
    dates_s = mdf["date"].to_numpy(dtype=str)
    X_base = mdf[DAILY_BASE_FEATURES].to_numpy(dtype=np.float64)
    X_port = mdf[[*DAILY_BASE_FEATURES, *DAILY_PORTFOLIO_EXTRA_FEATURES]].to_numpy(dtype=np.float64)
    y_cr = mdf["cash_rank_t"].to_numpy(dtype=np.float64)
    y_t100 = mdf["y_top100_10d"].to_numpy(dtype=np.float64)

    cr_specs = [
        ("cr_rbe", X_base, "ridge", "expanding", False),
        ("cr_rb2y", X_base, "ridge", "roll2y", False),
        ("cr_xbe", X_base, "xgb", "expanding", False),
        ("cr_xb2y", X_base, "xgb", "roll2y", False),
        ("cr_rp", X_port, "ridge", "expanding", True),
    ]
    preds_store: dict[str, dict[str, Any]] = {}
    metrics_store: dict[str, Any] = {}

    for mname, Xm, mtype, win, req_port in cr_specs:
        per_fold: dict[str, dict[str, Any]] = {}
        cat_p, cat_y = [], []
        for fn in ALL_FOLDS:
            f = _get_fold(fn, "expanding")
            tr_pool = np.flatnonzero(dates_s <= f.val_end)[:-GUARD_DAYS]
            if win == "roll2y":
                tr_pool = tr_pool[-504:]
            tr_ok = tr_pool[np.isfinite(y_cr[tr_pool])]
            if req_port:
                tr_ok = tr_ok[np.isfinite(mdf["e3_e6_corr"].to_numpy()[tr_ok])]
            te_idx = np.flatnonzero((dates_s >= f.test_start) & (dates_s <= f.test_end))
            if len(tr_ok) < 60:
                per_fold[fn] = {"dates": dates_s[te_idx].tolist(), "pred": [0.5] * len(te_idx), "active": False, "q80": 1.0, "q90": 1.0}
                continue
            med = np.nanmedian(Xm[tr_ok], axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            X_tr = np.where(np.isfinite(Xm[tr_ok]), Xm[tr_ok], med)
            X_te = np.where(np.isfinite(Xm[te_idx]), Xm[te_idx], med)
            y_tr = y_cr[tr_ok]
            y_te = y_cr[te_idx]
            if mtype == "ridge":
                sc = StandardScaler().fit(X_tr)
                reg = Ridge(alpha=100.0).fit(sc.transform(X_tr), y_tr)
                te_p = np.clip(reg.predict(sc.transform(X_te)), 0.0, 1.0)
                mid = len(y_tr) // 2
                if mid >= 40:
                    tr_p = np.full(len(y_tr), np.nan)
                    sa = StandardScaler().fit(X_tr[:mid])
                    tr_p[mid:] = np.clip(Ridge(alpha=100.0).fit(sa.transform(X_tr[:mid]), y_tr[:mid]).predict(sa.transform(X_tr[mid:])), 0.0, 1.0)
                    sb = StandardScaler().fit(X_tr[mid:])
                    tr_p[:mid] = np.clip(Ridge(alpha=100.0).fit(sb.transform(X_tr[mid:]), y_tr[mid:]).predict(sb.transform(X_tr[:mid])), 0.0, 1.0)
                else:
                    tr_p = np.clip(reg.predict(sc.transform(X_tr)), 0.0, 1.0)
            else:
                xgb_kw = {
                    "n_estimators": 60,
                    "max_depth": 2,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.7,
                    "reg_lambda": 20.0,
                    "min_child_weight": 20.0,
                    "tree_method": "hist",
                    "device": "cpu",
                    "n_jobs": 4,
                    "random_state": 42,
                }
                reg = xgb.XGBRegressor(**xgb_kw).fit(X_tr, y_tr)
                te_p = np.clip(reg.predict(X_te), 0.0, 1.0)
                tr_p = np.clip(reg.predict(X_tr), 0.0, 1.0)
            vtp = tr_p[np.isfinite(tr_p)]
            q80, q90 = float(np.percentile(vtp, 80)), float(np.percentile(vtp, 90))
            per_fold[fn] = {
                "dates": dates_s[te_idx].tolist(),
                "pred": [float(v) for v in te_p],
                "active": True,
                "q80": q80,
                "q90": q90,
            }
            if fn != "OOD_1M":
                cat_p.append(te_p)
                cat_y.append(y_te)
        cp = np.concatenate(cat_p)
        cy = np.concatenate(cat_y)
        ok = np.isfinite(cy)
        metrics_store[mname] = {
            "kind": "cash_rank",
            "oos_ic": _safe_spearman(cp[ok], cy[ok]),
            "oos_mae": float(mean_absolute_error(cy[ok], cp[ok])),
            "base_mae": float(mean_absolute_error(cy[ok], np.full(ok.sum(), float(np.mean(cy[ok]))))),
            "oos_rmse": float(root_mean_squared_error(cy[ok], cp[ok])),
            "base_rmse": float(root_mean_squared_error(cy[ok], np.full(ok.sum(), float(np.mean(cy[ok]))))),
            "pred_pct_gt_65": float(np.mean(cp > 0.65)),
            "pred_pct_gt_70": float(np.mean(cp > 0.70)),
            "pred_pct_gt_95": float(np.mean(cp > 0.95)),
            "pred_pct_gt_98": float(np.mean(cp > 0.98)),
            "pred_quantiles": {str(q): float(np.percentile(cp, q)) for q in (0, 50, 80, 90, 95, 99, 100)},
        }
        preds_store[mname] = {"kind": "cash_rank", "folds": per_fold}

    # Portfolio-level hurdle classification: y_top100_10d > r_cash_10d + 0.0025 vs > 0.
    for hname, hthr in (("t2a_port_gt0", 0.0), ("t2a_port_hurdle", R_HURDLE_10D)):
        yb = np.where(np.isfinite(y_t100), (y_t100 > hthr).astype(np.float64), np.nan)
        per_fold = {}
        cat_p, cat_y = [], []
        for fn in ALL_FOLDS:
            f = _get_fold(fn, "expanding")
            tr_ok = np.flatnonzero(dates_s <= f.val_end)[:-GUARD_DAYS]
            tr_ok = tr_ok[np.isfinite(yb[tr_ok])]
            te_idx = np.flatnonzero((dates_s >= f.test_start) & (dates_s <= f.test_end))
            if len(tr_ok) < 60 or len(np.unique(yb[tr_ok])) < 2:
                per_fold[fn] = {"dates": dates_s[te_idx].tolist(), "pred": [0.5] * len(te_idx), "active": False, "q20": 0.0, "q40": 0.0}
                continue
            med = np.nanmedian(X_port[tr_ok], axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            X_tr = np.where(np.isfinite(X_port[tr_ok]), X_port[tr_ok], med)
            X_te = np.where(np.isfinite(X_port[te_idx]), X_port[te_idx], med)
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sc.transform(X_tr), yb[tr_ok].astype(int))
            te_p = clf.predict_proba(sc.transform(X_te))[:, 1]
            tr_p = np.full(len(tr_ok), np.nan)
            mid = len(tr_ok) // 2
            if mid >= 40 and len(np.unique(yb[tr_ok][:mid])) >= 2 and len(np.unique(yb[tr_ok][mid:])) >= 2:
                sa = StandardScaler().fit(X_tr[:mid])
                tr_p[mid:] = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sa.transform(X_tr[:mid]), yb[tr_ok][:mid].astype(int)).predict_proba(sa.transform(X_tr[mid:]))[:, 1]
                sb = StandardScaler().fit(X_tr[mid:])
                tr_p[:mid] = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sb.transform(X_tr[mid:]), yb[tr_ok][mid:].astype(int)).predict_proba(sb.transform(X_tr[:mid]))[:, 1]
            else:
                tr_p = clf.predict_proba(sc.transform(X_tr))[:, 1]
            vtp = tr_p[np.isfinite(tr_p)]
            per_fold[fn] = {
                "dates": dates_s[te_idx].tolist(),
                "pred": [float(v) for v in te_p],
                "active": True,
                "q20": float(np.percentile(vtp, 20)),
                "q40": float(np.percentile(vtp, 40)),
            }
            if fn != "OOD_1M":
                cat_p.append(te_p)
                cat_y.append(yb[te_idx])
        cp, cy = np.concatenate(cat_p), np.concatenate(cat_y)
        ok = np.isfinite(cy)
        metrics_store[hname] = {
            "kind": "port_hurdle",
            "hurdle": float(hthr),
            "base_rate": float(np.mean(cy[ok])),
            "oos_auc": _safe_auc(cy[ok], cp[ok]),
            "oos_brier": _safe_brier(cy[ok], cp[ok]),
            "oos_brier_base": float(np.var(cy[ok])),
            "oos_ic": _safe_spearman(cp[ok], cy[ok]),
        }
        preds_store[hname] = {"kind": "port_hurdle", "folds": per_fold}

    return preds_store, metrics_store


def _build_t2d_arm_maps(preds_store: dict[str, dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    arms_by_fold: dict[str, dict[str, dict[str, Any]]] = {fn: {} for fn in ALL_FOLDS}
    for fn in ALL_FOLDS:
        arms_by_fold[fn]["baseline"] = {"action_mode": "baseline", "exposure_map": {}}
    for mname, payload in preds_store.items():
        for fn in ALL_FOLDS:
            fp = payload["folds"][fn]
            ds = fp["dates"]
            ps = np.asarray(fp["pred"], dtype=np.float64)
            if payload["kind"] == "cash_rank":
                if not fp["active"]:
                    for suf, am in (
                        ("gt65_flat", "max_exposure"),
                        ("gt70_flat", "max_exposure"),
                        ("hyst_pause", "pause_buy"),
                        ("hyst_half", "max_exposure"),
                        ("hyst_flat", "max_exposure"),
                        ("q80h_q90f", "max_exposure"),
                    ):
                        arms_by_fold[fn][f"{mname}__{suf}"] = {"action_mode": am, "exposure_map": {}}
                    continue
                arms_by_fold[fn][f"{mname}__gt65_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p > 0.65 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{mname}__gt70_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p > 0.70 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{mname}__hyst_pause"] = {"action_mode": "pause_buy", "exposure_map": dict(zip(ds, _apply_hysteresis(ps, buy_thr=0.60, sell_thr=0.70, low_exp=0.0)))}
                arms_by_fold[fn][f"{mname}__hyst_half"] = {"action_mode": "max_exposure", "exposure_map": dict(zip(ds, _apply_hysteresis(ps, buy_thr=0.60, sell_thr=0.70, low_exp=0.5)))}
                arms_by_fold[fn][f"{mname}__hyst_flat"] = {"action_mode": "max_exposure", "exposure_map": dict(zip(ds, _apply_hysteresis(ps, buy_thr=0.60, sell_thr=0.70, low_exp=0.0)))}
                q80, q90 = fp["q80"], fp["q90"]
                arms_by_fold[fn][f"{mname}__q80h_q90f"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p >= q90 else (0.5 if p >= q80 else 1.0)) for d, p in zip(ds, ps)}}
                if mname == "cr_rb2y":
                    arms_by_fold[fn][f"{mname}__gt95_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p > 0.95 else 1.0) for d, p in zip(ds, ps)}}
            else:
                if not fp["active"]:
                    for suf, am in (("p50_pause", "pause_buy"), ("p50_flat", "max_exposure"), ("soft_q", "max_exposure")):
                        arms_by_fold[fn][f"{mname}__{suf}"] = {"action_mode": am, "exposure_map": {}}
                    continue
                q20, q40 = fp["q20"], fp["q40"]
                arms_by_fold[fn][f"{mname}__p50_pause"] = {"action_mode": "pause_buy", "exposure_map": {d: (0.0 if p < 0.50 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{mname}__p50_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p < 0.50 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{mname}__soft_q"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p < q20 else (0.5 if p < q40 else 1.0)) for d, p in zip(ds, ps)}}
    return arms_by_fold


def run_tier2d(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    daily_df = pd.read_parquet(out_dir / "daily_panel.parquet")
    cr_df, cr_meta = _load_or_build_cash_rank_daily(out_dir, Path(args.panel_dir), Path(args.preds_root))
    t0 = time.perf_counter()
    preds_store, metrics_store = _train_tier2d_models(daily_df, cr_df)
    print(f"[tier2d] Trained {len(metrics_store)} models in {time.perf_counter()-t0:.1f}s", flush=True)
    for k, m in metrics_store.items():
        if m["kind"] == "cash_rank":
            print(
                f"  [2D] {k:10s} IC={m['oos_ic']:+.3f} MAE={m['oos_mae']:.3f}(base {m['base_mae']:.3f}) "
                f"RMSE={m['oos_rmse']:.3f}(base {m['base_rmse']:.3f}) >0.70={m['pred_pct_gt_70']*100:.1f}% >0.95={m['pred_pct_gt_95']*100:.2f}%",
                flush=True,
            )
        else:
            print(
                f"  [2D] {k:16s} br={m['base_rate']:.3f} AUC={m['oos_auc']:.3f} Brier={m['oos_brier']:.3f}(base {m['oos_brier_base']:.3f})",
                flush=True,
            )

    arms_by_fold = _build_t2d_arm_maps(preds_store)
    tasks = [
        (fn, arms_by_fold[fn], args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1000)
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_tier2ac_worker, t) for t in tasks]):
            fn, res = fut.result()
            by_fold[fn] = res
            print(f"[tier2d] {fn:9s} backtested {len(res)} arms", flush=True)
    arm_names = list(by_fold[FOLD_NAMES_V2[0]].keys())
    by_arm = {name: {fn: by_fold[fn][name] for fn in ALL_FOLDS} for name in arm_names}
    base = by_arm["baseline"]
    summaries = {name: _summarize_vs_baseline(by_arm[name], base) for name in arm_names}
    # Off-ledger memo-only 1.1% reverse-repo interest estimate (does NOT alter backtest-core metrics).
    for name, s in summaries.items():
        memo_cash_ann_add = s["avg_cash_ratio"] * R_CASH_ANN
        s["memo_repo_1p1_med_ann_est"] = s["med_ann"] + memo_cash_ann_add
        s["memo_repo_1p1_d_ann_vs_base"] = memo_cash_ann_add - summaries["baseline"]["avg_cash_ratio"] * R_CASH_ANN
    out = {
        "cash_rank_meta": cr_meta,
        "model_metrics": metrics_store,
        "by_arm": by_arm,
        "summaries_v2": summaries,
    }
    (out_dir / "tier2d_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (out_dir / "tier2d_preds.json").write_text(json.dumps(preds_store), encoding="utf-8")
    print(f"[tier2d] Backtests done in {time.perf_counter()-t1:.1f}s -> {out_dir / 'tier2d_summary.json'}", flush=True)


_T2AC_CORE_ARMS = frozenset(
    {
        "baseline",
        "t2a_lr_p10_exp__p50_flat",
        "t2a_lr_p10_exp__q20_flat",
        "t2a_lr_p10_exp__soft_q",
        "t2a_lr_p10_2y__p50_flat",
        "t2a_lr_p10_2y__soft_q",
        "t2a_lr_p10_hy__p50_pause",
        "t2a_lr_p10_hy__p50_flat",
        "t2a_lr_p10_hy__q20_flat",
        "t2a_lr_p10_hy__soft_q",
        "t2a_ridge_p10_exp__neg_flat",
        "t2a_ridge_p10_exp__q20_half",
        "t2a_xgb_p10_exp__p50_flat",
        "t2a_xgb_p10_exp__soft_q",
        "t2a_lr_hs_exp__p50_flat",
        "t2a_lr_hs_exp__soft_q",
        "t2a_xgb_hs_exp__p50_flat",
        "t2a_port_lr_t100_exp__p50_pause",
        "t2a_port_lr_t100_exp__p50_flat",
        "t2a_port_lr_t100_exp__soft_q",
        "t2a_port_ridge_t100_exp__neg_flat",
        "t2c_lr_p10_crash_exp__q80_half",
        "t2c_lr_p10_crash_exp__q80_flat",
        "t2c_xgb_p10_crash_exp__q80_half",
        "t2c_xgb_p10_crash_exp__q80_flat",
        "t2c_xgb_p10_crash_exp__q90_flat",
        "t2c_xgb_hs_crash_exp__q80_half",
        "t2c_xgb_hs_crash_exp__q80_flat",
    }
)

_T2D_CORE_ARMS = frozenset(
    {
        "baseline",
        "cr_rbe__gt65_flat",
        "cr_rbe__gt70_flat",
        "cr_rbe__hyst_pause",
        "cr_rbe__hyst_half",
        "cr_rbe__hyst_flat",
        "cr_rbe__q80h_q90f",
        "cr_rb2y__hyst_flat",
        "cr_rb2y__gt95_flat",
        "cr_rb2y__q80h_q90f",
        "cr_xbe__hyst_flat",
        "cr_xbe__q80h_q90f",
        "cr_xb2y__hyst_flat",
        "cr_xb2y__q80h_q90f",
        "cr_rp__hyst_flat",
        "cr_rp__q80h_q90f",
        "t2a_port_gt0__p50_flat",
        "t2a_port_hurdle__p50_pause",
        "t2a_port_hurdle__p50_flat",
        "t2a_port_hurdle__soft_q",
    }
)


def run_tier2acd(args: argparse.Namespace) -> None:
    """Run Tier 2A, 2C, and 2D sharing one ``FoldExecutionContext`` per fold."""
    out_dir = Path(args.out_dir)
    daily_df = pd.read_parquet(out_dir / "daily_panel.parquet")
    cr_df, cr_meta = _load_or_build_cash_rank_daily(out_dir, Path(args.panel_dir), Path(args.preds_root))
    t0 = time.perf_counter()
    preds_ac, metrics_ac = _train_daily_meta_predictions(daily_df)
    preds_d, metrics_d = _train_tier2d_models(daily_df, cr_df)
    print(f"[tier2acd] Trained {len(metrics_ac)}+{len(metrics_d)} daily models in {time.perf_counter()-t0:.1f}s", flush=True)

    maps_ac = _build_t2ac_arm_maps(preds_ac)
    maps_d = _build_t2d_arm_maps(preds_d)
    merged_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for fn in ALL_FOLDS:
        m: dict[str, dict[str, Any]] = {}
        for k, v in maps_ac[fn].items():
            if k in _T2AC_CORE_ARMS:
                m[f"ac::{k}"] = v
        for k, v in maps_d[fn].items():
            if k in _T2D_CORE_ARMS:
                m[f"d::{k}"] = v
        merged_maps[fn] = m

    tasks = [
        (fn, merged_maps[fn], args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1000)
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_tier2ac_worker, t) for t in tasks]):
            fn, res = fut.result()
            by_fold[fn] = res
            print(f"[tier2acd] {fn:9s} backtested {len(res)} arms", flush=True)

    ac_names = sorted(k[4:] for k in by_fold[FOLD_NAMES_V2[0]] if k.startswith("ac::"))
    by_arm_ac = {name: {fn: by_fold[fn][f"ac::{name}"] for fn in ALL_FOLDS} for name in ac_names}
    sum_ac = {name: _summarize_vs_baseline(by_arm_ac[name], by_arm_ac["baseline"]) for name in ac_names}
    (out_dir / "tier2ac_summary.json").write_text(
        json.dumps({"model_metrics": metrics_ac, "by_arm": by_arm_ac, "summaries_v2": sum_ac}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "tier2ac_preds.json").write_text(json.dumps(preds_ac), encoding="utf-8")

    d_names = sorted(k[3:] for k in by_fold[FOLD_NAMES_V2[0]] if k.startswith("d::"))
    by_arm_d = {name: {fn: by_fold[fn][f"d::{name}"] for fn in ALL_FOLDS} for name in d_names}
    sum_d = {name: _summarize_vs_baseline(by_arm_d[name], by_arm_d["baseline"]) for name in d_names}
    for name, s in sum_d.items():
        memo_cash_ann_add = s["avg_cash_ratio"] * R_CASH_ANN
        s["memo_repo_1p1_med_ann_est"] = s["med_ann"] + memo_cash_ann_add
        s["memo_repo_1p1_d_ann_vs_base"] = memo_cash_ann_add - sum_d["baseline"]["avg_cash_ratio"] * R_CASH_ANN
    (out_dir / "tier2d_summary.json").write_text(
        json.dumps({"cash_rank_meta": cr_meta, "model_metrics": metrics_d, "by_arm": by_arm_d, "summaries_v2": sum_d}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "tier2d_preds.json").write_text(json.dumps(preds_d), encoding="utf-8")
    print(f"[tier2acd] Done in {time.perf_counter()-t1:.1f}s ({len(ac_names)}+{len(d_names)} arms)", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cash/exposure policy evaluation for B4060_p10")
    p.add_argument("--stage", choices=("tier0", "tier1", "tier2ac", "tier2b", "tier2d", "tier2acd", "thr1200"), required=True)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--preds-root", default=DEFAULT_PREDS_ROOT)
    p.add_argument("--audit-json", default=DEFAULT_AUDIT_JSON)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tier2b-device", default="cpu")
    p.add_argument("--tier2b-mpd-exp", type=int, default=400)
    p.add_argument("--tier2b-mpd-hy", type=int, default=800)
    p.add_argument("--tier2b-max-bin", type=int, default=64)
    p.add_argument("--t1-arms", nargs="*", default=[])
    p.add_argument("--t2ac-arms", nargs="*", default=[])
    p.add_argument("--t2b-arms", nargs="*", default=[])
    p.add_argument("--t2d-arms", nargs="*", default=[])
    args = p.parse_args(argv)

    if args.stage == "tier0":
        run_tier0(args)
    elif args.stage == "tier1":
        run_tier1(args)
    elif args.stage == "tier2ac":
        run_tier2ac(args)
    elif args.stage == "tier2b":
        run_tier2b(args)
    elif args.stage == "tier2d":
        run_tier2d(args)
    elif args.stage == "tier2acd":
        run_tier2acd(args)
    elif args.stage == "thr1200":
        run_thr1200(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
