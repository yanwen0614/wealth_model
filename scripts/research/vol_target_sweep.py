"""波动率目标仓位扫描：按已实现市场波动缩放当日可投入资金（不改引擎）。

口径与因果边界：
- 暴露 ``E(t) = clip(target_vol / realized_vol(t), floor, 1.0)``，**不加杠杆**；
- ``realized_vol(t)`` 只用 t 日及之前（含当日收盘）的市场日收益，窗口 N，年化基数 242；
- 信号 T 日 15:00 产生、T+1 开盘成交，故 T 日收盘算出的波动对成交日完全已知。

两种实现，严格区分：
1. ``frictionless``：基准策略逐日收益直接乘 ``E(t)``。日频暴露覆盖层的理论上界
   （无额外成本、无闲置现金拖累），只回答「有没有可能」，不可当验收数字。
2. ``budget``：真实引擎跑一遍，只把当日**买入现金预算**乘 ``E(t)``（卖单不变）。
   闲置现金自然沉淀，换手/费用与基准同源，是可执行的数字。

不修改 ``backtest/`` 与 ``data/``；包装层只做 OrderIntent 级改写。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import date as Date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from backtest_core.contracts import OrderIntent, Side
from backtest_core.contracts.config import CostConfig, PortfolioConfig
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.evaluation import evaluate_account

from backtest.cnn_adapter.historical_costs import build_cost_resolver
from backtest.cnn_adapter.market import CnnMarketDataProvider
from backtest.cnn_adapter.predictions import CnnPredictionAdapter
from backtest.cnn_adapter.target_strategy import CnnTargetOrderStrategy
from scripts.research.neighborhood_validation import (
    COMMISSION,
    INITIAL_CAPITAL,
    load_index,
    slice_window,
)
from scripts.research.walkforward_eval import (
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_WIN,
    STRATEGY_DAYS_PER_YEAR,
    annualized_from_total_return,
    benchmark_window,
)
from scripts.research.walkforward_folds import ACCEPTANCE_FOLD_NAMES, get_fold

__all__ = [
    "DEFAULT_GRID",
    "PRIMARY",
    "ExposureScaledStrategy",
    "build_market_returns",
    "causal_exposure",
    "realized_vol",
    "run_strategy_backtest",
    "sweep",
]

VOL_WINDOWS: tuple[int, ...] = (20, 60)
TARGET_VOLS: tuple[float, ...] = (0.15, 0.20, 0.25)
SOURCES: tuple[str, ...] = ("ew", "index")
FLOORS: tuple[float, ...] = (0.3, 0.5)
DEFAULT_GRID: tuple[dict[str, Any], ...] = tuple(
    {"window": n, "target_vol": tv, "source": src, "floor": fl}
    for n in VOL_WINDOWS for tv in TARGET_VOLS for src in SOURCES for fl in FLOORS
)
PRIMARY: dict[str, Any] = {"window": 20, "target_vol": 0.20, "source": "ew", "floor": 0.5}


def param_key(params: dict) -> str:
    return (f"w{params['window']}_tv{int(round(params['target_vol'] * 100))}"
            f"_{params['source']}_f{int(round(params['floor'] * 100))}")


class ExposureScaledStrategy:
    """在 ``CnnTargetOrderStrategy`` 外按日缩放买入现金预算（卖单原样透传）。

    持仓上限语义不变：买单家数仍由内层按 ``_MAX_HOLDINGS`` 截断，只是每家预算乘
    同一 ``E(t)``；``E(t) >= 1`` 时输出与内层逐单相同（恒等性可测）。
    """

    def __init__(self, inner: CnnTargetOrderStrategy, exposure: dict[Date, float]) -> None:
        self._inner = inner
        self._exposure = exposure

    @property
    def available_dates(self) -> tuple:
        return self._inner.available_dates

    @property
    def counters(self):
        return self._inner.counters

    def warnings_summary(self) -> dict[str, str]:
        summary = dict(self._inner.warnings_summary())
        summary["vol_target_exposure_days"] = str(len(self._exposure))
        return summary

    def orders_for(self, *, trading_date: Date, signal_time, account, market) -> tuple:
        orders = self._inner.orders_for(
            trading_date=trading_date, signal_time=signal_time, account=account, market=market
        )
        factor = float(self._exposure.get(trading_date, 1.0))
        if factor >= 1.0:
            return orders
        if factor <= 0.0:
            return tuple(order for order in orders if order.side is not Side.BUY)
        return tuple(
            replace(order, cash_amount=float(order.cash_amount) * factor)
            if order.side is Side.BUY else order
            for order in orders
        )


class GrossTargetStrategy:
    """按目标总股票暴露 ``E(t)`` 双向再平衡（真实可执行口径）。

    目标：每名单一市值 ``E(t)·nav/n_slots``，``n_slots = min(10, 买入带长度)``，
    因此目标总暴露 = ``E(t)·nav``（不加杠杆），且持仓家数上限不变。

    与 ``ExposureScaledStrategy``（只缩买入预算，满仓后无法降暴露）的区别是本类
    **双向**调仓：超配减仓、低配用现金回补，偏离阈值 ``tolerance``（占 nav 比例）
    以内不动，避免每日无意义换手。

    ``E(t) ≡ 1.0`` 时仍有再平衡成本（基准策略本身不做等权再平衡），因此调用方
    另跑 ``identity`` 模式把「机制成本」与「信号收益」分开。
    """

    def __init__(self, adapter: CnnPredictionAdapter, exposure: dict[Date, float], *,
                 target_size: int = 100, sell_buffer: int = 500,
                 max_holdings: int = 10, tolerance: float = 0.01) -> None:
        self._adapter = adapter
        self._exposure = exposure
        self._target_size = target_size
        self._sell_buffer = sell_buffer
        self._max_holdings = max_holdings
        self._tolerance = tolerance

    @property
    def available_dates(self) -> tuple:
        return self._adapter.available_dates

    def warnings_summary(self) -> dict[str, str]:
        return {"vol_target_exposure_days": str(len(self._exposure))}

    def orders_for(self, *, trading_date: Date, signal_time, account, market) -> tuple:
        from backtest.cnn_adapter.target_strategy import _ranked_predictions

        ranked = _ranked_predictions(self._adapter, trading_date)
        order_list = [pred.instrument_id for pred in ranked]
        rank_map = {code: pos + 1 for pos, code in enumerate(order_list)}
        band = order_list[: self._target_size]
        band_set = set(band)

        positions = account.positions
        nav = float(account.nav)
        factor = float(self._exposure.get(trading_date, 1.0))
        n_slots = max(1, min(self._max_holdings, len(band) or 1))
        per_name = factor * nav / n_slots
        tol_value = self._tolerance * nav
        locked = account.locked if isinstance(account.locked, dict) else {}

        sells: list[OrderIntent] = []
        buys: list[OrderIntent] = []
        for code in sorted(positions):
            held = int(positions[code].shares)
            if held <= 0:
                continue
            price = positions[code].price
            out_of_band = rank_map.get(code, 0) > self._target_size + self._sell_buffer
            if out_of_band:
                sells.append(OrderIntent(instrument_id=code, side=Side.SELL, shares=held))
                continue
            if price is None or float(price) <= 0.0 or code not in band_set:
                continue
            value = held * float(price)
            delta = per_name - value
            if delta < -tol_value:
                shares = int((-delta) / float(price) // 100 * 100)
                sellable = held - int(locked.get(code, 0) or 0)
                shares = min(shares, sellable)
                if shares > 0:
                    sells.append(OrderIntent(instrument_id=code, side=Side.SELL,
                                             shares=shares))
            elif delta > tol_value:
                buys.append([code, float(delta)])

        held_count = sum(1 for pos in positions.values() if int(pos.shares) > 0)
        slots = max(self._max_holdings - held_count, 0)
        candidates = [code for code in band if code not in positions][:slots]
        if candidates and factor > 0.0:
            available = float(account.available_cash) + sum(
                float(order.shares) * float(positions[order.instrument_id].price)
                for order in sells
                if positions[order.instrument_id].price is not None
            )
            budget = min(per_name, available / len(candidates))
            if budget > 0.0:
                for code in candidates:
                    buys.append([code, budget])
        if buys:
            total = sum(item[1] for item in buys)
            scale = min(1.0, float(account.available_cash) / total) if total > 0 else 0.0
            if scale <= 0.0:
                buys = []
            else:
                buys = [OrderIntent(instrument_id=code, side=Side.BUY,
                                    cash_amount=float(amount) * scale)
                        for code, amount in buys]
        return (*sells, *buys)


def build_market_returns(parquet_path: str, source: str,
                         index_dir: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """市场日收益序列（``ew``=等权全市场，``index``=000300.SH close-to-close）。

    等权口径用 parquet ``return_1d``（与 close pct_change 逐位一致），按日取有限值
    横截面均值；``is_trading=False`` 的行不计入。
    """
    if source == "index":
        resolved = index_dir or DEFAULT_INDEX_DIR_WIN
        dates, close = load_index(resolved, DEFAULT_BENCHMARK)
        rets = np.full(len(close), np.nan)
        rets[1:] = close[1:] / close[:-1] - 1.0
        return dates, rets
    if source != "ew":
        raise ValueError(f"未知波动率来源 {source!r}（ew/index）")
    table = pq.read_table(parquet_path, columns=["kline_time", "return_1d", "is_trading"])
    raw_dates = table.column("kline_time").to_numpy().astype("datetime64[D]")
    raw_returns = table.column("return_1d").to_numpy().astype("float64")
    trading = table.column("is_trading").to_numpy().astype(bool)
    usable = trading & np.isfinite(raw_returns)
    days, inverse = np.unique(raw_dates, return_inverse=True)
    sums = np.bincount(inverse, weights=np.where(usable, raw_returns, 0.0), minlength=len(days))
    counts = np.bincount(inverse, weights=usable.astype(np.float64), minlength=len(days))
    return days, sums / np.maximum(counts, 1.0)


def realized_vol(dates: np.ndarray, rets: np.ndarray, asof_dates: np.ndarray,
                 window: int) -> np.ndarray:
    """``asof_dates`` 每日的已实现年化波动，只用该日**含当日**及之前的样本。

    样本不足 ``max(10, window//2)`` 返回 NaN（调用方回退满仓，保守不动）。
    """
    out = np.full(len(asof_dates), np.nan)
    for pos, day in enumerate(asof_dates):
        end = int(np.searchsorted(dates, day, side="right"))
        chunk = rets[max(0, end - window):end]
        chunk = chunk[np.isfinite(chunk)]
        if len(chunk) >= max(10, window // 2):
            out[pos] = float(np.std(chunk, ddof=1)) * float(np.sqrt(STRATEGY_DAYS_PER_YEAR))
    return out


def causal_exposure(vols: np.ndarray, target_vol: float, floor: float) -> np.ndarray:
    """``clip(target_vol / vol, floor, 1.0)``；vol 缺失/非正时回退满仓 1.0。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(np.isfinite(vols) & (vols > 0.0), target_vol / vols, 1.0)
    return np.clip(raw, floor, 1.0)


def run_strategy_backtest(*, dates, parquet: str, strategy,
                          top_n: int, run_id: str) -> dict:
    """最小引擎调用：镜像 ``run_cnn_backtest`` 的 target 分支（无尾日清算/公司行动）。"""
    signal_days = tuple(dates)
    provider = CnnMarketDataProvider(parquet)
    cost_config = CostConfig(**COMMISSION)
    result = run_account_backtest_from_orders(
        dates=signal_days, execution_calendar=signal_days, signal_dates=signal_days,
        strategy=strategy, market=provider,
        execution_config=__import__(
            "backtest_core.contracts.config", fromlist=["ExecutionConfig"]
        ).ExecutionConfig(),
        portfolio_config=PortfolioConfig(top_n=top_n), cost_config=cost_config,
        cost_config_resolver=build_cost_resolver(commission=cost_config),
        run_id=run_id, model_id="cnn_transformer", initial_capital=float(INITIAL_CAPITAL),
        signal_time_of_day=__import__("datetime").time(15, 0),
    )
    filled = tuple(event.amount for event in result.trades
                   if event.status.name in ("FILLED", "FORCED_EXIT"))
    evaluation = evaluate_account(result.account_snapshots, result.methodology,
                                  initial_capital=float(INITIAL_CAPITAL),
                                  trade_amounts=filled)
    return {"result": result, "evaluation": dict(evaluation)}


def _strategy_nav(outcome: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    snaps = outcome["result"].account_snapshots
    nav = np.asarray([s.nav for s in snaps], dtype=np.float64)
    days = np.asarray([np.datetime64(s.date) for s in snaps])
    held = np.asarray([
        sum(1 for p in s.positions.values() if getattr(p, "shares", 0) > 0) for s in snaps
    ], dtype=np.int64)
    return nav, days, held


def _invested_ratio(snapshots) -> float:
    values = []
    for snap in snapshots:
        nav = float(snap.nav)
        mv = 0.0
        for position in snap.positions.values():
            price = getattr(position, "price", None)
            shares = int(getattr(position, "shares", 0))
            if price is not None and shares > 0:
                mv += float(price) * shares
        values.append(mv / nav if nav > 0 else 0.0)
    return float(np.mean(values))


def _max_drawdown(nav: np.ndarray) -> float:
    peak = np.maximum.accumulate(nav)
    return float(np.max(1.0 - nav / peak))


def run_fold(fold_name: str, *, preds_root: Path, parquet: str, markets: dict[str, tuple],
             grid: tuple[dict[str, Any], ...], modes: tuple[str, ...],
             top_n: int = 10, target_size: int = 100, sell_buffer: int = 500) -> dict:
    """单折：跑基准取逐日 NAV，再按网格算 frictionless 上界与引擎内 budget 实现。"""
    fold = get_fold(fold_name)
    preds_path = preds_root / fold_name / "preds.npz"
    if not preds_path.is_file():
        raise FileNotFoundError(f"preds 缺失: {preds_path}")
    preds = dict(np.load(preds_path, allow_pickle=True))
    cache, pred_days = slice_window(preds, fold.test_start, fold.test_end)
    if len(pred_days) < 10:
        raise ValueError(f"{fold_name}: 实际窗仅 {len(pred_days)} 天")

    adapter = CnnPredictionAdapter(cache, model_name="cnn_transformer",
                                   checkpoint="vol_target", bins_version="vol_target",
                                   eval_script_version="vol_target_sweep")
    inner = CnnTargetOrderStrategy(adapter, target_size=target_size, sell_buffer=sell_buffer)
    signal_days = tuple(np.asarray(pred_days).astype("datetime64[D]").astype(object))
    base = run_strategy_backtest(dates=signal_days, parquet=parquet, strategy=inner,
                                 top_n=top_n, run_id=f"{fold_name}_base")
    nav, snap_days, held = _strategy_nav(base)
    daily = np.full(len(nav), np.nan)
    daily[1:] = nav[1:] / nav[:-1] - 1.0
    periods = len(nav) - 1
    base_total = float(nav[-1] / nav[0] - 1.0)

    identity_row: dict[str, Any] | None = None
    if "identity" in modes:
        identity = {day.astype(object): 1.0 for day in snap_days}
        strategy_i = GrossTargetStrategy(adapter, identity, target_size=target_size,
                                         sell_buffer=sell_buffer)
        outcome_i = run_strategy_backtest(dates=signal_days, parquet=parquet,
                                          strategy=strategy_i, top_n=top_n,
                                          run_id=f"{fold_name}_identity")
        nav_i, _di, held_i = _strategy_nav(outcome_i)
        total_i = float(nav_i[-1] / nav_i[0] - 1.0)
        identity_row = {
            "total_return": total_i,
            "annual": annualized_from_total_return(total_i, len(nav_i) - 1),
            "max_drawdown": _max_drawdown(nav_i),
            "peak_holdings": int(held_i.max()),
            "mean_invested_ratio": _invested_ratio(outcome_i["result"].account_snapshots),
            "turnover": float(outcome_i["evaluation"].get("turnover", 0.0)),
        }

    rows: dict[str, dict] = {}
    exposures: dict[str, list[float]] = {}
    for params in grid:
        mkt_days, mkt_rets = markets[params["source"]]
        vol = realized_vol(mkt_days, mkt_rets, snap_days, int(params["window"]))
        expo = causal_exposure(vol, float(params["target_vol"]), float(params["floor"]))
        key = param_key(params)
        exposures[key] = expo.tolist()
        row: dict[str, Any] = {
            "params": dict(params),
            "mean_exposure": float(np.mean(expo)),
            "min_exposure": float(np.min(expo)),
            "p10_exposure": float(np.quantile(expo, 0.1)),
            "p90_exposure": float(np.quantile(expo, 0.9)),
        }
        if "frictionless" in modes:
            scaled = np.where(np.isfinite(daily), daily * expo, 0.0)
            nav_s = np.cumprod(1.0 + scaled) * float(nav[0])
            total = float(nav_s[-1] / nav_s[0] - 1.0)
            row["frictionless"] = {
                "total_return": total,
                "annual": annualized_from_total_return(total, periods),
                "max_drawdown": _max_drawdown(nav_s),
            }
        if "gross" in modes:
            exposure_by_date = {day.astype(object): float(value)
                                for day, value in zip(snap_days, expo)}
            strategy_g = GrossTargetStrategy(adapter, exposure_by_date,
                                             target_size=target_size,
                                             sell_buffer=sell_buffer)
            outcome_g = run_strategy_backtest(dates=signal_days, parquet=parquet,
                                              strategy=strategy_g, top_n=top_n,
                                              run_id=f"{fold_name}_{key}_gross")
            nav_g, _days_g, held_g = _strategy_nav(outcome_g)
            total_g = float(nav_g[-1] / nav_g[0] - 1.0)
            row["gross"] = {
                "total_return": total_g,
                "annual": annualized_from_total_return(total_g, len(nav_g) - 1),
                "max_drawdown": _max_drawdown(nav_g),
                "peak_holdings": int(held_g.max()),
                "mean_invested_ratio": _invested_ratio(outcome_g["result"].account_snapshots),
                "turnover": float(outcome_g["evaluation"].get("turnover", 0.0)),
            }
        if "budget" in modes:
            exposure_by_date = {day.astype(object): float(value)
                                for day, value in zip(snap_days, expo)}
            strategy = ExposureScaledStrategy(
                CnnTargetOrderStrategy(adapter, target_size=target_size,
                                       sell_buffer=sell_buffer),
                exposure_by_date,
            )
            outcome = run_strategy_backtest(dates=signal_days, parquet=parquet,
                                            strategy=strategy, top_n=top_n,
                                            run_id=f"{fold_name}_{key}")
            nav_b, _days_b, held_b = _strategy_nav(outcome)
            total_b = float(nav_b[-1] / nav_b[0] - 1.0)
            row["budget"] = {
                "total_return": total_b,
                "annual": annualized_from_total_return(total_b, len(nav_b) - 1),
                "max_drawdown": _max_drawdown(nav_b),
                "peak_holdings": int(held_b.max()),
                "mean_invested_ratio": _invested_ratio(outcome["result"].account_snapshots),
                "turnover": float(outcome["evaluation"].get("turnover", 0.0)),
            }
        rows[key] = row

    return {
        "fold": fold_name,
        "declared": {"start": fold.test_start, "end": fold.test_end},
        "actual": {"start": str(snap_days[0]), "end": str(snap_days[-1]),
                   "n_days": int(len(snap_days)), "n_periods": int(periods)},
        "baseline": {
            "total_return": base_total,
            "annual": float(base["evaluation"]["annualized_return"]),
            "max_drawdown": float(base["evaluation"]["max_drawdown"]),
            "turnover": float(base["evaluation"]["turnover"]),
            "peak_holdings": int(held.max()),
            "mean_invested_ratio": _invested_ratio(base["result"].account_snapshots),
        },
        "identity": identity_row,
        "exposure_series": exposures,
        "rows": rows,
    }


def _compound(values: list[float]) -> float:
    product = 1.0
    for value in values:
        product *= 1.0 + float(value)
    return product - 1.0


def _period_summary(per_fold: dict, benchmark: dict, grid: tuple[dict, ...],
                    modes: tuple[str, ...]) -> dict:
    """全期连乘：策略按折累计收益连乘，基准同口径（与 walkforward_period 一致）。"""
    names = list(per_fold)
    base_total = _compound([per_fold[n]["baseline"]["total_return"] for n in names])
    bench_matched = _compound([benchmark[n]["actual"]["cumulative"] for n in names])
    bench_declared = _compound([benchmark[n]["declared"]["cumulative"] for n in names])
    periods = sum(int(per_fold[n]["actual"]["n_periods"]) for n in names)
    declared_periods = sum(int(benchmark[n]["declared"]["n_periods"]) for n in names)

    result: dict[str, Any] = {
        "baseline": {
            "total_return": base_total,
            "annual": annualized_from_total_return(base_total, periods),
            "benchmark_matched_total": bench_matched,
            "benchmark_matched_annual": annualized_from_total_return(bench_matched, periods),
            "benchmark_declared_total": bench_declared,
            "benchmark_declared_annual": annualized_from_total_return(
                bench_declared, declared_periods),
            "periods": periods,
            "declared_periods": declared_periods,
        },
        "identity": (
            {
                "total_return": _compound(
                    [per_fold[n]["identity"]["total_return"] for n in names]),
                "annual": annualized_from_total_return(
                    _compound([per_fold[n]["identity"]["total_return"] for n in names]),
                    periods),
            }
            if all(per_fold[n].get("identity") for n in names) else None
        ),
        "per_param": {},
    }
    for params in grid:
        key = param_key(params)
        entry: dict[str, Any] = {"params": dict(params)}
        for mode in modes:
            if mode == "identity":
                continue
            total = _compound([per_fold[n]["rows"][key][mode]["total_return"] for n in names])
            entry[mode] = {
                "total_return": total,
                "annual": annualized_from_total_return(total, periods),
                "excess_vs_matched": total - bench_matched,
                "excess_vs_declared": total - bench_declared,
                "per_fold_annual": {n: per_fold[n]["rows"][key][mode]["annual"] for n in names},
                "mean_exposure": float(np.mean(
                    [per_fold[n]["rows"][key]["mean_exposure"] for n in names])),
            }
        result["per_param"][key] = entry
    return result


def sweep(*, preds_root: str, parquet: str, index_dir: str | None,
          modes: tuple[str, ...] = ("frictionless", "budget"),
          grid: tuple[dict[str, Any], ...] = DEFAULT_GRID,
          folds: tuple[str, ...] = ACCEPTANCE_FOLD_NAMES,
          fold_cache_dir: str | None = None) -> dict:
    """8 折 × 网格；逐折落基准与全期连乘结果。"""
    resolved_index_dir = index_dir or DEFAULT_INDEX_DIR_WIN
    index_dates, index_close = load_index(resolved_index_dir, DEFAULT_BENCHMARK)
    markets = {
        "ew": build_market_returns(parquet, "ew"),
        "index": build_market_returns(parquet, "index", resolved_index_dir),
    }
    root = Path(preds_root)
    per_fold: dict[str, dict] = {}
    for name in folds:
        per_fold[name] = run_fold(name, preds_root=root, parquet=parquet, markets=markets,
                                  grid=grid, modes=modes)
        print(f"[{name}] baseline ann={per_fold[name]['baseline']['annual']:+.4f} "
              f"total={per_fold[name]['baseline']['total_return']:+.4f}", flush=True)
        if fold_cache_dir is not None:
            cache_path = Path(fold_cache_dir) / f"{name}.json"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(per_fold[name], ensure_ascii=False),
                                  encoding="utf-8")
    benchmark = {}
    for name in folds:
        fold = get_fold(name)
        actual = per_fold[name]["actual"]
        benchmark[name] = {
            "declared": benchmark_window(index_dates, index_close,
                                         fold.test_start, fold.test_end),
            "actual": benchmark_window(index_dates, index_close,
                                       actual["start"], actual["end"]),
        }
    return {"preds_root": str(root), "parquet": parquet, "folds": list(folds),
            "primary": dict(PRIMARY), "grid": list(grid),
            "per_fold": per_fold, "benchmark": benchmark,
            "period": _period_summary(per_fold, benchmark, grid, modes)}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="波动率目标仓位扫描（8 折 × 18 组合）")
    p.add_argument("--preds-root", required=True, help="含 F1..F8/preds.npz 的目录")
    p.add_argument("--parquet", required=True, help="训练 parquet（真实 OHLC）")
    p.add_argument("--index-dir", default=None, help="指数日线目录")
    p.add_argument("--out", required=True, help="结果 JSON 路径")
    p.add_argument("--modes", default="frictionless,budget",
                   help="逗号分隔：frictionless/budget")
    p.add_argument("--folds", default=",".join(ACCEPTANCE_FOLD_NAMES))
    p.add_argument("--fold-cache-dir", default=None,
                   help="逐折缓存目录（每折跑完立即落盘，避免整轮丢失）")
    p.add_argument("--fast", action="store_true",
                   help="只跑主参数（调试用，不做全网格）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    modes = tuple(item.strip() for item in args.modes.split(",") if item.strip())
    folds = tuple(item.strip() for item in args.folds.split(",") if item.strip())
    grid = (PRIMARY,) if args.fast else DEFAULT_GRID
    payload = sweep(preds_root=args.preds_root, parquet=args.parquet,
                    index_dir=args.index_dir, modes=modes, grid=grid, folds=folds,
                    fold_cache_dir=args.fold_cache_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已保存: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
