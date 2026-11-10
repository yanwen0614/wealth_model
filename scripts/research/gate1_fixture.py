"""第一门小内存契约夹具：合成行情（12 只 × 12 交易日）端到端跑 A/B 两臂。

用途（**不是第一门判据**）：
- 证明 ``gate1_run`` 的编排原语（策略工厂注入 / ledger / trades_raw / 比对函数）可跑通；
- 观察退化策略与基线在极小规模下是否逐日 NAV 逐位一致；
- 若不一致，产出可归因的差异清单（供真实 F10 前先暴露机制问题）。

不读 parquet 大文件、不建真实执行上下文、不写 ``logs/walkforward_v2*``。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from backtest_core.testing import build_market

from backtest.cnn_adapter.batched_v2 import BatchedOrdersStrategy, BatchedPolicyV2
from backtest.cnn_adapter.runner import StrategyBuildResult, run_cnn_backtest, write_cnn_result
from scripts.research.gate1_compare import (
    band_equivalence,
    compare_intents,
    compare_nav,
    compare_orders,
    compare_trades,
    load_intent_rows,
    load_jsonl,
    load_nav_rows,
    occupied_codes_at_decision,
)
from scripts.research.gate1_run import (
    _DelegateObserver,
    _nav_rows,
    _order_rows,
    _ranking_closure,
    _write_jsonl,
    _write_nav,
)

CODES = tuple(f"{index:06d}.SZ" for index in range(1, 13))
HORIZON_DAYS = 12
BUFFER_DAYS = 3


def _write_raw(raw_dir: Path, calendar: tuple[date, ...]) -> None:
    """按 ``raw_market_inputs`` 的单位约定落 parquet：volume=股数×100，amount=元×100000。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    shares = 10_000
    for offset, code in enumerate(CODES):
        market = build_market(code, start_date=calendar[0], trading_days=len(calendar),
                              base_price=10.0 + offset, seed=offset)
        rows = []
        for bar in market.bars_for(code):
            rows.append({
                "code": code,
                "kline_time": pd.Timestamp(bar.trading_date),
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": shares * 100,
                "amount": round(float(bar.close) * shares * 100_000, 2),
            })
        pd.DataFrame(rows).to_parquet(raw_dir / f"{code}.parquet", index=False)


def _cache(calendar: tuple[date, ...], signal_days: tuple[date, ...]) -> dict:
    dates, codes, scores = [], [], []
    for day_index, day in enumerate(signal_days):
        for offset, code in enumerate(CODES):
            dates.append(np.datetime64(day.isoformat(), "D"))
            codes.append(code)
            # 名次随日期轮转：制造买入、持有、排名跌出（触发退出）三种情形
            scores.append(float((offset - day_index) % len(CODES)))
    return {"exp_ret": np.asarray(scores, dtype=np.float64),
            "true_ret": np.full(len(scores), np.nan),
            "dates": np.asarray(dates, dtype="datetime64[D]"),
            "codes": np.asarray(codes)}


def _degenerate_factory(delegate: _DelegateObserver, *, band: int, exit_rank: int):
    policy = BatchedPolicyV2(name="fixture", tranches=1, exit_tranches=1, entry_band=band,
                             exit_rank=exit_rank, max_holdings=10, cash_reserve=0.0)
    def factory(request):
        strategy = BatchedOrdersStrategy(request.adapter, policy, occupancy=request.occupancy)
        delegate.strategy = strategy
        return StrategyBuildResult(strategy=strategy, portfolio_top_n=band)
    return factory


def main() -> int:
    keep = bool(os.environ.get("GATE1_FIXTURE_KEEP"))
    temp = Path(tempfile.mkdtemp(prefix="gate1_fixture_"))
    try:
        market = build_market(CODES[0], start_date=date(2026, 1, 5), trading_days=HORIZON_DAYS)
        calendar = tuple(market.trading_dates(CODES[0]))
        signal_days = calendar[1:len(calendar) - BUFFER_DAYS]
        evaluation_end = signal_days[-1]
        raw_dir = temp / "raw"
        _write_raw(raw_dir, calendar)
        cache = _cache(calendar, signal_days)
        verified = {(code, day): {"market_state": "trading", "st_known": True,
                                  "reference_known": True, "limit_known": True,
                                  "limit_up": False, "limit_down": False}
                    for code in CODES for day in calendar}
        common = {
            "pred_cache": cache, "parquet_path": str(raw_dir), "mode": "target",
            "target_size": 10, "sell_buffer": 0, "initial_capital": 1_000_000.0,
            "execution_calendar": calendar, "evaluation_end": evaluation_end,
            "raw_market_path": str(raw_dir), "verified_execution_states": verified,
            "execution_config": __import__(
                "backtest_core.contracts.config", fromlist=["ExecutionConfig"]
            ).ExecutionConfig(final_liquidation="mark"),
            # 合成夹具不接公司行动：两臂对称，只验证策略层退化
            "corporate_action_provider": None,
            "commission_rate_buy": 0.0002, "commission_rate_sell": 0.0002,
            "min_commission": 5.0, "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
        }
        out = temp / "out"
        results = {}
        for name, is_degenerate in (("A_baseline", False), ("B_degenerate", True)):
            arm_dir = out / name
            arm_dir.mkdir(parents=True, exist_ok=True)
            kwargs = dict(common)
            if is_degenerate:
                delegate = _DelegateObserver()
                kwargs["strategy_factory"] = _degenerate_factory(
                    delegate, band=10, exit_rank=10)
                kwargs["extra_observers"] = [delegate]
            outcome = run_cnn_backtest(
                ledger_path=arm_dir / "ledger.jsonl",
                raw_trades_path=arm_dir / "trades_raw.jsonl", **kwargs)
            write_cnn_result(outcome, arm_dir / "result")
            rows = _nav_rows(outcome.result.account_snapshots,
                             start_exclusive=calendar[0], end_inclusive=evaluation_end)
            _write_nav(arm_dir / "nav.jsonl", rows)
            _write_jsonl(arm_dir / "orders.jsonl", _order_rows(outcome))
            results[name] = {"n_trades": len(outcome.result.trades),
                             "total_return": outcome.account_evaluation.get("total_return"),
                             "n_nav_days": len(rows)}
            print(name, results[name])

        nav_cmp = compare_nav(load_nav_rows(out / "A_baseline" / "nav.jsonl"),
                              load_nav_rows(out / "B_degenerate" / "nav.jsonl"))
        trade_cmp = compare_trades(left_raw=out / "A_baseline" / "trades_raw.jsonl",
                                   right_parquet=out / "B_degenerate" / "result")
        intent_cmp = compare_intents(load_intent_rows(out / "A_baseline" / "ledger.jsonl"),
                                     load_intent_rows(out / "B_degenerate" / "ledger.jsonl"))
        order_cmp = compare_orders(load_jsonl(out / "A_baseline" / "orders.jsonl"),
                                   load_jsonl(out / "B_degenerate" / "orders.jsonl"))
        ranking = _ranking_closure(cache)
        required_days = [day.isoformat() for day in signal_days]
        band_cmp = band_equivalence(
            occupied=occupied_codes_at_decision(out / "A_baseline" / "ledger.jsonl"),
            ranking=ranking, entry_band=10, max_holdings=10,
            required_days=required_days)

        # 负对照：证明比对器不是空转（1 ULP NAV / 单字段成交差异都必须被检出）
        control_rows = [dict(row) for row in load_nav_rows(out / "A_baseline" / "nav.jsonl")]
        control_rows[-1]["nav"] = math.nextafter(control_rows[-1]["nav"], math.inf)
        ulp_cmp = compare_nav(control_rows, load_nav_rows(out / "B_degenerate" / "nav.jsonl"))
        mutated_intents = {day: dict(row) for day, row in
                           load_intent_rows(out / "A_baseline" / "ledger.jsonl").items()}
        if mutated_intents:
            first_day = sorted(mutated_intents)[0]
            mutated_intents[first_day] = {"buy": list(mutated_intents[first_day]["buy"]) + ["999999.SZ"],
                                          "sell": mutated_intents[first_day]["sell"]}
        intent_control = compare_intents(
            mutated_intents, load_intent_rows(out / "B_degenerate" / "ledger.jsonl"))

        summary = {"verdict_scope": "SMOKE_NOT_GATE",
                   # 合成夹具只验证编排与比对原语；它不是第一门判据，不能写成 PASS。
                   # 真实第一门必须由 gate1_run 跑真实 F10 产物（本文件永不产出该结论）。
                   "nav_ok": nav_cmp["ok"], "nav_mismatch": nav_cmp["n_nav_mismatch"],
                   "nav_first": nav_cmp["first_mismatch"],
                   "trades_ok": trade_cmp["ok"],
                   "trades_left": trade_cmp["left_count"],
                   "trades_right": trade_cmp["right_count"],
                   "trades_errors": trade_cmp["errors"][:5],
                   "intents_ok": intent_cmp["ok"],
                   "intents_first": intent_cmp["first_mismatch"],
                   "orders_ok": order_cmp["ok"],
                   "orders_first": (order_cmp["details"][0] if order_cmp["details"] else None),
                   "band_ok": band_cmp["ok"],
                   "band_status": band_cmp["status"],
                   "band_reason": band_cmp["reason"],
                   "band_days_checked": band_cmp["n_days_checked"],
                   "band_days_expected": len(required_days),
                   "band_first": band_cmp["first_mismatch"],
                   "negative_control_nav_detected": not ulp_cmp["ok"],
                   "negative_control_intent_detected": not intent_control["ok"]}
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        # 判据口径与真实门一致：预算位模式只作诊断，不计入 positives
        positives = (nav_cmp["ok"] and trade_cmp["ok"] and intent_cmp["ok"] and band_cmp["ok"])
        controls = (not ulp_cmp["ok"]) and (not intent_control["ok"])
        return 0 if (positives and controls) else 1
    finally:
        if keep:
            print(f'[gate1-fixture] 保留产物：{temp}')
        else:
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

