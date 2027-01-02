"""持仓硬上限：未上市送转权益必须先占名额（F8 target peak=11 回归）。

根因（F8 2025-06-19 实测）：record 日持有的标的在除权日开盘卖出全部已登记股数后，
送转权益仍在 core ``unlisted_entitlements`` 中（上市在同日收盘）。策略经
``AccountView.positions`` 只看到 9 只，按 10-9=1 个空槽买入，收盘权益上市后变成 11 只。

修复口径：``occupancy`` 提供 core 可见的占用代码集（持仓 ∪ 冻结 ∪ 未上市送转权益），
策略只把**未被占用**的代码计入候选，并据此计算剩余槽位；``occupancy=None`` 保持旧行为。
"""
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from backtest_core.contracts.config import ExecutionConfig
from backtest_core.ext.ashare_ca.ca_core.corporate_actions import CorporateActionEvent, CorporateActionProvider
from backtest_core.testing import build_market

import backtest.cnn_adapter.runner as runner_mod
from backtest.cnn_adapter.occupancy import ExecutionOccupancy
from backtest.cnn_adapter.runner import run_cnn_backtest
from tests.unit.backtest.test_cnn_adapter_target import (
    _FakeAccount,
    _FakeMarket,
    _FakePosition,
    _make_target_strategy,
)


class _FakeOccupancy:
    """最小占用来源替身：只暴露 ``occupied_codes``（与 ExecutionOccupancy 同形）。"""

    def __init__(self, codes):
        self.occupied_codes = frozenset(codes)


class _TempDirMixin(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cap_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestTargetOccupancySlots(_TempDirMixin):
    """单测：占用集参与候选过滤与槽位计算。"""

    def _orders(self, strategy, held):
        return strategy.orders_for(
            trading_date=date(2025, 3, 3),
            signal_time=strategy.signal_time_for(date(2025, 3, 3)),
            account=_FakeAccount(cash=100000.0, positions=held),
            market=_FakeMarket())

    def test_unlisted_entitlement_consumes_last_slot(self):
        from backtest_core.contracts import Side

        codes = [f"{i:06d}" for i in range(12)]
        held = {f"HELD{i:02d}": _FakePosition(100, 10.0) for i in range(9)}
        strategy = _make_target_strategy(self, codes, target_size=5, sell_buffer=5,
                                         occupancy=_FakeOccupancy({"UNLISTED"}))
        buys = [o for o in self._orders(strategy, held) if o.side is Side.BUY]
        self.assertEqual(buys, [])

    def test_occupied_code_is_not_a_candidate_even_with_free_slots(self):
        from backtest_core.contracts import Side

        codes = ["000001", "000002"]
        strategy = _make_target_strategy(self, codes, target_size=2, sell_buffer=0,
                                         occupancy=_FakeOccupancy({"000001"}))
        buys = [o for o in self._orders(strategy, {}) if o.side is Side.BUY]
        self.assertEqual([order.instrument_id for order in buys], ["000002"])

    def test_without_occupancy_legacy_behaviour_is_unchanged(self):
        from backtest_core.contracts import Side

        codes = [f"{i:06d}" for i in range(12)]
        held = {f"HELD{i:02d}": _FakePosition(100, 10.0) for i in range(9)}
        strategy = _make_target_strategy(self, codes, target_size=5, sell_buffer=5)
        buys = [o for o in self._orders(strategy, held) if o.side is Side.BUY]
        self.assertEqual(len(buys), 1)

    def test_bad_occupancy_type_raises(self):
        with self.assertRaises(TypeError):
            _make_target_strategy(self, ["A"], target_size=1, occupancy=object())


class TestExecutionOccupancy(unittest.TestCase):
    def test_collects_positions_locked_and_unlisted_entitlements(self):
        update = SimpleNamespace(post_state=SimpleNamespace(
            positions={"A": 100.0, "B": 0.0},
            locked={"C": 50.0},
            unlisted_entitlements={
                "e1": SimpleNamespace(instrument_id="D", shares=40.0),
                "e2": SimpleNamespace(instrument_id="E", shares=0.0),
            },
        ))
        occupancy = ExecutionOccupancy()
        occupancy.on_update(update)
        self.assertEqual(occupancy.occupied_codes, frozenset({"A", "C", "D"}))


class TestHoldingCapWithUnlistedEntitlement(_TempDirMixin):
    """端到端：除权日卖出登记股 + 权益未上市，当日不得再买入第 11 只。"""

    def _write_raw(self, calendar, codes) -> Path:
        rows = [{"code": code, "kline_time": pd.Timestamp(day), "open": 10.0, "high": 10.2,
                 "low": 9.8, "close": 10.0, "volume": 1_000_000,
                 "amount": 10.0 * 10_000 * 100_000}
                for code in codes for day in calendar]
        path = Path(self.tmp) / "raw.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        return path

    def test_peak_holdings_never_exceeds_ten_when_entitlement_is_unlisted(self):
        calendar = tuple(build_market(
            "A.SZ", start_date=date(2021, 3, 15), trading_days=16).trading_dates("A.SZ"))
        # cal[0] 锚点，cal[1..11] 信号日，cal[11] 评估日，cal[12..14] 期末 buffer。
        signal_days = calendar[1:12]
        evaluation_end = calendar[11]
        record_date, ex_date = calendar[3], calendar[4]
        codes = [f"{i:02d}.SZ" for i in range(11)]
        held_codes, new_code, action_code = codes[:10], codes[10], codes[0]
        self.assertIn(action_code, held_codes)

        raw_path = self._write_raw(calendar, codes)
        verified = {(code, day): {"market_state": "trading", "st_known": True,
                                  "reference_known": True, "limit_known": True,
                                  "limit_up": False, "limit_down": False}
                    for code in codes for day in calendar}
        action = CorporateActionEvent(
            event_id="bonus-unlisted", instrument_id=action_code, kind="capitalization",
            source_table="synthetic", source_row_id="row-1", source_snapshot_hash="sha256-test",
            source_version="fixture-v1", record_date=record_date, ex_date=ex_date,
            listing_date=ex_date, share_ratio=0.4, ratio_denominator=1,
            rounding_rule="round_0.01",
        )
        # 记录日前：10 只全部在前 10 名；记录日起 action_code 跌到第 11 名，
        # new_code 顶进第 1 名但受槽位限制，只能等权益上市后才可买。
        exp_ret, true_ret, dates, date_codes = [], [], [], []
        for day in signal_days:
            order = (held_codes if day < record_date
                     else [new_code, *[code for code in held_codes if code != action_code], action_code])
            for code in order:
                exp_ret.append(float(100 - order.index(code)))
                true_ret.append(float("nan"))
                dates.append(np.datetime64(day, "D"))
                date_codes.append(code)
        cache = {"exp_ret": np.asarray(exp_ret, dtype=np.float64),
                 "true_ret": np.asarray(true_ret, dtype=np.float64),
                 "dates": np.asarray(dates, dtype="datetime64[D]"),
                 "codes": np.asarray(date_codes)}

        def _run(occupancy_enabled: bool):
            kwargs = {
                "pred_cache": cache, "parquet_path": str(raw_path), "dates": signal_days,
                "mode": "target", "target_size": 10, "sell_buffer": 0,
                "initial_capital": 1_000_000.0, "run_id": "holding-cap-unlisted",
                "execution_calendar": calendar, "evaluation_end": evaluation_end,
                "raw_market_path": raw_path, "verified_execution_states": verified,
                "corporate_action_provider": CorporateActionProvider((action,)),
                "period_id": "cap-fixture",
                "execution_config": ExecutionConfig(final_liquidation="mark"),
                "commission_rate_buy": 0.0, "commission_rate_sell": 0.0,
                "min_commission": 0.0, "stamp_tax_rate": 0.0, "transfer_fee_rate": 0.0,
            }
            if occupancy_enabled:
                return run_cnn_backtest(**kwargs)
            with mock.patch.object(runner_mod, "ExecutionOccupancy", lambda: None):
                return run_cnn_backtest(**kwargs)

        def _counts(run):
            return [sum(1 for position in snapshot.positions.values() if position.shares > 0)
                    for snapshot in run.result.account_snapshots]

        fixed = _run(True)
        legacy = _run(False)
        self.assertEqual(max(_counts(legacy)), 11,
                         "负对照：占用集缺失时必须复现 11 只（证明测试覆盖真实缺陷路径）")
        self.assertLessEqual(max(_counts(fixed)), 10, _counts(fixed))
        main_start = next(index for index, snapshot in enumerate(fixed.result.account_snapshots)
                          if snapshot.date > calendar[0])
        self.assertEqual(max(_counts(fixed)[main_start:]), 10)
