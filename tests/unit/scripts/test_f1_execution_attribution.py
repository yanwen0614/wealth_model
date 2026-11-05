"""F1 执行路径归因的纯函数单测（不训练、不读大文件）。"""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from scripts.research.f1_execution_attribution import (
    CONTRASTS,
    GROUP_SPECS,
    _audit_illegal_fills,
    _corporate_action_accounting,
    _daily_attribution,
    _deployment,
    _first_divergence,
    _path_analysis,
    main,
)


def _snap(day: str, cash: float, positions: dict[str, tuple[int, float]]):
    """构造与 AccountSnapshot 同形的只读快照替身（只用到这些字段）。"""
    return SimpleNamespace(
        date=date.fromisoformat(day), cash=cash,
        nav=cash + sum(shares * price for shares, price in positions.values()),
        positions={
            code: SimpleNamespace(shares=shares, price=price,
                                  market_value=shares * price, cost=price)
            for code, (shares, price) in positions.items()
        },
        gross_cash_dividends_paid=0.0, withheld_cash_dividends_paid=0.0,
    )


def _group(days, snaps, holdings=None):
    positions = holdings or {
        day: {code: item.shares for code, item in snaps[day].positions.items()
              if item.shares > 0} for day in days}
    prices = {
        day: {code: item.price for code, item in snaps[day].positions.items()
              if item.shares > 0 and item.price is not None} for day in days}
    return {"days": list(days), "snapshots": snaps,
            "holdings_by_day": positions, "px_by_day": prices,
            "fills_by_day": {}, "fee_by_day": {}, "rejects_by_day": {}}


class TestGroupSpecs(unittest.TestCase):
    def test_group_specs_cover_task_trio(self):
        for name in ("A", "B", "C"):
            self.assertIn(name, GROUP_SPECS)

    def test_task_trio_matches_required_axes(self):
        self.assertEqual(GROUP_SPECS["A"]["price_basis"], "raw")
        self.assertEqual(GROUP_SPECS["A"]["fee_mode"], "historical")
        self.assertEqual(GROUP_SPECS["B"]["price_basis"], "raw")
        self.assertEqual(GROUP_SPECS["B"]["fee_mode"], "static")
        self.assertEqual(GROUP_SPECS["C"]["price_basis"], "adjusted")
        self.assertEqual(GROUP_SPECS["C"]["fee_mode"], "static")

    def test_adjusted_groups_never_use_raw_context(self):
        """后复权组不得挂 raw 执行上下文，否则会在复权价上重复计权益。"""
        for name, spec in GROUP_SPECS.items():
            if spec["price_basis"] == "adjusted":
                self.assertFalse(spec["context"], f"{name} 不应启用 raw 上下文")

    def test_raw_groups_always_use_mark_liquidation(self):
        """原始价链路被 validate_terminal_execution 硬性要求 mark。"""
        for name, spec in GROUP_SPECS.items():
            if spec["price_basis"] == "raw":
                self.assertEqual(spec["final_liquidation"], "mark")

    def test_contrasts_reference_existing_groups(self):
        for left, right, _ in CONTRASTS:
            self.assertIn(left, GROUP_SPECS)
            self.assertIn(right, GROUP_SPECS)


class TestPathAnalysis(unittest.TestCase):
    def _same_weights_different_level(self):
        """左组持仓、右组纯现金：缺口绝对额恒定 → 增量缺口应为 0。"""
        days = ["2021-10-11", "2021-10-12", "2021-10-13"]
        left = _group(days, {
            "2021-10-11": _snap("2021-10-11", 0.0, {"A": (100, 10.0)}),
            "2021-10-12": _snap("2021-10-12", 0.0, {"A": (100, 11.0)}),
            "2021-10-13": _snap("2021-10-13", 0.0, {"A": (100, 12.0)}),
        })
        right = _group(days, {
            "2021-10-11": _snap("2021-10-11", 900.0, {}),
            "2021-10-12": _snap("2021-10-12", 900.0, {}),
            "2021-10-13": _snap("2021-10-13", 900.0, {}),
        })
        return left, right

    def _same_name_different_weight(self):
        """两边都持有 A 且价格路径一致，只有权重不同。"""
        days = ["2021-10-11", "2021-10-12", "2021-10-13"]
        left = _group(days, {
            "2021-10-11": _snap("2021-10-11", 0.0, {"A": (100, 10.0)}),
            "2021-10-12": _snap("2021-10-12", 0.0, {"A": (100, 11.0)}),
            "2021-10-13": _snap("2021-10-13", 0.0, {"A": (100, 12.0)}),
        })
        right = _group(days, {
            "2021-10-11": _snap("2021-10-11", 500.0, {"A": (50, 10.0)}),
            "2021-10-12": _snap("2021-10-12", 500.0, {"A": (50, 11.0)}),
            "2021-10-13": _snap("2021-10-13", 500.0, {"A": (50, 12.0)}),
        })
        return left, right

    def test_first_gap_and_incremental_split(self):
        left, right = self._same_weights_different_level()
        item = _path_analysis(left, right)
        self.assertEqual(item["shared_days"], 3)
        self.assertEqual(item["first_nonzero_gap_day"], "2021-10-11")
        self.assertGreater(item["first_gap_pct"], 0.0)
        # 两段必须可加回期末缺口（分解闭合，不靠经验容差）
        self.assertAlmostEqual(
            item["first_gap_pct"] + item["gap_after_first_day_pct"],
            item["end_gap_pct"], places=15)
        self.assertAlmostEqual(item["end_gap_pct"], item["return_gap_pp"] / 100.0,
                               places=15)

    def test_daily_attribution_marks_same_name_only(self):
        left, right = self._same_name_different_weight()
        item = _daily_attribution(left, right)
        self.assertEqual(item["shared_days"], 3)
        # 价格收益率相同 → 同名收益差应为 0，差异全部由权重决定
        self.assertAlmostEqual(item["same_name_total"], 0.0, places=12)
        self.assertGreater(abs(item["selection_total"]), 0.0)


class TestFirstDivergence(unittest.TestCase):
    def test_fill_divergence_compares_code_side_shares_amount(self):
        left = {"days": ["d1", "d2"], "fee_by_day": {},
                "fills_by_day": {"d1": [{"code": "A", "side": "buy", "shares": 100,
                                         "amount": 1000.0}], "d2": []}}
        right = {"days": ["d1", "d2"], "fee_by_day": {},
                 "fills_by_day": {"d1": [{"code": "A", "side": "buy", "shares": 200,
                                          "amount": 2000.0}], "d2": []}}
        found = _first_divergence(left, right, "fills")
        self.assertEqual(found["date"], "d1")
        self.assertNotEqual(found["left"], found["right"])

    def test_no_divergence_returns_none(self):
        left = {"days": ["d1"], "fee_by_day": {"d1": 5.0},
                "fills_by_day": {"d1": []}}
        right = {"days": ["d1"], "fee_by_day": {"d1": 5.0},
                 "fills_by_day": {"d1": []}}
        self.assertIsNone(_first_divergence(left, right, "fills"))
        self.assertIsNone(_first_divergence(left, right, "fees"))


class TestCorporateActionExposure(unittest.TestCase):
    def _provider(self, events):
        return SimpleNamespace(events=tuple(events))

    def _event(self, kind, code, record, ex, cash=None, ratio=None):
        return SimpleNamespace(
            event_id=f"{kind}:{code}:{ex}", instrument_id=code, kind=kind,
            record_date=date.fromisoformat(record), ex_date=date.fromisoformat(ex),
            pay_date=None, listing_date=None, announced_date=None,
            gross_cash_per_share=cash, share_ratio=ratio)

    def test_cash_dividend_uses_record_date_holdings(self):
        snaps = {"2021-12-30": _snap("2021-12-30", 0.0, {"X": (1000, 10.0)}),
                 "2021-12-31": _snap("2021-12-31", 0.0, {})}
        provider = self._provider([
            self._event("cash_dividend", "X", "2021-12-30", "2021-12-31", cash=0.5)])
        result = _corporate_action_accounting(provider, snaps)
        self.assertEqual(result["cash_event_count"], 1)
        item = result["cash_events"][0]
        self.assertEqual(item["shares_on_record_date"], 1000)
        self.assertAlmostEqual(item["gross_cash_amount"], 500.0)

    def test_cash_dividend_requires_record_date_holding(self):
        """除权日持有但登记日空仓 → 不生成权益（A 股登记日决定受益人）。"""
        snaps = {"2021-12-30": _snap("2021-12-30", 0.0, {}),
                 "2021-12-31": _snap("2021-12-31", 0.0, {"X": (1000, 10.0)})}
        provider = self._provider([
            self._event("cash_dividend", "X", "2021-12-30", "2021-12-31", cash=0.5)])
        result = _corporate_action_accounting(provider, snaps)
        self.assertEqual(result["cash_event_count"], 0)

    def test_share_event_uses_ex_date_holdings(self):
        snaps = {"2022-01-05": _snap("2022-01-05", 0.0, {"Y": (300, 20.0)})}
        provider = self._provider([
            self._event("capitalization", "Y", "2022-01-04", "2022-01-05", ratio=0.3)])
        result = _corporate_action_accounting(provider, snaps)
        self.assertEqual(result["share_event_count"], 1)
        self.assertEqual(result["share_events"][0]["shares_on_ex_date"], 300)

    def test_no_provider_is_not_applicable(self):
        self.assertEqual(_corporate_action_accounting(None, {}),
                         {"applicable": False})


class TestIllegalFillAudit(unittest.TestCase):
    class _States:
        def __init__(self, table):
            self._table = table

        def get(self, key):
            return self._table.get(key)

    def test_flags_limit_up_buy_and_limit_down_sell(self):
        group = {"fills_by_day": {
            "2021-10-11": [
                {"code": "A", "side": "buy", "shares": 100, "amount": 1000.0},
                {"code": "B", "side": "sell", "shares": 100, "amount": 1000.0},
                {"code": "C", "side": "buy", "shares": 100, "amount": 1000.0},
            ]}}
        states = self._States({
            ("A", date(2021, 10, 11)): {"limit_up": True, "limit_down": False,
                                        "suspended": False},
            ("B", date(2021, 10, 11)): {"limit_up": False, "limit_down": True,
                                        "suspended": False},
            ("C", date(2021, 10, 11)): {"limit_up": False, "limit_down": False,
                                        "suspended": True},
        })
        result = _audit_illegal_fills(group, states)
        self.assertEqual(result["limit_up_buys"], 1)
        self.assertEqual(result["limit_down_sells"], 1)
        self.assertEqual(result["suspended_fills"], 1)

    def test_missing_state_counted_not_silently_clean(self):
        group = {"fills_by_day": {
            "2021-10-11": [{"code": "Z", "side": "buy", "shares": 100, "amount": 1.0}]}}
        result = _audit_illegal_fills(group, self._States({}))
        self.assertEqual(result["state_unknown_fills"], 1)

    def test_without_states_not_applicable(self):
        self.assertEqual(_audit_illegal_fills({"fills_by_day": {}}, None),
                         {"applicable": False})


class TestDeployment(unittest.TestCase):
    def test_first_fill_cash_ratio_and_empty_days(self):
        snaps = {
            "2021-10-08": _snap("2021-10-08", 1_000_000.0, {}),
            "2021-10-11": _snap("2021-10-11", 200_000.0, {"A": (1000, 800.0)}),
        }
        group = _group(["2021-10-08", "2021-10-11"], snaps)
        group["fills_by_day"] = {"2021-10-11": []}
        result = _deployment(group)
        self.assertEqual(result["first_fill_day"], "2021-10-11")
        self.assertAlmostEqual(result["first_fill_cash_ratio"], 0.2)
        self.assertEqual(result["days_with_zero_positions"], 1)


class TestCli(unittest.TestCase):
    def test_help_runs_without_touching_data(self):
        with self.assertRaises(SystemExit) as ctx:
            main(["--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_out_argument_writes_nothing_on_missing_preds(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "attribution.json"
            with self.assertRaises(FileNotFoundError):
                main(["--parquet", str(Path(tmp) / "none.parquet"),
                      "--preds", str(Path(tmp) / "none.npz"), "--out", str(out)])
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
