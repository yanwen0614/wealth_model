"""``scripts.research.holding_period_tax`` 单测：FIFO 重建与持股期分档税率。

全部为纯内存 / ``tempfile`` 最小夹具（不读大 parquet、不连生产库）：
- 单批次边界：≤30 天 20%、31~365 天 10%、>365 天 0%，含 30/31/365/366 四点；
- 多批次混合：FIFO 拆分后按各批次持股期分别计税并加权；
- 卖出后不再分红：FIFO 扣减后该股数不再参与应税股数；
- 空持仓 → 0；
- ``replay_ledger`` 与 ledger 持仓对账（缺成交减仓 fail-closed）；
- ``load_dividend_events`` 只取 ``方案进度='3'`` 且有税前现金的行；
- 产物必须显式声明 ``is_formal_after_tax_budget=false`` / ``approximation`` / 5 条边界。
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import date
from pathlib import Path

from scripts.research.holding_period_tax import (
    DividendEvent,
    FifoBook,
    compute_event_tax,
    decision_impact,
    load_dividend_events,
    load_ledger_rows,
    replay_ledger,
    tax_rate_for_holding_days,
)

EVENT_EX = date(2024, 6, 1)


def _event(ex_date: date = EVENT_EX, cash: float = 1.0) -> DividendEvent:
    return DividendEvent(row_id=1, code="000001.SZ", record_date=ex_date,
                         ex_date=ex_date, pay_date=None, cash_per_share=cash,
                         dividend_object="普通股股东")


def _tax(buy_dates_shares: list[tuple[date, float]], *, cash: float = 1.0,
         ex_date: date = EVENT_EX):
    book = FifoBook()
    for buy_date, shares in buy_dates_shares:
        book.buy("000001.SZ", buy_date, shares)
    return compute_event_tax(_event(ex_date, cash), book.lots("000001.SZ"))


class TestHoldingPeriodBrackets(unittest.TestCase):
    def test_single_lot_within_30_days_is_20_percent(self):
        report = _tax([(date(2024, 5, 20), 1000.0)])
        self.assertAlmostEqual(report["lots"][0]["rate"], 0.20)
        self.assertEqual(report["lots"][0]["bracket"], "le_30d")
        self.assertAlmostEqual(report["withheld_holding_period"], 200.0)
        self.assertAlmostEqual(report["withheld_20flat"], 200.0)

    def test_single_lot_31_to_365_days_is_10_percent(self):
        report = _tax([(date(2024, 1, 1), 1000.0)])
        self.assertEqual(report["lots"][0]["holding_days"], 152)
        self.assertAlmostEqual(report["lots"][0]["rate"], 0.10)
        self.assertEqual(report["lots"][0]["bracket"], "d31_to_365")
        self.assertAlmostEqual(report["withheld_holding_period"], 100.0)

    def test_single_lot_over_365_days_is_exempt(self):
        report = _tax([(date(2022, 6, 1), 1000.0)])
        self.assertGreater(report["lots"][0]["holding_days"], 365)
        self.assertAlmostEqual(report["lots"][0]["rate"], 0.0)
        self.assertEqual(report["lots"][0]["bracket"], "gt_365d")
        self.assertAlmostEqual(report["withheld_holding_period"], 0.0)

    def test_boundary_days_30_31_365_366(self):
        self.assertAlmostEqual(tax_rate_for_holding_days(30), 0.20)
        self.assertAlmostEqual(tax_rate_for_holding_days(31), 0.10)
        self.assertAlmostEqual(tax_rate_for_holding_days(365), 0.10)
        self.assertAlmostEqual(tax_rate_for_holding_days(366), 0.0)
        with self.assertRaises(ValueError):
            tax_rate_for_holding_days(-1)


class TestFifoMixing(unittest.TestCase):
    def test_multi_lot_weighted_rate_and_bracket_split(self):
        # 2000 股@20% + 1000 股@10% + 3000 股@0%；每股派 1 元
        report = _tax([
            (date(2024, 5, 20), 2000.0),   # 12 天 → 20%
            (date(2024, 3, 1), 1000.0),    # 92 天 → 10%
            (date(2023, 1, 2), 3000.0),    # >365 天 → 0%
        ])
        self.assertAlmostEqual(report["gross"], 6000.0)
        self.assertAlmostEqual(report["withheld_holding_period"], 400.0 + 100.0 + 0.0)
        self.assertAlmostEqual(report["withheld_20flat"], 1200.0)
        self.assertAlmostEqual(report["weighted_rate"], 500.0 / 6000.0)
        brackets = report["by_bracket"]
        self.assertAlmostEqual(brackets["le_30d"]["shares"], 2000.0)
        self.assertAlmostEqual(brackets["d31_to_365"]["shares"], 1000.0)
        self.assertAlmostEqual(brackets["gt_365d"]["shares"], 3000.0)
        self.assertAlmostEqual(brackets["le_30d"]["gross_pct"], 2000.0 / 6000.0)

    def test_sell_reduces_taxable_shares_fifo_order(self):
        book = FifoBook()
        book.buy("000001.SZ", date(2023, 1, 2), 1000.0)   # 老批次（免税）
        book.buy("000001.SZ", date(2024, 5, 20), 1000.0)  # 新批次（20%）
        book.sell("000001.SZ", date(2024, 5, 25), 1000.0)  # FIFO 先卖老批次
        report = compute_event_tax(_event(), book.lots("000001.SZ"))
        self.assertAlmostEqual(report["shares_total"], 1000.0)
        self.assertAlmostEqual(report["gross"], 1000.0)
        self.assertAlmostEqual(report["withheld_holding_period"], 200.0)
        self.assertEqual(report["lots"][0]["bracket"], "le_30d")

    def test_empty_holding_yields_zero(self):
        report = compute_event_tax(_event(), [])
        self.assertAlmostEqual(report["gross"], 0.0)
        self.assertAlmostEqual(report["withheld_holding_period"], 0.0)
        self.assertAlmostEqual(report["weighted_rate"], 0.0)
        self.assertEqual(report["shares_total"], 0.0)

    def test_sell_beyond_holdings_fails_closed(self):
        book = FifoBook()
        book.buy("000001.SZ", date(2024, 5, 20), 100.0)
        with self.assertRaises(ValueError):
            book.sell("000001.SZ", date(2024, 5, 21), 101.0)

def _ledger_row(*, seq: int, day: str, positions: dict[str, float],
                trade: dict | None = None, phase: str = "fill") -> dict:
    return {
        "phase": phase,
        "sequence_no": seq,
        "trading_date": day,
        "trade": trade,
        "pre_state": {"positions": {}},
        "post_state": {"positions": positions},
    }


class TestReplayLedger(unittest.TestCase):
    def test_rebuild_from_trades_and_grants(self):
        rows = [
            _ledger_row(seq=1, day="2024-01-02", positions={}),
            _ledger_row(
                seq=2, day="2024-01-03", positions={"000001.SZ": 1000.0},
                trade={"instrument_id": "000001.SZ", "side": "buy", "shares": 1000.0,
                       "execution_time": "2024-01-03T09:30:00+08:00"}),
            # 送股 100 股：无成交但持仓跳增
            _ledger_row(seq=3, day="2024-01-04", positions={"000001.SZ": 1100.0},
                        phase="snapshot"),
            _ledger_row(
                seq=4, day="2024-01-05", positions={},
                trade={"instrument_id": "000001.SZ", "side": "sell", "shares": 1100.0,
                       "execution_time": "2024-01-05T09:30:00+08:00"}),
        ]
        _book, grants, trades, snapshots = replay_ledger(rows)
        self.assertEqual(len(trades), 2)
        self.assertEqual(len(grants), 1)
        self.assertAlmostEqual(grants[0]["shares"], 100.0)
        self.assertAlmostEqual(sum(lot.shares for lot in snapshots["2024-01-04"]["000001.SZ"]), 1100.0)
        self.assertFalse(snapshots["2024-01-05"].get("000001.SZ"))

    def test_missing_trade_on_reduction_fails_closed(self):
        rows = [
            _ledger_row(
                seq=1, day="2024-01-03", positions={"000001.SZ": 1000.0},
                trade={"instrument_id": "000001.SZ", "side": "buy", "shares": 1000.0,
                       "execution_time": "2024-01-03T09:30:00+08:00"}),
            _ledger_row(seq=2, day="2024-01-04", positions={"000001.SZ": 600.0},
                        phase="snapshot"),
        ]
        with self.assertRaises(ValueError):
            replay_ledger(rows)

    def test_empty_ledger_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_ledger_rows(path)


def _make_dividend_db(path: Path) -> None:
    connection = sqlite3.connect(str(path))
    try:
        connection.execute(
            "create table dividend (id integer primary key, 证券代码 text, 方案进度 text,"
            " 股权登记日 integer, 除权除息日 integer, 派息日 integer,"
            " 每股派息税前 real, 每股送转 real, 分红对象 text)")
        rows = [
            (1, "000001.SZ", "3", 20240531, 20240601, 20240603, 0.5, 0.0, "普通股股东"),
            (2, "000002.SZ", "2", 20240531, 20240601, 20240603, 0.7, 0.0, "普通股股东"),
            (3, "000003.SZ", "3", 20240531, 20240601, None, 0.0, 0.3, "普通股股东"),
        ]
        connection.executemany(
            "insert into dividend values (?,?,?,?,?,?,?,?,?)", rows)
        connection.commit()
    finally:
        connection.close()


class TestDividendSource(unittest.TestCase):
    def test_only_implemented_rows_with_cash(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "q.db"
            _make_dividend_db(db)
            events = load_dividend_events(
                db, start=date(2024, 1, 1), end=date(2024, 12, 31))
        self.assertEqual([event.code for event in events], ["000001.SZ"])
        event = events[0]
        self.assertEqual(event.record_date, date(2024, 5, 31))
        self.assertEqual(event.ex_date, date(2024, 6, 1))
        self.assertEqual(event.pay_date, date(2024, 6, 3))
        self.assertAlmostEqual(event.cash_per_share, 0.5)

    def test_codes_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "q.db"
            _make_dividend_db(db)
            events = load_dividend_events(
                db, start=date(2024, 1, 1), end=date(2024, 12, 31),
                codes=["000002.SZ"])
        self.assertEqual(events, [])

    def test_missing_db_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_dividend_events(Path(tmp) / "nope.db",
                                     start=date(2024, 1, 1), end=date(2024, 12, 31))


class TestDecisionImpact(unittest.TestCase):
    def test_after_tax_total_and_negative_flip(self):
        impact = decision_impact(total_return=0.001, periods=122, nav_baseline=1_000_000.0,
                                 withheld=4000.0, benchmark_annual=0.10)
        self.assertAlmostEqual(impact["after_tax_total"], 0.001 - 0.004)
        self.assertLess(impact["after_tax_annual"], 0.0)
        self.assertFalse(impact["c1_after_tax_annual_ge_0"])
        self.assertTrue(impact["c1_changed"])

    def test_zero_withholding_matches_pretax(self):
        impact = decision_impact(total_return=0.169850186976, periods=122,
                                 nav_baseline=1_000_000.0, withheld=0.0,
                                 benchmark_annual=0.24636132514275433)
        self.assertAlmostEqual(impact["after_tax_total"], 0.169850186976)
        self.assertAlmostEqual(impact["after_tax_annual"], 0.36503443834209737, places=12)
        self.assertFalse(impact["c1_changed"])
        self.assertTrue(impact["c2_after_tax_excess_gt_0"])


if __name__ == "__main__":
    unittest.main()


class TestBoundaryDeclaration(unittest.TestCase):
    def test_constants_are_declared(self):
        from scripts.research import holding_period_tax as hp

        self.assertIs(hp.IS_FORMAL_AFTER_TAX_BUDGET, False)
        self.assertEqual(hp.APPROXIMATION, "fifo_from_ledger_execution_time")
        self.assertEqual(len(hp.BOUNDARIES), 5)
        text = "".join(hp.BOUNDARIES)
        for token in ("股票股利", "无 ledger 的折不可重算", "限售股", "高估税负", "二阶路径"):
            self.assertIn(token, text)

    def test_report_payload_carries_identity_and_boundaries(self):
        from scripts.research.holding_period_tax import analyze_fold

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / "ledger.jsonl"
            rows = [
                _ledger_row(seq=1, day="2024-01-02", positions={}),
                _ledger_row(
                    seq=2, day="2024-01-03", positions={"000001.SZ": 1000.0},
                    trade={"instrument_id": "000001.SZ", "side": "buy",
                           "shares": 1000.0,
                           "execution_time": "2024-01-03T09:30:00+08:00"}),
            ]
            ledger.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                encoding="utf-8")
            db = root / "q.db"
            _make_dividend_db(db)
            result = analyze_fold(ledger_path=ledger, db_path=db)

        self.assertIs(result["is_formal_after_tax_budget"], False)
        self.assertEqual(result["approximation"], "fifo_from_ledger_execution_time")
        self.assertEqual(len(result["boundaries"]), 5)
