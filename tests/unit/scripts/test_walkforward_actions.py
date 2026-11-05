"""原始价执行上下文单测：交易日历（锚点 + buffer）、分红交叉验证、记账事件筛选。

全部合成 parquet/sqlite，不读 Z 盘。
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from scripts.research.walkforward_actions import (
    build_execution_calendar,
    legal_entitlement_shares,
    load_action_bundle,
    quantization_share_gap,
)


def _days(start: date, count: int) -> list[date]:
    return [start + timedelta(days=index) for index in range(count)]


def _write_raw(path: Path, code: str, rows: list[tuple[date, float, float]]) -> None:
    pd.DataFrame([
        {"code": code, "kline_time": pd.Timestamp(day), "open": open_price,
         "high": max(open_price, close_price), "low": min(open_price, close_price),
         "close": close_price, "volume": 1_000_000,
         "amount": close_price * 10_000 * 100_000}
        for day, open_price, close_price in rows
    ]).to_parquet(path, index=False)


def _init_db(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.executescript("""
        create table history_status (
            id integer primary key autoincrement,
            证券代码 text, 交易日期 integer, 是否ST integer, 是否停牌 integer);
        create table dividend (
            id integer primary key autoincrement, 证券代码 text, 方案进度 text,
            每股送转 float, 每股派息税前 float, 每股派息税后 float,
            股权登记日 integer, 除权除息日 integer, 派息日 integer,
            红股上市日 integer, 公告日期 integer, 分红对象 text,
            每股送股比例 float, 每股转增比例 float);
        create table forward_factor (
            id integer primary key autoincrement, 证券代码 text, 交易日期 integer,
            复权因子 float, cum_factor float);
    """)
    return connection


class ExecutionCalendarTest(unittest.TestCase):
    def test_calendar_has_anchor_inside_and_buffer(self) -> None:
        days = _days(date(2024, 1, 1), 30)
        calendar = build_execution_calendar(days, signal_start=days[3], signal_end=days[20],
                                            buffer_days=3)
        self.assertEqual(calendar[0], days[2])
        self.assertEqual(calendar[1], days[3])
        self.assertEqual(calendar[-4], days[20])
        self.assertEqual(calendar[-3:], tuple(days[21:24]))
        self.assertNotIn(days[24], calendar)

    def test_missing_anchor_fails(self) -> None:
        days = _days(date(2024, 1, 1), 10)
        with self.assertRaises(ValueError):
            build_execution_calendar(days, signal_start=days[0], signal_end=days[5])

    def test_insufficient_buffer_fails(self) -> None:
        days = _days(date(2024, 1, 1), 10)
        with self.assertRaises(ValueError):
            build_execution_calendar(days, signal_start=days[1], signal_end=days[8],
                                     buffer_days=3)


class ActionBundleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = self.root / "status.db"
        self.connection = _init_db(self.db)
        self.days = _days(date(2024, 1, 2), 12)
        self.record = self.days[3]
        self.ex = self.days[4]
        self.pay = self.days[5]
        self.listing = self.days[5]
        # 原始价：除权前 10 元，除权后 5 元（1 送 1）
        rows = []
        for index, day in enumerate(self.days):
            close = 10.0 if day < self.ex else 5.0
            rows.append((day, close, close))
        _write_raw(self.root / "A.SH.parquet", "A.SH", rows)
        _write_raw(self.root / "B.SH.parquet", "B.SH",
                   [(day, 10.0, 10.0) for day in self.days])
        self.connection.executemany(
            "insert into history_status (证券代码, 交易日期, 是否ST, 是否停牌) values (?,?,?,?)",
            [("A.SH", int(day.strftime("%Y%m%d")), 0, 0) for day in self.days],
        )
        self.connection.executemany(
            "insert into forward_factor (证券代码, 交易日期, 复权因子, cum_factor) "
            "values (?,?,?,?)",
            [("A.SH", int(self.days[0].strftime("%Y%m%d")), 1.0, 1.0),
             ("A.SH", int(self.ex.strftime("%Y%m%d")), 2.0, 2.0),
             ("B.SH", int(self.ex.strftime("%Y%m%d")), 1.5, 1.5)],
        )
        self.connection.commit()

    def tearDown(self) -> None:
        self.connection.close()
        self.temp.cleanup()

    def _add_dividend(self, code: str, *, total: float, cash: float = 0.0,
                      record: date | None = None, ex: date | None = None,
                      pay: date | None = None, listing: date | None = None,
                      progress: str = "3") -> None:
        self.connection.execute(
            "insert into dividend (证券代码, 方案进度, 每股送转, 每股派息税前, 每股派息税后,"
            " 股权登记日, 除权除息日, 派息日, 红股上市日, 公告日期, 分红对象)"
            " values (?,?,?,?,?,?,?,?,?,?,?)",
            (code, progress, total, cash, 0.0,
             None if record is None else int(record.strftime("%Y%m%d")),
             None if ex is None else int(ex.strftime("%Y%m%d")),
             None if pay is None else int(pay.strftime("%Y%m%d")),
             None if listing is None else int(listing.strftime("%Y%m%d")),
             20231220, "普通股股东"),
        )
        self.connection.commit()

    def _bundle(self, **kwargs):
        return load_action_bundle(
            db_path=self.db, raw_dir=self.root, codes=["A.SH", "B.SH"],
            start=self.days[0], end=self.days[-1], **kwargs,
        )

    def test_share_event_admitted_when_factor_matches_table(self) -> None:
        self._add_dividend("A.SH", total=1.0, record=self.record, ex=self.ex,
                           listing=self.listing)
        bundle = self._bundle()
        self.assertEqual(bundle.diagnostics["admitted_share_events"], 1)
        event = bundle.provider.events[0]
        self.assertEqual(event.share_ratio, 1.0)
        self.assertEqual(event.ex_date, self.ex)
        self.assertAlmostEqual(bundle.ex_references[("A.SH", self.ex)], 2.0)

    def test_conflicting_table_ratio_is_isolated_not_overridden(self) -> None:
        """表内比例与复权跳变矛盾 → 只隔离，绝不生成因子反推的权益。"""
        self._add_dividend("A.SH", total=0.4, record=self.record, ex=self.ex,
                           listing=self.listing)
        bundle = self._bundle()
        self.assertEqual(bundle.events, ())
        self.assertIsNotNone(bundle.provider)
        self.assertEqual(bundle.provider.events, ())
        self.assertEqual(bundle.diagnostics["table_ratio_conflicts_isolated"], 1)
        isolated = bundle.diagnostics["isolated_events"][0]
        self.assertEqual(isolated["table_total"], 0.4)
        self.assertAlmostEqual(isolated["factor_implied_total"], 1.0, places=6)
        self.assertEqual(isolated["action"].split(":")[0], "no_entitlement_generated")
        self.assertEqual(bundle.diagnostics["admitted_share_events"], 0)

    def test_cash_event_needs_pay_date(self) -> None:
        self.connection.execute(
            "insert into forward_factor (证券代码, 交易日期, 复权因子, cum_factor) "
            "values (?,?,?,?)", ("B.SH", int(self.days[2].strftime("%Y%m%d")), 1.5, 1.5))
        self.connection.commit()
        # B.SH 观测跳变 1.0（1.5/1.5）；现金 0.1/10 元 ≈ 1%，在 0.01 容差内
        self._add_dividend("B.SH", total=0.0, cash=0.0, record=self.days[1], ex=self.days[3],
                           pay=None)
        bundle = self._bundle()
        self.assertEqual(bundle.diagnostics["admitted_events"], 0)
        self.assertEqual(bundle.diagnostics["rejected_reasons"], {})

    def test_event_without_factor_jump_is_rejected(self) -> None:
        self._add_dividend("B.SH", total=0.0, cash=0.5, record=self.days[1],
                           ex=self.days[3], pay=self.days[4])
        bundle = self._bundle()
        self.assertEqual(bundle.diagnostics["admitted_events"], 0)
        self.assertEqual(bundle.diagnostics["rejected_reasons"],
                         {"factor_jump_unavailable": 1})

    def test_record_before_account_start_rejected(self) -> None:
        # 登记日早于账户起点（days[2]），除权日仍在窗口内
        self._add_dividend("A.SH", total=1.0, record=self.days[0], ex=self.days[3],
                           listing=self.days[4])
        self.connection.execute(
            "insert into forward_factor (证券代码, 交易日期, 复权因子, cum_factor) "
            "values (?,?,?,?)", ("A.SH", int(self.days[3].strftime("%Y%m%d")), 2.0, 2.0))
        self.connection.commit()
        bundle = load_action_bundle(
            db_path=self.db, raw_dir=self.root, codes=["A.SH"],
            start=self.days[2], end=self.days[-1],
        )
        self.assertEqual(bundle.diagnostics["admitted_events"], 0)
        self.assertEqual(bundle.diagnostics["rejected_reasons"],
                         {"record_before_account_start": 1})

    def test_non_admitted_progress_is_ignored(self) -> None:
        self._add_dividend("A.SH", total=1.0, record=self.record, ex=self.ex,
                           listing=self.listing, progress="2")
        bundle = self._bundle()
        self.assertEqual(bundle.diagnostics["dividend_rows_in_window"], 0)
        self.assertEqual(bundle.diagnostics["admitted_events"], 0)

    def test_corporate_actions_disabled_keeps_ex_references(self) -> None:
        self._add_dividend("A.SH", total=1.0, record=self.record, ex=self.ex,
                           listing=self.listing)
        bundle = self._bundle(include_corporate_actions=False)
        self.assertIsNone(bundle.provider)
        self.assertEqual(bundle.events, ())
        self.assertAlmostEqual(bundle.ex_references[("A.SH", self.ex)], 2.0)

    def test_share_ratio_quantized_to_cent_grid(self) -> None:
        """观测跳变 1.263157（600589 实况）→ 比例 0.26（0.01 网格）而非 0.263158。"""
        self.connection.execute(
            "update forward_factor set cum_factor=1.263157 where 证券代码='A.SH' "
            "and 交易日期=?", (int(self.ex.strftime("%Y%m%d")),))
        # 原始价改成 3.84 → 3.04（1.263157 倍）
        rows = [(day, 10.0 if day < self.ex else 10.0 / 1.263157,
                 10.0 if day < self.ex else 10.0 / 1.263157) for day in self.days]
        _write_raw(self.root / "A.SH.parquet", "A.SH", rows)
        self.connection.execute("delete from forward_factor where 证券代码='A.SH'")
        self.connection.executemany(
            "insert into forward_factor (证券代码, 交易日期, 复权因子, cum_factor) values (?,?,?,?)",
            [("A.SH", int(self.days[0].strftime("%Y%m%d")), 1.0, 1.0),
             ("A.SH", int(self.ex.strftime("%Y%m%d")), 1.263157, 1.263157)],
        )
        self.connection.commit()
        self._add_dividend("A.SH", total=0.263157, record=self.record, ex=self.ex,
                           listing=self.listing)
        bundle = self._bundle()
        self.assertEqual(bundle.provider.events[0].share_ratio, 0.26)
        self.assertEqual(bundle.provider.events[0].rounding_rule, "round_0.01")
        self.assertEqual(json.loads(json.dumps(bundle.diagnostics["admitted_share_events"])), 1)
        quantization = bundle.diagnostics["share_ratio_quantization"]
        self.assertAlmostEqual(quantization["max_abs_share_error_per_100_shares"], 0.5)
        self.assertEqual(quantization["events"][0]["table_ratio"], 0.263157)
        self.assertIn("0.5 股", quantization["note"])

    def test_share_ratio_quantization_error_is_half_share_per_100(self) -> None:
        """0.005 比例误差 × 100 股 = 0.5 股（不是旧注释的 0.005 股）。"""
        self.assertEqual(legal_entitlement_shares(100, 0.263157), 26)
        self.assertEqual(legal_entitlement_shares(1000, 0.263157), 263)
        gap = quantization_share_gap(1000, 0.263157, 0.26)
        self.assertEqual(gap["legal_shares"], 263)
        self.assertEqual(gap["quantized_shares"], 260)
        self.assertEqual(gap["gap_shares"], -3)

    def test_tax_basis_is_declared_pretax_and_incomplete(self) -> None:
        self._add_dividend("A.SH", total=1.0, record=self.record, ex=self.ex,
                           listing=self.listing)
        bundle = self._bundle()
        diagnostics = bundle.diagnostics
        self.assertEqual(diagnostics["dividend_tax_status"], "pretax")
        self.assertEqual(
            diagnostics["tax_completeness"],
            "raw_plus_historical_fees_is_not_complete_after_tax")
        self.assertIn("差别化个税", diagnostics["tax_note"])


if __name__ == "__main__":
    unittest.main()
