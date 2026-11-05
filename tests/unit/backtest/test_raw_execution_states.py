"""原始价执行状态派生单测：ST 名册、原始价涨跌停网格、除权参考价、停牌 fail-closed。

全部用合成 parquet / sqlite，不读 Z 盘。
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from backtest.cnn_adapter.ca.raw_execution_states import (
    RawExecutionStateLookup,
    load_st_roster,
)


def _days(start: date, count: int) -> list[date]:
    return [start + timedelta(days=index) for index in range(count)]


def _write_raw(path: Path, code: str, rows: list[tuple[date, float, float]],
               *, missing: set[date] | None = None) -> None:
    missing = missing or set()
    frame = pd.DataFrame([
        {"code": code, "kline_time": pd.Timestamp(day), "open": open_price,
         "high": max(open_price, close_price), "low": min(open_price, close_price),
         "close": close_price, "volume": 1_000_000,
         "amount": close_price * 10_000 * 100_000}
        for day, open_price, close_price in rows if day not in missing
    ])
    frame.to_parquet(path, index=False)


def _write_db(path: Path, rows: list[tuple[str, date, int, int]]) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "create table history_status (id integer primary key autoincrement, "
            "证券代码 text, 交易日期 integer, 是否ST integer, 是否停牌 integer)"
        )
        connection.executemany(
            "insert into history_status (证券代码, 交易日期, 是否ST, 是否停牌) values (?,?,?,?)",
            [(code, int(day.strftime("%Y%m%d")), st, susp) for code, day, st, susp in rows],
        )
        connection.commit()
    finally:
        connection.close()


class StRosterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = self.root / "status.db"
        self.days = _days(date(2024, 1, 2), 6)
        _write_db(self.db, [
            ("A.SZ", self.days[1], 1, 0),
            ("A.SZ", self.days[2], 1, 0),
            ("B.SZ", self.days[3], 0, 1),
        ])

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_roster_policy_treats_missing_rows_as_non_st(self) -> None:
        roster = load_st_roster(self.db, codes=["A.SZ", "C.SZ"], start=self.days[0],
                               end=self.days[-1])
        self.assertEqual(roster.is_st("A.SZ", self.days[1], policy="roster"), (True, True))
        # 名册段外：roster 策略按完整性假设判非 ST 且已知
        self.assertEqual(roster.is_st("A.SZ", self.days[5], policy="roster"), (False, True))
        # 完全没有记录的代码同样按假设判非 ST
        self.assertEqual(roster.is_st("C.SZ", self.days[0], policy="roster"), (False, True))

    def test_strict_policy_is_fail_closed(self) -> None:
        roster = load_st_roster(self.db, codes=["A.SZ"], start=self.days[0], end=self.days[-1])
        self.assertEqual(roster.is_st("A.SZ", self.days[1], policy="strict"), (True, True))
        self.assertEqual(roster.is_st("A.SZ", self.days[5], policy="strict"), (False, False))

    def test_missing_db_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_st_roster(self.root / "absent.db", codes=["A.SZ"], start=self.days[0],
                           end=self.days[-1])


class RawLimitGridTest(unittest.TestCase):
    """涨跌停必须在原始价格点网格上判定（D5 根因）。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = self.root / "status.db"
        _write_db(self.db, [])
        self.days = _days(date(2024, 1, 2), 4)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _lookup(self, code: str, rows, *, st_days=(), policy: str = "roster",
                ex_references=None) -> RawExecutionStateLookup:
        _write_raw(self.root / f"{code}.parquet", code, rows)
        roster = load_st_roster(self.db, codes=[code], start=self.days[0], end=self.days[-1])
        if st_days:
            roster = type(roster)(
                st_days={code: frozenset(st_days)}, suspended_days={},
                covered_codes=frozenset({code}), source=roster.source, row_count=len(st_days),
            )
        return RawExecutionStateLookup(self.root, calendar=tuple(self.days), roster=roster,
                                       st_policy=policy, ex_references=ex_references)

    def test_main_board_limit_up_detected_at_ten_percent(self) -> None:
        lookup = self._lookup("600000.SH", [
            (self.days[0], 10.0, 10.0), (self.days[1], 11.0, 11.0),
            (self.days[2], 11.5, 11.5), (self.days[3], 11.5, 11.5),
        ])
        state = lookup.get(("600000.SH", self.days[1]))
        self.assertTrue(state["limit_up"])
        self.assertTrue(state["limit_known"])
        self.assertFalse(lookup.get(("600000.SH", self.days[2]))["limit_up"])

    def test_limit_down_detected(self) -> None:
        lookup = self._lookup("600000.SH", [
            (self.days[0], 10.0, 10.0), (self.days[1], 8.9, 8.9),
            (self.days[2], 8.9, 8.9), (self.days[3], 8.9, 8.9),
        ])
        self.assertTrue(lookup.get(("600000.SH", self.days[1]))["limit_down"])

    def test_st_main_board_uses_five_percent_band(self) -> None:
        rows = [
            (self.days[0], 10.0, 10.0), (self.days[1], 10.5, 10.5),
            (self.days[2], 10.5, 10.5), (self.days[3], 10.5, 10.5),
        ]
        self.assertTrue(self._lookup("600000.SH", rows, st_days=[self.days[1]])
                        .get(("600000.SH", self.days[1]))["limit_up"])
        # 同价格在非 ST 下不是涨停（10.5/10.0 = +5% < 10%）
        self.assertFalse(self._lookup("600000.SH", rows)
                         .get(("600000.SH", self.days[1]))["limit_up"])

    def test_growth_board_uses_twenty_percent_band(self) -> None:
        rows = [
            (self.days[0], 10.0, 10.0), (self.days[1], 12.0, 12.0),
            (self.days[2], 12.0, 12.0), (self.days[3], 12.0, 12.0),
        ]
        lookup = self._lookup("300001.SZ", rows)
        self.assertTrue(lookup.get(("300001.SZ", self.days[1]))["limit_up"])

    def test_missing_bar_is_suspended_and_not_limit_known(self) -> None:
        _write_raw(self.root / "600000.SH.parquet", "600000.SH",
                   [(self.days[0], 10.0, 10.0), (self.days[2], 10.0, 10.0),
                    (self.days[3], 10.0, 10.0)])
        roster = load_st_roster(self.db, codes=["600000.SH"], start=self.days[0],
                               end=self.days[-1])
        lookup = RawExecutionStateLookup(self.root, calendar=tuple(self.days), roster=roster)
        state = lookup.get(("600000.SH", self.days[1]))
        self.assertEqual(state["market_state"], "suspended")
        self.assertFalse(state["limit_known"])
        self.assertFalse(state["limit_up"])

    def test_ex_date_reference_overrides_raw_prev_close(self) -> None:
        """送转除权日：原始前收 10 元、开盘 5.5 元，按前收会误判跌停。

        观测跳变 m=2（1 送 1）→ 参考价 5.00，开盘 5.50 = +10% 涨停而不是跌停。
        """
        rows = [
            (self.days[0], 10.0, 10.0), (self.days[1], 5.5, 5.5),
            (self.days[2], 5.5, 5.5), (self.days[3], 5.5, 5.5),
        ]
        _write_raw(self.root / "600000.SH.parquet", "600000.SH", rows)
        roster = load_st_roster(self.db, codes=["600000.SH"], start=self.days[0],
                                end=self.days[-1])
        naive = RawExecutionStateLookup(self.root, calendar=tuple(self.days), roster=roster)
        state = naive.get(("600000.SH", self.days[1]))
        self.assertTrue(state["limit_down"])
        self.assertFalse(state["limit_up"])

        corrected = RawExecutionStateLookup(
            self.root, calendar=tuple(self.days), roster=roster,
            ex_references={("600000.SH", self.days[1]): 2.0},
        )
        state = corrected.get(("600000.SH", self.days[1]))
        self.assertFalse(state["limit_down"])
        self.assertTrue(state["limit_up"])

    def test_missing_raw_file_marks_every_day_suspended(self) -> None:
        roster = load_st_roster(self.db, codes=["600000.SH"], start=self.days[0],
                               end=self.days[-1])
        lookup = RawExecutionStateLookup(self.root, calendar=tuple(self.days), roster=roster)
        for day in self.days:
            self.assertEqual(lookup.get(("600000.SH", day))["market_state"], "suspended")
        self.assertEqual(lookup.stats["raw_file_missing"], 1)

    def test_lookup_rejects_full_iteration(self) -> None:
        lookup = self._lookup("600000.SH", [(day, 10.0, 10.0) for day in self.days])
        with self.assertRaises(TypeError):
            list(lookup)
        with self.assertRaises(TypeError):
            len(lookup)


if __name__ == "__main__":
    unittest.main()
