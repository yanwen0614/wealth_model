"""ST/退市风险新买入资格过滤（``st_filter``）单测。

全部使用 ``tmp/`` 下自建的临时 sqlite（schema 同 ``history_status``），不依赖
``Z:/prd/quant_data_prd.db``（CI 无该库）。期望值手工给定，不由实现输出反推。
"""
import shutil
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from backtest.cnn_adapter.st_filter import (
    StFilterConfig,
    build_st_buy_eligible,
    st_filter_summary,
)
from config.paths import ST_FILTER_DB

COLUMNS = (
    "id", "证券代码", "交易日期", "是否ST", "是否除权除息", "是否退市风险警示",
    "是否停牌", "涨停幅度", "跌停幅度", "记录类型", "是否暂停上市",
)

DAY = date(2024, 6, 14)


def _ymd(day: date) -> int:
    return day.year * 10000 + day.month * 100 + day.day


def _temp_db_path() -> Path:
    """在系统临时目录下分配一个唯一的空 db 文件路径（不占用打开的文件句柄）。"""
    handle = tempfile.mkdtemp(prefix="st_filter_")
    return Path(handle) / "status.db"


def _make_db(rows) -> Path:
    """在临时目录建库；``rows`` 为 ``(code, date, st, delist_risk, suspended, pause)``。"""
    path = _temp_db_path()
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "create table history_status ("
            "id integer primary key, 证券代码 text, 交易日期 integer, 是否ST integer, "
            "是否除权除息 integer, 是否退市风险警示 integer, 是否停牌 integer, "
            "涨停幅度 real, 跌停幅度 real, 记录类型 text, 是否暂停上市 integer)")
        for index, (code, day, st, delist_risk, suspended, pause) in enumerate(rows, 1):
            connection.execute(
                "insert into history_status (id, 证券代码, 交易日期, 是否ST, 是否除权除息,"
                " 是否退市风险警示, 是否停牌, 涨停幅度, 跌停幅度, 记录类型, 是否暂停上市)"
                " values (?,?,?,?,0,?,?,null,null,null,?)",
                (index, code, _ymd(day), st, delist_risk, suspended, pause))
        connection.commit()
    finally:
        connection.close()
    return path


class StFilterTestCase(unittest.TestCase):
    def setUp(self):
        self._paths: list[Path] = []

    def tearDown(self):
        for path in self._paths:
            shutil.rmtree(path.parent, ignore_errors=True)

    def db(self, rows) -> Path:
        path = _make_db(rows)
        self._paths.append(path)
        return path

    def config(self, path: Path, **overrides) -> StFilterConfig:
        return StFilterConfig(db_path=str(path), **overrides)

    def eligible(self, path: Path, codes, days, config=None):
        return build_st_buy_eligible(
            codes, start=min(days), end=max(days),
            config=config or self.config(path), dates=days)


class TestBasicSemantics(StFilterTestCase):
    def test_no_records_allows(self):
        path = self.db([])
        lookup = self.eligible(path, ["000001.SZ"], [DAY])
        self.assertEqual(lookup[DAY], frozenset({"000001.SZ"}))

    def test_vendor_missing_table_raises(self):
        path = _temp_db_path()
        self._paths.append(path)
        sqlite3.connect(path).close()
        with self.assertRaises(FileNotFoundError):
            self.eligible(path, ["000001.SZ"], [DAY])

    def test_missing_db_file_raises(self):
        path = Path(tempfile.gettempdir()) / "definitely-missing-status.db"
        with self.assertRaises(FileNotFoundError):
            self.eligible(path, ["000001.SZ"], [DAY])


class TestStWindow(StFilterTestCase):
    def test_st_inside_window_blocks(self):
        path = self.db([("002089.SZ", DAY - timedelta(days=7), 1, 0, 0, 0)])
        lookup = self.eligible(path, ["002089.SZ"], [DAY])
        self.assertEqual(lookup[DAY], frozenset())

    def test_st_exactly_on_lookback_edge_blocks(self):
        # 窗口为闭区间 [d-10, d]；恰好 10 天前仍在该窗口内。
        path = self.db([("002089.SZ", DAY - timedelta(days=10), 1, 0, 0, 0)])
        lookup = self.eligible(path, ["002089.SZ"], [DAY])
        self.assertEqual(lookup[DAY], frozenset())

    def test_st_outside_window_allows(self):
        # 关键回归：摘帽后无新事件行，永久判定会误杀；11 天前应放行。
        path = self.db([("002089.SZ", DAY - timedelta(days=11), 1, 0, 0, 0)])
        lookup = self.eligible(path, ["002089.SZ"], [DAY])
        self.assertEqual(lookup[DAY], frozenset({"002089.SZ"}))

    def test_st_one_day_outside_window_allows(self):
        path = self.db([("600766.SH", DAY - timedelta(days=1102), 1, 0, 0, 0)])
        lookup = self.eligible(path, ["600766.SH"], [DAY])
        self.assertEqual(lookup[DAY], frozenset({"600766.SH"}))


class TestDelistRiskAndPause(StFilterTestCase):
    def test_delist_risk_inside_window_blocks(self):
        # block_delist_risk 默认关闭（该列实测为分红除权日），此处显式开启验证机制。
        path = self.db([("000001.SZ", DAY - timedelta(days=3), 0, 1, 0, 0)])
        config = self.config(path, block_delist_risk=True)
        lookup = self.eligible(path, ["000001.SZ"], [DAY], config=config)
        self.assertEqual(lookup[DAY], frozenset())

    def test_delist_risk_default_off_allows(self):
        # 默认配置下该列不参与判定（语义与列名不符，见模块 docstring）。
        path = self.db([("000001.SZ", DAY - timedelta(days=3), 0, 1, 0, 0)])
        lookup = self.eligible(path, ["000001.SZ"], [DAY])
        self.assertEqual(lookup[DAY], frozenset({"000001.SZ"}))

    def test_pause_inside_window_blocks(self):
        path = self.db([("000001.SZ", DAY - timedelta(days=3), 0, 0, 0, 1)])
        lookup = self.eligible(path, ["000001.SZ"], [DAY])
        self.assertEqual(lookup[DAY], frozenset())

    def test_delist_risk_outside_window_allows(self):
        path = self.db([("000001.SZ", DAY - timedelta(days=30), 0, 1, 0, 0)])
        config = self.config(path, block_delist_risk=True)
        lookup = self.eligible(path, ["000001.SZ"], [DAY], config=config)
        self.assertEqual(lookup[DAY], frozenset({"000001.SZ"}))


class TestSuspendedSameDay(StFilterTestCase):
    def test_suspended_on_day_blocks_same_day_only(self):
        days = [DAY, DAY + timedelta(days=1)]
        path = self.db([("600000.SH", DAY, 0, 0, 1, 0)])
        lookup = self.eligible(path, ["600000.SH"], days)
        self.assertEqual(lookup[DAY], frozenset())
        # 停牌不 forward-fill：次日无停牌行 → 放行。
        self.assertEqual(lookup[DAY + timedelta(days=1)], frozenset({"600000.SH"}))

    def test_suspended_on_earlier_day_does_not_block_today(self):
        day = DAY + timedelta(days=2)
        path = self.db([("600000.SH", DAY, 0, 0, 1, 0)])
        lookup = self.eligible(path, ["600000.SH"], [day])
        self.assertEqual(lookup[day], frozenset({"600000.SH"}))


class TestFlagToggles(StFilterTestCase):
    def test_block_st_false_ignores_st_rows(self):
        path = self.db([("002089.SZ", DAY - timedelta(days=2), 1, 0, 0, 0)])
        config = self.config(path, block_st=False)
        lookup = self.eligible(path, ["002089.SZ"], [DAY], config=config)
        self.assertEqual(lookup[DAY], frozenset({"002089.SZ"}))

    def test_block_suspended_false_ignores_suspension(self):
        path = self.db([("600000.SH", DAY, 0, 0, 1, 0)])
        config = self.config(path, block_suspended_same_day=False)
        lookup = self.eligible(path, ["600000.SH"], [DAY], config=config)
        self.assertEqual(lookup[DAY], frozenset({"600000.SH"}))

    def test_all_restricted_flags_off_allows_everything(self):
        path = self.db([
            ("002089.SZ", DAY - timedelta(days=2), 1, 1, 1, 1),
        ])
        config = self.config(path, block_st=False, block_delist_risk=False,
                             block_pause=False, block_suspended_same_day=False)
        lookup = self.eligible(path, ["002089.SZ"], [DAY], config=config)
        self.assertEqual(lookup[DAY], frozenset({"002089.SZ"}))


class TestBatchConsistency(StFilterTestCase):
    def test_batch_matches_per_code(self):
        rows = [
            ("000001.SZ", DAY - timedelta(days=9), 1, 0, 0, 0),
            ("000001.SZ", DAY, 0, 0, 1, 0),
            ("600000.SH", DAY - timedelta(days=30), 1, 0, 0, 0),
            ("600766.SH", DAY - timedelta(days=8), 1, 0, 0, 0),
            ("300001.SZ", DAY - timedelta(days=1), 0, 1, 0, 0),
        ]
        path = self.db(rows)
        codes = ["000001.SZ", "600000.SH", "600766.SH", "300001.SZ", "688001.SH"]
        days = [DAY - timedelta(days=offset) for offset in range(4, -1, -1)]
        # 显式开启 block_delist_risk 以覆盖该列的批量一致性（默认关闭）。
        config = self.config(path, block_delist_risk=True)
        batch = build_st_buy_eligible(codes, start=min(days), end=max(days),
                                      config=config, dates=days)
        per_code: dict[date, set[str]] = {day: set() for day in days}
        for code in codes:
            single = build_st_buy_eligible([code], start=min(days), end=max(days),
                                           config=config, dates=days)
            for day in days:
                per_code[day].update(single[day])
        self.assertEqual(
            {day: sorted(values) for day, values in batch.items()},
            {day: sorted(values) for day, values in per_code.items()})
        # 手工期望：DAY 当日 000001 停牌被拦、300001 窗口内退市风险被拦，
        # 600766 8 天前 ST 被拦，只留 600000.SH 与 688001.SH。
        self.assertEqual(batch[DAY], frozenset({"600000.SH", "688001.SH"}))

    def test_lookback_zero_only_same_day(self):
        path = self.db([("002089.SZ", DAY - timedelta(days=1), 1, 0, 0, 0)])
        config = self.config(path, lookback_days=0)
        lookup = self.eligible(path, ["002089.SZ"], [DAY], config=config)
        self.assertEqual(lookup[DAY], frozenset({"002089.SZ"}))


class TestSummary(StFilterTestCase):
    def test_summary_counts_blocked_code_days(self):
        path = self.db([("002089.SZ", DAY - timedelta(days=2), 1, 0, 0, 0)])
        codes = ["002089.SZ", "000001.SZ"]
        days = [DAY - timedelta(days=1), DAY]
        config = self.config(path)
        lookup = build_st_buy_eligible(codes, start=min(days), end=max(days),
                                       config=config, dates=days)
        summary = st_filter_summary(lookup, codes, config)
        self.assertTrue(summary["enabled"])
        self.assertEqual(summary["db"], str(path))
        self.assertEqual(summary["lookback_days"], 10)
        self.assertEqual(summary["n_days"], 2)
        self.assertEqual(summary["n_blocked_code_days"], 2)
        self.assertAlmostEqual(summary["block_rate"], 0.5)

    def test_summary_zero_total_is_safe(self):
        path = self.db([])
        config = self.config(path)
        summary = st_filter_summary({}, [], config)
        self.assertEqual(summary["n_days"], 0)
        self.assertEqual(summary["block_rate"], 0.0)


class TestConfigValidation(unittest.TestCase):
    def test_negative_lookback_rejected(self):
        with self.assertRaises(ValueError):
            StFilterConfig(db_path="x.db", lookback_days=-1)

    def test_bool_lookback_rejected(self):
        with self.assertRaises(TypeError):
            StFilterConfig(db_path="x.db", lookback_days=True)

    def test_empty_db_path_rejected(self):
        with self.assertRaises(ValueError):
            StFilterConfig(db_path="  ")


class TestCliDefaults(unittest.TestCase):
    """``walkforward_eval`` 的 ST 过滤开关默认必须关闭（D0 结果逐位不变）。"""

    def test_default_off_and_defaults(self):
        from scripts.research.walkforward_eval import _build_parser

        opts, _rest = _build_parser().parse_known_args(["--fold", "F6", "--backtest"])
        self.assertFalse(opts.st_filter)
        self.assertEqual(opts.st_filter_db, ST_FILTER_DB)
        self.assertEqual(opts.st_filter_lookback_days, 10)

    def test_flag_on(self):
        from scripts.research.walkforward_eval import _build_parser

        opts, _rest = _build_parser().parse_known_args(
            ["--fold", "F6", "--backtest", "--st-filter",
             "--st-filter-db", "D:/tmp/x.db", "--st-filter-lookback-days", "7"])
        self.assertTrue(opts.st_filter)
        self.assertEqual(opts.st_filter_db, "D:/tmp/x.db")
        self.assertEqual(opts.st_filter_lookback_days, 7)


class TestWalkforwardWiring(unittest.TestCase):
    """``_run_fold_backtest`` 必须把 ``buy_eligible_lookup`` 原样透传给 ``run_cnn_backtest``。"""

    def test_lookup_forwarded(self):
        from unittest import mock

        from scripts.research import walkforward_eval

        lookup = {DAY: frozenset({"000001.SZ"})}
        with mock.patch.object(walkforward_eval, "run_cnn_backtest") as run:
            walkforward_eval._run_fold_backtest(
                {}, parquet="x.parquet", mode="target", context=None,
                raw_market_dir="raw", target_size=100, sell_buffer=500,
                buy_eligible_lookup=lookup)
        kwargs = run.call_args.kwargs
        self.assertIs(kwargs["buy_eligible_lookup"], lookup)
        self.assertEqual(kwargs["mode"], "target")

    def test_none_forwarded_by_default(self):
        from unittest import mock

        from scripts.research import walkforward_eval

        with mock.patch.object(walkforward_eval, "run_cnn_backtest") as run:
            walkforward_eval._run_fold_backtest(
                {}, parquet="x.parquet", mode="target", context=None,
                raw_market_dir="raw", target_size=100, sell_buffer=500,
                buy_eligible_lookup=None)
        self.assertIsNone(run.call_args.kwargs["buy_eligible_lookup"])


if __name__ == "__main__":
    unittest.main()
