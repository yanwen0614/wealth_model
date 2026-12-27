"""跨平台路径配置单测（config.paths）。"""
import unittest
from pathlib import Path

from config import paths


class TestResolveZRoot(unittest.TestCase):
    def test_windows_default_is_drive(self):
        self.assertEqual(paths.resolve_z_root(is_windows=True, env_root=""), "Z:")

    def test_windows_env_override(self):
        self.assertEqual(paths.resolve_z_root(is_windows=True, env_root="D:/data"), "D:/data")

    def test_posix_default_is_quant_data(self):
        expected = str(Path.home() / "code" / "quant-data")
        self.assertEqual(paths.resolve_z_root(is_windows=False, env_root=""), expected)

    def test_posix_env_override(self):
        self.assertEqual(paths.resolve_z_root(is_windows=False, env_root="/mnt/q"), "/mnt/q")


class TestJoinZ(unittest.TestCase):
    def test_windows_keeps_forward_slash_drive_form(self):
        self.assertEqual(
            paths.join_z("Z:", "dev", "kline", "day", is_windows=True),
            "Z:/dev/kline/day",
        )

    def test_windows_env_root_joined(self):
        self.assertEqual(
            paths.join_z("D:/data", "dev", "quant_data_dev.db", is_windows=True),
            "D:/data/dev/quant_data_dev.db",
        )

    def test_posix_joins_local_root(self):
        self.assertEqual(
            paths.join_z("/mnt/q", "dev", "kline", "day", is_windows=False),
            "/mnt/q/dev/kline/day",
        )

    def test_leading_slashes_are_stripped_per_part(self):
        self.assertEqual(
            paths.join_z("Z:", "/dev/", "/kline/", "day", is_windows=True),
            "Z:/dev/kline/day",
        )


class TestConstants(unittest.TestCase):
    def test_paths_end_with_expected_leaf(self):
        self.assertTrue(paths.STATUS_DB.endswith("quant_data_dev.db"))
        self.assertTrue(paths.ST_FILTER_DB.endswith("quant_data_prd.db"))
        self.assertTrue(paths.RAW_MARKET_DIR.endswith("kline/day") or paths.RAW_MARKET_DIR.endswith("kline\\day"))
        self.assertTrue(paths.INDEX_DIR.endswith("kline_index/day") or paths.INDEX_DIR.endswith("kline_index\\day"))
        self.assertTrue(paths.DEFAULT_TRAIN_PARQUET.endswith(".parquet"))
        self.assertTrue(paths.LEGACY_PARQUET.endswith(".parquet"))

    def test_defaults_module_uses_paths(self):
        from config import defaults

        self.assertEqual(defaults.DEFAULT_PARQUET, paths.DEFAULT_TRAIN_PARQUET)
        self.assertEqual(defaults.LEGACY_PARQUET_WITH_LOOKAHEAD, paths.LEGACY_PARQUET)


if __name__ == "__main__":
    unittest.main()
