"""Physical source positions survive opt-in filtering and canonical group capture."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from data import reader
from data.scaler import RelativeScaler
from data.training_preflight import bind_prepared_dataset
from tests.unit.data.test_training_preflight import MiniSourceFixture


class ReaderTrainingPreflightTests(MiniSourceFixture):
    def test_source_positions_and_capture_short_history(self):
        pf = pq.ParquetFile(self.source)
        columns = pf.schema.names
        pf.close()
        frame = reader.read_training_positions(self.cfg, list(self.frame.columns.intersection(
            reader._default_feature_cols(columns))), columns)
        np.testing.assert_array_equal(frame["_source_row"], np.arange(len(self.frame)))
        scaler = RelativeScaler(feature_cols=reader._default_feature_cols(columns), add_mask=True)
        assembly = SimpleNamespace(bins=np.asarray(self.cfg.bins), scaler_stats=scaler,
                                   cs_rank_cols=[], mkt_factor_cols=[])
        captured = {}
        reader.build_groups(assembly, frame, self.cfg, reader._default_feature_cols(columns),
                             capture_contributor=lambda c, g, r: captured.update({c: (g, r)}))
        self.assertEqual(set(captured), {"A", "B"})
        self.assertEqual(set(assembly.groups), {"A"})
        self.assertTrue(np.isfinite(captured["B"][1][0]))

    def test_context_exact_positions_cross_rg_long_gap(self):
        self.cfg.start_date = str(self.frame[self.frame.code == "A"].kline_time.iloc[75].date())
        self.frame.loc[self.frame.index[5:12], "is_trading"] = False
        self.write_source()
        with pq.ParquetFile(self.source) as pf:
            features, all_cols = reader.resolve_feature_cols(pf, self.cfg)
        actual = reader.read_training_positions(self.cfg, features, all_cols)
        reference = self.frame.copy()
        reference["_source_row"] = np.arange(len(reference), dtype=np.int64)
        reference = reader.apply_time_filter_with_context(reader.filter_is_trading(reference), self.cfg)
        reference = reference.sort_values(["code", "kline_time"])
        np.testing.assert_array_equal(actual["_source_row"], reference["_source_row"])
        np.testing.assert_array_equal(actual["_transform_context"], reference["_transform_context"])

    def test_unordered_physical_ids_are_preserved(self):
        self.frame = self.frame.iloc[np.random.default_rng(7).permutation(len(self.frame))]
        self.write_source()
        with pq.ParquetFile(self.source) as pf:
            features, all_cols = reader.resolve_feature_cols(pf, self.cfg)
        actual = reader.read_training_positions(self.cfg, features, all_cols)
        expected = self.frame.copy()
        expected["_source_row"] = np.arange(len(expected), dtype=np.int64)
        expected = expected.sort_values(["code", "kline_time"])
        np.testing.assert_array_equal(actual["_source_row"], expected["_source_row"])
        self.assertTrue((np.diff(actual[actual.code == "A"]["_source_row"]) < 0).any())

    def test_cross_rg_unordered_source_successfully_binds_real_locators(self):
        self.frame = self.frame.iloc[np.random.default_rng(19).permutation(len(self.frame))].copy()
        self.write_source()
        expected = self.frame.copy()
        expected["_source_row"] = np.arange(len(expected), dtype=np.int64)
        expected = expected.sort_values(["code", "kline_time"])
        prepared = self.prepare()
        self.assertEqual(prepared.production.status, "PASS")
        bound, receipt = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        np.testing.assert_array_equal(prepared.bundle.index.get("source_rows"), expected["_source_row"])
        rows = expected[expected.code == "A"]["_source_row"].to_numpy(dtype=np.int64)
        sample = bound.bound.sample(0)
        self.assertEqual(sample.source_rows, tuple(int(x) for x in rows[:71]))
        self.assertTrue((np.diff(sample.source_rows) < 0).any())
        self.assertEqual(receipt.meaning, "binding_established")
        self.assertEqual(tuple(bound[0][0].shape), (80, 60))


if __name__ == "__main__":
    unittest.main()
