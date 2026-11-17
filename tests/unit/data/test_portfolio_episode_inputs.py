"""Synthetic label-free rows; controlled leaf imports never execute the data facade."""
from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import sys
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if "data" not in sys.modules:
    package = types.ModuleType("data")
    package.__path__ = [str(ROOT / "data")]
    package.__spec__ = importlib.machinery.ModuleSpec("data", loader=None, is_package=True)
    sys.modules["data"] = package
reader = importlib.import_module("data.reader")
schema = importlib.import_module("data.schema")
scaler_module = importlib.import_module("data.scaler")
cs_mkt = importlib.import_module("data.cs_mkt")


def synthetic_frame():
    days = pd.date_range("2021-01-01", periods=100)
    pieces = []
    for ci, (code, begin, end) in enumerate((("A", 0, 100), ("B", 0, 100),
                                           ("C2", 40, 100), ("C1", 41, 100),
                                           ("Z", 98, 100), ("H", 0, 59))):
        t = np.arange(begin, end, dtype="float64")
        values = {col: (j+1)*.013 + t*.001 + ci*.03
                  for j, col in enumerate(schema.APPROVED_RAW_FEATURES)}
        for j, col in enumerate(schema.FEATURE_GROUPS["P"]):
            values[col] = 10+ci+t*.02+j*.003
        values["open"] = values["close"]*(1+(ci-2)*.003 + np.sin(t)*.001)
        frame = pd.DataFrame(values)
        frame["code"], frame["kline_time"] = code, days[begin:end]
        frame["volume"], frame["TOT_SHARE"] = 100+t, 1000+ci*20
        frame["is_trading"] = True
        frame["_transform_context"] = frame.kline_time < days[59]
        frame["future_ret"], frame["label_valid"] = np.nan, False
        frame.loc[frame.index[::17], "dmi"] = np.nan
        frame.loc[frame.index[::19], "amihud"] = np.inf
        if code == "B":
            frame.loc[20, "is_trading"] = False
        pieces.append(frame)
    result = pd.concat(pieces, ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)
    result["_source_row"] = np.arange(len(result), dtype="int64")
    return result


def legacy_assembly(frame):
    raw = list(schema.APPROVED_RAW_FEATURES)
    cs, mkt = list(schema.DEFAULT_CS_RANK_FEATURES), list(schema.DEFAULT_MKT_FACTOR_FEATURES)
    cooked = reader.filter_is_trading(frame.copy(deep=True))
    cs_mkt.compute_cross_sectional_rank(cooked, cs)
    cs_mkt.compute_market_factors(cooked, mkt)
    cooked = cooked.sort_values(["code", "kline_time"])
    assembly = SimpleNamespace(scaler_stats=scaler_module.RelativeScaler(raw),
                               cs_rank_cols=["cs_"+c for c in cs], mkt_factor_cols=mkt,
                               bins=np.linspace(-.38, .38, 51))
    config = SimpleNamespace(normalize="relative", seq_len=60, horizon=10,
                             require_labels=True, max_windows_per_code=None)
    reader.build_groups(assembly, cooked, config, raw)
    return assembly, cooked


class EpisodeInputsTests(unittest.TestCase):
    def api(self):
        return importlib.import_module("data.portfolio_episode_inputs")

    def store(self, frame=None):
        frame = synthetic_frame() if frame is None else frame
        api = self.api()
        source_count = max(len(frame), int(np.asarray(frame["_source_row"], dtype="int64").max())+1)
        projection = api.ProjectionIdentity("synthetic/projection-001", "a"*64, source_count,
                                            "complete_trading_cross_section")
        spec = api.EpisodeSpec("synthetic-episode", "2021-03-01", "2021-04-10")
        return api.freeze_episode_rows(frame, projection, spec)

    def test_legacy_golden_shape(self):
        assembly, _ = legacy_assembly(synthetic_frame())
        self.assertEqual(set(assembly.groups), {"A", "B"})
        self.assertEqual(assembly.groups["A"]["features"].shape, (100, 80))

    def test_label_free_ipo_short_history_and_tail_refs(self):
        store = self.store()
        result = store.day_refs("2021-04-10", ("A", "B", "C2", "C1", "H", "HELD"))
        self.assertEqual(tuple(ref.code for ref in result.refs), ("A", "B", "C2"))
        self.assertEqual(result.candidates, ("A", "B", "C2"))
        self.assertEqual({item.code: item.reason for item in result.issues},
                         {"C1": "insufficient_history", "H": "context_only", "HELD": "unknown_code"})
        self.assertIn("C1", store.codes)
        self.assertEqual(store.offsets[store.codes.index("C1")+1]-store.offsets[store.codes.index("C1")], 59)
        for day in pd.date_range("2021-03-31", "2021-04-10"):
            refs = store.day_refs(day.date().isoformat(), ("A",)).refs
            self.assertEqual(len(refs), 1)
            self.assertEqual(store.gather(refs, 1).shape, (1, 80, 60))

    def test_stale_history_is_not_current_candidate(self):
        frame = synthetic_frame()
        frame.loc[(frame.code == "A") & (frame.kline_time == "2021-04-10"), "is_trading"] = False
        result = self.store(frame).day_refs("2021-04-10", ("A",))
        self.assertEqual(len(result.refs), 1)
        self.assertEqual(result.candidates, ())
        self.assertEqual(result.issues[0].reason, "no_current_trading_row")

    def test_gather_copy_and_public_construction_tamper(self):
        api, store = self.api(), self.store()
        result = store.day_refs("2021-04-10", ("A", "B"))
        payload = store.gather(result.refs, 2)
        expected = payload.copy()
        payload[:] = 999
        np.testing.assert_array_equal(store.gather(result.refs, 2), expected)
        for view in (store.features, store.dates, store.source_rows, store.context):
            with self.assertRaises(ValueError):
                view.setflags(write=True)
            view.shape = (1, view.size)
            view.dtype = np.dtype("uint8")
        np.testing.assert_array_equal(store.gather(result.refs, 2), expected)
        with self.assertRaises(TypeError):
            api.EpisodeRowStore()
        with self.assertRaises(TypeError):
            replace(store, _rows=bytearray(b"mutable"))
        with self.assertRaises(TypeError):
            replace(result.refs[0], cutoff="2021-04-09")
        for changed in ({"generation": "forged"}, {"code": "C1"}, {"start": -1}, {"end": 1000}):
            with self.assertRaises(TypeError):
                replace(result.refs[0], **changed)
        with self.assertRaises(TypeError):
            api.DayRef(generation=store.generation, code="A", start=40, end=99, cutoff="2021-04-10")
        other = self.store()
        self.assertNotEqual(store.generation, other.generation)
        with self.assertRaises(ValueError):
            other.gather(result.refs, 2)
        with self.assertRaises(ValueError):
            store.gather(result.refs, 1)
        with self.assertRaises(ValueError):
            store.gather((result.refs[0], result.refs[0]), 2)

    def test_pre_refactor_bit_golden_and_neutral_columns(self):
        expected = {"A": "9baca171534ae4c6be1abe8cf14a2f622490e981b15f7e193fee495f8f977df4",
                    "B": "7f2eb603426e6928b701f1ff5c26d116817b99f94548986e1297da9d880e4268"}
        assembly, cooked = legacy_assembly(synthetic_frame())
        store = self.store()
        for code, digest in expected.items():
            self.assertEqual(hashlib.sha256(assembly.groups[code]["features"].tobytes()).hexdigest(), digest)
            ci = store.codes.index(code)
            lo, hi = store.offsets[ci:ci+2]
            self.assertEqual(hashlib.sha256(store.features[lo:hi].tobytes()).hexdigest(), digest)
        for column in assembly.cs_rank_cols + assembly.mkt_factor_cols:
            cooked.loc[cooked.index[::13], column] = np.inf
        neutral = {"A": "d1247ed68c0f610c05110dc418bb3d44a944ceab97242bd46007e4770ac0bcec",
                   "B": "cee779231580fd88999b1ffc1d15a3c3b2a053131553b936cbf35b5485eb2ad6"}
        for code, group in cooked.groupby("code", sort=False):
            if code in neutral:
                values = reader.transform_relative_group(str(code), group, list(schema.APPROVED_RAW_FEATURES),
                                                          assembly.scaler_stats, assembly.cs_rank_cols, assembly.mkt_factor_cols)
                self.assertEqual(hashlib.sha256(values.tobytes()).hexdigest(), neutral[code])

    def test_complete_cross_section_includes_short_codes_and_context(self):
        frame, store = synthetic_frame(), self.store()
        current = frame[(frame.kline_time == "2021-04-10") & frame.is_trading]
        ci = store.codes.index("A")
        last = store.offsets[ci+1]-1
        rank = current.dmi.rank(pct=True)[current.code == "A"].iloc[0]
        self.assertEqual(store.features[last, store.feature_columns.index("cs_dmi")], np.float32(rank))
        ret = current.close/current.open-1
        self.assertEqual(store.features[last, store.feature_columns.index("mkt_breadth_up")], np.float32((ret > 0).mean()))
        narrow = self.store(frame[frame.code.isin(["A", "B"])].copy())
        nlast = narrow.offsets[narrow.codes.index("A")+1]-1
        self.assertNotEqual(narrow.features[nlast, narrow.feature_columns.index("cs_dmi")], np.float32(rank))
        self.assertEqual(store.features[0, store.feature_columns.index("mkt_mom_20d")], 0)

    def test_window_time_source_oracle_and_future_invariance(self):
        frame = synthetic_frame()
        store = self.store(frame)
        cutoff = "2021-03-20"
        before = store.day_refs(cutoff, ("A", "B"))
        for ref in before.refs:
            mask = (frame.code == ref.code) & frame.is_trading & (frame.kline_time <= cutoff)
            actual = cast(pd.DataFrame, frame[mask]).sort_values("kline_time")
            self.assertEqual((ref.start, ref.end), (len(actual)-60, len(actual)-1))
            lo = store.offsets[store.codes.index(ref.code)]
            np.testing.assert_array_equal(store.source_rows[lo+ref.start:lo+ref.end+1], actual._source_row.iloc[-60:].to_numpy())
        future = frame.kline_time > cutoff
        frame.loc[future, "open"] = 999
        frame.loc[future, "close"] = 888
        frame.loc[future & (frame.code == "B"), "is_trading"] = False
        frame["future_ret"], frame["label_valid"] = 123., True
        later = self.store(frame)
        after = later.day_refs(cutoff, ("A", "B"))
        self.assertEqual([(r.code, r.start, r.end, r.cutoff) for r in before.refs],
                         [(r.code, r.start, r.end, r.cutoff) for r in after.refs])
        np.testing.assert_array_equal(store.gather(before.refs, 2), later.gather(after.refs, 2))

    def test_owned_rows_ignore_label_flags_and_share_without_cloning(self):
        frame = synthetic_frame()
        store = self.store(frame)
        original = store.features.copy()
        frame.loc[:, list(schema.APPROVED_RAW_FEATURES)] = 777
        np.testing.assert_array_equal(store.features, original)
        other_frame = synthetic_frame()
        other_frame["future_ret"], other_frame["label_valid"] = 999., True
        other = self.store(other_frame)
        self.assertEqual(other.identity, store.identity)
        episodes = (store,)*4
        self.assertTrue(all(item is store for item in episodes))
        self.assertEqual(store.features.nbytes, len(store.source_rows)*80*4)
        with self.assertRaises((AttributeError, TypeError)):
            store.projection.digest = "b"*64
        with self.assertRaises((ValueError, TypeError)):
            replace(store.projection, digest=bytearray(b"a"*64))
        with self.assertRaises((ValueError, TypeError)):
            replace(store.spec, normalize=["relative"])

    def test_projection_spec_schema_and_preprocessing_are_identity_bound(self):
        api, frame = self.api(), synthetic_frame()
        store = self.store(frame)
        self.assertEqual(len(store.feature_columns), 80)
        self.assertEqual(len(store.schema_digest), 64)
        self.assertEqual(len(store.preprocessing_digest), 64)
        changed = api.freeze_episode_rows(frame, replace(store.projection, digest="b"*64), store.spec)
        changed_spec = api.freeze_episode_rows(frame, store.projection, replace(store.spec, episode_id="other"))
        self.assertNotEqual(changed.identity, store.identity)
        self.assertNotEqual(changed_spec.identity, store.identity)
        np.testing.assert_array_equal(changed.features, store.features)
        with self.assertRaises(ValueError):
            api.freeze_episode_rows(frame, replace(store.projection, source_row_count=100), store.spec)
        with self.assertRaises(ValueError):
            replace(store.projection, domain="supervised_eligible")
        excessive_context = frame.copy()
        excessive_context["_transform_context"] = excessive_context.kline_time < "2021-03-02"
        with self.assertRaises(ValueError):
            api.freeze_episode_rows(excessive_context, store.projection, replace(store.spec, start_date="2021-03-02"))

    def test_strict_frame_domain_and_shape_guards(self):
        for case in ("duplicate_source", "negative_source", "duplicate_date", "nat", "intraday", "context", "dtype", "missing"):
            frame = synthetic_frame()
            if case == "duplicate_source":
                frame.loc[0, "_source_row"] = frame.loc[1, "_source_row"]
            elif case == "negative_source":
                frame.loc[0, "_source_row"] = -1
            elif case == "duplicate_date":
                idx = frame.index[frame.code == "A"][:2]
                frame.loc[idx[0], "kline_time"] = frame.loc[idx[1], "kline_time"]
            elif case == "nat":
                frame.loc[0, "kline_time"] = pd.NaT
            elif case == "intraday":
                frame.loc[0, "kline_time"] += pd.Timedelta(hours=1)
            elif case == "context":
                frame.loc[0, "_transform_context"] = not frame.loc[0, "_transform_context"]
            elif case == "dtype":
                frame["_source_row"] = frame._source_row.astype("int32")
            else:
                frame = frame.drop(columns="dmi")
            with self.subTest(case=case), self.assertRaises((ValueError, TypeError)):
                self.store(frame)
        store = self.store()
        for cutoff in ("2021-02-28", "2021-04-11", "latest"):
            with self.assertRaises(ValueError):
                store.day_refs(cutoff, ("A",))
        with self.assertRaises(ValueError):
            store.day_refs("2021-04-10", ("A", "A"))
        fake = SimpleNamespace(generation=store.generation, code="A", start=40, end=99, cutoff="2021-04-10")
        with self.assertRaises(ValueError):
            store.gather((fake,), 1)
        self.assertEqual(store.gather((), 1).shape, (0, 80, 60))


if __name__ == "__main__":
    unittest.main()
