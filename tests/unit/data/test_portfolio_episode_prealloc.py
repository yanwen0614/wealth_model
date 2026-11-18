"""Exact preimage-AST parity on synthetic rows; no real source or torch."""
import ast
import importlib
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


# Baseline base 4b86321219856d3896d7fc4cd1e6e4a776a57be7; fullfile SHA256
# 08bf59c87b1acbdd0abec69104fead2041e036a2a4834dafe17e8632de551dc8.
# Mechanically extracted original function; no candidate-AST reconstruction.
BASELINE_FUNCTION = r'''def freeze_episode_rows(frame: pd.DataFrame, projection_identity: ProjectionIdentity,
                        episode_spec: EpisodeSpec) -> EpisodeRowStore:
    """Own all real rows, including short codes, without computing future labels."""
    cooked = _validated_frame(frame, projection_identity, episode_spec)
    raw, cs = list(APPROVED_RAW_FEATURES), list(DEFAULT_CS_RANK_FEATURES)
    mkt = list(DEFAULT_MKT_FACTOR_FEATURES)
    compute_cross_sectional_rank(cooked, cs)
    compute_market_factors(cooked, mkt)
    scaler = RelativeScaler(raw, add_mask=True)
    cs_cols = ["cs_"+column for column in cs]
    columns = tuple([*scaler.feature_cols_out, *cs_cols, *mkt])
    codes, offsets, arrays = [], [0], []
    for code, group in cooked.groupby("code", sort=True):
        values = transform_relative_group(str(code), group, raw, scaler, cs_cols, mkt)
        if values.dtype != np.dtype("float32") or values.shape != (len(group), 80) or not np.isfinite(values).all():
            raise ValueError("relative F80 transform must be finite float32")
        codes.append(str(code))
        offsets.append(offsets[-1]+len(group))
        arrays.append(values)
    rows = _Rows(tuple(codes), tuple(offsets),
                 cooked["kline_time"].to_numpy(dtype="datetime64[D]").astype("<M8[D]").tobytes(),
                 cooked["_source_row"].to_numpy(dtype="int64").astype("<i8").tobytes(),
                 cooked["_transform_context"].to_numpy(dtype="bool").tobytes(),
                 np.concatenate(arrays).astype("<f4", copy=False).tobytes())
    schema_digest = _hash_identity({"columns": columns, "dtype": "<f4", "seq_len": 60})
    preprocessing_digest = _hash_identity({
        "contract": "relative_f80_episode_rows_v1", "relative": scaler.transform_config_digest(),
        "cs": cs, "cs_neutral": CS_RANK_FILL, "mkt": mkt, "mkt_neutral": MKT_FACTOR_NEUTRAL,
    })
    content = hashlib.sha256()
    for payload in (rows.dates, rows.source_rows, rows.context, rows.features):
        content.update(len(payload).to_bytes(8, "little"))
        content.update(payload)
    identity = _hash_identity({"projection": asdict(projection_identity), "episode": asdict(episode_spec),
                               "schema": schema_digest, "preprocessing": preprocessing_digest,
                               "codes": rows.codes, "offsets": rows.offsets, "rows": content.hexdigest()})
    store = object.__new__(EpisodeRowStore)
    for name, value in (("projection", projection_identity), ("spec", episode_spec), ("identity", identity),
                        ("generation", uuid.uuid4().hex), ("schema_digest", schema_digest),
                        ("preprocessing_digest", preprocessing_digest), ("feature_columns", columns), ("_rows", rows)):
        object.__setattr__(store, name, value)
    return store'''


class EpisodePreallocParityTests(unittest.TestCase):
    def test_frozen_preimage_parity(self):
        api = importlib.import_module("data.portfolio_episode_inputs")
        root = Path(__file__).resolve().parents[3]
        tree = ast.parse(BASELINE_FUNCTION)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == "freeze_episode_rows")
        namespace = dict(vars(api))
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<fixed-baseline-function>", "exec"), namespace)
        original = namespace["freeze_episode_rows"]
        fixture_path = root / "tests/unit/data/test_portfolio_episode_inputs.py"
        fixture = next(n for n in ast.parse(fixture_path.read_bytes()).body
                       if isinstance(n, ast.FunctionDef) and n.name == "synthetic_frame")
        fixtures = {"np": np, "pd": pd, "schema": importlib.import_module("data.schema")}
        exec(compile(ast.Module(body=[fixture], type_ignores=[]), str(fixture_path), "exec"), fixtures)
        frame = fixtures["synthetic_frame"]()
        before = frame.copy(deep=True)
        projection = api.ProjectionIdentity("synthetic/prealloc-001", "a"*64, len(frame),
                                            "complete_trading_cross_section")
        spec = api.EpisodeSpec("prealloc-parity", "2021-03-01", "2021-04-10")
        old = original(frame, projection, spec)
        new = api.freeze_episode_rows(frame, projection, spec)
        pd.testing.assert_frame_equal(frame, before, check_exact=True)
        for name in ("codes", "offsets", "identity", "schema_digest", "preprocessing_digest",
                     "feature_columns", "projection", "spec"):
            self.assertEqual(getattr(old, name), getattr(new, name), name)
        for name in ("features", "dates", "context", "source_rows"):
            self.assertEqual(getattr(old._rows, name), getattr(new._rows, name), name)
            value = getattr(new, name)
            self.assertFalse(value.flags.writeable)
            with self.assertRaises(ValueError):
                value.setflags(write=True)
            with self.assertRaises(ValueError):
                value.flat[0] = 0
        self.assertEqual(new.codes, ("A", "B", "C1", "C2", "H", "Z"))
        self.assertEqual(new.offsets, (0, 100, 199, 258, 318, 377, 379))
        self.assertTrue(new.context.any())
        self.assertTrue(np.isfinite(new.features).all())
        request = (*new.codes, "UNKNOWN")
        for cutoff in ("2021-03-01", "2021-03-31", "2021-04-10"):
            left, right = old.day_refs(cutoff, request), new.day_refs(cutoff, request)
            self.assertEqual(left.issues, right.issues)
            self.assertEqual(left.candidates, right.candidates)
            fields = lambda refs: [(r.code, r.start, r.end, r.cutoff) for r in refs]
            self.assertEqual(fields(left.refs), fields(right.refs))
            expected, actual = old.gather(left.refs, 6), new.gather(right.refs, 6)
            self.assertEqual((expected.dtype, expected.shape), (actual.dtype, actual.shape))
            self.assertEqual(expected.tobytes(), actual.tobytes())
            actual[:] = 123
            self.assertEqual(new._rows.features, old._rows.features)
        frame.loc[:, "close"] = 999
        self.assertEqual(new._rows.features, old._rows.features)
