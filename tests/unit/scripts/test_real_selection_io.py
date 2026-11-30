"""Local temporary files only; IO and failure contracts for the real probe."""
import importlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

LOCAL_TMP = Path(__file__).resolve().parents[3] / "tmp" / "real_selection_verification"
# Frozen full F1 config/identity and authorized footer-only schema; no runtime production IO.
F1_OFFLINE_GOLDEN = (
    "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"
    "LwycJWFCw7Z07fn/AWFulKc="
)


def local_temp():
    LOCAL_TMP.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=LOCAL_TMP)


class IOTests(unittest.TestCase):
    def module(self, name):
        return importlib.import_module("scripts.research.causal_probe." + name)

    def test_budget_and_deadline(self):
        budget = self.module("real_resources").Budget(8, time.time() + 10)
        budget.charge(8)
        with self.assertRaises(ValueError):
            budget.charge(1)
        with self.assertRaises(ValueError):
            self.module("real_resources").Budget(8, time.time() - 1).check()

    def test_meter_counts_repeated_reads(self):
        resources = self.module("real_resources")
        source = self.module("real_source")
        budget = resources.Budget(8, time.time() + 10)
        stream = source.Metered(io.BytesIO(b"12345678"), budget)
        self.assertEqual(stream.read(4), b"1234")
        stream.seek(0)
        self.assertEqual(stream.read(4), b"1234")
        with self.assertRaises(ValueError):
            stream.read(1)

    def test_locked_npy_rejects_malformed_headers(self):
        cache = self.module("real_cache")
        lock = self.module("windows_read_lock")
        cases = [np.array([1], dtype=object), np.ones((2, 2)), np.array([1.0])]
        with local_temp() as folder:
            for number, array in enumerate(cases):
                path = Path(folder) / f"bad{number}.npy"
                np.save(path, array)
                if number == 2:
                    with path.open("ab") as stream:
                        stream.write(b"extra")
                with lock.LockedRead(path) as held, self.assertRaises(ValueError):
                    with cache.map_npy(held, "int64"):
                        pass

    def test_locked_mapping_and_identity(self):
        cache, lock = self.module("real_cache"), self.module("windows_read_lock")
        with local_temp() as folder:
            path = Path(folder) / "good.npy"
            np.save(path, np.arange(9, dtype=np.int64))
            with lock.LockedRead(path) as held:
                with cache.map_npy(held, "int64") as array:
                    self.assertEqual(array.tolist(), list(range(9)))
                    self.assertFalse(array.flags.writeable)
                held.verify()

    @unittest.skipUnless(os.name == "nt", "Win32 mandatory share modes")
    def test_real_write_delete_rename_denied(self):
        lock = self.module("windows_read_lock")
        with local_temp() as folder:
            path = Path(folder) / "locked.bin"
            path.write_bytes(b"original")
            with lock.LockedRead(path):
                for operation in (lambda: path.write_bytes(b"changed"), path.unlink,
                                  lambda: path.rename(path.with_suffix(".other"))):
                    with self.assertRaises(OSError):
                        operation()
            path.write_bytes(b"after-close")
            self.assertEqual(path.read_bytes(), b"after-close")

    def test_strict_mode_without_historical_seal(self):
        module = self.module("real_selection")
        self.assertEqual(module.mode_status("strict_historical"), "BLOCKED_HISTORICAL_SOURCE_BINDING")
        self.assertIsNone(module.mode_status("current"))

    def test_npy_overflow_truncation_order_and_unsafe_dtype(self):
        cache, lock = self.module("real_cache"), self.module("windows_read_lock")
        cases = [{"descr": "<i8", "shape": (2**63,), "fortran_order": False},
                 {"descr": "<i8", "shape": (-1,), "fortran_order": False},
                 {"descr": "<i8", "shape": (True,), "fortran_order": False},
                 {"descr": "<i8", "shape": (1,), "fortran_order": True},
                 {"descr": "|O", "shape": (1,), "fortran_order": False},
                 {"descr": ">i8", "shape": (1,), "fortran_order": False}]
        with local_temp() as folder:
            for number, header in enumerate(cases):
                path = Path(folder) / f"header{number}.npy"
                with path.open("wb") as stream:
                    np.lib.format.write_array_header_1_0(stream, header)
                    stream.write(bytes(8))
                with lock.LockedRead(path) as held, self.assertRaises(ValueError):
                    with cache.map_npy(held, "int64"):
                        pass

    def test_footer_forecast_and_decode_memory_gate(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        source = self.module("real_source")
        budget = self.module("real_resources").Budget(1024**2, time.time() + 10)
        buffer = io.BytesIO()
        pq.write_table(pa.table({"code": ["000001.SZ"], "kline_time": ["2020-01-01"],
                                "is_trading": [True]}), buffer)
        pf = pq.ParquetFile(source.Metered(buffer, budget), pre_buffer=False)
        self.assertGreater(source.forecast(pf, len(buffer.getvalue())), len(buffer.getvalue()))
        with self.assertRaises(ValueError):
            list(source.scan(pf, ("code", "kline_time", "is_trading"), budget, rss=lambda: 768 * 1024**2))

    def test_import_fence(self):
        import builtins
        import sys
        from unittest.mock import patch

        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("data", "torch"):
                raise AssertionError("forbidden production import: " + name)
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", guarded):
            for name in ("row_oracle", "real_cache", "real_source", "real_resources", "windows_read_lock", "real_selection"):
                importlib.reload(self.module(name))
        self.assertNotIn("torch", sys.modules)

    def test_output_budget_counts_preexisting_child_files(self):
        resources = self.module("real_resources")
        with local_temp() as folder:
            root = Path(folder)
            (root / "child.log").write_bytes(bytes(1024))
            artifacts = resources.Artifacts(root, limit=1024 + 1024**2)
            with self.assertRaises(ValueError):
                artifacts.write("overflow.json", {"value": "x" * 32})

    def test_small_real_parquet_cache_pipeline(self):
        """Four local codes; cache windows are built by explicit positions, not oracle."""
        import datetime as dt

        import pyarrow as pa
        import pyarrow.parquet as pq

        source, cache = self.module("real_source"), self.module("real_cache")
        selection, lock = self.module("real_selection"), self.module("windows_read_lock")
        resources = self.module("real_resources")
        with local_temp() as folder:
            root = Path(folder)
            raw, logs, caches, output = root / "raw.parquet", root / "logs", root / "cache", root / "out"
            for path in (logs, caches, output):
                path.mkdir()
            schema = cache.literals(selection.ROOT / "data/schema.py")
            scaler = cache.literals(selection.ROOT / "data/scaler.py")
            config = {"NORMALIZE": "relative", "SEQ_LEN": 60, "HORIZON": 10, "LABEL_MODE": "excess",
                      "MAX_WINDOWS_PER_CODE": 250, "MAX_CODES": None, "CS_RANK": True, "MKT_FACTORS": True,
                      "TRAIN_START": "2019-10-01", "TRAIN_END": "2020-03-31",
                      "VAL_START": "2020-04-01", "VAL_END": "2020-09-30",
                      "BINS": np.linspace(-.38, .38, 51).tolist(), "preprocessing": {
                          "feature_cols": [c for columns in schema["FEATURE_GROUPS"].values() for c in columns],
                          "cs_rank_features": list(schema["DEFAULT_CS_RANK_FEATURES"]),
                          "mkt_factor_list": list(schema["DEFAULT_MKT_FACTOR_FEATURES"])}}
            records = []
            for code, first in (("000001.SZ", "2019-01-01"), ("000002.SZ", "2019-01-01"),
                                ("000003.SZ", "2019-10-01"), ("000004.SZ", "2020-04-01")):
                day = dt.date.fromisoformat(first)
                while day <= dt.date(2020, 9, 30):
                    text = day.isoformat()
                    trading = not (code == "000002.SZ" and
                                   ("2019-10-05" <= text <= "2019-10-09" or "2020-04-05" <= text <= "2020-04-09"))
                    records.append({"code": code, "kline_time": dt.datetime.combine(day, dt.time()),
                                    "is_trading": trading, "open": 10.0})
                    day += dt.timedelta(days=1)
            pq.write_table(pa.Table.from_pylist(records), raw, row_group_size=80)
            raw.with_suffix(".manifest.json").write_text(json.dumps({"rows": len(records)}))
            (logs / "config.json").write_text(json.dumps(config))
            (logs / "run_identity.json").write_text(json.dumps({"parquet": {"path": str(raw)}}))
            with lock.LockedRead(raw) as held:
                pf = pq.ParquetFile(held.file)
                identity = dict(held.before, row_count=len(records))
                for role, span in source.SPANS.items():
                    key = cache.canonical(cache.key_payload(config, role, span, identity,
                                          str(pf.schema_arrow), schema, scaler))[:16]
                    self.build_fixture_cache(caches / (key + "-g0"), key, records, span)
            report = selection.audit({"raw": str(raw), "log": str(logs), "cache": str(caches),
                                      "deadline": time.time() + 60}, resources.Artifacts(output))
            self.assertEqual(report["status"], "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON")
            self.assertFalse(report["historical_training_source_binding"])

    @staticmethod
    def build_fixture_cache(root, key, records, span):
        root.mkdir()
        codes, offsets, counts, dates, opens, code_ids, starts = [], [], [], [], [], [], []
        start, end = span
        for code in sorted({row["code"] for row in records}):
            valid = [r for r in records if r["code"] == code and r["is_trading"]
                     and r["kline_time"].date().isoformat() <= end]
            before = [r for r in valid if r["kline_time"].date().isoformat() < start]
            inside = [r for r in valid if r["kline_time"].date().isoformat() >= start]
            kept = before[-59:] + inside if inside else []
            local_starts = [j - 59 for j in range(59, len(kept) - 11)
                            if kept[j]["kline_time"].date().isoformat() >= start]
            if not local_starts:
                continue
            code_id = len(codes)
            codes.append(code)
            offsets.append(len(dates))
            counts.append(len(kept))
            dates.extend(int(np.datetime64(r["kline_time"], "ns").astype(np.int64)) for r in kept)
            opens.extend(r["open"] for r in kept)
            code_ids.extend([code_id] * len(local_starts))
            starts.extend(local_starts)
        for name, array in {"kline_time": np.array(dates, dtype=np.int64), "open": np.array(opens, dtype=np.float64),
                            "window_code_ids": np.array(code_ids, dtype=np.int32),
                            "window_starts": np.array(starts, dtype=np.int32)}.items():
            np.save(root / (name + ".npy"), array)
        (root / "meta.json").write_text(json.dumps({"cache_key": key, "cache_format_version": "v3_relative_groups",
            "codes": codes, "offsets": offsets, "n_per_code": counts, "total_rows": len(dates), "n_windows": len(starts)}))
        (root / ".ok").write_bytes(b"")

    def test_startup_does_not_retry_low_sample(self):
        resources = self.module("real_resources")
        values = iter([4 * 1024**3, 2 * 1024**3, 4 * 1024**3])
        pauses = []
        with self.assertRaises(ValueError):
            resources.startup(100, available=lambda: next(values), clock=lambda: 0, pause=pauses.append)
        self.assertEqual(pauses, [5])

    def test_held_child_monitor_failure_waits(self):
        from unittest.mock import MagicMock, patch

        resources = self.module("real_resources")
        child = MagicMock()
        child.pid = 123
        child.poll.return_value = None
        child.wait.return_value = -1
        with local_temp() as folder, patch("subprocess.Popen", return_value=child), patch("psutil.Process", side_effect=RuntimeError("sample")):
            report = resources.held_worker(["fake"], Path(folder), time.time() + 10)
        self.assertIn("RESOURCE_MONITOR", report["failure"])
        child.kill.assert_called()
        child.wait.assert_called_once()

    def test_decoder_rejects_missing_marker_and_ambiguous_generation(self):
        cache = self.module("real_cache")
        resources = self.module("real_resources")
        with local_temp() as folder:
            root = Path(folder)
            (root / "abc-g0").mkdir()
            with self.assertRaises(OSError), cache.cache_arrays(root, "abc", resources.Budget(1000, time.time() + 10)):
                pass
            (root / "abc-g1").mkdir()
            with self.assertRaises(ValueError), cache.cache_arrays(root, "abc", resources.Budget(1000, time.time() + 10)):
                pass

    def test_decoder_rejects_duplicate_times_and_bad_offsets(self):
        cache = self.module("real_cache")
        meta = {"codes": ["000001.SZ"], "offsets": [0], "n_per_code": [2], "total_rows": 2, "n_windows": 0}
        arrays = {"kline_time": np.array([0, 0], dtype=np.int64), "open": np.array([10., 10.]),
                  "window_starts": np.array([], dtype=np.int32), "window_code_ids": np.array([], dtype=np.int32)}
        with self.assertRaises(ValueError):
            cache.decode_actual(meta, arrays, ["000001.SZ"], "2020-01-01")
        meta["offsets"] = [1]
        with self.assertRaises(ValueError):
            cache.decode_actual(meta, arrays, ["000001.SZ"], "2020-01-01")

    def test_strict_cli_leaves_real_receipt_without_raw_open(self):
        import subprocess
        from unittest.mock import patch

        selection = self.module("real_selection")
        with local_temp() as folder:
            root = Path(folder)
            request = root / "strict_request.json"
            request.write_text(json.dumps({"mode": "strict_historical", "raw": selection.RAW,
                "log": selection.LOG, "cache": "E:/cnn_cache", "deadline": time.time() + 60}))
            head = subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                                  capture_output=True, text=True).stdout.strip()
            output = root / "causal_probe_real_strict"
            with patch.object(selection, "audit", side_effect=AssertionError("must not open raw")):
                code = selection.main(["--request", str(request), "--out", str(output),
                                       "--expected-head", head, "--expected-source-sha256",
                                       selection.canonical(selection.source_snapshot()), "--execute"])
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(code, 2)
            self.assertEqual(receipt["status"], "BLOCKED_HISTORICAL_SOURCE_BINDING")
            self.assertFalse(receipt["historical_training_source_binding"])
            self.assertTrue((output / "MANIFEST.json").is_file())

    @unittest.skipUnless(os.name == "nt", "Win32 cross-process sharing")
    def test_one_held_child_cannot_write_delete_or_rename(self):
        lock, resources = self.module("windows_read_lock"), self.module("real_resources")
        script = (
            "import pathlib,sys,numpy,pyarrow,json; p=pathlib.Path(sys.argv[1]); denied=[]\n"
            "assert 'torch' not in sys.modules and 'data' not in sys.modules\n"
            "from scripts.research.causal_probe.real_resources import environment_identity,verify_environment\n"
            "actual=environment_identity(); verify_environment(json.loads(sys.argv[2]),actual)\n"
            "print('WORKER_ENVIRONMENT',json.dumps(actual))\n"
            "for action in (lambda:p.write_bytes(b'x'),p.unlink,lambda:p.rename(p.with_suffix('.new'))):\n"
            " try: action(); denied.append(False)\n"
            " except OSError: denied.append(True)\n"
            "print(denied); sys.exit(0 if denied==[True,True,True] else 1)\n"
        )
        with local_temp() as folder:
            root = Path(folder)
            path = root / "held.bin"
            path.write_bytes(b"original")
            owner_environment = resources.environment_identity()
            print("OWNER_ENVIRONMENT", json.dumps(owner_environment))
            with lock.LockedRead(path) as held:
                report = resources.held_worker(resources.direct_python(["-c", script, str(path),
                    json.dumps(owner_environment)]), root, time.time() + 15)
                held.verify()
                print("LOCAL_HELD_CHILD_DIAGNOSTIC", json.dumps(report), (root / "worker.log").read_text())
                self.assertEqual(report["exit_code"], 0)
                self.assertIsNone(report["failure"])
                self.assertIn("[True, True, True]", (root / "worker.log").read_text())
            path.write_bytes(b"after")
            path.rename(path.with_suffix(".new"))
            path.with_suffix(".new").unlink()
            print("LOCAL_HELD_CHILD", json.dumps(report))

    @unittest.skipUnless(os.name == "nt", "Win32 existing writer conflict")
    def test_existing_writer_blocks_lock_without_path_fallback(self):
        lock = self.module("windows_read_lock")
        with local_temp() as folder:
            path = Path(folder) / "writer.bin"
            path.write_bytes(b"data")
            with path.open("r+b"), self.assertRaises(OSError):
                with lock.LockedRead(path):
                    self.fail("share lock must not fall back to a regular path open")

    def test_environment_mismatch_rejects_instead_of_using_system_packages(self):
        resources = self.module("real_resources")
        owner = resources.environment_identity()
        actual = dict(owner, executable=owner["base_executable"], forbidden_imports=[])
        resources.verify_environment(owner, actual)
        for field in ("prefix", "base_prefix", "numpy", "pyarrow", "numpy_native", "pyarrow_native", "psutil"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                resources.verify_environment(owner, dict(actual, **{field: "different-source"}))
        with self.assertRaises(ValueError):
            resources.verify_environment(owner, dict(actual, forbidden_imports=["torch"]))

    def test_v2_parent_entry_change_invalidates_frozen_source(self):
        from unittest.mock import patch

        selection = self.module("real_selection")
        with local_temp() as folder:
            root = Path(folder)
            for original in selection.source_paths():
                target = root / original.relative_to(selection.ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"# fixture\n")
            for relative in ("scripts/__init__.py", "scripts/research/__init__.py"):
                (root / relative).write_bytes(b"# parent fixture\n")
            with patch.object(selection, "ROOT", root):
                frozen = selection.canonical(selection.source_snapshot())
                for relative in ("scripts/__init__.py", "scripts/research/__init__.py"):
                    (root / relative).write_bytes(b"# changed parent entry\n")
                    self.assertNotEqual(selection.canonical(selection.source_snapshot()), frozen)
                    with self.assertRaises(ValueError):
                        selection.verify_source(frozen)
                    (root / relative).write_bytes(b"# parent fixture\n")

    def test_v2_late_successful_read_is_charged_before_failure(self):
        from unittest.mock import patch

        resources, source = self.module("real_resources"), self.module("real_source")
        clock = [0.0]

        class AdvancingStream(io.BytesIO):
            def read(self, size=-1):
                result = super().read(size)
                clock[0] = 20.0
                return result

        budget = resources.Budget(8, 10)
        with patch.object(resources.time, "time", side_effect=lambda: clock[0]):
            stream = source.Metered(AdvancingStream(b"1234"), budget)
            with self.assertRaises(ValueError):
                stream.read(4)
        self.assertEqual(budget.used, 4)
        self.assertEqual(budget.events["raw"], 4)
        selection = self.module("real_selection")
        clock[0] = 0

        def late_body(_request, _artifacts, actual_budget):
            source.Metered(AdvancingStream(b"1234"), actual_budget).read(4)

        with local_temp() as folder, patch.object(resources.time, "time", side_effect=lambda: clock[0]), \
                patch.object(selection, "_audit_body", side_effect=late_body):
            with self.assertRaises(ValueError):
                selection.audit({"deadline": 25}, resources.Artifacts(Path(folder)))
            receipt = json.loads((Path(folder) / "io_receipt.json").read_text())
            self.assertEqual(receipt["categories"]["raw"], 4)

    def test_v2_returned_bytes_survive_intervening_budget_overflow(self):
        resources, source = self.module("real_resources"), self.module("real_source")
        budget = resources.Budget(4, time.time() + 10)

        class InterveningCharge(io.BytesIO):
            def read(self, size=-1):
                budget.charge(4, "intervening")
                return super().read(size)

        with self.assertRaises(ValueError):
            source.Metered(InterveningCharge(b"1234"), budget).read(4)
        self.assertEqual(budget.used, 8)
        self.assertEqual(budget.events["raw"], 4)

    def test_v2_startup_last_available_return_cannot_be_late(self):
        resources = self.module("real_resources")
        clock, calls = [0.0], [0]

        def available():
            calls[0] += 1
            if calls[0] == 3:
                clock[0] = 11.0
            return 4 * 1024**3

        with self.assertRaises(ValueError):
            resources.startup(10, available=available, clock=lambda: clock[0], pause=lambda _: None)

    def test_v2_natural_exit_zero_after_deadline_is_not_success(self):
        from unittest.mock import MagicMock, patch

        resources = self.module("real_resources")
        clock = [0.0]
        child = MagicMock(pid=123)
        child.poll.side_effect = lambda: None if clock[0] == 0 else 0
        child.wait.return_value = 0
        process = MagicMock()
        process.parent.return_value = None
        process.children.return_value = []
        process.memory_info.return_value.rss = 1024
        with local_temp() as folder, patch("subprocess.Popen", return_value=child), \
                patch("psutil.Process", return_value=process), \
                patch.object(resources.time, "time", side_effect=lambda: clock[0]), \
                patch.object(resources.time, "sleep", side_effect=lambda _: clock.__setitem__(0, 11)):
            report = resources.held_worker(["fake"], Path(folder), 10)
        self.assertEqual(report["exit_code"], 0)
        self.assertIsNotNone(report["failure"])
        child.wait.assert_called_once()

    def test_v2_nullable_open_context_base_target_and_cache_nan(self):
        import datetime as dt

        import pyarrow as pa
        import pyarrow.parquet as pq

        source, oracle = self.module("real_source"), self.module("row_oracle")
        cache, resources = self.module("real_cache"), self.module("real_resources")
        dates = [dt.datetime.combine(dt.date(2020, 1, 1), dt.time()) + dt.timedelta(days=i) for i in range(130)]
        for null_index in (0, 60, 70):
            with self.subTest(null_index=null_index), local_temp() as folder:
                path = Path(folder) / "nullable.parquet"
                opens = [None if i == null_index else 10. for i in range(130)]
                pq.write_table(pa.table({"code": ["000001.SZ"] * 130, "kline_time": dates,
                    "is_trading": [True] * 130, "open": pa.array(opens, type=pa.float64())}), path)
                budget = resources.Budget(1024**2, time.time() + 20)
                records = list(source.scan(pq.ParquetFile(path),
                    ("code", "kline_time", "is_trading", "open"), budget, rss=lambda: 0))
                selected = oracle.select_rows(records, "2020-02-29", "2020-05-09")
                dependencies = oracle.enumerate_dependencies(selected)
                starts = [s for s in range(60) if opens[s + 60] is not None and opens[s + 70] is not None]
                meta = {"codes": ["000001.SZ"], "offsets": [0], "n_per_code": [130],
                        "total_rows": 130, "n_windows": len(starts)}
                arrays = {"kline_time": np.array(dates, dtype="datetime64[ns]").astype(np.int64),
                          "open": np.array(opens, dtype=np.float64),
                          "window_starts": np.array(starts, dtype=np.int32),
                          "window_code_ids": np.zeros(len(starts), dtype=np.int32)}
                actual = cache.decode_actual(meta, arrays, ["000001.SZ"], "2020-02-29")
                self.assertEqual(oracle.compare_actual(selected, dependencies, actual)["status"], "MATCHED")

    def test_v2_entry_preprocessing_time_counts_against_deadline(self):
        from unittest.mock import MagicMock, patch

        selection = self.module("real_selection")
        clock = [0.0]
        snapshot = selection.source_snapshot()

        def expensive_source_check():
            clock[0] = 1300.0
            return snapshot

        with local_temp() as folder:
            root = Path(folder)
            request = root / "request.json"
            request.write_text(json.dumps({"mode": "current", "raw": selection.RAW,
                "log": selection.LOG, "cache": "E:/cnn_cache", "deadline": 99999}))
            output = root / "causal_probe_real_late_preprocess"
            with patch.object(selection.time, "time", side_effect=lambda: clock[0]), \
                    patch.object(selection, "source_snapshot", side_effect=expensive_source_check), \
                    patch.object(selection, "validate_production_source"), \
                    patch.object(selection.subprocess, "run", return_value=MagicMock(stdout="frozenhead")), \
                    patch.object(selection, "environment_identity", return_value={}), \
                    patch.object(selection, "startup", side_effect=RuntimeError("startup must not be reached")) as gate:
                selection.main(["--request", str(request), "--out", str(output), "--expected-head", "frozenhead",
                                "--expected-source-sha256", selection.canonical(snapshot), "--execute"])
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["status"], "RESOURCE_DEADLINE")
            gate.assert_not_called()

    def test_v2_artifact_cpu_write_cannot_finish_after_stop_deadline(self):
        from unittest.mock import patch

        resources = self.module("real_resources")
        clock = [0.0]
        with local_temp() as folder:
            artifacts = resources.Artifacts(Path(folder))
            artifacts.deadline = 10.0
            original = resources.json.dumps

            def expensive_dump(*args, **kwargs):
                payload = original(*args, **kwargs)
                clock[0] = 11.0
                return payload

            with patch.object(resources.time, "time", side_effect=lambda: clock[0]), \
                    patch.object(resources.json, "dumps", side_effect=expensive_dump), self.assertRaises(ValueError):
                artifacts.write("late.json", {"status": "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON"})

    def test_v2_frozen_full_f1_metadata_matches_original_production_keys(self):
        import ast
        import base64
        import hashlib
        import zlib

        cache = self.module("real_cache")
        golden = json.loads(zlib.decompress(base64.b64decode(F1_OFFLINE_GOLDEN)))
        self.assertEqual(hashlib.sha256(golden["schema_text"].encode()).hexdigest(),
                         "dea24a3b3e00d59914e683254573eb1fc3f62aae187c054a77f07c6c00c4bb62")
        self.assertEqual(golden["run_identity_sha256"],
                         "3d80115bd359b7917c8753305b239afa8b59eaa087a0580ea56134746fed71da")
        self.assertEqual(len(golden["fields"]), 70)
        for role, span, expected in (
            ("training", ("2019-10-01", "2020-03-31"), "3aaea9764aedd2b6"),
            ("validation", ("2020-04-01", "2020-09-30"), "3537ebe32eeb0226"),
        ):
            payload = cache.key_payload(golden["config"], role, span, golden["run_identity"]["parquet"],
                golden["schema_text"], ast.literal_eval(golden["schema_constants_repr"]),
                ast.literal_eval(golden["scaler_constants_repr"]))
            self.assertEqual(cache.canonical(payload)[:16], expected)

    def test_v2_late_success_receipt_is_replaced_by_explicit_failure(self):
        from unittest.mock import patch

        selection, resources = self.module("real_selection"), self.module("real_resources")
        clock = [0.0]
        original = resources.json.dumps

        def late_success(value, *args, **kwargs):
            payload = original(value, *args, **kwargs)
            if isinstance(value, dict) and value.get("status") == "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON":
                clock[0] = 11.0
            return payload

        with local_temp() as folder:
            artifacts = resources.Artifacts(Path(folder), deadline=10)
            with patch.object(resources.time, "time", side_effect=lambda: clock[0]), \
                    patch.object(resources.json, "dumps", side_effect=late_success):
                code = selection.finalize(artifacts, {"status": "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON"}, 0)
            self.assertEqual(code, 1)
            report = json.loads((Path(folder) / "receipt.json").read_text())
            self.assertEqual(report["status"], "RESOURCE_DEADLINE")

    def test_v2_invalid_arrow_open_types_are_not_coerced_to_prices(self):
        import datetime as dt

        import pyarrow as pa
        import pyarrow.parquet as pq

        source, resources = self.module("real_source"), self.module("real_resources")
        for opens in (["10"], [True], [10]):
            with self.subTest(opens=opens), local_temp() as folder:
                path = Path(folder) / "bad_open.parquet"
                pq.write_table(pa.table({"code": ["000001.SZ"], "kline_time": [dt.datetime.combine(dt.date(2020, 1, 1), dt.time())],
                    "is_trading": [True], "open": opens}), path)
                with self.assertRaises(ValueError):
                    list(source.scan(pq.ParquetFile(path), ("code", "kline_time", "is_trading", "open"),
                        resources.Budget(1024**2, time.time() + 10), rss=lambda: 0))

    def test_v3_postsuccess_verification_errors_cannot_leave_exit_zero(self):
        from contextlib import ExitStack
        from unittest.mock import MagicMock, patch

        selection = self.module("real_selection")
        success = "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON"
        vectors = ((success, ValueError("BLOCKED_INPUT: final source"), False, 1, "BLOCKED_INPUT"),
                   (success, RuntimeError("final source"), False, 1, "ERROR"),
                   (success, None, True, 1, "BLOCKED_INPUT"),
                   (success, None, False, 0, success),
                   ("NOT_COVERED", None, False, 2, "NOT_COVERED"))
        for status, failure, request_failure, expected_code, expected_status in vectors:
            with self.subTest(status=status, failure=failure, request_failure=request_failure), local_temp() as folder:
                root = Path(folder)
                request, output = root / "request.json", root / "causal_probe_real_v3_mock"
                request.write_text(json.dumps({"mode": "current", "raw": selection.RAW,
                    "log": selection.LOG, "cache": "E:/cnn_cache", "deadline": time.time() + 60}))
                original_verify, request_checks = selection.LockedRead.verify, [0]
                request_path = request.resolve()

                def verify_request(held, path=request_path, fail=request_failure,
                                   checks=request_checks, verify=original_verify):
                    if held.path == path and fail and checks[0] == 0:
                        checks[0] += 1
                        raise ValueError("BLOCKED_INPUT: final request")
                    return verify(held)

                def held_child(_argv, out, _deadline, state=status):
                    actual = 0 if state == success else 2
                    (out / "worker_receipt.json").write_text(json.dumps({"status": state, "exit_code": actual,
                                                                       **selection.CLAIMS}))
                    return {"exit_code": actual, "failure": None}

                with ExitStack() as stack:
                    for name, replacement in (
                        ("verify_source", {"side_effect": [None, failure]}),
                        ("source_snapshot", {"return_value": {}}),
                        ("validate_production_source", {}), ("environment_identity", {"return_value": {}}),
                        ("startup", {"return_value": []}), ("direct_python", {"return_value": ["fake"]}),
                        ("held_worker", {"side_effect": held_child}),
                    ):
                        replacement_mock = MagicMock()
                        for field, value in replacement.items():
                            setattr(replacement_mock, field, value)
                        stack.enter_context(patch.object(selection, name, new=replacement_mock))
                    stack.enter_context(patch.object(selection.subprocess, "run", return_value=MagicMock(stdout="frozen")))
                    stack.enter_context(patch.object(selection.LockedRead, "verify", new=verify_request))
                    code = selection.main(["--request", str(request), "--out", str(output),
                        "--expected-head", "frozen", "--expected-source-sha256", "mock", "--execute"])
                report = json.loads((output / "receipt.json").read_text())
                self.assertEqual((code, report["exit_code"], report["status"]),
                                 (expected_code, expected_code, expected_status))

    def test_v3_finalizer_status_exit_consistency_preserves_nonzero(self):
        selection, resources = self.module("real_selection"), self.module("real_resources")
        success = "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON"
        for status, given, expected in ((success, 0, 0), ("NOT_COVERED", 2, 2),
                                        ("BLOCKED_INPUT", 0, 1), (success, 7, 7)):
            with self.subTest(status=status, code=given), local_temp() as folder:
                code = selection.finalize(resources.Artifacts(Path(folder), deadline=time.time() + 30),
                                          {"status": status, **selection.CLAIMS}, given)
                report = json.loads((Path(folder) / "receipt.json").read_text())
                self.assertEqual((code, report["exit_code"]), (expected, expected))
                if (status == success) != (given == 0):
                    self.assertEqual(report["status"], "ERROR_EXIT_STATUS_INCONSISTENT")
                    self.assertEqual(report["observed_exit_code"], given)
                    self.assertEqual(report["observed_status"], status)

    def test_v3_owner_pairs_real_wait_with_strict_receipt_exit_and_status(self):
        from contextlib import ExitStack
        from unittest.mock import MagicMock, patch

        selection = self.module("real_selection")
        success = "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON"
        vectors = ((2, success, 0, False), (0, success, 2, False),
                   (2, success, 2, False), (0, "NOT_COVERED", 0, False),
                   (0, success, False, False), (0, success, "0", False),
                   (0, success, None, False), (0, success, 0, True),
                   (2, "NOT_COVERED", 2, True), (2, "DIFFERENCE", 2, True))
        for actual, status, declared, consistent in vectors:
            with self.subTest(actual=actual, status=status, declared=declared), local_temp() as folder:
                root = Path(folder)
                request, output = root / "request.json", root / "causal_probe_real_v3_pair"
                request.write_text(json.dumps({"mode": "current", "raw": selection.RAW,
                    "log": selection.LOG, "cache": "E:/cnn_cache", "deadline": time.time() + 60}))

                def held_child(_argv, out, _deadline, state=status, claimed=declared, waited=actual):
                    (out / "worker_receipt.json").write_text(json.dumps({"status": state,
                        "exit_code": claimed, **selection.CLAIMS}))
                    return {"exit_code": waited, "failure": None}

                with ExitStack() as stack:
                    for name, replacement in (("verify_source", {}), ("source_snapshot", {"return_value": {}}),
                        ("validate_production_source", {}), ("environment_identity", {"return_value": {}}),
                        ("startup", {"return_value": []}), ("direct_python", {"return_value": ["fake"]}),
                        ("held_worker", {"side_effect": held_child})):
                        replacement_mock = MagicMock()
                        for field, value in replacement.items():
                            setattr(replacement_mock, field, value)
                        stack.enter_context(patch.object(selection, name, new=replacement_mock))
                    stack.enter_context(patch.object(selection.subprocess, "run", return_value=MagicMock(stdout="frozen")))
                    code = selection.main(["--request", str(request), "--out", str(output),
                        "--expected-head", "frozen", "--expected-source-sha256", "mock", "--execute"])
                receipt = json.loads((output / "receipt.json").read_text())
                held = json.loads((output / "held_worker.json").read_text())
                self.assertEqual(held["exit_code"], actual)
                if consistent:
                    self.assertEqual((code, receipt["exit_code"], receipt["status"]), (actual, actual, status))
                else:
                    self.assertNotEqual(code, 0)
                    self.assertEqual(receipt["status"], "BLOCKED_WORKER_RECEIPT_EXIT_MISMATCH")


if __name__ == "__main__":
    unittest.main()
