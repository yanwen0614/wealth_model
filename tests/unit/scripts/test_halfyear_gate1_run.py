"""F1 driver tests: temporary byte inputs, mock execution, no real engine/market."""
from __future__ import annotations

import copy
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from scripts.research import halfyear_gate1_run as driver


def temporary_directory():
    base = driver.REPO_ROOT / "tmp"
    base.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="halfyear_gate1_test_", dir=base)


class CliAndOutputTest(unittest.TestCase):
    def test_default_is_dry(self):
        args = driver.parse_args(["--preds", "p", "--source-repo", "s", "--generation", "g"])
        self.assertFalse(args.execute)

    def test_fixed_scope(self):
        base = ["--preds", "p", "--source-repo", "s", "--generation", "g"]
        for extra in (["--all"], ["--fold", "F11"], ["--train-protocol", "expanding"],
                      ["--execute", "--dry-run"], ["--out-root", "logs"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                driver.parse_args(base + extra)

    def test_exclusive_generation_and_traversal(self):
        with temporary_directory() as tmp, patch.object(driver, "REPO_ROOT", Path(tmp)):
            out = driver.claim_generation("one")
            sentinel = out / "sentinel"
            sentinel.write_text("keep")
            with self.assertRaises(FileExistsError):
                driver.claim_generation("one")
            self.assertEqual(sentinel.read_text(), "keep")
            for name in ("../x", "a/b", "a\\b", "..", "C:\\escape", ""):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    driver.claim_generation(name)


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class InputFixture(unittest.TestCase):
    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / "source"
        run = self.repo / "logs" / "F1" / "run"
        run.mkdir(parents=True)
        self.checkpoint = run / "best_model.pth"
        self.checkpoint.write_bytes(b"tiny checkpoint")
        self.parquet = self.root / "data.parquet"
        self.parquet.write_bytes(b"not real parquet")
        self.preds = self.root / "preds.npz"
        self.preds.write_bytes(b"deliberately not npz; dry-run must never load arrays")
        fold = driver.get_fold_v2_for_protocol("F1", "half_year")
        self.identity = {"fold": fold.as_dict(), "fold_set": "v2", "train_protocol": "half_year",
                         "predicted_horizon": 10, "label_mode": "excess", "git_head": "train_head",
                         "best_epoch": 8, "n_train": 12,
                         "parquet": {"path": str(self.parquet), "size": self.parquet.stat().st_size}}
        for part in ("train", "val", "test"):
            self.identity[part + "_window"] = {s: getattr(fold, part + "_" + s) for s in ("start", "end")}
        self.identity["test_window"]["read"] = False
        self.identity_path = run / "run_identity.json"
        dump(self.identity_path, self.identity)
        nested = {k: copy.deepcopy(self.identity[k]) for k in
                  ("fold", "fold_set", "train_protocol", "train_window", "val_window", "test_window")}
        nested.update(source_run_identity=str(self.identity_path.relative_to(self.repo)),
                      source_run_identity_sha256=driver.sha(self.identity_path),
                      source_train_git_head="train_head", source_best_epoch=8, source_n_train=12)
        self.meta = {"fold": "F1", "train_protocol": "half_year", "completed": True,
                     "purpose": "trading_inference", "require_labels": False, "sampling": "none",
                     "coverage": "full_calendar", "coverage_verified_against_calendar": True,
                     "horizon": 10, "label_mode": "excess", "y_ret_type": "open_open",
                     "preds_format": "exp_ret/true_ret/dates/codes", "n_samples": 2,
                     "n_labeled": 1, "n_unlabeled": 1,
                     "max_codes": 0, "labels_present": "partial",
                     "declared_window": {"start": fold.test_start, "end": fold.test_end, "trading_days": 2},
                     "per_day_counts": {"2020-10-09": 1, "2021-03-31": 1},
                     "first_signal_date": "2020-10-09", "last_signal_date": "2021-03-31",
                     "checkpoint": str(self.checkpoint.relative_to(self.repo)),
                     "preds_sha256": driver.sha(self.preds), "checkpoint_sha256": driver.sha(self.checkpoint),
                     "train_identity_sha256": driver.sha(self.identity_path), "train_identity": nested,
                     "parquet": str(self.parquet), "parquet_size": self.parquet.stat().st_size}
        self.meta_path = self.preds.with_name("preds_meta.json")
        dump(self.meta_path, self.meta)
        self.argv = ["--preds", str(self.preds), "--source-repo", str(self.repo), "--generation", "test"]
        self.argv += ["--raw-market-dir", str(self.root), "--index-dir", str(self.root),
                      "--status-db", str(self.parquet)]

    def validate(self):
        dump(self.meta_path, self.meta)
        return driver.validate_inputs(driver.parse_args(self.argv))


class MetadataTest(InputFixture):
    @unittest.skipUnless(os.name == "nt", "mapped Windows locator")
    def check_mapped_status_context(self, remap=False):
        access, canonical = r"Z:\fixture\status.db", Path(r"\\frozen-host\share\fixture\status.db")
        target = [canonical]
        self.argv[self.argv.index("--status-db") + 1] = access
        resolve, is_file = Path.resolve, Path.is_file
        def mapped(path, *args, **kwargs):
            return target[0] if driver.path_key(path) == driver.path_key(access) else resolve(path, *args, **kwargs)
        def exists(path):
            return True if driver.path_key(path) == driver.path_key(canonical) else is_file(path)
        captured = {}
        def manifest(args, codes, **kwargs):
            captured["identity"] = args.status_db
            captured["bindings"] = kwargs.get("access_bindings", {})
            return {"files": {}, "access_bindings": captured["bindings"]}
        def context(cache, args, index_dates):
            captured["consumer"] = args.status_db
            if remap:
                target[0] = Path(r"\\other-host\share\fixture\status.db")
                return object()
            raise RuntimeError("context captured")
        out = self.root / "captured"
        out.mkdir()
        with patch.object(Path, "resolve", mapped), patch.object(Path, "is_file", exists):
            inputs = self.validate()
            with patch.object(driver, "resource_snapshot", return_value={"satisfied": True}), \
                 patch.object(driver, "assert_unchanged"), patch.object(driver, "load_preds", return_value={"codes": ["AAA"]}), \
                 patch.object(driver, "execution_input_identity", side_effect=manifest), \
                 patch("scripts.research.neighborhood_validation.load_index", return_value=([], [])), \
                 patch.object(driver, "validate_arrays", return_value=(tuple(self.meta["per_day_counts"]), {})), \
                 patch.object(driver, "build_context", side_effect=context), \
                 self.assertRaisesRegex(ValueError if remap else RuntimeError,
                                        "execution_access_drift" if remap else "context captured"):
                driver.execute(driver.parse_args(self.argv), out, inputs, {"execution_git_dirty": False})
        self.assertEqual(captured["consumer"], access)
        self.assertEqual(captured["identity"], str(canonical))
        self.assertEqual(captured["bindings"]["status_db"],
                         {"declared": access, "access": access, "resolved": str(canonical)})

    def test_mapped_status_locator_reaches_context_but_manifest_uses_canonical(self):
        self.check_mapped_status_context()

    def test_remap_during_context_consumption_rejects_before_arm(self):
        self.check_mapped_status_context(remap=True)

    @unittest.skipUnless(os.name == "nt", "mapped Windows locator")
    def test_access_remapping_rejects_even_without_content_change(self):
        access = r"Z:\fixture\status.db"
        bindings = {"status_db": {"declared": access, "access": access,
                                  "resolved": r"\\frozen-host\share\fixture\status.db"}}
        resolve = Path.resolve
        def remapped(path, *args, **kwargs):
            return (Path(r"\\other-host\share\fixture\status.db")
                    if driver.path_key(path) == driver.path_key(access) else resolve(path, *args, **kwargs))
        with patch.object(Path, "resolve", remapped), self.assertRaisesRegex(ValueError, "execution_access_drift"):
            driver.assert_execution_inputs({"files": {}, "access_bindings": bindings})
        target = [Path(bindings["status_db"]["resolved"])]
        canonical = str(target[0])
        fingerprint = {"path": canonical, "exists": True, "resolved": driver.path_key(canonical), "sha256": "same"}
        def dynamic(path, *args, **kwargs):
            return target[0] if driver.path_key(path) == driver.path_key(access) else resolve(path, *args, **kwargs)
        def consume(*args, **kwargs):
            target[0] = Path(r"\\other-host\share\fixture\status.db")
            return dict(fingerprint)
        with patch.object(Path, "resolve", dynamic), patch.object(driver, "execution_file_identity", side_effect=consume), \
             self.assertRaisesRegex(ValueError, "execution_access_drift"):
            driver.assert_execution_inputs({"files": {canonical: {"required": True, **fingerprint}}, "access_bindings": bindings})

    @unittest.skipUnless(os.name == "nt", "legacy Windows SQLite locator")
    def test_unsupported_status_locators_reject_before_resolving_them(self):
        for locator in (r"\\server\share\status.db", str(self.root / "unsafe#name.db"), str(self.root / "unsafe%20.db")):
            self.argv[self.argv.index("--status-db") + 1] = locator
            resolve = Path.resolve
            def checked(path, *args, _locator=locator, _resolve=resolve, **kwargs):
                if driver.path_key(path) == driver.path_key(_locator):
                    self.fail("unsupported SQLite locator must fail before filesystem resolution")
                return _resolve(path, *args, **kwargs)
            with self.subTest(locator=locator), patch.object(Path, "resolve", checked), \
                 self.assertRaisesRegex(ValueError, "status_db_access_unsupported"):
                self.validate()

    def test_existing_sqlite_ro_loader_accepts_local_access_locator(self):
        import sqlite3
        from datetime import date

        from backtest_core.ext.ashare_ca.ashare_io.raw_execution_states import load_st_roster

        folder = self.root / "sqlite access spaces"
        folder.mkdir()
        database = folder / "status.db"
        connection = sqlite3.connect(database)
        try:
            connection.execute("create table history_status (证券代码 text,交易日期 integer,是否ST integer,是否停牌 integer)")
            connection.execute("insert into history_status values ('AAA',20201009,0,0)")
            connection.commit()
        finally:
            connection.close()
        bindings = driver.execution_path_bindings(SimpleNamespace(status_db=str(database),
                                   raw_market_dir=str(self.root), index_dir=str(self.root)))
        access = bindings["status_db"]["access"]
        original_hash = driver.sha(database)
        with patch("backtest_core.ext.ashare_ca.ashare_io.raw_execution_states.sqlite3.connect", wraps=sqlite3.connect) as connect:
            roster = load_st_roster(access, codes=["AAA"], start=date(2020, 10, 9), end=date(2020, 10, 9))
        self.assertEqual(roster.row_count, 1)
        self.assertEqual(roster.covered_codes, frozenset({"AAA"}))
        self.assertEqual(connect.call_args.args[0], f"file:{Path(access).as_posix()}?mode=ro")
        self.assertIs(connect.call_args.kwargs["uri"], True)
        self.assertEqual(driver.sha(database), original_hash)

    def test_caught_cpu_contract_violation_cannot_become_pass(self):
        import torch
        model = torch.nn.Linear(1, 1)
        attempts = {"cuda": lambda: torch.cuda.init(), "forward": lambda: model.forward(torch.ones(1)),
                    "loader": lambda: torch.load("never_open_this.pth")}
        for name, invoke in attempts.items():
            def attempted_execute(*_, _invoke=invoke):
                try:
                    _invoke()
                except ValueError:
                    pass
                return {"verdict": "PASS", "completion": "COMPLETE"}
            argv = self.argv + ["--execute"]
            argv[argv.index("--generation") + 1] = "sticky_" + name
            with patch.object(driver, "REPO_ROOT", self.root), \
                 patch.object(driver, "code_identity", return_value={"execution_git_dirty": False}), \
                 patch.object(driver, "assert_unchanged"), patch.object(driver, "execute_cpu", side_effect=attempted_execute):
                self.assertEqual(driver.main(argv), 1)
            out = self.root / "tmp/halfyear_gate1" / ("sticky_" + name)
            verdict = driver.read_json(out / "verdict.json")
            self.assertEqual(verdict["error_code"], "cpu_contract_violation")
            self.assertEqual(verdict["verdict"], "ERROR")
            evidence = driver.read_json(out / "cpu_contract.json")
            self.assertTrue(evidence["violations"])
            self.assertTrue(evidence["restored"])
    def test_loaded_core_mismatch_stops_before_resources_or_runner(self):
        actual_root, identity = driver.REPO_ROOT, driver.code_identity
        shadow = self.root / "inert_core.py"
        shadow.write_text("# never imported")
        def actual_identity():
            with patch.object(driver, "REPO_ROOT", actual_root):
                return identity()
        with patch.object(driver, "REPO_ROOT", self.root), \
             patch.object(driver, "code_identity", side_effect=actual_identity), \
             patch.dict(sys.modules, {"backtest_core.engine.account_runner": SimpleNamespace(__file__=str(shadow))}), \
             patch.object(driver, "resource_snapshot") as resource, \
             patch.object(driver, "load_preds") as load, patch.object(driver.gate, "_run_arm") as runner:
            self.assertEqual(driver.main(self.argv + ["--execute"]), 1)
        verdict = driver.read_json(self.root / "tmp/halfyear_gate1/test/verdict.json")
        self.assertEqual(verdict["error_code"], "core_origin_mismatch")
        for spy in (resource, load, runner):
            spy.assert_not_called()
    def test_review_required_declarations_cannot_be_missing(self):
        for key in ("max_codes", "labels_present"):
            original = self.meta.pop(key)
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError)):
                self.validate()
            self.meta[key] = original
        self.identity["test_window"].pop("read")
        dump(self.identity_path, self.identity)
        digest = driver.sha(self.identity_path)
        self.meta["train_identity_sha256"] = digest
        self.meta["train_identity"]["source_run_identity_sha256"] = digest
        with self.assertRaises((ValueError, KeyError)):
            self.validate()
    def test_review_metadata_contradictions(self):
        for key, value in (("max_codes", 20), ("labels_present", "complete")):
            original = self.meta[key]
            self.meta[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate()
            self.meta[key] = original
        self.identity["test_window"]["read"] = True
        dump(self.identity_path, self.identity)
        digest = driver.sha(self.identity_path)
        self.meta["train_identity_sha256"] = digest
        self.meta["train_identity"]["source_run_identity_sha256"] = digest
        with self.assertRaises(ValueError):
            self.validate()

    def test_nested_real_schema(self):
        result = self.validate()
        self.assertEqual(result["run_identity"]["git_head"], "train_head")
        self.assertIn("not_content_hash", result["parquet"]["verification"])

    def test_missing_and_conflicting_fields(self):
        original = copy.deepcopy(self.meta)
        for key, bad in (("completed", False), ("train_protocol", "expanding"), ("horizon", 11),
                         ("purpose", "label_eval"), ("require_labels", True), ("sampling", "sample"),
                         ("coverage", "partial"), ("coverage_verified_against_calendar", False),
                         ("label_mode", "absolute"), ("y_ret_type", "close_close"),
                         ("preds_sha256", "bad"), ("checkpoint_sha256", "bad"),
                         ("train_identity_sha256", "bad"), ("parquet_size", 999)):
            for missing in (False, True):
                self.meta = copy.deepcopy(original)
                if missing:
                    self.meta.pop(key)
                else:
                    self.meta[key] = bad
                with self.subTest(key=key, missing=missing), self.assertRaises((ValueError, KeyError)):
                    self.validate()

    def test_nested_protocol_window_and_identity_hash(self):
        original = copy.deepcopy(self.meta)
        cases = (("fold_set", "d0"), ("train_protocol", "expanding"),
                 ("source_run_identity_sha256", "wrong"),
                 ("train_window", {"start": "2010-01-01", "end": "2020-03-31"}),
                 ("fold", {"name": "F1"}))
        for key, bad in cases:
            self.meta = copy.deepcopy(original)
            self.meta["train_identity"][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate()

    def test_source_and_data_path_conflicts(self):
        for key in ("checkpoint",):
            self.meta[key] = str(self.parquet)
            with self.assertRaisesRegex(ValueError, "outside"):
                self.validate()
        self.meta["checkpoint"] = str(self.checkpoint.relative_to(self.repo))
        self.argv += ["--parquet", str(self.preds)]
        with self.assertRaisesRegex(ValueError, "CLI parquet"):
            self.validate()
        self.argv = self.argv[:-2]
        self.argv[self.argv.index("--source-repo") + 1] = str(self.root / "missing")
        with self.assertRaises(FileNotFoundError):
            self.validate()

    def test_dry_run_never_loads_context_resources_or_runner(self):
        with patch.object(driver, "REPO_ROOT", self.root), patch.object(driver, "code_identity", return_value={}), \
             patch.object(driver, "load_preds", side_effect=AssertionError("NPZ load")) as load, \
             patch.object(driver, "build_context", side_effect=AssertionError("context")) as context, \
             patch.object(driver.gate, "_run_arm", side_effect=AssertionError("runner")) as runner, \
             patch.object(driver, "resource_snapshot", side_effect=AssertionError("resource")) as resource:
            self.assertEqual(driver.main(self.argv), 0)
        verdict = driver.read_json(self.root / "tmp/halfyear_gate1/test/verdict.json")
        self.assertEqual(verdict["verdict"], "DRY_RUN_VALIDATED")
        for spy in (load, context, runner, resource):
            spy.assert_not_called()
        with patch.object(driver, "REPO_ROOT", self.root), self.assertRaises(FileExistsError):
            driver.main(self.argv + ["--execute"])
        self.assertEqual(driver.read_json(self.root / "tmp/halfyear_gate1/test/verdict.json"), verdict)

    def test_training_identity_mutations_fail_even_with_updated_hashes(self):
        original = copy.deepcopy(self.identity)
        for key, bad in (("predicted_horizon", 11), ("label_mode", "absolute"),
                         ("train_protocol", "expanding"), ("fold_set", "d0"),
                         ("parquet", {"path": str(self.preds), "size": self.parquet.stat().st_size})):
            identity = copy.deepcopy(original)
            identity[key] = bad
            dump(self.identity_path, identity)
            digest = driver.sha(self.identity_path)
            self.meta["train_identity_sha256"] = digest
            self.meta["train_identity"]["source_run_identity_sha256"] = digest
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate()

    def test_unknown_resource_and_drift_never_pass(self):
        for generation, patch_name, error in (("unknown", "resource_snapshot", "unknown GPU"),
                                               ("drift", "assert_unchanged", "input drift")):
            argv = list(self.argv) + ["--execute"]
            argv[argv.index("--generation") + 1] = generation
            with patch.object(driver, "REPO_ROOT", self.root), \
                 patch.object(driver, "code_identity", return_value={"execution_git_dirty": False}), \
                 patch.object(driver, "resource_snapshot", return_value={"satisfied": True}), \
                 patch.object(driver, patch_name, side_effect=ValueError(error)), \
                 patch.object(driver, "load_preds", side_effect=AssertionError("no load")):
                self.assertEqual(driver.main(argv), 1)
            result = driver.read_json(self.root / "tmp/halfyear_gate1" / generation / "verdict.json")
            self.assertEqual((result["verdict"], result["completion"]), ("ERROR", "INCOMPLETE"))


class IsolationTest(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows path normalization")
    def test_extended_unc_and_case_equivalence_preserves_share(self):
        self.assertEqual(driver.path_key(r"\\?\UNC\SERVER\Share\Path"), driver.path_key(r"\\server\share\path"))
        self.assertEqual(driver.path_key(r"\\?\D:\Root\Child"), driver.path_key(r"d:\root\child"))
        self.assertNotEqual(driver.path_key(r"\\?\UNC\server\other\path"), driver.path_key(r"\\server\share\path"))
    @unittest.skipUnless(os.name == "nt", "Windows extended paths")
    def test_equivalent_extended_path_is_not_escape(self):
        resolve = Path.resolve
        def prefixed(path, *args, **kwargs):
            actual = resolve(path, *args, **kwargs)
            if path.name == "concurrent" and not str(actual).startswith("\\\\?\\"):
                return Path("\\\\?\\" + str(actual))
            return actual
        with temporary_directory() as tmp, patch.object(driver, "REPO_ROOT", Path(tmp)), \
             patch.object(Path, "resolve", prefixed):
            out = driver.claim_generation("concurrent")
            self.assertTrue(out.is_dir())
            with self.assertRaises(FileExistsError):
                driver.claim_generation("concurrent")
    def test_concurrent_claim_has_one_winner(self):
        with temporary_directory() as tmp, patch.object(driver, "REPO_ROOT", Path(tmp)):
            def claim(_):
                try:
                    return driver.claim_generation("concurrent")
                except FileExistsError:
                    return None
            with ThreadPoolExecutor(2) as pool:
                self.assertEqual(sum(p is not None for p in pool.map(claim, range(2))), 1)

    def test_junction_ancestor_rejected(self):
        with temporary_directory() as tmp, temporary_directory() as outside:
            root = Path(tmp)
            # Junction creation on Windows needs no symlink privilege.
            if os.name == "nt":
                completed = subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "tmp"), outside],
                                           capture_output=True)
                self.assertEqual(completed.returncode, 0)
            else:
                (root / "tmp").symlink_to(outside, target_is_directory=True)
            with patch.object(driver, "REPO_ROOT", root), self.assertRaisesRegex(ValueError, "escaped"):
                driver.claim_generation("escape")
            self.assertEqual(list(Path(outside).iterdir()), [])


class ArraysTest(InputFixture):
    def arrays(self):
        import numpy as np
        return {"dates": np.array(["2020-10-09", "2021-03-31"], dtype="datetime64[D]"),
                "codes": np.array(["AAA", "AAA"]), "exp_ret": np.array([1.0, 2.0]),
                "true_ret": np.array([float("nan"), 1.0])}

    def test_arrays_keep_unlabeled_rows(self):
        days, report = driver.validate_arrays(self.arrays(), self.meta, self.arrays()["dates"])
        self.assertEqual(len(days), 2)
        self.assertEqual(report["nonfinite_labels"], 1)

    def test_invalid_arrays_and_calendar(self):
        import numpy as np
        base = self.arrays()
        for key, bad in (("codes", np.array(["A"])),
                         ("dates", np.array(["NaT", "2021-03-31"], dtype="datetime64[D]")),
                         ("dates", np.array(["2020-10-09", "2020-10-09"], dtype="datetime64[D]")),
                         ("exp_ret", np.array([1.0, np.nan]))):
            arrays = dict(base, **{key: bad})
            with self.subTest(key=key), self.assertRaises(ValueError):
                driver.validate_arrays(arrays, self.meta, base["dates"])
        with self.assertRaisesRegex(ValueError, "calendar coverage"):
            driver.validate_arrays(base, self.meta, np.append(base["dates"], np.datetime64("2020-10-12")))


class FactoryTest(unittest.TestCase):
    def test_policy_subclass_is_not_frozen_policy_type(self):
        class OtherPolicy(driver.gate.BatchedPolicyV2):
            pass
        adapter = SimpleNamespace(available_dates=(), predictions_for_date=lambda _: ())
        with patch.object(driver.gate, "BatchedPolicyV2", OtherPolicy):
            factory = driver.captured_factory({})(driver.gate._DelegateObserver())
            with self.assertRaisesRegex(ValueError, "runtime_policy_type"):
                factory(SimpleNamespace(adapter=adapter, occupancy=SimpleNamespace(occupied_codes=frozenset())))
    def test_private_run_arm_subscribes_one_delegate_and_uses_snapshot_nav(self):
        from datetime import date

        from backtest.cnn_adapter.runner import _assemble_observer
        evidence, calls = {}, []
        anchor, day = date(2020, 9, 30), date(2020, 10, 9)
        occupancy = SimpleNamespace(occupied_codes=frozenset(), on_update=lambda _: calls.append("occupancy"))
        adapter = SimpleNamespace(available_dates=(), predictions_for_date=lambda _: ())

        def run(**kwargs):
            extra = kwargs["extra_observers"]
            self.assertEqual(len(extra), 1)
            built = kwargs["strategy_factory"](SimpleNamespace(adapter=adapter, occupancy=occupancy))
            self.assertIs(extra[0].strategy, built.strategy)
            with patch.object(built.strategy, "on_update", side_effect=lambda _: calls.append("delegate")):
                ledger = SimpleNamespace(on_update=lambda _: calls.append("ledger"))
                observer = cast(Any, _assemble_observer)(occupancy, extra, ledger, need_identities=True)
                observer.on_update(object())
            snapshots = [SimpleNamespace(date=day, nav=123.25, cash=12.0, available_cash=12.0, positions={})]
            return SimpleNamespace(result=SimpleNamespace(account_snapshots=snapshots, order_results=[], trades=[object()]),
                                   config_hash="factory_hash", data_fingerprint="data", account_evaluation={})

        with temporary_directory() as tmp:
            out = Path(tmp)
            with patch.object(driver.gate, "run_cnn_backtest", side_effect=run), \
                 patch.object(driver.gate, "write_cnn_result", side_effect=lambda _, path: path):
                result = driver.gate._run_arm(arm=driver.gate.ArmSpec("A_deg", driver.captured_factory(evidence)),
                         common={}, out_dir=out, start_exclusive=anchor, end_inclusive=day)
            nav = driver.load_jsonl(out / "A_deg/nav.jsonl")
            self.assertEqual(nav[0]["nav"], 123.25)
            self.assertEqual(calls, ["occupancy", "delegate", "ledger"])
            self.assertEqual(evidence["on_update_count"], 1)
            self.assertEqual(result["policy"]["entry_band"], 10)

    def test_factory_policy_instance_occupancy_and_callbacks(self):
        evidence = {}
        delegate = driver.gate._DelegateObserver()
        factory = driver.captured_factory(evidence)(delegate)
        occupancy = SimpleNamespace(occupied_codes=frozenset())
        adapter = SimpleNamespace(available_dates=(), predictions_for_date=lambda _: ())
        built = factory(SimpleNamespace(adapter=adapter, occupancy=occupancy))
        self.assertIs(delegate.strategy, built.strategy)
        self.assertIs(built.strategy._occupancy, occupancy)
        self.assertEqual(built.portfolio_top_n, 100)
        self.assertEqual(factory.policy.as_dict(), {
            "name": "gate1_degenerate", "tranches": 1, "interval": 3, "weight_mode": "equal",
            "weights": [1.0],
            "entry_band": 10, "exit_rank": 600, "exit_tranches": 1, "exit_interval": 3,
            "max_holdings": 10, "cash_reserve": 0.0, "lot_size": 100})
        with patch.object(built.strategy, "on_update") as update:
            token = object()
            delegate.on_update(token)
            update.assert_called_once_with(token)
        self.assertEqual(evidence["on_update_count"], 1)
        self.assertEqual(evidence["policy_module"], "backtest.cnn_adapter.batched_v2")
        self.assertEqual(evidence["policy_qualname"], "BatchedPolicyV2")
        with self.assertRaisesRegex(ValueError, "occupancy"):
            factory(SimpleNamespace(adapter=object(), occupancy=None))


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class OutputGateTest(unittest.TestCase):
    def anonymous_fixture(self, kind):
        rows = copy.deepcopy(self.ledger)
        orders = driver.load_jsonl(self.out / "A/orders.jsonl")
        trade = copy.deepcopy(self.trade)
        reason = "locked_position" if kind == "locked" else "capacity_exceeded"
        if kind == "locked":
            rows = [r for r in rows if r["phase"] != "fill"]
            orders[0].update(side="sell", filled_shares=0)
            for row in rows:
                if row["phase"] == "submitted":
                    row["active_orders"]["own-order"]["side"] = "sell"
            trade.update(side="sell", status="locked", shares=0)
        else:
            trade.update(status="skipped", shares=0)
        for row in rows:
            if row["phase"] == "terminal":
                row.update(status="rejected" if kind == "locked" else "partial", reason=reason)
        trade.update(order_id=None, fill_id=None, sequence_no=None, reason=reason)
        return rows, orders, ([trade] if kind == "locked" else [self.trade, trade])

    def test_review_legal_locked_rejection(self):
        rows, orders, trades = self.anonymous_fixture("locked")
        report = driver.intent_coverage(rows, orders, trades, self.calendar)
        self.assertTrue(report["ok"], report)

    def test_review_legal_partial_capacity_remainder(self):
        rows, orders, trades = self.anonymous_fixture("partial")
        report = driver.intent_coverage(rows, orders, trades, self.calendar)
        self.assertTrue(report["ok"], report)

    def test_review_single_fill_cannot_prove_duplicate_raw(self):
        orders = driver.load_jsonl(self.out / "A/orders.jsonl")
        report = driver.intent_coverage(self.ledger, orders, [self.trade, self.trade], self.calendar)
        self.assertFalse(report["ok"], report)

    def test_anonymous_events_require_exact_single_source(self):
        for kind in ("locked", "partial"):
            for mutation in ("submission", "reason", "side", "day", "shares", "duplicate", "terminal"):
                rows, orders, trades = self.anonymous_fixture(kind)
                if mutation == "submission":
                    rows = [r for r in rows if r["phase"] != "submitted"]
                elif mutation == "duplicate":
                    trades.append(copy.deepcopy(trades[-1]))
                elif mutation == "terminal":
                    for row in rows:
                        if row["phase"] == "terminal":
                            row["status"] = "filled"
                else:
                    key, value = {"reason": ("reason", "wrong_reason"), "side": ("side", "wrong_side"),
                                  "day": ("execution_time", self.calendar[-1] + "T09:30:00+08:00"),
                                  "shares": ("shares", 1)}[mutation]
                    trades[-1][key] = value
                with self.subTest(kind=kind, mutation=mutation):
                    self.assertFalse(driver.intent_coverage(rows, orders, trades, self.calendar)["ok"])

    def test_two_distinct_fills_are_consumed_once_each(self):
        rows = copy.deepcopy(self.ledger)
        other = {**self.trade, "fill_id": "own-order:attempt:1:fill:2", "sequence_no": 8}
        for row in rows:
            if row["phase"] == "terminal":
                row["sequence_no"] = 9
        original_fill = next(r for r in rows if r["phase"] == "fill")
        rows.append({**original_fill, "fill_id": other["fill_id"], "sequence_no": 8, "trade": other})
        orders = driver.load_jsonl(self.out / "A/orders.jsonl")
        orders[0]["filled_shares"] = 200
        report = driver.intent_coverage(rows, orders, [self.trade, other], self.calendar)
        self.assertTrue(report["ok"], report)
        self.assertEqual((report["fills_required"], report["fills_unconsumed"]), (2, 0))
        missing = driver.intent_coverage(rows, orders, [self.trade], self.calendar)
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["fills_unconsumed"], 1)
        rows[-1]["fill_id"] = self.trade["fill_id"]
        self.assertFalse(driver.intent_coverage(rows, orders, [self.trade, other], self.calendar)["ok"])
    def test_matching_id_is_insufficient_when_trade_identity_is_wrong(self):
        rows = copy.deepcopy(self.ledger)
        trade = copy.deepcopy(self.trade)
        trade["instrument_id"] = "WRONG"
        for row in rows:
            if row["phase"] == "fill":
                row["trade"] = trade
        report = driver.intent_coverage(rows, driver.load_jsonl(self.out / "A/orders.jsonl"), [trade], self.calendar)
        self.assertFalse(report["ok"])
        self.assertIn("trade_submitted_identity_mismatch", {p["code"] for p in report["problems"]})
    def test_verified_system_liquidation_is_distinct_from_strategy_submission(self):
        day = self.calendar[-1]
        oid = f"run:liquidation:{day}:LIQ"
        before = {"positions": {"LIQ": 100}, "locked": {}, "unlisted_entitlements": {}}
        after = {"positions": {}, "locked": {}, "unlisted_entitlements": {}}
        trade = {**self.trade, "order_id": oid, "fill_id": oid + ":attempt:1:fill:1",
                 "sequence_no": 10,
                 "status": "forced_exit", "reason": "forced_exit", "instrument_id": "LIQ", "side": "sell",
                 "execution_time": day + "T09:30:00+08:00"}
        fill = {"phase": "fill", "order_id": oid, "event_id": "run:execution:10", "sequence_no": 10,
                "trading_date": day, "attempt_id": oid + ":attempt:1", "fill_id": trade["fill_id"],
                "trade": trade, "pre_state": before, "post_state": after}
        terminal = {**fill, "phase": "terminal", "sequence_no": 11, "status": "filled"}
        rows = self.ledger + [fill, terminal]
        orders = driver.load_jsonl(self.out / "A/orders.jsonl")
        report = driver.intent_coverage(rows, orders, [self.trade, trade], self.calendar)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["system_orders_verified"], 1)
        trade["status"] = "filled"
        self.assertFalse(driver.intent_coverage(rows, orders, [self.trade, trade], self.calendar)["ok"])

    def test_unidentified_rejected_trade_uses_within_arm_multiset(self):
        rows = copy.deepcopy([r for r in self.ledger if r["phase"] != "fill"])
        for row in rows:
            if row["phase"] == "terminal":
                row.update(status="rejected", reason="limit_up")
        orders = [{"order_id": "own-order", "instrument_id": "AAA", "side": "buy", "filled_shares": 0}]
        skipped = {**self.trade, "order_id": None, "fill_id": None, "sequence_no": None,
                   "status": "skipped", "reason": "limit_up", "shares": 0}
        self.assertTrue(driver.intent_coverage(rows, orders, [skipped], self.calendar)["ok"])
        self.assertFalse(driver.intent_coverage(rows, orders, [skipped, skipped], self.calendar)["ok"])
    def test_remove_one_submission_even_if_batch_map_still_lists_it(self):
        rows = copy.deepcopy(self.ledger)
        other = copy.deepcopy(self.trade)
        other["order_id"] = "second-order"
        other.update(fill_id="second-order:attempt:1:fill:1", sequence_no=10)
        sub = next(r for r in rows if r["phase"] == "submitted")
        sub["active_orders"]["second-order"] = {"instrument_id": "AAA", "side": "buy"}
        rows += [{**sub, "order_id": "second-order", "sequence_no": 9},
                 {**sub, "order_id": "second-order", "sequence_no": 10, "phase": "fill", "trade": other,
                  "fill_id": other["fill_id"]},
                 {**sub, "order_id": "second-order", "sequence_no": 11, "phase": "terminal"}]
        orders = [{"order_id": oid, "instrument_id": "AAA", "side": "buy", "filled_shares": 100}
                  for oid in ("own-order", "second-order")]
        self.assertTrue(driver.intent_coverage(rows, orders, [self.trade, other], self.calendar)["ok"])
        missing = [r for r in rows if not (r["phase"] == "submitted" and r["order_id"] == "second-order")]
        result = driver.intent_coverage(missing, orders, [self.trade, other], self.calendar)
        self.assertFalse(result["ok"])
        self.assertEqual(result["orders_linked"], 1)

    def test_t1_submission_provenance_allows_snapshot_only_days(self):
        result = driver.intent_coverage(self.ledger, driver.load_jsonl(self.out / "A/orders.jsonl"),
                                        [self.trade], self.calendar)
        self.assertTrue(result["ok"])
        self.assertEqual(result["trades_linked"], 1)
        self.assertIn(self.calendar[0], result["explicit_no_order_days"])
    def test_review_snapshots_without_submitted_cannot_pass(self):
        for arm in driver.ARMS:
            jsonl(self.out / arm / "ledger.jsonl", [r for r in self.ledger if r["phase"] != "submitted"])
        self.assertFalse(self.check()["ok"])
    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.day = "2020-10-09"
        self.days = (self.day,)
        self.calendar = ("2020-09-30", self.day, "2020-10-12", "2020-10-13", "2020-10-14")
        state = {"positions": {}, "locked": {"LOCKED": 100}, "unlisted_entitlements": {}}
        self.ledger = [{"trading_date": d, "sequence_no": i, "phase": "snapshot",
                        "pre_state": state, "post_state": state} for i, d in enumerate(self.calendar, 1)]
        self.trade = {"order_id": "own-order", "instrument_id": "AAA", "side": "buy", "shares": 100,
                      "fill_id": "own-order:attempt:1:fill:1", "sequence_no": 7,
                      "status": "filled", "signal_time": "2020-09-30T15:00:00+08:00",
                      "execution_time": self.day + "T09:30:00+08:00"}
        sub = {"trading_date": self.day, "sequence_no": 6, "phase": "submitted", "order_id": "own-order",
               "active_orders": {"own-order": {"instrument_id": "AAA", "side": "buy"}},
               "pre_state": state, "post_state": state}
        self.ledger += [sub, {**sub, "sequence_no": 7, "phase": "fill", "trade": self.trade,
                             "fill_id": self.trade["fill_id"]},
                        {**sub, "sequence_no": 8, "phase": "terminal", "status": "filled"}]
        for arm in driver.ARMS:
            folder = self.out / arm
            folder.mkdir()
            jsonl(folder / "ledger.jsonl", self.ledger)
            jsonl(folder / "nav.jsonl", [{"date": self.day, "nav": 1.0}])
            jsonl(folder / "trades_raw.jsonl", [self.trade])
            jsonl(folder / "orders.jsonl", [{"order_id": "own-order", "instrument_id": "AAA", "side": "buy",
                                            "filled_shares": 100}])
        self.comparison = {"ok": True, "band_equivalence": {"status": "pass", "n_days_checked": 1, "n_days_required": 1}}

    def check(self, ranking=lambda _: ("AAA",)):
        return driver.check_outputs(self.out, self.comparison, self.days, self.calendar, ranking)

    def test_union_not_positions_is_legal(self):
        result = self.check()
        self.assertTrue(result["ok"])
        report = driver.read_json(self.out / "A_union.json")
        self.assertGreater(report["scope_daily_decision"]["n_union_ne_positions"], 0)

    def test_empty_nav_trades_ledger_and_missing_buffer_fail(self):
        for filename in ("nav.jsonl", "trades_raw.jsonl", "ledger.jsonl"):
            path = self.out / "A" / filename
            original = path.read_text()
            jsonl(path, [])
            result = self.check()
            self.assertFalse(result["ok"], filename)
            path.write_text(original)
            for union in self.out.glob("*_union.json"):
                union.unlink()
        jsonl(self.out / "A/ledger.jsonl", [r for r in self.ledger if r["trading_date"] != self.calendar[-1]])
        self.assertFalse(self.check()["ok"])

    def test_empty_candidates_fail(self):
        self.assertFalse(self.check(ranking=lambda _: ())["ok"])

    def test_union_overflow_and_missing_scope_fail(self):
        path = self.out / "A/ledger.jsonl"
        valid_report = driver.summarize_ledger(path)
        self.assertTrue(driver.union_ok(valid_report))
        rows = copy.deepcopy(self.ledger)
        rows[0]["post_state"]["positions"] = {str(i): 100 for i in range(11)}
        jsonl(path, rows)
        self.assertFalse(self.check()["ok"])
        for scope in driver.SCOPES:
            incomplete = copy.deepcopy(valid_report)
            incomplete.pop(scope)
            self.assertFalse(driver.union_ok(incomplete))

    def test_incomplete_band_is_fail(self):
        self.comparison["band_equivalence"]["n_days_required"] = 2
        self.assertFalse(self.check()["ok"])


class MiniCompareTest(unittest.TestCase):
    def test_reused_compare_detects_bit_trade_multiplicity_and_intent(self):
        from datetime import UTC, datetime, timedelta

        from backtest_core.contracts import EventStatus, Side, TradeEvent

        from backtest.cnn_adapter import execution_ledger as ledger
        now = datetime(2020, 10, 9, 9, 30, tzinfo=UTC)
        trade = TradeEvent(now - timedelta(days=1), now, "AAA", Side.BUY, 100, 1.0, 1.0, 100.0,
                           5.0, 0.0, 0.01, 0.0, 0.1, EventStatus.FILLED, None)
        raw = ledger.raw_trade_record(trade)
        with temporary_directory() as tmp:
            out = Path(tmp)
            state = {"positions": {}, "locked": {}, "unlisted_entitlements": {}}
            for arm in driver.ARMS:
                folder = out / arm
                folder.mkdir()
                (folder / "result").mkdir()
                jsonl(folder / "nav.jsonl", [{"date": "2020-10-09", "nav": 1.0}])
                jsonl(folder / "trades_raw.jsonl", [raw])
                jsonl(folder / "orders.jsonl", [])
                jsonl(folder / "ledger.jsonl", [{"trading_date": "2020-10-09", "sequence_no": 1,
                       "phase": "snapshot", "post_state": state}])
            with patch.object(ledger, "_read_result_trades", return_value=[trade]):
                for mutation in ("none", "nav", "trade", "intent"):
                    jsonl(out / "A_deg/nav.jsonl", [{"date": "2020-10-09", "nav": 1.0}])
                    jsonl(out / "A/trades_raw.jsonl", [raw])
                    if mutation == "nav":
                        jsonl(out / "A_deg/nav.jsonl", [{"date": "2020-10-09", "nav": math.nextafter(1.0, 2.0)}])
                    if mutation == "trade":
                        jsonl(out / "A/trades_raw.jsonl", [raw, raw])
                    if mutation == "intent":
                        rows = [{"trading_date": "2020-10-09", "sequence_no": 1, "phase": "submitted",
                                 "post_state": state, "active_orders": {"one": {"instrument_id": "AAA", "side": "buy"}}}]
                        jsonl(out / "A/ledger.jsonl", rows)
                    result = driver.gate._compare(out, arm_a="A", arm_b="A_deg",
                                                  ranking=lambda _: ("AAA",), days=("2020-10-09",))
                    self.assertEqual(result["ok"], mutation == "none", mutation)
                    if mutation == "nav":
                        self.assertFalse(result["nav"]["ok"])
                    if mutation == "trade":
                        self.assertFalse(result["trades"]["ok"])
                    if mutation == "intent":
                        self.assertFalse(result["intents"]["ok"])


class ExecuteWiringTest(InputFixture):
    def test_two_fresh_contexts_and_fixed_common_kwargs(self):
        from datetime import date

        import numpy as np
        import torch
        contexts, requests, strategies = [], [], []
        days = ("2020-10-09", "2021-03-31")
        calendar = tuple(date.fromisoformat(d) for d in
                         ("2020-09-30", *days, "2021-04-01", "2021-04-02", "2021-04-06"))

        def context(*_):
            from backtest_core.contracts.config import ExecutionConfig
            value = SimpleNamespace(calendar=calendar, evaluation_end=calendar[2], states=object(),
                                    actions=SimpleNamespace(fingerprint="same_actions"),
                                    execution_config=ExecutionConfig(), period_id="F1", diagnostics={})
            contexts.append(value)
            return value

        def arm(**kwargs):
            common, spec = kwargs["common"], kwargs["arm"]
            self.assertEqual((common["mode"], common["target_size"], common["sell_buffer"]), ("target", 100, 500))
            self.assertEqual(common["initial_capital"], 1e6)
            self.assertEqual(common["corporate_action_tax_policy"], "pretax")
            for key in ("rank_universe_lookup", "buy_eligible_lookup"):
                self.assertIsNone(common[key])
            for key in ("min_edge", "strong_buy_threshold"):
                self.assertEqual(common[key], 0)
            if spec.factory:
                delegate = driver.gate._DelegateObserver()
                factory = spec.factory(delegate)
                request = SimpleNamespace(adapter=SimpleNamespace(available_dates=(),
                                          predictions_for_date=lambda _: ()),
                                          occupancy=SimpleNamespace(occupied_codes=frozenset()))
                requests.append(request)
                built = factory(request)
                strategies.append(built.strategy)
                with patch.object(built.strategy, "on_update"):
                    delegate.on_update(object())
                policy = factory.policy.as_dict()
                return {"strategy_factory": "batched_degenerate", "config_hash": "deg",
                        "policy": policy, "policy_counters": {"strategy_counters": built.strategy.counters}}
            return {"strategy_factory": None, "config_hash": "default"}

        np.savez(self.preds, dates=np.array(days, dtype="datetime64[D]"), codes=np.array(["AAA", "AAA"]),
                 exp_ret=np.array([1.0, 2.0]), true_ret=np.array([np.nan, 1.0]))
        self.meta["preds_sha256"] = driver.sha(self.preds)
        inputs = self.validate()
        for filename in ("AAA.parquet", "000300.SH.parquet"):
            (self.root / filename).write_bytes(b"tiny execution input")
        out = self.root / "out"
        out.mkdir()
        args = driver.parse_args(self.argv)
        with patch.object(driver, "resource_snapshot", return_value={"satisfied": True}), \
             patch.object(driver, "assert_unchanged"), patch.object(driver, "load_preds", wraps=driver.load_preds), \
             patch("scripts.research.neighborhood_validation.load_index", return_value=(np.array(days, dtype="datetime64[D]"), [1, 1])), \
             patch.object(torch, "load") as model_loader, patch.object(torch.nn.Module, "_call_impl") as model_forward, \
             patch.object(driver, "build_context", side_effect=context), \
             patch.object(driver.gate, "_run_arm", side_effect=arm) as runner, \
             patch.object(driver.gate, "_ranking_closure", return_value=lambda _: ("AAA",)), \
             patch.object(driver.gate, "_compare", return_value={"ok": True}), \
             patch.object(driver, "check_outputs", return_value={"ok": True, "completion": "COMPLETE"}):
            code = {"execution_git_dirty": False}
            result = driver.execute(args, out, inputs, code)
            self.assertEqual(runner.call_count, 2)
            cpu_evidence = driver.read_json(out / "cpu_contract.json")
            self.assertTrue(cpu_evidence["established"])
            self.assertTrue(cpu_evidence["restored"])
            self.assertEqual(cpu_evidence["violations"], [])
            model_loader.assert_not_called()
            model_forward.assert_not_called()
            for counter in ("duplicate_event_count", "stale_snapshot_count"):
                def bad_arm(_counter=counter, **kwargs):
                    payload = arm(**kwargs)
                    if kwargs["arm"].name == "A_deg":
                        payload["policy_counters"]["strategy_counters"][_counter] = 1
                    return payload
                runner.side_effect = bad_arm
                rejected_out = self.root / counter
                rejected_out.mkdir()
                self.assertEqual(driver.execute(args, rejected_out, inputs, code)["verdict"], "FAIL")
            runner.side_effect = RuntimeError("arm failed")
            with patch.object(driver, "REPO_ROOT", self.root), patch.object(driver, "code_identity", return_value=code):
                self.assertEqual(driver.main(self.argv + ["--execute"]), 1)
                verdict = driver.read_json(self.root / "tmp/halfyear_gate1/test/verdict.json")
                self.assertEqual(verdict["verdict"], "ERROR")
                self.assertIn("arm failed", verdict["error"])
        self.assertEqual(result["verdict"], "PASS")
        self.assertIsNot(contexts[0], contexts[1])
        self.assertIsNot(contexts[0].states, contexts[1].states)
        self.assertEqual(len(requests), 3)
        self.assertIs(strategies[0]._occupancy, requests[0].occupancy)


class ResourceTest(unittest.TestCase):
    def test_normal_loaded_core_origin_and_post_check(self):
        identity = driver.code_identity()
        origin = identity["core_loaded_origin"]
        root = Path(origin["distribution_package"])
        self.assertEqual(origin["package_paths"], [str(root)])
        allowed = {driver.path_key((root / name).resolve()) for name in identity["core_installed_sources"]}
        self.assertTrue(set(origin["critical_modules"].values()) <= allowed)
        with temporary_directory() as tmp:
            file = Path(tmp) / "input"
            file.write_bytes(b"same")
            shadow = Path(tmp) / "inert.py"
            shadow.write_text("# never imported")
            inputs = {"hashes": {str(file): driver.sha(file)}, "parquet": {"resolved": str(file), "size": 4}}
            driver.assert_unchanged(inputs, identity)
            with patch.dict(sys.modules, {"backtest_core.engine.account_runner": SimpleNamespace(__file__=str(shadow))}):
                with self.assertRaisesRegex(ValueError, "core_origin_mismatch"):
                    driver.assert_unchanged(inputs, identity)

    def test_actual_package_search_path_cannot_extend_hashed_root(self):
        import backtest_core

        with temporary_directory() as tmp, patch.object(backtest_core, "__path__", [*backtest_core.__path__, tmp]):
            with self.assertRaisesRegex(ValueError, "core_origin_mismatch"):
                driver.code_identity()
    def test_review_distribution_does_not_prove_loaded_core_origin(self):
        import backtest_core

        with temporary_directory() as tmp:
            shadow = Path(tmp) / "__init__.py"
            shadow.write_text("# inert origin fixture; never imported")
            with patch.object(backtest_core, "__file__", str(shadow)):
                with self.assertRaisesRegex(ValueError, "core_origin_mismatch"):
                    driver.code_identity()
    def test_wal_mutation_deletion_and_missing_workset_fail(self):
        with temporary_directory() as tmp:
            root = Path(tmp)
            db, raw, index = root / "db", root / "AAA.parquet", root / "000300.SH.parquet"
            wal = Path(str(db) + "-wal")
            for path in (db, raw, index, wal):
                path.write_bytes(b"original")
            args = SimpleNamespace(status_db=str(db), raw_market_dir=str(root), index_dir=str(root))
            snapshot = driver.execution_input_identity(args, ["AAA"])
            wal.write_bytes(b"mutated!")
            with self.assertRaisesRegex(ValueError, "execution_input_drift"):
                driver.assert_execution_inputs(snapshot)
            wal.unlink()
            with self.assertRaisesRegex(ValueError, "execution_input_drift"):
                driver.assert_execution_inputs(snapshot)
            raw.unlink()
            with self.assertRaisesRegex(ValueError, "execution_input_missing"):
                driver.execution_input_identity(args, ["AAA"])

    def test_readonly_sqlite_consumes_prehashed_locked_database(self):
        import sqlite3
        with temporary_directory() as tmp:
            root = Path(tmp)
            db = root / "tiny.db"
            with sqlite3.connect(db) as connection:
                connection.execute("create table evidence(value text)")
                connection.execute("insert into evidence values ('original')")
            connection.close()
            for name in ("AAA.parquet", "000300.SH.parquet"):
                (root / name).write_bytes(b"tiny input")
            args = SimpleNamespace(status_db=str(db), raw_market_dir=str(root), index_dir=str(root))
            snapshot = driver.execution_input_identity(args, ["AAA"])
            with driver.lock_execution_inputs(snapshot):
                reader = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
                try:
                    self.assertEqual(reader.execute("select value from evidence").fetchone(), ("original",))
                finally:
                    reader.close()
            old_size = db.stat().st_size
            with sqlite3.connect(db) as writer:
                writer.execute("update evidence set value='mutated!'")
            writer.close()
            self.assertEqual(db.stat().st_size, old_size)
            with self.assertRaisesRegex(ValueError, "execution_input_drift"):
                driver.assert_execution_inputs(snapshot)
    def test_content_lock_denies_writers_and_releases_handles(self):
        with temporary_directory() as tmp:
            file = Path(tmp) / "source"
            file.write_bytes(b"original")
            snapshot = {"files": {str(file): driver.execution_file_identity(file, required=True)}}
            with driver.lock_execution_inputs(snapshot):
                self.assertEqual(file.read_bytes(), b"original")
                if os.name == "nt":
                    with self.assertRaises(PermissionError):
                        file.write_bytes(b"mutated!")
                else:
                    import fcntl
                    with file.open("rb") as other, self.assertRaises(BlockingIOError):
                        fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            file.write_bytes(b"mutated!")
            if os.name == "nt":
                writer = file.open("r+b")
            else:
                import fcntl
                writer = file.open("r+b")
                fcntl.flock(writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with writer:
                with self.assertRaisesRegex(ValueError, "execution_input_not_frozen"):
                    with driver.lock_execution_inputs(snapshot):
                        self.fail("writer must prevent lock acquisition")

    def test_review_dirty_execution_rejected_before_resources(self):
        with temporary_directory() as tmp, patch.object(driver, "resource_snapshot", side_effect=AssertionError("resource reached")) as resource:
            dependency = Path(tmp) / "unlisted_execution_dependency.py"
            for content in ("first dirty dependency", "changed again while already dirty"):
                dependency.write_text(content)
                with self.assertRaisesRegex(ValueError, "dirty"):
                    driver.execute(SimpleNamespace(), Path(tmp), {}, {"execution_git_dirty": True})
            resource.assert_not_called()

    def test_new_dirty_unlisted_dependency_invalidates_clean_execution(self):
        with temporary_directory() as tmp:
            source = Path(tmp) / "unchanged_input"
            source.write_bytes(b"same")
            inputs = {"hashes": {str(source): driver.sha(source)},
                      "parquet": {"resolved": str(source), "size": 4}}
            clean = {"execution_git_head": "frozen", "execution_git_dirty": False}
            with patch.object(driver, "code_identity", return_value={**clean, "execution_git_dirty": True}):
                with self.assertRaisesRegex(ValueError, "code drift"):
                    driver.assert_unchanged(inputs, clean)

    def test_review_execution_content_drift(self):
        with temporary_directory() as tmp:
            root = Path(tmp)
            raw, index = root / "raw", root / "index"
            raw.mkdir()
            index.mkdir()
            db = root / "status.db"
            paths = [db, index / "000300.SH.parquet", raw / "AAA.parquet"]
            for path in paths:
                path.write_bytes(b"original")
            args = SimpleNamespace(status_db=str(db), raw_market_dir=str(raw), index_dir=str(index))
            for path in paths:
                snapshot = driver.execution_input_identity(args, ["AAA"])
                path.write_bytes(b"mutated!")
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "execution_input_drift"):
                    driver.assert_execution_inputs(snapshot)
                path.write_bytes(b"original")
            snapshot = driver.execution_input_identity(args, ["AAA"])
            Path(str(db) + "-wal").write_bytes(b"new WAL")
            with self.assertRaisesRegex(ValueError, "execution_input_drift"):
                driver.assert_execution_inputs(snapshot)
    def test_input_and_code_drift_detected(self):
        with temporary_directory() as tmp:
            file = Path(tmp) / "artifact"
            file.write_bytes(b"initial")
            inputs = {"hashes": {str(file): driver.sha(file)},
                      "parquet": {"resolved": str(file), "size": file.stat().st_size}}
            with patch.object(driver, "code_identity", return_value={"head": "a"}):
                driver.assert_unchanged(inputs, {"head": "a"})
                with self.assertRaisesRegex(ValueError, "code drift"):
                    driver.assert_unchanged(inputs, {"head": "b"})
                file.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "input drift"):
                    driver.assert_unchanged(inputs, {"head": "a"})

    def test_compute_app_query_failure_is_unknown(self):
        with driver.CpuReplayGuard(), \
             patch.object(driver.gate, "_sample_free_memory", return_value={"valid": True, "minimum_gb": 8}), \
             patch.object(driver.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="query failed")), \
             patch("psutil.process_iter", return_value=[]):
            snapshot = driver.resource_snapshot()
            self.assertTrue(snapshot["satisfied"])
            self.assertEqual(snapshot["gpu_diagnostic"]["parse_status"], "unknown")
            self.assertEqual(snapshot["gpu_diagnostic"]["returncode"], 1)
            self.assertEqual(snapshot["gpu_diagnostic"]["idle_assessment"], "NOT_ASSESSED")

    def test_new_entrypoint_competes_and_unknown_memory_rejects(self):
        process = SimpleNamespace(pid=123, info={"name": "python.exe"},
                                  cmdline=lambda: ["python", "-m", "scripts.research.halfyear_gate1_run", "--execute"])
        for memory in ({"valid": True, "minimum_gb": 8}, {"valid": False, "minimum_gb": None}):
            with driver.CpuReplayGuard(), patch.object(driver.gate, "_sample_free_memory", return_value=memory), \
                 patch.object(driver.gate, "_self_and_ancestors", return_value=set()), \
                 patch.object(driver.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), \
                 patch("psutil.process_iter", return_value=[process]):
                self.assertFalse(driver.resource_snapshot()["satisfied"])


class CpuContractTest(unittest.TestCase):
    def check_fresh_loader_restoration(self, exceptional):
        code = ("import sys\nfrom scripts.research.halfyear_cpu_contract import CpuReplayGuard\n"
                "assert 'training.checkpoint' not in sys.modules\nassert 'scripts.eval_bins_mapping' not in sys.modules\n"
                "try:\n with CpuReplayGuard() as g:\n"
                "  import scripts.research.walkforward_eval as w\n  import training.checkpoint as c\n"
                "  assert c.load_model_state.__name__=='blocked'\n"
                "  assert w.eval_mod.load_model_state.__name__=='blocked'\n"
                "  assert w.eval_mod.evaluate.__name__=='blocked'\n"
                + ("  raise RuntimeError('expected exit')\n" if exceptional else "") +
                "except RuntimeError as e:\n assert str(e)=='expected exit'\n"
                "print(g.restored,c.load_model_state.__name__,w.eval_mod.load_model_state.__name__,"
                "w.eval_mod.load_model_state is c.load_model_state)\n"
                "assert g.restored\nassert w.eval_mod.load_model_state is c.load_model_state\n"
                "assert w.eval_mod.evaluate.__name__=='evaluate'\n"
                "for fn in (c.load_model_state,w.eval_mod.load_model_state,w.eval_mod.evaluate):\n"
                " assert not any(cell.cell_contents is g for cell in (fn.__closure__ or ()))\n")
        result = subprocess.run([sys.executable, "-c", code], cwd=driver.REPO_ROOT,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"},
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("True load_model_state load_model_state True", result.stdout)

    def test_fresh_loader_alias_restoration_normal_exit(self):
        self.check_fresh_loader_restoration(False)

    def test_fresh_loader_alias_restoration_exceptional_exit(self):
        self.check_fresh_loader_restoration(True)

    def test_restored_flag_requires_verified_attribute_restoration(self):
        import torch
        guard = self.guard()
        original_init = torch.cuda.init
        close = guard._stack.close
        def incomplete_close():
            close()
            torch.cuda.init = lambda: None
        try:
            with patch.object(guard._stack, "close", side_effect=incomplete_close), \
                 self.assertRaisesRegex(ValueError, "guard_restore_failed:init"):
                with guard:
                    pass
            self.assertFalse(guard.restored)
        finally:
            torch.cuda.init = original_init

    def guard(self):
        from scripts.research.halfyear_cpu_contract import CpuReplayGuard
        return CpuReplayGuard()

    def test_cpu_context_hides_cuda_allows_probe_and_restores(self):
        import torch
        old_env = os.environ.get("CUDA_VISIBLE_DEVICES")
        old_init, old_forward = torch.cuda._lazy_init, torch.nn.Linear.forward
        with self.guard() as guard:
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")
            self.assertFalse(torch.cuda.is_available())
            self.assertEqual(torch.ones(1).device.type, "cpu")
            self.assertEqual(guard.report()["execution_backend"], "cpu")
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), old_env)
        self.assertIs(torch.cuda._lazy_init, old_init)
        self.assertIs(torch.nn.Linear.forward, old_forward)

    def test_caught_cuda_attempt_stays_fatal(self):
        import torch
        with self.assertRaisesRegex(ValueError, "cpu_contract_violation"):
            with self.guard() as guard:
                try:
                    torch.cuda.init()
                except ValueError:
                    pass
                self.assertTrue(guard.report()["violations"])

    def test_caught_model_forward_and_loader_stay_fatal(self):
        import torch
        model = torch.nn.Linear(1, 1)
        for invoke in (lambda: model.forward(torch.ones(1)), lambda: torch.load("never_open_this.pth")):
            with self.subTest(invoke=invoke), self.assertRaisesRegex(ValueError, "cpu_contract_violation"):
                with self.guard():
                    try:
                        invoke()
                    except ValueError:
                        pass

    def test_supported_cuda_paths_are_blocked_without_native_initialization(self):
        import torch
        tensor, model = torch.ones(1), torch.nn.Linear(1, 1)
        calls = (lambda: torch.cuda._lazy_init(), lambda: tensor.cuda(), lambda: tensor.to("cuda"),
                 lambda: model.cuda(), lambda: model.to(torch.device("cuda:0")),
                 lambda: torch.empty(1, device="cuda"), lambda: torch.tensor([1], device="cuda"),
                 lambda: torch.zeros_like(tensor, device="cuda"))
        for invoke in calls:
            with self.subTest(invoke=invoke), patch.object(torch._C, "_cuda_init") as native:
                with self.assertRaisesRegex(ValueError, "cpu_contract_violation"):
                    with self.guard() as guard:
                        try:
                            invoke()
                        except ValueError:
                            pass
                        self.assertTrue(guard.report()["violations"])
                native.assert_not_called()
        self.assertFalse(torch.cuda.is_initialized())

    def test_existing_cuda_initialization_rejected_and_state_restored(self):
        import torch
        original = torch.cuda._lazy_init
        old_env = os.environ.get("CUDA_VISIBLE_DEVICES")
        guard = self.guard()
        with patch.object(torch.cuda, "is_initialized", return_value=True), \
             self.assertRaisesRegex(ValueError, "already initialized"):
            with guard:
                self.fail("initialized CUDA cannot enter CPU replay")
        self.assertFalse(guard.established)
        self.assertTrue(guard.restored)
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), old_env)
        self.assertIs(torch.cuda._lazy_init, original)

    def test_new_model_class_and_late_loader_import_are_guarded_and_restored(self):
        from types import ModuleType
        from unittest.mock import Mock

        import torch
        fake: Any = ModuleType("scripts.eval_bins_mapping")
        original = Mock(name="evaluate_original")
        fake.evaluate = original
        model_class = None
        with self.assertRaisesRegex(ValueError, "cpu_contract_violation"):
            with self.guard():
                class Model(torch.nn.Module):
                    def forward(self, value):
                        return value
                model_class = Model
                with patch.dict(sys.modules, {"scripts.eval_bins_mapping": fake}):
                    loaded = __import__("scripts.eval_bins_mapping", fromlist=["evaluate"])
                    try:
                        loaded.evaluate()
                    except ValueError:
                        pass
        original.assert_not_called()
        self.assertIs(fake.evaluate, original)
        assert model_class is not None
        self.assertEqual(model_class().forward("restored"), "restored")

    def test_cpu_resources_accept_gpu_records_without_idle_claim(self):
        lines = "\n".join(f"{n}, explorer.exe" for n in range(15)) + "\n2144, [Insufficient Permissions]\n19336, [Insufficient Permissions]\n"
        with self.guard() as guard, patch.object(driver.gate, "_sample_free_memory", return_value={"valid": True, "minimum_gb": 8}), \
             patch.object(driver.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=lines, stderr="raw warning")), \
             patch("psutil.process_iter", return_value=[]):
            result = driver.resource_snapshot()
            self.assertTrue(result["satisfied"])
            diagnostic = result["gpu_diagnostic"]
            self.assertEqual(diagnostic["raw_stdout"], lines)
            self.assertEqual(diagnostic["raw_stderr"], "raw warning")
            self.assertEqual(len(diagnostic["records"]), 17)
            self.assertEqual(sum(r["name_permission_restricted"] for r in diagnostic["records"]), 2)
            self.assertEqual(diagnostic["idle_assessment"], "NOT_ASSESSED")
            self.assertEqual(guard.report()["gpu_diagnostic"], diagnostic)

    def test_gpu_diagnostic_unknown_does_not_replace_cpu_guard(self):
        timeout = subprocess.TimeoutExpired("nvidia-smi", 20, output=b"\xffpartial", stderr=b"timeout warning")
        for reply in (SimpleNamespace(returncode=0, stdout="unparseable", stderr=""), OSError("no query executable"), timeout):
            with self.guard(), patch.object(driver.gate, "_sample_free_memory", return_value={"valid": True, "minimum_gb": 8}), \
                 patch.object(driver.subprocess, "run", side_effect=reply if isinstance(reply, Exception) else None,
                              return_value=reply), patch("psutil.process_iter", return_value=[]):
                result = driver.resource_snapshot()
                self.assertTrue(result["satisfied"])
                self.assertEqual(result["gpu_diagnostic"]["parse_status"], "unknown")
                if reply is timeout:
                    self.assertEqual(result["gpu_diagnostic"]["raw_stdout_bytes_hex"], b"\xffpartial".hex())
                    self.assertEqual(result["gpu_diagnostic"]["error"]["type"], "TimeoutExpired")
        with self.assertRaisesRegex(ValueError, "guard is not active"):
            driver.resource_snapshot()

    def test_memory_and_process_unknown_remain_blocking(self):
        from unittest.mock import Mock

        import psutil
        memories = ({}, {"valid": False, "minimum_gb": None}, {"valid": True, "minimum_gb": float("nan")},
                    {"valid": True, "minimum_gb": float("inf")}, {"valid": True, "minimum_gb": 3.99})
        for memory in memories:
            with self.subTest(memory=memory), self.guard(), \
                 patch.object(driver.gate, "_sample_free_memory", return_value=memory), \
                 patch.object(driver, "gpu_diagnostic", return_value={"parse_status": "unknown"}), \
                 patch("psutil.process_iter", return_value=[]):
                self.assertFalse(driver.resource_snapshot()["satisfied"])
        for command in ([], psutil.AccessDenied(123)):
            process = SimpleNamespace(pid=123, info={"name": "python.exe"},
                                      cmdline=Mock(side_effect=command if isinstance(command, Exception) else None,
                                                   return_value=command))
            with self.guard(), patch.object(driver.gate, "_sample_free_memory", return_value={"valid": True, "minimum_gb": 8}), \
                 patch.object(driver.gate, "_self_and_ancestors", return_value=set()), \
                 patch.object(driver, "gpu_diagnostic", return_value={"parse_status": "unknown"}), \
                 patch("psutil.process_iter", return_value=[process]), self.assertRaisesRegex(ValueError, "unknown"):
                driver.resource_snapshot()

    def test_guard_precedes_config_import_in_fresh_child(self):
        code = ("import sys\nfrom scripts.research import halfyear_gate1_run as d\n"
                "assert 'config.defaults' not in sys.modules\nwith d.CpuReplayGuard() as g:\n"
                " import config.defaults as c\n assert c._BASE_CONFIG['DEVICE']=='cpu'\n"
                " import scripts.research.walkforward_eval as w\n assert w.eval_mod.evaluate.__name__=='blocked'\n"
                " assert g.probes>0\nprint('CPU_BEFORE_CONFIG')")
        result = subprocess.run([sys.executable, "-c", code], cwd=driver.REPO_ROOT,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"},
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CPU_BEFORE_CONFIG", result.stdout)

    def test_default_cuda_device_and_guard_tampering_are_sticky(self):
        import torch
        for attempt in (lambda: torch.set_default_device("cuda"),
                        lambda: torch.set_default_tensor_type("torch.cuda.FloatTensor")):
            with self.assertRaisesRegex(ValueError, "cpu_contract_violation"):
                with self.guard():
                    try:
                        attempt()
                    except ValueError:
                        pass
        with self.assertRaisesRegex(ValueError, "guard_patch_changed"):
            with self.guard():
                torch.cuda._lazy_init = lambda: None
        with patch.object(torch.cuda, "_lazy_init", None), self.assertRaisesRegex(ValueError, "unsupported guard API"):
            with self.guard():
                self.fail("unavailable guard API cannot enter replay")


class LauncherTest(unittest.TestCase):
    def test_python_launcher_children_exit_zero_and_nonzero(self):
        import sys

        from scripts.research import halfyear_gate1_launch as launcher
        for code in (0, 7):
            with temporary_directory() as tmp:
                out = Path(tmp)
                child_code = f'import os,sys; print(123); print(os.environ.get("CUDA_VISIBLE_DEVICES")); sys.exit({code})'
                old = os.environ.get("CUDA_VISIBLE_DEVICES")
                os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
                try:
                    result = launcher.invoke_halfyear_child(
                        sys.executable, ["-c", child_code], out, driver.REPO_ROOT)
                    self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "0,1")
                finally:
                    if old is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = old
                self.assertEqual(result, code)
                record = driver.read_json(out / "launcher.json")
                self.assertEqual(record["child_exit_code"], code)
                self.assertGreater(record["pid"], 0)
                self.assertEqual(record["status"], "EXITED")
                self.assertIn("123", (out / "stdout.log").read_text())
                self.assertIn("-1", (out / "stdout.log").read_text())
                self.assertEqual(record["environment"]["CUDA_VISIBLE_DEVICES"], "-1")

    def test_python_launcher_absent_exit_code_is_incomplete(self):
        from scripts.research import halfyear_gate1_launch as launcher
        with temporary_directory() as tmp:
            with patch.object(launcher.subprocess, "Popen",
                              return_value=SimpleNamespace(pid=123, wait=lambda: None)):
                result = launcher.invoke_halfyear_child("fake", ["-c", "pass"], Path(tmp), driver.REPO_ROOT)
            self.assertEqual(result, 1)
            record = driver.read_json(Path(tmp) / "launcher.json")
            self.assertIsNone(record["child_exit_code"])
            self.assertEqual(record["status"], "INCOMPLETE")

    def test_python_launcher_cli_claims_generation_and_builds_argv(self):
        import sys

        from scripts.research import halfyear_gate1_launch as launcher
        with temporary_directory() as tmp:
            root = Path(tmp)
            captured = {}
            class FakeProcess:
                pid = 123

                def wait(self):
                    return 0

            def fake_popen(args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs
                return FakeProcess()

            argv = ["--preds", "preds.npz", "--source-repo", "source", "--generation", "gen1",
                    "--python-exe", sys.executable, "--study-plan", "plan.json", "--replay-a", "--execute"]
            with patch.object(launcher, "REPO_ROOT", root), \
                 patch.object(launcher.subprocess, "Popen", side_effect=fake_popen):
                self.assertEqual(launcher.launch_main(argv), 0)
                with self.assertRaises(FileExistsError):
                    launcher.launch_main(argv)
            output = root / "tmp/halfyear_gate1_launch/gen1"
            self.assertTrue((root / "tmp/halfyear_gate1_launch/gen1.claim").is_file())
            self.assertEqual(captured["args"][0], sys.executable)
            self.assertEqual(captured["args"][1:4], ["-m", "scripts.research.halfyear_gate1_run", "--preds"])
            self.assertIn("--study-plan", captured["args"])
            self.assertIn("--replay-a", captured["args"])
            self.assertIn("--execute", captured["args"])
            self.assertEqual(captured["kwargs"]["cwd"], str(root.resolve()))
            record = driver.read_json(output / "launcher.json")
            self.assertEqual(record["status"], "EXITED")

    @unittest.skipUnless(os.name == "nt" and shutil.which("pwsh"),
                         "PowerShell 7 (pwsh) on Windows")
    def test_actual_fake_children_exit_zero_and_nonzero(self):
        import sys
        launcher = driver.REPO_ROOT / "scripts/research/halfyear_gate1_launch.ps1"
        # Dot-source exposes only the generic child helper, never the driver's execute entry.
        for code in (0, 7):
            with temporary_directory() as tmp:
                out = Path(tmp)
                child_code = f'import os,sys; print(123); print(os.environ.get("CUDA_VISIBLE_DEVICES")); sys.exit({code})'
                command = (f". '{launcher}'; $env:CUDA_VISIBLE_DEVICES='0,1'; $r = Invoke-HalfyearChild -Exe '{sys.executable}' "
                           f"-Argv @('-c', '{child_code}') -OutputDirectory '{out}' -Tree '{driver.REPO_ROOT}'; "
                           "if ($env:CUDA_VISIBLE_DEVICES -ne '0,1') { exit 99 }; exit $r")
                result = subprocess.run(["pwsh", "-NoProfile", "-Command", command],
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, code, result.stderr)
                record = driver.read_json(out / "launcher.json")
                self.assertEqual(record["child_exit_code"], code)
                self.assertGreater(record["pid"], 0)
                self.assertEqual(record["status"], "EXITED")
                self.assertIn("123", (out / "stdout.log").read_text())
                self.assertIn("-1", (out / "stdout.log").read_text())
                self.assertEqual(record["environment"]["CUDA_VISIBLE_DEVICES"], "-1")

    @unittest.skipUnless(os.name == "nt" and shutil.which("pwsh"),
                         "PowerShell 7 (pwsh) on Windows")
    def test_absent_exit_code_is_incomplete(self):
        launcher = driver.REPO_ROOT / "scripts/research/halfyear_gate1_launch.ps1"
        with temporary_directory() as tmp:
            command = (f". '{launcher}'; function Start-Process {{ $c = [pscustomobject]@{{Id=123; ExitCode=$null}}; "
                       "$c | Add-Member ScriptMethod WaitForExit {}; $c | Add-Member ScriptMethod Refresh {}; $c }; "
                       f"$r = Invoke-HalfyearChild -Exe 'fake' -Argv @('-c','pass') "
                       f"-OutputDirectory '{tmp}' -Tree '{driver.REPO_ROOT}'; exit $r")
            result = subprocess.run(["pwsh", "-NoProfile", "-Command", command], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stderr)
            record = driver.read_json(Path(tmp) / "launcher.json")
            self.assertIsNone(record["child_exit_code"])
            self.assertEqual(record["status"], "INCOMPLETE")
