"""Synthetic contract and statutory runner wiring checks for real E1."""
import json
import unittest
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import patch

from scripts.research.portfolio_real_e1 import (
    E1RunSpec,
    StatutoryAccountRunner,
    TaxAccountInputs,
    TaxEpisodeReceipt,
    f3_interval,
    load_common_encoder,
    load_run_spec,
    preflight_all_episodes,
    require_authorization_spec_binding,
    resolve_f3_execution_calendar,
    run_spec_authorization_digest,
    tax_episode_receipt,
    write_run_receipt,
)


class E1RunnerContractTests(unittest.TestCase):
    def test_freshness_allows_shared_immutable_baseline_but_not_policy_reuse(self):
        state = NS(as_of=date(2020, 9, 30), ledger=NS(as_of_date=date(2020, 9, 30),
            openings=(NS(account_id="acct"),), fills=(), dividends=(), receipts=(), closes=(),
            allocations=(), obligations=()),
            groups=(), cash_records=(), pending_cash_operations=(), fact_inputs=(), pending_facts=())

        def episode():
            policy = NS(_state=state, _observer_active=False, _pending_close=None, _receivables={})
            policy.tax_state = state
            return NS(tax=NS(policy=policy,
                binding_scope=NS(account_id="acct", window_start=date(2020, 10, 1))))

        first, second = episode(), episode()
        preflight_all_episodes((first, second))
        with self.assertRaises(ValueError):
            preflight_all_episodes((first, NS(tax=NS(policy=first.tax.policy,
                binding_scope=second.tax.binding_scope))))

    def test_f3_split_calendar_is_explicit_and_ordered(self):
        self.assertEqual(f3_interval("train"), (date(2020, 10, 1), date(2021, 3, 31)))
        self.assertEqual(f3_interval("validation"), (date(2021, 4, 1), date(2021, 9, 30)))
        self.assertEqual(f3_interval("test"), (date(2021, 10, 1), date(2022, 3, 31)))
        with self.assertRaises(ValueError):
            f3_interval("latest")

    def test_logical_f3_period_maps_to_actual_days_with_t1_anchor(self):
        logical_start, logical_end = date(2021, 1, 2), date(2021, 1, 10)
        trading_days = (date(2021, 1, 1), date(2021, 1, 4), date(2021, 1, 5),
                        date(2021, 1, 6), date(2021, 1, 8), date(2021, 1, 11))
        execution, (actual_start, actual_end), decisions = resolve_f3_execution_calendar(
            trading_days, logical_start, logical_end)
        self.assertEqual(execution, trading_days[:5])
        self.assertEqual((actual_start, actual_end), (date(2021, 1, 4), date(2021, 1, 8)))
        self.assertEqual(decisions, (date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6)))
        self.assertEqual(execution[0], date(2021, 1, 1))
        self.assertLess(execution[0], actual_start)

    def test_all_trading_day_f3_calendar_keeps_existing_schedule(self):
        days = (date(2021, 1, 1), date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6))
        execution, (actual_start, actual_end), decisions = resolve_f3_execution_calendar(
            days, date(2021, 1, 4), date(2021, 1, 6))
        self.assertEqual(execution, days)
        self.assertEqual((actual_start, actual_end), (date(2021, 1, 4), date(2021, 1, 6)))
        self.assertEqual(decisions, days[1:-1])

    def test_logical_f3_calendar_without_in_window_trading_day_fails(self):
        with self.assertRaisesRegex(ValueError, "no trading date"):
            resolve_f3_execution_calendar((date(2021, 1, 1), date(2021, 1, 11)),
                                          date(2021, 1, 2), date(2021, 1, 10))

    def test_spec_validation_does_not_probe_input_paths(self):
        spec = E1RunSpec("Z:/not-read/train.parquet", "Z:/not-read/common.pth", "D:/out/e1",
                         "common-sha256-identity", max_decisions=128)
        self.assertEqual(spec.max_decisions, 128)
        with self.assertRaises(ValueError):
            E1RunSpec("latest.parquet", "common.pth", "out", "identity")
        with self.assertRaises(ValueError):
            E1RunSpec("data.parquet", "common.pth", "out", "identity", training_batches_per_arm=2)

    def test_json_spec_loader_reads_only_contract(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_text('{"source_path":"unread.parquet","common_checkpoint":"unread.pth",'
                            '"output_dir":"out","common_init_identity":"init"}', encoding="utf-8")
            self.assertEqual(load_run_spec(path).common_init_identity, "init")

    def test_run_spec_digest_excludes_both_authorization_hashes(self):
        import hashlib
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            value = {"runtime": {"authorization": {"path": "go.json", "sha256": None,
                "authorization_id": "go", "run_spec_sha256": None}}, "source_path": "explicit.parquet"}
            path.write_text(json.dumps(value), encoding="utf-8")
            digest = run_spec_authorization_digest(path)
            grant = {"run_spec_sha256": digest}
            grant_bytes = json.dumps(grant).encode()
            value["runtime"]["authorization"]["sha256"] = hashlib.sha256(grant_bytes).hexdigest()
            value["runtime"]["authorization"]["run_spec_sha256"] = digest
            path.write_text(json.dumps(value), encoding="utf-8")
            self.assertEqual(run_spec_authorization_digest(path), digest)
            value["source_path"] = "different.parquet"
            path.write_text(json.dumps(value), encoding="utf-8")
            changed_digest = run_spec_authorization_digest(path)
            self.assertNotEqual(changed_digest, digest)
            value["runtime"]["authorization"]["run_spec_sha256"] = changed_digest
            path.write_text(json.dumps(value), encoding="utf-8")
            self.assertEqual(run_spec_authorization_digest(path), changed_digest)
            grant = json.loads(grant_bytes)
            with self.assertRaisesRegex(ValueError, "does not bind"):
                require_authorization_spec_binding(grant, changed_digest, changed_digest)

    def test_authorization_grant_digest_must_be_present_and_match(self):
        digest = "a" * 64
        for grant in ({}, {"run_spec_sha256": "b" * 64}):
            with self.subTest(grant=grant), self.assertRaisesRegex(ValueError, "does not bind"):
                require_authorization_spec_binding(grant, digest, digest)
        require_authorization_spec_binding({"run_spec_sha256": digest}, digest, digest)

    def test_malformed_authorization_contract_is_rejected_during_digest_preflight(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_text(json.dumps({"runtime": {"authorization": {
                "path": "missing-go.json", "authorization_id": "go"}}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "authorization fields"):
                run_spec_authorization_digest(path)

    def test_execute_rejects_malformed_authorization_before_external_asset_reads(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_text(json.dumps({"source_path": "source.parquet", "common_checkpoint": "model.pth",
                "output_dir": "out", "common_init_identity": "init", "runtime": {
                    "authorization": {"path": "missing-go.json", "authorization_id": "go"},
                    "source": {}, "market": {}, "tax": {}, "accounts": []}}), encoding="utf-8")
            spec = E1RunSpec("source.parquet", "model.pth", "out", "init")
            with patch.object(Path, "read_bytes", side_effect=AssertionError("external asset read")):
                with self.assertRaisesRegex(ValueError, "authorization fields"):
                    from scripts.research.portfolio_real_e1 import execute_run_spec
                    execute_run_spec(spec, spec_path=path)

    def test_execute_rejects_spec_object_that_differs_from_authorized_file(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_text(json.dumps({"source_path": "authorized.parquet",
                "common_checkpoint": "checkpoint.pth", "output_dir": "out",
                "common_init_identity": "init"}), encoding="utf-8")
            spec = E1RunSpec("different.parquet", "checkpoint.pth", "out", "init")
            with self.assertRaisesRegex(ValueError, "differs from the validated run-spec file"):
                from scripts.research.portfolio_real_e1 import execute_run_spec
                execute_run_spec(spec, spec_path=path)

    def test_execute_uses_file_typed_nested_runtime_values_before_market_io(self):
        import hashlib
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        import scripts.research.portfolio_real_e1 as runner

        class StopAfterMarketBinding(Exception):
            pass

        codes = ["000001.SZ"]
        accounts = []
        for index in range(4):
            account_id = f"account-{index}"
            accounts.append({"account_id": account_id, "provenance_id": account_id, "facts_path": "facts.json",
                "openings": [{"code": codes[0], "opening_id": account_id, "lots": [],
                    "quantity_complete": True, "tax_history_clean": True, "source_id": "zero-start"}],
                "coverage": {"source_id": account_id, "ca_events_complete": False,
                    "quantity_facts_complete": True}, "settlement_source": "settlement",
                "observer_clock_source": "clock"})
        runtime = {"authorization": {"path": "go.json", "sha256": "a" * 64,
                "authorization_id": "go", "run_spec_sha256": "b" * 64},
            "source": {"exclude_codes": [], "excluded_codes_path": None, "inventory_limits": {},
                "projection_limits": {}, "inventory_refs": {name: name for name in ("train", "validation", "test")},
                "metadata_io_limit": 1},
            "market": {"benchmark_path": "benchmark.parquet", "benchmark_sha256": "c" * 64,
                "db_path": "db", "raw_path": "raw", "st_policy": "roster", "quantity_rules": {},
                "commission": {}, "input_identity": {"codes": codes, "source_revision": 0}},
            "tax": {"snapshot_root": "ca", "manifest_path": "manifest.json", "manifest_sha256": "d" * 64,
                "calendar_binding": {}, "next_execution_days": []}, "accounts": accounts}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            value = {"source_path": "source.parquet", "common_checkpoint": "model.pth",
                "output_dir": str(root / "out"), "common_init_identity": "init",
                "common_init_receipt": "receipt.json", "config_path": "config.json",
                "checkpoint_sha256": "1" * 64, "config_sha256": "2" * 64,
                "model_config": {}, "runtime": runtime}
            value["runtime"]["authorization"]["path"] = str(root / "go.json")
            digest = runner._run_spec_authorization_digest_value(value)
            grant_bytes = json.dumps({"decision": "GO", "authorization_id": "go",
                "common_init_identity": "init", "checkpoint_sha256": "1" * 64,
                "config_sha256": "2" * 64, "run_spec_sha256": digest}).encode()
            value["runtime"]["authorization"].update({"sha256": hashlib.sha256(grant_bytes).hexdigest(),
                "run_spec_sha256": digest})
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(value), encoding="utf-8")
            caller_value = json.loads(json.dumps(value))
            caller_value["runtime"]["market"]["input_identity"]["source_revision"] = False
            caller_spec = runner._run_spec_from_value(caller_value)
            self.assertEqual(caller_spec, runner.load_run_spec(spec_path))
            bound_revisions = []
            spec_reads = []
            real_read_text = Path.read_text

            def count_spec_read(path, *args, **kwargs):
                if path == spec_path:
                    spec_reads.append(path)
                return real_read_text(path, *args, **kwargs)

            def capture_bound_runtime(bound_runtime, _split):
                revision = bound_runtime["market"]["input_identity"]["source_revision"]
                bound_revisions.append((revision, type(revision)))
                raise StopAfterMarketBinding

            real_import = __import__

            def imports_without_external_modules(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "backtest.cnn_adapter.portfolio_collector":
                    return SimpleNamespace(CollectorSpec=object)
                if name == "data.source_inventory":
                    return SimpleNamespace(InventoryLimits=object, LabelFreeInventoryConfig=object)
                return real_import(name, globals, locals, fromlist, level)

            def read_only_grant(path):
                if Path(path) == root / "go.json":
                    return grant_bytes
                raise AssertionError(f"unexpected external read: {path}")

            with patch("builtins.__import__", side_effect=imports_without_external_modules), \
                    patch.object(Path, "read_bytes", new=read_only_grant), \
                    patch.object(Path, "read_text", new=count_spec_read), \
                    patch.object(Path, "is_dir", return_value=True), \
                    patch.object(runner, "assemble_bound_market", side_effect=capture_bound_runtime):
                with self.assertRaises(StopAfterMarketBinding):
                    runner.execute_run_spec(caller_spec, spec_path=spec_path)
            self.assertEqual(bound_revisions, [(0, int)])
            self.assertEqual(spec_reads, [spec_path])

    def test_common_encoder_loader_requires_receipt_and_exact_asset_hashes(self):
        import hashlib
        from tempfile import TemporaryDirectory

        import torch

        from models.cnn_transformer.config import ModelConfig
        from models.cnn_transformer.model import CNNTransformer

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = {"featurenum": 80, "seq_len": 60, "num_classes": 52, "cnn_out_channels": 4,
                      "cnn_kernel_sizes": [1], "d_model": 4, "nhead": 1, "num_encoder_layers": 1,
                      "dropout_rate": .1, "gate_head": False}
            config_path, checkpoint_path = root / "config.json", root / "best_model.pth"
            config_path.write_text(json.dumps({"CNNTransformerConfig": values}), encoding="utf-8")
            torch.manual_seed(42)
            torch.save({"model": CNNTransformer(ModelConfig(**values)).state_dict(), "optimizer": None,
                        "scheduler": None, "epoch": 1, "config": {"CNNTransformerConfig": values}}, checkpoint_path)
            config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
            checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            receipt_path = root / "MAIN_RESULT.json"
            receipt_path.write_text(json.dumps({"status": "completed", "common_init_identity": "init",
                "checkpoint_sha256": checkpoint_sha, "config_sha256": config_sha}), encoding="utf-8")
            spec = E1RunSpec("source.parquet", str(checkpoint_path), str(root), "init",
                common_init_receipt=str(receipt_path), config_path=str(config_path),
                checkpoint_sha256=checkpoint_sha, config_sha256=config_sha, model_config=values)
            encoder, loaded_config = load_common_encoder(spec)
            self.assertEqual(loaded_config["CNNTransformerConfig"], values)
            self.assertFalse(encoder.training)
            self.assertTrue(any(parameter.requires_grad for parameter in encoder.parameters()))

    def test_injected_runner_calls_one_statutory_account_with_bound_market(self):
        days = (date(2021, 1, 4), date(2021, 1, 5))
        market = NS(calendar=days)
        strategy, callback, observer = object(), object(), object()
        tax = TaxAccountInputs(NS(), NS(), (), NS(), NS(), lambda _update: datetime.now(UTC),
            "synthetic-clock", NS(), NS(), NS(), engine_kwargs=(("signal_timezone", UTC),))
        runner = StatutoryAccountRunner(tax)
        result = NS(provenance={"formal_actual": "false"})
        with patch("backtest.cnn_adapter.tax_ca_runner.run_statutory_ca_backtest", return_value=result) as execute:
            returned = runner(bound_market=market, strategy=strategy, predecision_callback=callback,
                              observer=observer, initial_cash=1000.)
        self.assertIs(returned, result)
        self.assertEqual(execute.call_count, 1)
        kwargs = execute.call_args.kwargs
        self.assertIs(kwargs["market_binding"], market)
        self.assertIs(kwargs["strategy"], strategy)
        self.assertIs(kwargs["predecision_callback"], callback)
        self.assertEqual(kwargs["observers"], (observer,))
        self.assertEqual(kwargs["dates"], days)
        self.assertEqual(kwargs["signal_time_of_day"].isoformat(), "15:00:00")

    def test_receipt_keeps_e_date_tax_obligations_and_nonformal_scope(self):
        tax_state = NS(required_reserve_cents=125, shortfall_cents=0,
            ledger=NS(obligations=(NS(obligation_id="resolved", status="DETAIL"),
                                  NS(obligation_id="due", status="UNRESOLVED"))),
            groups=(NS(group_id="g1", status="PAID", unrounded_tax="1.25",
                       payable_cents=125, upper_cents=125),))
        tax = cast(TaxAccountInputs, NS(policy=NS(tax_state=tax_state),
            binding_scope=NS(window_start=date(2021, 3, 31), window_end=date(2021, 3, 31)),
            logical_start=date(2021, 3, 27), logical_end=date(2021, 3, 31)))
        result = NS(provenance={"formal_actual": "false", "occupancy_peak": "4",
                                "tax_cash_status": "FUNDED", "tax_cash_issues": "none"},
                    run_id="synthetic-bound-run", account_snapshots=(NS(date=date(2021, 3, 31),
                    nav=1001.25, cash=900.),))
        receipt = tax_episode_receipt(tax, result)
        self.assertEqual((receipt.main_end, receipt.nav, receipt.cash), ("2021-03-31", 1001.25, 900.))
        self.assertEqual((receipt.logical_start, receipt.logical_end), ("2021-03-27", "2021-03-31"))
        self.assertEqual((receipt.execution_start, receipt.execution_end), ("2021-03-31", "2021-03-31"))
        self.assertEqual(receipt.pending_obligations, ("due",))
        self.assertEqual(receipt.tax_groups[0][:2], ("g1", "PAID"))
        self.assertFalse(receipt.formal_actual)

    def test_collector_injection_preserves_single_native_run_and_zero_updates(self):
        from tempfile import TemporaryDirectory

        import torch

        from backtest.cnn_adapter.portfolio_collector import (
            collect_bound_episode,
            evaluate_bound_episode,
            register_bound_episodes,
        )
        from backtest.cnn_adapter.portfolio_market_binding import run_bound_market_account
        from models.cnn_transformer.config import ModelConfig
        from models.cnn_transformer.model import CNNTransformer
        from models.portfolio_policy import EncoderPolicy, PortfolioActor
        from tests.unit.backtest.test_portfolio_collector import public_fixture
        from training.portfolio_streaming import StreamingUpdater
        from training.portfolio_updater import ValueCritic

        with TemporaryDirectory() as directory:
            torch.manual_seed(42)
            policy = EncoderPolicy(CNNTransformer(ModelConfig(featurenum=80, seq_len=60,
                cnn_out_channels=4, cnn_kernel_sizes=[1], d_model=4, nhead=1,
                num_encoder_layers=1, dropout_rate=.1)), PortfolioActor(4, 7, 2), arm="A")
            critic = ValueCritic(4, 2)
            owner = StreamingUpdater(policy, critic, init_identity="synthetic-common-init",
                seed=42, chunk_windows=1, max_decisions=4, read_only=True)
            plans = public_fixture(Path(directory), tuple(f"inject{i}" for i in range(4)))
            batch = owner.begin_batch("synthetic-injection", role="training")
            register_bound_episodes(batch, plans)
            calls = []

            def injected(**kwargs):
                calls.append(kwargs["bound_market"])
                market = kwargs.pop("bound_market")
                return run_bound_market_account(market, **kwargs)

            spec, rows, market = plans[0]
            result = collect_bound_episode(policy, rows, market, sampling_batch=batch,
                collector_spec=spec, account_runner=injected)
            self.assertEqual(calls, [market])
            self.assertEqual(len(result.decisions), len(spec.dates))
            fixed = evaluate_bound_episode(policy, rows, market, initial_nav=spec.initial_nav,
                chunk_windows=1, account_runner=injected)
            self.assertEqual(calls, [market, market])
            self.assertEqual(len(fixed.decisions), len(spec.dates))
            source = NS(inventory=NS(digest="a" * 64, source_identity_json='{"sha256":"c"}'),
                        projection_digest="b" * 64, rows=rows)
            run_spec = E1RunSpec("synthetic.parquet", "synthetic.pth", directory, "synthetic-common-init")
            tax_receipt = TaxEpisodeReceipt(market.run_id, spec.terminal_date, spec.initial_nav,
                spec.initial_nav, 0, "FUNDED", "none", 0, 0, (), ())
            receipt_path = Path(directory) / "sampled.json"
            write_run_receipt(receipt_path, run_spec, split="train", arm="A", source=source,
                episodes=((result, tax_receipt),))
            saved = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["episodes"][0]["kind"], "sampled_training")
            self.assertEqual(len(saved["episodes"][0]["decisions"]), len(spec.dates))
            self.assertEqual(owner._updates, 0)
            self.assertEqual(batch.phase, "collecting")


if __name__ == "__main__":
    unittest.main()
