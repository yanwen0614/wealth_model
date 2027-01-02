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
    def test_training_arm_observes_update_boundary_and_preserves_failures(self):
        from contextlib import ExitStack

        import scripts.research.portfolio_real_e1 as runner

        spec = E1RunSpec('unread.parquet', 'unread.pth', 'unread-out', 'same-init')
        episodes = tuple(NS(tax=slot, rows=slot, market=None, collector_spec=None) for slot in range(4))
        batch, update_receipt = object(), object()
        entered = ('update_entered', 'A', 'batch')
        returned = ('update_returned', 'A', 'batch')
        failure = RuntimeError('original failure')

        def check(failing_at):
            with ExitStack() as stack:
                calls = []

                def observe(*event):
                    calls.append(event)
                    if failing_at == event[0]:
                        raise failure

                def update(sampling_batch):
                    self.assertIs(sampling_batch, batch)
                    calls.append('update')
                    if failing_at == 'update':
                        raise failure
                    return update_receipt

                def collect(_policy, rows, _market, **kwargs):
                    self.assertIs(kwargs['sampling_batch'], batch)
                    self.assertFalse(kwargs['retain_decision_inputs'])
                    if failing_at == 'collect':
                        raise failure
                    return rows

                updater = NS(init_identity='same-init', policy=NS(arm='A'), _updates=0,
                             begin_batch=lambda *_args, **_kwargs: batch, update=update)
                for name in ('preflight_all_episodes', 'register_training_episodes'):
                    stack.enter_context(patch.object(runner, name))
                stack.enter_context(patch.object(runner, 'statutory_account_runner', return_value=NS(result=None)))
                stack.enter_context(patch.object(runner, 'tax_episode_receipt',
                                                side_effect=lambda slot, _: calls.append(slot)))
                stack.enter_context(patch('backtest.cnn_adapter.portfolio_collector.collect_bound_episode',
                                          side_effect=collect))

                def run(**kwargs):
                    return runner.run_training_arm(updater, (('batch', episodes),), spec=spec,
                                                   retain_decision_inputs=False, **kwargs)

                if failing_at is None:
                    baseline = run()
                    self.assertEqual(calls, [0, 1, 2, 3, 'update'])
                    calls.clear()
                    self.assertEqual(run(phase_callback=observe), baseline)
                    self.assertIs(baseline[1][0], update_receipt)
                else:
                    with self.assertRaises(RuntimeError) as caught:
                        run(phase_callback=observe)
                    self.assertIs(caught.exception, failure)

                expected = {
                    None: [entered, 'update', returned],
                    'update': [entered, 'update'],
                    'update_entered': [entered],
                    'update_returned': [entered, 'update', returned],
                }
                self.assertEqual(calls, [] if failing_at == 'collect' else [0, 1, 2, 3] + expected[failing_at])

        for failing_at in (None, 'update', 'update_entered', 'update_returned', 'collect'):
            with self.subTest(failing_at=failing_at):
                check(failing_at)

    def test_device_selector_is_explicit_without_runtime_or_source_probe(self):
        import sys

        present = 'torch' in sys.modules
        defaults = dict(source_path='unread.parquet', common_checkpoint='unread.pth',
                        output_dir='unread-out', common_init_identity='same-init')
        self.assertEqual(E1RunSpec(**defaults).device, 'cpu')
        self.assertEqual(E1RunSpec(**defaults, device='cuda:0').device, 'cuda:0')
        for device in ('cuda', 'auto', 'cuda:01', 'cuda:-1', 'cpu:0', '', None):
            with self.subTest(device=device), self.assertRaises(ValueError):
                E1RunSpec(**defaults, device=device)
        self.assertEqual('torch' in sys.modules, present)

    def test_cuda_opt_in_reaches_all_policies_and_both_updaters_without_gpu(self):
        from scripts.research.portfolio_real_e1 import build_common_arm_policies

        class Policy:
            def __init__(self, _encoder, _actor, *, arm):
                self.arm = arm
                self.moves = []

            def to(self, device):
                self.moves.append(str(device))
                return self

        spec = E1RunSpec('unread.parquet', 'unread.pth', 'unread-out', 'same-init', device='cuda:0')
        with patch('models.portfolio_policy.EncoderPolicy', Policy), \
                patch('training.portfolio_streaming.StreamingUpdater') as updater:
            policies, updaters = build_common_arm_policies(object(), object(), object(), spec,
                                                           loaded_identity='same-init')
        self.assertEqual(set(policies), {'A', 'B', 'C'})
        self.assertEqual(set(updaters), {'A', 'B'})
        self.assertTrue(all(policy.moves == ['cuda:0'] for policy in policies.values()))
        self.assertEqual([call.kwargs['device'] for call in updater.call_args_list], ['cuda:0', 'cuda:0'])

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
                    "schema": "e1_phase_local_runtime_v2",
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

        runtime = PhaseLocalAssemblyTests.runtime()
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
            caller_value["runtime"]["market"]["train"]["input_identity"]["source_revision"] = False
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
                revision = bound_runtime["market"][_split]["input_identity"]["source_revision"]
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
        self.assertNotIn("signal_time_of_day", kwargs)
        from inspect import signature

        from backtest_core.engine import run_account_backtest_from_orders

        clock = signature(run_account_backtest_from_orders).parameters["signal_time_of_day"]
        self.assertEqual(clock.default.isoformat(), "15:00:00")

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
                market=NS(run_id=market.run_id, codes=frozenset(rows.codes),
                    input_identity=json.dumps({"split": "train", "codes": list(rows.codes)})),
                episodes=((result, tax_receipt),))
            saved = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["episodes"][0]["kind"], "sampled_training")
            self.assertEqual(len(saved["episodes"][0]["decisions"]), len(spec.dates))
            self.assertEqual(owner._updates, 0)
            self.assertEqual(batch.phase, "collecting")


class PhaseLocalAssemblyTests(unittest.TestCase):
    @staticmethod
    def runtime():
        import scripts.research.portfolio_real_e1 as runner

        runtime = {"schema": "e1_phase_local_runtime_v2",
            "authorization": {"path": "go.json", "sha256": "a" * 64,
                "authorization_id": "go", "run_spec_sha256": "b" * 64},
            "source": {"exclude_codes": False, "excluded_codes_path": None,
                "inventory_limits": {}, "projection_limits": {}, "metadata_io_limit": 1,
                "inventory_refs": {s: f"inventory-{s}" for s in runner.F3_SPLITS}},
            "market": {}, "accounts": {},
            "tax": {"snapshot_root": "ca", "manifest_path": "manifest.json",
                "manifest_sha256": "d" * 64, "calendar_binding": {}, "next_execution_days": []}}
        domains = {"train": ["a", "b"], "validation": ["b", "c", "d"], "test": ["a", "d"]}
        for split, codes in domains.items():
            runtime["market"][split] = {"benchmark_path": "benchmark.parquet",
                "benchmark_sha256": "c" * 64, "db_path": "db", "raw_path": "raw",
                "st_policy": "strict", "quantity_rules": {}, "commission": {},
                "input_identity": {"split": split, "logical_period": list(runner.F3_SPLITS[split]),
                    "codes": codes, "source_revision": 0}}
            runtime["accounts"][split] = [{"split": split, "account_id": f"acct-{i}",
                "provenance_id": f"{split}-{i}", "facts_path": f"{split}-{i}.json",
                "openings": [{"code": code, "opening_id": f"{split}-{i}-{code}", "lots": [],
                    "quantity_complete": True, "tax_history_clean": True, "source_id": "synthetic"}
                    for code in codes],
                "coverage": {"source_id": "synthetic", "ca_events_complete": False,
                    "quantity_facts_complete": True}, "settlement_source": "synthetic",
                "observer_clock_source": "synthetic"} for i in range(4)]
        return runtime

    def spec(self, runtime):
        return E1RunSpec("synthetic.parquet", "synthetic.pth", "out", "init", runtime=runtime)

    def test_different_phase_domains_are_valid(self):
        runtime = self.runtime()
        self.assertEqual([len(m["input_identity"]["codes"]) for m in runtime["market"].values()], [2, 3, 2])
        self.spec(runtime)

    def test_old_global_wire_is_rejected(self):
        runtime = self.runtime()
        runtime.pop("schema")
        runtime["market"] = runtime["market"]["train"]
        runtime["accounts"] = runtime["accounts"]["train"]
        with self.assertRaisesRegex(ValueError, "phase|schema"):
            self.spec(runtime)

    def test_exact_phase_keys_and_independent_refs(self):
        from copy import deepcopy

        for field in ("market", "accounts"):
            for bad in ("missing", "extra"):
                runtime = self.runtime()
                if bad == "missing":
                    runtime[field].pop("test")
                else:
                    runtime[field]["future"] = deepcopy(runtime[field]["test"])
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    self.spec(runtime)
        runtime = self.runtime()
        runtime["source"]["inventory_refs"]["test"] = runtime["source"]["inventory_refs"]["train"]
        with self.assertRaises(ValueError):
            self.spec(runtime)

    def test_same_n_cross_phase_market_account_and_opening_swaps_rejected(self):
        for field in ("market", "accounts", "openings"):
            runtime = self.runtime()
            if field == "openings":
                runtime["accounts"]["test"][0]["openings"] = runtime["accounts"]["train"][0]["openings"]
            else:
                runtime[field]["test"] = runtime[field]["train"]
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.spec(runtime)

    def test_market_and_opening_order_must_match(self):
        for field in ("market", "openings"):
            runtime = self.runtime()
            values = (runtime["market"]["train"]["input_identity"]["codes"] if field == "market"
                      else runtime["accounts"]["train"][0]["openings"])
            values.reverse()
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.spec(runtime)

    def test_execute_phase_fairness_fresh_accounts_and_policy_reuse_without_updates(self):
        import hashlib
        from contextlib import ExitStack
        from tempfile import TemporaryDirectory

        import scripts.research.portfolio_real_e1 as runner

        runtime = self.runtime()
        policies = {arm: NS(arm=arm, marker="common") for arm in runner.SUPPORTED_ARMS}
        updaters = {arm: NS(policy=policies[arm]) for arm in ("A", "B")}
        sources, markets, observed, tax_policies, receipts = {}, {}, {}, [], []
        for split in runner.F3_SPLITS:
            _schedule, rows, market, _tax = self.episode(split)
            sources[split], markets[split] = NS(rows=rows), market

        def account(_runtime, contract, market, codes):
            split = json.loads(market.input_identity)["split"]
            self.assertIs(contract, _runtime["accounts"][split][int(contract["account_id"][-1])])
            self.assertEqual(codes, sources[split].rows.codes)
            baseline = date.fromordinal(market.main_start.toordinal()-1)
            state = NS(as_of=baseline, ledger=NS(as_of_date=baseline,
                openings=tuple(NS(account_id=contract["account_id"], code=code) for code in codes),
                fills=(), dividends=(), receipts=(), closes=(), allocations=(), obligations=()),
                groups=(), cash_records=(), pending_cash_operations=(), fact_inputs=(), pending_facts=())
            policy = NS(_state=state, tax_state=state, _observer_active=False, _pending_close=None, _receivables={})
            tax_policies.append(policy)
            scope = NS(account_id=contract["account_id"], window_start=market.main_start,
                window_end=market.main_end, period_id=market.run_id)
            return TaxAccountInputs(NS(), scope, (), NS(), policy, lambda _: datetime.now(UTC),
                "synthetic", NS(), NS(), NS(), engine_kwargs=(("signal_timezone", UTC),),
                logical_start=market.main_start, logical_end=market.main_end)

        def source(_path, split, **kwargs):
            self.assertEqual(kwargs["inventory_ref"], runtime["source"]["inventory_refs"][split])
            self.assertFalse(kwargs["cfg"].exclude_codes)
            return sources[split]

        def remember(arm, episodes):
            split = json.loads(episodes[0].market.input_identity)["split"]
            observed[split, arm] = episodes
            for episode in episodes:
                self.assertIs(episode.rows, sources[split].rows)
                self.assertIs(episode.market, markets[split])
            return split

        def training(updater, batches, **kwargs):
            arm = updater.policy.arm
            self.assertEqual(remember(arm, batches[0][1]), "train")
            self.assertIs(kwargs["phase_callback"], phase_callback)
            updater.policy.marker = "training-dispatch-observed"
            return (("stub-account-result",), ("stub-update-receipt",))

        def evaluation(policy, episodes, **kwargs):
            self.assertIn(remember(policy.arm, episodes), ("validation", "test"))
            self.assertEqual(policy.marker, "common" if policy.arm == "C" else "training-dispatch-observed")
            return ("stub-eval-result",)

        def receipt(_path, _spec, **kwargs):
            receipts.append(kwargs)
            self.assertIs(kwargs["market"], markets[kwargs["split"]])
            self.assertIs(kwargs["source"], sources[kwargs["split"]])
            return "receipt-digest"

        def phase_callback(*event):
            self.fail(f"stub training should not emit a phase event: {event}")

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            runtime["authorization"]["path"] = str(root / "go.json")
            spec = E1RunSpec("synthetic.parquet", "synthetic.pth", str(root), "init", runtime=runtime,
                common_init_receipt="receipt", config_path="config", checkpoint_sha256="1"*64,
                config_sha256="2"*64, model_config={})
            from dataclasses import asdict
            value = asdict(spec)
            digest = runner._run_spec_authorization_digest_value(value)
            grant = json.dumps({"decision": "GO", "authorization_id": "go", "common_init_identity": "init",
                "checkpoint_sha256": "1"*64, "config_sha256": "2"*64, "run_spec_sha256": digest}).encode()
            runtime["authorization"].update(sha256=hashlib.sha256(grant).hexdigest(), run_spec_sha256=digest)
            (root / "go.json").write_bytes(grant)
            path = root / "spec.json"
            path.write_text(json.dumps(asdict(spec)), encoding="utf-8")
            for name, function in (("assemble_bound_market", lambda r, s: markets[s]),
                    ("assemble_tax_account", account), ("build_owned_split", source),
                    ("run_training_arm", training), ("evaluate_arm", evaluation), ("write_run_receipt", receipt)):
                stack.enter_context(patch.object(runner, name, side_effect=function))
            arms = stack.enter_context(patch.object(runner, "build_accepted_common_arms", return_value=(policies, updaters, {})))
            result = runner.execute_run_spec(spec, spec_path=path, phase_callback=phase_callback)
        self.assertEqual(arms.call_count, 1)
        self.assertEqual(len(observed), 8)
        self.assertEqual(len(result), 8)
        self.assertEqual(len(receipts), 8)
        self.assertEqual(len({id(policy) for policy in tax_policies}), 36)

    @staticmethod
    def episode(split="train"):
        import scripts.research.portfolio_real_e1 as runner

        start, end = runner.f3_interval(split)
        codes = tuple(PhaseLocalAssemblyTests.runtime()["market"][split]["input_identity"]["codes"])
        market = NS(main_start=start, main_end=end, decision_dates=(start,), codes=frozenset(codes),
            run_id=f"market-{split}", input_identity=json.dumps({"split": split, "codes": list(codes),
                "logical_period": list(runner.F3_SPLITS[split]),
                "execution_period": [start.isoformat(), end.isoformat()]}))
        rows = NS(codes=codes, spec=NS(episode_id=f"F3-{split}", start_date=start.isoformat(), end_date=end.isoformat()))
        tax = NS(logical_start=start, logical_end=end, binding_scope=NS(period_id=market.run_id,
            window_start=start, window_end=end),
            policy=NS(tax_state=NS(ledger=NS(openings=tuple(NS(code=code) for code in codes)))))
        schedule = NS(dates=(start.isoformat(),), terminal_date=end.isoformat())
        return schedule, rows, market, tax

    def test_episode_cannot_bypass_phase_codes_order_or_dates(self):
        from copy import deepcopy

        from scripts.research.portfolio_real_e1 import E1Episode

        valid = self.episode()
        E1Episode(*valid)
        for bad in ("same_n", "order", "phase", "market", "date"):
            schedule, rows, market, tax = deepcopy(valid)
            if bad == "same_n":
                rows.codes = ("a", "d")
            elif bad == "order":
                rows.codes = tuple(reversed(rows.codes))
            elif bad == "phase":
                rows.spec.episode_id = "F3-test"
            elif bad == "market":
                market = self.episode("test")[2]
            else:
                rows.spec.end_date = "2021-03-30"
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                E1Episode(schedule, rows, market, tax)

    def test_direct_episode_tax_opening_codes_must_match_in_order(self):
        from scripts.research.portfolio_real_e1 import E1Episode

        E1Episode(*self.episode())
        for codes in (("a", "d"), ("b", "a")):
            schedule, rows, market, tax = self.episode()
            tax.policy.tax_state.ledger.openings = tuple(NS(code=code) for code in codes)
            with self.subTest(codes=codes), self.assertRaisesRegex(ValueError, "tax opening ordered codes"):
                E1Episode(schedule, rows, market, tax)

    def test_every_phase_business_input_changes_authorization_digest(self):
        from copy import deepcopy

        from scripts.research.portfolio_real_e1 import _run_spec_authorization_digest_value

        value = {"runtime": self.runtime()}
        original = _run_spec_authorization_digest_value(value)
        for split in ("train", "validation", "test"):
            for field in ("market", "opening", "ref"):
                changed = deepcopy(value)
                runtime = changed["runtime"]
                if field == "market":
                    runtime["market"][split]["input_identity"]["source_revision"] = 1
                elif field == "opening":
                    runtime["accounts"][split][0]["openings"][0]["source_id"] = "different"
                else:
                    runtime["source"]["inventory_refs"][split] += "-new"
                digest = _run_spec_authorization_digest_value(changed)
                with self.subTest(split=split, field=field):
                    self.assertNotEqual(original, digest)
                    with self.assertRaises(ValueError):
                        require_authorization_spec_binding({"run_spec_sha256": original}, digest, digest)

    def test_market_assembly_uses_only_requested_phase_and_protects_bound_identity(self):
        import hashlib
        from contextlib import ExitStack

        import scripts.research.portfolio_real_e1 as runner

        runtime = self.runtime()
        payload = b"synthetic-benchmark"
        snapshot = NS(descriptors=(), provider=object(), manifest_sha256="d"*64, file_sha256={})
        for split in runner.F3_SPLITS:
            market = runtime["market"][split]
            market["benchmark_sha256"] = hashlib.sha256(payload).hexdigest()
            market["input_identity"]["execution_period"] = ["spoof", "spoof"]
            start, end = runner.f3_interval(split)
            days = (date.fromordinal(start.toordinal()-1), start, end)
            table = NS(to_pylist=lambda days=days: [{"kline_time": datetime.combine(day, datetime.min.time()), "close": 100.}
                                         for day in days])
            bundle = NS(roster=object(), ex_references={})
            with ExitStack() as stack:
                stack.enter_context(patch.object(Path, "read_bytes", return_value=payload))
                stack.enter_context(patch("pyarrow.parquet.read_table", return_value=table))
                actions = stack.enter_context(patch("scripts.research.walkforward_actions.load_action_bundle", return_value=bundle))
                stack.enter_context(patch("backtest_core.ext.ashare_ca.ca_core.snapshot_loader.load_corporate_action_snapshot",
                                          return_value=snapshot))
                states = stack.enter_context(patch("backtest_core.ext.ashare_ca.ashare_io.raw_execution_states.RawExecutionStateLookup"))
                provider = stack.enter_context(patch("backtest_core.ext.ashare_ca.ashare_io.raw_market_provider.CnnRawMarketDataProvider"))
                stack.enter_context(patch("backtest.cnn_adapter.quantity_rules.MappingQuantityRuleResolver"))
                stack.enter_context(patch("backtest.cnn_adapter.historical_costs.build_cost_resolver"))
                bind = stack.enter_context(patch("backtest.cnn_adapter.portfolio_market_binding.bind_episode_market"))
                runner.assemble_bound_market(runtime, split)
            self.assertEqual(actions.call_args.kwargs["codes"], tuple(market["input_identity"]["codes"]))
            identity = bind.call_args.kwargs["input_identity"]
            self.assertEqual(identity["split"], split)
            self.assertEqual(identity["execution_period"], [start.isoformat(), end.isoformat()])
            self.assertIs(provider.call_args.kwargs["verified_states"], states.return_value)
            self.assertIs(bind.call_args.args[0], provider.return_value)

    def test_receipt_binds_phase_market_and_source_and_rejects_cross_phase(self):
        import hashlib
        from tempfile import TemporaryDirectory

        import scripts.research.portfolio_real_e1 as runner

        _schedule, rows, market, _tax = self.episode()
        rows.identity = "owned-row-store"
        source = NS(rows=rows, inventory=NS(digest="inventory-digest", source_identity_json="{}"),
                    projection_digest="projection-digest")
        tax = NS(run_id=market.run_id)
        with TemporaryDirectory() as tmp, patch.object(runner, "_episode_json", return_value={"stub": True}):
            path = Path(tmp) / "receipt.json"
            spec = E1RunSpec("synthetic.parquet", "synthetic.pth", tmp, "init")
            write_run_receipt(path, spec, split="train", arm="A", source=source, market=market,
                              episodes=((object(), tax),))
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema"], "real_portfolio_e1_receipt_v2")
            self.assertEqual(saved["market"], {"run_id": market.run_id, "row_store_identity": rows.identity,
                "inventory_digest": source.inventory.digest, "codes_sha256": hashlib.sha256(
                    json.dumps(rows.codes, separators=(",", ":")).encode()).hexdigest()})
            self.assertEqual(saved["source"]["row_store_identity"], saved["market"]["row_store_identity"])
            with self.assertRaises(ValueError):
                write_run_receipt(path, spec, split="train", arm="A", source=source,
                                  market=self.episode("test")[2], episodes=((object(), tax),))

    def test_receipt_streams_canonical_full_trace_and_preserves_target_on_late_failure(self):
        from hashlib import sha256
        from tempfile import TemporaryDirectory

        import torch

        import scripts.research.portfolio_real_e1 as runner
        from models.portfolio_policy import ActionTrace, RawIntent, Token

        rows = NS(identity="rows", codes=("a", "股"))
        source = NS(rows=rows, inventory=NS(digest="i", source_identity_json='{"b":2,"a":1}'),
                    projection_digest="p")
        market = NS(run_id="bound", input_identity=json.dumps({"split": "train", "codes": rows.codes}),
                    codes=frozenset(rows.codes))
        tax = TaxEpisodeReceipt("bound", "2021-03-31", 1000., 1000., 0, "FUNDED", "none", 0, 0, (), ())
        raw = RawIntent("RETARGET", targets=(("股", .75),), residual_cash=.25)
        trace = ActionTrace("obs", (Token("buy", "股", rows.codes, False),), torch.tensor([.5]),
                            torch.tensor([-.25]), torch.tensor([0.]), (torch.tensor(-.5),), torch.tensor(-.5), "seal")
        record = NS(stamp=NS(token="token"), source=NS(identity="ref"), window_digest="windows", raw=raw, trace=trace)
        episode = NS(identity="episode", final_nav=1000., initial_reward=0., rewards=(0.,), records=(record, record))
        fixed = NS(version="fixed", execution={"day": date(2021, 3, 31)}, decisions=({"note": "\n"},),
                   terminal_components=(("receivable", 0.),), unresolved_orders="[]")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            spec = E1RunSpec("synthetic.parquet", "synthetic.pth", tmp, "init")
            args = {"split": "train", "arm": "A", "source": source, "market": market,
                    "episodes": ((NS(episode=episode), tax), (fixed, tax)), "update_receipts": ({"ok": True},)}
            normalize = runner._json_value

            def during_write(value):
                if value is trace:
                    self.assertEqual(len(list(Path(tmp).glob(".receipt.json.*.tmp"))), 1)
                return normalize(value)

            with patch.object(runner, "_json_value", side_effect=during_write):
                digest = write_run_receipt(path, spec, **args)
            encoded = path.read_bytes()
            payload = json.loads(encoded)
            expected_record = {"stamp": "token", "source": "ref", "window_digest": "windows",
                "raw": normalize(raw), "trace": normalize(trace)}
            self.assertEqual(payload["episodes"][0]["decisions"], [expected_record, expected_record])
            self.assertEqual(payload["episodes"][1]["decisions"], [{"note": "\n"}])
            self.assertEqual(encoded, json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
            self.assertEqual(digest, sha256(encoded).hexdigest())
            episode.records = (record, NS(**{**vars(record), "trace": {"invalid": float("nan")}}))
            with self.assertRaisesRegex(ValueError, "Out of range float"):
                write_run_receipt(path, spec, **args)
            self.assertEqual(path.read_bytes(), encoded)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_reference_store_cutoff_codes_and_rng_guards_remain_fail_closed(self):
        import torch

        from training.portfolio_streaming import ReferencedBatch

        store = object()
        registration = NS(source=store, dates=("2021-03-01",))
        batch = NS(_check=lambda: None, registrations={"ep": registration, "b": None, "c": None, "d": None},
            records={}, episodes={}, phase="collecting", owner=NS(seed=42, _updates=0, device=torch.device('cpu')))
        for bad in ("store", "cutoff", "codes", "rng"):
            source = NS(store=object() if bad == "store" else store,
                cutoff="2021-03-02" if bad == "cutoff" else "2021-03-01", codes=("a",))
            observation = NS(codes=("b",) if bad == "codes" else ("a",))
            generator = torch.Generator().manual_seed(43 if bad == "rng" else 42)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ReferencedBatch.sample_referenced(batch, ("ep", 0), source, observation, generator=generator)

    def test_held_without_current_row_remains_in_observation_with_historical_ref(self):
        from backtest.cnn_adapter.portfolio_collector import prepare_decision_inputs
        from tests.unit.data.test_portfolio_episode_inputs import EpisodeInputsTests, synthetic_frame

        frame = synthetic_frame()
        frame.loc[(frame.code == "A") & (frame.kline_time == "2021-04-10"), "is_trading"] = False
        rows = EpisodeInputsTests().store(frame)
        day, previous = date(2021, 4, 10), date(2021, 4, 9)
        position = NS(shares=10, price=10., market_value=100., cost=9.)
        account = NS(nav=1000., cash=900., available_cash=900., positions={"A": position}, locked={"A": 2})
        snapshot = NS(trading_date=day, run_id="held-test", decision_ordinal=1,
            info_cutoff=datetime(2021, 4, 10, 15, tzinfo=UTC), signal_time=datetime(2021, 4, 10, 15, tzinfo=UTC),
            account=account, components=NS(authoritative_nav=1000., valuation_status="known", blocked_cash=0.,
                core_available_cash=900., cash_total=900., net_receivables=0., cashbook_liabilities=0.),
            unlisted_entitlements={}, active_pending_orders=(), listed_valuations={"A": NS(source_date=previous,
                instrument_id="A", shares=10, source="synthetic-prior-mark", price=10., market_value=100.)})
        market = NS(run_id="held-test", decision_dates=(day,), main_start=date(2021, 3, 1), main_end=day,
            quotes_for=lambda _, codes: {code: None if code == "A" else NS(
                instrument_id=code, trading_date=day, close=10.) for code in codes})
        values = prepare_decision_inputs(rows, market, snapshot)
        held = next(row for row in values.rows if row.code == "A")
        self.assertFalse(held.eligible)
        self.assertEqual((held.shares, held.sellable, held.locked), (10, 8, 2))
        self.assertEqual((held.mark_date, held.ref.cutoff), (previous, day.isoformat()))
        self.assertNotIn("A", values.candidates)
        account.positions.update({f"extra-{i}": position for i in range(10)})
        with self.assertRaisesRegex(ValueError, "exceeds ten"):
            prepare_decision_inputs(rows, market, snapshot)


if __name__ == "__main__":
    unittest.main()
