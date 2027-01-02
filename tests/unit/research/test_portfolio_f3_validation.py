import hashlib
import io
import json
import unittest
from dataclasses import asdict, replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer
from models.portfolio_policy import EncoderPolicy, PortfolioActor
from scripts.research import portfolio_f3_validation as val
from training.portfolio_updater import content_identity, module_identity


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(featurenum=80, seq_len=60, num_classes=52, d_model=8, nhead=2,
                                  cnn_out_channels=8, cnn_kernel_sizes=[1], num_encoder_layers=1)
        self.root = Path.cwd() / "unused-handoff"
        loader = {"model_config": asdict(self.config), "device": "cpu"}
        self.manifest = {"node": "F3_ABC_REAL_TRAIN_PHASE_0001", "loader_spec": loader, "device": "cpu",
                         "code_binding": {"raw_pins": [{"path": "example.py", "sha256": "a" * 64}]}}
        self.manifest_sha = sha(canonical(self.manifest))
        self.result = {"node": self.manifest["node"], "status": "TRAIN_ONLY_COMPLETE",
                       "val_test_loaded_or_run": False, "input_manifest_sha256": self.manifest_sha,
                       "policy_handoff": {}}
        self.files = {self.root / "INPUT_MANIFEST.json": json.dumps(self.manifest, indent=2).encode()}
        self.payloads = {}
        for arm in val.e1.SUPPORTED_ARMS:
            policy = EncoderPolicy(CNNTransformer(self.config), PortfolioActor(8, 7, 2),
                                   arm="B" if arm == "C" else arm)
            modes = tuple((name, module.training) for name, module in policy.named_modules())
            flags = tuple((name, p.requires_grad) for name, p in policy.named_parameters())
            identity = content_identity(arm, module_identity(policy), modes, flags, self.manifest_sha,
                                        self.manifest["code_binding"]["raw_pins"])
            self.payloads[arm] = {"policy_state_dict": policy.state_dict(), "arm": arm, "policy_identity": identity,
                                  "model_config": asdict(self.config), "module_modes": modes,
                                  "requires_grad": flags, "input_manifest_sha256": self.manifest_sha}
            self.pack(arm)

    def pack(self, arm):
        stream = io.BytesIO()
        torch.save(self.payloads[arm], stream)
        raw = stream.getvalue()
        path = self.root / f"policy-{arm}.pth"
        self.files[path] = raw
        self.result["policy_handoff"][arm] = {"path": str(path), "bytes": len(raw), "sha256": sha(raw),
            "complete_policy_identity": self.payloads[arm]["policy_identity"]}

    def load(self, *, result_sha=None, manifest_sha=None):
        result_path, manifest_path = (self.root / name for name in ("TRAIN_RESULT.json", "INPUT_MANIFEST.json"))
        raw = canonical(self.result)
        self.files[result_path] = raw
        with patch.object(Path, "open", autospec=True, side_effect=lambda path, mode: io.BytesIO(self.files[path])):
            return val._load_policies(result_path, result_sha or sha(raw), manifest_path,
                                      manifest_sha or sha(self.files[manifest_path]))

    def test_full_identity_loads_and_c_uses_frozen_encoder_architecture(self):
        policies, identities, device = self.load()
        self.assertEqual(device, "cpu")
        self.assertEqual([policy.arm for policy in policies.values()], ["A", "B", "B"])
        self.assertEqual(identities, {arm: item["policy_identity"] for arm, item in self.payloads.items()})
        for arm, policy in policies.items():
            self.assertFalse(any(module.training for module in policy.modules()))
            self.assertEqual(any(p.requires_grad for p in policy.encoder.parameters()), arm == "A")

    def test_metadata_file_and_tensor_mismatches_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "handoff bytes"):
            self.load(manifest_sha="0" * 64)
        self.result["input_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "pinned F3 manifest"):
            self.load()
        self.result["input_manifest_sha256"] = self.manifest_sha
        self.files[self.root / "policy-C.pth"] += b"extra"
        with self.assertRaisesRegex(ValueError, "handoff bytes"):
            self.load()
        self.payloads["C"]["requires_grad"] = ()
        self.pack("C")
        with self.assertRaisesRegex(ValueError, "trainability"):
            self.load()

    def test_tensor_content_is_bound_independently_of_new_file_hash(self):
        next(iter(self.payloads["B"]["policy_state_dict"].values())).add_(1)
        self.pack("B")
        with self.assertRaisesRegex(ValueError, "complete policy identity"):
            self.load()

    def test_missing_state_key_cannot_load_partially(self):
        state = self.payloads["A"]["policy_state_dict"]
        del state[next(iter(state))]
        self.pack("A")
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            self.load()

    def test_serialized_device_must_match_original_pin(self):
        def wrong_device(_stream, *, map_location, weights_only):
            self.assertTrue(weights_only)
            map_location(object(), "cuda:1")

        with patch.object(torch, "load", side_effect=wrong_device):
            with self.assertRaisesRegex(ValueError, "serialized policy device"):
                self.load()


class ValidationCallerTests(unittest.TestCase):
    def setUp(self):
        from backtest_core.ext.ashare_ca.ca_core.tax_delegation import FreshAccountReset

        self.start, self.end = map(date.fromisoformat, val.e1.F3_SPLITS["validation"])
        from backtest.cnn_adapter.benchmark import benchmark_window

        self.days = (self.start - timedelta(days=1), *(self.start + timedelta(days=i) for i in range(123)), self.end)
        calendar = tuple(day.isoformat() for day in self.days)
        self.calendar_sha = sha(canonical(calendar))
        closes = {day: 100.0 for day in calendar}
        closes[calendar[-1]] = 95.0
        market = NS(input_identity='{"split":"validation","codes":["a","b"]}',
                    main_start=self.start, main_end=self.end, calendar=self.days[1:],
                    decision_dates=self.days[1:-1], requested_decision_dates=self.days[1:-1], benchmark=closes.copy(),
                    benchmark_summary=benchmark_window(closes, list(calendar[1:])), run_id="market")
        accounts = {}
        for arm in val.e1.SUPPORTED_ARMS:
            group = []
            for slot in range(4):
                reset = object.__new__(FreshAccountReset)
                scope = NS(account_id=f"{arm}-{slot}")
                group.append(NS(binding_scope=scope, engine_kwargs=(("opening_reset", reset),),
                                observer_cutoff=lambda update: update, policy=NS(tax_state=NS(cash_records=()))))
            accounts[arm] = tuple(group)
        root = Path.cwd() / "unused-val-inputs"
        accepted = root / "accepted"
        self.payloads = {name: name.encode() for name in ("offsets", "dates", "rows", "context")}
        self.accepted = {"inventory_ref": str(accepted), "digest": "old-digest", "codes": ["a", "b"],
                         "schema": "label_free_source_inventory_v1", "config_digest": "cfg",
                         "source_identity_json": '{"footer_sha256":"frozen"}', "payloads": [
                             {"name": name, "sha256": sha(raw)} for name, raw in self.payloads.items()]}
        self.benchmark_raw = canonical(closes)
        self.kwargs = {
            "train_result": Path("unused"), "result_sha256": "unused", "train_manifest": Path("unused"),
            "manifest_file_sha256": "unused", "market": market, "accounts": accounts,
            "source_config": NS(exclude_codes=False, parquet_path="unused"),
            "released_calendar": calendar, "benchmark_path": root / "benchmark.json",
            "benchmark_sha256": sha(self.benchmark_raw), "inventory_limits": None, "projection_limits": None,
            "fresh_inventory_output": root / "fresh", "accepted_inventory_ref": accepted,
            "accepted_inventory_sha256": sha(canonical(self.accepted)), "accepted_projection_digest": "projection",
            "metadata_io_limit": 1,
        }

    def _input_bytes(self, path, _sha):
        return self.benchmark_raw if path == self.kwargs["benchmark_path"] else canonical(self.accepted)

    def test_fixed_accounts_share_phase_objects_without_optimizer(self):
        from backtest_core.ext.ashare_ca.ca_core.tax_delegation import FreshAccountReset

        rows = NS(identity="rows", codes=("a", "b"))
        policy = {arm: object() for arm in val.e1.SUPPORTED_ARMS}
        identities = {arm: arm for arm in policy}
        result = NS(execution=NS(final_nav=1_010_000), terminal_components=(("liabilities", 0.),), unresolved_orders="[]")
        tax = NS(tax_cash_status="FUNDED", tax_cash_issues="none", required_reserve_cents=0,
                 shortfall_cents=0, tax_groups=())
        unresolved = NS(**(vars(tax) | {"tax_cash_status": "UNRESOLVED", "shortfall_cents": None}))
        cash_issue = val.e1.TerminalCashIssue("dividend:7", "a", 100, "terminal_pre_ex_cash_unreconciled")
        inventory = NS(digest="new-digest", codes=rows.codes, schema=self.accepted["schema"], config_digest="cfg",
                       source_identity_json=self.accepted["source_identity_json"],
                       arrays=tuple((name, NS(data=raw)) for name, raw in self.payloads.items()))
        owned = NS(rows=rows, inventory=inventory, projection_digest="projection")
        with (patch.object(val, "_load_policies", return_value=(policy, identities, "cpu")) as load,
              patch.object(val, "VALIDATION_CALENDAR_SHA256", self.calendar_sha),
              patch.object(val, "_pinned_bytes", side_effect=self._input_bytes),
              patch.object(val.e1, "build_owned_split", return_value=owned) as source,
              patch.object(FreshAccountReset, "validate_scope") as reset,
              patch.object(val.e1, "preflight_all_episodes") as preflight,
              patch.object(val.e1, "E1Episode", side_effect=lambda spec, rows, market, tax:
                           NS(collector_spec=spec, rows=rows, market=market, tax=tax)),
              patch.object(val.e1, "evaluate_arm", return_value=(
                  (result, tax, ()), (result, tax, ()), (result, tax, (cash_issue,)), (result, unresolved, ()))) as evaluate,
              patch.object(torch.optim.Optimizer, "__init__", side_effect=AssertionError("optimizer forbidden"))):
            output = val.run_validation(**self.kwargs)
        load.assert_called_once()
        source.assert_called_once()
        self.assertEqual(source.call_args.args[1], "validation")
        self.assertEqual(source.call_args.kwargs["inventory_ref"], str(self.kwargs["fresh_inventory_output"]))
        self.assertEqual(reset.call_count, 12)
        self.assertEqual(len(preflight.call_args.args[0]), 12)
        self.assertEqual(evaluate.call_count, 3)
        for arm, call in zip(policy, evaluate.call_args_list, strict=True):
            actual_policy, episodes = call.args
            self.assertIs(actual_policy, policy[arm])
            self.assertEqual(call.kwargs, {"chunk_windows": 128, "device": "cpu", "include_terminal_cash_issues": True})
            self.assertEqual(tuple(item.tax for item in episodes), self.kwargs["accounts"][arm])
            for slot, episode in enumerate(episodes):
                self.assertIs(episode.rows, rows)
                self.assertIs(episode.market, self.kwargs["market"])
                self.assertEqual(episode.collector_spec.registered_slot, slot)
                self.assertEqual(episode.collector_spec.owner_seed, 42)
                self.assertEqual(len(episode.collector_spec.dates), 123)
            self.assertAlmostEqual(output["accounts"][arm][0]["excess"], .06)
            unmarked = output["accounts"][arm][2]
            self.assertIsNone(unmarked["return"])
            self.assertIsNone(unmarked["excess"])
            self.assertEqual(unmarked["terminal_cash_issues"], (cash_issue,))
            self.assertEqual(unmarked["execution"].final_nav, 1_010_000)
            unscored = output["accounts"][arm][3]
            self.assertIsNone(unscored["return"])
            self.assertIsNone(unscored["excess"])
            self.assertEqual(unscored["execution"].final_nav, 1_010_000)
            self.assertIs(unscored["tax"], unresolved)
        self.assertEqual(output["policy_identities"], identities)

    def test_wrong_phase_count_and_reused_accounts_reject_before_asset_access(self):
        for scenario in ("phase", "count", "identity", "clock"):
            with self.subTest(scenario=scenario):
                self.setUp()
                accounts = self.kwargs["accounts"]
                if scenario == "phase":
                    self.kwargs["market"].input_identity = '{"split":"test"}'
                elif scenario == "count":
                    accounts["B"] = accounts["B"][:3]
                elif scenario == "identity":
                    accounts["B"] = accounts["A"]
                else:
                    accounts["C"][3].observer_cutoff = accounts["A"][0].observer_cutoff
                with (patch.object(val, "_load_policies", side_effect=AssertionError("no asset access")),
                      self.assertRaises(ValueError)):
                    val.run_validation(**self.kwargs)

    def test_calendar_and_benchmark_use_released_schedule_and_entire_curve(self):
        market = self.kwargs["market"]
        calendar = self.kwargs["released_calendar"]
        path, digest = (self.kwargs[key] for key in ("benchmark_path", "benchmark_sha256"))
        with (patch.object(val, "VALIDATION_CALENDAR_SHA256", self.calendar_sha),
              patch.object(val, "_pinned_bytes", side_effect=self._input_bytes)):
            self.assertEqual(val._bind_calendar(market, calendar, path, digest), market.benchmark_summary)
            with self.assertRaisesRegex(ValueError, "released F3 validation calendar"):
                val._bind_calendar(market, calendar[:-1], path, digest)
            market.decision_dates = market.decision_dates[1:]
            with self.assertRaisesRegex(ValueError, "all released"):
                val._bind_calendar(market, calendar, path, digest)
            market.decision_dates = self.days[1:-1]
            market.benchmark[calendar[2]] += 1
            with self.assertRaisesRegex(ValueError, "benchmark closes"):
                val._bind_calendar(market, calendar, path, digest)

    def test_accepted_inventory_cannot_be_output_directory(self):
        from backtest_core.ext.ashare_ca.ca_core.tax_delegation import FreshAccountReset

        self.kwargs["fresh_inventory_output"] = self.kwargs["accepted_inventory_ref"]
        with (patch.object(val, "VALIDATION_CALENDAR_SHA256", self.calendar_sha),
              patch.object(val, "_pinned_bytes", side_effect=self._input_bytes),
              patch.object(FreshAccountReset, "validate_scope"), patch.object(val.e1, "preflight_all_episodes"),
              patch.object(val, "_load_policies", side_effect=AssertionError("no policy read")),
              self.assertRaisesRegex(ValueError, "new directory")):
            val.run_validation(**self.kwargs)

    def test_new_inventory_identity_order_and_membership_must_match(self):
        codes = ("a", "b")
        rows = NS(codes=codes)
        inv = NS(codes=codes, config_digest="cfg", schema=self.accepted["schema"],
                 source_identity_json=self.accepted["source_identity_json"],
                 arrays=tuple((name, NS(data=raw)) for name, raw in self.payloads.items()))
        source = NS(rows=rows, inventory=inv)
        val._check_fresh_source(source, self.accepted)
        rows.codes = codes[::-1]
        with self.assertRaisesRegex(ValueError, "ordered codes"):
            val._check_fresh_source(source, self.accepted)
        rows.codes = codes
        inv.source_identity_json = "{}"
        with self.assertRaisesRegex(ValueError, "source identity"):
            val._check_fresh_source(source, self.accepted)
        inv.source_identity_json = self.accepted["source_identity_json"]
        inv.arrays[0][1].data = b"different rows"
        with self.assertRaisesRegex(ValueError, "row selection"):
            val._check_fresh_source(source, self.accepted)


class TaxScoreTests(unittest.TestCase):
    def test_terminal_cash_checks_actual_core_record_and_booked_receivable(self):
        from backtest_core.contracts import Side
        from backtest_core.contracts.order import OrderIntent
        from backtest_core.ext.ashare_ca.ca_core.tax_delegation import FreshAccountReset, build_tax_delegation_plan
        from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import StatutoryTaxCashPolicy
        from backtest_core.ext.ashare_ca.tax_ledger.contracts import CalendarBinding

        from tests.unit.backtest.test_tax_ca_delegation import fixture
        from tests.unit.backtest.test_tax_ca_runner import DAYS, Reader, Strategy, make_policy, run, same_day_fixture

        for last, buy in ((1, True), (1, False), (2, True)):
            with self.subTest(last=last, buy=buy):
                make_fixture = same_day_fixture if last == 1 else fixture
                snapshot, scope, facts, coverage = make_fixture(gross="0.50")
                days = DAYS[:last + 1]
                scope = replace(scope, window_end=days[-1])
                facts = tuple(replace(fact, scope=scope) for fact in facts)
                coverage = replace(coverage, scope=scope)
                reset = FreshAccountReset(scope.account_id, scope.period_id, DAYS[0].replace(day=3),
                                          days[0], Decimal("4000"), "TEST_ONLY")
                plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts, opening_reset=reset)
                calendar = CalendarBinding()
                template = make_policy(snapshot, scope, facts, coverage, calendar=calendar)
                policy = StatutoryTaxCashPolicy(template.tax_state, account_id=scope.account_id,
                    declarations=plan.binding.declarations, phase_clock=template.phase_clock,
                    settlement_day=template.settlement_day, settlement_source=template.settlement_source,
                    next_execution_day=template.next_execution_day, guard_records=plan.guard_records,
                    source_coverage_id=coverage.source_id, ca_source_complete=True, quantity_source_complete=True)
                reader = Reader()
                orders = {days[0]: (OrderIntent("AAA", Side.BUY, shares=100),)} if buy else {}
                raw = run(snapshot, scope, facts, coverage, policy, Strategy(orders), days=days, observers=(reader,),
                          opening_reset=reset, calendar_binding=calendar)
                account, close = raw.final_account_state, raw.account_snapshots[-1]
                tax_input = NS(snapshot=snapshot, binding_scope=scope, policy=policy, logical_start=None, logical_end=None)
                receipt = val.e1.tax_episode_receipt(tax_input, raw)
                declaration = policy.declarations[0]
                self.assertEqual(account.record_positions[declaration.record_operation_id], 100 if buy else 0)
                self.assertEqual(close.date, days[-1])
                self.assertEqual(max(update.trading_date for update in reader.updates), days[-1])
                self.assertFalse(policy.tax_state.ledger.receipts)
                self.assertNotIn(declaration.payment_operation_id, account.processed_action_operations)
                self.assertEqual(close.receivables_value, 50 if last == 2 else 0)
                marked = NS(execution=NS(final_nav=close.nav), terminal_components=(
                    ("receivables", close.receivables_value), ("liabilities", -close.cash_book.liability_value)))
                issues = val.e1.terminal_cash_issues(tax_input, raw)
                score = val._score_tax_mark(marked, receipt, policy.tax_state, 4000, terminal_cash_issues=issues)
                if last == 1 and buy:
                    self.assertEqual(issues, (val.e1.TerminalCashIssue(
                        declaration.event.event_id, "AAA", 100, "terminal_pre_ex_cash_unreconciled"),))
                    self.assertEqual(receipt.required_reserve_cents, 1000)
                    self.assertEqual(close.nav, 3999)
                    self.assertIsNone(score)
                else:
                    self.assertEqual(issues, ())
                    self.assertEqual(score, close.nav / 4000 - 1)
                if last == 2:
                    key = declaration.receivable_operation_id
                    booked = account.cash_receivables[key]
                    for book, reason in (({}, "terminal_cash_receivable_missing"),
                                         ({key: replace(booked, amount=49, gross_amount=49)},
                                          "terminal_cash_receivable_mismatch")):
                        bad = replace(raw, final_account_state=replace(account, cash_receivables=book))
                        issues = val.e1.terminal_cash_issues(tax_input, bad)
                        self.assertEqual(tuple(issue.reason for issue in issues), (reason,))
                        self.assertIsNone(val._score_tax_mark(marked, receipt, policy.tax_state, 4000,
                                                              terminal_cash_issues=issues))

    def test_terminal_evidence_handoff_is_validation_opt_in(self):
        from backtest.cnn_adapter import portfolio_collector

        tax, raw, result, receipt = object(), object(), object(), object()
        episode = NS(tax=tax, rows=object(), market=object(), collector_spec=NS(initial_nav=4000))
        diagnostic = (val.e1.TerminalCashIssue("dividend:7", "AAA", 100, "terminal_pre_ex_cash_unreconciled"),)
        with (patch.object(val.e1, "preflight_all_episodes"),
              patch.object(val.e1, "statutory_account_runner", return_value=NS(result=raw)),
              patch.object(portfolio_collector, "evaluate_bound_episode", return_value=result),
              patch.object(val.e1, "tax_episode_receipt", return_value=receipt),
              patch.object(val.e1, "terminal_cash_issues", return_value=diagnostic) as inspect):
            self.assertEqual(val.e1.evaluate_arm(object(), (episode,), chunk_windows=1), ((result, receipt),))
            inspect.assert_not_called()
            self.assertEqual(val.e1.evaluate_arm(object(), (episode,), chunk_windows=1,
                                                 include_terminal_cash_issues=True), ((result, receipt, diagnostic),))
            inspect.assert_called_once_with(tax, raw)

    def test_retains_known_booked_liability_and_funding_status(self):
        from backtest_core.contracts.cash import CashOperationKind
        from backtest_core.ext.ashare_ca.tax_exec.tax_execution import OWNER

        group = ("g", "UNDERFUNDED", "10.00", 1000, 1000)
        record = NS(accepted=True, operation=NS(owner=OWNER, liability_id="g", amount=10.,
                    kind=CashOperationKind.RECOGNIZE_LIABILITY))
        state = NS(cash_records=(record,))
        result = NS(execution=NS(final_nav=1_010_000), terminal_components=(("liabilities", -10.),))
        tax = NS(tax_cash_status="UNDERFUNDED", shortfall_cents=500, tax_groups=(group,),
                 required_reserve_cents=1000, tax_cash_issues="none")
        self.assertAlmostEqual(val._score_tax_mark(result, tax, state, 1_000_000), .01)
        for changes in ({"tax_cash_status": "UNRESOLVED"}, {"shortfall_cents": None},
                        {"shortfall_cents": 0}, {"tax_cash_issues": "core_liability_precision_mismatch"},
                        {"tax_groups": (("g", "UNRESOLVED", None, None, 1000),)}):
            unknown = NS(**(vars(tax) | changes))
            self.assertIsNone(val._score_tax_mark(result, unknown, state, 1_000_000))
        self.assertIsNone(val._score_tax_mark(result, tax, NS(cash_records=()), 1_000_000))
        result.terminal_components = (("liabilities", -9.),)
        self.assertIsNone(val._score_tax_mark(result, tax, state, 1_000_000))

    def test_cuda_launcher_environment_is_required_without_probing_cuda(self):
        with (patch.dict(val.os.environ, {"CUBLAS_WORKSPACE_CONFIG": "wrong"}),
              patch.object(torch.cuda, "is_available", side_effect=AssertionError("no CUDA probe")),
              self.assertRaisesRegex(ValueError, "launcher")):
            val._require_cuda_runtime()
