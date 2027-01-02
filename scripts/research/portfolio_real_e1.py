"""Explicitly authorized F3 real-market portfolio learning runner.

Importing this module never reads run assets or executes an account. The CLI accepts
only a SHA-pinned main authorization and explicit source, market and tax contracts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any, Literal

F3_SPLITS = {
    "train": ("2020-10-01", "2021-03-31"),
    "validation": ("2021-04-01", "2021-09-30"),
    "test": ("2021-10-01", "2022-03-31"),
}
SUPPORTED_ARMS = ("A", "B", "C")
PHASE_RUNTIME_SCHEMA = "e1_phase_local_runtime_v2"
E1_RECEIPT_SCHEMA = "real_portfolio_e1_receipt_v2"
UpdatePhaseCallback = Callable[[Literal['update_entered', 'update_returned'], str, str], None]


@dataclass(frozen=True)
class E1RunSpec:
    source_path: str
    common_checkpoint: str
    output_dir: str
    common_init_identity: str
    seed: int = 42
    initial_nav: float = 1_000_000.0
    chunk_windows: int = 128
    max_decisions: int = 252
    training_batches_per_arm: int = 1
    common_init_receipt: str | None = None
    config_path: str | None = None
    checkpoint_sha256: str | None = None
    config_sha256: str | None = None
    model_config: dict[str, Any] | None = None
    runtime: dict[str, Any] | None = None
    device: str = 'cpu'

    def __post_init__(self) -> None:
        if type(self.device) is not str or re.fullmatch(r'cpu|cuda:(0|[1-9][0-9]*)', self.device) is None:
            raise ValueError('device must be cpu or an explicit canonical cuda:N selector')
        for name in ("source_path", "common_checkpoint", "output_dir", "common_init_identity"):
            value = getattr(self, name)
            if (type(value) is not str or not value.strip() or any(c in value for c in "*?")
                    or name != "common_init_identity" and value.lower().replace("\\", "/").split("/")[-1].startswith("latest")):
                raise ValueError(f"{name} must be an explicit nonempty identity/path")
        if type(self.seed) is not int or self.seed < 0 or self.seed >= 2**63-8:
            raise ValueError("seed must be a nonnegative bounded integer")
        if type(self.initial_nav) not in (int, float) or not isfinite(self.initial_nav) or self.initial_nav <= 0:
            raise ValueError("initial NAV must be positive")
        if type(self.chunk_windows) is not int or self.chunk_windows <= 0:
            raise ValueError("chunk_windows must be positive")
        if type(self.max_decisions) is not int or self.max_decisions < 1:
            raise ValueError("max_decisions must be positive")
        if type(self.training_batches_per_arm) is not int or self.training_batches_per_arm != 1:
            raise ValueError("the authorized protocol binds one four-episode batch per A/B arm")
        bound = (self.common_init_receipt, self.config_path, self.checkpoint_sha256,
                 self.config_sha256, self.model_config)
        if any(value is not None for value in bound):
            if (any(type(value) is not str or not value.strip() for value in bound[:2])
                    or any(type(value) is not str or len(value) != 64
                           or any(char not in "0123456789abcdef" for char in value) for value in bound[2:4])
                    or type(self.model_config) is not dict):
                raise ValueError("accepted commoninit receipt, config/checkpoint SHA256 and model config are required together")
        if self.runtime is not None and type(self.runtime) is not dict:
            raise TypeError("runtime assembly contract must be an explicit JSON object")
        if self.runtime is not None:
            required = {"schema", "authorization", "source", "market", "tax", "accounts"}
            if set(self.runtime) != required or self.runtime["schema"] != PHASE_RUNTIME_SCHEMA:
                raise ValueError("runtime requires the explicit phase-local v2 schema and exact fields")
            authorization = self.runtime["authorization"]
            if type(authorization) is not dict or set(authorization) != {
                    "path", "sha256", "authorization_id", "run_spec_sha256"}:
                raise ValueError("explicit pinned main authorization fields required")
            if (type(authorization["path"]) is not str or not authorization["path"].strip()
                    or type(authorization["authorization_id"]) is not str
                    or not authorization["authorization_id"].strip()):
                raise ValueError("authorization path and id must be explicit nonempty strings")
            for key in ("sha256", "run_spec_sha256"):
                digest = authorization[key]
                if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError(f"authorization {key} must be lowercase SHA256")
            _validate_phase_runtime(self.runtime)


def _validate_phase_runtime(runtime: dict[str, Any]) -> None:
    source, tax = runtime["source"], runtime["tax"]
    if type(source) is not dict or set(source) != {
            "exclude_codes", "excluded_codes_path", "inventory_limits", "projection_limits",
            "inventory_refs", "metadata_io_limit"}:
        raise ValueError("source assembly contract fields differ")
    refs = source["inventory_refs"]
    if (type(refs) is not dict or set(refs) != set(F3_SPLITS)
            or any(type(ref) is not str or not ref.strip() for ref in refs.values())
            or len({os.path.normcase(os.path.abspath(ref)) for ref in refs.values()}) != 3):
        raise ValueError("three independent explicit phase inventory references required")
    if type(tax) is not dict or set(tax) != {
            "snapshot_root", "manifest_path", "manifest_sha256", "calendar_binding", "next_execution_days"}:
        raise ValueError("tax assembly contract fields differ")
    digest = tax["manifest_sha256"]
    if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("corporate-action manifest identity must be lowercase SHA256")
    for field in ("market", "accounts"):
        if type(runtime[field]) is not dict or set(runtime[field]) != set(F3_SPLITS):
            raise ValueError(f"{field} requires exactly the three explicit F3 phase keys")
    for split, logical_period in F3_SPLITS.items():
        market, accounts = runtime["market"][split], runtime["accounts"][split]
        if type(market) is not dict or set(market) != {
                "benchmark_path", "benchmark_sha256", "db_path", "raw_path", "st_policy",
                "quantity_rules", "commission", "input_identity"}:
            raise ValueError("phase market assembly contract fields differ")
        identity = market["input_identity"]
        if (type(identity) is not dict or identity.get("split") != split
                or identity.get("logical_period") != list(logical_period)):
            raise ValueError("phase market identity must bind its F3 split and logical period")
        codes = identity.get("codes")
        if (type(codes) is not list or not codes or any(type(c) is not str or not c for c in codes)
                or codes != sorted(set(codes))):
            raise ValueError("phase market codes must be unique sorted nonempty string identities")
        digest = market["benchmark_sha256"]
        if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("market benchmark_sha256 must be lowercase SHA256")
        if market["st_policy"] not in ("roster", "strict"):
            raise ValueError("explicit raw execution state policy required")
        _validate_phase_accounts(accounts, split, codes)


def _validate_phase_accounts(accounts: Any, split: str, codes: list[str]) -> None:
    account_fields = {"split", "account_id", "provenance_id", "facts_path", "openings", "coverage",
                      "settlement_source", "observer_clock_source"}
    opening_fields = {"code", "opening_id", "lots", "quantity_complete", "tax_history_clean", "source_id"}
    lot_fields = {"lot_id", "acquired_settlement_date", "admitted_shares", "remaining_shares", "source_id"}
    coverage_fields = {"source_id", "ca_events_complete", "quantity_facts_complete"}
    if type(accounts) is not list or len(accounts) != 4:
        raise ValueError("each phase requires exactly four explicit account contracts")
    for account in accounts:
        if type(account) is not dict or set(account) != account_fields or account["split"] != split:
            raise ValueError("each account must explicitly bind its phase and exact input fields")
        if type(account["openings"]) is not list or not account["openings"]:
            raise ValueError("account opening inventory must be an explicit nonempty list")
        if any(type(item) is not dict or set(item) != opening_fields
               or type(item["lots"]) is not list
               or any(type(lot) is not dict or set(lot) != lot_fields for lot in item["lots"])
               for item in account["openings"]):
            raise ValueError("opening positions/lots must match the tax ledger wire schema")
        if type(account["coverage"]) is not dict or set(account["coverage"]) != coverage_fields:
            raise ValueError("source coverage declarations must be explicit")
        if [item["code"] for item in account["openings"]] != codes:
            raise ValueError("phase opening codes must equal the complete ordered market codes")
    if len({item["account_id"] for item in accounts}) != 4:
        raise ValueError("four distinct account identities required per phase")


def load_run_spec(path: str | Path) -> E1RunSpec:
    """Read only the small explicit run contract; source/checkpoint are untouched."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return _run_spec_from_value(value)


def _run_spec_from_value(value: Any) -> E1RunSpec:
    if type(value) is not dict or set(value) - set(E1RunSpec.__dataclass_fields__):
        raise ValueError("run spec contains unsupported top-level fields")
    return E1RunSpec(**value)


def _authoritative_run_spec(file_spec: E1RunSpec, supplied_spec: E1RunSpec) -> E1RunSpec:
    if file_spec != supplied_spec:
        raise ValueError("supplied spec object differs from the validated run-spec file")
    return file_spec


def run_spec_authorization_digest(path: str | Path) -> str:
    """Hash business inputs while excluding both circular authorization hashes."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return _run_spec_authorization_digest_value(value)


def _run_spec_authorization_digest_value(value: Any) -> str:
    if type(value) is not dict:
        raise ValueError("run spec must be an explicit JSON object")
    runtime = value.get("runtime")
    authorization = runtime.get("authorization") if type(runtime) is dict else None
    if type(authorization) is not dict or set(authorization) != {
            "path", "sha256", "authorization_id", "run_spec_sha256"}:
        raise ValueError("run spec authorization fields must be explicit and exact")
    if (type(authorization["path"]) is not str or not authorization["path"].strip()
            or type(authorization["authorization_id"]) is not str
            or not authorization["authorization_id"].strip()):
        raise ValueError("run spec is missing its explicit authorization object")
    for key in ("sha256", "run_spec_sha256"):
        digest = authorization[key]
        if digest is not None and (type(digest) is not str or len(digest) != 64
                                   or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError(f"authorization {key} must be lowercase SHA256 or null during assembly")
    canonical = dict(value)
    canonical_runtime = dict(runtime)
    canonical_authorization = dict(authorization)
    canonical_authorization["sha256"] = None
    canonical_authorization["run_spec_sha256"] = None
    canonical_runtime["authorization"] = canonical_authorization
    canonical["runtime"] = canonical_runtime
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def require_authorization_spec_binding(grant: Mapping[str, Any], computed_digest: str,
                                       declared_digest: str) -> None:
    """Require both the spec declaration and the unchanged GO to bind this input digest."""
    if (type(grant) is not dict or grant.get("run_spec_sha256") != computed_digest
            or declared_digest != computed_digest):
        raise ValueError("main authorization does not bind this exact run-spec digest")


def load_common_encoder(spec: E1RunSpec) -> tuple[Any, dict[str, Any]]:
    """Load only a SHA-pinned, completed commoninit checkpoint and its model config."""
    if any(value is None for value in (spec.common_init_receipt, spec.config_path,
                                       spec.checkpoint_sha256, spec.config_sha256, spec.model_config)):
        raise ValueError("execution requires an accepted commoninit receipt and pinned config/checkpoint")
    assert spec.common_init_receipt is not None and spec.config_path is not None
    assert spec.checkpoint_sha256 is not None and spec.config_sha256 is not None
    assert spec.model_config is not None
    receipt_path, config_path, checkpoint_path = map(Path, (
        spec.common_init_receipt, spec.config_path, spec.common_checkpoint))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (type(receipt) is not dict or receipt.get("status") not in ("completed", "accepted")
            or receipt.get("common_init_identity") != spec.common_init_identity
            or receipt.get("checkpoint_sha256") != spec.checkpoint_sha256
            or receipt.get("config_sha256") != spec.config_sha256):
        raise ValueError("commoninit receipt is incomplete or does not bind this run identity")
    for path, expected in ((config_path, spec.config_sha256), (checkpoint_path, spec.checkpoint_sha256)):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"pinned commoninit asset SHA256 mismatch: {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_values = config.get("CNNTransformerConfig") if type(config) is dict else None
    if type(model_values) is not dict:
        raise TypeError("accepted config must contain an explicit CNNTransformerConfig object")
    if model_values != spec.model_config or model_values.get("featurenum") != 80 or model_values.get("seq_len") != 60:
        raise ValueError("accepted F80/T60 model config differs from the explicit run spec")
    from models.cnn_transformer.config import ModelConfig
    from models.cnn_transformer.model import CNNTransformer
    from training.checkpoint import extract_state_dict, load_checkpoint

    encoder = CNNTransformer(ModelConfig(**model_values)).cpu().float()
    payload = load_checkpoint(str(checkpoint_path), map_location="cpu")
    state = extract_state_dict(payload)
    if not isinstance(state, Mapping):
        raise TypeError("commoninit checkpoint must contain its model state dictionary")
    encoder.load_state_dict(state, strict=True)
    encoder.eval()
    return encoder, config


def f3_interval(split: str) -> tuple[date, date]:
    try:
        start, end = F3_SPLITS[split]
    except KeyError as exc:
        raise ValueError(f"unknown F3 split: {split}") from exc
    return date.fromisoformat(start), date.fromisoformat(end)


def resolve_f3_execution_calendar(calendar: Sequence[date], start: date, end: date
                                  ) -> tuple[tuple[date, ...], tuple[date, date], tuple[date, ...]]:
    """Keep the logical F3 period while deriving its benchmark trading schedule."""
    from scripts.research.walkforward_actions import build_execution_calendar

    if type(start) is not date or type(end) is not date or start > end:
        raise ValueError("logical F3 interval must be ordered dates")
    execution = tuple(build_execution_calendar(calendar, signal_start=start, signal_end=end, buffer_days=0))
    main_days = execution[1:]
    if not main_days:
        raise ValueError("benchmark calendar has no trading date in the logical F3 interval")
    return execution, (main_days[0], main_days[-1]), main_days[:-1]


def build_owned_split(source_path: str, split: str, *, episode_id: str, cfg: Any,
                      inventory_limits: Any, projection_limits: Any, inventory_ref: str,
                      metadata_io_limit: int = 64 * 1024**2,
                      execution_interval: tuple[date, date] | None = None) -> Any:
    """Explicit RUN-time wrapper around the accepted past-only label-free producer."""
    from data.portfolio_episode_inputs import EpisodeSpec
    from data.portfolio_episode_source import build_episode_source, plan_episode_source

    start, end = f3_interval(split) if execution_interval is None else execution_interval
    if str(Path(cfg.parquet_path)) != str(Path(source_path)):
        raise ValueError("source config and explicit source path differ")
    episode = EpisodeSpec(episode_id, start.isoformat(), end.isoformat())
    plan = plan_episode_source(source_path, cfg, episode, inventory_limits,
                               metadata_io_limit=metadata_io_limit)
    return build_episode_source(plan, cfg, episode, inventory_ref=inventory_ref,
        projection_limits=projection_limits, metadata_io_limit=metadata_io_limit)


def assemble_bound_market(runtime: dict[str, Any], split: str) -> Any:
    """Bind logical F3 dates to the benchmark's actual in-window trading dates."""
    import pyarrow.parquet as pq
    from backtest_core.contracts.config import CostConfig
    from backtest_core.ext.ashare_ca.ashare_io.raw_execution_states import RawExecutionStateLookup
    from backtest_core.ext.ashare_ca.ashare_io.raw_market_provider import CnnRawMarketDataProvider
    from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import load_corporate_action_snapshot

    from backtest.cnn_adapter.historical_costs import build_cost_resolver
    from backtest.cnn_adapter.portfolio_market_binding import bind_episode_market
    from backtest.cnn_adapter.quantity_rules import MappingQuantityRuleResolver, QuantityRule
    from scripts.research.walkforward_actions import load_action_bundle

    start, end = f3_interval(split)
    market = runtime["market"][split]
    benchmark_path, db_path, raw_path = map(Path, (market["benchmark_path"], market["db_path"], market["raw_path"]))
    if hashlib.sha256(benchmark_path.read_bytes()).hexdigest() != market["benchmark_sha256"]:
        raise ValueError("HS300 benchmark asset SHA256 mismatch")
    closes = {}
    for row in pq.read_table(benchmark_path, columns=["kline_time", "close"]).to_pylist():
        day = row["kline_time"].date()
        if day <= end:
            if day in closes:
                raise ValueError("duplicate HS300 benchmark date")
            closes[day.isoformat()] = float(row["close"])
    calendar = tuple(sorted(date.fromisoformat(value) for value in closes))
    execution_calendar, (execution_start, execution_end), decisions = resolve_f3_execution_calendar(
        calendar, start, end)
    codes = tuple(market["input_identity"]["codes"])
    if not codes or len(codes) != len(set(codes)) or any(type(code) is not str or not code for code in codes):
        raise ValueError("market identity must bind the exact unique episode code universe")
    actions_bundle = load_action_bundle(db_path=db_path, raw_dir=raw_path, codes=codes,
        start=execution_calendar[0], end=execution_end, include_corporate_actions=False)
    tax_config = runtime["tax"]
    ca_snapshot = load_corporate_action_snapshot(tax_config["snapshot_root"],
        manifest_path=tax_config["manifest_path"], expected_manifest_sha256=tax_config["manifest_sha256"])
    states = RawExecutionStateLookup(raw_path, calendar=execution_calendar, roster=actions_bundle.roster,
                                     st_policy=market["st_policy"], ex_references=actions_bundle.ex_references)
    action_dates = frozenset((item.instrument_id, item.event.ex_date) for item in ca_snapshot.descriptors
                             if item.event is not None and item.event.ex_date is not None)
    provider = CnnRawMarketDataProvider(raw_path, signal_start=execution_start, signal_end=execution_end,
                                         execution_end=execution_end,
                                         corporate_action_dates=action_dates, verified_states=states)
    quantity_rules = {}
    for prefix, entries in market["quantity_rules"].items():
        rules = tuple(QuantityRule(item["minimum"], item["step"], item["maximum"], item["source_id"],
            date.fromisoformat(item["effective_from"]), date.fromisoformat(item["effective_through"])) for item in entries)
        if len(rules) != 1:
            raise ValueError("each explicit quantity prefix must bind one date-bounded rule per F3 episode")
        rule = rules[0]
        quantity_rules[prefix] = (rule.effective_from, rule.effective_through, rule)
    quantity = MappingQuantityRuleResolver(quantity_rules)
    costs = build_cost_resolver(commission=CostConfig(**dict(market["commission"])))
    identity = {**market["input_identity"], "market_scope": "shared_F3_split", "split": split,
                "logical_period": [start.isoformat(), end.isoformat()],
                "execution_period": [execution_start.isoformat(), execution_end.isoformat()],
                "t1_anchor": execution_calendar[0].isoformat(),
                "benchmark_sha256": market["benchmark_sha256"],
                "db_path": str(db_path.resolve()), "raw_path": str(raw_path.resolve()),
                "corporate_action_manifest_sha256": ca_snapshot.manifest_sha256,
                "corporate_action_files_sha256": dict(ca_snapshot.file_sha256),
                "codes": list(codes),
                "codes_sha256": hashlib.sha256(json.dumps(codes, separators=(",", ":")).encode()).hexdigest()}
    return bind_episode_market(provider, states, ca_snapshot.provider, execution_calendar, closes,
        main_start=execution_start, main_end=execution_end, decision_dates=decisions, quantity_resolver=quantity,
        cost_resolver=costs, input_identity=identity)


def assemble_tax_account(runtime: dict[str, Any], account: dict[str, Any], market: Any,
                         codes: Sequence[str]) -> TaxAccountInputs:
    """Construct one fresh public tax account from explicitly pinned JSON facts."""
    from zoneinfo import ZoneInfo

    from backtest_core.contracts.cash_policy import CashPhase
    from backtest_core.contracts.config import CostConfig, ExecutionConfig, PortfolioConfig
    from backtest_core.contracts.enums import ExecutionMode
    from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import load_corporate_action_snapshot
    from backtest_core.ext.ashare_ca.ca_core.tax_binding import BindingScope, CashSourceFact
    from backtest_core.ext.ashare_ca.ca_core.tax_delegation import SourceCoverage, build_tax_delegation_plan
    from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import StatutoryTaxCashPolicy
    from backtest_core.ext.ashare_ca.tax_exec.tax_execution import TaxExecutionState
    from backtest_core.ext.ashare_ca.tax_ledger.contracts import OpeningPosition, TaxLot

    account_id = account["account_id"]
    scope = BindingScope(account_id, market.run_id, market.main_start, market.main_end,
                         account["provenance_id"])
    tax_config = runtime["tax"]
    snapshot = load_corporate_action_snapshot(tax_config["snapshot_root"],
        manifest_path=tax_config["manifest_path"], expected_manifest_sha256=tax_config["manifest_sha256"])
    fact_rows = json.loads(Path(account["facts_path"]).read_text(encoding="utf-8"))
    facts = tuple(CashSourceFact(scope=scope, event_id=item["event_id"], instrument_id=item["instrument_id"],
        source_table=item["source_table"], file_sha256=item["file_sha256"], row_sha256=item["row_sha256"],
        original_gross=None if item.get("original_gross") is None else Decimal(item["original_gross"]),
        gross_source=item.get("gross_source"), implementation_confirmed=item.get("implementation_confirmed"),
        implementation_source=item.get("implementation_source"),
        known_asof=None if item.get("known_asof") is None else datetime.fromisoformat(item["known_asof"]),
        availability_source=item.get("availability_source")) for item in fact_rows)
    plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
    openings = []
    for item in account["openings"]:
        lots = tuple(TaxLot(account_id, item["code"], lot["lot_id"],
            None if lot.get("acquired_settlement_date") is None else date.fromisoformat(lot["acquired_settlement_date"]),
            lot["admitted_shares"], lot["remaining_shares"], lot.get("source_id")) for lot in item["lots"])
        openings.append(OpeningPosition(account_id, item["code"], item["opening_id"], lots,
            item["quantity_complete"], item["tax_history_clean"], item.get("source_id")))
    split = json.loads(market.input_identity)["split"]
    if account["split"] != split or tuple(item.code for item in openings) != tuple(codes):
        raise ValueError("tax opening rows must explicitly cover the full episode universe")
    baseline = date.fromordinal(market.main_start.toordinal()-1)
    calendar_binding = tax_config.get("calendar_binding")
    if calendar_binding is not None:
        from backtest_core.ext.ashare_ca.tax_ledger.contracts import CalendarBinding
        calendar_binding = CalendarBinding(**{**calendar_binding,
            "source_references": tuple(calendar_binding["source_references"])})
    state = TaxExecutionState.open(baseline, tuple(openings), calendar_binding=calendar_binding)
    coverage_value = account["coverage"]
    coverage = SourceCoverage(scope, coverage_value["source_id"], coverage_value["ca_events_complete"],
                              coverage_value["quantity_facts_complete"])
    timezone = ZoneInfo("Asia/Shanghai")

    def phase_clock(context):
        if context.buy_preview is not None:
            return context.buy_preview.execution_time
        if context.trades:
            return max(trade.execution_time for trade in context.trades)
        hour = 9 if context.phase == CashPhase.BEFORE_OPEN_ORDERS else (
            16 if context.phase == CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS else 15)
        return datetime.combine(context.trading_date, time(hour), timezone)

    observer_days, observer_cache = {}, {}
    def observer_cutoff(update):
        if update.event_id in observer_cache:
            return observer_cache[update.event_id]
        if update.trade is not None:
            result = update.trade.execution_time
        elif update.cash_operation is not None:
            phase = update.cash_operation.phase
            hour = 9 if phase in ("before_open_orders", "before_buy_commit") else (
                16 if phase == "after_all_fills_and_terminal_actions" else 15)
            minute = 30 if phase == "before_buy_commit" else 0
            result = datetime.combine(update.trading_date, time(hour, minute), timezone)
        elif getattr(update.phase, "value", str(update.phase)) == "snapshot":
            count = observer_days.get(update.trading_date, 0)
            observer_days[update.trading_date] = count + 1
            result = datetime.combine(update.trading_date, time(9 if count == 0 else 16), timezone)
        else:
            result = datetime.combine(update.trading_date, time(9, 30) if update.attempt_id else time(15), timezone)
        observer_cache[update.event_id] = result
        return result

    next_days = tuple(date.fromisoformat(value) for value in runtime["tax"]["next_execution_days"])
    def next_execution_day(day):
        candidate = next((candidate for candidate in next_days if candidate > day), None)
        if candidate is None:
            raise ValueError("explicit future execution calendar is missing after this episode")
        return candidate

    policy = StatutoryTaxCashPolicy(state, account_id=account_id, declarations=plan.binding.declarations,
        phase_clock=phase_clock, settlement_day=lambda trade: trade.execution_time.date(),
        settlement_source=account["settlement_source"], next_execution_day=next_execution_day,
        guard_records=plan.guard_records, source_coverage_id=coverage.source_id,
        ca_source_complete=coverage.ca_events_complete, quantity_source_complete=coverage.quantity_facts_complete)
    logical_start, logical_end = f3_interval(json.loads(market.input_identity)["split"])
    return TaxAccountInputs(snapshot, scope, facts, coverage, policy, observer_cutoff,
        account["observer_clock_source"], ExecutionConfig(execution_mode=ExecutionMode.T1_OPEN, final_liquidation="mark"),
        PortfolioConfig(), CostConfig(**runtime["market"][split]["commission"]), calendar_binding,
        engine_kwargs=(("signal_timezone", timezone),),
        logical_start=logical_start, logical_end=logical_end)


def execute_run_spec(spec: E1RunSpec, *, spec_path: str | Path,
                     phase_callback: UpdatePhaseCallback | None = None) -> dict[str, Any]:
    """Authorize and execute the fixed F3 A/B/C protocol with optional A/B update events.

    See run_training_batch for event semantics. Training receipts are written after
    the arm returns, outside the update events.
    """
    spec_value = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    file_spec = _run_spec_from_value(spec_value)
    spec = _authoritative_run_spec(file_spec, spec)
    if spec.runtime is None or spec.model_config is None:
        raise ValueError("execution requires the complete runtime assembly contract")
    runtime = spec.runtime
    authorization = runtime["authorization"]
    computed_spec_digest = _run_spec_authorization_digest_value(spec_value)
    if authorization["run_spec_sha256"] != computed_spec_digest:
        raise ValueError("run spec declaration does not match its canonical business-input digest")
    auth_path = Path(authorization["path"])
    auth_bytes = auth_path.read_bytes()
    if hashlib.sha256(auth_bytes).hexdigest() != authorization["sha256"]:
        raise ValueError("main run authorization SHA256 mismatch")
    grant = json.loads(auth_bytes)
    require_authorization_spec_binding(grant, computed_spec_digest, authorization["run_spec_sha256"])
    if (grant.get("decision") != "GO" or grant.get("authorization_id") != authorization["authorization_id"]
            or grant.get("common_init_identity") != spec.common_init_identity
            or grant.get("checkpoint_sha256") != spec.checkpoint_sha256
            or grant.get("config_sha256") != spec.config_sha256):
        raise ValueError("main authorization does not grant this commoninit/checkpoint/config")
    from backtest.cnn_adapter.portfolio_collector import CollectorSpec
    from data.source_inventory import InventoryLimits, LabelFreeInventoryConfig

    if not Path(spec.output_dir).is_dir():
        raise FileNotFoundError("explicit E1 receipt directory must already exist")
    source_cfg = runtime["source"]
    accounts = {split: tuple(runtime["accounts"][split]) for split in F3_SPLITS}
    markets = {split: assemble_bound_market(runtime, split) for split in F3_SPLITS}
    if any(len(market.decision_dates) > spec.max_decisions for market in markets.values()):
        raise ValueError("F3 decision count exceeds the bound learner schedule")
    tax_accounts = {
        (split, arm): tuple(assemble_tax_account(runtime, account, markets[split],
                            tuple(runtime["market"][split]["input_identity"]["codes"]))
                            for account in accounts[split])
        for split in F3_SPLITS for arm in SUPPORTED_ARMS
    }
    preflight_all_episodes(tuple(tax for group in tax_accounts.values() for tax in group))
    policies, updaters, _config = build_accepted_common_arms(spec)
    receipt_hashes = {}
    for split in F3_SPLITS:
        f3_interval(split)
        cfg = LabelFreeInventoryConfig(spec.source_path, markets[split].main_start.isoformat(),
            markets[split].main_end.isoformat(),
            exclude_codes=source_cfg["exclude_codes"], excluded_codes_path=source_cfg.get("excluded_codes_path"))
        inventory = InventoryLimits(**source_cfg["inventory_limits"])
        projection = InventoryLimits(**source_cfg["projection_limits"])
        source = build_owned_split(spec.source_path, split, episode_id=f"F3-{split}", cfg=cfg,
            inventory_limits=inventory, projection_limits=projection,
            inventory_ref=source_cfg["inventory_refs"][split],
            metadata_io_limit=source_cfg["metadata_io_limit"],
            execution_interval=(markets[split].main_start, markets[split].main_end))
        if source.rows.codes != tuple(runtime["market"][split]["input_identity"]["codes"]):
            raise ValueError("label-free source and market binding code universes differ")
        def episodes_for(arm: str, split_name: str = split, split_source: Any = source) -> tuple[E1Episode, ...]:
            return tuple(E1Episode(CollectorSpec(f"F3-{split_name}-{arm}-{slot}",
                tuple(day.isoformat() for day in markets[split_name].decision_dates),
                markets[split_name].main_end.isoformat(), spec.initial_nav, slot, spec.seed, 0),
                split_source.rows, markets[split_name], tax_accounts[split_name, arm][slot])
                for slot in range(len(accounts[split_name])))

        for arm in SUPPORTED_ARMS:
            if split == "train" and arm in ("A", "B"):
                continue
            if split == "validation" or split == "test":
                episode_group = episodes_for(arm)
                result = evaluate_arm(policies[arm], episode_group, chunk_windows=spec.chunk_windows, device=spec.device)
                receipt_hashes[f"{split}-{arm}"] = write_run_receipt(
                    Path(spec.output_dir) / f"{split}-{arm}.json", spec, split=split, arm=arm,
                    source=source, market=markets[split], episodes=result)
        if split == "train":
            for arm in ("A", "B"):
                training, updates = run_training_arm(updaters[arm],
                    ((f"F3-train-{arm}", episodes_for(arm)),), spec=spec, phase_callback=phase_callback)
                receipt_hashes[f"train-{arm}"] = write_run_receipt(
                    Path(spec.output_dir) / f"train-{arm}.json", spec, split="train", arm=arm,
                    source=source, market=markets[split], episodes=training[0], update_receipts=updates)
    return receipt_hashes


def build_common_arm_policies(encoder: Any, actor: Any, critic: Any, spec: E1RunSpec, *,
                              loaded_identity: str) -> tuple[dict, dict]:
    """Clone one caller-loaded common checkpoint into A/B learners and zero-update C."""
    from copy import deepcopy

    from models.portfolio_policy import EncoderPolicy
    from training.portfolio_streaming import StreamingUpdater

    if loaded_identity != spec.common_init_identity:
        raise ValueError("loaded common checkpoint identity differs from the run spec")
    policies = {arm: EncoderPolicy(deepcopy(encoder), deepcopy(actor), arm="B" if arm == "C" else arm)
                for arm in SUPPORTED_ARMS}
    if spec.device != 'cpu':
        from training.portfolio_updater import execution_device

        device = execution_device(spec.device)
        for policy in policies.values():
            policy.to(device)
    updaters = {arm: StreamingUpdater(policies[arm], deepcopy(critic),
        init_identity=spec.common_init_identity, seed=spec.seed,
        chunk_windows=spec.chunk_windows, max_decisions=spec.max_decisions, device=spec.device) for arm in ("A", "B")}
    return policies, updaters


def build_accepted_common_arms(spec: E1RunSpec) -> tuple[dict, dict, dict[str, Any]]:
    """Load the pinned supervised encoder, then seed one shared actor/critic initializer."""
    import torch

    encoder, config = load_common_encoder(spec)
    from models.portfolio_policy import PortfolioActor
    from training.portfolio_updater import ValueCritic

    torch.manual_seed(spec.seed)
    actor = PortfolioActor(encoder.config.d_model, 7, 2).cpu().float()
    critic = ValueCritic(encoder.config.d_model, 2).cpu().float()
    policies, updaters = build_common_arm_policies(encoder, actor, critic, spec,
                                                   loaded_identity=spec.common_init_identity)
    return policies, updaters, config


@dataclass(frozen=True)
class TaxAccountInputs:
    """One fresh account's explicit inputs for exactly one statutory tax run."""
    snapshot: Any
    binding_scope: Any
    source_facts: Sequence[Any]
    source_coverage: Any
    policy: Any
    observer_cutoff: Callable[[Any], datetime]
    observer_clock_source: str
    execution_config: Any
    portfolio_config: Any
    cost_config: Any
    calendar_binding: Any = None
    engine_kwargs: tuple[tuple[str, Any], ...] = ()
    logical_start: date | None = None
    logical_end: date | None = None

    def __post_init__(self) -> None:
        if type(self.engine_kwargs) is not tuple or any(
                type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str for pair in self.engine_kwargs):
            raise TypeError("immutable named tax-engine kwargs required")
        keys = tuple(key for key, _value in self.engine_kwargs)
        if len(set(keys)) != len(keys) or "signal_timezone" not in keys:
            raise ValueError("unique tax-engine kwargs and explicit signal timezone required")
        if (self.logical_start is None) != (self.logical_end is None):
            raise ValueError("logical period requires both start and end dates")
        if self.logical_start is not None and (
                type(self.logical_start) is not date or type(self.logical_end) is not date
                or self.logical_start > self.logical_end
                or self.logical_start > self.binding_scope.window_start
                or self.logical_end < self.binding_scope.window_end):
            raise ValueError("logical period must contain the actual tax execution window")
        object.__setattr__(self, "source_facts", tuple(self.source_facts))


@dataclass(frozen=True)
class E1Episode:
    collector_spec: Any
    rows: Any
    market: Any
    tax: TaxAccountInputs

    def __post_init__(self) -> None:
        market_identity = json.loads(self.market.input_identity)
        split = market_identity.get("split")
        if (split not in F3_SPLITS or self.rows.spec.episode_id != f"F3-{split}"
                or market_identity.get("logical_period") != list(F3_SPLITS[split])
                or list(self.rows.codes) != market_identity.get("codes")
                or self.market.codes != frozenset(self.rows.codes)):
            raise ValueError("episode phase, owned rows and ordered market codes must match")
        opening_codes = tuple(item.code for item in self.tax.policy.tax_state.ledger.openings)
        if opening_codes != tuple(self.rows.codes):
            raise ValueError("tax opening ordered codes must match owned rows and market identity")
        if (self.rows.spec.start_date != self.market.main_start.isoformat()
                or self.rows.spec.end_date != self.market.main_end.isoformat()
                or market_identity.get("execution_period") != [self.market.main_start.isoformat(),
                                                                    self.market.main_end.isoformat()]
                or self.tax.logical_start is None or self.tax.logical_end is None
                or market_identity.get("logical_period") != [self.tax.logical_start.isoformat(),
                                                                self.tax.logical_end.isoformat()]
                or self.tax.binding_scope.period_id != self.market.run_id
                or (self.tax.binding_scope.window_start, self.tax.binding_scope.window_end)
                != (self.market.main_start, self.market.main_end)
                or self.collector_spec.dates != tuple(day.isoformat() for day in self.market.decision_dates)
                or self.collector_spec.terminal_date != self.market.main_end.isoformat()):
            raise ValueError("owned rows, tax scope, collector schedule and market binding must be identical")


@dataclass(frozen=True)
class TaxEpisodeReceipt:
    run_id: str
    main_end: str
    nav: float
    cash: float
    occupied_peak: int
    tax_cash_status: str
    tax_cash_issues: str
    required_reserve_cents: int | None
    shortfall_cents: int | None
    tax_groups: tuple[tuple[str, str, str | None, int | None, int | None], ...]
    pending_obligations: tuple[str, ...]
    formal_actual: bool = False
    logical_start: str | None = None
    logical_end: str | None = None
    execution_start: str | None = None
    execution_end: str | None = None


class StatutoryAccountRunner:
    """One invocation capture around the sole statutory CA/tax account pass."""
    def __init__(self, tax: TaxAccountInputs):
        self.tax = tax
        self.result: Any | None = None

    def __call__(self, *, bound_market, strategy, predecision_callback, observer, initial_cash):
        tax = self.tax
        from backtest_core.ext.ashare_ca.ca_core.tax_delegation import execution_calendar_sha256

        from backtest.cnn_adapter.tax_ca_runner import run_statutory_ca_backtest

        fixed = dict(tax.engine_kwargs)
        reserved = {"market_binding", "strategy", "predecision_callback", "observers", "dates", "market",
                    "run_id", "model_id", "signal_dates", "evaluation_end", "cost_config_resolver",
                    "signal_time_of_day", "initial_capital", "execution_config", "portfolio_config", "cost_config"}
        if reserved & fixed.keys():
            raise ValueError("engine kwargs cannot override tax-runner-owned bindings")
        # The bound runner owns the signal clock and uses the core's 15:00 default.
        self.result = run_statutory_ca_backtest(
            snapshot=tax.snapshot, binding_scope=tax.binding_scope, source_facts=tax.source_facts,
            source_coverage=tax.source_coverage, policy=tax.policy, dates=bound_market.calendar,
            expected_calendar_sha256=execution_calendar_sha256(bound_market.calendar),
            observer_cutoff=tax.observer_cutoff, observer_clock_source=tax.observer_clock_source,
            execution_config=tax.execution_config, portfolio_config=tax.portfolio_config,
            cost_config=tax.cost_config, observers=(observer,), calendar_binding=tax.calendar_binding,
            market_binding=bound_market, strategy=strategy, predecision_callback=predecision_callback,
            initial_capital=initial_cash, **fixed)
        return self.result


def statutory_account_runner(tax: TaxAccountInputs) -> StatutoryAccountRunner:
    """Create one runner capture; tax runner owns the sole CA context/account pass."""
    return StatutoryAccountRunner(tax)


def preflight_all_episodes(episodes: Sequence[Any]) -> None:
    """Reject reused or already-consumed account objects before any account runs."""
    if not episodes:
        raise ValueError("complete account episodes are required")
    policies = set()
    for item in episodes:
        tax = item if isinstance(item, TaxAccountInputs) else item.tax
        policy, state, scope = tax.policy, tax.policy.tax_state, tax.binding_scope
        if id(policy) in policies:
            raise ValueError("every episode requires a fresh, one-shot mutable tax policy")
        policies.add(id(policy))
        if (getattr(policy, "_state", None) is not state or policy._observer_active
                or policy._pending_close is not None or policy._receivables):
            raise ValueError("tax policy/state has already entered an account run")
        ledger = state.ledger
        if (state.groups or state.cash_records or state.pending_cash_operations or state.fact_inputs
                or state.pending_facts or ledger.fills or ledger.dividends or ledger.receipts
                or ledger.closes or ledger.allocations or ledger.obligations):
            raise ValueError("fresh episode tax state cannot contain prior account activity")
        if state.as_of != ledger.as_of_date or state.as_of >= scope.window_start:
            raise ValueError("pristine tax baseline cutoff must precede its account window")
        account = tax.binding_scope.account_id
        if {opening.account_id for opening in ledger.openings} != {account}:
            raise ValueError("tax openings must bind the episode's unique account")


def tax_episode_receipt(tax: TaxAccountInputs, result: Any) -> TaxEpisodeReceipt:
    """Copy compact end-of-run NAV, occupancy and obligation facts without losing scope."""
    if result is None or not result.account_snapshots:
        raise ValueError("the single statutory account run must return a terminal snapshot")
    state = tax.policy.tax_state
    provenance = result.provenance
    obligations = tuple(sorted(
        [item.obligation_id for item in state.ledger.obligations if item.status == "UNRESOLVED"]
        + [f"{item.group_id}:{item.status}" for item in state.groups if item.status != "PAID"]))
    groups = tuple((item.group_id, item.status,
                    None if item.unrounded_tax is None else str(item.unrounded_tax),
                    item.payable_cents, item.upper_cents) for item in state.groups)
    if provenance.get("formal_actual") != "false":
        raise ValueError("statutory runner must preserve its non-formal-actual scope")
    occupancy = int(provenance["occupancy_peak"])
    end_day = result.account_snapshots[-1].date
    if end_day != tax.binding_scope.window_end or not 0 <= occupancy <= 10:
        raise ValueError("unique bound E-date and actual ten-name occupancy proof required")
    logical_start = tax.logical_start or tax.binding_scope.window_start
    logical_end = tax.logical_end or tax.binding_scope.window_end
    return TaxEpisodeReceipt(result.run_id, result.account_snapshots[-1].date.isoformat(),
        float(result.account_snapshots[-1].nav), float(result.account_snapshots[-1].cash),
        occupancy, provenance["tax_cash_status"],
        provenance["tax_cash_issues"], state.required_reserve_cents, state.shortfall_cents,
        groups, obligations, logical_start=logical_start.isoformat(), logical_end=logical_end.isoformat(),
        execution_start=tax.binding_scope.window_start.isoformat(),
        execution_end=tax.binding_scope.window_end.isoformat())


def register_training_episodes(batch: Any, episodes: Sequence[E1Episode]) -> None:
    """Pre-register a full four-slot schedule before sampling begins."""
    from backtest.cnn_adapter.portfolio_collector import register_bound_episodes

    if len(episodes) != 4:
        raise ValueError("one LEARN batch requires exactly four complete account episodes")
    register_bound_episodes(batch, tuple((item.collector_spec, item.rows, item.market) for item in episodes))


def run_training_batch(updater: Any, batch_id: str, episodes: Sequence[E1Episode], *,
                       common_init_identity: str, retain_decision_inputs: bool = True,
                       phase_callback: UpdatePhaseCallback | None = None) -> tuple[tuple[Any, ...], Any]:
    """Collect four accounts, then consume one update.

    An optional callback receives (phase, arm, batch_id) synchronously just before
    the updater call and immediately after a successful Python return. The caller
    owns event persistence and can bracket receipt writes separately. Exceptions
    propagate from the callback and updater. A callback failure after the update
    returns leaves the update applied.
    """
    from backtest.cnn_adapter.portfolio_collector import collect_bound_episode

    arm = updater.policy.arm if updater.init_identity == common_init_identity else None
    if arm not in ("A", "B"):
        raise ValueError("A/B updater must bind the declared common initialization")
    if updater._updates >= 2:
        raise ValueError("released LEARN owner update allowance is exhausted")
    preflight_all_episodes(episodes)
    batch = updater.begin_batch(batch_id, role="training")
    register_training_episodes(batch, episodes)
    results = []
    for episode in episodes:
        account_runner = statutory_account_runner(episode.tax)
        collected = collect_bound_episode(updater.policy, episode.rows, episode.market,
            sampling_batch=batch, collector_spec=episode.collector_spec,
             account_runner=account_runner, retain_decision_inputs=retain_decision_inputs)
        results.append((collected, tax_episode_receipt(episode.tax, account_runner.result)))
    collected_results = tuple(results)
    if phase_callback is not None:
        phase_callback('update_entered', arm, batch_id)
    receipt = updater.update(batch)
    if phase_callback is not None:
        phase_callback('update_returned', arm, batch_id)
    return collected_results, receipt


def run_training_arm(updater: Any, batches: Sequence[tuple[str, Sequence[E1Episode]]], *,
                     spec: E1RunSpec, retain_decision_inputs: bool = True,
                     phase_callback: UpdatePhaseCallback | None = None) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Run one complete four-account batch with the optional batch update callback."""
    if len(batches) != spec.training_batches_per_arm:
        raise ValueError("exactly one registered four-episode batch per arm is authorized")
    batch_id, episodes = batches[0]
    collected, receipt = run_training_batch(updater, batch_id, episodes,
         common_init_identity=spec.common_init_identity, retain_decision_inputs=retain_decision_inputs,
         phase_callback=phase_callback)
    return (collected,), (receipt,)


@dataclass(frozen=True)
class TerminalCashIssue:
    event_id: str
    code: str
    record_shares: float
    reason: str


def terminal_cash_issues(tax: TaxAccountInputs, result: Any) -> tuple[TerminalCashIssue, ...]:
    """Check scoped unpaid cash rights against the actual terminal core book."""
    from backtest_core.ext.ashare_ca.tax_exec.tax_execution import receipt_amount_matches_entitlement

    account = result.final_account_state
    close = result.account_snapshots[-1]
    if account is None or close.date != tax.binding_scope.window_end:
        raise ValueError('Terminal cash evidence requires the actual bound account close')
    events = {item.event_id: item.event for item in tax.snapshot.descriptors}
    processed = set(account.processed_action_operations)
    issues = []
    for declaration in tax.policy.declarations:
        event = declaration.event
        if event.pay_date is None or event.pay_date <= close.date or not event.gross_per_share:
            continue
        record_id = declaration.record_operation_id
        shares = account.record_positions.get(record_id, 0)
        if record_id not in processed or shares <= 0:
            continue
        source = events.get(event.event_id)
        receivable_id = declaration.receivable_operation_id
        booked = account.cash_receivables.get(receivable_id)
        if (source is None or source.ex_date is None
                or (source.event_id, source.instrument_id, source.record_date, source.pay_date) != (
                    declaration.cash_event_id, event.code, event.record_date, event.pay_date)):
            reason = 'terminal_cash_stage_unverified'
        elif source.ex_date > close.date:
            # The raw listed mark may still be cum-div. Do not add gross cash to it.
            reason = 'terminal_pre_ex_cash_unreconciled'
        elif booked is None:
            reason = 'terminal_cash_receivable_missing'
        elif (not float(shares).is_integer() or receivable_id not in processed or declaration.payment_operation_id in processed
              or (booked.event_id, booked.instrument_id, booked.pay_date) != (
                  declaration.cash_event_id, event.code, event.pay_date)
              or booked.withheld_amount != 0 or booked.amount != booked.gross_amount
              or not receipt_amount_matches_entitlement(Decimal(str(booked.gross_amount)), event.gross_per_share, int(shares))):
            reason = 'terminal_cash_receivable_mismatch'
        else:
            continue
        issues.append(TerminalCashIssue(event.event_id, event.code, shares, reason))
    return tuple(issues)


def evaluate_arm(policy: Any, episodes: Sequence[E1Episode], *, chunk_windows: int, device: str = 'cpu',
                 include_terminal_cash_issues: bool = False) -> tuple[Any, ...]:
    """Evaluate each account and optionally append compact terminal cash issues to each result pair."""
    from backtest.cnn_adapter.portfolio_collector import evaluate_bound_episode

    if not episodes:
        raise ValueError("at least one complete split episode is required")
    preflight_all_episodes(episodes)
    output = []
    for episode in episodes:
        account_runner = statutory_account_runner(episode.tax)
        result = evaluate_bound_episode(policy, episode.rows, episode.market,
            initial_nav=episode.collector_spec.initial_nav, chunk_windows=chunk_windows,
            account_runner=account_runner, device=device)
        raw = account_runner.result
        pair = (result, tax_episode_receipt(episode.tax, raw))
        output.append((*pair, terminal_cash_issues(episode.tax, raw)) if include_terminal_cash_issues else pair)
    return tuple(output)


def _json_value(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _json_value(item) for key, item in asdict(value).items()}
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"unsupported run receipt value: {type(value).__name__}")


@dataclass(frozen=True)
class _ReceiptArray:
    items: Iterator[Any]


def _receipt_chunks(value: Any, encode: Callable[[Any], str]) -> Iterator[str]:
    """Encode ordered object fields and lazy arrays with canonical JSON leaves."""
    if isinstance(value, dict) and any(isinstance(item, _ReceiptArray) for item in value.values()):
        yield "{"
        for index, key in enumerate(sorted(value)):
            if index:
                yield ","
            yield encode(key) + ":"
            yield from _receipt_chunks(value[key], encode)
        yield "}"
    elif isinstance(value, _ReceiptArray):
        yield "["
        for index, item in enumerate(value.items):
            if index:
                yield ","
            yield from _receipt_chunks(item, encode)
        yield "]"
    else:
        yield encode(value)


def _episode_json(result: Any, tax: TaxEpisodeReceipt) -> dict[str, Any]:
    episode = getattr(result, "episode", None)
    if episode is not None:
        decisions = _ReceiptArray({"stamp": record.stamp.token, "source": record.source.identity,
                      "window_digest": record.window_digest, "raw": _json_value(record.raw),
                      "trace": _json_value(record.trace)} for record in episode.records)
        return {"kind": "sampled_training", "episode_identity": episode.identity,
                "final_nav": episode.final_nav, "initial_reward": episode.initial_reward,
                "rewards": episode.rewards, "decisions": decisions, "tax": _json_value(tax)}
    return {"kind": "fixed_full_universe_evaluation", "version": result.version,
            "execution": _json_value(result.execution),
            "decisions": _ReceiptArray(_json_value(item) for item in result.decisions),
            "terminal_components": result.terminal_components,
            "unresolved_orders": result.unresolved_orders, "tax": _json_value(tax)}


def write_run_receipt(path: str | Path, spec: E1RunSpec, *, split: str, arm: str,
                      source: Any, market: Any, episodes: Sequence[tuple[Any, TaxEpisodeReceipt]],
                      update_receipts: Sequence[Any] = ()) -> str:
    """Atomically publish bounded identities, full sampled traces and E-date tax receipts."""
    if arm not in SUPPORTED_ARMS or split not in F3_SPLITS or not episodes:
        raise ValueError("explicit F3 split, supported arm and nonempty episode receipts required")
    from hashlib import sha256

    market_identity = json.loads(market.input_identity)
    if (market_identity.get("split") != split or list(source.rows.codes) != market_identity.get("codes")
            or market.codes != frozenset(source.rows.codes)
            or any(tax.run_id != market.run_id for _result, tax in episodes)):
        raise ValueError("receipt requires this phase's exact source/market/account association")
    codes_digest = sha256(json.dumps(source.rows.codes, separators=(",", ":")).encode()).hexdigest()
    payload = {"schema": E1_RECEIPT_SCHEMA, "runtime_schema": PHASE_RUNTIME_SCHEMA, "split": split, "arm": arm,
        "seed": spec.seed, "common_init_identity": spec.common_init_identity,
        "common_checkpoint": spec.common_checkpoint,
        "source": {"inventory_digest": source.inventory.digest,
                   "source_identity": json.loads(source.inventory.source_identity_json),
                   "projection_digest": source.projection_digest,
                    "row_store_identity": source.rows.identity},
        "market": {"run_id": market.run_id, "codes_sha256": codes_digest,
                   "row_store_identity": source.rows.identity, "inventory_digest": source.inventory.digest},
         "episodes": _ReceiptArray(_episode_json(result, tax) for result, tax in episodes),
         "updates": _ReceiptArray(_json_value(item) for item in update_receipts), "formal_actual": False}
    if spec.device != 'cpu':
        payload['computation'] = {'backend': 'referenced_cuda_fp32_v1', 'device': spec.device,
                                  'chunk_windows': spec.chunk_windows, 'generator_device': spec.device}
    target = Path(path)
    if not target.parent.is_dir():
        raise FileNotFoundError(f"explicit receipt directory missing: {target.parent}")
    temporary = None
    digest = sha256()
    encode = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).encode
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            for chunk in _receipt_chunks(payload, encode):
                encoded = chunk.encode()
                stream.write(encoded)
                digest.update(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--validate-spec", help="validate a small JSON contract without opening its inputs")
    actions.add_argument("--run-spec", help="execute an explicitly authorized F3 run contract")
    args = parser.parse_args()
    path = args.validate_spec or args.run_spec
    spec = load_run_spec(path)
    if args.run_spec:
        result = execute_run_spec(spec, spec_path=path)
        print(json.dumps({"status": "COMPLETED", "receipts": result}, sort_keys=True))
        return 0
    print(json.dumps({"status": "SPEC_VALID", "seed": spec.seed,
                      "splits": F3_SPLITS, "arms": SUPPORTED_ARMS}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
