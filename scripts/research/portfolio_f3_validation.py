"""Fixed F3 validation caller for an authorized, phase-local account owner."""
from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Mapping
from decimal import Decimal
from math import isclose
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.research import portfolio_real_e1 as e1

VALIDATION_CALENDAR_SHA256 = "8bf51ffd475f3ac8700de5cd092806422e5accfaca4a74db5eecb96529eb645a"

if TYPE_CHECKING:
    from backtest.cnn_adapter.portfolio_market_binding import BoundEpisodeMarket
    from data.source_inventory import InventoryLimits, LabelFreeInventoryConfig
    from models.portfolio_policy import EncoderPolicy


def _pinned_bytes(path: Path, sha256: str, size: int | None = None) -> bytes:
    if not path.is_absolute():
        raise ValueError("released input paths must be absolute")
    with path.open("rb") as stream:
        raw = stream.read() if size is None else stream.read(size + 1)
    if (size is not None and len(raw) != size) or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"handoff bytes differ from the pin: {path}")
    return raw


def _require_cuda_runtime() -> None:
    import torch

    if (os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or torch.backends.cudnn.benchmark or not torch.backends.cudnn.deterministic
            or torch.get_float32_matmul_precision() != "highest"
            or not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1
            or torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda")
            or torch.is_inference_mode_enabled()):
        raise ValueError("launcher must configure the pinned CUDA numerical runtime before validation")


def _load_policies(train_result: Path, result_sha256: str, train_manifest: Path,
                   manifest_file_sha256: str) -> tuple[dict[str, EncoderPolicy], dict[str, str], str]:
    from models.cnn_transformer.config import ModelConfig
    from training.portfolio_updater import execution_device

    result = json.loads(_pinned_bytes(train_result, result_sha256))
    manifest = json.loads(_pinned_bytes(train_manifest, manifest_file_sha256))
    manifest_sha256 = hashlib.sha256(json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    handoff = result.get("policy_handoff")
    if (manifest.get("node") != "F3_ABC_REAL_TRAIN_PHASE_0001" or result.get("node") != manifest["node"]
            or result.get("status") != "TRAIN_ONLY_COMPLETE" or result.get("val_test_loaded_or_run") is not False
            or result.get("input_manifest_sha256") != manifest_sha256
            or type(handoff) is not dict or set(handoff) != set(e1.SUPPORTED_ARMS)):
        raise ValueError("complete train-only A/B/C handoff for the pinned F3 manifest required")
    model_values = manifest["loader_spec"]["model_config"]
    model = ModelConfig(**model_values)
    device = manifest["device"]
    if (model.featurenum != 80 or model.seq_len != 60 or model.num_classes != 52
            or device != manifest["loader_spec"]["device"]):
        raise ValueError("pinned F3 F80/T60/52 architecture and device required")
    if device.startswith("cuda:"):
        _require_cuda_runtime()
    placement = execution_device(device)
    raw_pins = manifest["code_binding"]["raw_pins"]
    policies, identities = {}, {}
    for arm in e1.SUPPORTED_ARMS:
        pin = handoff[arm]
        path = train_result.parent / f"policy-{arm}.pth"
        if (set(pin) != {"path", "bytes", "sha256", "complete_policy_identity"}
                or Path(pin["path"]) != path or type(pin["bytes"]) is not int or pin["bytes"] <= 0):
            raise ValueError(f"invalid train handoff file pin for arm {arm}")
        raw = _pinned_bytes(path, pin["sha256"], pin["bytes"])
        policies[arm] = _restore_policy(raw, arm, model_values, placement, manifest_sha256,
                                       raw_pins, pin["complete_policy_identity"])
        identities[arm] = pin["complete_policy_identity"]
    return policies, identities, device


def _restore_policy(raw: bytes, arm: str, model_values: dict, placement: Any,
                    manifest_sha256: str, raw_pins: list, expected_identity: str) -> EncoderPolicy:
    import torch

    from models.cnn_transformer.config import ModelConfig
    from models.cnn_transformer.model import CNNTransformer
    from models.portfolio_policy import EncoderPolicy, PortfolioActor
    from training.portfolio_updater import content_identity, module_identity

    def stage_on_cpu(storage, location: str):
        if location != str(placement):
            raise ValueError(f"serialized policy device differs for arm {arm}")
        return storage

    payload = torch.load(io.BytesIO(raw), map_location=stage_on_cpu, weights_only=True)
    if (type(payload) is not dict or set(payload) != {"policy_state_dict", "arm", "policy_identity",
            "model_config", "module_modes", "requires_grad", "input_manifest_sha256"}
            or payload["arm"] != arm or payload["model_config"] != model_values
            or payload["input_manifest_sha256"] != manifest_sha256 or payload["policy_identity"] != expected_identity):
        raise ValueError(f"policy artifact metadata differs for arm {arm}")
    model = ModelConfig(**model_values)
    with torch.random.fork_rng(devices=[]):
        policy = EncoderPolicy(CNNTransformer(model), PortfolioActor(model.d_model, 7, 2),
                               arm="B" if arm == "C" else arm).cpu().float()
    modes = tuple((name, module.training) for name, module in policy.named_modules())
    flags = tuple((name, value.requires_grad) for name, value in policy.named_parameters())
    if payload["module_modes"] != modes or payload["requires_grad"] != flags:
        raise ValueError(f"policy modes or trainability differ for arm {arm}")
    state = payload["policy_state_dict"]
    if not isinstance(state, Mapping) or any(
            name in state and (not isinstance(state[name], torch.Tensor) or state[name].dtype != value.dtype)
            for name, value in policy.state_dict().items()):
        raise ValueError(f"policy tensor dtype differs for arm {arm}")
    policy.load_state_dict(state, strict=True)
    policy.to(placement)
    if content_identity(arm, module_identity(policy), modes, flags, manifest_sha256, raw_pins) != expected_identity:
        raise ValueError(f"complete policy identity differs for arm {arm}")
    return policy


def _bind_calendar(market: BoundEpisodeMarket, calendar: tuple[str, ...],
                   benchmark_path: Path, benchmark_sha256: str) -> dict:
    from backtest.cnn_adapter.benchmark import benchmark_window

    encoded = json.dumps(calendar, separators=(",", ":")).encode()
    if len(calendar) != 125 or hashlib.sha256(encoded).hexdigest() != VALIDATION_CALENDAR_SHA256:
        raise ValueError("released F3 validation calendar differs")
    days = calendar[1:]
    if (tuple(day.isoformat() for day in market.calendar) != days
            or tuple(day.isoformat() for day in market.decision_dates) != days[:-1]
            or tuple(day.isoformat() for day in market.requested_decision_dates) not in (days, days[:-1])):
        raise ValueError("market must bind all released F3 validation execution and decision dates")
    closes = json.loads(_pinned_bytes(benchmark_path, benchmark_sha256))
    if any(market.benchmark.get(day) != closes[day] for day in days):
        raise ValueError("market benchmark closes differ from the released path")
    benchmark = benchmark_window(closes, list(days))
    if market.benchmark_summary != benchmark:
        raise ValueError("market benchmark summary differs from the released calculation")
    return benchmark


def _check_fresh_source(source: Any, accepted: dict) -> None:
    inventory = source.inventory
    codes = tuple(accepted["codes"])
    if (source.rows.codes != codes or inventory.codes != codes
            or inventory.schema != accepted["schema"] or inventory.config_digest != accepted["config_digest"]
            or json.loads(inventory.source_identity_json) != json.loads(accepted["source_identity_json"])):
        raise ValueError("fresh validation source identity or ordered codes differ from VAL0001")
    # Inventory and row-store identities include the generation's output path.
    selected = {"offsets", "dates", "rows", "context"}
    expected = {entry["name"]: entry["sha256"] for entry in accepted["payloads"] if entry["name"] in selected}
    actual = {name: hashlib.sha256(array.data).hexdigest() for name, array in inventory.arrays if name in selected}
    if set(expected) != selected or actual != expected:
        raise ValueError("fresh validation row selection differs from VAL0001")


def _score_tax_mark(result: Any, tax: e1.TaxEpisodeReceipt, state: Any, initial_nav: float, *,
                    terminal_cash_issues: tuple[e1.TerminalCashIssue, ...] = ()) -> float | None:
    from backtest_core.contracts.cash import CashOperationKind
    from backtest_core.ext.ashare_ca.tax_exec.tax_execution import OWNER, ceil_cents

    shortfall = tax.shortfall_cents
    if (terminal_cash_issues or tax.required_reserve_cents is None or shortfall is None or shortfall < 0
            or tax.tax_cash_status != ("UNDERFUNDED" if shortfall else "FUNDED")
            or "core_liability_precision_mismatch" in tax.tax_cash_issues.split(",")):
        return None
    recognized, debited = set(), {}
    for record in state.cash_records:
        operation = record.operation
        if record.accepted and operation.owner == OWNER:
            if operation.kind == CashOperationKind.RECOGNIZE_LIABILITY:
                recognized.add(operation.liability_id)
            elif operation.kind == CashOperationKind.DEBIT:
                amount = ceil_cents(Decimal(str(operation.amount)))
                debited[operation.liability_id] = debited.get(operation.liability_id, 0) + amount
    outstanding = 0
    for group, status, _, payable, _ in tax.tax_groups:
        if payable is None or status == "UNRESOLVED":
            return None
        remaining = payable - debited.get(group, 0)
        if remaining < 0 or (remaining > 0 and group not in recognized) or (remaining and status == "PAID"):
            return None
        outstanding += remaining
    liabilities = dict(result.terminal_components)["liabilities"]
    if not isclose(-liabilities, outstanding / 100, rel_tol=0, abs_tol=1e-8):
        return None
    # A funding shortfall is a separate risk when the full known liability is already in NAV.
    return result.execution.final_nav / initial_nav - 1


def run_validation(*, train_result: Path, result_sha256: str, train_manifest: Path,
                   manifest_file_sha256: str, market: BoundEpisodeMarket,
                   accounts: dict[str, tuple[e1.TaxAccountInputs, ...]],
                   released_calendar: tuple[str, ...], benchmark_path: Path, benchmark_sha256: str,
                   source_config: LabelFreeInventoryConfig, inventory_limits: InventoryLimits,
                   projection_limits: InventoryLimits, fresh_inventory_output: Path,
                   accepted_inventory_ref: Path, accepted_inventory_sha256: str,
                   accepted_projection_digest: str,
                   metadata_io_limit: int) -> dict[str, Any]:
    """Consume a released validation binding supplied by the phase owner.

    The owner verifies the terminal train result and authorizes all phase inputs
    before calling. For CUDA it owns pre-import environment and torch settings.
    """
    from backtest_core.ext.ashare_ca.ca_core.tax_delegation import FreshAccountReset

    from backtest.cnn_adapter.portfolio_collector import CollectorSpec

    split = "validation"
    start, end = e1.f3_interval(split)
    market_identity = json.loads(market.input_identity)
    if (market_identity.get("split") != split or (market.main_start, market.main_end) != (start, end)
            or set(accounts) != set(e1.SUPPORTED_ARMS) or any(len(group) != 4 for group in accounts.values())
            or source_config.exclude_codes):
        raise ValueError("fixed F3 validation window, full source and exactly A4+B4+C4 required")
    all_accounts = tuple(account for arm in e1.SUPPORTED_ARMS for account in accounts[arm])
    if len({account.binding_scope.account_id for account in all_accounts}) != len(all_accounts):
        raise ValueError("validation requires twelve distinct account identities")
    if len({id(account.observer_cutoff) for account in all_accounts}) != len(all_accounts):
        raise ValueError("validation requires twelve distinct statutory observer clocks")
    for account in all_accounts:
        reset = dict(account.engine_kwargs).get("opening_reset")
        if type(reset) is not FreshAccountReset:
            raise ValueError("validation requires an explicit fresh-account reset")
        reset.validate_scope(account.binding_scope)
    e1.preflight_all_episodes(all_accounts)

    benchmark = _bind_calendar(market, tuple(released_calendar), benchmark_path, benchmark_sha256)
    if (not fresh_inventory_output.is_absolute() or fresh_inventory_output.exists()
            or fresh_inventory_output.resolve().is_relative_to(accepted_inventory_ref.resolve())):
        raise ValueError("fresh validation inventory output must be a new directory outside the accepted inventory")
    accepted = json.loads(_pinned_bytes(accepted_inventory_ref / "inventory.json", accepted_inventory_sha256))
    if (Path(accepted["inventory_ref"]) != accepted_inventory_ref
            or list(accepted["codes"]) != market_identity.get("codes")):
        raise ValueError("released market and VAL0001 inventory must bind the same ordered codes")

    policies, identities, device = _load_policies(train_result, result_sha256, train_manifest, manifest_file_sha256)
    source = e1.build_owned_split(str(source_config.parquet_path), split, episode_id="F3-validation",
        cfg=source_config, inventory_limits=inventory_limits, projection_limits=projection_limits,
        inventory_ref=str(fresh_inventory_output), metadata_io_limit=metadata_io_limit, execution_interval=(start, end))
    _check_fresh_source(source, accepted)
    if source.projection_digest != accepted_projection_digest:
        raise ValueError("fresh validation projection differs from VAL0001")
    days = tuple(released_calendar[1:-1])
    initial_nav = 1_000_000.0
    episodes = {arm: tuple(e1.E1Episode(
        CollectorSpec(f"F3-validation-{arm}-{slot}", days, end.isoformat(), initial_nav, slot, 42, 0),
        source.rows, market, tax) for slot, tax in enumerate(accounts[arm])) for arm in e1.SUPPORTED_ARMS}
    benchmark_return = benchmark["cumulative"]
    summaries = {}
    for arm in e1.SUPPORTED_ARMS:
        results = e1.evaluate_arm(policies[arm], episodes[arm], chunk_windows=128, device=device,
                                  include_terminal_cash_issues=True)
        arm_summaries = []
        for episode, (result, tax, cash_issues) in zip(episodes[arm], results, strict=True):
            net_return = _score_tax_mark(result, tax, episode.tax.policy.tax_state, initial_nav,
                                         terminal_cash_issues=cash_issues)
            arm_summaries.append({"account_id": episode.tax.binding_scope.account_id,
                "execution": result.execution, "terminal_components": result.terminal_components,
                "unresolved_orders": result.unresolved_orders, "tax": tax, "terminal_cash_issues": cash_issues,
                "return": net_return,
                "excess": None if net_return is None else net_return - benchmark_return})
        summaries[arm] = tuple(arm_summaries)
        del results
    return {"split": split, "policy_identities": identities, "device": device, "formal_actual": False,
            "train_result_sha256": result_sha256, "train_manifest_file_sha256": manifest_file_sha256,
            "accepted_inventory_digest": accepted["digest"], "accepted_inventory_sha256": accepted_inventory_sha256,
            "inventory_digest": source.inventory.digest, "projection_digest": source.projection_digest,
            "row_store_identity": source.rows.identity, "market_run_id": market.run_id,
            "calendar_digest": VALIDATION_CALENDAR_SHA256, "benchmark_file_sha256": benchmark_sha256,
            "benchmark": benchmark, "accounts": summaries}
