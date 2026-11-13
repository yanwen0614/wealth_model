"""Fixed F1/v2/half_year degeneration gate. Default dry-run hashes inputs only."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from scripts.research import gate1_run as gate
from scripts.research.c3_union_from_ledger import summarize_ledger
from scripts.research.gate1_compare import load_jsonl, occupied_codes_at_decision
from scripts.research.walkforward_folds_v2 import get_fold_v2_for_protocol

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS = ("A", "A_deg")
CODE_FILES = (
    "scripts/research/halfyear_gate1_run.py", "scripts/research/gate1_run.py",
    "scripts/research/halfyear_gate1_launch.ps1",
    "scripts/research/gate1_compare.py", "scripts/research/c3_union_from_ledger.py",
    "scripts/research/walkforward_eval.py", "backtest/cnn_adapter/runner.py",
    "backtest/cnn_adapter/target_strategy.py", "backtest/cnn_adapter/batched_v2.py",
    "backtest/cnn_adapter/occupancy.py", "backtest/cnn_adapter/execution_ledger.py",
)
SCOPES = ("scope_row_post_state", "scope_all_states_pre_post", "scope_daily_decision")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=("F1",), default="F1")
    parser.add_argument("--fold-set", choices=("v2",), default="v2")
    parser.add_argument("--train-protocol", choices=("half_year",), default="half_year")
    for key in ("preds", "source-repo", "generation"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--parquet")
    parser.add_argument("--raw-market-dir", default="Z:/dev/kline/day")
    parser.add_argument("--status-db", default="Z:/dev/quant_data_dev.db")
    parser.add_argument("--index-dir", default="Z:/prd/kline_index/day")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def claim_generation(name):
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", name)),
            "generation must be a single safe segment")
    root = REPO_ROOT.resolve(strict=True)
    base = root / "tmp" / "halfyear_gate1"
    # resolve follows Windows junctions too; check before creating any ancestor.
    for candidate in (root / "tmp", base, base / name):
        require(candidate.resolve() == candidate, "generation ancestor escaped fixed output path")
    base.mkdir(parents=True, exist_ok=True)
    require(base.resolve().is_relative_to(root), "generation base escaped tree")
    out = base / name
    out.mkdir(exist_ok=False)
    require(out.resolve().parent == base.resolve(), "generation escaped base")
    return out


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def source_path(root, declaration):
    require(isinstance(declaration, str) and bool(declaration), "missing source path")
    path = Path(declaration)
    resolved = (path if path.is_absolute() else root / path).resolve(strict=True)
    require(resolved.is_relative_to(root), "source artifact outside --source-repo")
    require(resolved.is_file(), "source artifact is not a file")
    return resolved


def validate_windows(identity, fold):
    require(identity["fold_set"] == "v2", "fold_set mismatch")
    require(identity["train_protocol"] == "half_year", "train_protocol mismatch")
    require(identity["fold"] == fold.as_dict(), "complete fold mismatch")
    for window in ("train", "val", "test"):
        declared = identity[window + "_window"]
        for side in ("start", "end"):
            require(declared[side] == getattr(fold, window + "_" + side), "window mismatch")


def validate_inputs(args):
    fold = get_fold_v2_for_protocol("F1", "half_year")
    root = Path(args.source_repo).resolve(strict=True)
    require(root.is_dir(), "source-repo must be a directory")
    preds = Path(args.preds).resolve(strict=True)
    meta_path = preds.with_name("preds_meta.json")
    meta = read_json(meta_path)
    expected = {"fold": "F1", "train_protocol": "half_year", "completed": True,
                "purpose": "trading_inference", "require_labels": False, "sampling": "none",
                "coverage": "full_calendar", "coverage_verified_against_calendar": True,
                "horizon": 10, "label_mode": "excess", "y_ret_type": "open_open",
                "preds_format": "exp_ret/true_ret/dates/codes"}
    for key, value in expected.items():
        require(key in meta and type(meta[key]) is type(value) and meta[key] == value,
                "metadata mismatch: " + key)
    nested = meta["train_identity"]
    validate_windows(nested, fold)
    window = meta["declared_window"]
    require(window["start"] == fold.test_start and window["end"] == fold.test_end,
            "declared_window mismatch")
    counts = meta["per_day_counts"]
    require(bool(counts) and all(type(n) is int and n > 0 for n in counts.values()), "day counts")
    days = sorted(counts)
    require(all(fold.test_start <= date.fromisoformat(d).isoformat() <= fold.test_end
                for d in days), "metadata dates outside fold")
    require(window["trading_days"] == len(days) and sum(counts.values()) == meta["n_samples"],
            "sample/calendar counts mismatch")
    require(meta["first_signal_date"] == days[0] and meta["last_signal_date"] == days[-1],
            "signal bounds mismatch")
    require(meta["n_labeled"] + meta["n_unlabeled"] == meta["n_samples"], "label counts")
    checkpoint = source_path(root, meta["checkpoint"])
    identity_path = source_path(root, nested["source_run_identity"])
    require(identity_path.parent == checkpoint.parent, "checkpoint/identity roots mismatch")
    identity = read_json(identity_path)
    validate_windows(identity, fold)
    require(identity["predicted_horizon"] == 10 and identity["label_mode"] == "excess",
            "training data/label mismatch")
    require(identity["git_head"] == nested["source_train_git_head"], "training git mismatch")
    require(identity["best_epoch"] == nested["source_best_epoch"] and
            identity["n_train"] == nested["source_n_train"], "training identity mismatch")
    parquet = Path(meta["parquet"]).resolve(strict=True)
    training_parquet = Path(identity["parquet"]["path"]).resolve(strict=True)
    require(parquet == training_parquet, "training parquet path mismatch")
    if args.parquet:
        require(Path(args.parquet).resolve(strict=True) == parquet, "CLI parquet path mismatch")
    require(parquet.is_file() and parquet.stat().st_size == meta["parquet_size"] ==
            identity["parquet"]["size"], "parquet size mismatch")
    hashes = {str(path): sha(path) for path in (preds, meta_path, checkpoint, identity_path)}
    require(hashes[str(preds)] == meta["preds_sha256"], "preds SHA mismatch")
    require(hashes[str(checkpoint)] == meta["checkpoint_sha256"], "checkpoint SHA mismatch")
    require(hashes[str(identity_path)] == meta["train_identity_sha256"] ==
            nested["source_run_identity_sha256"], "run identity SHA mismatch")
    execution_paths = {}
    for key, directory in (("raw_market_dir", True), ("index_dir", True), ("status_db", False)):
        path = Path(getattr(args, key)).resolve(strict=True)
        require(path.is_dir() if directory else path.is_file(), "invalid execution input: " + key)
        execution_paths[key] = str(path)
    return {"declarations": vars(args), "metadata": meta, "run_identity": identity,
            "source_repo": str(root), "preds": str(preds), "hashes": hashes,
            "execution_paths": execution_paths,
            "parquet": {"resolved": str(parquet), "size": parquet.stat().st_size,
                        "verification": "resolved_path_and_size_only_not_content_hash"}}


def code_identity():
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                            capture_output=True, text=True, check=True).stdout
    return {"execution_git_head": head, "execution_git_dirty": bool(status),
            "files": {name: sha(REPO_ROOT / name) for name in CODE_FILES}}


def assert_unchanged(inputs, code):
    require(all(sha(path) == digest for path, digest in inputs["hashes"].items()), "input drift")
    require(Path(inputs["parquet"]["resolved"]).stat().st_size == inputs["parquet"]["size"],
            "parquet size drift")
    require(code_identity() == code, "execution code drift")


def resource_snapshot():
    # Do not inherit legacy _gpu_state's failed compute-app query -> empty-list behavior.
    memory = gate._sample_free_memory()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                           "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=20, check=False)
    require(apps.returncode == 0, "GPU compute-app query unknown")
    lines = [line.strip() for line in apps.stdout.splitlines() if line.strip()]
    require(all(len(line.split(",")) == 2 and line.split(",")[0].strip().isdigit()
                for line in lines), "GPU compute-app output unknown")
    import psutil

    excluded = gate._self_and_ancestors()
    competitors = []
    markers = ("walkforward_eval", "walkforward_continuous", "gate1_run", "run_backtest",
               "halfyear_gate1_run", "fullcalendar", "staged_policy_sweep", "train.py",
               "walkforward_train")
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid in excluded:
            continue
        try:
            if "python" not in str(process.info["name"]).lower():
                continue
            argv = process.cmdline()
        except psutil.NoSuchProcess:
            continue
        except (psutil.AccessDenied, psutil.ZombieProcess) as exc:
            raise ValueError("process enumeration unknown") from exc
        require(bool(argv), "python command line unknown")
        command = " ".join(argv).replace("\\", "/")
        if any(marker in command for marker in markers):
            competitors.append({"pid": process.pid, "argv": argv})
    return {"memory": memory, "gpu_compute_apps": lines, "competitors": competitors,
            "satisfied": bool(memory["valid"] and memory["minimum_gb"] >= gate.MIN_FREE_GB
                              and not lines and not competitors)}


def load_preds(path):
    # Excess labels cannot be checked using raw absolute-return horizon reconstruction.
    from scripts.run_backtest import load_preds as load
    return load(path)


def validate_arrays(cache, meta, index_dates):
    import numpy as np

    require(set(cache) >= {"dates", "codes", "exp_ret", "true_ret"}, "array keys missing")
    arrays = {key: np.asarray(cache[key]) for key in ("dates", "codes", "exp_ret", "true_ret")}
    require(all(a.ndim == 1 and len(a) == meta["n_samples"] for a in arrays.values()),
            "array shape/length mismatch")
    days = arrays["dates"].astype("datetime64[D]")
    require(not np.isnat(days).any(), "invalid prediction date")
    codes = arrays["codes"].astype(str)
    require(all(bool(c.strip()) for c in codes), "empty prediction code")
    pairs = list(zip(days.astype(str), codes, strict=True))
    require(len(set(pairs)) == len(pairs), "duplicate date/code")
    counts = dict(sorted(Counter(days.astype(str)).items()))
    require(counts == meta["per_day_counts"], "array day counts mismatch")
    calendar = np.asarray(index_dates).astype("datetime64[D]")
    require(not np.isnat(calendar).any() and len(set(calendar)) == len(calendar), "index calendar")
    window = meta["declared_window"]
    expected = tuple(str(d) for d in sorted(calendar)
                     if np.datetime64(window["start"]) <= d <= np.datetime64(window["end"]))
    require(tuple(counts) == expected and bool(expected), "independent calendar coverage mismatch")
    require(int(np.isfinite(arrays["true_ret"]).sum()) == meta["n_labeled"], "label count mismatch")
    finite = np.isfinite(arrays["exp_ret"])
    require(all(np.any(finite[days == np.datetime64(d)]) for d in expected), "no finite prediction day")
    return expected, {"nonfinite_predictions": int((~finite).sum()),
                      "nan_predictions": int(np.isnan(arrays["exp_ret"]).sum()),
                      "positive_inf_predictions": int(np.isposinf(arrays["exp_ret"]).sum()),
                      "negative_inf_predictions": int(np.isneginf(arrays["exp_ret"]).sum()),
                      "nonfinite_by_day": {d: int((~finite[days == np.datetime64(d)]).sum())
                                           for d in expected},
                      "nonfinite_labels": int((~np.isfinite(arrays["true_ret"])).sum()),
                      "prediction_rule": "nonfinite predictions omitted by existing adapter/ranking; labels do not filter rows"}


def captured_factory(evidence):
    def constructor(delegate) -> Any:
        base = gate._batched_factory(delegate, entry_band=10, exit_rank=600, portfolio_top_n=100)
        evidence["on_update_count"] = 0
        callback = delegate.on_update

        def on_update(update):
            evidence["on_update_count"] += 1
            callback(update)

        delegate.on_update = on_update

        def factory(request):
            require(request.occupancy is not None, "missing runtime occupancy")
            built = base(request)
            strategy = built.strategy
            require(type(strategy) is gate.BatchedOrdersStrategy, "unexpected runtime strategy")
            require(delegate.strategy is strategy, "delegate instance mismatch")
            require(strategy._occupancy is request.occupancy, "occupancy instance mismatch")
            require(strategy.policy is base.policy, "runtime policy instance mismatch")
            require(built.portfolio_top_n == 100, "portfolio top_n mismatch")
            evidence.update({"module": type(strategy).__module__, "qualname": type(strategy).__qualname__,
                             "policy": base.policy.as_dict(), "strategy_id": id(strategy),
                             "occupancy_id": id(request.occupancy), "delegate_same_instance": True,
                             "occupancy_same_instance": True, "portfolio_top_n": built.portfolio_top_n})
            return built

        setattr(factory, "policy", base.policy)
        return factory
    return constructor


def union_ok(report):
    if report.get("validity") != "ok" or not report.get("event_count", 0):
        return False
    for name in SCOPES:
        scope = report.get(name, {})
        if not (scope.get("valid") is True and scope.get("n_states", 0) > 0
                and isinstance(scope.get("peak_union"), int) and 0 <= scope["peak_union"] <= 10
                and scope.get("n_union_gt_max_holdings") == 0):
            return False
    return True


def check_outputs(out, comparison, signal_days, execution_days, ranking):
    checks = {"comparison": comparison.get("ok") is True}
    unions = {}
    for arm in ARMS:
        folder = out / arm
        nav = load_jsonl(folder / "nav.jsonl")
        checks[arm + "_nav_coverage"] = tuple(row["date"] for row in nav) == tuple(signal_days)
        checks[arm + "_trades_nonempty"] = bool(load_jsonl(folder / "trades_raw.jsonl"))
        ledger = load_jsonl(folder / "ledger.jsonl")
        checks[arm + "_ledger_coverage"] = tuple(sorted({r["trading_date"] for r in ledger})) == tuple(execution_days)
        unions[arm] = summarize_ledger(folder / "ledger.jsonl")
        write_json(out / (arm + "_union.json"), unions[arm])
        checks[arm + "_union"] = union_ok(unions[arm])
    occupied = occupied_codes_at_decision(out / "A" / "ledger.jsonl")
    active = []
    for day in signal_days:
        held = occupied.get(day)
        if held is None:
            continue
        slots = max(10 - len(held), 0)
        candidates = [c for c in ranking(day)[:10] if c not in held][:slots]
        if slots > 0 and candidates:
            active.append({"date": day, "slots": slots, "candidates": candidates})
    band = comparison.get("band_equivalence") or {}
    checks["candidate_coverage"] = (band.get("status") == "pass" and
                                    band.get("n_days_checked") == len(signal_days) > 0 and
                                    band.get("n_days_required") == len(signal_days))
    checks["nonvacuous_candidates"] = bool(active)
    coverage_ok = all(value for key, value in checks.items() if key.endswith("coverage"))
    return {"ok": all(checks.values()), "checks": checks,
            "completion": "COMPLETE" if coverage_ok else "INCOMPLETE",
            "candidate_active_days": len(active), "candidate_active_examples": active[:10]}


def build_context(cache, args, index_dates):
    from scripts.research.walkforward_eval import build_fold_execution_context
    return build_fold_execution_context(
        cache, fold_name="F1", index_dates=index_dates, raw_market_dir=args.raw_market_dir,
        status_db=args.status_db, st_policy="roster", corporate_actions=True,
        dividend_tax_policy="pretax")


def execute(args, out, inputs, code):
    from scripts.research.neighborhood_validation import fee_kwargs, load_index

    resource = resource_snapshot()
    write_json(out / "resource.json", resource)
    require(resource["satisfied"], "resource gate rejected/unknown")
    assert_unchanged(inputs, code)
    runtime_args = argparse.Namespace(**{**vars(args), **inputs["execution_paths"]})
    cache = load_preds(inputs["preds"])
    index_dates, _ = load_index(runtime_args.index_dir, "000300.SH")
    signal_days, array_report = validate_arrays(cache, inputs["metadata"], index_dates)
    write_json(out / "arrays.json", array_report)
    evidence: dict[str, Any] = {}
    payloads, contexts = {}, {}
    for arm in (gate.ArmSpec("A"), gate.ArmSpec("A_deg", captured_factory(evidence))):
        assert_unchanged(inputs, code)
        # Rebuild: providers and states may contain lazy caches. No cross-arm state reuse.
        context = build_context(cache, runtime_args, index_dates)
        calendar = tuple(d.isoformat() for d in context.calendar)
        require(tuple(d for d in calendar if signal_days[0] <= d <= signal_days[-1]) == signal_days,
                "context main calendar mismatch")
        require(context.evaluation_end.isoformat() == signal_days[-1] and
                len([d for d in calendar if d > signal_days[-1]]) == 3 and
                len([d for d in calendar if d < signal_days[0]]) == 1, "terminal calendar mismatch")
        require(context.actions is not None, "corporate actions provider missing")
        contexts[arm.name] = {"calendar": calendar, "evaluation_end": str(context.evaluation_end),
                              "diagnostics": dict(context.diagnostics), "period_id": context.period_id,
                              "execution_config": context.execution_config.model_dump(mode="json"),
                              "actions_fingerprint": context.actions.fingerprint}
        if arm.name == "A_deg":
            require(contexts["A"] == contexts["A_deg"], "arm context drift")
        common = dict(pred_cache=cache, parquet_path=inputs["parquet"]["resolved"], mode="target",
                      target_size=100, sell_buffer=500, initial_capital=1_000_000.0,
                      execution_calendar=context.calendar, evaluation_end=context.evaluation_end,
                      raw_market_path=runtime_args.raw_market_dir, verified_execution_states=context.states,
                      corporate_action_provider=context.actions, execution_config=context.execution_config,
                      corporate_action_tax_policy="pretax", period_id=context.period_id,
                      exit_on_nonpositive=False, strong_buy_threshold=0.0, min_edge=0.0,
                      stop_half=None, stop_full=None, board_cap=None,
                      ic_gate_window=None, ic_gate_min_ic=None, buy_budget_denominator="actual",
                      rank_universe_lookup=None, buy_eligible_lookup=None, **fee_kwargs("historical"))
        payloads[arm.name] = gate._run_arm(
            arm=arm, common=common, out_dir=out, start_exclusive=context.calendar[0],
            end_inclusive=context.evaluation_end)
    write_json(out / "execution_context.json", contexts)
    counters = ((payloads["A_deg"].get("policy_counters") or {}).get("strategy_counters") or {})
    identity_ok = (evidence.get("on_update_count", 0) > 0 and
                   counters.get("duplicate_event_count") == 0 and counters.get("stale_snapshot_count") == 0
                   and payloads["A"]["strategy_factory"] is None)
    write_json(out / "runtime_identity.json", {"A": {"path": "default target factory=None",
               "runtime_class_captured": False}, "A_deg": evidence, "identity_ok": identity_ok,
               "observer_order": "occupancy -> single delegate -> ledger (runner contract)",
               "config_hashes": {a: p["config_hash"] for a, p in payloads.items()},
               "config_hash_equality_is_not_a_gate": True})
    ranking = gate._ranking_closure(cache)
    comparison = gate._compare(out, arm_a="A", arm_b="A_deg", ranking=ranking, days=signal_days)
    checks = check_outputs(out, comparison, signal_days, contexts["A"]["calendar"], ranking)
    assert_unchanged(inputs, code)
    return {"verdict": "PASS" if checks["ok"] and identity_ok else "FAIL", "checks": checks,
            "completion": checks.get("completion", "INCOMPLETE"),
            "runtime_identity_ok": identity_ok, "comparison_ok": comparison["ok"]}


def main(argv=None):
    args = parse_args(argv)
    out = claim_generation(args.generation)
    try:
        write_json(out / "plan.json", {"arguments": vars(args), "fold": get_fold_v2_for_protocol(
            "F1", "half_year").as_dict(), "arms": list(ARMS), "completion": "INCOMPLETE",
            "mode": "execute" if args.execute else "dry-run",
            "common": {"price_basis": "raw", "fee_mode": "historical", "corporate_actions": True,
                       "tax_policy": "pretax", "initial_capital": 1_000_000, "terminal_buffer_days": 3,
                       "terminal_strategy": "ExitOnlyStrategy", "target_size": 100, "sell_buffer": 500},
            "A_deg_policy": gate._batched_factory(gate._DelegateObserver()).policy.as_dict()})
        inputs = validate_inputs(args)
        write_json(out / "input_identity.json", inputs)
        code = code_identity()
        write_json(out / "code_identity.json", code)
        result = execute(args, out, inputs, code) if args.execute else {"verdict": "DRY_RUN_VALIDATED"}
        assert_unchanged(inputs, code)
    except Exception as exc:  # noqa: BLE001 -- preserve partial evidence; never synthesize PASS
        result = {"verdict": "ERROR", "completion": "INCOMPLETE", "error_type": type(exc).__name__, "error": str(exc)}
    write_json(out / "verdict.json", result)
    write_json(out / "manifest.json", {"files": {str(p.relative_to(out)): sha(p)
               for p in sorted(out.rglob("*")) if p.is_file()}})
    return 0 if result["verdict"] in ("PASS", "DRY_RUN_VALIDATED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
