"""Direct base-CPython actual: stdlib prefix, held ACK, then fixed in-process imports."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[2]


def load_prefix(name, pin) -> Any:
    path = PACKAGE / (name + ".py")
    with path.open("rb") as stream:
        raw = stream.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024 or hashlib.sha256(raw).hexdigest() != pin:
        raise RuntimeError("prefix source pin differs: " + name)
    spec = importlib.util.spec_from_file_location("_capacity_prefix_" + name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("prefix module loader unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prefix(context_path, context_sha):
    with Path(context_path).open("rb") as stream:
        raw = stream.read(1024**2 + 1)
    if len(raw) > 1024**2 or hashlib.sha256(raw).hexdigest() != context_sha:
        raise RuntimeError("actual context pin/size differs")
    ctx = json.loads(raw)
    state: dict[str, Any] = {"released": False, "blocked_imports": [], "blocked_api_lookups": []}

    def audit(event, arguments):
        if not state["released"] and event in ("ctypes.dlsym", "ctypes.dlopen"):
            symbol = str(arguments[-1]).lower()
            if any(name in symbol for name in ("globalmemorystatusex", "nvml", "setprocessworkingsetsize",
                                               "createjobobject", "setinformationjobobject", "assignprocesstojobobject")):
                state["blocked_api_lookups"].append(symbol)
                raise RuntimeError("resource/limit API forbidden in stdlib prefix")
        if event == "import" and not state["released"] and arguments[0].split(".")[0] in {
                "torch", "numpy", "pyarrow", "training", "data", "models", "criterion", "config"}:
            state["blocked_imports"].append(arguments[0])
            raise RuntimeError("heavy import forbidden before held constraints ACK")

    sys.addaudithook(audit)
    wire = load_prefix("wire", ctx["prefix_pins"]["wire"])
    native = load_prefix("native", ctx["prefix_pins"]["native"])
    wire.check(ctx["deadline"])
    wire.need(sys.flags.isolated == 1 and sys.flags.no_site == 1 and sys.dont_write_bytecode,
              "base actual requires -I -S -B")
    wire.need(Path(sys.executable).resolve() == Path(ctx["base_python"]).resolve()
              and sys.prefix == sys.base_prefix, "redirector/alternate Python forbidden")
    base = Path(sys.base_prefix).resolve()
    wire.need(all(p and Path(p).resolve().is_relative_to(base)
                  and "site-packages" not in p.lower() for p in sys.path), "unexpected pre-ACK import path")
    own = native.Held(-1)
    try:
        identity = own.identity()
        wire.need(identity["pid"] == os.getpid() and identity["parent_pid"] == ctx["launcher_pid"], "actual parent differs")
        result = native.c.c_int()
        own.k.IsProcessInJob.argtypes = [native.c.c_void_p, native.c.c_void_p, native.c.c_void_p]
        own.require(own.k.IsProcessInJob(own.handle, None, native.c.byref(result)), "own job-membership query")
        claim = {**identity, "nonce": ctx["binding"]["nonce"], "job_id": ctx["binding"]["job_id"],
            "binding": ctx["binding"], "own_in_job": bool(result.value),
            "runtime": {"executable": sys.executable, "prefix": sys.prefix, "base_prefix": sys.base_prefix,
                        "pre_ack_sys_path": list(sys.path)}}
        root = Path(ctx["root"])
        wire.write(root / "ACTUAL_IDENTITY.json", claim, deadline=ctx["deadline"])
        if ctx.get("probe_attempt_heavy"):
            wire.need(ctx["mode"] == "STD_PREFIX_PROBE", "audit injection forbidden in real context")
            try:
                __import__("torch")
            except RuntimeError:
                wire.write(root / "AUDIT_BLOCKED.json", state, deadline=ctx["deadline"])
                raise
        ack = wire.wait_record(root / "ACTUAL_ACK.json", ctx["deadline"])
        wire.need(ack == claim, "actual full identity/binding ACK differs")
        state["released"] = True
        return ctx, claim, own, wire, state
    except BaseException:
        own.close()
        raise


def activate(ctx, *, importer=None, before_import=lambda stage: None):
    """Fixed path insertion only; no site initialization, .pth or environment repair."""
    import importlib
    import importlib.metadata
    site = Path("D:/code/cnn_full_20260905/cnn/.venv/Lib/site-packages").resolve(strict=True)
    if Path(ctx["venv_site"]).resolve(strict=True) != site or Path(ctx["execution_root"]).resolve() != ROOT:
        raise RuntimeError("fixed import paths differ")
    sys.path[:] = [str(ROOT), str(site), *sys.path]
    importer = importer or importlib.import_module
    versions, runtime = ctx["material"]["module_versions"], {}
    for name in ("torch", "numpy", "pyarrow"):
        before_import("before_import_" + name)
        module: Any = importer(name)
        distribution = importlib.metadata.distribution(name)
        if (Path(module.__file__).resolve() != site / name / "__init__.py"
                or str(module.__version__) != versions[name] or distribution.version != versions[name]
                or Path(str(distribution.locate_file(""))).resolve() != site):
            raise RuntimeError("module origin/version/distribution differs: " + name)
        runtime[name] = {"origin": module.__file__, "version": str(module.__version__),
            "distribution_version": distribution.version, "distribution_root": str(distribution.locate_file(""))}
    core = importlib.metadata.distribution("backtest-core")
    if core.version != ctx["material"]["backtest_core_version"] or Path(str(core.locate_file(""))).resolve() != site:
        raise RuntimeError("backtest-core distribution differs")
    runtime["backtest-core"] = {"version": core.version, "distribution_root": str(core.locate_file(""))}
    before_import("before_import_public_prepare")
    api: Any = importer("training.bound_initialization")
    for name in ("training.bound_initialization", "training.factory", "data.training_preflight",
                 "data.bound_loader", "data.dataset", "data.reader", "data.schema", "data.scaler",
                 "models.cnn_transformer.model", "criterion.emd_loss"):
        module = importer(name)
        expected = ROOT.joinpath(*name.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError("project module origin differs: " + name)
        runtime[name] = {"origin": module.__file__}
    runtime["actual_python"] = {"executable": sys.executable, "prefix": sys.prefix, "base_prefix": sys.base_prefix}
    return api, runtime


class StageCheck:
    def __init__(self, ctx, own):
        self.ctx, self.own, self.ledger = ctx, own, None
        self.rows = []

    def bind_ledger(self, ledger):
        self.ledger = ledger

    def __call__(self, stage):
        from scripts.research.commoninit_capacity_profile.owned_scan import scan
        from scripts.research.commoninit_capacity_profile.wire import check, integer
        ctx = self.ctx
        check(ctx["deadline"])
        usage = self.own.memory()
        integer(usage["peak"], "actual lifetime RSS", 2952790016, 1)
        integer(usage["commit_peak_bytes"], "actual lifetime private commit", 2952790016, 1)
        owned = scan(ctx["root"], ctx["deadline"])
        if self.ledger is not None:
            self.ledger.check()
            integer(self.ledger.logical_io, "cumulative logical sourceIO", 12884901888)
            observer = self.ledger.device_observer
            if observer is not None and observer.metadata.get("cuda_initialized_by_entry") is True:
                observer.observe("entry:" + stage)
        self.rows.append({"stage": stage, "monotonic": check(ctx["deadline"]),
                          "usage": usage, "owned": owned})


def setup(ctx, claim, own, wire):
    wire.need(ctx["mode"] == "CAPACITY_SETUP" and ctx["go_status"] == "CAPACITY_PROFILE_RUN_GO",
              "real setup context lacks separately authorized GO")
    checker = StageCheck(ctx, own)
    api, runtime = activate(ctx, before_import=checker)
    from scripts.research.commoninit_capacity_profile.driver import setup_capacity
    from scripts.research.commoninit_capacity_profile.entry_contract import same_binding
    same_binding(claim, ctx["binding"])
    checker("after_verified_imports")
    value = dict(ctx["material"]["run_spec"])
    value["output_root"] = str(Path(ctx["root"]) / "run_output")
    retained = setup_capacity(api, api.BoundRunSpec.from_mapping(value), checker)
    held = retained["held"]
    checker("before_setup_facts")
    facts = {"status": "SETUP_FACTS_ONLY_NOT_WHOLE_SUCCESS", "binding": ctx["binding"],
        "actual_identity": claim, "absolute_deadline": ctx["deadline"], "runtime": runtime,
        "setup_completed": True, "both_generations_live": held.training_generation is not held.validation_generation,
        "shape": [1024, 80, 60], "dtype": "float32", "normalization": "relative",
        "internal_training_reserve_effective_bytes": 0, "optimizer_state_empty": not retained["optimizer"].state,
        "training_updates": 0, "forward_backward_calls": 0, "weights_published": False,
        "logical_source_io_bytes": held.ledger.logical_io, "stages": checker.rows,
        "public_phases": [{"name": p["name"], "status": p["status"]} for p in held.ledger.report["phases"]],
        "gpu": held.ledger.report["device_observations"],
        "generations": {role: {"generation_digest": generation.generation_digest,
            "bundle_digest": dataset.bound.bundle.digest, "windows": len(dataset), "features": dataset.num_features}
            for role, generation, dataset in (("training", held.training_generation, held.train_dataset),
                                              ("validation", held.validation_generation, held.val_dataset))}}
    wire.write(Path(ctx["root"]) / "SETUP_FACTS.json", facts, deadline=ctx["deadline"])
    checker("after_setup_facts")
    # Retained generations/model/batches remain strongly live through facts publication.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", required=True)
    parser.add_argument("--context-sha", required=True)
    args = parser.parse_args()
    ctx, claim, own, wire, state = prefix(args.context, args.context_sha)
    try:
        if ctx["mode"] == "STD_PREFIX_PROBE":
            wire.write(Path(ctx["root"]) / "PREFIX_PROBE_RESULT.json",
                       {"claim": claim, "audit": state, "heavy_imports_executed": False}, deadline=ctx["deadline"])
        else:
            setup(ctx, claim, own, wire)
        wire.check(ctx["deadline"])
    finally:
        own.close()


if __name__ == "__main__":
    main()
