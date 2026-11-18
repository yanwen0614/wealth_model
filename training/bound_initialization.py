"""Explicit same-process fresh supervised initialization; no directory restore."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config.defaults import make_default_config
from data.bound_loader import BoundDataLoader, LoaderSpec, make_bound_loader, make_bound_supervision
from data.dataset import ParquetDataConfig
from data.reader import LEGACY_CONTEXT_MEMBERSHIP, PAST_ONLY_CONTEXT_MEMBERSHIP
from data.source_inventory import (
    InventoryLimits,
    build_source_inventory,
    explicit,
    plan_source_inventory,
    process_memory_usage,
)
from data.training_binding import SplitBounds
from data.training_preflight import (
    BoundDataset,
    BuildLimits,
    PreparedGeneration,
    bind_prepared_dataset,
    build_private_training_generation,
    plan_source_build,
)
from log_manager import LoggerManager
from training.bound_supervision import BoundSupervision
from training.factory import build_criterion, build_model, build_optimizer_scheduler
from training.trainer import Trainer


@dataclass(frozen=True)
class InitializationBudget:
    max_logical_io_bytes: int
    max_peak_bytes: int
    max_artifact_bytes: int
    narrow_io_bytes: int = 128*1024**2
    wide_io_bytes: int = 4*1024**3
    metadata_io_bytes: int = 8*1024**2
    training_reserve_bytes: int = 128*1024**2
    checkpoint_reserve_bytes: int = 1024**2
    max_seconds: int = 120
    gpu_max_reserved_peak_bytes: int | None = None
    gpu_min_free_bytes: int | None = None

    def __post_init__(self):
        values = asdict(self)
        for key in ("gpu_max_reserved_peak_bytes","gpu_min_free_bytes"):
            if values[key] is None:
                values.pop(key)
        if any(type(value) is not int or value <= 0 for value in values.values()):
            raise ValueError("explicit positive initialization budgets required")


@dataclass(frozen=True)
class BoundRunSpec:
    source: str
    output_root: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    budget: InitializationBudget
    batch_size: int = 1024
    epochs: int = 2
    seed: int = 42
    learning_rate: float = 1.2e-3
    build_only: bool = False
    model: tuple[tuple[str, Any], ...] = ()
    device: str = "cpu"
    cublas_workspace_config: str | None = None
    context_membership: str = LEGACY_CONTEXT_MEMBERSHIP

    def __post_init__(self):
        if type(self.source) is not str or type(self.output_root) is not str or type(self.budget) is not InitializationBudget:
            raise TypeError("explicit source/output/budget required")
        if type(self.context_membership) is not str or self.context_membership not in (
                LEGACY_CONTEXT_MEMBERSHIP, PAST_ONLY_CONTEXT_MEMBERSHIP):
            raise ValueError("explicit canonical context_membership required")
        if type(self.device) is not str or (self.device != "cpu" and re.fullmatch(r"cuda:(0|[1-9][0-9]*)",self.device) is None):
            raise ValueError("explicit device must be cpu or canonical cuda:N")
        if self.device != "cpu":
            if self.budget.gpu_max_reserved_peak_bytes is None or self.budget.gpu_min_free_bytes is None:
                raise ValueError("explicit GPU budgets required for cuda")
            if self.cublas_workspace_config not in (":4096:8",":16:8"):
                raise ValueError("explicit supported CUBLAS workspace configuration required")
        elif self.cublas_workspace_config is not None:
            raise ValueError("CUBLAS workspace configuration requires explicit cuda device")
        source, output = explicit(self.source), explicit(self.output_root)
        if source.is_dir():
            raise ValueError("source file required; no generation directory restore")
        if any((output/name).exists() for name in ("complete.json","layout.json","config.json","inventory.json")):
            raise ValueError("output root cannot be a previous run/generation/inventory")
        object.__setattr__(self,"source",str(source))
        object.__setattr__(self,"output_root",str(output))
        for value in (self.train_start,self.train_end,self.val_start,self.val_end):
            if type(value) is not str or date.fromisoformat(value).isoformat() != value:
                raise ValueError("canonical ISO split dates required")
        if not self.train_start <= self.train_end < self.val_start <= self.val_end:
            raise ValueError("training and validation ranges must be disjoint and ordered")
        if self.seed != 42 or self.learning_rate != 1.2e-3 or type(self.build_only) is not bool:
            raise ValueError("fresh bound initialization requires seed42/lr1.2e-3")
        if type(self.batch_size) is not int or not 0 < self.batch_size <= 1024 or type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("positive epochs and bounded batch size required")
        allowed = {"d_model","nhead","num_encoder_layers","cnn_out_channels","cnn_kernel_sizes","dropout_rate"}
        if type(self.model) is not tuple or any(type(e) is not tuple or len(e)!=2 for e in self.model):
            raise TypeError("model overrides must be immutable entries")
        if len(dict(self.model)) != len(self.model) or any(k not in allowed for k,_ in self.model):
            raise ValueError("unknown/duplicate model override")
        for key,value in self.model:
            if key == "cnn_kernel_sizes":
                if type(value) is not tuple or not value or any(type(v) is not int or v<=0 for v in value):
                    raise ValueError("positive immutable kernel sizes required")
            elif key == "dropout_rate":
                if type(value) not in (int,float) or not 0 <= value < 1:
                    raise ValueError("invalid dropout")
            elif type(value) is not int or value <= 0:
                raise ValueError("positive integer model dimensions required")

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> BoundRunSpec:
        try:
            values = dict(value)
            values["budget"] = InitializationBudget(**values["budget"])
            model = values.pop("model",{})
            values["model"] = tuple((k,tuple(v) if isinstance(v,list) else v) for k,v in model.items())
            return cls(**values)
        except (KeyError,TypeError,AttributeError) as exc:
            raise ValueError("invalid explicit run spec; restore/live-object inputs unsupported") from exc


def read_run_spec(path: str | Path) -> BoundRunSpec:
    path = explicit(path)
    if not path.is_file() or path.stat().st_size > 1024**2:
        raise ValueError("explicit bounded run-spec JSON file required")
    return BoundRunSpec.from_mapping(json.loads(path.read_text(encoding="utf-8")))


def validate_execution_device(spec: BoundRunSpec) -> dict[str, Any]:
    """Validate explicit selection before builds; CPU never inspects CUDA state."""
    if spec.device == "cpu":
        return {"device":"cpu","cuda_initialized_by_entry":False}
    if torch.cuda.is_initialized():
        raise ValueError("fresh CUDA protocol requires an uninitialized CUDA context")
    workspace = spec.cublas_workspace_config
    assert workspace is not None
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG",workspace) != workspace:
        raise ValueError("CUBLAS workspace environment conflicts with explicit protocol")
    if any(os.environ.get(key) == "1" for key in
           ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE","NVIDIA_TF32_OVERRIDE")):
        raise ValueError("TF32 environment override conflicts with explicit protocol")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    if not torch.cuda.is_available():
        raise ValueError("requested CUDA unavailable; CPU fallback forbidden")
    ordinal = int(spec.device.split(":")[1])
    if ordinal >= torch.cuda.device_count():
        raise ValueError("requested CUDA ordinal unavailable; fallback forbidden")
    return {"device":spec.device,"ordinal":ordinal,"cublas_workspace_config":workspace,
            "cuda_initialized_by_entry":False}


def _replace_report_with_retry(temporary: Path, destination: Path, *, deadline: float) -> None:
    """Retry only observed Windows rename denials, within the existing deadline."""
    retry_until = min(time.monotonic()+.25,deadline)
    first_error: OSError | None = None
    while True:
        try:
            temporary.replace(destination)
            return
        except OSError as exc:
            if getattr(exc,"winerror",None) not in (5,32):
                raise
            if first_error is None:
                first_error = exc
            remaining = retry_until-time.monotonic()
            if remaining <= 0:
                raise first_error
            time.sleep(min(.01,remaining))
            if time.monotonic() >= retry_until:
                raise first_error


class PhaseLedger:
    """Business states and measured public counters; native exit belongs outside."""
    def __init__(self, spec: BoundRunSpec, run_dir: str):
        self.spec, self.root = spec, Path(run_dir)
        self.started = time.monotonic()
        self.logical_io = 0
        self.device_observer: DeviceObserver | None = None
        self.report: dict[str, Any] = {"status":"preparing","completed":False,"phases":[],
               "native_exit":"UNKNOWN: external held supervisor only","os_io":"UNKNOWN","import_io":"UNKNOWN",
               "requested_device":spec.device}
        if spec.context_membership == PAST_ONLY_CONTEXT_MEMBERSHIP:
            self.report["context_membership"] = spec.context_membership
        core = distribution("backtest-core")
        self.report["runtime"] = {"python_executable":sys.executable,"python_prefix":sys.prefix,
            "torch_version":torch.__version__,"torch_origin":torch.__file__,
            "backtest_core_distribution_version":core.version,
            "backtest_core_distribution_root":str(core.locate_file("")),
            "backtest_core_imported":"backtest_core" in sys.modules,
            "entry_helper_origin":__file__}
        self.save()

    def save(self):
        usage = process_memory_usage()
        self.report.update(logical_io_bytes=self.logical_io,peak_rss_bytes=usage.peak_working_set_bytes,
                           current_working_set_bytes=usage.current_working_set_bytes,
                           memory_measurement=usage.measurement,
                           elapsed_seconds=time.monotonic()-self.started)
        temporary = self.root/"bound_initialization.pending"
        temporary.write_text(json.dumps(self.report,indent=2,allow_nan=False),encoding="utf-8")
        _replace_report_with_retry(temporary,self.root/"bound_initialization.json",
                                   deadline=self.started+self.spec.budget.max_seconds)

    def artifact_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def check(self, *, reserve_rss=0, reserve_artifact=0, reserve_io=0):
        b = self.spec.budget
        if process_memory_usage().peak_working_set_bytes+reserve_rss > b.max_peak_bytes:
            raise ValueError("initialization RSS budget/reservation exceeded")
        if self.logical_io+reserve_io > b.max_logical_io_bytes:
            raise ValueError("initialization cumulative logical IO budget exceeded")
        if self.artifact_bytes()+reserve_artifact > b.max_artifact_bytes:
            raise ValueError("initialization artifact budget/reservation exceeded")
        if time.monotonic()-self.started > b.max_seconds:
            raise TimeoutError("initialization deadline exceeded")

    def charge(self, observed: int):
        if type(observed) is not int or observed < 0:
            raise ValueError("logical IO measurement must be nonnegative integer")
        self.logical_io += observed
        self.check()

    @contextmanager
    def phase(self, name: str):
        usage = process_memory_usage()
        record: dict[str, Any] = {"name":name,"status":"running","native_exit":"UNKNOWN",
            "start_current_working_set_bytes":usage.current_working_set_bytes,
            "start_peak_working_set_bytes":usage.peak_working_set_bytes,
            "memory_measurement":usage.measurement}
        self.report["phases"].append(record)
        self.save()
        start = time.monotonic()
        try:
            self.check()
            yield record
            if self.device_observer is not None:
                self.device_observer.observe("phase_closure:"+name)
            self.check()
            record["status"] = "succeeded"
        except BaseException as exc:
            record.update(status="partial",error=type(exc).__name__,detail=str(exc),
                          unreturned_public_metrics="UNKNOWN")
            self.report.update(status="partial",completed=False)
            raise
        finally:
            usage = process_memory_usage()
            record.update(seconds=time.monotonic()-start,
                          end_current_working_set_bytes=usage.current_working_set_bytes,
                          end_peak_working_set_bytes=usage.peak_working_set_bytes)
            self.save()


class DeviceObserver:
    """Synchronized sampled guards, not allocation limits or exclusive ownership."""
    def __init__(self, ledger: PhaseLedger, metadata: dict[str, Any]):
        self.ledger, self.spec, self.metadata = ledger, ledger.spec, metadata
        self.ordinal = metadata.get("ordinal")
        ledger.report.update(device=metadata,device_observations=[])

    def initialize(self):
        if self.spec.device == "cpu":
            return
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True,warn_only=False)
        self.metadata["backend_policy"] = {"seed":42,"cudnn_benchmark":False,"cudnn_deterministic":True,
            "cudnn_allow_tf32":False,"matmul_allow_tf32":False,"deterministic_algorithms":True,
            "deterministic_warn_only":False,"cublas_workspace_config":self.spec.cublas_workspace_config}
        torch.cuda.set_device(self.ordinal)
        self.metadata["cuda_initialized_by_entry"] = True
        properties = torch.cuda.get_device_properties(self.ordinal)
        self.metadata.update(name=properties.name,total_memory_bytes=properties.total_memory)
        torch.cuda.manual_seed(self.spec.seed)
        torch.cuda.reset_peak_memory_stats(self.ordinal)
        self.observe("context")
        self.metadata["rng_at_context"] = self.rng_digests()

    def rng_digests(self) -> dict[str, str]:
        result = {"cpu":hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()}
        if self.spec.device != "cpu":
            result[self.spec.device] = hashlib.sha256(torch.cuda.get_rng_state(self.spec.device).numpy().tobytes()).hexdigest()
        return result

    def observe(self, boundary: str):
        self.ledger.check()
        if self.spec.device == "cpu":
            return
        record: dict[str, Any] = {"boundary":boundary,"device":self.spec.device,"status":"running",
            "native_exit":"UNKNOWN","free_scope":"whole selected device; not exclusive process ownership"}
        record.update({key:"UNKNOWN" for key in ("allocated_bytes","reserved_bytes","peak_allocated_bytes",
                                                "peak_reserved_bytes","free_bytes","total_bytes")})
        self.ledger.report["device_observations"].append(record)
        try:
            torch.cuda.synchronize(self.ordinal)
            free,total = torch.cuda.mem_get_info(self.ordinal)
            record.update(allocated_bytes=torch.cuda.memory_allocated(self.ordinal),
                reserved_bytes=torch.cuda.memory_reserved(self.ordinal),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(self.ordinal),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(self.ordinal),free_bytes=free,total_bytes=total)
            b = self.spec.budget
            assert b.gpu_max_reserved_peak_bytes is not None and b.gpu_min_free_bytes is not None
            if record["peak_reserved_bytes"] > b.gpu_max_reserved_peak_bytes or free < b.gpu_min_free_bytes:
                raise ValueError("GPU reserved peak/free budget exceeded")
            self.ledger.check()
            record["status"] = "succeeded"
        except BaseException as exc:
            record.update(status="partial",error=type(exc).__name__,detail=str(exc))
            self.ledger.report.update(status="partial",completed=False)
            raise
        finally:
            usage = process_memory_usage()
            record.update(elapsed_seconds=time.monotonic()-self.ledger.started,
                          process_peak_rss_bytes=usage.peak_working_set_bytes,
                          current_working_set_bytes=usage.current_working_set_bytes)
            self.ledger.save()


@dataclass(frozen=True)
class PreparedInitialization:
    run_spec: BoundRunSpec
    logger_manager: LoggerManager
    ledger: PhaseLedger
    training_generation: PreparedGeneration
    validation_generation: PreparedGeneration
    train_dataset: BoundDataset
    val_dataset: BoundDataset
    train_loader: BoundDataLoader
    val_loader: BoundDataLoader
    supervision: BoundSupervision


def _role_cfg(spec: BoundRunSpec, role: str) -> ParquetDataConfig:
    if role not in ("training", "validation"):
        raise ValueError("canonical supervised role required")
    start,end = (spec.train_start,spec.train_end) if role=="training" else (spec.val_start,spec.val_end)
    return ParquetDataConfig(parquet_path=spec.source,start_date=start,end_date=end,role=role,
             normalize="relative",label_mode="excess",cs_rank=True,mkt_factors=True,
             batch_size=spec.batch_size,num_workers=0,cache_enabled=False,
             context_membership=spec.context_membership)


def _build_role(spec: BoundRunSpec, ledger: PhaseLedger, role: str) -> PreparedGeneration:
    cfg, b = _role_cfg(spec,role), spec.budget
    reserve = 0 if spec.build_only else b.training_reserve_bytes
    peak_limit = b.max_peak_bytes-reserve
    if peak_limit <= 0:
        raise ValueError("training reservation leaves no build RSS budget")
    remaining = b.max_logical_io_bytes-ledger.logical_io
    limits = InventoryLimits(min(b.narrow_io_bytes,remaining),peak_limit,b.max_artifact_bytes-ledger.artifact_bytes())
    with ledger.phase("source_"+role) as phase:
        plan = plan_source_inventory(spec.source,cfg,limits,metadata_io_limit=min(b.metadata_io_bytes,remaining))
        ledger.charge(plan.metadata_read_bytes)
        phase.update(planning_metadata_logical_bytes=plan.metadata_read_bytes,
                     narrow_chunk_compressed_bytes=plan.compressed_bytes,metadata_reserve_bytes=plan.metadata_reserve_bytes)
        ledger.check(reserve_io=plan.compressed_bytes+plan.metadata_reserve_bytes)
    with ledger.phase("narrow_"+role) as phase:
        inventory = build_source_inventory(plan,inventory_ref=ledger.root/("inventory_"+role))
        observed = json.loads(inventory.report_json)
        ledger.charge(observed["logical_read_bytes"])
        phase.update(inventory_digest=inventory.digest,selected_rows=inventory.row_count,
                     inventory_owned_bytes=inventory.owned_bytes,measurements=observed)
    with ledger.phase("wide_plan_"+role) as phase:
        remaining = b.max_logical_io_bytes-ledger.logical_io
        wide_limits = BuildLimits(min(b.wide_io_bytes,remaining),peak_limit,
                                  b.max_artifact_bytes-ledger.artifact_bytes())
        loader = LoaderSpec(sampler="random" if role=="training" else "sequential",shuffle=role=="training",
                            seed=42,batch_size=spec.batch_size)
        assert cfg.start_date is not None and cfg.end_date is not None
        wide = plan_source_build(spec.source,cfg,wide_limits,inventory=inventory,
             supervised_train_bounds=(spec.train_start,spec.train_end),
             split_bounds=SplitBounds(cfg.start_date,cfg.end_date,cfg.end_date),loader_spec=loader,
             full_source_sha256=False,metadata_io_limit=min(remaining,b.metadata_io_bytes))
        ledger.charge(wide.metadata_planning_bytes)
        phase.update(estimated_peak_bytes=wide.estimated_peak_bytes,estimated_artifact_bytes=wide.estimated_artifact_bytes,
                     inventory_owned_bytes=inventory.owned_bytes,memory_estimates=dict(wide.memory_components),
                     metadata_logical_bytes=wide.metadata_planning_bytes)
        expected_io = sum(p.compressed_bytes for p in wide.passes)-wide.metadata_planning_bytes
        checkpoint = 0 if spec.build_only else b.checkpoint_reserve_bytes
        assert wide.estimated_artifact_bytes is not None
        ledger.check(reserve_io=expected_io,reserve_artifact=wide.estimated_artifact_bytes+checkpoint)
        if wide.estimated_peak_bytes > peak_limit:
            raise ValueError("wide estimate plus live stores/training reservation exceeds RSS budget")
    with ledger.phase(role+"_wide") as phase:
        prepared = build_private_training_generation(wide,generation_ref=ledger.root/("generation_"+role))
        report = json.loads(prepared.report_json)
        ledger.charge(report["projection_io"]["logical_read_bytes"])
        if prepared.production.status != "PASS":
            raise ValueError("fresh generation failed binding qualification")
        owned = sum(len(a.data) for _,a in prepared.store)
        owned += sum(len(a.data) for _,a in prepared.bundle.index.arrays+prepared.bundle.contributors.arrays)
        phase.update(generation_digest=prepared.generation_digest,bundle_digest=prepared.bundle.digest,
                     owned_payload_bytes=owned,inventory_owned_bytes=inventory.owned_bytes,
                     live_owned_bytes=owned+inventory.owned_bytes,
                     wide_measurements=report["projection_io"],resume="unsupported")
    return prepared


def prepare_bound_initialization(run_spec: BoundRunSpec) -> PreparedInitialization:
    """Fresh live objects only. An on-disk generation is never a constructor."""
    if type(run_spec) is not BoundRunSpec:
        raise TypeError("BoundRunSpec required; directory/pickle restore unsupported")
    manager = LoggerManager(log_dir=run_spec.output_root)
    ledger = PhaseLedger(run_spec,manager.run_log_dir)
    try:
        with ledger.phase("device") as phase:
            metadata = validate_execution_device(run_spec)
            observer = DeviceObserver(ledger,metadata)
            ledger.device_observer = observer
            observer.initialize()
            phase.update(selection=metadata)
        training = _build_role(run_spec,ledger,"training")
        validation = _build_role(run_spec,ledger,"validation")
        with ledger.phase("bind") as phase:
            train_ds,train_receipt = bind_prepared_dataset(training,training.spec,training.generation_digest,
                                                          expected_role="training")
            val_ds,val_receipt = bind_prepared_dataset(validation,validation.spec,validation.generation_digest,
                                                      expected_role="validation")
            train_loader,val_loader = make_bound_loader(train_ds),make_bound_loader(val_ds)
            supervision = make_bound_supervision(train_loader,val_loader)
            phase.update(receipts={"training":asdict(train_receipt),"validation":asdict(val_receipt)},
                         identities={"training":asdict(train_loader.identity),"validation":asdict(val_loader.identity)})
        ledger.report.update(status="prepared_in_process",completed=False,
                             ownership="two live PreparedGeneration/BoundDataset/loaders; no disk resume credit")
        ledger.save()
        return PreparedInitialization(run_spec,manager,ledger,training,validation,train_ds,val_ds,
                                      train_loader,val_loader,supervision)
    except BaseException:
        ledger.report.update(status="partial",completed=False)
        ledger.save()
        raise


def _final_config(held: PreparedInitialization) -> dict[str, Any]:
    spec = held.run_spec
    train_ds,val_ds = held.train_dataset,held.val_dataset
    if train_ds.num_features != 80 or val_ds.num_features != 80 or train_ds.preprocessing_id != val_ds.preprocessing_id:
        raise ValueError("observed F80/preprocessing family differs")
    cfg = make_default_config()
    cfg.update(run_log_dir=held.logger_manager.run_log_dir,MODEL="cnn_transformer",DEVICE=spec.device,
        SEED=spec.seed,EPOCHS=spec.epochs,LEARNING_RATE=spec.learning_rate,WEIGHT_DECAY=1e-5,
        BATCH_SIZE=spec.batch_size,NUM_WORKERS=0,SEQ_LEN=60,HORIZON=10,num_classes=52,
        NORMALIZE="relative",LABEL_MODE="excess",scheduler="CosineWarmup",WARMUP_EPOCHS=3,
        EARLY_STOP_METRIC="rank_ic",EARLY_STOP_MODE="max",DUAL_HEAD=False,PURE_REG=False,
        GATE_HEAD=False,SAMPLE_WEIGHT=False,CACHE_ENABLED=False,PARQUET_PATH=spec.source,
        TRAIN_START=spec.train_start,TRAIN_END=spec.train_end,VAL_START=spec.val_start,VAL_END=spec.val_end,
        BINS=list(train_ds.preprocessing_metadata["bins"]))
    model = dict(cfg["CNNTransformerConfig"])
    model.update(dict(spec.model))
    model.update(featurenum=train_ds.num_features,seq_len=60,num_classes=52,gate_head=False)
    cfg["CNNTransformerConfig"] = model
    run_spec_values = asdict(spec)
    if spec.context_membership == LEGACY_CONTEXT_MEMBERSHIP:
        run_spec_values.pop("context_membership")
    else:
        cfg["CONTEXT_MEMBERSHIP"] = spec.context_membership
    cfg["bound_initialization"] = {"run_spec":run_spec_values,"test_evaluated":False,
        "device":held.ledger.report["device"],
        "preprocessing":train_ds.preprocessing_metadata,
        "roles":{role:{"spec":asdict(gen.spec),"identity":asdict(loader.identity),
                 "loader_spec":json.loads(gen.config_json)["loader"]}
                 for role,gen,loader in (("training",held.training_generation,held.train_loader),
                                        ("validation",held.validation_generation,held.val_loader))}}
    return json.loads(json.dumps(cfg,allow_nan=False,default=lambda value:value.tolist() if isinstance(value,np.ndarray) else value))


@dataclass(frozen=True)
class InitializationResult:
    held: PreparedInitialization
    trainer: Trainer | None
    status: str


def execute_bound_initialization(run_spec: BoundRunSpec) -> InitializationResult:
    held = prepare_bound_initialization(run_spec)
    ledger,spec = held.ledger,held.run_spec
    trainer = None
    try:
        cfg = _final_config(held)
        with ledger.phase("configuration") as phase:
            phase["path"] = held.logger_manager.save_config(cfg)
        if spec.build_only:
            with ledger.phase("closure") as phase:
                phase.update(training_receipts="not created",model_initialized=False,optimizer_steps=0)
            ledger.report.update(status="build_only",completed=False)
            ledger.save()
            return InitializationResult(held,None,"build_only")
        with ledger.phase("model") as phase:
            ledger.check(reserve_rss=spec.budget.training_reserve_bytes,
                         reserve_artifact=spec.budget.checkpoint_reserve_bytes)
            random.seed(spec.seed)
            np.random.seed(spec.seed)
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(spec.seed).get_state())
            torch.set_num_threads(1)
            observer = ledger.device_observer
            assert observer is not None
            phase["rng_before_model"] = observer.rng_digests()
            model,_model_cfg = build_model(cfg,actual_featurenum=held.train_dataset.num_features)
            parameter_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
            buffer_bytes = sum(p.numel()*p.element_size() for p in model.buffers())
            estimate = parameter_bytes*3+buffer_bytes+65536
            if estimate > spec.budget.checkpoint_reserve_bytes:
                raise ValueError("declared checkpoint reservation below model/optimizer estimate")
            phase.update(model_parameter_bytes=parameter_bytes,model_buffer_bytes=buffer_bytes,
                         estimated_optimizer_state_bytes=parameter_bytes*2,estimated_checkpoint_bytes=estimate)
            criterion = build_criterion(cfg)
            optimizer,scheduler = build_optimizer_scheduler(model,cfg)
            trainer = Trainer(model,cfg,held.train_loader,held.val_loader,criterion,optimizer,scheduler,
                               bound_supervision=held.supervision,bound_device_observer=observer.observe)
            observer.observe("model_and_criterion")
            phase["rng_after_model"] = observer.rng_digests()
        with ledger.phase("training") as phase:
            handles = [model.register_forward_pre_hook(lambda *_:ledger.check()),
                       model.register_forward_hook(lambda *_:ledger.check()),
                       optimizer.register_step_pre_hook(lambda *_:ledger.check()),
                       optimizer.register_step_post_hook(lambda *_:ledger.check())]
            try:
                trainer.train()
            finally:
                for handle in handles:
                    handle.remove()
                phase.update(global_step=trainer.global_step,receipts=trainer.bound_receipts,
                             rank_ic=trainer.bound_rank_ics,bound_completed=trainer.bound_completed)
        with ledger.phase("closure") as phase:
            if (not trainer.bound_completed or not trainer.bound_receipts
                    or any(r["status"] != "completed" for r in trainer.bound_receipts)):
                raise ValueError("all actual role receipts must be completed before publication")
            checkpoint = Path(held.logger_manager.run_log_dir)/"best_model.pth"
            phase.update(selected_epoch=trainer.best_selected_epoch,checkpoint_bytes=checkpoint.stat().st_size,
                         checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                          already_loaded_by="Trainer; no entrypoint reload",test_evaluated=False)
            assert ledger.device_observer is not None
            phase["rng_after_consumption"] = ledger.device_observer.rng_digests()
        ledger.report.update(status="completed",completed=True)
        ledger.save()
        return InitializationResult(held,trainer,"completed")
    except BaseException:
        ledger.report.update(status="partial",completed=False)
        ledger.save()
        raise
