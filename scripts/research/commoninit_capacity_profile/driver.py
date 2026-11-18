"""Setup blueprint. CLI unconditionally rejects real execution before Torch import."""
from contextlib import contextmanager

from .policy import MODEL, need, refuse_real_run, require_profile_spec


def denied(*_args, **_kwargs):
    raise RuntimeError("capacity setup forbids train/forward/backward/step/weight publication")


@contextmanager
def no_training(api):
    t = api.torch
    targets = [(api.Trainer, "train"), (t.nn.Module, "__call__"),
        (t.Tensor, "backward"), (t.autograd, "backward"), (t.autograd, "grad"),
        (t.optim.AdamW, "step"), (t, "save")]
    originals = [(obj, name, getattr(obj, name)) for obj, name in targets]
    try:
        for obj, name, _ in originals:
            setattr(obj, name, denied)
        yield
    finally:
        for obj, name, original in reversed(originals):
            setattr(obj, name, original)


@contextmanager
def stage_checks(api, check):
    """Process-private instrumentation; leave the pinned production files untouched."""
    original = api.PhaseLedger.phase

    @contextmanager
    def phase(ledger, name):
        if hasattr(check, "bind_ledger"):
            check.bind_ledger(ledger)
        check("before_" + name)
        ledger.check()
        with original(ledger, name) as record:
            yield record
        ledger.check()
        check("after_" + name)

    api.PhaseLedger.phase = phase
    try:
        yield
    finally:
        api.PhaseLedger.phase = original


def setup_capacity(api, spec, check):
    """Callable only by a future audited launcher; no full-training capacity claim."""
    require_profile_spec(spec)
    with no_training(api), stage_checks(api, check):
        check("before_public_prepare")
        held = api.prepare_bound_initialization(spec)
        if hasattr(check, "bind_ledger"):
            check.bind_ledger(held.ledger)
        held.ledger.report.update(capacity_scope="SETUP_ONLY_NOT_FULL_TRAINING",
            profile_internal_training_reserve_effective_bytes=0,
            declared_production_training_reserve_bytes=1073741824,
            profile_generations_reusable_for_training=False)
        held.ledger.save()
        retained = {"held": held}
        need(held.training_generation is not held.validation_generation, "two fresh live generations required")
        need(held.train_dataset.num_features == held.val_dataset.num_features == 80,
             "both bound datasets must be F80")
        need(held.train_dataset.preprocessing_id == held.val_dataset.preprocessing_id,
             "train/validation preprocessing differs")
        cfg = api.make_default_config()
        cfg.update(MODEL="cnn_transformer", DEVICE=spec.device, NORMALIZE="relative",
            SEED=42, LABEL_MODE="excess", PATIENCE=10, SAMPLE_WEIGHT=False,
            EARLY_STOP_METRIC="rank_ic", EARLY_STOP_MODE="max", CACHE_ENABLED=False,
            BATCH_SIZE=1024, NUM_WORKERS=0, SEQ_LEN=60, HORIZON=10, num_classes=52,
            LEARNING_RATE=.0012, WEIGHT_DECAY=1e-5, EPOCHS=12, WARMUP_EPOCHS=3,
            scheduler="CosineWarmup", PURE_REG=False, DUAL_HEAD=False, GATE_HEAD=False)
        cfg["CNNTransformerConfig"] = {**cfg.get("CNNTransformerConfig", {}), **MODEL,
                                      "featurenum": 80, "seq_len": 60, "num_classes": 52}
        check("before_seed_and_loader_order")
        api.random.seed(42)
        api.np.random.seed(42)
        api.torch.set_rng_state(api.torch.Generator(device="cpu").manual_seed(42).get_state())
        api.torch.set_num_threads(1)
        held.train_loader.epoch_plan("training", 0)
        check("before_batch_collation")
        iterator = iter(held.train_loader)
        retained["loader_iterator"] = iterator
        batch = next(iterator)
        retained["cpu_batch"] = batch
        need(tuple(batch.payload[0].shape) == (1024, 80, 60), "full original F80/T60 batch required")
        need(batch.payload[0].dtype == api.torch.float32, "FP32 batch required")
        check("before_cuda_batch_transfer")
        retained["device_batch"] = tuple(t.to(spec.device) for t in batch.payload)
        check("before_model_setup")
        model, model_cfg = api.build_model(cfg, actual_featurenum=80)
        need(all(p.dtype == api.torch.float32 for p in model.parameters()), "FP32 model required")
        retained.update(model=model, model_config=model_cfg)
        check("before_criterion_setup")
        retained["criterion"] = api.build_criterion(cfg).to(spec.device)
        check("before_optimizer_scheduler_setup")
        optimizer, scheduler = api.build_optimizer_scheduler(model, cfg)
        need(not optimizer.state, "optimizer state must remain empty")
        retained.update(optimizer=optimizer, scheduler=scheduler, config=cfg)
        held.ledger.device_observer.observe("capacity_setup_only")
        held.ledger.check()
        check("both_generations_batch_model_still_live")
        return retained


if __name__ == "__main__":
    refuse_real_run()
