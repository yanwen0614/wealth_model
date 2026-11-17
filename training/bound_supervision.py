"""Opt-in batch contract and evidence, independent of active data modules.

Producer owns source coverage, same-bundle labels and loader RNG observations.
Trainer verifies this declared epoch plan against batches it actually consumes.
Frozen metadata borrows tensors for a call; producers must not mutate them in flight.
"""
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import torch

from config.defaults import bins_to_centers


@dataclass(frozen=True)
class BindingIdentity:
    role: str
    spec_id: str
    bundle_id: str
    generation_id: str
    preprocessing_id: str

    def __post_init__(self):
        if self.role not in ("training", "validation"):
            raise ValueError("binding role must be training or validation")
        if any(not isinstance(v, str) or not v.strip() for v in asdict(self).values()):
            raise ValueError("binding identity fields must be nonempty strings")


def _check_samples(sample_ids: tuple[str, ...], label_dates: tuple[str, ...]):
    if not isinstance(sample_ids, tuple) or not isinstance(label_dates, tuple):
        raise TypeError("sample_ids and label_dates must be immutable tuples")
    if not sample_ids or len(sample_ids) != len(label_dates):
        raise ValueError("sample ids/date lengths must match and be nonempty")
    if any(not isinstance(s, str) or not s for s in sample_ids):
        raise ValueError("sample ids must be nonempty strings")
    for value in label_dates:
        if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
            raise ValueError("label_dates must be ISO YYYY-MM-DD")


@dataclass(frozen=True)
class BoundBatch:
    payload: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    sample_ids: tuple[str, ...]
    label_dates: tuple[str, ...]
    identity: BindingIdentity

    def __post_init__(self):
        _check_samples(self.sample_ids, self.label_dates)
        if not isinstance(self.payload, tuple) or len(self.payload) != 3:
            raise ValueError("bound payload must be (x, y_cls, y_ret)")


@dataclass(frozen=True)
class EpochPlan:
    identity: BindingIdentity
    epoch: int
    sample_ids: tuple[str, ...]
    label_dates: tuple[str, ...]
    loader_rng_start: str | None
    loader_rng_end: str | None = None

    def __post_init__(self):
        _check_samples(self.sample_ids, self.label_dates)
        if self.epoch < 0 or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("epoch must be nonnegative and planned ids unique")
        for value in (self.loader_rng_start, self.loader_rng_end):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("loader RNG summaries must be nonempty strings or None")


@dataclass(frozen=True)
class BoundSupervision:
    train_identity: BindingIdentity
    val_identity: BindingIdentity
    plan_provider: Callable[[str, int], EpochPlan]
    rng_end_provider: Callable[[str, int], str | None]

    def __post_init__(self):
        a, b = self.train_identity, self.val_identity
        if a.role != "training" or b.role != "validation":
            raise ValueError("expected identities must be training then validation")
        if any(getattr(a, k) == getattr(b, k) for k in ("spec_id", "bundle_id", "generation_id")):
            raise ValueError("train/val spec, bundle and generation must differ")

    def begin(self, role: str, epoch: int) -> "ConsumptionReceipt":
        if role not in ("training", "validation"):
            raise ValueError("unknown bound role")
        expected = self.train_identity if role == "training" else self.val_identity
        plan = self.plan_provider(role, epoch)
        if not isinstance(plan, EpochPlan) or plan.identity != expected or plan.epoch != epoch:
            raise ValueError("epoch plan identity/epoch mismatch")
        return ConsumptionReceipt(plan)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


class ConsumptionReceipt:
    """Confirm only after optimizer.step or validation forward/collection succeeds."""

    def __init__(self, plan: EpochPlan):
        self.plan = plan
        self._dates = dict(zip(plan.sample_ids, plan.label_dates, strict=True))
        self._seen: set[str] = set()
        self._order: list[str] = []
        self._batches: list[dict] = []
        self.status = "partial"
        self.duplicate_attempts = 0
        self.rng_end: str | None = None
        self.failure: str | None = None

    def validate(self, batch: BoundBatch):
        if self.status != "partial":
            raise ValueError("cannot consume a closed receipt")
        if not isinstance(batch, BoundBatch) or batch.identity != self.plan.identity:
            raise ValueError("bound batch role/identity mismatch")
        ids = batch.sample_ids
        duplicates = len(ids) - len(set(ids)) + len(set(ids) & self._seen)
        if duplicates:
            self.duplicate_attempts += duplicates
            raise ValueError("duplicate consumed/planned batch sample ids")
        if any(self._dates.get(s) != d for s, d in zip(ids, batch.label_dates, strict=True)):
            raise ValueError("sample id/date is not bound to epoch plan")
        x, y_cls, y_ret = batch.payload
        if any(not isinstance(t, torch.Tensor) for t in batch.payload):
            raise ValueError("bound payload must contain tensors")
        n = len(ids)
        if x.ndim != 3 or x.shape[0] != n or min(x.shape[1:]) < 1:
            raise ValueError("bound x must have shape [B,F,T]")
        if y_cls.shape != (n,) or y_ret.shape != (n,) or y_cls.dtype != torch.long:
            raise ValueError("bound labels must be y_cls int64[B], y_ret[B]")
        if not x.is_floating_point() or not y_ret.is_floating_point():
            raise ValueError("x/y_ret must be floating point")
        if any(not bool(torch.isfinite(t).all()) for t in batch.payload):
            raise ValueError("bound payload contains NaN/inf")
        if bool(((y_cls < 0) | (y_cls >= 52)).any()) or bool((y_ret.abs() > .5).any()):
            raise ValueError("bound labels require 52 classes and already clipped +/-0.5 y_ret")

    def confirm(self, batch: BoundBatch, batch_index: int, global_step: int):
        self.validate(batch)
        self._seen.update(batch.sample_ids)
        self._order.extend(batch.sample_ids)
        self._batches.append({"epoch": self.plan.epoch, "batch": batch_index, "global_step": global_step,
                              "count": len(batch.sample_ids), "order_sha256": _digest(batch.sample_ids),
                              "identity_sha256": _digest(asdict(batch.identity)),
                              "binding_sha256": _digest(list(zip(batch.sample_ids, batch.label_dates, strict=True)))})

    def finish(self, rng_end: str | None):
        self.rng_end = rng_end
        if len(self._seen) != len(self.plan.sample_ids) or self.duplicate_attempts:
            raise ValueError("partial epoch consumption: missing or duplicate sample ids")
        if not self.plan.loader_rng_start or not isinstance(rng_end, str) or not rng_end.strip():
            self.status = "unknown"
            raise ValueError("loader RNG observation UNKNOWN")
        if self.plan.loader_rng_end is not None and rng_end != self.plan.loader_rng_end:
            raise ValueError("loader RNG end observation mismatch")
        self.status = "completed"

    def summary(self) -> dict:
        return {"identity": asdict(self.plan.identity), "epoch": self.plan.epoch,
                "status": self.status, "count": len(self._order), "planned_count": len(self.plan.sample_ids),
                "missing_count": len(self.plan.sample_ids) - len(self._seen),
                "duplicate_attempts": self.duplicate_attempts, "order_sha256": _digest(self._order),
                "plan_sha256": _digest(list(zip(self.plan.sample_ids, self.plan.label_dates, strict=True))),
                "loader_rng_start": self.plan.loader_rng_start, "loader_rng_end": self.rng_end,
                "batches": [dict(b) for b in self._batches], "failure": self.failure}


def class_centers(bins: Sequence[float] | np.ndarray, num_classes: int) -> tuple[float, ...]:
    edges = np.asarray(bins, dtype=np.float64)
    if edges.ndim != 1 or edges.size != 51 or num_classes != 52 or not np.isfinite(edges).all():
        raise ValueError("bound supervision requires 51 finite bins and 52 classes")
    return tuple(bins_to_centers(edges))


def expected_return(logits: torch.Tensor, centers: Sequence[float]) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] != 52 or len(centers) != 52:
        raise ValueError("bound logits/centers require 52 classes")
    if not logits.is_floating_point() or not bool(torch.isfinite(logits).all()):
        raise ValueError("bound logits must be finite floating point")
    values = torch.as_tensor(centers, dtype=torch.float64, device=logits.device)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("centers must be finite")
    return (logits.detach().double().softmax(dim=1) @ values).cpu().numpy()


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    for start, end in zip(starts, ends, strict=True):
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
    return ranks


def daily_rank_ic(scores: Sequence[float], targets: Sequence[float],
                  label_dates: tuple[str, ...]) -> dict:
    """Equal-weight daily Spearman using average ranks for ties; reject nonfinite.

    Exclusions use exclusive precedence: too_small, constant_score, constant_target.
    No valid date raises, so an all-invalid epoch cannot select a checkpoint.
    """
    x, y = np.asarray(scores, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or len(label_dates) != len(x) or len(x) == 0:
        raise ValueError("RankIC score/target/date lengths must match")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("RankIC scores/targets contain NaN/inf")
    dates = np.asarray(label_dates)
    report: dict = {"valid_dates": 0, "too_small": 0, "constant_score": 0, "constant_target": 0}
    correlations = []
    for day in np.unique(dates):
        a, b = x[dates == day], y[dates == day]
        if len(a) < 2:
            report["too_small"] += 1
        elif np.ptp(a) == 0:
            report["constant_score"] += 1
        elif np.ptp(b) == 0:
            report["constant_target"] += 1
        else:
            ra, rb = _average_ranks(a), _average_ranks(b)
            ra, rb = ra - ra.mean(), rb - rb.mean()
            correlations.append(float(np.clip(np.dot(ra, rb) / np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)), -1, 1)))
    if not correlations:
        raise ValueError(f"RankIC has no valid cross sections: {report}")
    report.update(rank_ic=float(np.mean(correlations)), valid_dates=len(correlations))
    return report
