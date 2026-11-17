"""Actual indexed DataLoader batches and observed epoch RNG for v2 bindings."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler

if TYPE_CHECKING:
    from data.training_preflight import BoundDataset
    from training.bound_supervision import BindingIdentity, BoundBatch, BoundSupervision, EpochPlan


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class LoaderSpec:
    sampler: str = "sequential"
    shuffle: bool = False
    seed: int = 42
    batch_size: int = 64
    num_workers: int = 0
    pin_memory: bool = False
    drop_last: bool = False

    def __post_init__(self) -> None:
        if type(self.sampler) is not str or self.sampler not in ("sequential", "random"):
            raise ValueError("sampler must be sequential or random")
        if any(type(v) is not bool for v in (self.shuffle, self.pin_memory, self.drop_last)):
            raise TypeError("loader flags must be bool")
        if self.shuffle != (self.sampler == "random"):
            raise ValueError("sampler/shuffle conflict")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("loader seed must be a nonnegative int64")
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("positive batch size required")
        if type(self.num_workers) is not int or self.num_workers != 0 or self.pin_memory:
            raise ValueError("bound loader requires workers0/pinfalse")

    def to_config(self) -> dict[str, Any]:
        return {**asdict(self), "seed_digest": _digest(self.seed)}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> LoaderSpec:
        values = dict(config)
        seed_digest = values.pop("seed_digest", None)
        spec = cls(**values)
        if seed_digest != _digest(spec.seed):
            raise ValueError("loader seed digest differs")
        return spec


def binding_identity(dataset: BoundDataset) -> BindingIdentity:
    # Canonical import is lazy: training's package facade imports Trainer/data.
    from training.bound_supervision import BindingIdentity

    return BindingIdentity(dataset.prepared.spec.role, _digest(asdict(dataset.prepared.spec)),
                           dataset.bound.bundle.digest, dataset.prepared.generation_digest,
                           dataset.preprocessing_id)


@dataclass(frozen=True)
class MetadataSamples(Dataset):
    bound_dataset: BoundDataset
    identity: BindingIdentity

    def __post_init__(self) -> None:
        from data.training_preflight import BoundDataset

        if type(self.bound_dataset) is not BoundDataset or self.identity != binding_identity(self.bound_dataset):
            raise ValueError("metadata adapter/bound dataset identity differs")

    def __len__(self) -> int:
        return len(self.bound_dataset)

    def __getitem__(self, index: int):
        sample_id = str(index)
        return sample_id, self.bound_dataset.label_dates((sample_id,))[0], self.bound_dataset[index]

    def collate(self, items):
        from training.bound_supervision import BoundBatch

        if not items or len(items) > self.bound_dataset.batch_size:
            raise ValueError("metadata batch exceeds frozen batch bounds")
        ids = tuple(item[0] for item in items)
        dates = tuple(item[1] for item in items)
        if dates != self.bound_dataset.label_dates(ids):
            raise ValueError("actual indexed batch dates differ from bound bundle")
        payload = (torch.stack([item[2][0] for item in items]),
                   torch.stack([item[2][1] for item in items]), torch.stack([item[2][2] for item in items]))
        return BoundBatch(payload, ids, dates, self.identity)


class _EpochSampler(Sampler[int]):
    """The actual sampler prepares exactly one order and executes it once."""
    def __init__(self, count: int, spec: LoaderSpec):
        self.count, self.spec = count, spec
        self.generator = torch.Generator(device="cpu").manual_seed(spec.seed)
        self.order: tuple[int, ...] | None = None
        self.started = self.exhausted = False

    def prepare(self) -> tuple[int, ...]:
        indices = torch.randperm(self.count, generator=self.generator).tolist() if self.spec.shuffle else range(self.count)
        self.order = tuple(int(i) for i in indices)
        self.started = self.exhausted = False
        return self.order

    def __iter__(self):
        if self.order is None or self.started:
            raise ValueError("sampler epoch must be prepared exactly once")
        self.started = True
        yield from self.order
        self.exhausted = True

    def __len__(self):
        return self.count


class BoundDataLoader(DataLoader):
    """A real CPU DataLoader whose actual sampler and metadata share one epoch."""
    def __init__(self, dataset: BoundDataset, spec: LoaderSpec):
        if type(spec) is not LoaderSpec:
            raise TypeError("immutable LoaderSpec required")
        if dataset.prepared.spec.schema != "sample_binding_v2":
            raise ValueError("supervised loader requires v2 binding")
        frozen = LoaderSpec.from_config(json.loads(dataset.prepared.config_json)["loader"])
        if spec != frozen:
            raise ValueError("LoaderSpec differs from generation configuration")
        frozen = LoaderSpec.from_config(json.loads(dataset.prepared.config_json)["loader"])
        if spec != frozen:
            raise ValueError("loader spec differs from generation")
        if spec.drop_last and len(dataset) < spec.batch_size:
            raise ValueError("drop_last leaves no supervised samples")
        self._spec = spec
        self._identity = binding_identity(dataset)
        self._adapter = MetadataSamples(dataset, self._identity)
        self._epoch_sampler = _EpochSampler(len(dataset), spec)
        generator = torch.Generator(device="cpu").manual_seed(spec.seed)
        super().__init__(self._adapter, batch_size=spec.batch_size, sampler=self._epoch_sampler,
                         drop_last=spec.drop_last, num_workers=0, pin_memory=False,
                         generator=generator, collate_fn=self._adapter.collate)
        self._loader_generator = generator
        self._sampler_generator = self._epoch_sampler.generator
        self._actual_order: tuple[int, ...] | None = None
        self._next_epoch = 0
        self._plan: EpochPlan | None = None
        self._iteration_started = self._complete = False
        self._end_digest: str | None = None
        self._yielded_ids: list[str] = []
        self._yielded_dates: list[str] = []
        self._expected_rng = self._rng_digest()

    @property
    def identity(self) -> BindingIdentity:
        return self._identity

    @property
    def yielded_sample_ids(self) -> tuple[str, ...]:
        """Actual yielded ids; optimizer confirmation belongs only to Trainer."""
        return tuple(self._yielded_ids)

    @property
    def yielded_label_dates(self) -> tuple[str, ...]:
        return tuple(self._yielded_dates)

    def _rng_digest(self) -> str:
        return _digest({"sampler": hashlib.sha256(self._epoch_sampler.generator.get_state().numpy().tobytes()).hexdigest(),
                        "loader": hashlib.sha256(self._loader_generator.get_state().numpy().tobytes()).hexdigest()})

    def _check_runtime(self) -> None:
        spec = self._spec
        batch = self.batch_sampler
        if type(batch) is not BatchSampler:
            raise ValueError("actual batch sampler differs")
        if (self.dataset is not self._adapter or self.sampler is not self._epoch_sampler
                or self._epoch_sampler.spec != spec or self._epoch_sampler.count != len(self._adapter)
                or self._epoch_sampler.generator is not self._sampler_generator
                or self._epoch_sampler.order is not self._actual_order
                or self.generator is not self._loader_generator or self.batch_size != spec.batch_size
                or self.drop_last != spec.drop_last or self.num_workers != 0 or self.pin_memory
                or self.collate_fn != self._adapter.collate or batch.sampler is not self._epoch_sampler
                or batch.batch_size != spec.batch_size or batch.drop_last != spec.drop_last):
            raise ValueError("actual DataLoader parameters differ from frozen LoaderSpec")
        if self._rng_digest() != self._expected_rng:
            raise ValueError("actual loader RNG changed outside epoch execution")

    def epoch_plan(self, role: str, epoch: int) -> EpochPlan:
        from training.bound_supervision import EpochPlan

        self._check_runtime()
        if role != self.identity.role or type(epoch) is not int or epoch < 0:
            raise ValueError("loader role/epoch differs")
        if self._plan is not None and self._plan.epoch == epoch and not self._iteration_started:
            return self._plan
        if epoch != self._next_epoch or (self._plan is not None and not self._complete):
            raise ValueError("epoch must follow completed actual consumption")
        start = self._rng_digest()
        order = self._epoch_sampler.prepare()
        self._actual_order = order
        if self._spec.drop_last:
            order = order[:len(order)//self._spec.batch_size*self._spec.batch_size]
        ids = tuple(str(i) for i in order)
        self._plan = EpochPlan(self.identity, epoch, ids, self._adapter.bound_dataset.label_dates(ids), start)
        self._yielded_ids.clear()
        self._yielded_dates.clear()
        self._expected_rng = self._rng_digest()
        self._iteration_started = self._complete = False
        self._end_digest = None
        return self._plan

    def __iter__(self) -> Any:
        # Torch names a private concrete iterator in its stub; core stays typed.
        return self._iterate_bound()

    def _iterate_bound(self) -> Iterator[BoundBatch]:
        self._check_runtime()
        if self._plan is None or self._iteration_started:
            raise ValueError("actual loader needs one prepared epoch plan")
        self._iteration_started = True
        iterator = super().__iter__()
        self._expected_rng = self._rng_digest()  # Actual DataLoader base-seed draw.
        for batch in iterator:
            self._check_runtime()
            self._yielded_ids.extend(batch.sample_ids)
            self._yielded_dates.extend(batch.label_dates)
            yield batch
            self._check_runtime()
        if not self._epoch_sampler.exhausted:
            raise ValueError("actual sampler did not finish")
        self._end_digest = self._rng_digest()
        self._complete = True
        self._next_epoch += 1

    def rng_end(self, role: str, epoch: int) -> str | None:
        self._check_runtime()
        if role != self.identity.role or self._plan is None or epoch != self._plan.epoch:
            raise ValueError("loader RNG role/epoch differs")
        return self._end_digest if self._complete else None


def make_bound_loader(dataset: BoundDataset, spec: LoaderSpec | None = None, *,
                       expected_identity: BindingIdentity | None = None) -> BoundDataLoader:
    from data.training_preflight import BoundDataset

    if type(dataset) is not BoundDataset:
        raise TypeError("bound loader requires BoundDataset")
    if expected_identity is not None and expected_identity != binding_identity(dataset):
        raise ValueError("expected loader role/spec/bundle/generation/preprocessing identity differs")
    spec = spec if spec is not None else LoaderSpec.from_config(json.loads(dataset.prepared.config_json)["loader"])
    return BoundDataLoader(dataset, spec)


def make_bound_supervision(train_loader: BoundDataLoader, val_loader: BoundDataLoader) -> BoundSupervision:
    from training.bound_supervision import BoundSupervision

    if type(train_loader) is not BoundDataLoader or type(val_loader) is not BoundDataLoader:
        raise TypeError("supervision requires actual bound DataLoaders")
    train_loader._check_runtime()
    val_loader._check_runtime()
    if train_loader.identity.role != "training" or val_loader.identity.role != "validation":
        raise ValueError("supervision expects training and validation roles")
    if train_loader.identity.preprocessing_id != val_loader.identity.preprocessing_id:
        raise ValueError("training/validation preprocessing differs")
    loaders = {"training": train_loader, "validation": val_loader}

    def plan(role: str, epoch: int):
        if role not in loaders:
            raise ValueError("unknown supervision role")
        return loaders[role].epoch_plan(role, epoch)

    def end(role: str, epoch: int):
        if role not in loaders:
            raise ValueError("unknown supervision role")
        return loaders[role].rng_end(role, epoch)

    return BoundSupervision(train_loader.identity, val_loader.identity, plan, end)
