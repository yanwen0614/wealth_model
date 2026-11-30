"""Immutable window references and owned light state, without stored encoder tensors."""
from dataclasses import dataclass, fields
from hashlib import sha256
from typing import Any

import numpy as np
import torch

from data.portfolio_episode_inputs import DayRef, EpisodeRowStore
from models.portfolio_policy import Observation
from training.portfolio_updater import content_identity

STATE_TENSORS = ('inventory', 'eligible', 'listed_held', 'account', 'reference_mark', 'reference_mark_known')


@dataclass(frozen=True)
class WindowReference:
    store: EpisodeRowStore
    refs: tuple[DayRef, ...]

    def __post_init__(self):
        if type(self.store) is not EpisodeRowStore or type(self.refs) is not tuple or not self.refs:
            raise ValueError('Owned nonempty EpisodeRowStore references required')
        if any(ref._store is not self.store for ref in self.refs):
            raise ValueError('Foreign window reference')
        if len(set(self.codes)) != len(self.codes) or len({r.cutoff for r in self.refs}) != 1:
            raise ValueError('One cutoff with ordered unique codes required')

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(ref.code for ref in self.refs)

    @property
    def cutoff(self) -> str:
        return self.refs[0].cutoff

    @property
    def identity(self) -> str:
        return content_identity(self.store.identity, self.store.generation, self.store.schema_digest,
                                self.store.preprocessing_digest,
                                tuple((r.generation, r.code, r.start, r.end, r.cutoff) for r in self.refs))

    def blocks(self, size: int):
        if type(size) is not int or size < 1:
            raise ValueError('Positive gather bound required')
        for start in range(0, len(self.refs), size):
            block = self.store.gather(self.refs[start:start + size], max_windows=size)
            if block.dtype != np.float32 or block.shape[1:] != (80, 60) or not np.isfinite(block).all():
                raise ValueError('Finite F80/seq60 float32 gather required')
            yield start, torch.from_numpy(block)


@dataclass(frozen=True)
class ObservationState:
    metadata: tuple[tuple[str, Any], ...]
    arrays: tuple[tuple[str, str, tuple[int, ...], bytes], ...]

    @classmethod
    def capture(cls, observation: Observation):
        if any(type(getattr(observation, name)) is not tuple for name in
               ('codes', 'carry', 'fixed_equity', 'account_fields', 'account_units', 'inventory_fields')):
            raise ValueError('Immutable tuple observation metadata required')
        metadata = tuple((f.name, getattr(observation, f.name)) for f in fields(observation)
                         if f.name not in (*STATE_TENSORS, 'embeddings'))
        device = observation.embeddings.device
        if device.type not in ('cpu', 'cuda') or device.type == 'cuda' and device.index is None:
            raise ValueError('Explicit CPU/CUDA observation device required')
        if device.type == 'cuda':
            metadata += (('__source_device__', str(device)),)
        arrays = []
        for name in STATE_TENSORS:
            value = getattr(observation, name)
            if value.device != device or value.requires_grad:
                raise ValueError('Detached pre-action state must share the observation device')
            value = value.detach() if device.type == 'cpu' else value.detach().cpu()
            array = value.contiguous().numpy()
            arrays.append((name, array.dtype.str, array.shape, array.tobytes()))
        return cls(metadata, tuple(arrays))

    @property
    def identity(self) -> str:
        digest = sha256(content_identity(self.metadata).encode())
        for name, dtype, shape, payload in self.arrays:
            digest.update(content_identity(name, dtype, shape, len(payload)).encode())
            digest.update(payload)
        return digest.hexdigest()

    @property
    def nav(self) -> float:
        return dict(self.metadata)['nav']

    def materialize(self, embeddings: torch.Tensor) -> Observation:
        values = dict(self.metadata)
        device = values.pop('__source_device__', 'cpu')
        if str(embeddings.device) != device:
            raise ValueError('Embedding device differs from the sealed observation device')
        for name, dtype, shape, payload in self.arrays:
            value = torch.from_numpy(np.frombuffer(payload, dtype=dtype).copy().reshape(shape))
            values[name] = value if device == 'cpu' else value.to(embeddings.device)
        return Observation(embeddings=embeddings, **values)
