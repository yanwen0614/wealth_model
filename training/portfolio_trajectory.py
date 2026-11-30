"""Raw policy transitions and log-NAV rewards for a short synthetic episode."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose, isfinite, log
from typing import TYPE_CHECKING

import torch

from models.portfolio_policy import ActionTrace, EncoderPolicy, Observation, RawIntent

if TYPE_CHECKING:
    from backtest_core.contracts.execution_feedback import ExecutionUpdate
    from backtest_core.contracts.predecision import PredecisionSnapshot

    from backtest.cnn_adapter.portfolio_execution import Projection


def known_value(value: float | None) -> float:
    if value is None or not isfinite(value):
        raise ValueError('Finite known value required')
    return value


@dataclass(frozen=True)
class SamePointBinding:
    run_id: str
    decision_ordinal: int
    info_cutoff: str
    input_identity: str
    mark_identity: str
    availability_status: str


@dataclass(frozen=True)
class SamplingStamp:
    """Issued by a collection batch at sampling, never retrofitted at finish."""
    batch_id: str
    collection_id: str
    episode_id: str
    ordinal: int
    token: str


@dataclass
class Transition:
    binding: SamePointBinding
    snapshot: PredecisionSnapshot
    windows: torch.Tensor
    observation: Observation
    raw: RawIntent
    trace: ActionTrace
    projection: Projection
    receipts: list[ExecutionUpdate] = field(default_factory=list)
    next_nav: float | None = None
    reward: float | None = None
    unresolved: tuple[object, ...] = ()
    sampling_stamp: SamplingStamp | None = None


class PortfolioTrajectory:
    """Initial pre-action gain is separate from every action's return."""
    def __init__(self, initial_nav: float):
        if not isfinite(initial_nav) or initial_nav <= 0:
            raise ValueError('Positive initial NAV required')
        self.initial_nav = initial_nav
        self.initial_reward: float | None = None
        self.transitions: list[Transition] = []
        self.final_nav: float | None = None

    def append(self, transition: Transition) -> None:
        if self.final_nav is not None or len(self.transitions) >= 3:
            raise ValueError('Pilot is limited to one through three decisions')
        if self.transitions:
            previous = self.transitions[-1]
            if (transition.binding.run_id != previous.binding.run_id
                    or transition.binding.decision_ordinal != previous.binding.decision_ordinal + 1):
                raise ValueError('Nonconsecutive same-run decisions required')
            self._close(previous, transition.observation.nav)
        else:
            self.initial_reward = log(transition.observation.nav / self.initial_nav)
        self.transitions.append(transition)

    @staticmethod
    def _close(transition: Transition, nav: float) -> None:
        if not isfinite(nav) or nav <= 0:
            raise ValueError('Positive terminal NAV required')
        transition.next_nav = nav
        transition.reward = log(nav / transition.observation.nav)

    def finish(self, nav: float, unresolved: tuple[object, ...] = ()) -> None:
        if not self.transitions or self.final_nav is not None:
            raise ValueError('Finish exactly once after at least one decision')
        self._close(self.transitions[-1], nav)
        self.transitions[-1].unresolved = unresolved
        self.final_nav = nav
        total = known_value(self.initial_reward) + sum(known_value(t.reward) for t in self.transitions)
        if not isclose(total, log(nav / self.initial_nav), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError('Log-NAV reward identity failed')

    def evaluate_actions(self, policy: EncoderPolicy):
        return tuple(policy.evaluate_actions(t.windows, t.observation, t.trace) for t in self.transitions)
