"""Owned-reference consumer of the public synthetic account callback, no rule changes."""
from dataclasses import dataclass

from backtest_core.contracts.config import ExecutionConfig, PortfolioConfig
from backtest_core.contracts.enums import Side
from backtest_core.contracts.execution_feedback import ExecutionPhase
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.testing.synthetic import SyntheticMarketProvider

from backtest.cnn_adapter.portfolio_execution import DATED_TARGET_VERSION, project_intent
from backtest.cnn_adapter.portfolio_pilot import ObservationPoint, build_observation
from backtest.cnn_adapter.quantity_rules import to_core_quantity_rule
from training.portfolio_references import WindowReference
from training.portfolio_streaming import ReferencedBatch


@dataclass(frozen=True)
class ReferencedPoint:
    source: WindowReference
    metadata: ObservationPoint


class ReferencedPilot:
    def __init__(self, batch: ReferencedBatch, episode_id, inputs, *, generator, quantity_resolver,
                 prospective_execution_date, cost_resolver):
        self.batch, self.episode_id, self.inputs = batch, episode_id, inputs
        self.generator, self.quantity_resolver = generator, quantity_resolver
        self.prospective_execution_date, self.cost_resolver = prospective_execution_date, cost_resolver
        self.ready = None
        self.commitments = {}
        self.latest = None
        self.peak_union = 0
        self.projections = []
        self.raw_actions = []
        self.fills = []
        self.actual_fees = 0.

    def predecision_callback(self, snapshot):
        if self.ready is not None or snapshot.run_id != self.episode_id:
            raise ValueError('Same-point callback must be consumed once in the registered run')
        point = self.inputs(snapshot)
        if point.source.codes != point.metadata.codes or point.source.cutoff != snapshot.trading_date.isoformat():
            raise ValueError('Reference/code/cutoff mismatch')
        observation = build_observation(snapshot, point.metadata, self.batch.owner.policy, sum(self.commitments.values()))
        execution_day = self.prospective_execution_date(snapshot.trading_date)
        for code, eligible in zip(observation.codes, point.metadata.eligible, strict=True):
            to_core_quantity_rule(self.quantity_resolver(execution_day, code), execution_day, Side.BUY)
            if eligible != (code in point.metadata.universe):
                raise ValueError('Candidate set cannot be filtered by action or future labels')
        registration = self.batch.registrations[self.episode_id]
        ordinal = registration.dates.index(snapshot.trading_date.isoformat())
        if snapshot.decision_ordinal != ordinal + 1:
            raise ValueError('Public core one-based ordinal differs from registered zero-based stream index')
        raw, _trace, stamp = self.batch.sample_referenced((self.episode_id, ordinal),
            point.source, observation, generator=self.generator)
        projection = project_intent(raw, observation, snapshot, bars=point.metadata.bars, rules={},
            costs=self.cost_resolver(execution_day, observation.codes[0]), execution=ExecutionConfig(final_liquidation='mark'),
            quantity_resolver=self.quantity_resolver, execution_day=execution_day, cost_resolver=self.cost_resolver)
        if projection.version != DATED_TARGET_VERSION:
            raise ValueError('Unexpected projection version')
        self.ready = snapshot, projection
        self.projections.append((snapshot.decision_ordinal, projection.version, len(projection.orders), stamp.token))
        self.raw_actions.append((snapshot.decision_ordinal, raw.branch, raw.keep, raw.targets, raw.residual_cash))

    def orders_for(self, *, trading_date, signal_time, account, market):
        if self.ready is None:
            raise ValueError('Public predecision callback required')
        snapshot, projection = self.ready
        if account is not snapshot.account or trading_date != snapshot.trading_date or signal_time != snapshot.signal_time:
            raise ValueError('Wrong account instance or execution clock')
        self.ready = None
        self.commitments.update(dict(projection.commitments))
        return projection.orders

    def on_update(self, update):
        state = update.post_state
        names = {code for code, q in state.positions.items() if q > 0}
        names.update(code for code, q in state.locked.items() if q > 0)
        names.update(e.instrument_id for e in state.unlisted_entitlements.values() if e.shares > 0)
        names.update(o.instrument_id for o in update.active_orders.values() if o.side == Side.BUY)
        self.peak_union = max(self.peak_union, len(names))
        if len(names) > 10 or state.available_cash < 0:
            raise ValueError('Actual account violated occupancy or cash cap')
        self.latest = update
        if update.trade is not None:
            trade = update.trade
            self.actual_fees += trade.commission + trade.stamp_tax + trade.transfer_fee
            self.fills.append((update.trading_date.isoformat(), trade.instrument_id, trade.side.value,
                               trade.shares, trade.execution_price, trade.commission, trade.stamp_tax,
                               trade.transfer_fee, trade.slippage_cost))
        if update.phase == ExecutionPhase.TERMINAL and update.order_id is not None:
            self.commitments.pop(update.order_id, None)

    def finish(self, result, terminal_day):
        if result.run_id != self.episode_id or result.model_id != 'owned-reference-vjp-synthetic':
            raise ValueError('Terminal result belongs to a different public-core run/model')
        snapshots = [s for s in result.account_snapshots if s.date == terminal_day]
        if self.ready is not None or len(snapshots) != 1:
            raise ValueError('Missing unique main terminal close or unconsumed callback')
        return self.batch.finish_referenced(self.episode_id, snapshots[0].nav, terminal_day.isoformat())


def run_referenced_synthetic(pilot: ReferencedPilot, market, calendar, decision_dates, terminal_day):
    """Only owned synthetic input; no real-data account or legacy runner fallback."""
    import backtest_core

    registration = pilot.batch.registrations[pilot.episode_id]
    if (backtest_core.__version__ != '0.3.2' or not isinstance(market, SyntheticMarketProvider)
            or tuple(d.isoformat() for d in decision_dates) != registration.dates
            or terminal_day.isoformat() != registration.terminal_date
            or not calendar or calendar[-1] != terminal_day or decision_dates[-1] >= terminal_day):
        raise ValueError('Pinned public core and complete registered synthetic main window required')
    result = run_account_backtest_from_orders(execution_calendar=calendar, signal_dates=decision_dates,
        evaluation_end=terminal_day, stop_after_close=terminal_day, strategy=pilot, observer=pilot,
        predecision_callback=pilot.predecision_callback, market=market,
        execution_config=ExecutionConfig(final_liquidation='mark'), portfolio_config=PortfolioConfig(),
        initial_capital=registration.initial_nav, cost_config_resolver=pilot.cost_resolver,
        quantity_rule_resolver=lambda day, code, side: to_core_quantity_rule(pilot.quantity_resolver(day, code), day, side),
        run_id=pilot.episode_id, model_id='owned-reference-vjp-synthetic')
    episode = pilot.finish(result, terminal_day)
    return result, episode
