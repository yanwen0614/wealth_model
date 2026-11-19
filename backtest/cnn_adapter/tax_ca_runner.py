"""Explicit opt-in single-owner CA/tax runner and every-update occupancy audit."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from backtest_core.contracts import CostConfig, ExecutionConfig, PortfolioConfig, Side
from backtest_core.contracts.execution_feedback import ExecutionUpdate

from .ca.corporate_action_context import CorporateActionContext
from .ca.corporate_action_snapshot_loader import CorporateActionSnapshot
from .ca.tax_binding import BindingScope, CashSourceFact
from .ca.tax_delegation import CashTaxDelegation, SourceCoverage, build_tax_delegation_plan, execution_calendar_sha256
from .execution_ledger import CompositeObserver
from .tax_cash_policy import StatutoryTaxCashPolicy, calendar_binding_for, run_tax_account_backtest
from .tax_ledger.contracts import CalendarBinding, CAQuantityBinding

if TYPE_CHECKING:
    from .portfolio_market_binding import BoundEpisodeMarket


@dataclass(frozen=True, slots=True)
class ExposureRecord:
    event_id: str
    sequence_no: int
    codes: tuple[str, ...]


class ExposureAudit:
    """Checks pre/post positions, locks, entitlements and actual active buys, without sell credit."""

    def __init__(self) -> None:
        self.records: list[ExposureRecord] = []
        self._keys: set[tuple[str, int]] = set()

    def on_update(self, update: ExecutionUpdate) -> None:
        key = update.event_id, update.sequence_no
        if key in self._keys:
            raise ValueError("duplicate authoritative execution update")
        codes = set()
        for state in (update.pre_state, update.post_state):
            codes.update(code for code, shares in state.positions.items() if shares > 0)
            codes.update(code for code, shares in state.locked.items() if shares > 0)
            codes.update(item.instrument_id for item in state.unlisted_entitlements.values() if item.shares > 0)
        codes.update(item.instrument_id for item in update.active_orders.values()
                     if item.side == Side.BUY and (item.remaining_shares is None or item.remaining_shares > 0))
        self._keys.add(key)
        self.records.append(ExposureRecord(update.event_id, update.sequence_no, tuple(sorted(codes))))
        if len(codes) > 10:
            raise ValueError("actual occupancy union exceeds 10 codes")


def assemble_tax_observers(policy, audit: ExposureAudit, observers: Sequence[object], context) -> CompositeObserver:
    members = (policy, audit, *tuple(observers), context)
    if len({id(item) for item in members}) != len(members) or any(
        isinstance(item, CompositeObserver) or getattr(item, "delegate", None) is not None for item in members
    ):
        raise ValueError("duplicate observer instance, nested fanout or subdelegation")
    return CompositeObserver(members)


def run_statutory_ca_backtest(
    *, snapshot: CorporateActionSnapshot, binding_scope: BindingScope, source_facts: Sequence[CashSourceFact],
    source_coverage: SourceCoverage, policy: StatutoryTaxCashPolicy, dates: Sequence[date],
    expected_calendar_sha256: str, observer_cutoff: Callable[[ExecutionUpdate], datetime], observer_clock_source: str,
    execution_config: ExecutionConfig, portfolio_config: PortfolioConfig, cost_config: CostConfig,
    observers: Sequence[object] = (), calendar_binding: CalendarBinding | None = None,
    market_binding: "BoundEpisodeMarket | None" = None,
    quantity_bindings: Sequence[CAQuantityBinding] = (), allow_test_only_mixed: bool = False, **kwargs: Any,
):
    """No buffer or old adapter hook; coverage/PIT authenticity remains a caller assertion."""
    if type(allow_test_only_mixed) is not bool or (allow_test_only_mixed and market_binding is not None):
        raise ValueError("TEST_ONLY mixed allocation requires explicit bool and cannot bind a production market episode")
    policy_binding = calendar_binding_for(policy.tax_state)
    if calendar_binding is None:
        if policy_binding is not None:
            raise ValueError("V2 policy requires the caller's explicit expected calendar binding")
    else:
        if type(calendar_binding) is not CalendarBinding:
            raise TypeError("exact registered CalendarBinding required")
        calendar_binding.__post_init__()
        if policy_binding != calendar_binding:
            raise ValueError("policy and expected calendar binding mismatch")
    days = tuple(dates)
    if not days or any(type(day) is not date for day in days) or days != tuple(sorted(set(days))):
        raise ValueError("explicit unique ordered execution dates required")
    if execution_calendar_sha256(days) != expected_calendar_sha256:
        raise ValueError("actual execution calendar hash mismatch")
    if type(source_coverage) is not SourceCoverage or source_coverage.scope != binding_scope:
        raise ValueError("source coverage scope mismatch")
    if days[0] != binding_scope.window_start or days[-1] > binding_scope.window_end:
        raise ValueError("evaluation dates outside source/plan window")
    if type(cost_config) is not CostConfig or portfolio_config.cash_reserve_ratio != 0:
        raise ValueError("explicit fees and zero hidden cash buffer are required")
    forbidden = {"account_actions_provider", "cash_policy", "observer", "observer_fanout", "cash_policy_preflight",
                 "stop_after_close", "execution_calendar", "quantity_rule_resolver"}
    if forbidden & set(kwargs):
        raise ValueError("duplicate hook, hidden buffer/calendar or unvalidated quantity resolver")
    bound_rules = None
    if market_binding is not None:
        from .portfolio_market_binding import (
            BoundEpisodeMarket,
            _bound_quantity_execution,
            _BoundStrategy,
            _EngineMarket,
        )
        if type(market_binding) is not BoundEpisodeMarket:
            raise TypeError("market_binding must be the explicit BoundEpisodeMarket")
        binding = market_binding
        if (binding.run_id != binding_scope.period_id or binding.calendar != days
                or (binding.main_start, binding.main_end) != (binding_scope.window_start, binding_scope.window_end)):
            raise ValueError("market binding period/calendar/window conflicts with tax CA scope")
        if (binding.provider.verified_states is not binding.states
                or binding.provider.signal_start > days[0] or binding.provider.execution_end < days[-1]
                or not callable(binding.quantity_resolver) or not callable(binding.cost_resolver)):
            raise ValueError("market binding must retain its states and sourced resolvers")
        if (not binding.requested_decision_dates or any(type(day) is not date for day in binding.requested_decision_dates)
                or binding.requested_decision_dates != tuple(sorted(set(binding.requested_decision_dates)))
                or not set(binding.requested_decision_dates) <= set(days)
                or binding.decision_dates != tuple(day for day in binding.requested_decision_dates if day != days[-1])):
            raise ValueError("market binding decisions conflict with the main execution window")
        events = snapshot.provider.events
        if ((binding.actions is None and events)
                or (binding.actions is not None and binding.actions.events != events)):
            raise ValueError("market and tax snapshot corporate-action sources differ")
        for code in {item.instrument_id for item in snapshot.descriptors} | {opening.code for opening in policy.tax_state.ledger.openings}:
            binding.check_code(code)
        owned = {"market", "run_id", "model_id", "signal_dates", "evaluation_end", "cost_config_resolver", "signal_time_of_day"}
        if owned & set(kwargs) or "strategy" not in kwargs:
            raise ValueError("market binding exclusively supplies market/identity/dates/fees; explicit strategy required")
        resolve, quantity_audit, bound_rules = _bound_quantity_execution(binding)
        observers = (*tuple(observers), quantity_audit)
        kwargs.update(strategy=_BoundStrategy(binding, kwargs["strategy"]), market=_EngineMarket(binding),
                      run_id=binding.run_id, model_id="portfolio-market-binding", signal_dates=binding.decision_dates,
                      evaluation_end=binding.main_end, cost_config_resolver=binding.cost_resolver,
                      quantity_rule_resolver=resolve)
    plan = build_tax_delegation_plan(snapshot, scope=binding_scope, source_facts=source_facts,
                                     quantity_bindings=quantity_bindings, allow_test_only_mixed=allow_test_only_mixed)
    if {item.instrument_id for item in snapshot.descriptors} - {opening.code for opening in policy.tax_state.ledger.openings}:
        raise ValueError("CA snapshot contains codes outside declared tax opening scope")
    if any(days[0] <= op.effective_date <= days[-1] and op.effective_date not in days for op in plan.operations):
        raise ValueError("CA stage inside evaluation interval is absent from actual execution calendar")
    if (policy.source_coverage_id, policy.ca_source_complete, policy.quantity_source_complete) != (
        source_coverage.source_id, source_coverage.ca_events_complete, source_coverage.quantity_facts_complete
    ):
        raise ValueError("policy does not carry the supplied coverage assertions")
    delegation = CashTaxDelegation(plan, observer_cutoff=observer_cutoff, clock_source=observer_clock_source)
    delegation.attach_policy(policy)
    context = CorporateActionContext(plan.snapshot, period_id=binding_scope.period_id, reset_anchor=binding_scope.window_start,
                                     empty_reset=True, strict_tax=True, window_end=binding_scope.window_end,
                                     calendar_sha256=expected_calendar_sha256, cash_tax_delegate=delegation)
    audit = ExposureAudit()
    fanout = assemble_tax_observers(policy, audit, observers, context)
    result = run_tax_account_backtest(policy=policy, dates=days, execution_config=execution_config,
                                      portfolio_config=portfolio_config, cost_config=cost_config, observer_fanout=fanout,
                                      account_actions_provider=context.account_actions_for_day, **kwargs)
    if bound_rules is not None:
        from .portfolio_market_binding import _bound_quantity_provenance
        result = replace(result, provenance={**result.provenance, **_bound_quantity_provenance(bound_rules)})
    return replace(result, provenance={**result.provenance, "ca_tax_scope": "delegated_quantity_v1" if plan.quantity_bindings else "delegated_full_cash_identity_only",
                                      "ca_source_coverage": source_coverage.source_id, "source_completeness": "caller_claim_only",
                                      "execution_calendar_sha256": expected_calendar_sha256,
                                      "occupancy_peak": str(max((len(row.codes) for row in audit.records), default=0)),
                                      "occupancy_updates": str(len(audit.records)), "ca_execution_owner": "context",
                                       "ca_observer_clock_source": observer_clock_source,
                                       "mixed_ca_allocation_scope": "TEST_ONLY" if allow_test_only_mixed else "no_test_only_opt_in",
                                       "formal_actual": "false"})
