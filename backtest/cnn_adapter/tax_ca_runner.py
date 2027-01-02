"""Compatibility shim bridging cnn's BoundEpisodeMarket to ``backtest_core.ext.ashare_ca.tax_exec.runner``."""

from backtest_core.ext.ashare_ca.tax_exec.runner import (
    ExposureAudit,
    ExposureRecord,
    MarketBindingAdapter,
    PreparedMarketBinding,
    _OpeningConsumer,  # noqa: F401
    _OpeningStrategy,  # noqa: F401
    _OpeningVerification,  # noqa: F401
    assemble_tax_observers,
)
from backtest_core.ext.ashare_ca.tax_exec.runner import (
    run_statutory_ca_backtest as _run_statutory_ca_backtest,
)

__all__ = [
    "ExposureAudit",
    "ExposureRecord",
    "MarketBindingAdapter",
    "PreparedMarketBinding",
    "assemble_tax_observers",
    "run_statutory_ca_backtest",
]


class _PreparedBoundMarket:
    def __init__(self, *, strategy, market, cost_config_resolver, quantity_rule_resolver,
                 quantity_audit, _provenance):
        self.strategy = strategy
        self.market = market
        self.cost_config_resolver = cost_config_resolver
        self.quantity_rule_resolver = quantity_rule_resolver
        self.quantity_audit = quantity_audit
        self._provenance = _provenance

    def provenance(self) -> dict[str, str]:
        return self._provenance()


class _BoundEpisodeMarketAdapter:
    def __init__(self, binding):
        self._binding = binding

    @property
    def period_id(self):
        return self._binding.run_id

    @property
    def calendar(self):
        return self._binding.calendar

    @property
    def window_start(self):
        return self._binding.main_start

    @property
    def window_end(self):
        return self._binding.main_end

    @property
    def decision_dates(self):
        return self._binding.decision_dates

    @property
    def requested_decision_dates(self):
        return self._binding.requested_decision_dates

    @property
    def action_events(self):
        actions = self._binding.actions
        return None if actions is None else actions.events

    def check_code(self, code):
        self._binding.check_code(code)

    def validate_binding(self):
        binding = self._binding
        if (not binding.calendar
                or binding.provider.verified_states is not binding.states
                or binding.provider.signal_start > binding.calendar[0]
                or binding.provider.execution_end < binding.calendar[-1]
                or not callable(binding.quantity_resolver)
                or not callable(binding.cost_resolver)):
            raise ValueError("market binding must retain its states and sourced resolvers")

    def prepare_execution(self, strategy):
        from .portfolio_market_binding import (
            _bound_quantity_execution,
            _bound_quantity_provenance,
            _BoundStrategy,
            _EngineMarket,
        )
        binding = self._binding
        resolve, quantity_audit, bound_rules = _bound_quantity_execution(binding)
        return _PreparedBoundMarket(
            strategy=_BoundStrategy(binding, strategy),
            market=_EngineMarket(binding),
            cost_config_resolver=binding.cost_resolver,
            quantity_rule_resolver=resolve,
            quantity_audit=quantity_audit,
            _provenance=lambda: _bound_quantity_provenance(bound_rules),
        )


def run_statutory_ca_backtest(
    *, snapshot, binding_scope, source_facts, source_coverage, policy, dates,
    expected_calendar_sha256, observer_cutoff, observer_clock_source, execution_config,
    portfolio_config, cost_config, observers=(), calendar_binding=None, market_binding=None,
    quantity_bindings=(), allow_test_only_mixed=False, opening_reset=None, **kwargs,
):
    """Explicit CA/tax delegation; coverage/PIT authenticity remains a caller assertion."""
    if type(allow_test_only_mixed) is not bool or (allow_test_only_mixed and market_binding is not None):
        raise ValueError("TEST_ONLY mixed allocation requires explicit bool and cannot bind a production market episode")
    if market_binding is not None:
        from .portfolio_market_binding import BoundEpisodeMarket
        if type(market_binding) is not BoundEpisodeMarket:
            raise TypeError("market_binding must be the explicit BoundEpisodeMarket")
        market_binding = _BoundEpisodeMarketAdapter(market_binding)
    return _run_statutory_ca_backtest(
        snapshot=snapshot, binding_scope=binding_scope, source_facts=source_facts,
        source_coverage=source_coverage, policy=policy, dates=dates,
        expected_calendar_sha256=expected_calendar_sha256, observer_cutoff=observer_cutoff,
        observer_clock_source=observer_clock_source, execution_config=execution_config,
        portfolio_config=portfolio_config, cost_config=cost_config, observers=observers,
        calendar_binding=calendar_binding, market_binding=market_binding,
        quantity_bindings=quantity_bindings, allow_test_only_mixed=allow_test_only_mixed,
        opening_reset=opening_reset, **kwargs,
    )
