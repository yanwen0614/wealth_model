"""完整动态政策：事件改目标，core 反馈推进执行，终端同簿协调。"""
from __future__ import annotations

from dataclasses import asdict
from math import isfinite

from backtest_core.contracts.enums import Side
from backtest_core.contracts.order import OrderIntent

from backtest.cnn_adapter.dynamic_inputs import positive
from backtest.cnn_adapter.dynamic_targets import DynamicPolicy, DynamicTargetBook
from backtest.cnn_adapter.execution_audit import build_terminal_plan


class DynamicPositionStrategy:
    terminal_orders_managed = True
    requires_main_maintenance = True

    def __init__(self, adapter, inputs, occupancy, terminal_plan, policy=None):
        if occupancy is None:
            raise ValueError("authoritative ExecutionOccupancy is required")
        self.adapter, self.inputs, self.occupancy = adapter, inputs, occupancy
        self.terminal_plan = terminal_plan
        self.policy = DynamicPolicy() if policy is None else policy
        if type(self.policy) is not DynamicPolicy:
            raise TypeError("the frozen DynamicPolicy type is required")
        self.book = DynamicTargetBook()
        self.trace: list[dict] = []
        self._last_day = None

    def _emit(self, kind, day, **values):
        self.trace.append({"kind": kind, "day": day.isoformat(), **values})

    def _occupied(self, account):
        codes = set(self.occupancy.occupied_codes) | self.book.pending_buy_codes
        codes.update(code for code, position in account.positions.items() if position.shares > 0)
        codes.update(code for code, quantity in account.locked.items() if quantity > 0)
        if len(codes) > self.policy.max_holdings:
            raise ValueError("dynamic occupancy exceeds ten")
        return codes

    def on_update(self, update):
        if not self.book.on_update(update):
            return
        state = update.post_state
        actual = {code for code, quantity in state.positions.items() if quantity > 0}
        actual.update(code for code, quantity in state.locked.items() if quantity > 0)
        actual.update(item.instrument_id for item in state.unlisted_entitlements.values() if item.shares > 0)
        if actual != set(self.occupancy.occupied_codes):
            raise ValueError("occupancy observer must precede the exact dynamic strategy")
        if len(actual | self.book.pending_buy_codes) > self.policy.max_holdings:
            raise ValueError("execution occupancy exceeds ten")
        item = self.book.intents.get(update.order_id)
        intent = None
        if item is not None:
            intent = asdict(item)
            intent["fills"] = sorted(item.fills)
        self._emit("feedback", update.trading_date, event_id=update.event_id, sequence_no=update.sequence_no,
                   phase=update.phase.value, order_id=update.order_id, fill_id=update.fill_id,
                   order_status=update.order_status, cash_delta=update.cash_delta,
                   intent=intent, occupied=sorted(actual),
                   commitments=self.book.commitments)

    def _rank(self, day, signal_time):
        predictions = self.adapter.predictions_for_date(day)
        values = {}
        for item in predictions:
            if (item.signal_time.date() != day or item.signal_time > signal_time
                    or item.ranking_direction.value != "descending" or not isfinite(item.value)
                    or item.instrument_id in values):
                raise ValueError("prediction identity, cutoff or direction differs")
            values[item.instrument_id] = item.value
        self._emit("prediction_cutoff", day, prediction_query_day=day.isoformat(),
                   prediction_count=len(values), label_access=False)
        return {code: index + 1 for index, code in enumerate(sorted(values, key=lambda code: (-values[code], code)))}

    @staticmethod
    def _quantity(account, code):
        position = account.positions.get(code)
        return position.shares if position is not None else 0

    @staticmethod
    def _pnl(position, facts, cycle):
        if cycle.ca_blocked or position is None or facts.price is None or not positive(position.cost):
            return None
        return facts.price / position.cost - 1

    def _new_budget_target(self, day, code, weight, account, facts):
        if not positive(account.nav) or facts.price is None:
            raise ValueError("a valid NAV and fresh quote are required for a new target")
        budget = account.nav * weight
        quantity = self.inputs.affordable(day, code, facts.price, budget, lot=self.policy.lot_size)
        return quantity, {"reference_nav": account.nav, "reference_budget": budget,
                          "reference_price": facts.price, "reference_day": day.isoformat()}

    def _update_target(self, day, account, code, rank, facts):
        cycle = self.book.cycles[code]
        quantity = self._quantity(account, code)
        if not cycle.ca_blocked and any(event >= cycle.started for event in facts.ca_dates):
            previous = cycle.target
            cycle.invalidate_ca()
            self._emit("ca_target_invalidated", day, code=code, previous=previous,
                       interrupted_half=cycle.stage == "TRIM_LATCHED" and previous != quantity)
        eligible = rank is not None and rank <= self.policy.entry_rank and facts.weak is False
        cycle.counts(day, self.inputs.index[day], eligible, facts.weak)
        pnl = self._pnl(account.positions.get(code), facts, cycle)
        if cycle.stage == "EXIT_LATCHED":
            return
        if ((rank is not None and rank > self.policy.exit_rank) or cycle.weak_count >= self.policy.weak_days):
            cycle.set_target("EXIT_LATCHED", 0, "rank_exit" if rank is not None and rank > 600 else "double_weak")
        elif (not cycle.trimmed and pnl is not None and pnl >= self.policy.profit_threshold
              and facts.weak is True and cycle.weak_count == 1):
            sell = self.policy.lot_size * (quantity // (2 * self.policy.lot_size))
            cycle.trimmed = True
            cycle.set_target("TRIM_LATCHED", quantity - sell, "profit_first_weak", sell_goal=sell)
            if sell == 0:
                self._emit("half_zero_lot_not_executed", day, code=code)
        elif (not cycle.upgraded and not cycle.trimmed and not cycle.ca_blocked and eligible
              and not self.book.pending(code)
              and cycle.confirmation_count >= self.policy.confirmation_days and pnl is not None and pnl >= 0):
            target, basis = self._new_budget_target(day, code, self.policy.confirmed_weight, account, facts)
            cycle.upgraded = True
            cycle.set_target("CONFIRMED", max(quantity, target), "confirmation_upgrade", **basis)
            if cycle.target == quantity:
                self._emit("upgrade_no_order", day, code=code)

    def _intent(self, day, code, side, quantity, commitment=0.0):
        item = self.book.reserve(code, side.value, quantity, commitment)
        cycle = self.book.cycles[code]
        self._emit("intent", day, code=code, side=side.value, shares=quantity,
                   order_id=item.order_id, target_version=cycle.version, reference_commitment=commitment)
        return OrderIntent(code, side, shares=quantity, order_id=item.order_id, episode_id=cycle.cycle_id)

    def _terminal(self, day, account):
        occupied = self._occupied(account)
        for code in sorted(occupied | set(self.book.cycles)):
            cycle = self.book.cycles.get(code) or self.book.start(code, day)
            if cycle.stage != "EXIT_LATCHED":
                cycle.set_target("EXIT_LATCHED", 0, "terminal_zero_target")
        result = []
        if day < self.terminal_plan.settlement_end:
            for code in sorted(self.book.cycles):
                quantity = self._quantity(account, code)
                if quantity > 0 and not self.book.pending(code):
                    result.append(self._intent(day, code, Side.SELL, quantity))
        self._emit("terminal", day, orders=len(result), occupied=sorted(occupied))
        return tuple(result)

    def validate_terminal_intent(self, order):
        item = self.book.intents.get(order.order_id)
        cycle = self.book.cycles.get(order.instrument_id)
        if (item is None or item.terminal or item.side != "sell" or item.shares != order.shares
                or cycle is None or cycle.stage != "EXIT_LATCHED" or cycle.target != 0
                or item.target_version != cycle.version or order.episode_id != cycle.cycle_id):
            raise ValueError("terminal intent was not registered by the same zero-target book")

    def _close_flat(self, day, account):
        occupied = self._occupied(account)
        for code, cycle in tuple(self.book.cycles.items()):
            if code not in occupied and not self.book.pending(code) and (
                    cycle.stage == "EXIT_LATCHED" or cycle.ca_blocked):
                self._emit("cycle_closed", day, code=code, cycle_id=cycle.cycle_id)
                del self.book.cycles[code]

    def orders_for(self, *, trading_date, signal_time, account, market):
        day = trading_date
        self.inputs.validate_clock(day, signal_time)
        if day not in self.terminal_plan.calendar or day not in self.inputs.index:
            raise ValueError("decision date outside declared calendars")
        if self._last_day is not None and day <= self._last_day:
            if day == self._last_day:
                return ()
            raise ValueError("decision clock moved backwards")
        self._last_day = day
        self._close_flat(day, account)
        if day >= self.terminal_plan.evaluation_date:
            orders = self._terminal(day, account)
            self._close_flat(day, account)
            return orders
        ranks = self._rank(day, signal_time)
        candidates = {code for code, rank in ranks.items() if rank <= self.policy.entry_rank}
        codes = set(self.book.cycles) | candidates | self._occupied(account)
        facts = self.inputs.at(day, signal_time, codes, market, account.positions)
        for code, position in account.positions.items():
            if position.shares > 0 and code not in self.book.cycles:
                raise ValueError(f"unmanaged existing position: {code}")
        for code in tuple(self.book.cycles):
            self._update_target(day, account, code, ranks.get(code), facts[code])
        result = []
        for code, cycle in sorted(self.book.cycles.items()):
            quantity = self._quantity(account, code)
            if cycle.target is not None and cycle.stage in ("TRIM_LATCHED", "EXIT_LATCHED"):
                difference = quantity - cycle.target
                if difference > 0 and not self.book.pending(code):
                    result.append(self._intent(day, code, Side.SELL, difference))
        for code in sorted(candidates, key=lambda code: (ranks[code], code)):
            current = facts[code]
            if current.weak is not False or current.price is None:
                continue
            occupied = self._occupied(account)
            if code not in occupied and len(occupied) >= self.policy.max_holdings:
                continue
            cycle = self.book.cycles.get(code)
            if cycle is None:
                target, basis = self._new_budget_target(day, code, self.policy.entry_weight, account, current)
                if not target:
                    self._emit("entry_zero_lot_not_executed", day, code=code)
                    continue
                cycle = self.book.start(code, day)
                cycle.set_target("PROBE", target, "first_entry", **basis)
            if (cycle.ca_blocked or cycle.trimmed or cycle.stage not in ("PROBE", "CONFIRMED")
                    or cycle.target is None or self.book.pending(code)):
                continue
            pnl = self._pnl(account.positions.get(code), current, cycle)
            if cycle.stage == "CONFIRMED" and (pnl is None or pnl < 0):
                continue
            difference = max(0, cycle.target - self._quantity(account, code))
            budget = max(0.0, account.available_cash - self.book.commitments)
            shares = self.inputs.affordable(day, code, current.price, budget, maximum=difference)
            if shares:
                commitment = self.inputs.reference_cost(day, code, shares, current.price)
                result.append(self._intent(day, code, Side.BUY, shares, commitment))
                self._occupied(account)
        self._emit("decision", day, source_cutoffs={code: dict(value.audit) for code, value in facts.items()},
                   cycles={code: asdict(cycle) for code, cycle in self.book.cycles.items()},
                   actual_shares={code: self._quantity(account, code) for code in facts},
                   ranks={code: ranks.get(code) for code in facts},
                   nav=account.nav, available_cash=account.available_cash,
                   occupied=sorted(self._occupied(account)), commitments=self.book.commitments)
        self._close_flat(day, account)
        return tuple(result)


class DynamicStrategyFactory:
    """同一个对象构造策略并转发反馈；每次运行使用独立factory。"""

    def __init__(self, inputs, evaluation_end, policy=None):
        self.inputs, self.evaluation_end = inputs, evaluation_end
        self.policy = DynamicPolicy() if policy is None else policy
        if type(self.policy) is not DynamicPolicy:
            raise TypeError("the frozen DynamicPolicy type is required")
        self.strategy: DynamicPositionStrategy | None = None

    def __call__(self, request):
        from backtest.cnn_adapter.runner import StrategyBuildResult

        if self.strategy is not None:
            raise ValueError("dynamic factory cannot be reused across accounts")
        if (request.mode != "target" or request.occupancy is None or request.ic_gate is not None
                or request.rank_universe_lookup is not None or request.buy_eligible_lookup is not None):
            raise ValueError("dynamic policy requires its closed raw/CA target entry")
        plan = build_terminal_plan(request.execution_days, self.evaluation_end, buffer_days=3)
        if (plan.evaluation_date != request.signal_days[-1]
                or not set(request.execution_days).issubset(self.inputs.index)):
            raise ValueError("dynamic terminal date differs from signal boundary")
        self.strategy = DynamicPositionStrategy(request.adapter, self.inputs, request.occupancy, plan, self.policy)
        identity = {**self.policy.identity(), "reference_fee_model": dict(self.inputs.fee_identity)}
        return StrategyBuildResult(self.strategy, portfolio_top_n=10, strategy_config_identity=identity)

    def on_update(self, update):
        if self.strategy is None:
            raise ValueError("dynamic observer was not bound by its factory")
        self.strategy.on_update(update)
