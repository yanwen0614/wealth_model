"""Read-only observations and aggregation for the fixed band10 four-arm experiment."""
from __future__ import annotations

import ast
import dataclasses
import json
import math
from collections import Counter
from collections.abc import Mapping
from datetime import date, datetime
from enum import Enum
from pathlib import Path

from scripts.research import halfyear_gate1_run as frozen


def bind_eval_helper_source(prior_path, current_path):
    """Bound, reviewed seed-CLI drift only; every other AST node must remain identical."""
    expected = ('46829204564aabc01db6e62fd194ac9983c8d56b84d714f830f91d5c0a9a5d6f',
                '427aefbad23271b9ca44ba97d8ff720318345f44c23bf33c25927bb048a101c0')
    frozen.require((frozen.sha(prior_path), frozen.sha(current_path)) == expected, 'unexpected eval module drift')
    excluded = {'backtest_fold', 'summarize', '_build_parser', 'main', 'assert_full_evaluation_scope'}
    trees = [ast.parse(Path(p).read_text(encoding='utf-8')) for p in (prior_path, current_path)]
    for tree in trees:
        tree.body = [node for node in tree.body if not (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in excluded)]
    frozen.require(ast.dump(trees[0], include_attributes=False) == ast.dump(trees[1], include_attributes=False),
                   'G-A reused execution helper/global AST changed')
    return {'file': 'scripts/research/walkforward_eval.py', 'prior_sha256': expected[0],
            'current_sha256': expected[1], 'whole_file_identical': False,
            'unchanged_ast_outside_explicit_nonconsumed_entrypoints': True,
            'excluded_functions': sorted(excluded), 'requires_frozen_QG_coverage_review': True,
            'scope': 'F1 execution consumes build_fold_execution_context, not backtest_fold/summary/CLI'}


def json_value(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: json_value(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [json_value(v) for v in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value


class Trace:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('x', encoding='utf-8', newline='\n')
        self.counts = Counter()

    def emit(self, kind, **values):
        self.handle.write(json.dumps(json_value({'kind': kind, **values}), allow_nan=False) + '\n')
        self.handle.flush()
        self.counts[kind] += 1

    def on_update(self, update):
        self.emit('execution', update=update)

    def close(self):
        self.handle.close()


def account_view_snapshot(account):
    """AccountView is a property interface, not a dataclass or writable state."""
    return {key: json_value(getattr(account, key))
            for key in ('cash', 'available_cash', 'positions', 'locked', 'nav')}


def attach_policy_trace(strategy, trace, execution_states=None):
    original = strategy.orders_for
    current_decision = {}

    def capture_exit_call(name, leg):
        method = getattr(strategy, name)
        def wrapped(*args, **kwargs):
            previous = current_decision.get('exit_leg')
            current_decision['exit_leg'] = leg
            try:
                return method(*args, **kwargs)
            finally:
                current_decision['exit_leg'] = previous
        setattr(strategy, name, wrapped)

    capture_exit_call('_exit_tranche_order', 0)
    capture_exit_call('_exit_b_leg_order', 1)

    def orders_for(**kwargs):
        current_decision['day'] = kwargs['trading_date']
        before = json_value(strategy.book.episodes)
        result = original(**kwargs)
        day = kwargs['trading_date']
        trace.emit('decision', trading_date=day, signal_time=kwargs['signal_time'],
                   account=account_view_snapshot(kwargs['account']), episodes_before=before,
                   episodes_after=strategy.book.episodes, orders=result,
                   ranks=strategy._rank_cache.get(day, {}), counters=strategy.counters,
                   policy=strategy.policy.as_dict())
        return result

    strategy.orders_for = orders_for
    classify = strategy._classify_exit_zero

    def classify_exit(episode, account):
        reason = classify(episode, account)
        from backtest.cnn_adapter.batched_v2 import classify_zero_request
        hold = strategy.book.hold_state(episode.code)
        decision = classify_zero_request(episode, hold, lot_zero=strategy._held(account, episode.code) == 0)
        frozen.require(decision.reason == reason, 'zero-request trace disagrees with actual decision')
        day = current_decision.get('day')
        state = None if execution_states is None or day is None else execution_states.get((episode.code, day))
        trace.emit('exit_zero_request', trading_date=day, episode=episode, hold=hold,
                   account=account_view_snapshot(account), decision=decision, reason=reason,
                   exit_leg=current_decision.get('exit_leg'),
                   exit_order_legs=dict(episode._exit_tranche_of_order),
                   execution_state=state, execution_state_key=None if day is None else [episode.code, str(day)])
        return reason

    strategy._classify_exit_zero = classify_exit


def checked_number(row, key):
    value = row[key]
    frozen.require(type(value) in (int, float) and math.isfinite(value), 'unknown numeric field: ' + key)
    return float(value)


def trade_costs(rows, resolver):
    totals = {k: 0.0 for k in ('amount', 'commission', 'stamp_tax', 'transfer_fee', 'slippage_cost')}
    fills, minimum, statuses, reasons, sides = 0, 0, Counter(), Counter(), Counter()
    for row in rows:
        statuses[row['status']] += 1
        reasons[str(row['reason'])] += 1
        if checked_number(row, 'shares') <= 0:
            continue
        frozen.require(row['status'] in ('filled', 'partial'), 'positive shares outside executed status')
        fills += 1
        sides[row['side']] += 1
        values = {key: checked_number(row, key) for key in totals}
        for key, value in values.items():
            totals[key] += value
        resolved = resolver(date.fromisoformat(row['execution_time'][:10]), row['instrument_id'])
        rate = resolved.commission_rate_buy if row['side'] == 'buy' else resolved.commission_rate_sell
        minimum += int(values['amount'] * rate < resolved.min_commission)
    return {'unit': 'CNY; shares are individual shares', 'aggregation': 'raw trade events once; never ledger+parquet sum',
            'filled_event_count': fills, 'buy_fills': sides['buy'], 'sell_fills': sides['sell'],
            'minimum_commission_binding_count': minimum, 'totals': totals,
            'cash_fees': sum(totals[k] for k in ('commission', 'stamp_tax', 'transfer_fee')),
            'slippage_basis': 'embedded in execution price; reported separately, not subtracted twice',
            'other_fee_fields': 'not exposed by core TradeEvent; not assumed zero',
            'dividend_tax_policy': 'pretax', 'formal_actual': False,
            'statuses': dict(statuses), 'reasons': dict(reasons)}


def policy_triggers(path):
    rows = frozen.load_jsonl(path)
    decisions = [r for r in rows if r['kind'] == 'decision']
    frozen_days, exit_days, scaled_days = set(), set(), set()
    previous_scaled = 0
    for row in decisions:
        day, episodes = row['trading_date'], row['episodes_after']
        if any(e['episode_target'] > 0 and not e['carry'] and not e['abandoned'] and
               not e['exit_started'] and e['tranches_settled'] < row['policy']['tranches']
               for e in episodes):
            frozen_days.add(day)
        if any(e['exit_started'] for e in episodes):
            exit_days.add(day)
        current = row['counters']['scaled_budget_count']
        if current > previous_scaled:
            scaled_days.add(day)
        previous_scaled = current
    counters = decisions[-1]['counters'] if decisions else {}
    zero = [r for r in rows if r['kind'] == 'exit_zero_request']
    return {'decision_days': len({r['trading_date'] for r in decisions}),
            'frozen_target_days': len(frozen_days),
            'frozen_target_days_definition': 'decision dates with a funded, unfinished, nonabandoned entry episode; not carry',
            'cancelled_continuation_count': counters.get('cancelled_continuation_count'),
            'scaled_budget_ratio': len(scaled_days) / len(decisions) if decisions else None,
            'scaled_budget_ratio_definition': 'decisions incrementing scaled_budget_count / all strategy decisions',
            'episode_deleted_after_reject': counters.get('episode_deleted_after_reject'),
            'exit_lock_days': len(exit_days), 'exit_lock_days_definition': 'decision dates with latched exit_started',
            'zero_request_observed': dict(Counter((r['decision']['kind'] + ':' + r['reason']) for r in zero)),
            'scenario_gate': 'OBSERVED_ONLY; absent T+1/limit/suspension/COMPLETE scenes are NOT_VERIFIED',
            'last_decision_counters': counters}
