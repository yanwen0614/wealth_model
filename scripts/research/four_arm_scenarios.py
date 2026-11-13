"""Associate observed zero requests with same-day evidence; missing means UNKNOWN."""
from collections import Counter

from scripts.research.four_arm_study import require


def associate(rows, source):
    events, outcomes = [], Counter()
    executions = []
    for index, row in enumerate(rows, 1):
        if row['kind'] == 'execution':
            executions.append((index, row['update']))
        if row['kind'] != 'exit_zero_request':
            continue
        day, code = row.get('trading_date'), row['episode']['code']
        require(row['decision']['kind'] in ('complete', 'wait'), 'unknown zero kind wire value')
        episode_id, leg = row['episode'].get('episode_id'), row.get('exit_leg')
        order_legs = row.get('exit_order_legs', {})
        related = [(i, e) for i, e in executions if day is not None and e.get('trading_date') == day
                   and episode_id and e.get('episode_id') == episode_id
                   and type(leg) is int and e.get('order_id') in order_legs
                   and order_legs[e['order_id']] == leg
                   and (e.get('trade') or {}).get('instrument_id') == code
                   and e['trade'].get('side') == 'sell']
        refs = [f'{source}:{i}' for i, _ in related]
        locked = row.get('account', {}).get('locked', {}).get(code)
        state = row.get('execution_state') or {}
        quote_suspension = state['market_state'] == 'suspended' if state.get('market_state') in (
            'suspended', 'trading') else None
        limits = [state.get('limit_up'), state.get('limit_down')]
        quote_limit = any(limits) if all(type(v) is bool for v in limits) else (
            True if any(v is True for v in limits) else None)
        # Positive locked shares alone do not establish a T+1 lot/order cause.
        t1 = None
        suspension = quote_suspension if related else None
        limit = quote_limit if related else None
        partial = True if any(e['trade'].get('status') == 'partial' and e['trade'].get('side') == 'sell'
                              for _, e in related) else None
        kind, reason = row['decision']['kind'], row['reason']
        outcomes[kind + ':' + reason] += 1
        events.append({'date': day, 'code': code, 'kind': kind, 'reason': reason,
            'zero_ref': f'{source}:{index}', 'locked': locked,
            'episode_id': episode_id, 'exit_leg': leg, 'exit_order_legs': order_legs,
            'quote_suspension': quote_suspension, 'quote_limit': quote_limit,
            'locked_ref': f'{source}:{index}#/account/locked/{code}',
            'execution_state_ref': f'{source}:{index}#/execution_state' if state else None,
            'execution_refs': refs, 't_plus_one': t1, 'suspension': suspension,
            'limit': limit, 'partial': partial,
            'association': 'prior same-day execution with captured episode/order/exit-leg mapping; co-observation, not WAIT cause'})
    names = ('t_plus_one', 'suspension', 'limit', 'partial')
    scenarios = {name: {'observed_true': sum(e[name] is True for e in events),
                        'unknown': sum(e[name] is None for e in events),
                        'dates': sorted({e['date'] for e in events if e[name] is True}),
                        'status': 'OBSERVED' if any(e[name] is True for e in events) else 'NOT_VERIFIED'}
                 for name in names}
    return {'events': events, 'scenarios': scenarios, 'outcomes': dict(outcomes),
            'status': 'OBSERVED_ONLY', 'real_market_coverage_proven': False,
            't_plus_one_definition': 'UNKNOWN without captured lot/order lock provenance; locked alone is insufficient',
            'partial_definition': 'prior same-day partial sell linked by captured episode/order/exit-leg mapping',
            'scope': 'per-event association; fixture branch coverage is not real market coverage'}
