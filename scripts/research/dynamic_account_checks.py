"""通用产物联接；不调用账户或导入策略。"""
from __future__ import annotations

import math

from scripts.research.dynamic_position_study import require

FILL_STATUSES = ('filled', 'forced_exit')
TRADE_IDS = ('episode_id', 'order_id', 'fill_id', 'sequence_no')
ECONOMIC_FIELDS = ('signal_time', 'execution_time', 'instrument_id', 'side', 'shares', 'base_price',
    'execution_price', 'amount', 'commission', 'stamp_tax', 'transfer_fee', 'slippage_cost', 'participation', 'status', 'reason')


def close(actual, expected, label):
    require(type(actual) in (int, float) and type(expected) in (int, float) and math.isfinite(actual) and
            math.isfinite(expected) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6), label)


def check_raw_fill_identity(raw, ledger):
    fills = [row for row in ledger if row['phase'] == 'fill']
    observed = [trade for trade in raw if trade['status'] in FILL_STATUSES]
    by_id = {row['fill_id']: row for row in fills}
    require(len(by_id) == len(fills) and None not in by_id, 'duplicate/missing ledger fill identity')
    seen = set()
    for trade in observed:
        fill_id = trade['fill_id']
        require(fill_id in by_id and fill_id not in seen, 'raw fill identity absent/duplicate')
        seen.add(fill_id)
        update = by_id[fill_id]
        payload = update['trade']
        require(all(trade[key] == update[key] == payload[key] for key in TRADE_IDS), 'raw/ledger four-ID mismatch')
        require(all(trade[key] == payload[key] for key in ECONOMIC_FIELDS), 'raw/ledger fill economic payload mismatch')
    require(seen == set(by_id), 'ledger fill omitted from raw trades')
    # 非成交TradeEvent可以没有身份；不由拒单/锁定行伪造FILL。
    return {'fills_joined': len(seen), 'nonfill_IDs_required': False}


def check_intent_sources(trace, orders, ledger):
    intents = [row for row in trace if row['kind'] == 'intent']
    by_id = {row['order_id']: row for row in intents}
    require(len(by_id) == len(intents), 'duplicate intent ID')
    results = {row['order']['order_id']: row for row in orders}
    require(len(results) == len(orders) and set(results) == set(by_id), 'intent/order_result identity differs')
    submitted = {}
    terminal = {}
    for row in ledger:
        require(row['phase'] in ('submitted', 'fill', 'terminal', 'snapshot'), 'unknown core execution phase')
        if row['phase'] == 'submitted':
            require(row['order_id'] not in submitted, 'duplicate submitted order')
            submitted[row['order_id']] = row
        elif row['phase'] == 'terminal':
            require(row['order_id'] not in terminal, 'duplicate terminal order')
            terminal[row['order_id']] = row
    require(set(terminal) == set(by_id) and set(submitted).issubset(by_id), 'intent/terminal/submitted identity differs')
    for order_id, intent in by_id.items():
        order = results[order_id]['order']
        require((intent['code'], intent['side'], intent['shares']) ==
                (order['instrument_id'], order['side'], order['shares']), 'intent code/side/shares differ from real order')
        for row in (item for item in ledger if item['order_id'] == order_id):
            require(row['episode_id'] == order['episode_id'], 'intent episode differs from ledger order source')
            active = row['active_orders'].get(order_id)
            if active is not None:
                require(active['instrument_id'] == intent['code'] and active['side'] == intent['side'], 'active order source differs')
                remaining = active['remaining_shares']
                require(type(remaining) is int and 0 <= remaining <= intent['shares'], 'active order quantity exceeds intent')
                if row['phase'] == 'submitted':
                    require(remaining == intent['shares'], 'submitted shares differ from original intent')
        if order_id not in submitted:
            require(results[order_id]['status'] == 'rejected' and terminal[order_id]['trading_date'] == intent['day'],
                    'non-submitted order is not a real same-day scheduling rejection')
        else:
            require(submitted[order_id]['trading_date'] > intent['day'], 'SUBMITTED must be on actual later execution day')
    for row in ledger:
        if row['phase'] == 'snapshot':
            for order_id, active in row['active_orders'].items():
                require(order_id in by_id, 'scheduled snapshot order has no intent')
                intent = by_id[order_id]
                require(active['instrument_id'] == intent['code'] and active['side'] == intent['side'] and
                        active['remaining_shares'] == intent['shares'], 'scheduled snapshot order payload differs')
    return {'submitted': len(submitted), 'scheduled_same_day_rejections': len(by_id) - len(submitted)}


def quantities(values, label):
    result = {}
    for code, value in values.items():
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0 and float(value).is_integer(), label)
        if value > 0:
            result[code] = int(value)
    return result


def bridge_snapshots(snapshots, ledger, initial_capital=1_000_000.0):
    """以真实core收盘快照桥接同日最后post_state；不合成NAV。"""
    final = {}
    for row in ledger:
        day = row['trading_date']
        if day not in final or row['sequence_no'] > final[day]['sequence_no']:
            final[day] = row
    require(set(final) == {row['date'] for row in snapshots}, 'snapshot/ledger execution calendar differs')
    anchor = snapshots[0]
    close(anchor['nav'], initial_capital, 'fresh anchor NAV differs')
    close(anchor['cash'], initial_capital, 'fresh anchor cash differs')
    close(anchor['available_cash'], initial_capital, 'fresh anchor available cash differs')
    require(not anchor['positions'] and not anchor['unlisted_entitlements'], 'anchor is not empty assets')
    close(anchor['receivables_value'], 0.0, 'anchor has receivables')
    for snapshot in snapshots:
        row = final[snapshot['date']]
        require(row['phase'] == 'snapshot', 'last daily ledger event is not a real close snapshot')
        state = row['post_state']
        close(snapshot['cash'], state['cash'], 'snapshot/ledger close cash differs')
        close(snapshot['available_cash'], state['available_cash'], 'snapshot/ledger close available cash differs')
        held = quantities({code: position['shares'] for code, position in snapshot['positions'].items()}, 'snapshot shares invalid')
        require(held == quantities(state['positions'], 'ledger shares invalid'), 'snapshot/ledger close positions differ')
        locked = quantities(state['locked'], 'ledger locked shares invalid')
        require(all(quantity <= held.get(code, 0) for code, quantity in locked.items()), 'locked shares exceed actual snapshot holdings')
        if 'locked' in snapshot:
            require(quantities(snapshot['locked'], 'snapshot locked invalid') == locked, 'snapshot/ledger locked differs')
        unlisted = snapshot['unlisted_entitlements']
        require(set(unlisted) == set(state['unlisted_entitlements']), 'snapshot/ledger unlisted keys differ')
        for key, item in unlisted.items():
            expected = state['unlisted_entitlements'][key]
            require(item['instrument_id'] == expected['instrument_id'], 'snapshot/ledger unlisted instrument differs')
            close(item['shares'], expected['shares'], 'snapshot/ledger unlisted quantity differs')
            if item['instrument_id'] in state['last_marks']:
                close(item['price'], state['last_marks'][item['instrument_id']], 'unlisted mark differs from final ledger mark')
        for code, position in snapshot['positions'].items():
            close(position['cost'], state['cost'].get(code, 0.0), 'snapshot/ledger cost differs')
            if code in state['last_marks']:
                close(position['price'], state['last_marks'][code], 'position mark differs from final ledger mark')
    return {'days_bridged': len(snapshots), 'locked_scope': 'LEDGER_LOCKS_BOUNDED_BY_ACTUAL_SNAPSHOT_HOLDINGS',
            'core_snapshot_has_locked_field': all('locked' in row for row in snapshots), 'NAV_synthesized': False}
