"""已知core1.3形状的合成产物；仅验证消费，不启动收益账户。"""
from __future__ import annotations

import copy
import json
from datetime import UTC, date, datetime, timedelta
from typing import Any
from unittest.mock import patch

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_position_artifacts import (
    json_value,
    nav_metrics,
    observed_comparison,
    seal_manifest,
    write,
    write_rows,
)


def rewrite(path, value):
    if path.exists():
        path.unlink()
    write(path, value)


def fixture(root, benchmark_growth=0.0):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from backtest_core.contracts.config import CostConfig
    from backtest_core.contracts.enums import EventStatus, ReasonCode, Side
    from backtest_core.contracts.events import TradeEvent
    from backtest_core.contracts.result import EvaluationResult, MetricMethodology
    from backtest_core.evaluation import evaluate_account
    from backtest_core.io import ResultStore, RunManifest

    from scripts.research.c3_union_from_ledger import summarize_ledger
    from scripts.research.dynamic_position_consume import REQUIRED, generic_module

    root.mkdir()
    calendar = []
    day = date(2024, 12, 2)
    while len(calendar) < 26:
        if day.weekday() < 5:
            calendar.append(day.isoformat())
        day += timedelta(days=1)
    main, execution = calendar[20:23], calendar[19:26]
    curve = {day: 100.0 * (1 + index * benchmark_growth) for index, day in enumerate(calendar)}
    pq.write_table(pa.table({'kline_time': [datetime.fromisoformat(day) for day in calendar],
                            'close': list(curve.values())}), root / 'benchmark_source.parquet')
    benchmark_sha = study.sha(root / 'benchmark_source.parquet')
    commission = CostConfig(commission_rate_buy=.0002, commission_rate_sell=.0002, min_commission=5,
                            stamp_tax_rate=.0005, transfer_fee_rate=.00001)
    policy = {'fixture': 'KNOWN_CORE_SHAPE_NOT_A_DYNAMIC_POLICY_PROOF'}
    spec = {'fold': 'F1', 'windows': {'test_start': main[0], 'test_end': main[-1]}, 'main_dates': main,
        'calendar': calendar, 'execution_calendar': execution, 'trend_history': calendar[:20],
        'artifacts': {'predictions': {'path': 'synthetic', 'sha256': 'a' * 64}},
        'inheritance': {'registry': {'sha256': study.REGISTRY_SHA}}, 'actions_history': {'path': 'synthetic', 'sha256': 'b' * 64},
        'benchmark': {'snapshot': {'sha256': benchmark_sha}}}
    context = {'execution_H': 'e' * 40, 'strategy_config_identity': json.dumps(policy),
        'resolved': {'commission': commission.model_dump(mode='json'), 'tax_policy': 'pretax',
                     'execution': {'execution_mode': 't1_open', 'final_liquidation': 'mark'}}}
    state: dict[str, Any] = {'cash': 1_000_000.0, 'available_cash': 1_000_000.0, 'positions': {}, 'locked': {}, 'cost': {},
             'last_marks': {}, 'unlisted_entitlements': {}}
    ledger, snapshots, trace = [], [], []
    active = {'o1': {'instrument_id': '000001.SZ', 'side': 'buy', 'remaining_shares': 200,
                     'status': 'LEG_QUEUED', 'episode_id': 'c1'}}

    def emit(day, phase, before, after, *, trade=None, status=None, pending=None):
        number = len(ledger) + 1
        row = {'phase': phase, 'event_id': f'tiny:execution:{number}', 'sequence_no': number, 'trading_date': day,
            'episode_id': 'c1' if phase != 'snapshot' else None, 'order_id': 'o1' if phase != 'snapshot' else None,
            'attempt_id': 'o1:attempt:1' if phase != 'snapshot' else None, 'fill_id': trade['fill_id'] if trade else None,
            'trade': trade, 'status': status, 'reason': 'capacity_exceeded' if status == 'partial' else None,
            'cash_delta': after['cash'] - before['cash'], 'pre_state': copy.deepcopy(before), 'post_state': copy.deepcopy(after),
            'active_orders': copy.deepcopy(pending or {})}
        ledger.append(row)
        trace.append({'kind': 'feedback', 'day': day, **{key: row[key] for key in
                     ('event_id', 'sequence_no', 'phase', 'order_id', 'fill_id')}})

    fill = TradeEvent(signal_time=datetime.fromisoformat(main[0] + 'T15:00:00+08:00'),
        execution_time=datetime.fromisoformat(main[1] + 'T09:30:00+08:00'), instrument_id='000001.SZ', side=Side.BUY,
        shares=100, base_price=10.0, execution_price=10.01, amount=1001.0, commission=5.0, stamp_tax=0.0,
        transfer_fee=.01001, slippage_cost=1.0, participation=.01, status=EventStatus.FILLED, reason=None,
        episode_id='c1', order_id='o1', fill_id='o1:attempt:1:fill:1', sequence_no=4)
    skipped = TradeEvent(signal_time=fill.signal_time, execution_time=fill.execution_time, instrument_id='000001.SZ',
        side=Side.BUY, shares=100, base_price=10.0, execution_price=None, amount=0.0, commission=0.0, stamp_tax=0.0,
        transfer_fee=0.0, slippage_cost=0.0, participation=None, status=EventStatus.SKIPPED, reason=ReasonCode.CAPACITY_EXCEEDED)
    prices = (None, None, 12.0, 13.0, 13.1, 13.2, 13.3)
    for index, day in enumerate(execution):
        before = copy.deepcopy(state)
        if day == main[0]:
            trace.append({'kind': 'intent', 'day': day, 'order_id': 'o1', 'code': '000001.SZ', 'side': 'buy', 'shares': 200})
        if day == main[1]:
            emit(day, 'submitted', state, state, pending=active)
            state['cash'] -= 1006.01001
            state['available_cash'] = state['cash']
            state['positions'] = {'000001.SZ': 100.0}
            state['locked'] = {'000001.SZ': 100.0}
            state['cost'] = {'000001.SZ': 10.0601001}
            emit(day, 'fill', before, state, trade=json_value(fill), status='filled')
            emit(day, 'terminal', state, state, status='partial')
        if day > main[1]:
            state['locked'] = {}
        price = prices[index]
        if price is not None:
            state['last_marks'] = {'000001.SZ': price}
        positions = {}
        if state['positions']:
            assert price is not None
            positions = {'000001.SZ': {'shares': 100, 'cost': 10.0601001, 'price': price, 'market_value': 100 * price}}
        snapshot = {'date': day, 'cash': state['cash'], 'available_cash': state['available_cash'], 'positions': positions,
            'nav': state['cash'] + sum(row['market_value'] for row in positions.values()), 'receivables_value': 0.0,
            'gross_receivables_value': 0.0, 'withholding_payable_value': 0.0, 'unlisted_entitlements': {},
            'gross_cash_dividends_paid': 0.0, 'withheld_cash_dividends_paid': 0.0}
        snapshots.append(snapshot)
        emit(day, 'snapshot', state, state, pending=active if day == main[0] else None)
    orders = [{'order': {'instrument_id': '000001.SZ', 'side': 'buy', 'shares': 200, 'cash_amount': None,
                        'episode_id': 'c1', 'order_id': 'o1', 'limit_price': None}, 'status': 'partial',
               'filled_shares': 100, 'fill_price': 10.01, 'fees': 6.01001, 'reason': 'capacity_exceeded', 'attempt_id': 'o1:attempt:1'}]
    write_rows(root / 'ledger.jsonl', ledger)
    write_rows(root / 'all_snapshots.jsonl', snapshots)
    write_rows(root / 'order_results.jsonl', orders)
    write_rows(root / 'trades_raw.jsonl', [fill, skipped])
    write_rows(root / 'decisions.jsonl', trace)
    by_day = {row['date']: row for row in snapshots}
    main_nav = [{'date': day, 'nav': by_day[day]['nav']} for day in main]
    buffer_days = [main[-1], *execution[-3:]]
    buffer_nav = [{'date': day, 'nav': by_day[day]['nav']} for day in buffer_days]
    write_rows(root / 'nav_main.jsonl', main_nav)
    write_rows(root / 'nav_buffer.jsonl', buffer_nav)
    methodology = MetricMethodology(final_mark_policy='last_close')
    metrics = evaluate_account([1_000_000.0, *[row['nav'] for row in main_nav]], methodology, trade_amounts=(1001.0,))
    result = EvaluationResult('1.3', '0.1.3', 'fixture', 'tiny', 'fixture', {}, {}, metrics, methodology,
                              (fill, skipped), (), {}, {'layer': 'account'})
    store_manifest = RunManifest('1.3', '0.1.3', 'fixture', 'tiny', 'fixture', 'fixture-config', 'fixture-data',
                                  methodology, datetime(2025, 1, 1, tzinfo=UTC))
    ResultStore(root / 'result').write(result, store_manifest)
    historical = generic_module('_tiny_historical', 'backtest/cnn_adapter/historical_costs.py')
    resolved = historical.resolve_historical_costs(execution_date=fill.execution_time.date(), market='SZSE_A', commission=commission)
    write_rows(root / 'resolved_costs.jsonl', [{'date': main[1], 'code': '000001.SZ', 'config': resolved.model_dump(mode='json')}])
    write(root / 'context.json', context)
    write(root / 'states.json', [])
    write(root / 'actions.json', [])
    with patch.object(study, 'HS300_SHA', benchmark_sha):
        write(root / 'benchmark_main.json', study.benchmark_window(curve, main))
        write(root / 'benchmark_buffer.json', study.benchmark_window(curve, buffer_days))
    main_metrics = nav_metrics(main_nav, 1_000_000, research_main=True)
    benchmark_annual = study.read(root / 'benchmark_main.json')['annual']
    main_metrics['excess'] = main_metrics['annual'] - benchmark_annual
    run = {'config_hash': 'fixture-config', 'data_fingerprint': 'fixture-data', 'core_main_metrics': metrics,
        'main_metrics': main_metrics, 'buffer_metrics': nav_metrics(buffer_nav, by_day[main[-1]]['nav']),
        'evaluation_assets': by_day[main[-1]], 'true_post_buffer_assets': snapshots[-1],
        'economic_status': 'PASS' if main_metrics['annual'] >= 0 and main_metrics['excess'] > 0 else 'FAIL',
        'dividends': {segment: {'gross_cash_dividends_paid': 0.0, 'withheld_cash_dividends_paid': 0.0} for segment in ('main', 'buffer')}}
    write(root / 'run.json', run)
    write(root / 'observed_A_comparison.json', observed_comparison(root, spec, context))
    write(root / 'union.json', summarize_ledger(root / 'ledger.jsonl'))
    for name in REQUIRED:
        if not (root / name).exists():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            write(root / name, {'fixture': 'UPSTREAM_IDENTITY_GATES_TESTED_SEPARATELY'})
    seal_manifest(root, 'e' * 40, 'K3:F1')
    return spec, benchmark_sha
