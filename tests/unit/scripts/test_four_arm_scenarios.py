"""Event/date association tests, never reads market sources."""
import unittest

from scripts.research import four_arm_scenarios as scenarios


def zero(day='2021-04-01', **changes):
    return {'kind': 'exit_zero_request', 'trading_date': day,
            'episode': {'code': 'AAA', 'episode_id': 'CURRENT'}, 'exit_leg': 0,
            'exit_order_legs': {'SELL_ORDER': 0}, 'decision': {'kind': 'wait'}, 'reason': 'locked',
            'account': {'locked': {'AAA': 100}}, **changes}


class ScenarioTest(unittest.TestCase):
    def test_kind_wire_values_match_verbatim_enum_without_loading_strategy(self):
        import ast
        from enum import StrEnum
        from pathlib import Path
        root = Path(__file__).resolve().parents[3]
        tree = ast.parse((root / 'backtest/cnn_adapter/batched_v2.py').read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ZeroRequestKind')
        bindings = {'StrEnum': StrEnum}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'wire_enum', 'exec'), bindings)
        self.assertEqual({k.value for k in bindings['ZeroRequestKind']}, {'complete', 'wait'})

    def test_missing_state_is_unknown_not_false_or_zero(self):
        result = scenarios.associate([zero()], 'trace.jsonl')
        event = result['events'][0]
        self.assertIsNone(event['suspension'])
        self.assertIsNone(event['t_plus_one'])
        self.assertEqual(result['scenarios']['suspension']['status'], 'NOT_VERIFIED')

    def test_date_specific_evidence_never_borrows_other_expiry_day(self):
        rows = [{'kind': 'execution', 'update': {'trading_date': '2021-03-31',
            'trade': {'instrument_id': 'AAA', 'side': 'buy', 'shares': 100, 'status': 'filled'}}},
            zero(execution_state={'market_state': 'suspended', 'limit_down': False})]
        result = scenarios.associate(rows, 'trace.jsonl')
        self.assertIsNone(result['events'][0]['t_plus_one'])
        self.assertIsNone(result['events'][0]['suspension'])
        self.assertTrue(result['events'][0]['quote_suspension'])
        self.assertEqual(result['events'][0]['execution_refs'], [])

    def test_nonempty_t1_partial_limit_and_complete_have_evidence_refs(self):
        rows = [{'kind': 'execution', 'update': {'trading_date': '2021-04-01',
            'trade': {'instrument_id': 'AAA', 'side': 'buy', 'shares': 100, 'status': 'filled'}}},
            {'kind': 'execution', 'update': {'trading_date': '2021-04-01', 'episode_id': 'CURRENT', 'order_id': 'SELL_ORDER',
            'trade': {'instrument_id': 'AAA', 'side': 'sell', 'shares': 100, 'status': 'partial'}}},
            zero(execution_state={'market_state': 'trading', 'limit_down': True, 'limit_up': False}),
            zero(decision={'kind': 'complete'}, reason='target_met')]
        result = scenarios.associate(rows, 'trace.jsonl')
        self.assertIsNone(result['events'][0]['t_plus_one'])
        self.assertTrue(result['events'][0]['partial'])
        self.assertTrue(result['events'][0]['limit'])
        self.assertEqual(result['events'][0]['execution_refs'], ['trace.jsonl:2'])
        self.assertEqual(result['outcomes'], {'wait:locked': 1, 'complete:target_met': 1})
        self.assertFalse(result['real_market_coverage_proven'])


if __name__ == '__main__':
    unittest.main()
