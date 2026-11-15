import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.research import dynamic_position_run as entry
from scripts.research.dynamic_position_artifacts import write
from tests.unit.backtest.dynamic_study_fixtures import fixture


class TestDynamicResearchEntry(unittest.TestCase):
    def test_default_is_metadata_only_and_never_calls_execution(self):
        parent = entry.ROOT / 'tmp'
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            plan, _ = fixture(temporary)
            path = Path(temporary) / 'plan.json'
            write(path, plan)
            output = io.StringIO()
            with patch.object(entry, 'execute', side_effect=AssertionError('account forbidden')), redirect_stdout(output):
                self.assertEqual(entry.main(['--plan', str(path), '--node', 'K3:F1',
                                             '--generation', 'fixture_K3_F1_metadata']), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result['accounts_started'], 0)
            self.assertEqual(result['status'], 'PLAN_ONLY')
            self.assertEqual(result['execution_readiness'], 'NOT_CHECKED')
            self.assertTrue(result['primary'])
