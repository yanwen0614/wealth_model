import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.research import dynamic_position_run as entry


class TestDynamicResearchEntry(unittest.TestCase):
    def test_default_is_metadata_only_and_never_calls_execution(self):
        parent = entry.ROOT / 'tmp'
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            path = Path(temporary) / 'prepared.json'
            path.write_text(json.dumps({'fold': 'F1', 'seed': 42, 'train_protocol': 'half_year',
                'label_mode': 'excess', 'target': 'open_open', 'horizon': 10, 'features': 80,
                'normalize': 'relative', 'predictions': {'path': 'must-not-open', 'sha256': 'none'}}))
            output = io.StringIO()
            with patch.object(entry, 'execute', side_effect=AssertionError('account forbidden')), redirect_stdout(output):
                self.assertEqual(entry.main(['--input', str(path), '--generation', 'metadata_only']), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result['accounts_started'], 0)
            self.assertEqual(result['status'], 'PLAN_ONLY')
            self.assertTrue(result['primary'])
