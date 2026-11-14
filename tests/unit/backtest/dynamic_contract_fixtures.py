"""Synthetic owner/approval records test validation, not live execution evidence."""
import copy
import hashlib
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_context_prepare import reference
from scripts.research.dynamic_evidence_contracts import ROOT, git_blob, source_names
from scripts.research.dynamic_position_artifacts import write


@lru_cache(maxsize=1)
def frozen_sources():
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    values = {}
    for name in source_names(head):
        values[name] = {'raw_sha256': study.sha(ROOT / name), 'git_sha256': hashlib.sha256(git_blob(head, name)).hexdigest()}
    return head, values


def approval(root, role) -> tuple[dict[str, str], dict[str, Any]]:
    head, sources = frozen_sources()
    module = 'scripts.research.' + ('dynamic_position_consume' if role == 'consumer' else 'dynamic_context_prepare')
    value: dict[str, Any] = {'schema': f'dynamic_{role}_approval_v1', 'approval': 'CODE_REVIEWED', 'H': head,
        'required_sources': sorted(sources), 'sources': copy.deepcopy(sources), 'git_repo': str(ROOT),
        'entry': {'module': module, 'source': module.replace('.', '/') + '.py',
                  'argv_prefix': [sys.executable, '-B', '-m', module]}, 'fixture': 'NOT_LIVE_APPROVAL_AUTHORITY'}
    path = Path(root) / (role + '_approval.json')
    write(path, value)
    return reference(path), value


def owner(argv) -> dict[str, Any]:
    return {'status': 'OWNED_CHILD_EXITED', 'pid': 777, 'parent_pid': 776, 'native_creation_time': 'synthetic',
        'started': '2026-01-01T00:00:00+00:00', 'ended': '2026-01-01T00:00:01+00:00', 'argv': argv,
        'child_exit_code': 0, 'fixture': 'SHAPE_ONLY_NOT_ACTUAL_POPEN'}
