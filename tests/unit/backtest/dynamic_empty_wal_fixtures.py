"""本地空WAL与句柄替身；diagnostic owner仅为合成契约数据。"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_position_artifacts import write
from scripts.research.dynamic_sqlite_sidecar import ACTION, EMPTY_SHA


def reference(path):
    return {'path': str(Path(path).resolve()), 'sha256': study.sha(path)}


class PinnedConstants(TypedDict):
    PREP_SHA: str
    REGISTRY_SHA: str


class EmptyWalFixture:
    def __init__(self, root, *, other_sidecar=False):
        self.root = root
        self.raw = root / 'raw'
        self.raw.mkdir()
        self.raw_file = self.raw / '000001.SZ.parquet'
        self.raw_file.write_bytes(b'finite raw, never decoded')
        self.database = root / 'fixture.db'
        self.database.write_bytes(b'finite DB byte snapshot, never SQLite-connected')
        self.wal = root / 'fixture.db-wal'
        self.wal.write_bytes(b'')
        self.registry = {str(path): {'path': str(path), 'resolved': str(path.resolve()), 'required': required,
            'exists': True, 'sha256': study.sha(path)} for path, required in
            ((self.raw_file, True), (self.database, True), (self.wal, False))}
        if other_sidecar:
            path = str(self.database) + '-journal'
            self.registry[path] = {'path': path, 'resolved': path, 'required': False, 'exists': True, 'sha256': EMPTY_SHA}
        for number in range(5144 - len(self.registry)):
            path = str(root / f'absent_{number}')
            self.registry[path] = {'path': path, 'resolved': path, 'required': False, 'exists': False}
        registry = root / 'registry.json'
        write(registry, {'files': self.registry})
        manifest = root / 'manifest.json'
        write(manifest, {'files': [{'path': 'producer/source_registry_identified.json', 'sha256': study.sha(registry)}]})
        self.inheritance = {'origin_manifest': reference(manifest), 'registry': reference(registry)}
        identity = study.file_stat(self.wal)
        diagnostic = root / 'diagnostic.json'
        write(diagnostic, {'status': 'EMPTY_WAL_OBSERVED_UNDER_DENY_WRITE_HANDLES', 'DB_content_read': False,
            'source_certification_claimed': False, 'database': str(self.database), 'wal': str(self.wal),
            'wal_before': identity, 'wal_opened': identity, 'wal_after': identity,
            'expected_wal_sha256': EMPTY_SHA, 'actual_wal_sha256': EMPTY_SHA, 'fixture': True})
        owner = root / 'diagnostic_owner.json'
        write(owner, {'status': 'PASS', 'child_exit_code': 0, 'pid': 1, 'parent_pid': 2, 'native_creation_time': '3',
            'started': 'fixture', 'ended': 'fixture', 'argv': ['synthetic-not-a-real-owned-process'], 'fixture': True})
        self.declaration = {'schema': 'dynamic_sqlite_empty_wal_resolution_v1', 'action': ACTION,
            'origin_manifest_sha256': study.sha(manifest), 'registry_sha256': study.sha(registry),
            'database': {'original_path': str(self.database), 'expected_sha256': study.sha(self.database)},
            'wal': {'original_path': str(self.wal), 'expected_sha256': EMPTY_SHA, 'expected_size': 0},
            'diagnostic_result': reference(diagnostic), 'diagnostic_owner_report': reference(owner)}
        self.resolution_path = root / 'resolution.json'
        write(self.resolution_path, self.declaration)
        self.inheritance['sqlite_sidecar_resolution'] = reference(self.resolution_path)
        self.open = set()
        self.db_reads = 0
        self.reader_calls = []
        self.callback: Callable[[EmptyWalFixture], None] | None = None
        self.fail_lock: str | None = None
        self.bad_eof = False

    def pinned_constants(self) -> PinnedConstants:
        return {'PREP_SHA': self.inheritance['origin_manifest']['sha256'], 'REGISTRY_SHA': self.inheritance['registry']['sha256']}

    @contextmanager
    def reader(self, path):
        name = str(path)
        self.reader_calls.append(name)
        if name == self.fail_lock:
            raise PermissionError('fixture simulated deny-write lock failure')
        fixture = self
        with Path(path).open('rb') as handle:
            self.open.add(name)

            class Tracked:
                def fileno(self):
                    return handle.fileno()

                def seek(self, *args):
                    return handle.seek(*args)

                def read(self, *args):
                    if name == str(fixture.database):
                        assert {str(fixture.database), str(fixture.wal)} <= fixture.open, 'DB read without both locks'
                        fixture.db_reads += 1
                    result = handle.read(*args)
                    if name == str(fixture.database) and fixture.callback is not None:
                        fixture.callback(fixture)
                    if name == str(fixture.wal) and fixture.bad_eof:
                        return b'x'
                    return result

            try:
                yield Tracked()
            finally:
                self.open.remove(name)
