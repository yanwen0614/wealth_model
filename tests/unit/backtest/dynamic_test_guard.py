"""Application guard for tiny tests; not an OS sandbox."""
import builtins
import functools
import io
import os
import sqlite3
from pathlib import Path
from urllib.parse import unquote


def install(root):
    allowed = (str(root / 'tmp').replace('\\', '/').casefold(), str(root / 'tests').replace('\\', '/').casefold())

    def check(value):
        if not isinstance(value, (str, bytes, os.PathLike)):
            return
        text = unquote(os.fsdecode(os.fspath(value))).replace('\\', '/')
        if text.casefold().startswith('file:'):
            text = text[5:].split('?')[0]
        lower = text.casefold()
        if lower.startswith(('z:', '//')):
            raise PermissionError('TINY_TEST_GUARD: Z/UNC input forbidden: ' + text)
        absolute = str(Path(text).absolute()).replace('\\', '/').casefold()
        production = ('/cnn_evidence/' in absolute or '/logs/walkforward' in absolute or '/train_data_t1_' in absolute)
        data = lower.endswith(('.npz', '.parquet', '.db', '.sqlite', '.sqlite3'))
        if (production or data) and not any(absolute == base or absolute.startswith(base + '/') for base in allowed):
            raise PermissionError('TINY_TEST_GUARD: production/nonfixture data forbidden: ' + text)

    def wrap(function):
        @functools.wraps(function)
        def guarded(*args, **kwargs):
            value = args[0] if args else next((kwargs[key] for key in ('file', 'path', 'source', 'database') if key in kwargs), None)
            check(value)
            return function(*args, **kwargs)
        return guarded

    builtins.open = wrap(builtins.open)
    io.open = wrap(io.open)
    os.open = wrap(os.open)
    os.stat = wrap(os.stat)
    os.lstat = wrap(os.lstat)
    sqlite3.connect = wrap(sqlite3.connect)
    original_import = builtins.__import__

    def import_guard(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise ImportError('TINY_TEST_GUARD: Torch is outside this fixture gate')
        return original_import(name, *args, **kwargs)

    builtins.__import__ = import_guard
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    from scripts.research.dynamic_evidence_contracts import preload_schema

    preload_schema()

    np.load = wrap(np.load)
    pd.read_parquet = wrap(pd.read_parquet)
    pq.read_table = wrap(pq.read_table)
    original_parquet_init = pq.ParquetFile.__init__

    def guarded_parquet_init(self, source, *args, **kwargs):
        check(source)
        original_parquet_init(self, source, *args, **kwargs)

    setattr(pq.ParquetFile, '__init__', guarded_parquet_init)
    pq.read_schema = wrap(pq.read_schema)
    return {'scope': 'PYTHON_IO_NUMPY_PANDAS_PARQUET_SQLITE_Z_UNC_PRODUCTION_DATA', 'OS_sandbox': False}
