"""Private process-local observation/faults around the unchanged production reader."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from .contracts import require
from .oracle import day, row_key, select_rows


@contextmanager
def observe_reader(frame, cfg, allowed: set[Path], trace: dict, fault: str = "none"):
    import pandas as pd

    from data import reader

    original_pf = reader.pq.ParquetFile
    original_time = reader.apply_time_filter_with_context
    original_limit = reader.context_limit_for
    original_read = reader.read_parquet_streaming
    records = frame.to_dict("records")
    expected = select_rows(records, cfg.start_date, cfg.end_date)
    trace.update(physical_row_groups=[], returned_rows=[], selected_rows=[])

    class ObservedFile:
        def __init__(self, path, *args, **kwargs):
            canonical = Path(path).resolve()
            require(canonical in allowed, "input_path", str(path))
            require(canonical.stat().st_size <= 16 * 1024**2, "input_size", str(path))
            self.inner = original_pf(path, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def read_row_group(self, index, columns=None, **kwargs):
            table = self.inner.read_row_group(index, columns=columns, **kwargs)
            dates = table.column("kline_time").to_pylist() if "kline_time" in table.column_names else []
            event = {"row_group": index, "columns": list(table.column_names), "decoded_rows": table.num_rows,
                     "decoded_date_min": min(map(day, dates)) if dates else None,
                     "decoded_date_max": max(map(day, dates)) if dates else None}
            trace["physical_row_groups"].append(event)
            return table

    def observed_read(*args, **kwargs):
        result = original_read(*args, **kwargs)
        trace["returned_rows"] = [list(row_key(r)) for r in result.to_dict("records")]
        return result

    def observed_time(data, config):
        result = original_time(data, config)
        if fault == "end_extra":
            extra = next(r for r in records if r["is_trading"] and day(r["kline_time"]) > config.end_date)
            result = pd.concat([result, pd.DataFrame([{**extra, "_transform_context": False}])], ignore_index=True)
        actual = sorted((*row_key(r), bool(r["_transform_context"])) for r in result.to_dict("records"))
        wanted = sorted((*row_key(r), r["_transform_context"]) for r in expected)
        trace["selected_rows"] = [list(r) for r in actual]
        trace["expected_selected_rows"] = [list(r) for r in wanted]
        require(actual == wanted, "selected_rows", f"expected={len(wanted)} actual={len(actual)}; full keys differ")
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(reader.pq, "ParquetFile", ObservedFile))
        stack.enter_context(patch.object(reader, "read_parquet_streaming", observed_read))
        stack.enter_context(patch.object(reader, "apply_time_filter_with_context", observed_time))
        if fault == "context58":
            stack.enter_context(patch.object(reader, "context_limit_for", lambda c: original_limit(c) - 1))
        yield
