"""Metered current-file seal and two narrow Arrow scans, no production selector."""
from __future__ import annotations

import datetime as dt
import hashlib
import io
from collections import deque
from typing import Any

from .row_oracle import validate_row


class Metered(io.RawIOBase):
    def __init__(self, stream, budget):
        super().__init__()
        self.stream, self.budget = stream, budget
        position = stream.tell()
        self.size = stream.seek(0, 2)
        stream.seek(position)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.stream.tell()

    def seek(self, offset, whence=0):
        self.budget.check()
        return self.stream.seek(offset, whence)

    def read(self, size=-1):
        remaining = max(0, self.size - self.tell())
        size = remaining if size < 0 else min(size, remaining)
        self.budget.reserve(size)
        result = self.stream.read(size)
        self.budget.returned(len(result), "raw")
        return result

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def current_seal(stream):
    stream.seek(0)
    digest = hashlib.sha256()
    while block := stream.read(1024**2):
        digest.update(block)
    return digest.hexdigest()


def forecast(parquet, raw_size, cache_allowance=128 * 1024**2):
    scans = (("code", "kline_time", "is_trading"), ("code", "kline_time", "is_trading", "open"))
    total = raw_size + cache_allowance + 4 * 1024**2
    for columns in scans:
        for index in range(parquet.metadata.num_row_groups):
            group = parquet.metadata.row_group(index)
            for j in range(group.num_columns):
                column = group.column(j)
                if column.path_in_schema in columns:
                    if column.total_compressed_size < 0 or column.total_uncompressed_size < 0:
                        raise ValueError("BLOCKED_INPUT: missing column sizes")
                    total += column.total_compressed_size
    return total


def scan(parquet, columns, budget, *, rss=None):
    import pyarrow as pa

    if rss is None:
        import psutil

        rss = lambda: psutil.Process().memory_info().rss
    global_row = 0
    for group_id in range(parquet.metadata.num_row_groups):
        group = parquet.metadata.row_group(group_id)
        uncompressed = sum(group.column(j).total_uncompressed_size for j in range(group.num_columns)
                           if group.column(j).path_in_schema in columns)
        if uncompressed < 0 or rss() + 8 * uncompressed + 128 * group.num_rows + 64 * 1024**2 > 768 * 1024**2:
            raise ValueError("RESOURCE_DECODE_FORECAST")
        offset = 0
        for batch in parquet.iter_batches(batch_size=32768, row_groups=[group_id],
                                          columns=list(columns), use_threads=False):
            budget.check()
            values = {name: batch.column(i).to_pylist() for i, name in enumerate(columns) if name != "kline_time"}
            if "open" in values:
                if not pa.types.is_floating(batch.column(batch.schema.get_field_index("open")).type):
                    raise ValueError("BLOCKED_INPUT: open must have a floating Arrow type")
                values["open"] = [float("nan") if value is None else value for value in values["open"]]
            times = batch.column(batch.schema.get_field_index("kline_time"))
            if not pa.types.is_timestamp(times.type) or times.type.tz is not None:
                raise ValueError("BLOCKED_INPUT: raw timestamp type/timezone")
            exact_times = times.cast(pa.timestamp("ns")).cast(pa.int64()).to_pylist()
            for ns in exact_times:
                if ns is None or ns % 86_400_000_000_000:
                    raise ValueError("BLOCKED_INPUT: raw timestamp not exact midnight")
            values["kline_time"] = [(dt.date(1970, 1, 1) + dt.timedelta(days=ns // 86_400_000_000_000)).isoformat()
                                    for ns in exact_times]
            for i in range(batch.num_rows):
                yield {"code": values["code"][i], "time": values["kline_time"][i],
                       "trading": values["is_trading"][i], "open": values["open"][i] if "open" in values else None,
                       "locator": [group_id, offset + i], "global_row": global_row + offset + i}
            offset += batch.num_rows
        if offset != group.num_rows:
            raise ValueError("BLOCKED_INPUT: Arrow row count mismatch")
        global_row += group.num_rows


SPANS = {"training": ("2019-10-01", "2020-03-31"),
         "validation": ("2020-04-01", "2020-09-30")}
CATEGORIES = ("normal", "suspension", "history-short")


def discover(records, excluded=()):
    last, stats = {}, {role: {} for role in SPANS}
    for row in records:
        time = validate_row(row, last)
        code = row["code"]
        if code in excluded:
            continue
        for role, (start, end) in SPANS.items():
            state = stats[role].setdefault(code, {"pre": 0, "inside": 0, "history": deque(maxlen=59),
                                                 "last_false": None, "run": 0, "recovered": False})
            if time > end:
                continue
            if not row["trading"]:
                state["last_false"] = time
                if time >= start:
                    state["run"] += 1
            elif time < start:
                state["pre"] += 1
                state["history"].append(time)
            else:
                state["inside"] += 1
                if state["run"] >= 5:
                    state["recovered"] = True
                state["run"] = 0
    selections = {}
    for role in SPANS:
        selected: dict[str, Any] = {category: None for category in CATEGORIES}
        counts = dict.fromkeys(CATEGORIES, 0)
        for code in sorted(stats[role]):
            state = stats[role][code]
            if state["inside"] < 71:
                continue
            category = None
            if state["pre"] < 59:
                category = "history-short"
            elif state["recovered"]:
                category = "suspension"
            elif state["last_false"] is None or state["last_false"] < state["history"][0]:
                category = "normal"
            if category:
                counts[category] += 1
                if selected[category] is None:
                    selected[category] = {"code": code, "pre": state["pre"], "inside": state["inside"]}
        selections[role] = {"samples": selected, "eligible_counts": counts, "strict_IPO": "NOT_COVERED"}
    return selections


def collect(records, selections, source_sha):
    codes = {entry["code"] for role in selections.values() for entry in role["samples"].values() if entry}
    last, retained = {}, []
    for row in records:
        time = validate_row(row, last)
        if row["code"] in codes:
            retained.append(dict(row, time=time, source_version=source_sha))
    # Cross-pass candidate counts are independent of cache and required to agree.
    for role, selection in selections.items():
        start, end = SPANS[role]
        for entry in selection["samples"].values():
            if entry:
                rows = [r for r in retained if r["code"] == entry["code"] and r["trading"]]
                if (sum(r["time"] < start for r in rows) != entry["pre"]
                        or sum(start <= r["time"] <= end for r in rows) != entry["inside"]):
                    raise ValueError("BLOCKED_INPUT: source scan statistics changed")
    return retained
