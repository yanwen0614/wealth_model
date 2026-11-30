"""Independent row-list oracle: no production reader/filter/cutoff imports."""
from __future__ import annotations

import math
import struct
from collections import defaultdict

from .contracts import HORIZON, SEQ, require


def day(value) -> str:
    return str(value)[:10]


def row_key(row) -> tuple[str, str]:
    return str(row["code"]), day(row["kline_time"])


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def select_rows(records: list[dict], start: str, end: str) -> list[dict]:
    by_code = defaultdict(list)
    for original in records:
        if original["is_trading"] and day(original["kline_time"]) <= end:
            by_code[str(original["code"])].append(original)
    selected = []
    for code in sorted(by_code):
        history = sorted(by_code[code], key=lambda row: day(row["kline_time"]))
        keys = [row_key(row) for row in history]
        require(len(keys) == len(set(keys)), "fixture_primary_key", code)
        before = [row for row in history if day(row["kline_time"]) < start]
        inside = [row for row in history if start <= day(row["kline_time"]) <= end]
        if not inside:
            continue
        # Explicit independent constant: seq=60 requires the preceding 59 valid rows.
        for index in range(max(0, len(before) - 59), len(before)):
            selected.append({**before[index], "_transform_context": True})
        for row in inside:
            selected.append({**row, "_transform_context": False})
    return selected


def expected_windows(selected: list[dict]) -> dict:
    by_code = defaultdict(list)
    for row in selected:
        by_code[str(row["code"])].append(row)
    windows, raw, groups, raw_dependencies = {}, {}, {}, {}
    for code in sorted(by_code):
        rows = sorted(by_code[code], key=lambda row: day(row["kline_time"]))
        pending, values = {}, {}
        for pos, row in enumerate(rows):
            used = pos + 1 + HORIZON
            if used >= len(rows):
                continue
            base, target = float(rows[pos + 1]["open"]), float(rows[used]["open"])
            if not math.isfinite(base) or not math.isfinite(target) or base <= 0:
                continue
            key = row_key(row)
            values[key] = f32(target / base - 1)
            if pos < SEQ - 1 or row["_transform_context"]:
                continue
            pending[key] = {"code": code, "label_date": key[1],
                            "feature_dates": [day(r["kline_time"]) for r in rows[pos - 59:pos + 1]],
                            "price_dates": [day(rows[pos + 1]["kline_time"]), day(rows[used]["kline_time"])]}
        if pending:
            windows.update(pending)
            raw.update(values)
            groups[code] = rows
            positions = {row_key(row): i for i, row in enumerate(rows)}
            for key in values:
                pos = positions[key]
                raw_dependencies[key] = [day(rows[pos + 1]["kline_time"]),
                                         day(rows[pos + 1 + HORIZON]["kline_time"])]
    means = defaultdict(list)
    for (code, date), value in raw.items():
        means[date].append((code, value))
    contributors = {date: sorted(code for code, _value in pairs) for date, pairs in means.items()}
    for key, window in windows.items():
        pairs = means[key[1]]
        window["absolute_label"] = raw[key]
        window["excess_before_float32"] = raw[key] - sum(v for _code, v in pairs) / len(pairs)
        window["excess_label"] = f32(window["excess_before_float32"])
        window["excess_contributors"] = contributors[key[1]]
    return {"windows": windows, "groups": groups, "raw_dependencies": raw_dependencies}
