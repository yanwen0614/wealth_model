"""Independent row selection and pre-excess dependencies; no production imports."""
from __future__ import annotations

import datetime as dt
import math
import re
from itertools import zip_longest


def timestamp(value) -> str:
    text = str(value)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ]00:00:00(?:\.0{1,9})?)?", text):
        raise ValueError("BLOCKED_INPUT: exact naive midnight required, no discarded nanoseconds")
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is not None or parsed.time() != dt.time():
        raise ValueError("BLOCKED_INPUT: timestamp must be naive midnight")
    return parsed.date().isoformat()


def validate_row(row, last):
    code, time = row["code"], timestamp(row["time"])
    if not isinstance(code, str) or not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", code):
        raise ValueError("BLOCKED_INPUT: invalid code")
    if type(row["trading"]) is not bool:
        raise ValueError("BLOCKED_INPUT: nullable/nonboolean trading flag")
    if code in last and time <= last[code]:
        raise ValueError("BLOCKED_INPUT: duplicate or reverse source time")
    last[code] = time
    return time


def select_rows(rows, start_ns, end_ns, context_count=59):
    start, end = timestamp(start_ns), timestamp(end_ns)
    if start > end or context_count != 59:
        raise ValueError("BLOCKED_INPUT: unsupported selection request")
    last, groups = {}, {}
    for row in rows:
        time = validate_row(row, last)
        if row["trading"] and time <= end:
            groups.setdefault(row["code"], []).append(dict(row, time=time))
    selected = []
    for code in sorted(groups):
        before = [r for r in groups[code] if r["time"] < start]
        inside = [r for r in groups[code] if r["time"] >= start]
        if inside:
            selected.extend(dict(r, context=True) for r in before[-59:])
            selected.extend(dict(r, context=False) for r in inside)
    return selected


def enumerate_dependencies(selected, seq_len=60, horizon=10, require_labels=True):
    if (seq_len, horizon, require_labels) != (60, 10, True):
        raise ValueError("BLOCKED_INPUT: unsupported dependency request")
    groups, windows, rejected, numeric_uncovered, candidates, covered = {}, [], [], [], [], True
    for row in selected:
        groups.setdefault(row["code"], []).append(row)
    for code, rows in groups.items():
        for j, row in enumerate(rows):
            reason = None
            if not row["context"] and j >= 59 and j + 11 < len(rows):
                candidates.append({"code": code, "label": row["time"],
                    "inputs": [r["time"] for r in rows[j - 59:j + 1]],
                    "prices": [rows[j + 1]["time"], rows[j + 11]["time"]]})
            if row["context"]:
                reason = "context_label"
            elif j < 59:
                reason = "history_short"
            elif j + 11 >= len(rows):
                reason = "horizon_purge"
            else:
                base, target = float(rows[j + 1]["open"]), float(rows[j + 11]["open"])
                if math.isinf(base) or math.isinf(target):
                    reason, covered = "LABEL_VALIDITY_NOT_COVERED", False
                elif math.isnan(base) or math.isnan(target) or base <= 0:
                    reason = "invalid_price"
                elif not math.isfinite(target / base - 1):
                    reason, covered = "LABEL_VALIDITY_NOT_COVERED", False
            if reason:
                rejected.append({"code": code, "time": row["time"], "reason": reason})
            else:
                if abs(float(rows[j + 11]["open"]) / float(rows[j + 1]["open"]) - 1) > 3.4028234663852886e38:
                    numeric_uncovered.append({"code": code, "label": row["time"], "reason": "float32_overflow"})
                windows.append({"code": code, "label": row["time"],
                                "inputs": [r["time"] for r in rows[j - 59:j + 1]],
                                "prices": [rows[j + 1]["time"], rows[j + 11]["time"]]})
        if sum(w["code"] == code for w in windows) > 250:
            raise ValueError("BLOCKED_UNSUPPORTED_SAMPLING: cap250 binds")
    return {"windows": windows, "rejected": rejected, "covered": covered, "numeric_uncovered": numeric_uncovered,
            "dependency_candidates": candidates}


def compare_actual(expected, dependencies, actual):
    def keys(rows):
        return [(r["code"], r["time"], r["context"], float(r["open"])) for r in rows]

    def equal_rows(a, b):
        return len(a) == len(b) and all(
            x[:3] == y[:3] and (x[3] == y[3] or math.isnan(x[3]) and math.isnan(y[3]))
            for x, y in zip(a, b)
        )

    retained_codes = {w["code"] for w in dependencies["windows"]}
    actual_codes = {r["code"] for r in actual["rows"]}
    zero_window_drops = sorted({r["code"] for r in expected} - retained_codes - actual_codes)
    comparable = [r for r in expected if r["code"] not in zero_window_drops]
    row_match = equal_rows(keys(comparable), keys(actual["rows"]))
    unknown = {(r["code"], r["time"]) for r in dependencies["rejected"]
               if r["reason"] == "LABEL_VALIDITY_NOT_COVERED"}
    known_actual = [w for w in actual["windows"] if (w["code"], w["label"]) not in unknown]
    window_match = dependencies["windows"] == known_actual
    status = "DIFFERENCE" if not row_match or not window_match else (
        "MATCHED" if dependencies["covered"] and not zero_window_drops else "NOT_COVERED")
    first_row_difference = None
    if not row_match:
        for i, (left, right) in enumerate(zip_longest(keys(comparable), keys(actual["rows"]))):
            if left is None or right is None or not equal_rows([left], [right]):
                first_row_difference = {"index": i, "expected": left, "actual": right}
                break
    first_window_difference = next(({"index": i, "expected": a, "actual": b}
        for i, (a, b) in enumerate(zip_longest(dependencies["windows"], known_actual)) if a != b), None)
    expected_keys = {(r["code"], r["time"]) for r in expected}
    actual_keys = {(r["code"], r["time"]) for r in actual["rows"]}

    def missing(items, available):
        return sum(any((w["code"], time) not in available for time in w["inputs"] + w["prices"])
                   for w in items)

    candidates = dependencies["dependency_candidates"]
    unique = {(w["code"], w["label"], tuple(w["inputs"]), tuple(w["prices"])): w
              for w in candidates + actual["windows"]}
    all_dependencies = list(unique.values())
    missing_expected = missing(all_dependencies, expected_keys)
    missing_actual = missing(all_dependencies, actual_keys)
    dependency_exists = missing_expected == 0 and missing_actual == 0 and bool(candidates)
    return {"status": status,
            "selected_rows": row_match, "dependency_existence": dependency_exists,
            "dependency_expected_count": len(candidates), "dependency_actual_count": len(actual["windows"]),
            "dependency_checked_count": len(all_dependencies),
            "dependency_missing_expected_count": missing_expected, "dependency_missing_actual_count": missing_actual,
            "pre_excess_window_membership": window_match if dependencies["covered"] else "NOT_COVERED",
            "excess_label_availability": "NOT_COVERED", "expected_rows": len(expected),
            "actual_rows": len(actual["rows"]), "expected_windows": len(dependencies["windows"]),
            "actual_windows": len(actual["windows"]), "uncertain_labels": sorted(unknown),
            "zero_window_groups_not_observable": zero_window_drops,
            "first_row_difference": first_row_difference, "first_window_difference": first_window_difference}
