"""Whole-key comparisons with explicit future-label dependency limits."""
from __future__ import annotations

from .contracts import CUT, require
from .oracle import day, expected_windows, select_rows


def feature_rows(ds, cutoff=None) -> dict:
    result = {}
    for code, group in ds.groups.items():
        for i, date in enumerate(group["kline_time"]):
            key = (str(code), day(date))
            if cutoff is None or key[1] <= cutoff:
                result[key] = group["features"][i]
    return result


def equal_features(left, right, cutoff=None, *, rule="prefix_features") -> int:
    import numpy as np

    a, b = feature_rows(left, cutoff), feature_rows(right, cutoff)
    require(bool(a) and set(a) == set(b), rule, "full prefix row-key sets must match")
    for key in sorted(a):
        if not np.array_equal(a[key], b[key]):
            index = int(np.flatnonzero(a[key] != b[key])[0])
            require(False, rule, f"first row={key} column={left.feature_cols_out[index]} "
                    f"left={float(a[key][index])!r} right={float(b[key][index])!r}")
    return len(a)


def labels(ds) -> dict:
    out = {}
    for code, start in ds.index:
        group = ds.groups[code]
        pos = start + 59
        out[(str(code), day(group["kline_time"][pos]))] = (
            float(group["future_ret"][pos]), int(group["discrete"][pos]))
    return out


def equal_training(left, right) -> dict:
    require(list(left.index) == list(right.index), "training_windows", "full ordered window index")
    count = equal_features(left, right, rule="training_features")
    a, b = labels(left), labels(right)
    require(a == b and bool(a), "training_labels", "all labels/discrete and complete key sets")
    return {"feature_rows_bitwise_equal": count, "training_labels_equal": len(a)}


def safe_prefix_labels(left, right, left_frame, right_frame, span) -> dict:
    a = expected_windows(select_rows(left_frame.to_dict("records"), *span))
    b = expected_windows(select_rows(right_frame.to_dict("records"), *span))
    wanted = set()
    for key, window in a["windows"].items():
        contributors = window["excess_contributors"]
        deps = [a["raw_dependencies"][(code, key[1])] for code in contributors]
        if key[1] <= CUT and all(max(dates) <= CUT for dates in deps):
            wanted.add(key)
            require(key in b["windows"], "safe_prefix_keys", str(key))
            require(contributors == b["windows"][key]["excess_contributors"],
                    "excess_participant_set", str(key))
            require(all(max(b["raw_dependencies"][(c, key[1])]) <= CUT for c in contributors),
                    "safe_prefix_dependencies", str(key))
    la, lb = labels(left), labels(right)
    require(bool(wanted), "safe_prefix_nonvacuous", "no safe label keys")
    for key in wanted:
        require(key in la and key in lb and la[key] == lb[key], "safe_prefix_labels", str(key))
    return {"safe_label_keys_compared": len(wanted), "cutoff": CUT,
            "criterion": "all price dependencies for every excess contributor <= cutoff; contributor sets equal",
            "cross_cutoff_label_invariance_required": False}
