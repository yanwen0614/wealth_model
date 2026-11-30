"""Small announcement-version controls over the optional frozen quant functions."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .contracts import ProbeViolation, require
from .quant_source import load_functions


def run_announcements(out: Path) -> dict:
    import numpy as np
    import pandas as pd

    identity = json.loads((out / "quant_identity.json").read_text(encoding="utf-8"))
    if identity["status"] == "BLOCKED":
        return {**identity, "probe_passed": False}
    try:
        shared, financial, scope = load_functions(out, identity)
    except (ImportError, AttributeError, StopIteration) as exc:
        return {"status": "BLOCKED", "reason": "frozen function dependency unavailable: " + str(exc),
                "probe_passed": False, "full_source_PIT_verified": False}
    except ProbeViolation as exc:
        if exc.rule != "quant_function_scope":
            raise
        return {"status": "BLOCKED", "reason": exc.detail, "probe_passed": False,
                "full_source_PIT_verified": False}
    records = [
        {"id": 1, "变动日期": 20190101, "公告日期": 20190102, "总股本": 100, "是否有效": 1},
        {"id": 2, "变动日期": 20190601, "公告日期": 20190603, "总股本": 200, "是否有效": 1},
        {"id": 3, "变动日期": 20190101, "公告日期": 20191202, "总股本": 120, "是否有效": 1},
        {"id": 4, "变动日期": 20200101, "公告日期": 20191220, "总股本": 300, "是否有效": 1},
        {"id": 5, "变动日期": 20200101, "公告日期": 20200203, "总股本": 330, "是否有效": 1},
    ]
    dates = pd.to_datetime(["2018-12-31", "2019-02-01", "2019-06-04", "2019-12-03", "2019-12-23", "2020-01-02", "2020-02-04"])
    expected = [np.nan, 100, 200, 200, 200, 300, 330]
    frame = pd.DataFrame(records)
    actual = shared._asof_daily_series(shared._build_as_of_series(frame, "总股本", multiplier=1), dates)
    require(actual is not None, "shares_nonvacuous", "missing output")
    require(np.array_equal(actual.to_numpy(), expected, equal_nan=True), "shares_asof", str(actual.tolist()))
    changed = frame.copy()
    changed.loc[changed["公告日期"] > 20190701, "总股本"] *= 7
    alt = shared._asof_daily_series(shared._build_as_of_series(changed, "总股本", multiplier=1), dates)
    require(alt is not None and np.array_equal(actual.iloc[:3], alt.iloc[:3], equal_nan=True),
            "shares_future_version", "future announcements changed known prefix")
    # Explicit private bad selectors: show that each violates at least one hand-computed value.
    negatives = {}
    for mode in ("change_only", "announcement_only", "latest_known", "bfill"):
        wrong = []
        for timestamp in dates:
            t = int(timestamp.strftime("%Y%m%d"))
            candidates = [r for r in records if (r["变动日期"] <= t if mode == "change_only" else
                          r["公告日期"] <= t if mode == "announcement_only" else
                          max(r["变动日期"], r["公告日期"]) <= t)]
            if mode == "bfill" and not candidates:
                wrong.append(records[0]["总股本"])
            elif not candidates:
                wrong.append(np.nan)
            else:
                key = (lambda r: (max(r["变动日期"], r["公告日期"]), r["id"])) if mode == "latest_known" else (
                    lambda r: (r["变动日期"], r["公告日期"], r["id"]))
                wrong.append(max(candidates, key=key)["总股本"])
        negatives[mode] = not np.array_equal(wrong, expected, equal_nan=True)
    require(all(negatives.values()), "shares_fault_sensitivity", str(negatives))
    calendar = pd.to_datetime(["2019-11-01", "2019-11-04", "2019-12-06", "2019-12-09"])
    reports = pd.DataFrame({"report_date": pd.to_datetime(["2019-09-30"] * 2),
        "实际公告日期": [20191101, 20191206], "报表类型": ["5", "1"], "value": [10.0, 20.0]})
    kept = financial._dedupe_consolidated_report(reports)
    require(len(kept) == 2, "financial_versions", "old version must remain")
    effective = financial._effective_report_date(kept, calendar)
    require(list(effective) == list(pd.to_datetime(["2019-11-04", "2019-12-09"])),
            "financial_Tplus1", str(effective.tolist()))
    matrix_input = kept.copy()
    matrix_input.index = pd.DatetimeIndex(effective)
    matrix = financial._asof_cum_matrix(matrix_input, "value")
    require(matrix is not None and matrix.iloc[:, 0].tolist() == [10.0, 20.0], "financial_asof", "version values")
    mutated = matrix_input.copy()
    mutated.iloc[1, mutated.columns.get_loc("value")] = 999
    alternate = financial._asof_cum_matrix(mutated, "value")
    require(alternate.iloc[0, 0] == matrix.iloc[0, 0], "financial_future_version", "prefix changed")
    negatives["financial_latest_only"] = float(kept.iloc[-1]["value"]) != float(matrix.iloc[0, 0])
    negatives["financial_no_Tplus1"] = pd.Timestamp("2019-11-01") != effective.iloc[0]
    require(all(negatives.values()), "announcement_fault_sensitivity", str(negatives))
    require(math.isfinite(float(matrix.iloc[0, 0])), "financial_nonvacuous", "no finite old version")
    return {"status": "PASS_FUNCTION_FIXTURE_ONLY", "probe_passed": True, "scope": scope,
            "shares_expected": [None if np.isnan(v) else v for v in expected], "negative_controls_detected": negatives,
            "full_source_PIT_verified": False, "historical_export_binding_verified": False}
