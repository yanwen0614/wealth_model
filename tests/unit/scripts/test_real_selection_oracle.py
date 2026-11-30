"""Small independent selection contracts; never opens production inputs."""
import datetime as dt
import importlib
import math
import unittest


def rows(pre=59, inside=71):
    origin = dt.date(2020, 1, 1)
    return [{"code": "000001.SZ", "time": (origin + dt.timedelta(days=i)).isoformat(),
             "trading": True, "open": 10.0, "locator": [0, i]} for i in range(pre + inside)]


class OracleTests(unittest.TestCase):
    def setUp(self):
        self.mod = importlib.import_module("scripts.research.causal_probe.row_oracle")

    def check_span(self, pre):
        source = rows(pre)
        selected = self.mod.select_rows(source, source[pre]["time"], source[-1]["time"])
        return source, selected, self.mod.enumerate_dependencies(selected)

    def test_context_58_59_60(self):
        for pre in (58, 59, 60):
            with self.subTest(pre=pre):
                _source, selected, result = self.check_span(pre)
                self.assertEqual(sum(r["context"] for r in selected), min(pre, 59))
                self.assertEqual(len(result["windows"]), 60 - (pre == 58))

    def test_horizon_endpoint_and_negative_set(self):
        for count, expected in ((70, 0), (71, 1)):
            source = rows(0, count)
            selected = self.mod.select_rows(source, source[0]["time"], source[-1]["time"])
            result = self.mod.enumerate_dependencies(selected)
            self.assertEqual(len(result["windows"]), expected)
            if expected:
                self.assertEqual(result["windows"][0]["prices"], [source[60]["time"], source[70]["time"]])
                self.assertEqual(len(result["windows"][0]["inputs"]), 60)

    def test_price_validity(self):
        for base, target, expected, covered in (
            (0, 10, 0, True), (-1, 10, 0, True), (math.nan, 10, 0, True),
            (10, math.nan, 0, True), (10, 0, 1, True), (10, -1, 1, True),
            (math.inf, 10, 0, False), (1e-300, 1e300, 0, False),
        ):
            with self.subTest(base=base, target=target):
                source = rows(0, 71)
                source[60]["open"], source[70]["open"] = base, target
                selected = self.mod.select_rows(source, source[0]["time"], source[-1]["time"])
                result = self.mod.enumerate_dependencies(selected)
                self.assertEqual(len(result["windows"]), expected)
                self.assertEqual(result["covered"], covered)

    def test_false_rows_do_not_count(self):
        source = rows()
        source[60:60] = [dict(source[59], time="2020-02-29T01:00", trading=False)]
        with self.assertRaises(ValueError):
            self.mod.select_rows(source, source[59]["time"], source[-1]["time"])

    def test_duplicate_or_reverse_rejected(self):
        for source in ([*rows(), rows()[-1]], list(reversed(rows()))):
            with self.assertRaises(ValueError):
                self.mod.select_rows(source, "2020-02-29", "2020-05-30")

    def test_full_comparison_detects_extra_and_missing(self):
        _source, selected, result = self.check_span(59)
        actual = {"rows": selected, "windows": result["windows"]}
        self.assertEqual(self.mod.compare_actual(selected, result, actual)["status"], "MATCHED")
        actual["windows"] = actual["windows"][1:]
        self.assertEqual(self.mod.compare_actual(selected, result, actual)["status"], "DIFFERENCE")

    def test_context_count_fault_and_extra_row_are_differences(self):
        _source, selected, result = self.check_span(59)
        self.assertEqual(self.mod.compare_actual(selected, result,
                         {"rows": selected[1:], "windows": result["windows"]})["status"], "DIFFERENCE")
        bad = [dict(w) for w in result["windows"]]
        bad[0]["prices"] = bad[0]["prices"][::-1]
        self.assertEqual(self.mod.compare_actual(selected, result,
                         {"rows": selected, "windows": bad})["status"], "DIFFERENCE")

    def test_discovery_rules_and_fixed_lexical_sample(self):
        source = importlib.import_module("scripts.research.causal_probe.real_source")
        records = []
        start = dt.date(2019, 7, 1)
        for code in ("000004.SZ", "000002.SZ", "000001.SZ", "000003.SZ"):
            first = 92 if code == "000003.SZ" else 0
            for i in range(first, 275):
                records.append({"code": code, "time": (start + dt.timedelta(days=i)).isoformat(),
                                "trading": not (code == "000002.SZ" and 100 <= i < 105)})
        result = source.discover(iter(records))["training"]
        self.assertEqual([result["samples"][kind]["code"] for kind in source.CATEGORIES],
                         ["000001.SZ", "000002.SZ", "000003.SZ"])
        self.assertEqual(result["strict_IPO"], "NOT_COVERED")
        result2 = source.discover(iter(records), excluded=("000001.SZ",))["training"]
        self.assertEqual(result2["samples"]["normal"]["code"], "000004.SZ")

    def test_discovery_empty_class_and_cross_group_duplicate(self):
        source = importlib.import_module("scripts.research.causal_probe.real_source")
        self.assertTrue(all(x is None for x in source.discover(iter([]))["training"]["samples"].values()))
        records = rows()
        with self.assertRaises(ValueError):
            source.discover(iter([*records, records[-1]]))

    def test_nan_flag_and_timezone_rejected(self):
        for replacement in ({"trading": None}, {"time": "2020-01-01T00:00:00+00:00"},
                            {"code": None}, {"time": "2020-01-01T12:00:00"},
                            {"time": "2020-01-01T00:00:00.000000001"}):
            record = dict(rows()[0], **replacement)
            with self.assertRaises((ValueError, TypeError)):
                self.mod.select_rows([record], "2020-01-01", "2020-02-01")

    def test_cap_and_no_inside_rows(self):
        records = rows(59, 400)
        selected = self.mod.select_rows(records, records[59]["time"], records[-1]["time"])
        with self.assertRaises(ValueError):
            self.mod.enumerate_dependencies(selected)
        self.assertEqual(self.mod.select_rows(rows(), "2022-01-01", "2022-02-01"), [])

    def test_unknown_label_is_uncovered_not_invented_missing_window(self):
        source = rows(0, 71)
        source[60]["open"] = math.inf
        selected = self.mod.select_rows(source, source[0]["time"], source[-1]["time"])
        dependencies = self.mod.enumerate_dependencies(selected)
        actual = {"rows": selected, "windows": [{"code": source[0]["code"], "label": source[59]["time"],
                  "inputs": [r["time"] for r in source[:60]], "prices": [source[60]["time"], source[70]["time"]]}]}
        self.assertEqual(self.mod.compare_actual(selected, dependencies, actual)["status"], "NOT_COVERED")

    def test_v2_dependency_presence_is_independent_of_membership_and_unknown(self):
        source = rows(0, 71)
        source[60]["open"] = math.inf
        selected = self.mod.select_rows(source, source[0]["time"], source[-1]["time"])
        dependencies = self.mod.enumerate_dependencies(selected)
        actual = {"rows": selected, "windows": []}
        report = self.mod.compare_actual(selected, dependencies, actual)
        self.assertTrue(report["dependency_existence"])
        self.assertEqual(report["dependency_expected_count"], 1)
        self.assertEqual(report["pre_excess_window_membership"], "NOT_COVERED")
        actual["rows"] = [r for r in selected if r["time"] != source[70]["time"]]
        report = self.mod.compare_actual(selected, dependencies, actual)
        self.assertFalse(report["dependency_existence"])
        self.assertEqual(report["dependency_missing_actual_count"], 1)


if __name__ == "__main__":
    unittest.main()
