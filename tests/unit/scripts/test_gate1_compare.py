"""第一门比对原语与退化配置的单测（纯 CPU、无 parquet/GPU/大文件）。

覆盖点：
- ``compare_nav`` 按 IEEE-754 位模式比较（1 ULP / ``-0.0`` 都能检出）；
- ``compare_intents`` 比较买入候选集与卖出请求股数；
- ``band_equivalence`` 复现冻结 note B.2 的集合等价（含占用集边界）；
- ``occupied_codes_at_decision`` 取当日「最后一条非 SNAPSHOT」的权威 post_state；
- ``BatchedOrdersStrategy`` 在 ``tranches=1/exit_tranches=1`` 下的发单口径与基线同源
  （卖出请求全量 held、买入预算 ``usable / len(candidates)``）。
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from backtest.cnn_adapter.batched_v2 import BatchedPolicyV2, tranche_weights
from scripts.research.gate1_compare import (
    band_equivalence,
    compare_intents,
    compare_nav,
    compare_orders,
    load_intent_rows,
    occupied_codes_at_decision,
)


def _nav(day: str, value: float, **extra) -> dict:
    return {"date": day, "nav": value, **extra}


class CompareNavTest(unittest.TestCase):
    def test_identical_rows_pass(self) -> None:
        left = [_nav("2025-04-01", 1_000_000.0), _nav("2025-04-02", 1_004_321.5)]
        right = [_nav("2025-04-01", 1_000_000.0), _nav("2025-04-02", 1_004_321.5)]
        result = compare_nav(left, right)
        self.assertTrue(result["ok"])
        self.assertEqual(result["n_nav_mismatch"], 0)

    def test_one_ulp_mismatch_detected(self) -> None:
        base = 1_004_321.5
        bumped = math.nextafter(base, math.inf)
        left = [_nav("2025-04-02", base)]
        right = [_nav("2025-04-02", bumped)]
        result = compare_nav(left, right)
        self.assertFalse(result["ok"])
        self.assertEqual(result["n_nav_mismatch"], 1)
        self.assertEqual(result["first_mismatch"]["kind"], "nav_bits")

    def test_signed_zero_detected(self) -> None:
        # -0.0 与 0.0 数值相等但位模式不同：NAV 不允许靠数值相等掩盖
        result = compare_nav([_nav("2025-04-02", 0.0)], [_nav("2025-04-02", -0.0)])
        self.assertFalse(result["ok"])

    def test_missing_day_detected(self) -> None:
        left = [_nav("2025-04-01", 1.0), _nav("2025-04-02", 1.0)]
        right = [_nav("2025-04-01", 1.0)]
        result = compare_nav(left, right)
        self.assertFalse(result["ok"])
        self.assertEqual(result["mismatches"][0]["kind"], "date_series")
        self.assertEqual(result["mismatches"][0]["missing_in_right"], ["2025-04-02"])

    def test_positions_diff_detected(self) -> None:
        left = [_nav("2025-04-02", 1.0, positions={"000001.SZ": 100})]
        right = [_nav("2025-04-02", 1.0, positions={"000001.SZ": 200})]
        result = compare_nav(left, right)
        self.assertFalse(result["ok"])
        self.assertEqual(result["mismatches"][0]["kind"], "positions_mismatch")


class CompareIntentsTest(unittest.TestCase):
    def test_identical_intents_pass(self) -> None:
        left = {"2025-04-02": {"buy": ["000001.SZ"], "sell": [("000002.SZ", 500)]}}
        right = {"2025-04-02": {"buy": ["000001.SZ"], "sell": [("000002.SZ", 500)]}}
        self.assertTrue(compare_intents(left, right)["ok"])

    def test_buy_candidate_diff_detected(self) -> None:
        left = {"2025-04-02": {"buy": ["000001.SZ"], "sell": []}}
        right = {"2025-04-02": {"buy": ["000003.SZ"], "sell": []}}
        result = compare_intents(left, right)
        self.assertFalse(result["ok"])
        self.assertEqual(result["first_mismatch"]["kind"], "buy_candidates")

    def test_sell_share_diff_detected(self) -> None:
        left = {"2025-04-02": {"buy": [], "sell": [("000002.SZ", 500)]}}
        right = {"2025-04-02": {"buy": [], "sell": [("000002.SZ", 600)]}}
        result = compare_intents(left, right)
        self.assertFalse(result["ok"])
        self.assertEqual(result["first_mismatch"]["kind"], "sell_decisions")

    def test_missing_day_is_difference(self) -> None:
        left = {"2025-04-02": {"buy": ["000001.SZ"], "sell": []}}
        right: dict = {}
        result = compare_intents(left, right)
        self.assertFalse(result["ok"])


class BandEquivalenceTest(unittest.TestCase):
    """B.2 必须「完整覆盖 + 全部一致」才 pass；缺证据是 incomplete，不是通过。"""

    def _ranking(self, codes: tuple[str, ...]):
        return lambda day: codes

    def test_full_coverage_passes(self) -> None:
        codes = tuple(f"{index:06d}.SZ" for index in range(1, 21))
        occupied = {"2025-04-02": frozenset({"000001.SZ", "000002.SZ"})}
        result = band_equivalence(occupied=occupied, ranking=self._ranking(codes),
                                  entry_band=10, max_holdings=10,
                                  required_days=("2025-04-02",))
        # slots = 8；前 10 名去掉 2 个占用后剩 8 个 = slots，两带相同
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "pass")
        self.assertIsNone(result["reason"])
        self.assertEqual(result["n_days_checked"], 1)
        self.assertEqual(result["n_days_required"], 1)

    def test_equivalence_holds_across_multiple_days(self) -> None:
        codes = tuple(f"{index:06d}.SZ" for index in range(1, 21))
        occupied = {"2025-04-01": frozenset(),
                    "2025-04-02": frozenset({"000001.SZ"})}
        result = band_equivalence(occupied=occupied, ranking=self._ranking(codes),
                                  entry_band=10, max_holdings=10,
                                  required_days=("2025-04-01", "2025-04-02"))
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["n_days_checked"], 2)

    def test_missing_one_day_is_incomplete_not_pass(self) -> None:
        """评审反例：传 2 天只有 1 天证据，此前静默跳过仍 ok=True。"""
        codes = tuple(f"{index:06d}.SZ" for index in range(1, 21))
        result = band_equivalence(occupied={"2025-04-01": frozenset()},
                                  ranking=self._ranking(codes), entry_band=10,
                                  max_holdings=10,
                                  required_days=("2025-04-01", "2025-04-02"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["reason"], "missing_occupied_evidence")
        self.assertEqual(result["missing_days"], ["2025-04-02"])
        self.assertEqual(result["n_days_checked"], 1)
        self.assertEqual(result["n_days_required"], 2)
        self.assertFalse(result["evidence_complete"])

    def test_zero_evidence_with_nonempty_days_is_incomplete(self) -> None:
        codes = tuple(f"{index:06d}.SZ" for index in range(1, 21))
        result = band_equivalence(occupied={}, ranking=self._ranking(codes),
                                  entry_band=10, max_holdings=10,
                                  required_days=("2025-04-02",))
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["reason"], "missing_occupied_evidence")
        self.assertEqual(result["n_days_checked"], 0)

    def test_empty_required_days_is_incomplete(self) -> None:
        result = band_equivalence(occupied={}, ranking=self._ranking(("A",)),
                                  entry_band=10, max_holdings=10,
                                  required_days=())
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["reason"], "empty_required_days")
        self.assertEqual(result["n_days_required"], 0)

    def test_mismatch_with_full_coverage_is_fail(self) -> None:
        codes = tuple(f"{index:06d}.SZ" for index in range(1, 21))
        # band=5 时 slots=10 > 5 → 两带不同，必须被检出且 status=fail
        narrow = band_equivalence(occupied={"2025-04-02": frozenset()},
                                  ranking=self._ranking(codes), entry_band=5,
                                  max_holdings=10, required_days=("2025-04-02",))
        self.assertFalse(narrow["ok"])
        self.assertEqual(narrow["status"], "fail")
        self.assertEqual(narrow["reason"], "candidate_set_mismatch")

    def test_band_above_reference_rejected(self) -> None:
        with self.assertRaises(ValueError):
            band_equivalence(occupied={}, ranking=self._ranking(("A",)), entry_band=101,
                             max_holdings=10, required_days=())


class OccupiedAtDecisionTest(unittest.TestCase):
    def _write(self, rows: list[dict]) -> Path:
        directory = Path(tempfile.mkdtemp(prefix="gate1_occ_"))
        path = directory / "ledger.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        return path

    @staticmethod
    def _state(positions=None, locked=None, entitlements=None) -> dict:
        return {"positions": positions or {}, "locked": locked or {},
                "unlisted_entitlements": entitlements or {}}

    def test_last_non_snapshot_state_wins(self) -> None:
        rows = [
            {"phase": "snapshot", "sequence_no": 1, "trading_date": "2025-04-02",
             "post_state": self._state({"000001.SZ": 100})},
            {"phase": "submitted", "sequence_no": 2, "trading_date": "2025-04-02",
             "post_state": self._state({"000001.SZ": 100})},
            {"phase": "fill", "sequence_no": 3, "trading_date": "2025-04-02",
             "post_state": self._state({"000001.SZ": 200})},
            {"phase": "snapshot", "sequence_no": 4, "trading_date": "2025-04-02",
             "post_state": self._state({"000001.SZ": 200})},
        ]
        occupied = occupied_codes_at_decision(self._write(rows))
        self.assertEqual(occupied["2025-04-02"], frozenset({"000001.SZ"}))

    def test_locked_and_unlisted_count(self) -> None:
        rows = [
            {"phase": "snapshot", "sequence_no": 1, "trading_date": "2025-04-03",
             "post_state": self._state(
                 {"000001.SZ": 100}, {"000002.SZ": 50},
                 {"op": {"instrument_id": "000003.SZ", "shares": 10}})},
        ]
        occupied = occupied_codes_at_decision(self._write(rows))
        self.assertEqual(occupied["2025-04-03"],
                         frozenset({"000001.SZ", "000002.SZ", "000003.SZ"}))

    def test_zero_quantity_excluded(self) -> None:
        rows = [
            {"phase": "snapshot", "sequence_no": 1, "trading_date": "2025-04-03",
             "post_state": self._state({"000001.SZ": 0}, {"000002.SZ": 0},
                                       {"op": {"instrument_id": "000003.SZ", "shares": 0}})},
        ]
        occupied = occupied_codes_at_decision(self._write(rows))
        self.assertEqual(occupied["2025-04-03"], frozenset())


class CompareOrdersTest(unittest.TestCase):
    @staticmethod
    def _order(code: str, budget: float, *, shares: int = 100) -> dict:
        import struct
        return {"instrument_id": code, "side": "buy",
                "cash_amount_bits": struct.pack(">d", budget).hex(),
                "requested_shares": None, "filled_shares": shares,
                "status": "filled", "reason": None, "fees": 5.0}

    def test_identical_orders_pass(self) -> None:
        rows = [self._order("000001.SZ", 100_000.0)]
        self.assertTrue(compare_orders(rows, [dict(row) for row in rows])["ok"])

    def test_one_ulp_budget_detected_even_when_shares_equal(self) -> None:
        # 关键回归：缩放 1 ULP 后整手股数不变，只看成交会漏掉这个漂移
        budget = 100_000.0
        nudged = math.nextafter(budget, math.inf)
        left = [self._order("000001.SZ", budget)]
        right = [self._order("000001.SZ", nudged)]
        result = compare_orders(left, right)
        self.assertFalse(result["ok"])
        self.assertEqual(result["left_only"], 1)
        self.assertEqual(result["right_only"], 1)

    def test_duplicate_orders_counted(self) -> None:
        row = self._order("000001.SZ", 50.0)
        result = compare_orders([row, dict(row)], [dict(row)])
        self.assertFalse(result["ok"])


class LoadIntentRowsTest(unittest.TestCase):
    def test_dedupes_repeated_active_order_snapshots(self) -> None:
        rows = [
            {"phase": "submitted", "sequence_no": 1, "trading_date": "2025-04-02",
             "active_orders": {
                 "o1": {"instrument_id": "000001.SZ", "side": "buy", "remaining_shares": None},
                 "o2": {"instrument_id": "000002.SZ", "side": "sell", "remaining_shares": 500},
             }},
            {"phase": "submitted", "sequence_no": 2, "trading_date": "2025-04-02",
             "active_orders": {
                 "o1": {"instrument_id": "000001.SZ", "side": "buy", "remaining_shares": None},
                 "o2": {"instrument_id": "000002.SZ", "side": "sell", "remaining_shares": 500},
             }},
        ]
        directory = Path(tempfile.mkdtemp(prefix="gate1_intent_"))
        path = directory / "ledger.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        intents = load_intent_rows(path)
        self.assertEqual(intents["2025-04-02"]["buy"], ["000001.SZ"])
        self.assertEqual(intents["2025-04-02"]["sell"], [("000002.SZ", 500)])


class DegeneratePolicyTest(unittest.TestCase):
    def test_single_tranche_weights_are_unity(self) -> None:
        self.assertEqual(tranche_weights(1, "equal"), (1.0,))

    def test_policy_accepts_frozen_degenerate_config(self) -> None:
        policy = BatchedPolicyV2(name="gate1", tranches=1, exit_tranches=1,
                                 entry_band=10, exit_rank=600, max_holdings=10,
                                 cash_reserve=0.0, lot_size=100)
        payload = policy.as_dict()
        self.assertEqual(payload["tranches"], 1)
        self.assertEqual(payload["exit_tranches"], 1)
        self.assertEqual(payload["entry_band"], 10)
        self.assertEqual(payload["exit_rank"], 600)
        self.assertEqual(payload["weights"], [1.0])

    def test_exit_rank_must_not_be_below_entry_band(self) -> None:
        with self.assertRaises(ValueError):
            BatchedPolicyV2(entry_band=600, exit_rank=100)


class ResourceGateTest(unittest.TestCase):
    """资源门必须能真的挡住「有并发回测」——空转的门等于没有门。"""

    def test_competitor_scan_returns_list_of_dicts(self) -> None:
        from scripts.research.gate1_run import _backtest_competitors
        result = _backtest_competitors()
        self.assertIsInstance(result, list)
        for item in result:
            self.assertIn("pid", item)
            self.assertIn("command", item)

    def test_competitor_scan_excludes_given_pids(self) -> None:
        import os

        from scripts.research.gate1_run import _backtest_competitors
        result = _backtest_competitors(exclude_pids=[os.getpid()])
        self.assertNotIn(os.getpid(), {item["pid"] for item in result})

    def test_snapshot_reports_three_conditions(self) -> None:
        from scripts.research import gate1_run
        original_mem = gate1_run._sample_free_memory
        original_gpu = gate1_run._gpu_state
        original_comp = gate1_run._backtest_competitors
        gate1_run._sample_free_memory = lambda **_: _memory(8.0)
        gate1_run._gpu_state = lambda: _gpu_known(idle=True)
        gate1_run._backtest_competitors = lambda **_: []
        try:
            snapshot = gate1_run._resource_snapshot()
        finally:
            gate1_run._sample_free_memory = original_mem
            gate1_run._gpu_state = original_gpu
            gate1_run._backtest_competitors = original_comp
        for key in ("free_memory_gb", "memory_status", "memory_ok", "gpu_status",
                    "gpu_ok", "no_competitor_ok", "satisfied"):
            self.assertIn(key, snapshot)
        self.assertTrue(snapshot["satisfied"])

    def test_unknown_memory_is_not_satisfied(self) -> None:
        from scripts.research import gate1_run
        original_mem = gate1_run._sample_free_memory
        original_gpu = gate1_run._gpu_state
        original_comp = gate1_run._backtest_competitors
        gate1_run._sample_free_memory = lambda **_: _memory_unknown()
        gate1_run._gpu_state = lambda: _gpu_known(idle=True)
        gate1_run._backtest_competitors = lambda **_: []
        try:
            snapshot = gate1_run._resource_snapshot()
        finally:
            gate1_run._sample_free_memory = original_mem
            gate1_run._gpu_state = original_gpu
            gate1_run._backtest_competitors = original_comp
        self.assertEqual(snapshot["memory_status"], "unknown")
        self.assertFalse(snapshot["memory_ok"])
        self.assertIsNone(snapshot["free_memory_gb"])
        self.assertFalse(snapshot["satisfied"])
        decision = gate1_run._skip_gate_decision(snapshot, skip=True)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "rejected_memory_unknown")

    def test_unknown_gpu_is_not_satisfied(self) -> None:
        from scripts.research import gate1_run
        original_mem = gate1_run._sample_free_memory
        original_gpu = gate1_run._gpu_state
        original_comp = gate1_run._backtest_competitors
        gate1_run._sample_free_memory = lambda **_: _memory(8.0)
        gate1_run._gpu_state = lambda: {"available": False, "status": "unknown",
                                        "reason": "nvidia-smi unavailable"}
        gate1_run._backtest_competitors = lambda **_: []
        try:
            snapshot = gate1_run._resource_snapshot()
        finally:
            gate1_run._sample_free_memory = original_mem
            gate1_run._gpu_state = original_gpu
            gate1_run._backtest_competitors = original_comp
        self.assertEqual(snapshot["gpu_status"], "unknown")
        self.assertFalse(snapshot["gpu_ok"])
        self.assertFalse(snapshot["satisfied"])
        decision = gate1_run._skip_gate_decision(snapshot, skip=True)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "rejected_gpu_unknown")

    def test_gpu_busy_is_not_satisfied(self) -> None:
        from scripts.research import gate1_run
        original_mem = gate1_run._sample_free_memory
        original_gpu = gate1_run._gpu_state
        original_comp = gate1_run._backtest_competitors
        gate1_run._sample_free_memory = lambda **_: _memory(8.0)
        gate1_run._gpu_state = lambda: _gpu_known(idle=False)
        gate1_run._backtest_competitors = lambda **_: []
        try:
            snapshot = gate1_run._resource_snapshot()
        finally:
            gate1_run._sample_free_memory = original_mem
            gate1_run._gpu_state = original_gpu
            gate1_run._backtest_competitors = original_comp
        self.assertEqual(snapshot["gpu_status"], "known")
        self.assertFalse(snapshot["gpu_ok"])
        self.assertFalse(snapshot["satisfied"])


def _memory(minimum_gb: float) -> dict:
    """构造「3 次全有限」的有效内存采样结果。"""
    return {
        "readings_gb": [minimum_gb] * 3,
        "minimum_gb": minimum_gb,
        "samples": 3,
        "interval_seconds": 5.0,
        "non_finite_indices": [],
        "all_readings_finite": True,
        "enough_samples": True,
        "valid": True,
    }


def _memory_unknown() -> dict:
    """构造「读数非有限」的无效内存采样结果（未知不得当作充足）。"""
    return {
        "readings_gb": [float("nan"), float("nan"), float("nan")],
        "minimum_gb": None,
        "samples": 3,
        "interval_seconds": 5.0,
        "non_finite_indices": [0, 1, 2],
        "all_readings_finite": False,
        "enough_samples": True,
        "valid": False,
    }


def _gpu_known(*, idle: bool) -> dict:
    return {"available": True, "status": "known", "gpus": [], "compute_apps": [],
            "compute_busy": [] if idle else [{"pid": "1", "process_name": "python.exe"}],
            "idle": idle}


class SkipGateDecisionTest(unittest.TestCase):
    """`--skip-resource-gate` 只可豁免「并发回测」，绝不豁免内存/GPU/未知。"""

    @staticmethod
    def _snapshot(*, free_gb: float | None, gpu_ok: bool, competitor_ok: bool,
                  memory_status: str | None = None,
                  gpu_status: str | None = None) -> dict:
        if memory_status is None:
            memory_status = "ok" if (free_gb is not None and free_gb >= 4.0) else "insufficient"
        return {
            "free_memory_gb": free_gb,
            "free_memory_readings_gb": None if free_gb is None else [free_gb] * 3,
            "minimum_free_memory_gb": 4.0,
            "memory_status": memory_status,
            "memory_ok": memory_status == "ok",
            "gpu_status": gpu_status or "known",
            "gpu_ok": gpu_ok,
            "no_competitor_ok": competitor_ok,
            "satisfied": bool(memory_status == "ok" and gpu_ok and competitor_ok),
        }

    def test_all_conditions_met_allows_without_skip(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        decision = _skip_gate_decision(
            self._snapshot(free_gb=8.0, gpu_ok=True, competitor_ok=True), skip=False)
        self.assertTrue(decision["allowed"])
        self.assertIsNone(decision["skip_reason"])

    def test_competitor_only_allows_with_skip(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        decision = _skip_gate_decision(
            self._snapshot(free_gb=8.0, gpu_ok=True, competitor_ok=False), skip=True)
        self.assertTrue(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "competitor_only")
        self.assertEqual(decision["free_memory_gb"], 8.0)

    def test_competitor_without_skip_is_rejected(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        decision = _skip_gate_decision(
            self._snapshot(free_gb=8.0, gpu_ok=True, competitor_ok=False), skip=False)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "rejected_competitor_without_skip")

    def test_memory_shortfall_is_never_exempted(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        # 3.9GB < 4.0GB：即使传 skip 也必须拒绝，且原因明确指向内存
        decision = _skip_gate_decision(
            self._snapshot(free_gb=3.9, gpu_ok=True, competitor_ok=True), skip=True)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "rejected_memory_below_minimum")
        self.assertEqual(decision["free_memory_gb"], 3.9)

    def test_memory_shortfall_takes_priority_over_competitor(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        decision = _skip_gate_decision(
            self._snapshot(free_gb=2.0, gpu_ok=True, competitor_ok=False), skip=True)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "rejected_memory_below_minimum")

    def test_memory_unknown_is_never_exempted(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        # 探测失败 → 未知：即使内存充足、也不传 skip 都必须拒绝
        for skip in (False, True):
            decision = _skip_gate_decision(
                self._snapshot(free_gb=None, gpu_ok=True, competitor_ok=True,
                               memory_status="unknown"), skip=skip)
            self.assertFalse(decision["allowed"])
            self.assertEqual(decision["skip_reason"], "rejected_memory_unknown")

    def test_memory_unknown_takes_priority(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        decision = _skip_gate_decision(
            self._snapshot(free_gb=None, gpu_ok=False, competitor_ok=False,
                           memory_status="unknown", gpu_status="unknown"), skip=True)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "rejected_memory_unknown")

    def test_gpu_compute_is_never_exempted(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        decision = _skip_gate_decision(
            self._snapshot(free_gb=8.0, gpu_ok=False, competitor_ok=True), skip=True)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "rejected_gpu_compute_busy")

    def test_gpu_unknown_is_never_exempted(self) -> None:
        from scripts.research.gate1_run import _skip_gate_decision
        for skip in (False, True):
            decision = _skip_gate_decision(
                self._snapshot(free_gb=8.0, gpu_ok=False, competitor_ok=True,
                               gpu_status="unknown"), skip=skip)
            self.assertFalse(decision["allowed"])
            self.assertEqual(decision["skip_reason"], "rejected_gpu_unknown")


class MemorySamplingTest(unittest.TestCase):
    """内存门必须「连续采样取最小值」，且**读数无效时 fail-closed**。

    连续采样只降低「瞬时误判」的概率，不构成并发保护；有效性才是放行前提。
    """

    def test_takes_minimum_of_samples(self) -> None:
        from scripts.research.gate1_run import _sample_free_memory
        readings = iter([5.00, 4.05, 3.61])
        waits: list[float] = []
        result = _sample_free_memory(samples=3, interval_seconds=5.0,
                                     reader=lambda: next(readings),
                                     sleeper=waits.append)
        self.assertEqual(result["readings_gb"], [5.00, 4.05, 3.61])
        self.assertEqual(result["minimum_gb"], 3.61)
        self.assertEqual(waits, [5.0, 5.0])
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["interval_seconds"], 5.0)
        self.assertTrue(result["valid"])
        self.assertEqual(result["non_finite_indices"], [])

    def test_default_sample_count_and_interval(self) -> None:
        from scripts.research.gate1_run import (
            MEMORY_SAMPLE_INTERVAL_SECONDS,
            MEMORY_SAMPLES,
            _sample_free_memory,
        )
        self.assertGreaterEqual(MEMORY_SAMPLES, 3)
        self.assertGreaterEqual(MEMORY_SAMPLE_INTERVAL_SECONDS, 5.0)
        # 只校验默认采样次数/间隔常量，不真的 sleep 掉 10 秒
        result = _sample_free_memory(interval_seconds=0.0, reader=lambda: 8.0,
                                     sleeper=lambda _: None)
        self.assertEqual(result["samples"], MEMORY_SAMPLES)
        self.assertEqual(result["minimum_gb"], 8.0)

    def test_partial_non_finite_readings_invalidate_samples(self) -> None:
        from scripts.research.gate1_run import _sample_free_memory
        values = iter([float("inf"), 6.0, float("inf")])
        result = _sample_free_memory(samples=3, interval_seconds=0.0,
                                     reader=lambda: next(values), sleeper=lambda _: None)
        # 非有限读数不得被丢弃后仍判通过：整组无效、最小值不给出
        self.assertFalse(result["all_readings_finite"])
        self.assertFalse(result["valid"])
        self.assertEqual(result["non_finite_indices"], [0, 2])
        self.assertIsNone(result["minimum_gb"])
        self.assertEqual(result["readings_gb"][0], float("inf"))

    def test_all_non_finite_is_unknown_not_unlimited(self) -> None:
        """全非有限 = 探测未知，必须 fail-closed（此前锁定 inf 是缺陷）。"""
        from scripts.research import gate1_run
        result = gate1_run._sample_free_memory(
            samples=3, interval_seconds=0.0,
            reader=lambda: float("nan"), sleeper=lambda _: None)
        self.assertFalse(result["all_readings_finite"])
        self.assertFalse(result["valid"])
        self.assertEqual(result["non_finite_indices"], [0, 1, 2])
        self.assertIsNone(result["minimum_gb"])

        original = gate1_run._sample_free_memory
        gate1_run._sample_free_memory = lambda **_: result
        try:
            snapshot = gate1_run._resource_snapshot()
        finally:
            gate1_run._sample_free_memory = original
        self.assertEqual(snapshot["memory_status"], "unknown")
        self.assertFalse(snapshot["memory_ok"])
        self.assertFalse(snapshot["satisfied"])
        decision = gate1_run._skip_gate_decision(snapshot, skip=True)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["skip_reason"], "rejected_memory_unknown")

    def test_insufficient_sample_count_is_invalid(self) -> None:
        from scripts.research.gate1_run import _sample_free_memory
        result = _sample_free_memory(samples=1, interval_seconds=0.0,
                                     reader=lambda: 8.0, sleeper=lambda _: None)
        self.assertFalse(result["enough_samples"])
        self.assertFalse(result["valid"])

    def test_free_memory_reader_returns_nan_when_psutil_missing(self) -> None:
        import builtins

        from scripts.research import gate1_run
        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "psutil":
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = blocked
        try:
            value = gate1_run._free_memory_gb()
        finally:
            builtins.__import__ = real_import
        self.assertFalse(math.isfinite(value))
        self.assertTrue(math.isnan(value))

    def test_snapshot_records_every_reading_and_minimum(self) -> None:
        from scripts.research import gate1_run
        original_mem = gate1_run._sample_free_memory
        original_gpu = gate1_run._gpu_state
        original_comp = gate1_run._backtest_competitors
        gate1_run._sample_free_memory = lambda **_: {
            **_memory(3.2), "readings_gb": [7.0, 4.5, 3.2], "minimum_gb": 3.2}
        gate1_run._gpu_state = lambda: _gpu_known(idle=True)
        gate1_run._backtest_competitors = lambda **_: []
        try:
            snapshot = gate1_run._resource_snapshot()
        finally:
            gate1_run._sample_free_memory = original_mem
            gate1_run._gpu_state = original_gpu
            gate1_run._backtest_competitors = original_comp
        self.assertEqual(snapshot["free_memory_gb"], 3.2)
        self.assertEqual(snapshot["free_memory_readings_gb"], [7.0, 4.5, 3.2])
        self.assertEqual(snapshot["free_memory_minimum_gb"], 3.2)
        self.assertEqual(snapshot["memory_status"], "insufficient")
        self.assertFalse(snapshot["memory_ok"])

    def test_minimum_not_single_sample_decides_gate(self) -> None:
        from scripts.research import gate1_run
        original_mem = gate1_run._sample_free_memory
        original_gpu = gate1_run._gpu_state
        original_comp = gate1_run._backtest_competitors
        # 单次采样看 5.0 会通过，最小值 3.61 必须否决
        gate1_run._sample_free_memory = lambda **_: {
            **_memory(3.61), "readings_gb": [5.0, 4.05, 3.61], "minimum_gb": 3.61}
        gate1_run._gpu_state = lambda: _gpu_known(idle=True)
        gate1_run._backtest_competitors = lambda **_: []
        try:
            snapshot = gate1_run._resource_snapshot()
        finally:
            gate1_run._sample_free_memory = original_mem
            gate1_run._gpu_state = original_gpu
            gate1_run._backtest_competitors = original_comp
        self.assertFalse(snapshot["memory_ok"])
        self.assertFalse(snapshot["satisfied"])


class CompareGateIntegrationTest(unittest.TestCase):
    """run 层：band 结果缺失/未完整覆盖一律整体 FAIL，不得放行。"""

    @staticmethod
    def _arm(out_dir: Path, name: str, *, nav_rows: list[dict], ledger_rows: list[dict],
             order_rows: list[dict], trades: list[dict]) -> Path:
        arm = out_dir / name
        arm.mkdir(parents=True, exist_ok=True)
        (arm / "nav.jsonl").write_text(
            "\n".join(json.dumps(row) for row in nav_rows) + "\n", encoding="utf-8")
        (arm / "ledger.jsonl").write_text(
            "\n".join(json.dumps(row) for row in ledger_rows) + "\n", encoding="utf-8")
        (arm / "orders.jsonl").write_text(
            "\n".join(json.dumps(row) for row in order_rows) + "\n", encoding="utf-8")
        (arm / "trades_raw.jsonl").write_text(
            "\n".join(json.dumps(row) for row in trades) + "\n", encoding="utf-8")
        import pandas as pd
        pd.DataFrame(trades or [{}]).to_parquet(arm / "trades.parquet", index=False)
        return arm

    def _fixture_dirs(self) -> tuple[Path, Path, Path]:
        directory = Path(tempfile.mkdtemp(prefix="gate1_cmp_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        nav = [{"date": "2025-04-02", "nav": 1.0, "cash": 1.0, "positions": {}}]
        ledger = [{"phase": "snapshot", "sequence_no": 1, "trading_date": "2025-04-02",
                   "post_state": {"positions": {}, "locked": {},
                                  "unlisted_entitlements": {}}}]
        orders: list[dict] = []
        trades: list[dict] = []
        self._arm(directory, "A_baseline_v2", nav_rows=nav, ledger_rows=ledger,
                  order_rows=orders, trades=trades)
        self._arm(directory, "B_degenerate_tranches1", nav_rows=nav, ledger_rows=ledger,
                  order_rows=orders, trades=trades)
        return directory, directory / "A_baseline_v2", directory / "B_degenerate_tranches1"

    def test_band_none_is_fail(self) -> None:
        from scripts.research import gate1_run
        directory, _, _ = self._fixture_dirs()
        payload = gate1_run._compare(directory, arm_a="A_baseline_v2",
                                      arm_b="B_degenerate_tranches1",
                                      ranking=None, days=("2025-04-02",))
        self.assertIsNone(payload["band_equivalence"])
        self.assertEqual(payload["band_error"], "ranking_unavailable")
        self.assertFalse(payload["ok"])

    def test_empty_days_is_fail(self) -> None:
        from scripts.research import gate1_run
        directory, _, _ = self._fixture_dirs()
        payload = gate1_run._compare(directory, arm_a="A_baseline_v2",
                                      arm_b="B_degenerate_tranches1",
                                      ranking=lambda day: ("AAA",), days=())
        self.assertIsNone(payload["band_equivalence"])
        self.assertEqual(payload["band_error"], "empty_required_days")
        self.assertFalse(payload["ok"])

    def test_incomplete_band_is_fail(self) -> None:
        from scripts.research import gate1_run
        directory, _, _ = self._fixture_dirs()
        # ledger 只有 2025-04-02 的占用事实，却要求覆盖两天
        payload = gate1_run._compare(directory, arm_a="A_baseline_v2",
                                      arm_b="B_degenerate_tranches1",
                                      ranking=lambda day: ("AAA",),
                                      days=("2025-04-02", "2025-04-03"))
        self.assertEqual(payload["band_equivalence"]["status"], "incomplete")
        self.assertEqual(payload["band_expected_days"], 2)
        self.assertFalse(payload["ok"])

    def test_complete_band_is_pass(self) -> None:
        from scripts.research import gate1_run
        directory, _, _ = self._fixture_dirs()
        payload = gate1_run._compare(directory, arm_a="A_baseline_v2",
                                      arm_b="B_degenerate_tranches1",
                                      ranking=lambda day: ("AAA",),
                                      days=("2025-04-02",))
        self.assertEqual(payload["band_equivalence"]["status"], "pass")
        self.assertEqual(payload["band_equivalence"]["n_days_checked"], 1)
        self.assertTrue(payload["ok"])


class ArmWiringTest(unittest.TestCase):
    """B 臂必须真的注入退化工厂，否则两臂同跑基线会「自证相同」。"""

    def test_batched_factory_builds_batched_strategy(self) -> None:
        from scripts.research import gate1_run
        delegate = gate1_run._DelegateObserver()
        factory = gate1_run._batched_factory(delegate)
        self.assertTrue(callable(factory))
        policy = factory.policy.as_dict()
        self.assertEqual(policy["tranches"], 1)
        self.assertEqual(policy["exit_tranches"], 1)
        self.assertEqual(policy["entry_band"], gate1_run.PRIMARY_ENTRY_BAND)
        self.assertEqual(policy["exit_rank"], gate1_run.PRIMARY_EXIT_RANK)

    def test_arm_specs_declare_b_factory(self) -> None:
        """回归：构造两臂时 B 必须带 factory（曾经漏传导致空转 PASS）。"""
        import inspect
        source = inspect.getsource(
            __import__("scripts.research.gate1_run", fromlist=["main"]).main)
        self.assertIn('ArmSpec(name="B_degenerate_tranches1", factory=_batched_factory)',
                      source)
        self.assertIn('ArmSpec(name="A_baseline_v2")', source)

    def test_identity_flags_require_batched_b(self) -> None:
        good_a = {"strategy_factory": None}
        good_b = {"strategy_factory": "batched_degenerate", "policy": {"tranches": 1},
                  "policy_counters": {"strategy_counters": {}}}
        bad_b = {"strategy_factory": None, "policy": None, "policy_counters": None}
        # 直接复算 run 层同一判据
        def flags(a, b):
            return {
                "A_factory_is_none": a["strategy_factory"] is None,
                "B_factory_is_batched": b["strategy_factory"] == "batched_degenerate",
                "B_policy_present": b["policy"] is not None,
                "B_counters_present": b["policy_counters"] is not None,
            }
        self.assertTrue(all(flags(good_a, good_b).values()))
        # 复现本次空转事故：两臂都没工厂 → 身份校验必须失败
        self.assertFalse(all(flags(good_a, bad_b).values()))


class FactoryPolicyAccessTest(unittest.TestCase):
    """``arm.factory`` 是构造器，``.policy`` 只在它返回的对象上（曾直接取构造器属性报错）。"""

    def test_constructor_has_no_policy_but_returned_factory_has_it(self) -> None:
        from scripts.research import gate1_run
        delegate = gate1_run._DelegateObserver()
        constructor = gate1_run._batched_factory
        self.assertFalse(hasattr(constructor, "policy"))
        built = constructor(delegate)
        self.assertTrue(hasattr(built, "policy"))
        self.assertEqual(built.policy.tranches, 1)


if __name__ == "__main__":
    unittest.main()
