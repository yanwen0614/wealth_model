"""执行状态门禁汇总单测：门禁口径不因 §5 判据通过而解除。

只测纯函数 ``_execution_gate``，不读 Z 盘、不跑回测。
"""

from __future__ import annotations

import unittest

from scripts.research.walkforward_eval import _execution_gate


def _payload(*, acceptance=("hypothesis_only", "assumed_closed_world"),
             assumed=10, observed=90, blocking=True, include_gate=True) -> dict:
    payload: dict = {"price_basis": "raw"}
    if acceptance is not None:
        payload["formal_acceptance"], payload["state_coverage"] = acceptance
        payload["st_verification"] = "unverifiable"
    if include_gate:
        payload["execution"] = {
            "st_policy": "roster",
            "states_gate": {
                "assumed_non_st_code_days": assumed,
                "observed_non_st_code_days": observed,
                "blocking": blocking,
            },
        }
    return payload


class ExecutionGateTest(unittest.TestCase):
    def test_roster_gate_never_passes_formal_acceptance(self) -> None:
        gate = _execution_gate({"F1": _payload()})
        self.assertFalse(gate["formal_execution_gate_passed"])
        self.assertEqual(gate["st_verification"], "unverifiable")
        self.assertEqual(gate["formal_acceptance"], "hypothesis_only")
        self.assertEqual(gate["per_fold"]["F1"]["state_coverage"], "assumed_closed_world")
        self.assertEqual(gate["per_fold"]["F1"]["assumed_non_st_code_days"], 10)

    def test_legacy_payload_without_gate_fields_is_unknown(self) -> None:
        """c64b50c 之前的 backtest.json 无门禁字段，不能追认为正式验收。"""
        gate = _execution_gate({"F1": _payload(acceptance=None, include_gate=False)})
        self.assertFalse(gate["formal_execution_gate_passed"])
        self.assertEqual(gate["formal_acceptance"], "unknown")
        self.assertEqual(gate["unverifiable_folds"], ["F1"])
        self.assertIsNone(gate["per_fold"]["F1"]["state_coverage"])

    def test_mixed_folds_prefer_hypothesis_only(self) -> None:
        gate = _execution_gate({"F1": _payload(), "F2": _payload(acceptance=None)})
        self.assertEqual(gate["formal_acceptance"], "hypothesis_only")
        self.assertEqual(gate["unverifiable_folds"], ["F1", "F2"])

    def test_note_states_hypothesis_scope(self) -> None:
        gate = _execution_gate({"F1": _payload()})
        self.assertIn("闭世界假设", gate["note"])
        self.assertIn("假设性机制回测", gate["note"])


if __name__ == "__main__":
    unittest.main()
