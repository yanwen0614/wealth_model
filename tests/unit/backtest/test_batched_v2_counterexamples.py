"""分批 v2 的 C1–C5 反例契约占位（本阶段只锁定语义，不实现逻辑）。

编号与设计 note「E. 验收门 → 第 7 条 · 五条契约测试」最终版一致（旧版曾是 C1–C4，
已作废）。这五条各对应一次已确认的设计错误，**实现后必须逐条通过**；在移除 ``skip``
之前**不得**写成「已验证」。

- C1 类型契约：策略回调内 ``account.positions[code].shares`` 可用；观察者回调内
  ``post_state.positions[code]`` 是数值，写成 ``.shares`` 必须在测试中触发
  ``AttributeError``（证明该路径确实被覆盖），实现侧用 ``int(...)``。
- C2 单批卖股数：``held=1500, locked=500``、``rank>exit_rank``、``exit_tranches=1``
  时请求必须是 **1500**（整单被 core 拒 ``LOCKED_POSITION``），不是 1000；同场景下
  基线 A 臂的成交/NAV 逐位一致。
- C3 剩余目标扣减：``held=1500``、``target_total=700``、已成交 300、当日 ``held=1200``
  时下一次 A 腿请求必须是 **400**（不是 700），多次重试后 ``filled_a`` 不超过
  ``target_total``；``target_total==0`` 时当日直接进 B 腿且不存在
  ``leg_a_completed_index``。
- C4 证据对账：构造同码同方向同开盘多张订单，层 1 按 ``order_id`` 一对一对账通过、
  层 2 以完整字段多重集相等通过（不允许用 ``(side, code, execution_time)`` 唯一化）；
  再构造「故意丢失一条 TERMINAL」层 1 必须 FAIL；``pending`` 中无 ``OrderResult`` 的
  订单允许 0 条 TERMINAL 且不 FAIL。
- C5 层 2 证据来源：确认旁路采集的是 ``result.trades`` 的原始 ``TradeEvent`` 全记录
  （含 ``SKIPPED``/``LOCKED``/``REJECTED``），并验证「仅用 FILL + OrderResult」在该
  场景下**无法**通过层 2（即先证明数据源不足会失败，再接上 ``result.trades`` 通过）。
  比对按 ``status`` 分层投影多重集。

当前已具备的基础设施（不等于契约通过）：``execution_ledger`` 已实现层 1/层 2 的对账
函数与真实 core 小夹具（``test_execution_ledger`` / ``test_execution_evidence_core``），
但上列五条各自要求的**策略侧**行为（C1/C2/C3）与**反事实数据源证明**（C5）尚未实现，
因此全部保持 ``skip``。
"""

from __future__ import annotations

import unittest

from backtest_core.contracts import AccountState

from backtest.cnn_adapter.batched_v2 import (
    BatchedEpisodeBook,
    EpisodeState,
    HoldState,
    ZeroRequestKind,
    classify_zero_request,
)

C1_SKIP = "待真实 core 引擎验证：C1 类型契约（positions[code].shares vs 数值）"
C2_SKIP = "待真实 core 引擎验证：C2 单批卖股数（held=1500, locked=500 → 请求 1500）"
C3_SKIP = "待真实 core 引擎验证：C3 剩余目标扣减（target_total=700 → 请求 400）"
C4_SKIP = "待真实 core 引擎验证：C4 证据对账（多单同码 + 丢 TERMINAL + pending）"
C5_SKIP = "待真实 core 引擎验证：C5 层 2 证据来源（仅 FILL+OrderResult 必须不足）"

FLAT_STATE = AccountState(cash=1_000.0, available_cash=1_000.0, positions={}, locked={},
                          cost={}, last_marks={})


@unittest.skip(C1_SKIP)
class TestC1AccountViewSharesType(unittest.TestCase):
    """C1：两条回调路径的持仓形状不同，类型假设错误必须当场暴露。"""

    def test_observer_state_position_is_numeric_not_position_view(self):
        state = AccountState(cash=1_000.0, available_cash=1_000.0, positions={"AAA": 100.0},
                             locked={}, cost={"AAA": 10.0}, last_marks={"AAA": 10.0})
        # 观察者路径：post_state.positions[code] 是 float，`.shares` 必须 AttributeError
        with self.assertRaises(AttributeError):
            state.positions["AAA"].shares  # type: ignore[attr-defined]
        # 策略路径（AccountView）：position 对象有 shares 属性
        view_position = HoldState(code="AAA", known=True, holds=True, shares=100,
                                  locked_shares=0, sellable_shares=100)
        self.assertEqual(view_position.shares, 100)
        self.fail("C1 未实现：需要真实 core 的 AccountView/AccountState 双路径夹具")


@unittest.skip(C2_SKIP)
class TestC2ExitTrancheRequestedShares(unittest.TestCase):
    """C2：单批卖出的请求股数是**全部持仓**，不是可卖量（整单由 core 拒绝）。"""

    def test_single_exit_tranche_requests_all_held_shares(self):
        episode = EpisodeState(code="AAA", episode_id="ep")
        book = BatchedEpisodeBook()
        book.open_episode("AAA", initial_hold=HoldState(
            code="AAA", known=True, holds=True, shares=1_500, locked_shares=500,
            sellable_shares=1_000))
        self.assertTrue(book.hold_state("AAA").holds)
        self.assertEqual(episode.tranches_filled, 0)
        self.fail("C2 未实现：orders_for 与退出分批方法尚不存在")


@unittest.skip(C3_SKIP)
class TestC3RemainingTargetDeduction(unittest.TestCase):
    """C3：A 腿剩余目标 = ``target_total - filled_a``，不重复请求全额。"""

    def test_next_request_subtracts_already_filled_shares(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=700)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 300, order_id="o1")
        # 剩余应为 700 - 300 = 400（当日 held=1200）
        self.assertEqual(episode.target_shares - episode.filled_shares, 400)
        self.assertIs(classify_zero_request(episode, HoldState(
            code="AAA", known=True, holds=True, shares=1_200, locked_shares=0,
            sellable_shares=1_200)).kind, ZeroRequestKind.WAIT)
        self.fail("C3 未实现：A/B 双腿与 leg_a_completed_index 记账不在骨架范围")


@unittest.skip(C4_SKIP)
class TestC4EvidenceReconciliation(unittest.TestCase):
    """C4：层 1 一对一对账 + 层 2 多重集，且必须能发现「丢 TERMINAL」与允许 pending。"""

    def test_same_code_same_side_multiple_orders_and_missing_terminal(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        book.note_issue("AAA", "o1", 0)
        book.note_issue("AAA", "o2", 1)
        book.on_terminal("o1", "filled")
        self.assertIsNotNone(book.episode("AAA"))
        self.assertFalse(FLAT_STATE.positions)
        self.fail("C4 未实现：多单同码夹具 + pending_orders 声明尚未接入分批链路")


@unittest.skip(C5_SKIP)
class TestC5Layer2EvidenceSource(unittest.TestCase):
    """C5：必须证明「仅 FILL + OrderResult」的数据不足以通过层 2。"""

    def test_fill_only_evidence_cannot_reproduce_layer2(self):
        skipped_reason = "zero_lot"
        self.assertEqual(skipped_reason, "zero_lot")
        self.fail("C5 未实现：需构造非成交事件仅存在于 result.trades 的反事实场景")


if __name__ == "__main__":
    unittest.main()
