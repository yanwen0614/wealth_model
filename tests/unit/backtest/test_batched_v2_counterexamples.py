"""分批 v2 的 C1–C4 反例契约占位（本阶段只锁定语义，不实现逻辑）。

为什么先写占位：这四条是设计 note「风险与已知陷阱」里已实测过的失效路径，
后续实现分批逻辑时极易在不知情的情况下重新引入。用 ``skip`` 把断言形状固定下来，
保证下一阶段必须逐条证实「修复后的行为」，而不是靠记忆。

四条反例（全部需要真实 core 引擎 + 可控行情，本阶段禁跑回测）：

- C1 首个半仓卖单被 T+1 锁定整单拒绝 → 状态不得记「已退出一半」；
- C2 预定信号索引缺日 → 批次不得永久丢失（到达或越过即发）；
- C3 ``abandoned`` 继续占用名额 → 全被拒后策略停止买入；
- C4 容量截断的部分成交 → 不得把「未成交满」当异常，也不得推进批次完成。

每个占位只写「期望的不变量」与必要的辅助构造，实际断言在下一阶段补全。
注意：``@unittest.skip`` 会让整个方法体不执行——下面的断言是**移除 skip 后立即生效**
的形状约定，当前只用来固定语义，不计入通过数。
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

C1_SKIP = "待真实 core 引擎验证：首个半仓卖单被 T+1 锁定整单拒绝"
C2_SKIP = "待真实 core 引擎验证：缺日导致批次永久丢失"
C3_SKIP = "待真实 core 引擎验证：abandoned 继续占用名额"
C4_SKIP = "待真实 core 引擎验证：容量截断的部分成交"

FLAT_STATE = AccountState(cash=1_000.0, available_cash=1_000.0, positions={}, locked={},
                          cost={}, last_marks={})


@unittest.skip(C1_SKIP)
class TestC1FirstHalfExitLockedByT1(unittest.TestCase):
    """C1：卖单被 T+1 锁定整单拒绝时，不得把发单当成「已退出一半」。

    期望（实现后）：
    1. 发半仓卖单不推进 ``exit_tranches_done``；
    2. ``on_terminal(..., "locked")`` 只累加未成交计数；
    3. 次日仍按半仓（而非全仓）重试，重试成交后才 ``exit_tranches_done == 1``；
    4. 若采用「允许最多 1 次重试」保底，重试次数必须进证据。
    """

    def test_half_exit_rejected_does_not_mark_half_done(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA", initial_hold=HoldState(
            code="AAA", known=True, holds=True, shares=1_000,
            locked_shares=1_000, sellable_shares=0))
        self.fail("C1 未实现：退出分批方法尚不存在，需 core T+1 锁定卖出通路")


@unittest.skip(C2_SKIP)
class TestC2MissingSignalDayDoesNotDropTranche(unittest.TestCase):
    """C2：预定信号索引缺日（策略未被回调）时，批次必须在「到达或越过」时补发。

    D0 旧实现用 ``index == start + n*interval`` 等值判断，缺日即永久漏发，episode
    变成「半建仓且不退出」的僵尸。新实现必须改成 ``>=`` 并对越界补发计数。
    """

    def test_tranche_is_not_lost_when_intermediate_signal_day_missing(self):
        self.fail("C2 未实现：需要信号日历 + 批次调度器，本阶段无 orders_for")


@unittest.skip(C3_SKIP)
class TestC3AbandonedDoesNotOccupySlots(unittest.TestCase):
    """C3：``abandoned``（无持仓、无冻结、无权益）不得继续占用名额。

    现状实测：10 只全被拒后 ``occupied`` 长期维持 10，策略完全停止买入。
    """

    def test_abandoned_episode_is_not_counted_as_occupied(self):
        book = BatchedEpisodeBook()
        book.open_episode("AAA")
        book.note_issue("AAA", "o1", 0)
        book.on_terminal("o1", "rejected")
        book.on_snapshot(FLAT_STATE)
        self.assertTrue(book.abandon_if_unfilled("AAA"))
        self.fail("C3 未实现：占用集与 max_holdings 记账不在骨架范围")


@unittest.skip(C4_SKIP)
class TestC4CapacityPartialFillIsNotCompletion(unittest.TestCase):
    """C4：容量截断产生部分成交时，不得推进批次完成，也不得视为异常。

    core 对超容量买入发 ``FILLED``（shares 为实际量）+ ``SKIPPED(CAPACITY_EXCEEDED)``，
    订单裁决为 ``PARTIAL``。策略侧只看实际 ``filled_shares``，未达目标继续等下一批。
    """

    def test_partial_capacity_fill_keeps_episode_underfilled(self):
        episode = EpisodeState(code="AAA", episode_id="ep", target_shares=1_000)
        episode.note_issue("o1", 0)
        episode.on_fill("f1", 300, order_id="o1")
        episode.on_terminal("o1", "rejected")
        hold = HoldState(code="AAA", known=True, holds=True, shares=300,
                         locked_shares=0, sellable_shares=300)
        self.assertFalse(episode.is_target_met(hold))
        self.assertIs(classify_zero_request(episode, hold).kind, ZeroRequestKind.WAIT)
        self.fail("C4 未实现：需要真实容量截断行情验证 core 侧的顺序与计数")


if __name__ == "__main__":
    unittest.main()
