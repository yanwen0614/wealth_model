"""core 账户占用视图：持仓 ∪ 冻结 ∪ 未上市送转权益。

为什么需要：``AccountView.positions`` 只暴露已登记持仓，除权日新增的送转权益在
上市前存放于 core ``AccountState.unlisted_entitlements``，策略经 AccountView 看不到。
若不把这类权益计入名额，上市当日会与当日新买入叠加，突破持仓硬上限（F8 实测 11）。
本类以 core 回调的权威 ``post_state`` 为唯一来源，只读、不复制账户。

每个 ``ExecutionUpdate`` 都覆盖一次占用集（不只 SNAPSHOT）：引擎在开盘先发日初快照、
再逐单发 FILL/TERMINAL，策略回调发生在这些之后；取最后一条更新即可反映「开盘成交后、
收盘计提前」的真实占用，不会把当日已卖出的旧仓继续占位。
"""
from __future__ import annotations

from backtest_core.contracts.execution_feedback import ExecutionUpdate

__all__ = ["ExecutionOccupancy"]


class ExecutionOccupancy:
    """``ExecutionObserver`` 实现：持续记录当前被占用的标的代码集合。"""

    def __init__(self) -> None:
        self._codes: frozenset[str] = frozenset()

    @property
    def occupied_codes(self) -> frozenset[str]:
        return self._codes

    def on_update(self, update: ExecutionUpdate) -> None:
        state = update.post_state
        codes = {code for code, quantity in state.positions.items() if quantity > 0}
        codes.update(code for code, quantity in state.locked.items() if quantity > 0)
        codes.update(item.instrument_id for item in state.unlisted_entitlements.values()
                     if item.shares > 0)
        self._codes = frozenset(codes)
