"""分批入场 / 分批退出订单策略（预注册 §8，2026-11-01 冻结）。

与 ``target_strategy`` / ``order_strategy`` / ``staged_order_strategy`` 并列，不改它们的语义：

- ``target_strategy``：一次买入带 + 滞后带全卖，``_MAX_HOLDINGS=10`` 硬 cap；
- ``staged_order_strategy``：五槽预算 + 冻结信号 Parquet（W1/W2 单窗链路，源码被 prefix
  pin 覆盖，不可改）；
- 本模块：十槽预算 + 按 ``preds.npz`` 排名分 N 批建仓、可选排名连续性约束、可选分批退出。

预算口径：每只标的的目标市值 = ``决策日 NAV / max_holdings``；第 i 批投
``目标市值 × w_i``（``w`` 由 :func:`tranche_weights` 给出，和为 1）。同日多笔合计超过
``可用现金 × (1 - cash_reserve)`` 时按比例整体缩放——**不预估当日卖出回款**，保守口径。
买入用 ``cash_amount``，股数由 core 按成交价 + 费用折算整手向下。

持仓上限：``占用集 = 正持仓 ∪ T+1 锁定 ∪ 未平仓 episode``，占用数达到 ``max_holdings``
即不再开新 episode。策略侧只有 episode 记账（批次进度/退出阶段），不持有任何影子账户；
现金与持仓全部经 ``AccountView`` 读取（同 target 策略纪律）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from backtest_core.contracts import OrderIntent, Side
from backtest_core.contracts.protocols import AccountView, MarketView
from backtest_core.contracts.validation import ensure_calendar_date, ensure_tz_aware

from backtest.cnn_adapter.common import signal_time_for

__all__ = [
    "BatchedOrderStrategy",
    "BatchedPolicy",
    "MAX_HOLDINGS",
    "holdings_violations",
    "peak_holdings",
    "tranche_weights",
]

# 硬约束：任意交易日持仓 ≤ 10（与 target_strategy._MAX_HOLDINGS 同值）。
MAX_HOLDINGS = 10

WeightMode = Literal["equal", "front", "back"]

_WEIGHT_TABLE: Mapping[tuple[int, WeightMode], tuple[float, ...]] = {
    (1, "equal"): (1.0,),
    (2, "equal"): (0.5, 0.5),
    (3, "equal"): (1 / 3, 1 / 3, 1 / 3),
    (1, "front"): (1.0,),
    (2, "front"): (0.6, 0.4),
    (3, "front"): (0.5, 0.3, 0.2),
    (1, "back"): (1.0,),
    (2, "back"): (0.4, 0.6),
    (3, "back"): (0.2, 0.3, 0.5),
}


def tranche_weights(count: int, mode: WeightMode) -> tuple[float, ...]:
    """批次权重表（预注册 §8.2 冻结值）；未知组合显式拒绝，不做隐式插值。"""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive int, got {count!r}")
    if mode not in ("equal", "front", "back"):
        raise ValueError(f"unknown weight mode {mode!r}")
    try:
        return _WEIGHT_TABLE[(count, mode)]
    except KeyError as exc:
        raise ValueError(f"unsupported tranche count {count} for mode {mode!r}") from exc


@dataclass(frozen=True)
class BatchedPolicy:
    """分批策略参数（预注册 §8.2 的单个网格点）。"""

    name: str
    tranches: int = 3
    interval: int = 3
    weight_mode: WeightMode = "equal"
    entry_band: int = 10
    exit_rank: int = 20
    continuity: bool = False
    exit_tranches: int = 1
    exit_interval: int = 3
    max_holdings: int = MAX_HOLDINGS
    cash_reserve: float = 0.005
    lot_size: int = 100

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("policy name must be non-empty")
        for label, value in (("tranches", self.tranches), ("interval", self.interval),
                             ("entry_band", self.entry_band), ("exit_rank", self.exit_rank),
                             ("exit_tranches", self.exit_tranches),
                             ("exit_interval", self.exit_interval),
                             ("max_holdings", self.max_holdings), ("lot_size", self.lot_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{label} must be a positive int, got {value!r}")
        if self.entry_band > self.max_holdings:
            raise ValueError("entry_band must not exceed max_holdings (候选集不得虚高于槽位)")
        if self.exit_rank < self.entry_band:
            raise ValueError("exit_rank must be >= entry_band (滞后带不允许为负)")
        if self.exit_tranches > 2:
            raise ValueError("exit_tranches supports 1 or 2 in the frozen grid")
        if not 0.0 <= float(self.cash_reserve) < 1.0:
            raise ValueError(f"cash_reserve must be in [0, 1), got {self.cash_reserve!r}")
        tranche_weights(self.tranches, self.weight_mode)

    @property
    def weights(self) -> tuple[float, ...]:
        return tranche_weights(self.tranches, self.weight_mode)

    def as_dict(self) -> dict:
        return {
            "name": self.name, "tranches": self.tranches, "interval": self.interval,
            "weight_mode": self.weight_mode, "weights": list(self.weights),
            "entry_band": self.entry_band, "exit_rank": self.exit_rank,
            "continuity": self.continuity, "exit_tranches": self.exit_tranches,
            "exit_interval": self.exit_interval, "max_holdings": self.max_holdings,
            "cash_reserve": self.cash_reserve, "lot_size": self.lot_size,
        }


@dataclass
class _EpisodeState:
    """单只标的的建仓/退出进度；只有批次状态，不含现金或股数。"""

    code: str
    start_index: int
    next_tranche: int = 1
    last_issue_index: int = 0
    exiting: bool = False
    exit_start_index: int | None = None
    first_exit_done: bool = False


class BatchedOrderStrategy:
    """按排名分批建仓 / 分批退出的 ``OrderStrategy`` 实现（预注册 §8.3）。

    适配器只需提供 ``available_dates`` 与 ``predictions_for_date(date)``
    （``CnnPredictionAdapter`` 满足；测试可用轻量替身）。
    """

    def __init__(self, prediction_adapter, policy: BatchedPolicy) -> None:
        if not isinstance(policy, BatchedPolicy):
            raise TypeError(f"policy must be a BatchedPolicy, got {policy!r}")
        if not hasattr(prediction_adapter, "available_dates") or not hasattr(
                prediction_adapter, "predictions_for_date"):
            raise ValueError("prediction_adapter must expose available_dates / predictions_for_date")
        self._adapter = prediction_adapter
        self._policy = policy
        self._signals: tuple[date, ...] = tuple(sorted(prediction_adapter.available_dates))
        self._index = {day: position for position, day in enumerate(self._signals)}
        self._rank_cache: dict[date, dict[str, int]] = {}
        self._episodes: dict[str, _EpisodeState] = {}
        self._buy_order_count = 0
        self._sell_order_count = 0
        self._cancelled_tranche_count = 0
        self._abandoned: set[str] = set()

    @property
    def policy(self) -> BatchedPolicy:
        return self._policy

    @property
    def counters(self) -> dict[str, int]:
        return {
            "buy_order_count": self._buy_order_count,
            "sell_order_count": self._sell_order_count,
            "cancelled_tranche_count": self._cancelled_tranche_count,
            "abandoned_code_count": len(self._abandoned),
            "open_episode_count": len(self._episodes),
        }

    @staticmethod
    def signal_time_for(trading_date: date) -> datetime:
        return signal_time_for(trading_date)

    def _ranks(self, day: date) -> dict[str, int]:
        cached = self._rank_cache.get(day)
        if cached is not None:
            return cached
        ranked = sorted(self._adapter.predictions_for_date(day),
                        key=lambda pred: (-pred.value, pred.instrument_id))
        ranks = {pred.instrument_id: position for position, pred in enumerate(ranked, 1)}
        self._rank_cache[day] = ranks
        return ranks

    def orders_for(self, *, trading_date: date, signal_time: datetime,
                   account: AccountView, market: MarketView) -> tuple[OrderIntent, ...]:
        del market  # 不预判价格：成交由 core 裁决（与 target 策略同纪律）
        ensure_calendar_date(trading_date, "trading_date")
        ensure_tz_aware(signal_time, "signal_time")
        if signal_time.date() != trading_date:
            raise ValueError(f"signal_time {signal_time!r} 与 trading_date {trading_date!r} 不一致")
        index = self._index.get(trading_date)
        if index is None:
            return ()
        ranks = self._ranks(trading_date)
        self._prune_closed(account, index)

        sells: list[OrderIntent] = []
        pending_builds: list[tuple[str, int]] = []
        for episode in list(self._episodes.values()):
            rank = ranks.get(episode.code)
            if not episode.exiting and rank is not None and rank > self._policy.exit_rank:
                episode.exiting = True
                episode.exit_start_index = index
                # 退出启动即取消未发出的建仓批次（§8.3 第 6 条）
                self._cancelled_tranche_count += self._policy.tranches - episode.next_tranche
                episode.next_tranche = self._policy.tranches
            if episode.exiting:
                order = self._exit_order(episode, index, account)
                if order is not None:
                    sells.append(order)
                continue
            if (episode.next_tranche < self._policy.tranches
                    and index == episode.start_index + episode.next_tranche * self._policy.interval):
                if (self._policy.continuity
                        and not self._continuity_ok(episode, index)):
                    self._cancelled_tranche_count += self._policy.tranches - episode.next_tranche
                    episode.next_tranche = self._policy.tranches
                    continue
                pending_builds.append((episode.code, episode.next_tranche))
                episode.last_issue_index = index
                episode.next_tranche += 1

        new_codes = self._new_episode_codes(index, ranks, account)
        for code in new_codes:
            pending_builds.append((code, 0))

        buys = self._buy_orders(pending_builds, account)
        self._sell_order_count += len(sells)
        self._buy_order_count += len(buys)
        return (*sells, *buys)

    # -- 生命周期 -------------------------------------------------------

    def _prune_closed(self, account: AccountView, index: int) -> None:
        """收尾无持仓 episode。

        - 退出已完成（已清仓）→ 直接结束；
        - 计划内全部批次都已发出、次日起仍无持仓（core 拒绝：零手/涨停/现金不足）
          → 结束并记 ``abandoned``，直到该 code 跌出买入带才允许重新开 episode。
          已发出但未成交的中间批次不重试，剩余批次照常发出（§8.3 第 4 条）。
        """
        for code in list(self._episodes):
            episode = self._episodes[code]
            position = account.positions.get(code)
            shares = int(position.shares) if position is not None else 0
            if shares > 0:
                continue
            if episode.exiting:
                del self._episodes[code]
                continue
            if (episode.next_tranche >= self._policy.tranches
                    and index > episode.last_issue_index):
                self._abandoned.add(code)
                del self._episodes[code]

    def _continuity_ok(self, episode: _EpisodeState, index: int) -> bool:
        for position in range(episode.start_index, index + 1):
            rank = self._ranks(self._signals[position]).get(episode.code)
            if rank is None or rank > self._policy.entry_band:
                return False
        return True

    def _occupied(self, account: AccountView) -> set[str]:
        occupied = {code for code, position in account.positions.items() if position.shares > 0}
        occupied.update(code for code, shares in account.locked.items() if shares > 0)
        occupied.update(self._episodes)
        return occupied

    def _new_episode_codes(self, index: int, ranks: Mapping[str, int],
                           account: AccountView) -> list[str]:
        # 被拒后重开条件：先跌出买入带，才允许重新建仓（避免同一拒单反复重试）
        for code in list(self._abandoned):
            rank = ranks.get(code)
            if rank is None or rank > self._policy.entry_band:
                self._abandoned.discard(code)
        occupied = self._occupied(account)
        occupied.update(self._abandoned)
        opened: list[str] = []
        for code, rank in sorted(ranks.items(), key=lambda item: item[1]):
            if rank > self._policy.entry_band:
                break
            if len(occupied) >= self._policy.max_holdings:
                break
            if code in occupied:
                continue
            self._episodes[code] = _EpisodeState(code, index, last_issue_index=index)
            occupied.add(code)
            opened.append(code)
        return opened

    # -- 下单 -----------------------------------------------------------

    def _unit_budget(self, account: AccountView) -> float:
        nav = float(account.nav)
        if not math.isfinite(nav) or nav <= 0.0:
            return 0.0
        return nav / self._policy.max_holdings

    def _buy_orders(self, pending: Sequence[tuple[str, int]],
                    account: AccountView) -> list[OrderIntent]:
        if not pending:
            return []
        unit = self._unit_budget(account)
        if unit <= 0.0:
            return []
        weights = self._policy.weights
        amounts = [unit * weights[tranche] for _, tranche in pending]
        total = sum(amounts)
        usable = float(account.available_cash) * (1.0 - self._policy.cash_reserve)
        if usable <= 0.0 or not math.isfinite(usable):
            return []
        scale = 1.0 if total <= usable else usable / total
        orders: list[OrderIntent] = []
        for (code, _tranche), amount in zip(pending, amounts, strict=True):
            budget = amount * scale
            if budget <= 0.0:
                continue
            orders.append(OrderIntent(instrument_id=code, side=Side.BUY, cash_amount=budget))
        return orders

    def _exit_order(self, episode: _EpisodeState, index: int,
                    account: AccountView) -> OrderIntent | None:
        position = account.positions.get(episode.code)
        if position is None:
            return None
        held = int(position.shares)
        if held <= 0:
            return None
        if self._policy.exit_tranches <= 1:
            return OrderIntent(instrument_id=episode.code, side=Side.SELL, shares=held)
        if episode.exit_start_index is None:
            episode.exit_start_index = index
        if episode.first_exit_done:
            if index - episode.exit_start_index < self._policy.exit_interval:
                return None
            return OrderIntent(instrument_id=episode.code, side=Side.SELL, shares=held)
        half = (held // 2) // self._policy.lot_size * self._policy.lot_size
        episode.first_exit_done = True
        if half <= 0 or half >= held:
            return OrderIntent(instrument_id=episode.code, side=Side.SELL, shares=held)
        return OrderIntent(instrument_id=episode.code, side=Side.SELL, shares=half)


def peak_holdings(snapshots: Sequence) -> int:
    """逐日复核实际持仓峰值（预注册 §5.1 第 3 条 / §8.3 第 8 条）。"""
    peak = 0
    for snapshot in snapshots:
        held = sum(1 for position in snapshot.positions.values()
                   if int(getattr(position, "shares", 0)) > 0)
        peak = max(peak, held)
    return peak


def holdings_violations(snapshots: Sequence, limit: int = MAX_HOLDINGS) -> list[str]:
    """返回实际持仓超过上限的交易日 ISO 字符串（空列表表示未违反硬约束）。"""
    violations: list[str] = []
    for snapshot in snapshots:
        held = sum(1 for position in snapshot.positions.values()
                   if int(getattr(position, "shares", 0)) > 0)
        if held > limit:
            day = snapshot.date
            violations.append(day if isinstance(day, str) else day.isoformat())
    return violations

