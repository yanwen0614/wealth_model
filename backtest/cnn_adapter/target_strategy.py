"""cnn 目标持仓策略（B04-target）：T 日截面买入带等权现金单 + 滞后带卖单。

对标旧引擎 ``run_backtest_target`` 同语义：T 日全截面按 exp_ret 降序排名
（并列按代码升序）；持有仓位 rank > target_size + sell_buffer 则卖出；
``exit_on_nonpositive`` 时持仓 exp_ret <= exit_threshold 也卖出（忽略 rank
buffer，缺预测不卖）；买入带 rank <= target_size 内 exp_ret < 门槛
（仅当 ``strong_buy_threshold > 0``，0.0 = 关闭）跳过；
``min_edge > 0`` 时买入带尾部（默认后 30%，``min_edge_tail_ratio`` 可调）内
exp_ret < ``min_edge`` 同样跳过（0.0 = 关闭；goal v6 同语义的 cnn 侧等价参数）；
买入按预算等权现金单，已持有目标不动。

预算口径（与旧引擎不同，勿混用）：
- 本策略：``可用现金 / 当日实际成交家数``，另有 ``_MAX_HOLDINGS = 10`` 独立
  持仓上限；``target_size`` 仅表示买入带名次带宽（默认 100），不是预算分母。
  因此被门槛跳过的槽位，其份额会分摊给当日实际成交的标的。
- 持仓名额包含 ``AccountView`` 看不见的占用：除权日新增的送转权益在上市前存放于
  core ``unlisted_entitlements``。这些占用由调用方通过 ``occupancy``（暴露
  ``occupied_codes``）补齐；未传时退化为仅按已登记持仓计数（旧行为）。
- 旧引擎 ``run_backtest_target``：``nav / target_size`` 每槽固定预算，无持仓
  上限概念；被跳过的槽位留作现金、不补位。
- 后果：``strong_buy_threshold``/``min_edge`` 开启时，两者的现金比**不可直接
  比较**（同等阈值下本策略现金比显著更低）。历史强买门槛结论出自旧引擎。
- ``strong_buy``/``min_edge`` 属策略层过滤，跳过数记在本策略 counters，
  不进入 core ``skipped_counts``（后者只含 core 裁决的 limit_up/locked 等原因）。

可配置股票池（可选，默认关闭）：``rank_universe_lookup`` 与 ``buy_eligible_lookup``
把「可排名集合」与「新买入可选集合」解耦（E 组实验，见
``docs/research/NEXT_EXPERIMENT_PLAN.md`` §6）。两者接受
``Mapping[date, frozenset[str]]`` 或 ``Callable[[date], frozenset[str]]``；
``None`` 时行为与未引入前完全一致。

- ``rank_universe_lookup``：当日可参与排名的代码集合。不在集合内的标的不产生
  排名（``rank_map`` 缺键 → 卖出判定视为「缺预测」而继续持有），因此它同时
  决定买入带构成与卖出阈值口径。
- ``buy_eligible_lookup``：当日允许**新买入**的代码集合。只过滤新买入候选，
  不影响排名、不影响对已有持仓的卖出判定。
- ``buy_budget_denominator``：过滤后每笔买入预算的分母口径。
  ``"actual"``（默认）= ``可用现金 / 实际候选家数``，被过滤的槽位份额分摊给
  实际成交者（引入前的既有行为）；``"pre_filter"`` = ``可用现金 / 通过持仓与
  门槛过滤但尚未应用新买入可选性的候选家数``，被排除者的份额留作现金
  （对应计划 §6.2「名单不足…持现金，不降低质量门槛补满」）；
  ``"fixed_nav"`` = 每笔目标预算固定为 ``nav / max_holdings``（即目标等权
  ``1/max_holdings`` 的 NAV），再按可用现金与空槽数封顶：
  ``min(nav/max_holdings, 可用现金/空槽数)``。与候选家数无关，不再把
  「全部可用现金均分给当日候选」——现金积累时不会单笔超配。

两档止损（可选，默认关闭）：``stop_half``（如 0.03）触发持仓浮亏
``price / cost - 1 <= -stop_half`` 时卖出一半可卖股数；
``stop_full``（如 0.06）触发全仓卖出。浮亏按 AccountView 持仓快照计算：
``cost`` 为引擎维护的每股均价（core account 口径），``price`` 为最新市价；
缺价（price 为 None）或 cost <= 0 时不触发；T+1 锁定股数（locked）不可卖，
只卖可卖部分。
止损卖单与 rank/exit 卖单按代码取并集（股数取最大者），卖出在前按代码序。

口径声明：
- 涨跌停/整手/锁定最终由 core 引擎裁决：rank/exit 卖单沿旧语义发全量
  持有股数（引擎裁决 locked），止损卖单按可卖股数发单（同样接受引擎裁决）。
- 与 engine 版 limit_up 跳过口径差：engine 版买入前按 open/prev_close 预判
  涨停跳过；本策略不预判，涨停锁定留给 core 引擎 locked 事件裁决——执行口径以 core 为准。
禁影子账户：持仓/现金/锁定只读 AccountView，不保存任何状态。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime

from backtest_core.contracts import OrderIntent, Side
from backtest_core.contracts.protocols import AccountView, MarketView
from backtest_core.contracts.validation import ensure_calendar_date, ensure_tz_aware

from backtest.cnn_adapter.common import signal_time_for
from backtest.cnn_adapter.predictions import CnnPredictionAdapter

__all__ = ["BoardCapTargetStrategy", "CnnTargetOrderCounters", "CnnTargetOrderStrategy"]

_MAX_HOLDINGS = 10


@dataclass(frozen=True)
class CnnTargetOrderCounters:
    """计数快照：键名稳定，供 B05 provenance 消费；均为实例生命周期累计值."""

    buy_order_count: int = 0
    sell_order_count: int = 0
    skipped_strong_buy_count: int = 0
    skipped_min_edge_count: int = 0
    skipped_universe_count: int = 0
    stop_half_order_count: int = 0
    stop_full_order_count: int = 0


def _ranked_predictions(adapter: CnnPredictionAdapter, trading_date: date) -> tuple:
    """全截面按 exp_ret 降序、并列按代码升序（与旧 CnnOrderStrategy 同序，保证确定性）."""
    return tuple(sorted(adapter.predictions_for_date(trading_date),
                        key=lambda pred: (-pred.value, pred.instrument_id)))


_BUY_BUDGET_DENOMINATORS = ("actual", "pre_filter", "fixed_nav")


def _resolve_lookup(value: object, trading_date: date, name: str) -> frozenset[str] | None:
    """解析当日股票池：``None`` 表示不限制；Mapping 按日取键；Callable 直接调用。

    缺失日期返回空集合（该日不可排名 / 不可买入），而不是回退到「不限制」——
    静默放宽股票池会让实验组与对照组混叠。
    """
    if value is None:
        return None
    if isinstance(value, Mapping):
        raw = value.get(trading_date)
    elif callable(value):
        raw = value(trading_date)
    else:
        raise TypeError(
            f"{name} must be None, a Mapping or a callable, got {type(value).__name__}")
    if raw is None:
        return frozenset()
    if isinstance(raw, (str, bytes)):
        raise TypeError(f"{name} 返回了字符串而非代码集合，拒绝按字符拆分")
    return frozenset(str(code) for code in raw)


class CnnTargetOrderStrategy:
    """滞后带目标持仓 → core 原子订单（B04-target；``OrderStrategy`` 协议实现）."""

    def __init__(self, prediction_adapter: CnnPredictionAdapter, *, target_size: int = 100,
                 sell_buffer: int = 500, exit_on_nonpositive: bool = False,
                 exit_threshold: float = 0.0, strong_buy_threshold: float = 0.0,
                 min_edge: float = 0.0, min_edge_tail_ratio: float = 0.3,
                 stop_half: float | None = None, stop_full: float | None = None,
                 occupancy=None,
                 rank_universe_lookup: Mapping[date, frozenset[str]] | Callable[[date], frozenset[str]] | None = None,
                 buy_eligible_lookup: Mapping[date, frozenset[str]] | Callable[[date], frozenset[str]] | None = None,
                 buy_budget_denominator: str = "actual") -> None:
        if not isinstance(prediction_adapter, CnnPredictionAdapter):
            raise ValueError(  # noqa: TRY004
                f"prediction_adapter must be a CnnPredictionAdapter, got {prediction_adapter!r}"
            )
        if isinstance(target_size, bool) or not isinstance(target_size, int) or target_size < 1:
            raise ValueError(f"target_size must be a positive int, got {target_size!r}")
        if isinstance(sell_buffer, bool) or not isinstance(sell_buffer, int) or sell_buffer < 0:
            raise ValueError(f"sell_buffer must be a non-negative int, got {sell_buffer!r}")
        if not isinstance(exit_on_nonpositive, bool):
            raise TypeError(f"exit_on_nonpositive must be a bool, got {exit_on_nonpositive!r}")
        exit_threshold = self._checked_threshold(exit_threshold, "exit_threshold")
        strong_buy_threshold = self._checked_threshold(strong_buy_threshold, "strong_buy_threshold")
        if strong_buy_threshold < 0.0:
            raise ValueError(f"strong_buy_threshold must be >= 0, got {strong_buy_threshold!r}")
        min_edge = self._checked_threshold(min_edge, "min_edge")
        if min_edge < 0.0:
            raise ValueError(f"min_edge must be >= 0, got {min_edge!r}")
        if (isinstance(min_edge_tail_ratio, bool)
                or not isinstance(min_edge_tail_ratio, (int, float))
                or not math.isfinite(float(min_edge_tail_ratio))
                or not 0.0 < float(min_edge_tail_ratio) <= 1.0):
            raise ValueError(
                f"min_edge_tail_ratio must be in (0, 1], got {min_edge_tail_ratio!r}")
        self._stop_half = self._checked_stop(stop_half, "stop_half")
        self._stop_full = self._checked_stop(stop_full, "stop_full")
        if self._stop_half is not None and self._stop_full is not None \
                and self._stop_full < self._stop_half:
            raise ValueError(
                f"stop_full ({self._stop_full!r}) must be >= stop_half ({self._stop_half!r})")
        self._adapter = prediction_adapter
        self._target_size = target_size
        self._sell_buffer = sell_buffer
        self._exit_on_nonpositive = exit_on_nonpositive
        self._exit_threshold = exit_threshold
        self._strong_buy_threshold = strong_buy_threshold
        self._min_edge = min_edge
        self._min_edge_tail_ratio = float(min_edge_tail_ratio)
        self._occupancy = self._checked_occupancy(occupancy)
        self._rank_universe_lookup = self._checked_lookup(rank_universe_lookup,
                                                          "rank_universe_lookup")
        self._buy_eligible_lookup = self._checked_lookup(buy_eligible_lookup,
                                                          "buy_eligible_lookup")
        if buy_budget_denominator not in _BUY_BUDGET_DENOMINATORS:
            raise ValueError(
                f"buy_budget_denominator must be one of {_BUY_BUDGET_DENOMINATORS}, "
                f"got {buy_budget_denominator!r}")
        self._buy_budget_denominator = buy_budget_denominator
        self._skipped_universe_count = 0
        self._buy_order_count = 0
        self._sell_order_count = 0
        self._skipped_strong_buy_count = 0
        self._skipped_min_edge_count = 0
        self._stop_half_order_count = 0
        self._stop_full_order_count = 0

    @staticmethod
    def _checked_threshold(value: object, name: str) -> float:
        """阈值校验：数值（拒 bool/str），NaN 显式失败（inf 保留，语义为全过/全不过）."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number, got {value!r}")
        result = float(value)
        if math.isnan(result):
            raise ValueError(f"{name} must not be NaN, got {value!r}")
        return result

    @staticmethod
    def _checked_stop(value: object, name: str) -> float | None:
        """止损阈值校验：None/0.0 = 关闭；开启时须在 (0, 1) 内（亏损比例）。"""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number or None, got {value!r}")
        result = float(value)
        if result == 0.0:
            return None
        if not math.isfinite(result) or not 0.0 < result < 1.0:
            raise ValueError(f"{name} must be in (0, 1) or 0.0/None (disabled), got {value!r}")
        return result

    @staticmethod
    def _checked_occupancy(value: object):
        """占用来源校验：None 或暴露 ``occupied_codes`` 的对象（真实引擎不新增影子状态）。"""
        if value is None:
            return None
        codes = getattr(value, "occupied_codes", None)
        if codes is None:
            raise TypeError(
                "occupancy must be None or expose occupied_codes, "
                f"got {type(value).__name__}")
        return value

    @staticmethod
    def _checked_lookup(value: object, name: str):
        """股票池查询校验：None / Mapping / callable；其余类型显式失败。"""
        if value is None or isinstance(value, Mapping) or callable(value):
            return value
        raise TypeError(
            f"{name} must be None, a Mapping or a callable, got {type(value).__name__}")

    @property
    def target_size(self) -> int:
        return self._target_size

    @property
    def sell_buffer(self) -> int:
        return self._sell_buffer

    @property
    def exit_on_nonpositive(self) -> bool:
        return self._exit_on_nonpositive

    @property
    def exit_threshold(self) -> float:
        return self._exit_threshold

    @property
    def strong_buy_threshold(self) -> float:
        return self._strong_buy_threshold

    @property
    def min_edge(self) -> float:
        return self._min_edge

    @property
    def min_edge_tail_ratio(self) -> float:
        return self._min_edge_tail_ratio

    @property
    def stop_half(self) -> float | None:
        return self._stop_half

    @property
    def stop_full(self) -> float | None:
        return self._stop_full

    @property
    def available_dates(self) -> tuple:
        """B03 谱系日期直通：策略/Runner 共用同一 fail-fast 边界."""
        return self._adapter.available_dates

    @property
    def counters(self) -> CnnTargetOrderCounters:
        """计数快照（含 strong_buy/min_edge 跳过数，供回测 skipped 口径对账）."""
        return CnnTargetOrderCounters(buy_order_count=self._buy_order_count,
                                      sell_order_count=self._sell_order_count,
                                      skipped_strong_buy_count=self._skipped_strong_buy_count,
                                      skipped_min_edge_count=self._skipped_min_edge_count,
                                      skipped_universe_count=self._skipped_universe_count,
                                      stop_half_order_count=self._stop_half_order_count,
                                      stop_full_order_count=self._stop_full_order_count)

    @staticmethod
    def signal_time_for(trading_date: date) -> datetime:
        """信号时点：T 日 15:00 Asia/Shanghai（与 B03 同口径）."""
        return signal_time_for(trading_date)

    def warnings_summary(self) -> dict[str, str]:
        """字符串化计数摘要（值一律 str，便于 manifest 落盘）."""
        counters = self.counters
        return {"buy_order_count": str(counters.buy_order_count),
                "sell_order_count": str(counters.sell_order_count),
                "skipped_strong_buy_count": str(counters.skipped_strong_buy_count),
                "skipped_min_edge_count": str(counters.skipped_min_edge_count),
                "skipped_universe_count": str(counters.skipped_universe_count),
                "stop_half_order_count": str(counters.stop_half_order_count),
                "stop_full_order_count": str(counters.stop_full_order_count)}

    def orders_for(self, *, trading_date: date, signal_time: datetime, account: AccountView,
                   market: MarketView) -> tuple:
        """T 日截面 → 原子订单（卖出在前按代码序、买入按名次序；无订单显式空元组）.

        ``market`` 为协议形状参数：本策略不预判价格（卖出缺价 locked 由引擎裁决），
        只按截面名单发单，避免与账户视图估值口径漂移.
        """
        del market
        ensure_calendar_date(trading_date, "trading_date")
        ensure_tz_aware(signal_time, "signal_time")
        if signal_time.date() != trading_date:
            raise ValueError(f"signal_time {signal_time!r} 与 trading_date {trading_date!r} 不一致")
        available_set = getattr(self._adapter, "_available_dates_set", None)
        if available_set is None:
            available_set = set(self._adapter.available_dates)
        if trading_date not in available_set:
            raise ValueError(f"trading_date {trading_date!r} 不在预测缓存覆盖内，拒绝误传日期（fail-fast）")
        rank_universe = _resolve_lookup(self._rank_universe_lookup, trading_date,
                                        "rank_universe_lookup")
        buy_eligible = _resolve_lookup(self._buy_eligible_lookup, trading_date,
                                       "buy_eligible_lookup")
        ranked_pairs, order_list, rank_map, exp_map = self._adapter._ranked_cross_section(trading_date)
        if rank_universe is not None:
            filtered = tuple(item for item in ranked_pairs if item[0] in rank_universe)
            order_list = tuple(code for code, _ in filtered)
            rank_map = {code: pos + 1 for pos, code in enumerate(order_list)}
            exp_map = dict(filtered)
        buy_band = order_list[:self._target_size]
        sells = self._sell_orders(account, rank_map, exp_map)
        buys, skipped_strong_buy, skipped_min_edge, skipped_universe = self._buy_orders(
            account, buy_band, exp_map, buy_eligible)
        self._sell_order_count += len(sells)
        self._buy_order_count += len(buys)
        self._skipped_strong_buy_count += skipped_strong_buy
        self._skipped_min_edge_count += skipped_min_edge
        self._skipped_universe_count += skipped_universe
        return (*sells, *buys)

    def _sell_orders(self, account: AccountView, rank_map: dict, exp_map: dict) -> list[OrderIntent]:
        """滞后带卖单：exit 开启看阈值（缺预测不卖），否则看 rank（缺预测 rank 记 0 → 持有）.

        止损卖单（可选）：浮亏达 ``stop_half`` 卖一半可卖股数，达 ``stop_full``
        卖全部可卖股数；与 rank/exit 卖单按代码取并集（股数取最大者）。
        """
        full_sell: set[str] = set()
        for code in account.positions:
            if self._exit_on_nonpositive:
                value = exp_map.get(code)
                if value is not None and value <= self._exit_threshold:
                    full_sell.add(code)
            elif rank_map.get(code, 0) > self._target_size + self._sell_buffer:
                full_sell.add(code)
        locked = account.locked if isinstance(account.locked, dict) else {}
        stop_shares: dict[str, int] = {}
        if self._stop_half is not None or self._stop_full is not None:
            for code in account.positions:
                desired = self._stop_shares_for(account, code, locked)
                if desired is not None and desired > 0:
                    stop_shares[code] = desired
        orders: list[OrderIntent] = []
        for code in sorted(set(full_sell) | set(stop_shares)):
            held = int(account.positions[code].shares)
            if held <= 0:
                continue
            if code in stop_shares and code not in full_sell:
                # 纯止损单：全量计 stop_full，半量计 stop_half；rank/exit 主导时不重复计
                shares = stop_shares[code]
                if shares >= held:
                    self._stop_full_order_count += 1
                else:
                    self._stop_half_order_count += 1
            else:
                shares = held
            if shares > 0:
                orders.append(OrderIntent(instrument_id=code, side=Side.SELL, shares=shares))
        return orders

    def _stop_shares_for(self, account: AccountView, code: str, locked: dict) -> int | None:
        """单持仓止损股数：无止损配置/缺价/cost 非正/锁定无可卖时返回 None."""
        if self._stop_half is None and self._stop_full is None:
            return None
        pos = account.positions[code]
        held = int(pos.shares)
        if held <= 0:
            return None
        price = pos.price
        try:
            cost = float(pos.cost)
        except (TypeError, ValueError):
            return None
        if price is None or not cost > 0.0 or not float(price) > 0.0:
            return None
        floating = float(price) / cost - 1.0
        if not math.isfinite(floating):
            return None
        sellable = held - int(locked.get(code, 0) or 0)
        if sellable <= 0:
            return None
        if self._stop_full is not None and floating <= -self._stop_full:
            return sellable
        if self._stop_half is not None and floating <= -self._stop_half:
            half = sellable // 2
            return half if half > 0 else None
        return None

    def _occupied_codes(self, account: AccountView) -> set[str]:
        """当日名额占用代码集：已登记持仓 ∪ 引擎可见的未入账占用。

        ``occupancy`` 缺省时退化为仅按 ``account.positions`` 计数（旧行为）；runner 在
        原始价 + 公司行动链路下传入 core 观察者的占用集，把除权日未上市送转权益一并
        计入，避免上市当日新买入与权益叠加冲破 ``_MAX_HOLDINGS``。
        """
        occupied = {code for code, position in account.positions.items()
                    if int(position.shares) > 0}
        if self._occupancy is not None:
            occupied.update(self._occupancy.occupied_codes)
        return occupied

    def _buy_orders(self, account: AccountView, buy_band: Sequence[str],
                    exp_map: dict,
                    buy_eligible: frozenset[str] | None = None,
                    ) -> tuple[list[OrderIntent], int, int, int]:
        """买入带等权现金单：已持有不动；两道买入门槛（均跳过）.

        全带门槛 ``strong_buy_threshold``（>0 开启）；尾部门槛 ``min_edge``（>0 开启，
        仅作用于买入带后 ``min_edge_tail_ratio`` 部分，按带内名次划分）。

        ``buy_eligible`` 非 ``None`` 时只允许其中代码进入新买入候选（E 组 UD 过滤）；
        被排除者计入 ``skipped_universe``，不改变排名与卖出判定。

        预算分母由 ``buy_budget_denominator`` 决定（详见模块 docstring）：
        - ``"actual"``（默认）：``可用现金 / len(candidates)``，被门槛/股票池跳过的
          槽位份额流向实际成交者——引入股票池参数前的既有行为。
        - ``"pre_filter"``：分母取「通过持仓与门槛过滤、但尚未应用 ``buy_eligible``
          的候选家数」，被股票池排除的槽位其份额留作现金（计划 §6.2）。
        """
        candidates: list[str] = []
        pre_filter_candidates: list[str] = []
        skipped_strong_buy = 0
        skipped_min_edge = 0
        tail_size = math.ceil(len(buy_band) * self._min_edge_tail_ratio)
        tail_start = len(buy_band) - tail_size
        # 名额占用集含 AccountView 不可见的部分（除权日未上市送转权益）。
        occupied = self._occupied_codes(account)
        for pos, code in enumerate(buy_band):
            if code in occupied:
                continue
            if self._strong_buy_threshold > 0.0 and exp_map[code] < self._strong_buy_threshold:
                skipped_strong_buy += 1
                continue
            if (self._min_edge > 0.0 and pos >= tail_start
                    and exp_map[code] < self._min_edge):
                skipped_min_edge += 1
                continue
            pre_filter_candidates.append(code)
            if buy_eligible is not None and code not in buy_eligible:
                continue
            candidates.append(code)
        excluded_by_universe = (len(pre_filter_candidates) - len(candidates)
                                if buy_eligible is not None else 0)
        # 所有当前占用（含当日可能被拒绝的卖单）先占名额，不能预支卖出成交。
        slots = max(_MAX_HOLDINGS - len(occupied), 0)
        pre_filter_slots = min(len(pre_filter_candidates), slots)
        candidates = candidates[:slots]
        if not candidates:
            return [], skipped_strong_buy, skipped_min_edge, excluded_by_universe
        usable = float(account.available_cash)
        if usable <= 0.0 or not math.isfinite(usable):
            return [], skipped_strong_buy, skipped_min_edge, excluded_by_universe
        if self._buy_budget_denominator == "pre_filter" and buy_eligible is not None:
            # 股票池过滤前、同样受名额与门槛约束的槽位数：被排除者的份额留作现金。
            denominator = pre_filter_slots
        elif self._buy_budget_denominator == "fixed_nav":
            # 每笔目标预算 = NAV / max_holdings（目标等权），再按可用现金与空槽封顶。
            # 与候选家数无关：现金积累时不会把全部现金压到少数几只上。
            target_unit = float(account.nav) / _MAX_HOLDINGS
            cap = usable / slots if slots > 0 else 0.0
            budget = max(0.0, min(target_unit, cap))
            orders = [
                OrderIntent(instrument_id=code, side=Side.BUY, cash_amount=budget)
                for code in candidates
            ]
            return orders, skipped_strong_buy, skipped_min_edge, excluded_by_universe
        else:
            denominator = len(candidates)
        budget = usable / denominator
        orders = [OrderIntent(instrument_id=code, side=Side.BUY, cash_amount=budget)
                  for code in candidates]
        return orders, skipped_strong_buy, skipped_min_edge, excluded_by_universe


class BoardCapTargetStrategy(CnnTargetOrderStrategy):
    """在父类基础上限制某板块（默认 ``688`` 前缀）的持仓只数上限。

    上限是**绝对只数**（``board_cap``），与当日实际持仓数无关：分母恒为
    ``_MAX_HOLDINGS`` 语义下的固定名额，低持仓折只会退化为「不约束」，不会出现
    「688 占当前持仓 ≤30%」这种随持仓数收缩的口径。

    计数在**下单时**完成（G6）：``planned = 已占用 688 只数 + 本批已保留的 688 只数``。
    同批多笔买单要到次日开盘才成交，若只按已持仓判断，空仓建仓日会放行超过上限的
    688 买单。这里沿买入带顺序保留前 ``board_cap`` 只 688（已占用的计入），其余
    688 直接从候选带移除，名额顺延给带内后续非 688 候选——与父类「跳过 → 继续扫描」
    语义一致，被移除的槽位份额流向实际成交者（不引入持现金政策）。

    只影响**新买入**：父类 ``_sell_orders`` 完全不改，已持仓 688 超限不强制卖出，
    只能等 ``rank > target_size + sell_buffer`` 自然退出；因此暴露下降是滞后的。

    ``board_cap=None``（默认）时不做任何过滤，``_buy_orders`` 直接走父类，
    订单与计数同参数未引入前逐位相同（零漂移）。``board_cap=0`` 显式拒绝而不是
    当作「关闭」：0 的自然语义是「禁配 688」，把禁配静默降级成不约束会让臂身份说谎。

    已知语义边界：``min_edge`` 尾部门槛按**过滤后的买入带**划分（父类从头计算
    ``tail_start``）。板块臂冻结参数 ``min_edge=0.0`` 时无差异；同时启用两者时
    门槛口径随板块过滤移动，需在实验中显式声明。
    """

    def __init__(self, *args, board_prefix: str = "688",
                 board_cap: int | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if isinstance(board_cap, bool) or not isinstance(board_cap, int | None):
            raise TypeError(f"board_cap must be a positive int or None, got {board_cap!r}")
        if board_cap is not None and board_cap <= 0:
            raise ValueError(f"board_cap must be a positive int or None, got {board_cap!r}")
        if not isinstance(board_prefix, str) or not board_prefix.strip():
            raise ValueError(f"board_prefix must be a non-empty string, got {board_prefix!r}")
        self._board_prefix = board_prefix
        self._board_cap = board_cap
        self._skipped_board_cap_count = 0

    @property
    def board_prefix(self) -> str:
        return self._board_prefix

    @property
    def board_cap(self) -> int | None:
        return self._board_cap

    @property
    def skipped_board_cap_count(self) -> int:
        """被板块上限挤掉的候选数（实例生命周期累计，供回测对账）。"""
        return self._skipped_board_cap_count

    def warnings_summary(self) -> dict[str, str]:
        summary = dict(super().warnings_summary())
        summary["skipped_board_cap_count"] = str(self._skipped_board_cap_count)
        return summary

    def _is_board_code(self, code: str) -> bool:
        return str(code).startswith(self._board_prefix)

    def _cap_buy_band(self, account: AccountView, buy_band: Sequence[str]) -> list[str]:
        """按带内顺序保留至多 ``board_cap`` 只板块候选（已占用计入），其余移除。

        已在占用集内的代码**原样透传且不消耗名额**：父类会把它当作「已持有」跳过，
        它不产生新买入；若这里也扣减名额就会把同一只 688 计两次，使上限比冻结值更紧。
        透传也让这类持仓仍在带内占位，``min_edge`` 的尾部门次不会因它被移出而前移。
        """
        if self._board_cap is None:
            return list(buy_band)
        occupied = self._occupied_codes(account)
        remaining = self._board_cap - sum(1 for code in occupied if self._is_board_code(code))
        kept: list[str] = []
        for code in buy_band:
            if code in occupied or not self._is_board_code(code):
                kept.append(code)
                continue
            if remaining > 0:
                kept.append(code)
                remaining -= 1
            else:
                self._skipped_board_cap_count += 1
        return kept

    def _buy_orders(self, account: AccountView, buy_band: Sequence[str], exp_map: dict,
                    buy_eligible: frozenset[str] | None = None,
                    ) -> tuple[list[OrderIntent], int, int, int]:
        if self._board_cap is None:
            return super()._buy_orders(account, buy_band, exp_map, buy_eligible)
        capped_band = self._cap_buy_band(account, buy_band)
        return super()._buy_orders(account, capped_band, exp_map, buy_eligible)
