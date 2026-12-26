"""cnn 订单策略（B04）：T 日截面 top_n 等权现金单 + 目标外全量卖单。

与旧引擎 ``run_backtest`` 同语义：T 日截面按 exp_ret 取前 top_n，
买单等权现金预算（core 引擎按成交价+费用折算整手向下），已持有目标不动；
非目标持仓 shares 全量卖单（T+1 锁定/整单拒绝由 core 引擎裁决，策略不预判价格）。
禁影子账户：持仓/现金/锁定只读 AccountView，不保存任何状态。

持仓硬约束 ``MAX_HOLDINGS=10``：``top_n`` 是**当日买入目标数**，不是持仓上限。
实际买入单数 = ``min(top_n - 已持有目标数, MAX_HOLDINGS - 当前持仓数)``；当日卖单
可能未成交（跌停/停牌/整单拒绝），旧仓在成交前仍占槽位，故槽位一律按执行时点
真实持仓计算，不预支卖出。

新增 RollingIcGate（2026-10-24）：基于滚动历史 IC 决定是否交易，
信号弱时跳过当天（全现金），避免在低 IC 日开仓亏损。IC 只用标签已实现的
历史日（见 ``RollingIcGate`` docstring），默认不启用（``ic_gate=None``）。
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
from backtest_core.contracts import OrderIntent, Side
from backtest_core.contracts.protocols import AccountView, MarketView
from backtest_core.contracts.validation import ensure_calendar_date, ensure_tz_aware
from scipy.stats import ConstantInputWarning

from backtest.cnn_adapter.common import signal_time_for
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON, CnnPredictionAdapter

__all__ = ["DEFAULT_TOP_N", "MAX_HOLDINGS", "CnnOrderCounters", "CnnOrderStrategy", "RollingIcGate"]

# 默认 IC 门参数（从 2026 诊断优化得到）
_DEFAULT_IC_WINDOW = 10
_DEFAULT_MIN_IC = 0.02
_MIN_STOCKS_FOR_IC = 20


class RollingIcGate:
    """IC 门：基于**标签已实现**的滚动历史 IC 决定是否交易。

    语义（因果性边界）：
    ``true_ret[d]`` 为 ``open[d+1+horizon]/open[d+1]-1``，需要 d 之后第
    ``horizon+1`` 个交易日（实现日）收盘才可知。因此在 ``trading_date=T``
    开仓（T 日收盘信号、T+1 开盘成交）时，只有实现日 ``<= T`` 的历史日
    ``d`` 才能进入 IC 计算；最近 ``horizon+1`` 个交易日的标签尚未实现，
    一律不可用。这一约束是硬性的——违反即为前视。

    实现日按**交易日历序号**推算：``realization(d) = calendar[pos(d) + horizon + 1]``。
    日历取 ``dates_arr`` 的去重升序（或调用方显式传入的 ``trading_calendar``）。
    若日历到此为止（``pos + horizon + 1`` 越界），该日实现日未知，**不使用**
    （宁可少用样本，不可前视）。日历含缺失交易日时，序号偏移只会让实现日
    更晚，仍然安全（保守方向）。

    在每天开仓前调用，只有过去 N 个**已实现**交易日的平均 IC ≥ 门限时才交易。
    否则跳过当天（全现金），避免低 IC 日开仓亏损。使用原始预测缓存数据
    （不透传 PredictionAdapter 避免计数污染）。

    Args:
        exp_arr: exp_ret numpy 数组
        true_arr: true_ret numpy 数组（训练标签口径，已实现性由 horizon 约束）
        dates_arr: 逐样本日期
        codes_arr: 逐样本代码
        window: 滚动窗口天数（默认 10），只统计已实现日
        min_ic: 最小 IC 门限（默认 0.02）
        horizon: 标签 horizon（默认 ``PREDICTED_HORIZON``）；实现日 = d 之后
            第 ``horizon+1`` 个交易日
        trading_calendar: 可选显式交易日历（升序 date/整数）；缺省用
            ``dates_arr`` 去重升序。传全市场交易日历时实现日最精确。
    """

    def __init__(
        self,
        exp_arr: np.ndarray,
        true_arr: np.ndarray,
        dates_arr: np.ndarray,
        codes_arr: np.ndarray,
        *,
        window: int = _DEFAULT_IC_WINDOW,
        min_ic: float = _DEFAULT_MIN_IC,
        horizon: int = PREDICTED_HORIZON,
        trading_calendar: Sequence[date | datetime | int] | None = None,
    ) -> None:
        if true_arr is None:
            raise ValueError("RollingIcGate 需要 true_ret 标签；历史缓存（true_ret=None）无法计算 IC")
        if len({len(exp_arr), len(true_arr), len(dates_arr), len(codes_arr)}) != 1:
            raise ValueError("所有输入数组长度必须一致")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 0:
            raise ValueError(f"horizon 必须为非负 int，got {horizon!r}")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"window 必须为正 int，got {window!r}")
        self._exp = np.asarray(exp_arr, dtype=np.float64)
        self._true = np.asarray(true_arr, dtype=np.float64)
        self._dates = self._normalize_dates(dates_arr)
        if len(codes_arr) and hasattr(codes_arr[0], "decode"):
            self._codes = np.array([c.decode("utf-8") for c in codes_arr])
        else:
            self._codes = np.asarray(codes_arr)
        self._index: dict[int, list[int]] = {}
        for pos, day in enumerate(self._dates):
            self._index.setdefault(int(day), []).append(pos)
        self._window = window
        self._min_ic = min_ic
        self._horizon = horizon
        self._realization_gap = horizon + 1
        calendar_days = self._normalize_calendar(trading_calendar) if trading_calendar is not None \
            else sorted(self._index)
        self._calendar = calendar_days
        self._calendar_pos = {day: i for i, day in enumerate(calendar_days)}
        # 每个归属日只解析一次实现日；未知（日历覆盖不足）用 -1 哨兵
        self._sorted_days = sorted(self._index)
        self._realizations = np.array(
            [realized if (realized := self._realization_of(day)) is not None else -1
             for day in self._sorted_days], dtype=np.int64,
        )
        self._sorted_days_arr = np.asarray(self._sorted_days, dtype=np.int64)
        self._ic_cache: dict[int, float] = {}

    @staticmethod
    def _normalize_dates(dates_arr: np.ndarray) -> np.ndarray:
        """逐样本日期 → YYYYMMDD int64。

        兼容 ``datetime64``（转日历日，不能直接 astype(int64)，那会得到 epoch 天数）、
        ``date``/``datetime``、以及已是 YYYYMMDD 的整数。
        """
        if len(dates_arr) == 0:
            return np.array([], dtype=np.int64)
        arr = np.asarray(dates_arr)
        if np.issubdtype(arr.dtype, np.datetime64):
            days = arr.astype("datetime64[D]")
            if np.isnat(days).any():
                raise ValueError("dates_arr 含 NaT，无法确定实现日（拒绝前视风险）")
            # datetime64→int64 是 epoch 天数，必须走日历日字符串（'YYYY-MM-DD'）；
            # 逐样本日期大量重复，先 unique 再映射，避免同步长字符串数组
            uniq, inverse = np.unique(days, return_inverse=True)
            to_int = np.char.replace(np.datetime_as_string(uniq, unit="D"), "-", "").astype(np.int64)
            return to_int[inverse]
        first = arr[0]
        if isinstance(first, (date, datetime)):
            return np.array([int(d.strftime("%Y%m%d")) for d in arr], dtype=np.int64)
        if isinstance(first, (int, np.integer)) and not isinstance(first, bool):
            return arr.astype(np.int64)
        raise TypeError(f"dates_arr 元素必须为 date/datetime/datetime64/int，got {type(first)!r}")

    @staticmethod
    def _normalize_calendar(days: Sequence[date | datetime | int]) -> list[int]:
        """交易日历归一化为 YYYYMMDD int 升序去重（与 `_dates` 内部格式一致）。"""
        normalized: set[int] = set()
        for day in days:
            if isinstance(day, bool):
                raise TypeError(f"trading_calendar 含非法元素 {day!r}")
            if isinstance(day, (date, datetime)):
                normalized.add(int(day.strftime("%Y%m%d")))
            elif isinstance(day, (int, np.integer)):
                normalized.add(int(day))
            else:
                raise TypeError(f"trading_calendar 元素必须是 date/datetime/int，got {day!r}")
        return sorted(normalized)

    def _realization_of(self, day: int) -> int | None:
        pos = self._calendar_pos.get(day)
        if pos is None:
            return None
        target = pos + self._realization_gap
        if target >= len(self._calendar):
            return None
        return self._calendar[target]

    def realization_date(self, day: int | date | datetime) -> int | None:
        """返回该归属日标签的实现日（YYYYMMDD int）；日历覆盖不足返回 None。

        实现日 = 该日之后第 ``horizon+1`` 个交易日（该日收盘信号，
        实现日收盘时 open 已知）。
        """
        if isinstance(day, (date, datetime)):
            key = int(day.strftime("%Y%m%d"))
        elif isinstance(day, bool):
            raise TypeError(f"day 必须是 date/datetime/int，got {day!r}")
        else:
            key = int(day)
        return self._realization_of(key)

    def eligible_days(self, trading_date: date) -> tuple[int, ...]:
        """``trading_date`` 时点可用于 IC 的历史归属日（实现日 <= 当日）。

        返回按日期升序的**全部**已实现日；``should_trade`` 再取最后 ``window`` 个。
        """
        today = int(trading_date.strftime("%Y%m%d"))
        if not len(self._sorted_days_arr):
            return ()
        mask = ((self._sorted_days_arr < today) & (self._realizations >= 0)
                & (self._realizations <= today))
        return tuple(int(day) for day in self._sorted_days_arr[mask])

    def _compute_day_ic(self, day: int) -> float | None:
        if day in self._ic_cache:
            return self._ic_cache[day]
        rows = self._index.get(day)
        if not rows or len(rows) < _MIN_STOCKS_FOR_IC:
            return None
        exp_vals, true_vals = self._exp[rows], self._true[rows]
        finite = np.isfinite(exp_vals) & np.isfinite(true_vals)
        if finite.sum() < _MIN_STOCKS_FOR_IC:
            return None
        from scipy.stats import spearmanr
        with warnings.catch_warnings():
            # 常数截面（如全样本同值 true_ret）IC 无定义，返回 None 而非 nan
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", ConstantInputWarning)
            ic = float(spearmanr(exp_vals[finite], true_vals[finite])[0])
        if not math.isfinite(ic):
            return None
        self._ic_cache[day] = ic
        return ic

    def should_trade(self, trading_date: date) -> bool:
        """True=正常交易, False=跳过（全现金）。数据不足时默认交易。

        只使用标签在 ``trading_date`` 已实现的历史日；无法确定实现日的日
        （日历覆盖不足）不使用。
        """
        recent = list(self.eligible_days(trading_date))[-self._window:]
        ics = [self._compute_day_ic(day) for day in recent]
        ics = [ic for ic in ics if ic is not None]
        if len(ics) < 3:
            return True
        return float(np.mean(ics)) >= self._min_ic


# 对齐旧引擎常用档（scripts rolling-topn 默认 topn=10）
DEFAULT_TOP_N = 10

# 硬约束：任意交易日持仓 ≤ 10（与 target_strategy._MAX_HOLDINGS 同值）。
MAX_HOLDINGS = 10


@dataclass(frozen=True)
class CnnOrderCounters:
    """计数快照：键名稳定，供 B05 provenance 消费；均为实例生命周期累计值."""

    buy_order_count: int = 0
    sell_order_count: int = 0


class CnnOrderStrategy:
    """截面排序 → core 原子订单（B04；``OrderStrategy`` 协议实现）.

    可选 ``ic_gate``：启用滚动 IC 门，信号弱时跳过当天（全现金）。
    """

    def __init__(self, prediction_adapter: CnnPredictionAdapter, *, top_n: int = DEFAULT_TOP_N,
                 ic_gate: RollingIcGate | None = None, occupancy=None) -> None:
        if not isinstance(prediction_adapter, CnnPredictionAdapter):
            raise ValueError(  # noqa: TRY004
                f"prediction_adapter must be a CnnPredictionAdapter, got {prediction_adapter!r}"
            )
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError(f"top_n must be a positive int, got {top_n!r}")
        self._adapter = prediction_adapter
        self._top_n = top_n
        self._ic_gate = ic_gate
        self._occupancy = self._checked_occupancy(occupancy)
        self._skip_count = 0  # IC 门跳过的交易天数
        self._buy_order_count = 0
        self._sell_order_count = 0

    @staticmethod
    def _checked_occupancy(value: object):
        """占用来源校验：None 或暴露 ``occupied_codes`` 的对象（与 target 策略同口径）。"""
        if value is None:
            return None
        if getattr(value, "occupied_codes", None) is None:
            raise TypeError(
                "occupancy must be None or expose occupied_codes, "
                f"got {type(value).__name__}")
        return value

    def _occupied_codes(self, account: AccountView) -> set[str]:
        """当日名额占用代码集：已登记持仓 ∪ 引擎可见的未入账占用（缺省退化为仅持仓）。"""
        occupied = {code for code, position in account.positions.items()
                    if int(position.shares) > 0}
        if self._occupancy is not None:
            occupied.update(self._occupancy.occupied_codes)
        return occupied

    @property
    def top_n(self) -> int:
        return self._top_n

    @property
    def available_dates(self) -> tuple:
        """B03 谱系日期直通：策略/Runner 共用同一 fail-fast 边界."""
        return self._adapter.available_dates

    @property
    def counters(self) -> CnnOrderCounters:
        """计数快照."""
        return CnnOrderCounters(buy_order_count=self._buy_order_count,
                                sell_order_count=self._sell_order_count)

    @staticmethod
    def signal_time_for(trading_date: date) -> datetime:
        """信号时点：T 日 15:00 Asia/Shanghai（与 B03 同口径）."""
        return signal_time_for(trading_date)

    def warnings_summary(self) -> dict[str, str]:
        """字符串化计数摘要（值一律 str，便于 manifest 落盘）."""
        counters = self.counters
        d: dict[str, str] = {"buy_order_count": str(counters.buy_order_count),
                             "sell_order_count": str(counters.sell_order_count)}
        if self._ic_gate is not None:
            d["ic_gate_skip_count"] = str(self._skip_count)
        return d

    def orders_for(self, *, trading_date: date, signal_time: datetime, account: AccountView,
                   market: MarketView) -> tuple:
        """T 日截面 → 原子订单（卖出在前、买入按名次序；无订单显式空元组）.

        如果启用 ``ic_gate`` 且门未通过，当天不交易（全现金）。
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
        # IC 门：信号弱时跳过当天
        if self._ic_gate is not None and not self._ic_gate.should_trade(trading_date):
            self._skip_count += 1
            return ()
        targets = self._rank_targets(trading_date)
        target_set = set(targets)
        sells = self._sell_orders(account, target_set)
        buys = self._buy_orders(account, targets)
        self._sell_order_count += len(sells)
        self._buy_order_count += len(buys)
        return (*sells, *buys)

    def _rank_targets(self, trading_date: date) -> tuple[str, ...]:
        """按 exp_ret 降序取前 top_n；分数并列按代码升序（stable 确定）."""
        _, ranked_codes, _, _ = self._adapter._ranked_cross_section(trading_date)
        return ranked_codes[:self._top_n]

    def _sell_orders(self, account: AccountView, target_set: set[str]) -> list[OrderIntent]:
        """非目标持仓 shares 全量卖单（锁仓部分留给 core 裁决 locked 事件）."""
        orders: list[OrderIntent] = []
        for code in sorted(account.positions):
            if code in target_set:
                continue
            held = int(account.positions[code].shares)
            if held > 0:
                orders.append(OrderIntent(instrument_id=code, side=Side.SELL, shares=held))
        return orders

    def _buy_orders(self, account: AccountView, targets: Sequence[str]) -> list[OrderIntent]:
        """等权现金单：``cash_amount = 可用现金 / 目标持仓数``；已持有目标不动.

        持仓上限：当日买入单数受 ``MAX_HOLDINGS - 当前占用数`` 约束（``top_n`` 是
        买入目标数，不是持仓上限）。当前占用取执行时点的 ``account.positions`` 并叠加
        ``occupancy``（除权日未上市送转权益），当日卖单尚未成交，其旧仓仍占槽位
        （跌停/停牌/整单拒绝时不能假设卖出成功）；无价格/已退市标的只要
        ``shares > 0`` 同样计入。预算分母仍是 ``len(targets)``，槽位不足只减少下单家数、
        不追补预算，因此 ``top_n <= MAX_HOLDINGS`` 且未触顶时逐单输出与旧实现完全一致
        （改动只影响超限档）。
        """
        if not targets:
            return []
        usable = float(account.available_cash)
        if usable <= 0.0 or not math.isfinite(usable):
            return []
        occupied = self._occupied_codes(account)
        slots = max(MAX_HOLDINGS - len(occupied), 0)
        candidates = [code for code in targets if code not in occupied]
        budget = usable / len(targets)
        return [OrderIntent(instrument_id=code, side=Side.BUY, cash_amount=budget)
                for code in candidates[:slots]]
