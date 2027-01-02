"""ST/退市风险「新买入资格」过滤（策略层），不改变执行层 ST 拒单语义。

两层 ST 的区别（务必区分）
--------------------------
- ``st_policy``（执行层，``backtest_core.ext.ashare_ca.ashare_io.raw_execution_states``）：
  core 裁决的拒单口径（``roster`` = 闭世界假设，``strict`` = fail-closed），作用于
  **成交**；它不决定候选名单，且两条分支都不解除正式执行门禁。
- ``st_filter``（本模块，策略层）：只回答「该 code 在信号日是否**允许新买入**」，
  通过 ``CnnTargetOrderStrategy`` 的 ``buy_eligible_lookup`` 注入，**只过滤新买入
  候选**，不强制卖出已有持仓、不改排名与退出判定，也不触碰执行层。

判定规则（窗口化，非永久判定）
------------------------------
``history_status`` 是**异常事件表**而不是全市场逐日面板：蓝筹 ``000001.SZ`` 只有
十几行异常事件，摘帽后也不会补写新行。因此「最近一条记录是 ST=1 就永久禁买」在
D0 八折买入带上会误杀 88.25% 的候选（摘帽后无新事件行）。

本模块改用**距离窗口**：对信号日 ``d``，只检查 ``[d - lookback_days, d]``
（自然日，闭区间）内的行：

- 任一行 ``是否ST=1``（``block_st``）或 ``是否退市风险警示=1``
  （``block_delist_risk``）或 ``是否暂停上市=1``（``block_pause``）→ **禁买**；
- ``d`` 当日存在行且 ``是否停牌=1``（``block_suspended_same_day``）→ **禁买**；
  停牌只按当日判定，不 forward-fill（复牌日恢复资格）；
- 其余情况（含**完全没有任何记录**）→ **放行**，不对缺失做推断。

窗口取 10 个自然日时，D0 八折买入带拦截率 6.27%（6082/97000 code-day），且拦住
D0 三只退市股中的 2 只（002089.SZ、600766.SH）；000982.SZ 是面值退市，买入时
最近 ST 记录已是 1102 天前，按规则正常放行。

``是否退市风险警示`` 的实测语义（重要，消费前必读）
--------------------------------------------------
在本库（``Z:/prd/quant_data_prd.db``，2026-11-09 实测）中，该列**不是**退市风险
警示语义，而更像**现金分红除权日**：

- 该列 28,892 行中 28,828 行（99.78%）与 ``dividend`` 表同码同日 ``除权除息日``
  精确匹配；其余 64 行同样落在该股历年除权除息节律上（对应年份批次在 ``dividend``
  表缺失，如 600480.SH 2019-06-20），无一行对应真实风险警示事件。
- ``600519.SH``/``601398.SH``/``600036.SH``/``000858.SZ`` 等从未被风险警示的蓝筹，
  该列的每条记录都恰好是其历年分红除权日。
- 三只真实退市股（002089.SZ、600766.SH、000982.SZ）全期该列恒为 0。
- 该列最早 2019-05-10，而 ``dividend`` 表覆盖 2013 年起 —— 只是**覆盖不全**，
  不能把 2019 解释成风险警示制度的起始年。

因此 `block_delist_risk=True` 在当前库上实际效果是「**信号日 10 天内出现现金分红
除权 → 禁买**」，D0 八折买入带 6.27% 拦截中约 2.2pp 来自这一列（它与 ST 列几乎
不重叠），集中在 6-7 月分红季，会误拦正常蓝筹。消费方若需要真正的退市风险警示，
必须先修数据源列（或换数据源）；本模块只忠实按列名读取，不自行改语义。

**默认关闭**（`block_delist_risk=False`）：该列语义与列名不符，开启等于在分红季
误拦正常蓝筹。关闭后买入带拦截率 4.04%（``是否ST`` 单独口径），两只退市股
（002089.SZ、600766.SH）仍由 ``是否ST`` 拦住。要启用必须先确认数据源已修正。

PIT 边界：只看 ``交易日期 <= d`` 的行；``d`` 当日已知（信号 15:00 生成、T+1 开盘
成交），因此包含当日不构成前视。
"""
from __future__ import annotations

import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "StFilterConfig",
    "build_st_buy_eligible",
    "build_st_buy_eligible_from_preds",
    "st_filter_summary",
]

# SQL 单批代码数：与 ``raw_execution_states.load_st_roster`` 保持一致，
# 远低于 sqlite 变量上限，批量查询避免逐日逐 code 往返。
_CODE_CHUNK = 400

_STATUS_TABLE = "history_status"
_REQUIRED_COLUMNS = (
    "证券代码", "交易日期", "是否ST", "是否退市风险警示", "是否停牌", "是否暂停上市",
)

_COL_DAY = 0
_COL_ST = 1
_COL_DELIST_RISK = 2
_COL_SUSPENDED = 3
_COL_PAUSE = 4


@dataclass(frozen=True)
class StFilterConfig:
    """ST 过滤参数（冻结值；改动须重跑，不得按结果回调）。"""

    db_path: str
    lookback_days: int = 10
    block_st: bool = True
    # 该列在当前库中实测为「分红除权日」而非退市风险警示（见模块 docstring），
    # 因此默认关闭；数据源修正前开启会在 6-7 月分红季误拦正常蓝筹。
    block_delist_risk: bool = False
    block_pause: bool = True
    block_suspended_same_day: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.db_path, str) or not self.db_path.strip():
            raise ValueError(f"db_path must be a non-empty string, got {self.db_path!r}")
        if isinstance(self.lookback_days, bool) or not isinstance(self.lookback_days, int):
            raise TypeError(f"lookback_days must be an int, got {self.lookback_days!r}")
        if self.lookback_days < 0:
            raise ValueError(f"lookback_days must be >= 0, got {self.lookback_days!r}")
        for name in ("block_st", "block_delist_risk", "block_pause",
                     "block_suspended_same_day"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool, got {getattr(self, name)!r}")


def _to_day(value: int) -> date:
    return date(int(value) // 10000, int(value) // 100 % 100, int(value) % 100)


def _to_int(value: date) -> int:
    return value.year * 10000 + value.month * 100 + value.day


def _load_event_table(
    path: Path,
    *,
    codes: Sequence[str],
    lo: date,
    hi: date,
) -> dict[str, np.ndarray]:
    """批量读取窗口内事件行：``{code: (n, 5) int 数组}``，列见模块内 ``_COL_*``。

    一次 ``select ... where 交易日期 between ? and ? and 证券代码 in (...)`` 覆盖
    400 只代码（一次 SQL 分块，不逐日逐 code 查询）。只读打开；库或表/列缺失显式
    失败，不静默降级成「无记录 ⇒ 全放行」。
    """
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        columns = {row[1] for row in connection.execute(
            f"PRAGMA table_info({_STATUS_TABLE})")}
        if not columns:
            raise FileNotFoundError(f"status db 缺少 {_STATUS_TABLE} 表: {path}")
        missing = [name for name in _REQUIRED_COLUMNS if name not in columns]
        if missing:
            raise ValueError(f"{_STATUS_TABLE} 缺少必需列 {missing}: {path}")
        lo_int, hi_int = _to_int(lo), _to_int(hi)
        per_code: dict[str, list[tuple[int, int, int, int, int]]] = {}
        wanted = sorted(set(codes))
        for offset in range(0, len(wanted), _CODE_CHUNK):
            part = wanted[offset:offset + _CODE_CHUNK]
            marks = ",".join("?" * len(part))
            cursor = connection.execute(
                f"select 证券代码, 交易日期, 是否ST, 是否退市风险警示, 是否停牌, 是否暂停上市 "
                f"from {_STATUS_TABLE} "
                f"where 交易日期 between ? and ? and 证券代码 in ({marks}) "
                "order by 证券代码, 交易日期",
                [lo_int, hi_int, *part],
            )
            for row in cursor:
                per_code.setdefault(str(row[0]), []).append(
                    (int(row[1]), int(row[2] or 0),
                     int(row[3] or 0), int(row[4] or 0),
                     int(row[5] or 0)))
    finally:
        connection.close()
    return {code: np.asarray(rows, dtype=np.int64).reshape(-1, 5)
            for code, rows in per_code.items()}


def _normalize_dates(dates: Sequence[date]) -> list[date]:
    normalized: list[date] = []
    for day in dates:
        if not isinstance(day, date):
            raise TypeError(f"dates items must be datetime.date, got {day!r}")
        normalized.append(date(day.year, day.month, day.day))
    return sorted(set(normalized))


def _restricted_mask(events: np.ndarray, day_ints: np.ndarray, cut_ints: np.ndarray,
                     config: StFilterConfig) -> np.ndarray:
    """窗口内是否存在受限事件行（按 config 的旗标开关逐列筛选）。"""
    flags = np.zeros(len(events), dtype=bool)
    if config.block_st:
        flags |= events[:, _COL_ST] == 1
    if config.block_delist_risk:
        flags |= events[:, _COL_DELIST_RISK] == 1
    if config.block_pause:
        flags |= events[:, _COL_PAUSE] == 1
    if not flags.any():
        return np.zeros(len(day_ints), dtype=bool)
    restricted_days = np.sort(events[flags, _COL_DAY].astype(np.int64))
    # 存在 events_day ∈ [d - lookback, d]
    within = (np.searchsorted(restricted_days, day_ints, side="right")
              > np.searchsorted(restricted_days, cut_ints, side="left"))
    return within


def _suspended_mask(events: np.ndarray, day_ints: np.ndarray) -> np.ndarray:
    """当日停牌（仅当日，不 forward-fill）。"""
    suspended_days = np.sort(events[events[:, _COL_SUSPENDED] == 1, _COL_DAY].astype(np.int64))
    if suspended_days.size == 0:
        return np.zeros(len(day_ints), dtype=bool)
    return np.isin(day_ints, suspended_days)


def _build(
    codes: Sequence[str],
    days: Sequence[date],
    events_by_code: Mapping[str, np.ndarray],
    config: StFilterConfig,
) -> dict[date, frozenset[str]]:
    day_ints = np.asarray([_to_int(day) for day in days], dtype=np.int64)
    cut_ints = np.asarray(
        [_to_int(day - timedelta(days=config.lookback_days)) for day in days], dtype=np.int64)
    blocked = np.zeros((len(days), len(codes)), dtype=bool)
    for col, code in enumerate(codes):
        events = events_by_code.get(code)
        if events is None or events.size == 0:
            continue
        if config.block_st or config.block_delist_risk or config.block_pause:
            blocked[:, col] |= _restricted_mask(events, day_ints, cut_ints, config)
        if config.block_suspended_same_day:
            blocked[:, col] |= _suspended_mask(events, day_ints)
    code_array = np.asarray(list(codes), dtype=object)
    return {
        day: frozenset(str(code) for code in code_array[~blocked[row]])
        for row, day in enumerate(days)
    }


def build_st_buy_eligible(
    codes: Collection[str],
    start: date,
    end: date,
    config: StFilterConfig,
    *,
    dates: Sequence[date] | None = None,
) -> dict[date, frozenset[str]]:
    """返回 ``{交易日: 当日允许新买入的 code 集合}``。

    ``dates`` 显式给出交易日历（推荐，通常取 preds 的 ``dates``）。缺省时用窗口内
    ``history_status`` 事件日期的并集近似（``history_status`` 是事件表，单只代码的
    日期稀疏，全体请求代码的日期并集通常覆盖全部交易日；生产路径应显式传日历）。
    两种方式都保证**每个返回日都有键**：``buy_eligible_lookup`` 缺键会被策略解释为
    「当日无任何可买标的」，静默清空候选属严重误判。
    """
    if not isinstance(config, StFilterConfig):
        raise TypeError(f"config must be StFilterConfig, got {type(config).__name__}")
    if not isinstance(start, date) or not isinstance(end, date):
        raise TypeError(f"start/end must be datetime.date, got {start!r}/{end!r}")
    start, end = (date(start.year, start.month, start.day),
                  date(end.year, end.month, end.day))
    if end < start:
        raise ValueError(f"end ({end}) 早于 start ({start})")
    path = Path(config.db_path)
    if not path.is_file():
        raise FileNotFoundError(f"status db missing: {path}")
    code_list = sorted({str(code) for code in codes})
    lo = start - timedelta(days=config.lookback_days)
    events_by_code = _load_event_table(path, codes=code_list, lo=lo, hi=end)

    if dates is None:
        event_days: set[int] = set()
        for events in events_by_code.values():
            event_days.update(int(value) for value in events[:, _COL_DAY])
        days = sorted({_to_day(value) for value in event_days
                       if _to_int(start) <= value <= _to_int(end)})
    else:
        days = [day for day in _normalize_dates(dates) if start <= day <= end]
    if not days:
        return {}
    return _build(code_list, days, events_by_code, config)


def build_st_buy_eligible_from_preds(
    pred_cache: Mapping[str, Any],
    config: StFilterConfig,
) -> dict[date, frozenset[str]]:
    """从 preds 缓存（``dates``/``codes``）推断窗口与代码全集后建资格表。"""
    raw_dates = np.unique(np.asarray(pred_cache["dates"]).astype("datetime64[D]"))
    if raw_dates.size == 0:
        raise ValueError("preds 缓存没有日期，无法构建 ST 过滤资格表")
    days = [day.astype(object) for day in raw_dates]
    codes = sorted({str(code) for code in np.asarray(pred_cache["codes"]).astype(str)})
    return build_st_buy_eligible(
        codes, start=days[0], end=days[-1], config=config, dates=days)


def st_filter_summary(
    lookup: Mapping[date, frozenset[str]],
    codes: Collection[str],
    config: StFilterConfig,
) -> dict[str, Any]:
    """汇总拦截规模（写入 ``backtest.json`` 顶层 ``st_filter`` 段）。

    ``block_rate`` 分母是「交易日数 × 请求代码数」。拦截数按**集合差**统计
    （``codes - eligible``），即使调用方传入的 ``lookup`` 覆盖了更大的代码全集，
    也不会出现负数。
    """
    code_set = {str(code) for code in codes}
    n_days = len(lookup)
    blocked = sum(len(code_set - eligible) for eligible in lookup.values())
    total = n_days * len(code_set)
    return {
        "enabled": True,
        "db": config.db_path,
        "lookback_days": int(config.lookback_days),
        "n_days": int(n_days),
        "n_blocked_code_days": int(blocked),
        "block_rate": float(blocked / total) if total else 0.0,
    }
