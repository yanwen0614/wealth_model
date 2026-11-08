"""面值退市风险过滤（新买入可选性），不改变排名与卖出判定。

定位
----
这是一个**新策略风控代理**（由价格历史推得的可观察风险代理），不是对既有执行
缺陷的修复。它只回答「该股在买入日是否呈现出持续低于面值的价格特征」，
不声称能识别退市原因，也不使用任何最终退市结果回填资格判定。

冻结定义（跑前登记，不得事后按结果调整）
------------------------------------
主口径 ``window_mode="market"``：**20 个市场交易日**窗口（含归属日当天），
用该股在这些交易日中的实际收盘价（``Z:/dev/kline/day`` 的 ``close``，
单位元/股，**原始价非后复权**）统计：

- ``PAR_VALUE_THRESHOLD = 1.0``      面值线（元）
- ``PAR_VALUE_WINDOW = 20``          市场交易日窗口长度
- ``PAR_VALUE_MIN_BELOW = 15``       窗口内收盘 <1 元的天数 >= 15 → ``at_risk``
- ``PAR_VALUE_MIN_OBSERVATIONS = 15`` 窗口内有效收盘 <15 个 → ``unverifiable``

为何只有「计数」一条规则
------------------------
任务书同时提到「20 日中 15 日」与「连续 15 日」。两者不是同一规则，但存在严格
包含：连续 15 日 <1 元必然使 20 日窗口内至少 15 日 <1 元，故「计数 >=15」的
禁止集**包含**「连续 >=15」的禁止集（更保守）。冻结计数规则即已覆盖连续规则，
不再并列实现第二个条件，避免事后挑阈值。

备选口径 ``window_mode="own_rows"``：改用「该股自身最近 20 条有效收盘」而非
市场交易日。两者对停牌股差异极大（如 600766.SH 因连续停牌，市场窗口内仅 5 个
有效观测 → ``unverifiable``；自身行口径则 20 个有效观测 → 计数 5/20 → ``ok``）。
本口径只作为口径敏感性，不取代主口径。

不可判定（有效观测 < ``PAR_VALUE_MIN_OBSERVATIONS``）
--------------------------------------------------
- ``unverifiable_policy="allow"``（**乐观/放行**假设，主口径 A）：
  允许买入，标记 ``par_value_status="unverifiable"``。
- ``unverifiable_policy="deny"``（**保守/禁止**假设，主口径 B）：
  禁止买入，标记 ``par_value_status="unverifiable"``。

放行不是保守：它默认「缺行情 = 无风险」，会系统性放过停牌/退市整理期股票。
禁止也不是免费：它会把正常长期停牌复牌股一并排除。两种口径都必须单列结果，
且都不解除真实交易状态与税务门禁。

语义边界
--------
与 E 组 ``buy_eligible_lookup`` 一致：**只过滤新买入候选**，不强制卖出已有持仓，
不改变当日排名与退出判定（退出仍按 U0 排名 >600）。缺失行不当作「分数最低」，
不加权、不插值、不用未来价格补救。

PIT 边界：每个 (归属日, 代码) 只使用 ``date <= 归属日`` 的收盘价；归属日收盘
在信号时点已知（T+1 开盘成交），因此包含归属日不构成前视。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PAR_VALUE_THRESHOLD = 1.0
PAR_VALUE_WINDOW = 20
PAR_VALUE_MIN_BELOW = 15
PAR_VALUE_MIN_OBSERVATIONS = 15

WINDOW_MODE_MARKET = "market"
WINDOW_MODE_OWN_ROWS = "own_rows"
WINDOW_MODES = (WINDOW_MODE_MARKET, WINDOW_MODE_OWN_ROWS)

UNVERIFIABLE_POLICIES = ("allow", "deny")

STATUS_OK = "ok"
STATUS_AT_RISK = "at_risk"
STATUS_UNVERIFIABLE = "unverifiable"

_REQUIRED_CLOSE_COLUMNS = ("date", "code", "raw_close")


def _as_date_series(values) -> pd.Series:
    return pd.to_datetime(values).dt.normalize()


def _require_columns(frame: pd.DataFrame, columns, name: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} 缺少必需列: {missing}")


def longest_consecutive_true(flags: np.ndarray) -> int:
    """返回布尔序列中最长的连续 True 长度（仅用于报告）。"""
    best = 0
    run = 0
    for flag in flags:
        if flag:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def classify_window(closes: np.ndarray) -> tuple[str, dict]:
    """对单个窗口内的收盘序列给出面值风险状态（含不可判定）。

    ``closes`` 按窗口时间升序；缺失日以 NaN 表示（有效观测计数会排除）。
    """
    series = np.asarray(closes, dtype=float)
    finite = np.isfinite(series)
    valid = int(finite.sum())
    below = finite & (series < PAR_VALUE_THRESHOLD)
    n_below = int(below.sum())
    info = {
        "n_observations": valid,
        "n_below": n_below,
        "max_consecutive_below": longest_consecutive_true(below),
    }
    if valid < PAR_VALUE_MIN_OBSERVATIONS:
        return STATUS_UNVERIFIABLE, info
    if n_below >= PAR_VALUE_MIN_BELOW:
        return STATUS_AT_RISK, info
    return STATUS_OK, info


def _market_window_arrays(
    close_dates: np.ndarray,
    close_values: np.ndarray,
    calendar: np.ndarray,
    day: np.datetime64,
) -> np.ndarray:
    """取该股在「归属日及之前最近 20 个市场交易日」上的收盘序列（缺失为 NaN）。"""
    stop = int(np.searchsorted(calendar, day, side="right"))
    window_days = calendar[max(0, stop - PAR_VALUE_WINDOW):stop]
    if window_days.size == 0:
        return np.zeros(0, dtype=float)
    lo = int(np.searchsorted(close_dates, window_days[0], side="left"))
    hi = int(np.searchsorted(close_dates, window_days[-1], side="right"))
    out = np.full(window_days.size, np.nan, dtype=float)
    if hi > lo:
        present = close_dates[lo:hi]
        pos = np.searchsorted(window_days, present)
        inside = (pos < window_days.size) & (window_days[np.clip(pos, 0, window_days.size - 1)] == present)
        out[pos[inside]] = close_values[lo:hi][inside]
    return out


def _own_rows_window(
    close_dates: np.ndarray,
    close_values: np.ndarray,
    day: np.datetime64,
) -> np.ndarray:
    stop = int(np.searchsorted(close_dates, day, side="right"))
    return close_values[max(0, stop - PAR_VALUE_WINDOW):stop]


def build_par_value_status(
    close_df: pd.DataFrame,
    keys: pd.DataFrame,
    *,
    unverifiable_policy: str = "allow",
    window_mode: str = WINDOW_MODE_MARKET,
    calendar=None,
) -> pd.DataFrame:
    """为每个 (date, code) 计算面值退市风险状态与是否允许新买入。

    参数
    ----
    close_df : DataFrame
        含 ``date`` / ``code`` / ``raw_close``（元，非复权）。可包含晚于 keys 的
        日期——本函数按 key 日期切片，不使用未来行。
    keys : DataFrame
        含 ``date`` / ``code``：需要判定的 (归属日, 代码)。
    unverifiable_policy : {"allow", "deny"}
        有效观测不足时是否允许买入。
    window_mode : {"market", "own_rows"}
        窗口定义；``market`` 需要 ``calendar``。
    calendar : array-like of datetime, optional
        市场交易日序列（升序）。``window_mode="market"`` 时必需。

    返回
    ----
    与 ``keys`` 同序的副本，追加 ``par_value_status`` / ``n_below_20`` /
    ``max_consecutive_below`` / ``n_observations`` / ``par_value_buyable``。
    """
    if unverifiable_policy not in UNVERIFIABLE_POLICIES:
        raise ValueError(
            f"unverifiable_policy must be one of {UNVERIFIABLE_POLICIES}, "
            f"got {unverifiable_policy!r}")
    if window_mode not in WINDOW_MODES:
        raise ValueError(
            f"window_mode must be one of {WINDOW_MODES}, got {window_mode!r}")
    _require_columns(keys, ("date", "code"), "keys")
    _require_columns(close_df, _REQUIRED_CLOSE_COLUMNS, "close_df")

    cal = None
    if window_mode == WINDOW_MODE_MARKET:
        if calendar is None:
            raise ValueError("window_mode='market' 需要显式传入 calendar（交易日序列）")
        cal = np.sort(pd.to_datetime(pd.Series(list(calendar))).dt.normalize().to_numpy())
        if cal.size == 0:
            raise ValueError("calendar 不能为空")

    closes = close_df.loc[:, list(_REQUIRED_CLOSE_COLUMNS)].copy()
    closes["date"] = _as_date_series(closes["date"])
    closes["code"] = closes["code"].astype(str)
    closes["raw_close"] = pd.to_numeric(closes["raw_close"], errors="coerce")
    closes = closes.sort_values(["code", "date"], kind="stable")

    per_code: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code, grp in closes.groupby("code", sort=False):
        per_code[code] = (grp["date"].to_numpy(), grp["raw_close"].to_numpy(dtype=float))

    out = keys.copy()
    out["date"] = _as_date_series(out["date"])
    out["code"] = out["code"].astype(str)

    status = np.empty(len(out), dtype=object)
    n_below = np.zeros(len(out), dtype=int)
    max_consec = np.zeros(len(out), dtype=int)
    n_obs = np.zeros(len(out), dtype=int)

    for pos, (day, code) in enumerate(zip(out["date"].to_numpy(),
                                          out["code"].to_numpy(), strict=True)):
        entry = per_code.get(code)
        if entry is None:
            status[pos] = STATUS_UNVERIFIABLE
            continue
        close_dates, close_values = entry
        if close_dates.size == 0 or close_dates[0] > day:
            status[pos] = STATUS_UNVERIFIABLE
            continue
        if window_mode == WINDOW_MODE_MARKET:
            window = _market_window_arrays(close_dates, close_values, cal, day)
        else:
            window = _own_rows_window(close_dates, close_values, day)
        st, info = classify_window(window)
        status[pos] = st
        n_below[pos] = info["n_below"]
        max_consec[pos] = info["max_consecutive_below"]
        n_obs[pos] = info["n_observations"]

    out["par_value_status"] = status
    out["n_below_20"] = n_below
    out["max_consecutive_below"] = max_consec
    out["n_observations"] = n_obs

    buyable = status != STATUS_AT_RISK
    if unverifiable_policy == "deny":
        buyable = buyable & (status != STATUS_UNVERIFIABLE)
    out["par_value_buyable"] = buyable
    return out


def par_value_buy_lookup(
    status: pd.DataFrame,
    *,
    eligible_col: str | None = None,
) -> dict:
    """面值状态表 → ``buy_eligible_lookup`` 的逐日 frozenset。

    ``eligible_col`` 非 None 时与另一层可选性（如 E 组 ``in_ud``）取交集。
    """
    _require_columns(status, ("date", "code", "par_value_buyable"), "status")
    frame = status
    if eligible_col is not None:
        _require_columns(frame, (eligible_col,), "status")
        mask = frame["par_value_buyable"].astype(bool) & frame[eligible_col].astype(bool)
    else:
        mask = frame["par_value_buyable"].astype(bool)
    usable = frame.loc[mask]
    lookup: dict = {}
    for day, grp in usable.groupby("date", sort=False):
        lookup[pd.Timestamp(day).date()] = frozenset(grp["code"].astype(str))
    return lookup
