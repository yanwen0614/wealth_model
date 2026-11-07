"""E 组股票池 × 分数的评分后处理（纯函数，不依赖回测引擎).

对应 ``docs/research/NEXT_EXPERIMENT_PLAN.md`` §6（C 分支：规模 + 流动性残差，
无行业 dummy）。四组定义：

========  ============  ================
编号      新买入集合    排序
========  ============  ================
B0        U0            原分数 S
E1        UD            原分数 S
E2        U0            残差分数 SR
E3        UD            残差分数 SR
========  ============  ================

职责边界
--------
本模块只做**截面筛选与打分**，产出每个交易日的候选集合与排序键；
不持有账户、不生成订单、不读未来收益。四组共用同一份原模型分数快照，
只在后处理阶段替换「当日新买入可选集合」与「排序依据」。

全部计算按**单日截面**进行：对某个归属日 ``t`` 的输出只依赖 ``t`` 当日及之前
的数据行。调用方按日循环传入当日切片即可保证无跨日泄漏；本模块不做任何
跨日聚合、不保存状态、不使用 ``shift(-n)``。

数据约定（量纲，经本机实测核对）
--------------------------------
- ``market_df`` 的 ``amount`` 为**成交额，单位元**。训练 parquet 与
  ``Z:/dev/kline/day`` 原始文件的 ``amount`` 相差 1e5 倍：训练 parquet 已是元
  （``amount / (close * volume) ≈ 10.98`` 与原始收盘价一致）；原始 kline 文件的
  ``amount`` 是元的 1e5 倍、``volume`` 是股的 100 倍（手 × 100 再放大）。
  本模块只接受**已归一到元**的 ``amount``，不做单位换算，避免双重缩放。
- ``raw_close`` 为**原始价（元/股）**，必须来自 ``Z:/dev/kline/day``；
  训练 parquet 的 ``close`` 是后复权价，直接乘股本会严重高估。
- ``TOT_SHARE`` 单位为**万股**。市值 = ``raw_close × TOT_SHARE × 10000``（元）。
- ``TOT_SHARE`` 须为 PIT 修复版（首条记录前为 NaN，不 bfill）。

退化约定
--------
- 连续协变量（``log`` 市值、``log`` 成交额中位数）在当日截面 MAD=0 时设 0。
- 回归目标 ``exp_ret`` 的 MAD=0 时全部残差为 0，按 ``code`` 升序排列。
- 单只股票截面：无自变量离散度，残差恒为 0。
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = [
    "DEFENSIVE_LISTING_DAYS",
    "DEFENSIVE_MEDIAN_AMOUNT",
    "DEFENSIVE_MIN_OBSERVATIONS",
    "DEFENSIVE_WINDOW_DAYS",
    "DEFENSIVE_EXCLUDE_LOWEST_FRACTION",
    "RIDGE_ALPHA",
    "NORMALIZE_CLIP",
    "build_universe_u0",
    "build_defensive_universe_ud",
    "residualize_scores",
    "rank_within_universe",
]

# ---- §6.1 锁定参数（首轮研究设定，不扫描阈值）----
DEFENSIVE_LISTING_DAYS = 120          # 上市至少 120 个市场交易日
DEFENSIVE_WINDOW_DAYS = 20            # 最近 20 个市场交易日
DEFENSIVE_MIN_OBSERVATIONS = 15       # 其中至少 15 个有效成交观察
DEFENSIVE_MEDIAN_AMOUNT = 1.0e7       # 有效日成交额中位数 >= 1,000 万元（元）
DEFENSIVE_EXCLUDE_LOWEST_FRACTION = 0.20  # 排除当日 U0 中 raw 市值最低 20%
RIDGE_ALPHA = 1.0e-3                  # 固定 ridge 系数，截距不惩罚
NORMALIZE_CLIP = 5.0                  # 连续变量标准化后 clip ±5

_REQUIRED_PREDS_COLUMNS = ("date", "code", "exp_ret")
_REQUIRED_MARKET_COLUMNS = ("date", "code", "raw_close", "tot_share", "amount")


def _require_columns(df: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必需列 {missing}，实际列 {list(df.columns)}")


def _as_date_series(values: pd.Series) -> pd.Series:
    """统一为 ``datetime64[D]`` 精度，避免同一日在不同表示间静默失配。"""
    return pd.to_datetime(values).dt.normalize()


def _normalize_by_median_mad(values: np.ndarray, clip: float) -> np.ndarray:
    """当日截面中位数/MAD 标准化并 clip；MAD=0 或非有限时整列置 0。

    MAD 采用 ``median(|x - median(x)|)``（未乘 1.4826 的原始 MAD），与计划中
    「当日截面中位数/MAD 标准化」的字面口径一致。
    """
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=float)
    center = float(np.median(values[finite]))
    mad = float(np.median(np.abs(values[finite] - center)))
    if not np.isfinite(mad) or mad <= 0.0:
        out = np.zeros_like(values, dtype=float)
        return out
    out = (values - center) / mad
    out = np.clip(out, -clip, clip)
    out[~finite] = 0.0
    return out


def _ridge_ols_residual(target: np.ndarray, design: np.ndarray, alpha: float) -> np.ndarray:
    """含截距、截距不惩罚的 ridge 回归残差。

    ``design`` 不含截距列，内部前置一列 1。惩罚矩阵把截距位置置 0。
    返回 ``target - X @ coef``。
    """
    n = design.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float)
    features = np.column_stack([np.ones(n, dtype=float), design])
    penalty = np.eye(features.shape[1], dtype=float) * alpha
    penalty[0, 0] = 0.0
    gram = features.T @ features + penalty
    try:
        coef = np.linalg.solve(gram, features.T @ target)
    except np.linalg.LinAlgError:
        # 极端退化（理论上不会到达，已对常量列预置 0）：退化为无残差。
        return np.zeros(n, dtype=float)
    return target - features @ coef


def build_universe_u0(preds_df: pd.DataFrame, market_df: pd.DataFrame) -> pd.DataFrame:
    """构造共同研究集合 U0（按单日截面）。

    参数
    ----
    preds_df : DataFrame
        必须含 ``date`` / ``code`` / ``exp_ret``。``exp_ret`` 非有限的行视为
        「预测无效」，不进入 U0。
    market_df : DataFrame
        必须含 ``date`` / ``code`` / ``raw_close`` / ``tot_share`` / ``amount``。
        ``raw_close`` 为原始价（元/股），``tot_share`` 单位万股，
        ``amount`` 为成交额（元）。缺任一协变量（NaN 或非有限）的股票不进入 U0。

    返回
    ----
    DataFrame，一行一个 ``(date, code)``，至少含：

    - ``date`` / ``code`` / ``exp_ret``：原样保留（仅保留进入 U0 的行）
    - ``raw_close`` / ``tot_share`` / ``amount``：协变量
    - ``market_cap``：``raw_close × tot_share × 10000``（元）
    - ``log_market_cap`` / ``log_amount``：回归自变量
    - ``in_u0``：恒为 True（便于与 UD 外连接后区分）
    """
    _require_columns(preds_df, _REQUIRED_PREDS_COLUMNS, "preds_df")
    _require_columns(market_df, _REQUIRED_MARKET_COLUMNS, "market_df")

    preds = preds_df.loc[:, list(_REQUIRED_PREDS_COLUMNS)].copy()
    preds["date"] = _as_date_series(preds["date"])
    preds["code"] = preds["code"].astype(str)
    preds["exp_ret"] = pd.to_numeric(preds["exp_ret"], errors="coerce")
    preds = preds[np.isfinite(preds["exp_ret"].to_numpy(dtype=float))]

    market = market_df.loc[:, list(_REQUIRED_MARKET_COLUMNS)].copy()
    market["date"] = _as_date_series(market["date"])
    market["code"] = market["code"].astype(str)
    for column in ("raw_close", "tot_share", "amount"):
        market[column] = pd.to_numeric(market[column], errors="coerce")

    # raw_close / tot_share 必须为正且有限；amount 允许为 0（当日无成交额）但须有限。
    valid = (
        np.isfinite(market["raw_close"].to_numpy(dtype=float))
        & (market["raw_close"].to_numpy(dtype=float) > 0.0)
        & np.isfinite(market["tot_share"].to_numpy(dtype=float))
        & (market["tot_share"].to_numpy(dtype=float) > 0.0)
        & np.isfinite(market["amount"].to_numpy(dtype=float))
        & (market["amount"].to_numpy(dtype=float) >= 0.0)
    )
    market = market[valid]

    merged = preds.merge(market, on=["date", "code"], how="inner", validate="one_to_one")
    if merged.empty:
        return _empty_u0_frame()

    merged["market_cap"] = (
        merged["raw_close"].to_numpy(dtype=float)
        * merged["tot_share"].to_numpy(dtype=float)
        * 10000.0
    )
    merged = merged[np.isfinite(merged["market_cap"].to_numpy(dtype=float))]
    merged = merged[merged["market_cap"].to_numpy(dtype=float) > 0.0]
    if merged.empty:
        return _empty_u0_frame()

    caps = merged["market_cap"].to_numpy(dtype=float)
    amounts = merged["amount"].to_numpy(dtype=float)
    # log 自变量：amount=0 时用极小正数避免 -inf，并在审计列保留原始值。
    merged["log_market_cap"] = np.log(caps)
    merged["log_amount"] = np.log(np.clip(amounts, 1.0, None))
    merged["in_u0"] = True

    merged = merged.sort_values(["date", "code"], kind="stable").reset_index(drop=True)
    return merged.loc[:, [
        "date", "code", "exp_ret", "raw_close", "tot_share", "amount",
        "market_cap", "log_market_cap", "log_amount", "in_u0",
    ]]


def _empty_u0_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.Series(dtype="datetime64[ns]"),
        "code": pd.Series(dtype="object"),
        "exp_ret": pd.Series(dtype="float64"),
        "raw_close": pd.Series(dtype="float64"),
        "tot_share": pd.Series(dtype="float64"),
        "amount": pd.Series(dtype="float64"),
        "market_cap": pd.Series(dtype="float64"),
        "log_market_cap": pd.Series(dtype="float64"),
        "log_amount": pd.Series(dtype="float64"),
        "in_u0": pd.Series(dtype="bool"),
    })


def build_defensive_universe_ud(
    u0_df: pd.DataFrame,
    market_df: pd.DataFrame,
    listing_days: pd.DataFrame,
) -> pd.DataFrame:
    """在 U0 之上构造防御买入集合 UD（按单日截面）。

    四个条件（全部满足才 ``in_ud=True``）：

    1. 上市至少 ``DEFENSIVE_LISTING_DAYS``（120）个市场交易日；
    2. 截至 ``t`` 的最近 ``DEFENSIVE_WINDOW_DAYS``（20）个市场交易日中，
       至少 ``DEFENSIVE_MIN_OBSERVATIONS``（15）个有效成交观察；
    3. 这些有效日的成交额中位数 ≥ ``DEFENSIVE_MEDIAN_AMOUNT``（1,000 万元）；
    4. 不在当日 U0 中 raw 总市值最低 ``DEFENSIVE_EXCLUDE_LOWEST_FRACTION`` 分位。

    参数
    ----
    u0_df : DataFrame
        ``build_universe_u0`` 的输出。
    market_df : DataFrame
        含 ``date`` / ``code`` / ``amount``（元）。用于统计最近 20 日有效成交观察。
        有效观察 = ``amount`` 有限且 > 0。
    listing_days : DataFrame
        含 ``date`` / ``code`` / ``listing_trade_days``：该股票截至 ``t``
        已上市的市场交易日数（含当日）。调用方负责按交易日历计算；
        本模块不做日历推断，避免与项目日历口径分叉。

    返回
    ----
    ``u0_df`` 的副本，追加：

    - ``listing_trade_days``：截至当日的上市交易日数
    - ``window_observations``：最近 20 个市场交易日中的有效成交观察数
    - ``window_median_amount``：这些有效日的成交额中位数（元）；无观察时为 NaN
    - ``market_cap_percentile``：当日 U0 内 raw 市值分位（0 = 最小）
    - ``excluded_lowest_cap``：是否因市值分位被排除
    - ``in_ud``：四条件全满足
    """
    _require_columns(u0_df, ("date", "code", "market_cap"), "u0_df")
    _require_columns(market_df, ("date", "code", "amount"), "market_df")
    _require_columns(listing_days, ("date", "code", "listing_trade_days"), "listing_days")

    if u0_df.empty:
        out = u0_df.copy()
        for column, dtype in (
            ("listing_trade_days", "float64"),
            ("window_observations", "float64"),
            ("window_median_amount", "float64"),
            ("market_cap_percentile", "float64"),
            ("excluded_lowest_cap", "bool"),
            ("in_ud", "bool"),
        ):
            out[column] = pd.Series(dtype=dtype)
        return out

    out = u0_df.copy()
    out["date"] = _as_date_series(out["date"])
    out["code"] = out["code"].astype(str)

    # ---- 条件 1：上市交易日数 ----
    listing = listing_days.loc[:, ["date", "code", "listing_trade_days"]].copy()
    listing["date"] = _as_date_series(listing["date"])
    listing["code"] = listing["code"].astype(str)
    listing["listing_trade_days"] = pd.to_numeric(
        listing["listing_trade_days"], errors="coerce")
    out = out.merge(listing, on=["date", "code"], how="left", validate="one_to_one")
    cond_listing = out["listing_trade_days"].to_numpy(dtype=float) \
        >= float(DEFENSIVE_LISTING_DAYS)

    # ---- 条件 2/3：最近 20 个市场交易日有效成交观察 ----
    window = _window_liquidity_stats(out, market_df)
    out = out.merge(window, on=["date", "code"], how="left", validate="one_to_one")
    cond_obs = out["window_observations"].to_numpy(dtype=float) \
        >= float(DEFENSIVE_MIN_OBSERVATIONS)
    median_amount = out["window_median_amount"].to_numpy(dtype=float)
    cond_amount = np.isfinite(median_amount) & (
        median_amount >= float(DEFENSIVE_MEDIAN_AMOUNT))

    # ---- 条件 4：排除当日 U0 中 raw 市值最低 20% ----
    out["market_cap_percentile"] = out.groupby("date", sort=False)["market_cap"] \
        .rank(method="average", pct=True)
    out["excluded_lowest_cap"] = out["market_cap_percentile"] <= float(
        DEFENSIVE_EXCLUDE_LOWEST_FRACTION)
    cond_cap = ~out["excluded_lowest_cap"].to_numpy(dtype=bool)

    out["in_ud"] = (cond_listing & cond_obs & cond_amount & cond_cap)
    out = out.sort_values(["date", "code"], kind="stable").reset_index(drop=True)
    return out


def _window_liquidity_stats(u0_df: pd.DataFrame, market_df: pd.DataFrame) -> pd.DataFrame:
    """对 U0 的每个 ``(date, code)``，统计其最近 20 个市场交易日的有效成交观察。

    市场交易日由 ``market_df`` 当日出现的全部日期确定（全市场统一日历），
    这样个别股票停牌不会缩短窗口长度。窗口含当日。
    """
    market = market_df.loc[:, ["date", "code", "amount"]].copy()
    market["date"] = _as_date_series(market["date"])
    market["code"] = market["code"].astype(str)
    market["amount"] = pd.to_numeric(market["amount"], errors="coerce")
    market["is_obs"] = np.isfinite(market["amount"].to_numpy(dtype=float)) \
        & (market["amount"].to_numpy(dtype=float) > 0.0)

    calendar = np.sort(pd.unique(market["date"]))
    day_index = {day: i for i, day in enumerate(calendar)}

    # 只保留 U0 涉及的 (date, code)，避免对全市场做 20 日窗口。
    wanted = u0_df.loc[:, ["date", "code"]].copy()
    wanted["date"] = _as_date_series(wanted["date"])
    wanted["code"] = wanted["code"].astype(str)
    wanted_keys = set(zip(wanted["date"].values, wanted["code"].values))
    wanted_codes = set(wanted["code"].unique())

    subset = market[market["code"].isin(wanted_codes)]
    by_code: dict[str, pd.DataFrame] = {
        code: group.sort_values("date", kind="stable")
        for code, group in subset.groupby("code", sort=False)
    }

    records: list[dict] = []
    for day, code in wanted_keys:
        frame = by_code.get(code)
        if frame is None:
            records.append({"date": day, "code": code, "window_observations": 0.0,
                            "window_median_amount": float("nan")})
            continue
        position = day_index.get(day)
        if position is None:
            records.append({"date": day, "code": code, "window_observations": 0.0,
                            "window_median_amount": float("nan")})
            continue
        start_day = calendar[max(0, position - DEFENSIVE_WINDOW_DAYS + 1)]
        window = frame[(frame["date"] >= start_day) & (frame["date"] <= day)]
        observations = window[window["is_obs"]]
        count = float(len(observations))
        median_amount = float(observations["amount"].median()) if count > 0 else float("nan")
        records.append({"date": day, "code": code, "window_observations": count,
                        "window_median_amount": median_amount})

    stats = pd.DataFrame(
        records, columns=["date", "code", "window_observations", "window_median_amount"])
    stats["date"] = pd.to_datetime(stats["date"]).dt.normalize()
    return stats


def residualize_scores(
    u0_df: pd.DataFrame,
    score_col: str = "exp_ret",
) -> pd.DataFrame:
    """在 U0 当日截面上对原分数做规模/流动性残差化（C 分支，无行业 dummy）。

    回归式（每日截面独立拟合）::

        z(score) = b0 + b1 * z(log_market_cap) + b2 * z(log_amount) + e
        residual_score = e
        z(x) = clip((x - median(x)) / MAD(x), ±5)，MAD=0 时 z≡0

    - ``score_col`` 与两个连续协变量都按当日截面中位数/MAD 标准化；
    - 含截距，截距不惩罚；ridge 系数固定 ``RIDGE_ALPHA = 1e-3``；
    - 目标 MAD=0（当日分数全等）时残差全为 0；
    - 单只股票或无自变量离散度时残差全为 0。

    参数
    ----
    u0_df : DataFrame
        ``build_universe_u0`` 的输出（需含 ``exp_ret`` / ``log_market_cap`` /
        ``log_amount``）。
    score_col : str
        被残差化的分数列名，默认 ``"exp_ret"``。

    返回
    ----
    ``u0_df`` 的副本，追加：

    - ``z_score`` / ``z_log_market_cap`` / ``z_log_amount``：标准化后取值
    - ``residual_score``：截面残差
    - ``residual_rank``：当日按 ``residual_score`` 降序、并列按 ``code`` 升序的名次
    """
    _require_columns(u0_df, ("date", "code", score_col, "log_market_cap", "log_amount"),
                     "u0_df")
    if u0_df.empty:
        out = u0_df.copy()
        for column in ("z_score", "z_log_market_cap", "z_log_amount",
                       "residual_score", "residual_rank"):
            out[column] = pd.Series(dtype="float64")
        return out

    out = u0_df.copy()
    out["date"] = _as_date_series(out["date"])
    out["code"] = out["code"].astype(str)

    z_score = np.zeros(len(out), dtype=float)
    z_cap = np.zeros(len(out), dtype=float)
    z_amount = np.zeros(len(out), dtype=float)
    residual = np.zeros(len(out), dtype=float)

    for _day, positions in out.groupby("date", sort=False).indices.items():
        idx = np.asarray(positions)
        target = out[score_col].to_numpy(dtype=float)[idx]
        cap = out["log_market_cap"].to_numpy(dtype=float)[idx]
        amount = out["log_amount"].to_numpy(dtype=float)[idx]

        zs = _normalize_by_median_mad(target, NORMALIZE_CLIP)
        zc = _normalize_by_median_mad(cap, NORMALIZE_CLIP)
        za = _normalize_by_median_mad(amount, NORMALIZE_CLIP)

        z_score[idx] = zs
        z_cap[idx] = zc
        z_amount[idx] = za

        if len(idx) < 2:
            # 单只股票：无截面离散度，残差恒 0。
            residual[idx] = 0.0
            continue
        if not np.any(zs):
            # 目标 MAD=0 → 全部残差并列（0）。
            residual[idx] = 0.0
            continue
        design = np.column_stack([zc, za])
        residual[idx] = _ridge_ols_residual(zs, design, RIDGE_ALPHA)

    out["z_score"] = z_score
    out["z_log_market_cap"] = z_cap
    out["z_log_amount"] = z_amount
    out["residual_score"] = residual

    out = out.sort_values(["date", "residual_score", "code"],
                          ascending=[True, False, True], kind="stable").reset_index(drop=True)
    out["residual_rank"] = out.groupby("date", sort=False).cumcount() + 1
    out = out.sort_values(["date", "code"], kind="stable").reset_index(drop=True)
    return out


def rank_within_universe(
    frame: pd.DataFrame,
    score_col: str,
    eligible_col: str | None = None,
) -> pd.DataFrame:
    """在给定集合内按分数排名，产出共同排名与「新买入可选」标记。

    交易语义（§6.2）：所有组都先在 **U0** 上产出完整排名（``u0_rank``），
    买入候选取 ``u0_rank <= 100``，卖出用 ``u0_rank > 600``；防御过滤
    （``eligible_col``）**只作用于新买入可选性**，不改变排名，也不强制卖出
    已有持仓。

    参数
    ----
    frame : DataFrame
        含 ``date`` / ``code`` / ``score_col``；通常传入已含 ``in_u0`` / ``in_ud``
        的 U0 表。缺失分数的行不参与排名。
    score_col : str
        排序依据：B0/E1 用 ``"exp_ret"``，E2/E3 用 ``"residual_score"``。
    eligible_col : str | None
        新买入可选列（如 ``"in_ud"``）。``None`` 表示全部 U0 可买（B0/E2）。

    返回
    ----
    副本，追加 ``u0_rank``（当日 U0 内降序、并列按 code 升序）与
    ``buy_eligible``（是否属于该组的新买入集合）。
    """
    _require_columns(frame, ("date", "code", score_col), "frame")
    if eligible_col is not None:
        _require_columns(frame, (eligible_col,), "frame")

    out = frame.copy()
    out["date"] = _as_date_series(out["date"])
    out["code"] = out["code"].astype(str)
    scores = pd.to_numeric(out[score_col], errors="coerce").to_numpy(dtype=float)

    if "in_u0" in out.columns:
        in_u0 = out["in_u0"].astype(bool).to_numpy()
    else:
        in_u0 = np.ones(len(out), dtype=bool)
    ranked_mask = in_u0 & np.isfinite(scores)

    out["u0_rank"] = np.nan
    ranked = out[ranked_mask].copy()
    if not ranked.empty:
        ranked = ranked.sort_values(["date", score_col, "code"],
                                    ascending=[True, False, True], kind="stable")
        ranked["u0_rank"] = ranked.groupby("date", sort=False).cumcount() + 1
        out.loc[ranked.index, "u0_rank"] = ranked["u0_rank"].to_numpy(dtype=float)

    if eligible_col is None:
        out["buy_eligible"] = ranked_mask
    else:
        out["buy_eligible"] = ranked_mask & out[eligible_col].astype(bool).to_numpy()
    out = out.sort_values(["date", "code"], kind="stable").reset_index(drop=True)
    return out
