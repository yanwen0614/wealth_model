"""D0 raw 单账户的权重漂移、集中度与静态调仓机会（只读诊断）。

数据源（全部来自 D0 raw 单账户，端点 NAV 1,332,454.975716）
--------------------------------------------------------
- 逐日持仓：`logs/daily_exposure/daily_positions.parquet`（969 日，9,187 持仓 + 199 未上市）
- 日度资金/暴露：`logs/daily_exposure/daily_exposure.parquet`（971 日，含 cash）
- 成交：`logs/parvalue_v2/continuous/continuous_raw/trades.parquet`
  （PV raw 连续回放，**终值与 D0 逐位一致 diff=0.0**，periods=970）
- 候选池：`logs/parvalue_v2/continuous/continuous_raw/pool_daily.parquet`

不使用 `logs/egroup8_actual/continuous_B0/`（不同 NAV、不同账户路径）。

口径与边界
----------
- ``weight = market_value / nav``；``drift = weight - 0.10``。
- **entry_offset ≠ 入场当天**：取同 code 连续持仓段的**首日**权重偏离，
  并对整段重复引用。因此「entry_offset 超 3pp 占比」是**持仓日占比**，
  与「W1 触发占比」不互斥、不可相减。
- **episode 用连续交易日持仓存在性识别**（不是「相邻记录 ≤20 日」），
  卖光后重买属于新片段。
- **静态调仓名义额**是「按原路径逐日计算」的目标调整额，**同一持续偏离会被
  重复累加**；第一次真实再平衡就会改变后续状态。它**不是** W1 实际新增成交额。
- **93.5% 类可执行率**只做静态筛查（快照有报价 ≠ 下一开盘可成交，
  T 日收盘触发须 T+1 执行，未模拟开盘排板/部分成交）。ST 历史不可得，
  涨跌停按 10% 判定（主板 ST 为 5% 档，可能低估）。

只读：不重跑回测、不改已提交代码。不做因果推断，不做显著性检验。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
POSITIONS = ROOT / "logs" / "daily_exposure" / "daily_positions.parquet"
EXPOSURE = ROOT / "logs" / "daily_exposure" / "daily_exposure.parquet"
PV_RAW = ROOT / "logs" / "parvalue_v2" / "continuous" / "continuous_raw"
TRADES = PV_RAW / "trades.parquet"
POOL = PV_RAW / "pool_daily.parquet"
ACCOUNT = ROOT / "logs" / "walkforward_continuous_fullcalendar" / "continuous_account.json"
KLINE_DIR = Path("Z:/dev/kline/day")
OUT = ROOT / "logs" / "weight_drift"

TARGET = 0.10
DRIFT_THRESHOLD = 0.03
BIG_DRIFT = 0.05
CONCENTRATION = 0.15
LOT = 100
FORWARD_DAYS = 10


def _desc(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=0)),
        "p10": float(np.percentile(v, 10)),
        "p25": float(np.percentile(v, 25)),
        "p50": float(np.percentile(v, 50)),
        "p75": float(np.percentile(v, 75)),
        "p90": float(np.percentile(v, 90)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def load_positions() -> pd.DataFrame:
    frame = pd.read_parquet(POSITIONS)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["code"] = frame["code"].astype(str)
    pos = frame[frame["kind"] == "position"].copy()
    pos["weight"] = pos["market_value"] / pos["nav"]
    pos["drift"] = pos["weight"] - TARGET
    return pos


def build_episodes(pos: pd.DataFrame) -> pd.DataFrame:
    """用连续交易日持仓存在性切片段：同 code 相邻持仓日必须相邻（交易日序列相邻）。

    卖光后短期重买 = 两个片段（不是「间隔 ≤20 日合并」）。
    """
    cal = np.sort(pos["date"].unique())
    idx = {d: i for i, d in enumerate(cal)}
    out = []
    for code, grp in pos.groupby("code", sort=False):
        grp = grp.sort_values("date")
        dates = grp["date"].to_numpy()
        gidx = np.array([idx[d] for d in dates])
        breaks = np.ones(len(gidx), dtype=bool)
        if len(gidx) > 1:
            breaks[1:] = np.diff(gidx) != 1
        ep = np.cumsum(breaks) - 1
        g = grp.copy()
        g["episode"] = [f"{code}#{e}" for e in ep]
        g["is_entry_day"] = breaks
        out.append(g)
    return pd.concat(out, ignore_index=True)


def load_d1_exposure() -> pd.DataFrame:
    de = pd.read_parquet(EXPOSURE)
    de["date"] = pd.to_datetime(de["date"]).dt.normalize()
    return de.sort_values("date").reset_index(drop=True)


def main() -> None:
    account = json.loads(ACCOUNT.read_text(encoding="utf-8"))
    end_nav = float(account["end_state"]["nav"])

    pos = load_positions()
    pos = build_episodes(pos)
    exposure = load_d1_exposure()

    tradable = pos[pos["category"] == "tradable"].copy()
    tradable_days = exposure.set_index("date")

    # ---- A. 权重漂移 ----
    dist_all = _desc(pos["drift"].to_numpy())
    dist_tradable_nav = _desc(tradable["drift"].to_numpy())

    def beyond(frame: pd.DataFrame) -> dict:
        d = frame["drift"].to_numpy()
        n = len(d)
        return {
            "holding_days": int(n),
            "beyond_pos_3pp": int((d > DRIFT_THRESHOLD).sum()),
            "beyond_neg_3pp": int((d < -DRIFT_THRESHOLD).sum()),
            "beyond_abs_3pp": int((np.abs(d) > DRIFT_THRESHOLD).sum()),
            "share_beyond_abs_3pp": float((np.abs(d) > DRIFT_THRESHOLD).mean()),
            "share_beyond_neg_3pp": float((d < -DRIFT_THRESHOLD).mean()),
        }

    # tradable 分母另算
    tr = tradable.merge(
        exposure[["date", "tradable_mv"]], on="date", how="left", validate="many_to_one"
    )
    tr["weight_trad"] = tr["market_value"] / tr["tradable_mv"].replace(0, np.nan)
    tr["drift_trad"] = tr["weight_trad"] - TARGET

    # 每日 max/min/std
    per_day = (
        tradable.groupby("date")["drift"]
        .agg(["max", "min", "std", "count"])
        .reset_index()
        .rename(columns={"std": "weight_std", "count": "n_positions"})
    )
    per_day["any_beyond_3pp"] = (
        tradable.assign(flag=tradable["drift"].abs() > DRIFT_THRESHOLD)
        .groupby("date")["flag"]
        .max()
        .reindex(per_day["date"])
        .to_numpy()
    )

    # ---- A2. 分解（episode 口径，明确不是互斥事件）----
    entry = tradable[tradable["is_entry_day"]].set_index("episode")["drift"]
    tradable["entry_drift"] = tradable["episode"].map(entry)
    tradable["within_drift"] = tradable["drift"] - tradable["entry_drift"]

    # 片段内权重极差（真实持有期内的漂移幅度）
    ranges = (
        tradable.groupby("episode")["weight"]
        .agg(lambda s: float(s.max() - s.min()))
        .rename("weight_range")
    )
    # 只保留长度 >=5 的片段
    lengths = tradable.groupby("episode").size().rename("n_days")
    ep_frame = pd.concat([ranges, lengths], axis=1)
    long_eps = ep_frame[ep_frame["n_days"] >= 5]

    var_total = float(tradable["drift"].var(ddof=0))
    var_entry = float(tradable["entry_drift"].var(ddof=0))
    var_within = float(tradable["within_drift"].var(ddof=0))
    cov_2x = 2 * float(
        np.cov(tradable["entry_drift"], tradable["within_drift"], ddof=0)[0, 1]
    )

    # ---- B. 集中度 ----
    by_day = (
        tradable.groupby("date")["weight"]
        .agg(max_w="max", sum_top3=lambda s: float(s.nlargest(3).sum()), n="size")
        .reset_index()
    )
    counts = (
        exposure.set_index("date")
        .reindex(by_day["date"])[["n_positions", "cash_pct", "nav"]]
        .reset_index()
    )

    # ---- C. 静态调仓机会 ----
    def kline_path(code: str) -> Path:
        return KLINE_DIR / f"{code}.parquet"

    kline_cache: dict[str, pd.DataFrame] = {}

    def bars(code: str) -> pd.DataFrame | None:
        if code not in kline_cache:
            p = kline_path(code)
            if not p.exists():
                kline_cache[code] = pd.DataFrame()
            else:
                k = pd.read_parquet(p)
                k["dt"] = pd.to_datetime(k["kline_time"]).dt.normalize()
                kline_cache[code] = k.sort_values("dt").reset_index(drop=True)
        k = kline_cache[code]
        return k if len(k) else None

    def limit_flags(code: str, date: pd.Timestamp) -> tuple[bool, bool, bool]:
        k = bars(code)
        if k is None:
            return (True, False, False)  # missing
        row = k[k["dt"] == date]
        if row.empty:
            return (True, False, False)
        r = row.iloc[0]
        prev = k[k["dt"] < date]
        if prev.empty:
            return (False, False, False)
        prev_close = float(prev.iloc[-1]["close"])
        if prev_close <= 0:
            return (False, False, False)
        # 涨跌幅档位：创业板 300/301/302、科创板 688 为 20%，其余 10%
        pct = 0.20 if code[:3] in {"300", "301", "302", "688"} else 0.10
        up = float(r["close"]) >= prev_close * (1 + pct) - 1e-6
        down = float(r["close"]) <= prev_close * (1 - pct) + 1e-6
        return (False, bool(up), bool(down))

    rows = []
    for rec in tradable.itertuples(index=False):
        if abs(rec.drift) <= DRIFT_THRESHOLD:
            continue
        missing, up, down = limit_flags(rec.code, rec.date)
        side = "sell" if rec.drift > 0 else "buy"
        blocked = (side == "sell" and down) or (side == "buy" and up)
        target_mv = TARGET * rec.nav
        delta_mv = target_mv - rec.market_value
        price = float(rec.price) if rec.price and rec.price > 0 else np.nan
        delta_shares = abs(delta_mv) / price if np.isfinite(price) else np.nan
        whole_lots = int(delta_shares // LOT) if np.isfinite(delta_shares) else np.nan
        below_lot = bool(np.isfinite(delta_shares) and delta_shares < LOT)
        rows.append(
            {
                "date": rec.date,
                "code": rec.code,
                "episode": rec.episode,
                "category": rec.category,
                "drift": rec.drift,
                "side": side,
                "market_value": rec.market_value,
                "target_mv": target_mv,
                "delta_mv": delta_mv,
                "missing_bar": missing,
                "at_limit_up": up,
                "at_limit_down": down,
                "blocked": blocked,
                "below_one_lot": below_lot,
                "whole_lots": whole_lots,
                "cash_at_date": np.nan,
            }
        )
    opp = pd.DataFrame(rows)
    if len(opp):
        opp["cash_at_date"] = opp["date"].map(tradable_days["cash"])
        opp["executable_static"] = (
            (~opp["missing_bar"]) & (~opp["blocked"]) & (~opp["below_one_lot"])
        )
        opp["cash_sufficient"] = (
            opp["side"].eq("sell") | (opp["cash_at_date"] >= opp["delta_mv"].abs())
        )

    # ---- D. 后续收益（描述性）----
    nav = exposure.set_index("date")["nav"]
    fwd = (nav.shift(-FORWARD_DAYS) / nav - 1).rename("fwd_ret")
    grouped = []
    for label, dates in (
        ("big_drift", per_day.loc[per_day["max"] > BIG_DRIFT, "date"]),
        ("normal", per_day.loc[per_day["max"] <= BIG_DRIFT, "date"]),
    ):
        sub = fwd.reindex(dates).dropna()
        grouped.append({"group": label, "n_days": int(sub.size), "mean_fwd_10d": float(sub.mean())})

    result = {
        "data_source": {
            "positions": str(POSITIONS.relative_to(ROOT)),
            "exposure": str(EXPOSURE.relative_to(ROOT)),
            "trades": str(TRADES.relative_to(ROOT)),
            "account": str(ACCOUNT.relative_to(ROOT)),
            "account_end_nav": end_nav,
            "note": "全部为 D0 raw 单账户；PV raw 连续回放终值与 D0 逐位一致 (diff=0.0)",
        },
        "definitions": {
            "target_weight": TARGET,
            "drift_threshold": DRIFT_THRESHOLD,
            "big_drift": BIG_DRIFT,
            "episode_rule": "同 code 连续交易日持仓存在性；卖光后重买为新片段",
            "entry_offset_semantics": "整段重复引用；超阈值占比不是入场当天占比，与 W1 触发不互斥",
            "rebalance_amount_semantics": "静态按原路径逐日计算；重复累加持续偏离；非 W1 实际新增成交额",
            "executable_semantics": "静态筛查（快照有报价≠下一开盘可成交；T+1 执行未模拟）",
        },
        "A_weight_drift": {
            "n_days": int(exposure["date"].nunique()),
            "n_holding_days": int(len(pos)),
            "n_tradable_holding_days": int(len(tradable)),
            "dist_all": dist_all,
            "dist_tradable_nav_denom": dist_tradable_nav,
            "dist_tradable_tradable_denom": _desc(tr["drift_trad"].to_numpy()),
            "beyond_all": beyond(pos),
            "beyond_tradable_nav_denom": beyond(tradable),
            "beyond_tradable_tradable_denom": beyond(tr.rename(columns={"drift_trad": "drift"})),
            "per_day_any_beyond_3pp": {
                "days": int(len(per_day)),
                "days_any": int(per_day["any_beyond_3pp"].sum()),
                "share": float(per_day["any_beyond_3pp"].mean()),
            },
            "decomposition": {
                "entry_offset": _desc(tradable["entry_drift"].to_numpy()),
                "within_episode_drift": _desc(tradable["within_drift"].to_numpy()),
                "within_range_all_episodes": _desc(ep_frame["weight_range"].to_numpy()),
                "within_range_episodes_ge5d": _desc(long_eps["weight_range"].to_numpy()),
                "episodes_total": int(ep_frame.shape[0]),
                "episodes_ge5d": int(len(long_eps)),
                "variance": {
                    "var_total": var_total,
                    "var_entry": var_entry,
                    "var_within": var_within,
                    "cov_2x": cov_2x,
                    "entry_share": var_entry / var_total if var_total else None,
                    "within_share": var_within / var_total if var_total else None,
                    "residual_check": (var_total - (var_entry + var_within + cov_2x)),
                },
                "caveat": "entry_offset 对整段重复；占比之间不可加/不可相减；不构成 W1 覆盖率的判定",
            },
        },
        "B_concentration": {
            "max_weight": _desc(by_day["max_w"].to_numpy()),
            "top3_sum": _desc(by_day["sum_top3"].to_numpy()),
            "days_max_over_15pct": int((by_day["max_w"] > CONCENTRATION).sum()),
            "days_total": int(len(by_day)),
            "share_days_max_over_15pct": float((by_day["max_w"] > CONCENTRATION).mean()),
            "n_positions_distribution": {
                int(k): v for k, v in by_day["n"].value_counts().sort_index().items()
            },
            "cash_pct_by_n_positions": {
                int(k): float(v)
                for k, v in counts.groupby("n_positions")["cash_pct"].mean().items()
            },
        },
        "C_static_opportunities": {
            "triggered_holding_days": int(len(opp)),
            "triggered_codes": int(opp["code"].nunique()) if len(opp) else 0,
            "missing_bar": int(opp["missing_bar"].sum()) if len(opp) else 0,
            "blocked_by_limit": int(opp["blocked"].sum()) if len(opp) else 0,
            "below_one_lot": int(opp["below_one_lot"].sum()) if len(opp) else 0,
            "executable_static": int(opp["executable_static"].sum()) if len(opp) else 0,
            "share_executable_static": (
                float(opp["executable_static"].mean()) if len(opp) else None
            ),
            "overweight_days": int((opp["side"] == "sell").sum()) if len(opp) else 0,
            "underweight_days": int((opp["side"] == "buy").sum()) if len(opp) else 0,
            "underweight_cash_sufficient": (
                int(((opp["side"] == "buy") & opp["cash_sufficient"]).sum()) if len(opp) else 0
            ),
            "distinct_executable_dates": (
                int(opp.loc[opp["executable_static"], "date"].nunique()) if len(opp) else 0
            ),
            "static_delta_mv_sum": float(opp["delta_mv"].abs().sum()) if len(opp) else 0.0,
            "static_delta_mv_median": float(opp["delta_mv"].abs().median()) if len(opp) else None,
            "static_delta_mv_sum_caveat": (
                "同一持续偏离被逐日重复累加；第一次真实再平衡即改变后续状态；"
                "不是 W1 实际新增成交额，不能与已发生成交额求比当作成本或换手率"
            ),
            "realized_turnover_reference": float(
                pd.read_parquet(TRADES).loc[
                    pd.read_parquet(TRADES)["status"] == "filled", "amount"
                ].sum()
            ),
        },
        "D_descriptive_forward": {
            "groups": grouped,
            "caveat": "同期共变；非预测关系；不做显著性检验",
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnosis_d0.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    per_day.to_parquet(OUT / "per_day_d0.parquet", index=False)
    ep_frame.to_parquet(OUT / "episodes_d0.parquet")
    if len(opp):
        opp.to_parquet(OUT / "static_opportunities_d0.parquet", index=False)
    pd.DataFrame(grouped).to_parquet(OUT / "forward_groups_d0.parquet", index=False)

    # 控制台要点
    print("end_nav", end_nav)
    print("tradable holding days", len(tradable))
    print("beyond abs3pp (tradable, nav denom)", result["A_weight_drift"]["beyond_tradable_nav_denom"])
    print("variance", result["A_weight_drift"]["decomposition"]["variance"])
    print("episodes", result["A_weight_drift"]["decomposition"]["episodes_total"],
          "ge5d", result["A_weight_drift"]["decomposition"]["episodes_ge5d"])
    print("within range all", result["A_weight_drift"]["decomposition"]["within_range_all_episodes"]["p50"])
    print("max weight >15pct days", result["B_concentration"]["days_max_over_15pct"])
    print("static opp", {k: v for k, v in result["C_static_opportunities"].items() if not isinstance(v, str)})
    print("forward", grouped)


if __name__ == "__main__":
    main()
