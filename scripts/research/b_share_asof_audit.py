"""B 工作包：股本 as-of 因果性审计（真实数据）。

检查项：
1. 现有导出实现（按变动日期生效）在公告日前是否已使用了未来信息。
2. 量化影响：有多少交易日 / 多少股票会拿到"当时未公告"的股本。
3. 给出修复后的正确口径（区分消息可知日与变动生效日）。

不修改生产代码，只做审计与对照。
"""
from __future__ import annotations

import sqlite3

import pandas as pd

DB = "Z:/dev/quant_data_dev.db"


def load_equity(limit_codes: int | None = None) -> pd.DataFrame:
    con = sqlite3.connect(DB)
    q = """
        SELECT 证券代码 AS code, 公告日期, 变动日期, 总股本
        FROM equity_structure
        WHERE 公告日期 IS NOT NULL AND 变动日期 IS NOT NULL AND 总股本 IS NOT NULL
    """
    df = pd.read_sql_query(q, con)
    con.close()
    df["code"] = df["code"].astype(str)
    df["公告日期"] = pd.to_numeric(df["公告日期"], errors="coerce")
    df["变动日期"] = pd.to_numeric(df["变动日期"], errors="coerce")
    df["总股本"] = pd.to_numeric(df["总股本"], errors="coerce")
    df = df.dropna(subset=["公告日期", "变动日期", "总股本"])
    df["公告dt"] = pd.to_datetime(df["公告日期"].astype("int64").astype(str), format="%Y%m%d", errors="coerce")
    df["变动dt"] = pd.to_datetime(df["变动日期"].astype("int64").astype(str), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["公告dt", "变动dt"])
    if limit_codes:
        keep = df["code"].drop_duplicates().head(limit_codes)
        df = df[df["code"].isin(keep)]
    return df


def main() -> int:
    print("=" * 78)
    print("B-lite 股本 as-of 因果性审计（真实数据）")
    print("=" * 78)

    eq = load_equity()
    print(f"\n[0] 读取 equity_structure：{len(eq):,} 条有效记录，{eq['code'].nunique():,} 只股票")

    # --- 1. 公告滞后统计（必须用 datetime 相减，不能用 YYYYMMDD 整数相减）---
    lag = (eq["公告dt"] - eq["变动dt"]).dt.days
    print("\n[1] 公告日期 − 变动日期（天）分布")
    print(f"    公告晚于变动（lag>0）: {(lag > 0).sum():,} / {len(lag):,} = {(lag > 0).mean() * 100:.1f}%")
    print(f"    同日（lag=0）        : {(lag == 0).sum():,}")
    print(f"    公告早于变动（lag<0）: {(lag < 0).sum():,}")
    pos = lag[lag > 0]
    if len(pos):
        print(f"    滞后天数: 中位 {pos.median():.0f}, 均值 {pos.mean():.0f}, p90 {pos.quantile(0.9):.0f}, max {pos.max():.0f}")
        print(f"    滞后 >= 30 天: {(pos >= 30).sum():,} 条")
        print(f"    滞后 >= 90 天: {(pos >= 90).sum():,} 条")

    # --- 2. 现有实现（按变动日）会前视多少 ---
    # 现有实现：在 [变动日, 公告日) 之间使用了新股本
    leaked = eq[(lag > 0)].copy()
    leaked["泄露天数"] = lag[lag > 0]
    print("\n[2] 现有实现（按变动日期生效）的前视暴露")
    print(f"    受影响记录: {len(leaked):,}")
    print(f"    受影响股票: {leaked['code'].nunique():,}")
    print(f"    累计前视日数（股票×天）: {int(leaked['泄露天数'].sum()):,}")
    print(f"    其中滞后 1-2 天: {(leaked['泄露天数'] <= 2).sum():,}")
    print(f"    其中滞后 >= 30 天: {(leaked['泄露天数'] >= 30).sum():,}")
    print("    注意：滞后天数本身不等于影响——长滞后中约一半是股本未变的重复确认。")

    # --- 2b. 三段筛选：真变化 + 幅度 + 滞后 ---
    seq = eq.sort_values(["code", "变动dt", "公告dt"]).copy()  # 稳定排序，同日多条按公告日定序
    seq["prev"] = seq.groupby("code")["总股本"].shift(1)
    seq["changed"] = (seq["总股本"] - seq["prev"]).abs() > 1e-6
    seq["pct"] = seq["总股本"] / seq["prev"] - 1
    seq["lag_days"] = (seq["公告dt"] - seq["变动dt"]).dt.days
    real = seq[seq["changed"] & (seq["lag_days"] > 0)]
    big2 = real[(real["pct"].abs() > 0.05) & (real["lag_days"] > 2)]
    print("\n[2b] 三段筛选（真变化 → |>5%| → 滞后>2天）")
    print(f"    公告滞后（任意）      : {len(leaked):,} 条")
    print(f"    真变化 + 公告滞后      : {len(real):,} 条，{real['code'].nunique():,} 只股票")
    print(f"    实质前视（三条件全满足）: {len(big2):,} 条，{big2['code'].nunique():,} 只股票")
    print(f"    占全部有效记录        : {len(big2) / len(eq) * 100:.1f}%")
    print(f"    累计前视（股票×天）    : {int(big2['lag_days'].sum()):,}")
    if len(big2):
        print(f"    滞后天数 中位 {big2['lag_days'].median():.0f}, max {big2['lag_days'].max():.0f}")

    # --- 3. 按年看实质前视 ---
    print("\n[3] 滞后 >= 30 天的记录按变动年份分布")
    big = leaked[leaked["泄露天数"] >= 30].copy()
    big["年"] = big["变动dt"].dt.year
    by_year = big.groupby("年").size()
    for y, n in by_year.items():
        print(f"    {int(y)}: {n:,} 条")

    # --- 4. 示范：某股票在公告前的股本差异 ---
    print("\n[4] 示例：公告日前后的股本差异")
    sample = leaked[leaked["泄露天数"] >= 30].head(3)
    for _, r in sample.iterrows():
        print(f"    {r['code']}: 变动 {r['变动dt'].date()} → 公告 {r['公告dt'].date()}"
              f"（滞后 {int(r['泄露天数'])} 天），股本 {r['总股本']:,.2f} 万股")
        # 找到该股票在这条之前的股本
        prev = eq[(eq["code"] == r["code"]) & (eq["变动dt"] < r["变动dt"])].sort_values("变动dt")
        if len(prev):
            print(f"        变动前股本: {prev['总股本'].iloc[-1]:,.2f} 万股 "
                  f"> 变化 {r['总股本'] / prev['总股本'].iloc[-1] - 1:+.2%}")

    # --- 5. 正确口径说明 ---
    print("\n[5] 正确口径")
    print("    消息可知日 = max(公告日, 变动日)  ← 保守，两者都满足才可用")
    print("    实际生效日 = 变动日              ← 业务上股本从这天开始变")
    print("    当日可用股本 = 最后一个「消息可知日 <= t」的记录的股本")
    print("    —— 不能简单用 ffill(变动日)，也不能机械用 公告日+1")

    # --- 6. 首值反填检查 ---
    print("\n[6] 首值反填（bfill）暴露")
    first = eq.sort_values("变动dt").groupby("code").first()
    n_bfill = len(first)
    print(f"    每只股票最早记录之前若需 bfill，则 {n_bfill:,} 只股票的最早期被填充")
    print("    现有实现 bfill()：最早变动日之前的交易日使用最早股本")
    print("    风险：上市初期若股本记录缺失，会用未来股本倒推")

    print("\n" + "=" * 78)
    print("结论")
    print("=" * 78)
    print("1. 现有 _shares_as_of_series 按变动日期生效，未使用公告日期 → 存在结构性前视。")
    print("2. 前视规模见 [2b]：滞后不等于影响，长滞后中约一半是股本未变的重复确认；")
    print("3. 修复需按「消息可知日」重建，不能只把变动日换成公告日。")
    print("4. bfill 首值需单独审查，上市初期数据缺失时可能倒推未来股本。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
