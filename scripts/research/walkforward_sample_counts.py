"""滚动验证训练样本量实测（dry-run 用，只读窄列，不读特征矩阵）。

用途：半年训练窗样本远少于 expanding，训练前必须回答每折
「有效训练窗口数（下采样前 / 后）、每股平均窗口数、250 上限是否触发」。

口径与 ``data/reader.py`` ``build_groups`` **逐条对齐**（不是上界估计）：
- 只读 ``code/kline_time/open`` 窄列（``is_trading`` 在 arrow 谓词过滤，等价 reader）；
- 时间范围 = ``[context_cutoff, train_end]``，其中 ``context_cutoff`` 由
  ``data.reader.resolve_context_cutoff`` 给出（与生产读取同一下界）；
- ``is_context`` = ``kline_time < train_start`` 的行：可入窗、**不作标签日**；
- 标签 ``future_ret[s+seq_len-1]`` 必须非 NaN（``_future_ret_open_open``，H=horizon）；
- ``max_windows_per_code`` 触发时按 ``np.linspace`` 均匀下采样（与 reader 同式）。

因不参与归一化/特征变换，本模块只需窄列；窗口计数与生产完全一致，训练时会用
``run_identity.json`` 的 ``n_train`` 复核。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data.labels import _future_ret_open_open
from data.reader import _timestamp_scalar, resolve_context_cutoff

__all__ = ["count_windows", "sample_report"]

# §8.1 风险线：下采样后有效训练窗口低于该值，样本量已不足以支撑 52 类 + F=80 模型。
RISK_MIN_WINDOWS = 200_000


def _read_narrow(path: str, train_start: str, train_end: str,
                 seq_len: int) -> pd.DataFrame:
    """读 ``[context_cutoff, train_end]`` 的 code/kline_time/open 窄列（is_trading 已过滤）。"""
    pf = pq.ParquetFile(path)
    cfg = SimpleNamespace(
        start_date=train_start, end_date=train_end, normalize="relative",
        role="training", seq_len=seq_len,
    )
    start_ts = pd.Timestamp(train_start)
    cutoff = resolve_context_cutoff(pf, cfg, start_ts)
    end_scalar = _timestamp_scalar(pf, train_end)
    predicate: pc.Expression = pc.equal(pc.field("is_trading"), True)
    if cutoff is not None:
        predicate = predicate & (pc.field("kline_time") >= _timestamp_scalar(pf, cutoff))
    if end_scalar is not None:
        predicate = predicate & (pc.field("kline_time") <= end_scalar)

    chunks: list[pa.Table] = []
    for row_group in range(pf.metadata.num_row_groups):
        # is_trading 仅用于 arrow 谓词，不进最终 DataFrame。
        table = pf.read_row_group(row_group, columns=["code", "is_trading", "kline_time", "open"])
        table = table.filter(predicate)
        if table.num_rows:
            chunks.append(table.drop(["is_trading"]))
    if not chunks:
        return pd.DataFrame(columns=["code", "kline_time", "open"])
    df = pa.concat_tables(chunks).to_pandas()
    # 与 reader 的排序口径一致（文件本身已按 code,kline_time 物理有序；显式排序以防漂移）。
    return df.sort_values(["code", "kline_time"], kind="stable", ignore_index=True)


def count_windows(path: str, *, train_start: str, train_end: str, seq_len: int,
                  horizon: int, max_windows_per_code: int | None) -> dict[str, Any]:
    """按 reader 口径统计单折训练窗口数（下采样前 / 后）与每股分布。"""
    df = _read_narrow(path, train_start, train_end, seq_len)
    start = pd.Timestamp(train_start)
    before_total = 0
    after_total = 0
    per_code_before: list[int] = []
    per_code_after: list[int] = []
    capped_codes = 0
    skipped_codes = 0
    first_label_day: np.datetime64 | None = None
    last_label_day: np.datetime64 | None = None
    for _code, group in df.groupby("code", sort=False):
        times = group["kline_time"].to_numpy()
        open_arr = group["open"].to_numpy(dtype=np.float64)
        is_context = times < start.to_datetime64()
        n = len(group)
        if n < seq_len + horizon + 1:
            skipped_codes += 1
            continue
        future_ret = _future_ret_open_open(open_arr, horizon)
        max_s = n - seq_len - horizon
        if max_s <= 0:
            skipped_codes += 1
            continue
        # 向量化等价于 reader 的逐个 s 判定：标签位 s+seq_len-1 非 context 且标签非 NaN。
        label_positions = np.arange(max_s) + seq_len - 1
        valid = ~is_context[label_positions] & ~np.isnan(future_ret[label_positions])
        count = int(valid.sum())
        if count == 0:
            skipped_codes += 1
            continue
        label_days = times[label_positions[valid]]
        lo, hi = label_days.min(), label_days.max()
        first_label_day = lo if first_label_day is None else min(first_label_day, lo)
        last_label_day = hi if last_label_day is None else max(last_label_day, hi)
        per_code_before.append(count)
        if max_windows_per_code is not None and count > max_windows_per_code:
            capped_codes += 1
            count = int(max_windows_per_code)
        per_code_after.append(count)
        before_total += per_code_before[-1]
        after_total += count

    codes = len(per_code_before)
    return {
        "train_start": train_start,
        "train_end": train_end,
        "calendar_days": (pd.Timestamp(train_end) - pd.Timestamp(train_start)).days,
        "n_codes": codes,
        "skipped_codes": skipped_codes,
        "windows_before_downsample": before_total,
        "windows_after_downsample": after_total,
        "downsample_cap": max_windows_per_code,
        "downsample_triggered": bool(capped_codes > 0),
        "codes_at_cap": capped_codes,
        "windows_per_code_mean_before": float(np.mean(per_code_before)) if codes else 0.0,
        "windows_per_code_median_before": float(np.median(per_code_before)) if codes else 0.0,
        "windows_per_code_mean_after": float(np.mean(per_code_after)) if codes else 0.0,
        "windows_per_code_min_after": int(min(per_code_after)) if per_code_after else 0,
        # 标签日边界：最早就位标签日必须 ≥ train_start（warmup context 只作输入）。
        "first_label_day": None if first_label_day is None else str(first_label_day)[:10],
        "last_label_day": None if last_label_day is None else str(last_label_day)[:10],
        "risk_low_sample": bool(after_total < RISK_MIN_WINDOWS),
    }


def sample_report(path: str, folds, *, seq_len: int, horizon: int,
                  max_windows_per_code: int | None,
                  comparisons: dict[str, Any] | None = None) -> dict[str, Any]:
    """逐折统计并按 ``comparisons``（协议名→折表）生成对照表。"""
    folds_by_name = {fold.name: fold for fold in folds}
    per_fold: dict[str, Any] = {}
    for name, fold in folds_by_name.items():
        per_fold[name] = count_windows(
            path, train_start=fold.train_start, train_end=fold.train_end,
            seq_len=seq_len, horizon=horizon, max_windows_per_code=max_windows_per_code)
    payload: dict[str, Any] = {
        "parquet": path,
        "seq_len": seq_len,
        "horizon": horizon,
        "max_windows_per_code": max_windows_per_code,
        "risk_min_windows": RISK_MIN_WINDOWS,
        "folds": per_fold,
    }
    if comparisons:
        payload["comparison"] = {
            other_name: {
                name: count_windows(
                    path, train_start=other_fold.train_start,
                    train_end=other_fold.train_end, seq_len=seq_len, horizon=horizon,
                    max_windows_per_code=max_windows_per_code)
                for name, other_fold in {f.name: f for f in other_folds}.items()
            }
            for other_name, other_folds in comparisons.items()
        }
    return payload


def format_table(report: dict[str, Any], label: str) -> str:
    """把 ``sample_report`` 结果排成可读表格。"""
    header = (f"[{label}] {'折':<4} {'训练窗':<25} {'窗口(下采样前)':>14} "
              f"{'窗口(后)':>11} {'每股均值(前)':>12} {'达上限股数':>10} 风险")
    lines = [header, "-" * len(header)]
    for name, row in report["folds"].items():
        window = f"{row['train_start']}~{row['train_end']}"
        lines.append(
            f"[{label}] {name:<4} {window:<25} {row['windows_before_downsample']:>14,} "
            f"{row['windows_after_downsample']:>11,} {row['windows_per_code_mean_before']:>12.1f} "
            f"{row['codes_at_cap']:>10} {'低样本' if row['risk_low_sample'] else 'ok'}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="滚动验证训练样本量实测（不训练、不读特征）")
    p.add_argument("--parquet", required=True)
    p.add_argument("--protocol", choices=("expanding", "half_year"), default="half_year")
    p.add_argument("--fold-set", choices=("d0", "v2"), default="d0",
                   help="折集：d0=历史 D0 折表（默认，配合 --protocol）；"
                        "v2=新一代 10 折（--protocol 决定 expanding 2015-07-01 起 / half_year 半年窗）")
    p.add_argument("--compare", action="store_true", help="同时打印 expanding 对照")
    p.add_argument("--seq_len", type=int, default=60)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--max_windows_per_code", type=int, default=250, help="0=不限")
    p.add_argument("--out", default=None)
    return p


def resolve_folds(fold_set: str, protocol: str = "expanding") -> tuple:
    """按折集 + 协议取折表：``d0`` 走 D0 折表，``v2`` 走 v2 折表（两者都按协议派生）。"""
    from scripts.research.walkforward_folds import folds_for_protocol
    from scripts.research.walkforward_folds_v2 import folds_v2_for_protocol

    return (folds_v2_for_protocol(protocol) if fold_set == "v2"
            else folds_for_protocol(protocol))


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cap = None if not args.max_windows_per_code else int(args.max_windows_per_code)
    folds = resolve_folds(args.fold_set, args.protocol)
    comparisons = None
    if args.compare:
        from scripts.research.walkforward_folds import folds_for_protocol

        comparisons = ({"expanding": folds_for_protocol("expanding")}
                       if args.fold_set == "d0"
                       else {"d0_expanding": folds_for_protocol("expanding")})
    report = sample_report(args.parquet, folds, seq_len=args.seq_len, horizon=args.horizon,
                           max_windows_per_code=cap, comparisons=comparisons)
    report["fold_set"] = args.fold_set
    report["train_protocol"] = "expanding" if args.fold_set == "v2" else args.protocol
    label = args.fold_set if args.fold_set == "v2" else args.protocol
    print(format_table(report, label))
    if comparisons:
        for other_name, payload in report["comparison"].items():
            print()
            print(format_table({"folds": payload}, other_name))
    lows = [name for name, row in report["folds"].items() if row["risk_low_sample"]]
    if lows:
        print(f"\n[WARNING] 低样本折（下采样后 < {RISK_MIN_WINDOWS:,} 窗口）: {lows}")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"样本量报告已保存: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
