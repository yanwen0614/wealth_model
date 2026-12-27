"""parquet 读取 / 过滤 / 时间切分与主装配：自 data.dataset 纯移动（T11 零逻辑改动）。

 canonical 位置：parquet IO、is_trading 过滤、start/end 时间过滤与 context warmup、
 scaler 装配与分组建窗均以本模块 `load_and_prepare(dataset, scaler_stats)` 为准；
 data.dataset.ParquetDataset._load_and_prepare 仅做薄委托。
 单向依赖：可 import data.cs_mkt / data.cached_dataset / scaler / schema / labels，
 禁止 import data.dataset（dataset 侧单向导入本模块，防循环）。
 warmup 语义：context 可入窗不可作标签日（valid_starts 过滤 is_context[label_pos]）。
"""
from __future__ import annotations

import os
import pickle
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data.cached_dataset import (
    apply_cache_hit,
    rolling_source_identity,
    save_cache,
    scaler_identity,
)
from data.cached_dataset import (
    cache_key as _cache_key_for,
)
from data.cs_mkt import (
    append_cross_sectional_features,
    compute_cross_sectional_rank,
    compute_market_factors,
    resolve_cs_rank_features,
    resolve_mkt_factor_list,
)
from data.excluded_codes import filter_excluded_codes, load_excluded_codes, resolve_excluded_codes_path
from data.feature_cache import FeatureCache, resolve_cache_root
from data.labels import _future_ret_open_open
from data.rolling_scaler import RollingNormalizationConfig, RollingNormalizer
from data.scaler import PerCodeGroupedScaler, RelativeScaler
from data.schema import G9_OBSERVATION_SOURCE, _default_feature_cols

_G9_OBSERVATION_SOURCE_SET = frozenset(G9_OBSERVATION_SOURCE)


def has_g9_observation_source(feature_cols: list[str]) -> bool:
    """feature 子集是否含任一两融源列（决定 scaler 是否追加 shared g9 mask）。"""
    return any(column in _G9_OBSERVATION_SOURCE_SET for column in feature_cols)


def resolve_precomputed_panel_columns(
    cfg: Any, feature_cols: list[str], all_cols: list[str], *, allow_cs_mkt: bool = True,
) -> tuple[list[str], list[str], bool]:
    """解析可优先消费的上游预计算面板列 `(cs_cols, mkt_cols, use_g9_mask)`。

    判定仅按列名存在性，不假设 parquet schema 版本；整组列必须全部存在才采用，
    缺任一列即整组回退到本地重算，避免半组预计算/半组重算导致同批口径不一致。
    `allow_cs_mkt=False` 时只保留与截面成员无关的 g9 mask。
    """
    cs_cols: list[str] = []
    mkt_cols: list[str] = []
    if allow_cs_mkt and cfg.cs_rank:
        requested = [
            f"cs_{column}"
            for column in resolve_cs_rank_features(feature_cols, cfg.cs_rank_features)
        ]
        if requested and all(column in all_cols for column in requested):
            cs_cols = requested
    if allow_cs_mkt and cfg.mkt_factors:
        requested = resolve_mkt_factor_list(cfg.mkt_factor_list)
        if requested and all(column in all_cols for column in requested):
            mkt_cols = requested
    use_g9_mask = (
        getattr(cfg, "per_code_add_mask", True)
        and has_g9_observation_source(feature_cols)
        and "g9_observed_mask" in all_cols
    )
    return cs_cols, mkt_cols, use_g9_mask


def resolve_feature_cols(pf: pq.ParquetFile, cfg: Any) -> tuple[list[str], list[str]]:
    """解析输入 raw 特征列并校验 parquet schema（原 _load_and_prepare 首段逐行移动）。"""
    all_cols = pf.schema.names
    if cfg.feature_cols is not None:
        feature_cols = list(cfg.feature_cols)
    else:
        feature_cols = _default_feature_cols(all_cols)
    missing = [c for c in feature_cols if c not in all_cols]
    if missing:
        raise ValueError(f"特征列缺失于 parquet: {missing}, 可用列: {all_cols[:10]}...")
    return feature_cols, all_cols


def read_parquet_table(cfg: Any, feature_cols: list[str], all_cols: list[str]) -> pd.DataFrame:
    """一次性读全表并转 pandas（reference 实现；保留作 `read_parquet_streaming` 的对照基准）。"""
    print(f"[ParquetDataset] 读取 parquet: {cfg.parquet_path}")
    read_cols = build_read_cols(cfg, feature_cols, all_cols)
    table = pq.read_table(cfg.parquet_path, columns=read_cols)
    df = table.to_pandas()
    print(f"[ParquetDataset] 原始行数: {len(df):,}, 列数: {len(df.columns)}")
    return df


def allow_precomputed_cs_mkt(cfg: Any, membership: str) -> bool:
    """是否允许消费上游预计算 cs/mkt；past_only_v1 可用开关显式退出。"""
    if membership != PAST_ONLY_CONTEXT_MEMBERSHIP:
        return True
    return bool(getattr(cfg, "use_precomputed_panel", True))


def build_read_cols(cfg: Any, feature_cols: list[str], all_cols: list[str]) -> list[str]:
    """必需列清单（基础列 + 特征列 + 预计算面板列 + 重算 mkt 的额外列，保序去重）。"""
    membership = context_membership_for(cfg)
    # 上游 precomputed 面板整组存在时直接读取；past_only_v1 默认消费，
    # 仅在 use_precomputed_panel=False 时跳过读取、交由本地按本窗口成员重算。
    cs_cols, mkt_cols, use_g9_mask = resolve_precomputed_panel_columns(
        cfg, feature_cols, all_cols,
        allow_cs_mkt=allow_precomputed_cs_mkt(cfg, membership),
    )
    read_cols = ["code", "kline_time", "close", "open", "is_trading"] + feature_cols
    if cfg.mkt_factors and not mkt_cols:
        for extra in ("ma_20", "high", "low", "volume", "TOT_SHARE"):
            if extra in all_cols:
                read_cols.append(extra)
    read_cols.extend(cs_cols)
    read_cols.extend(mkt_cols)
    if use_g9_mask:
        read_cols.append("g9_observed_mask")
    return list(dict.fromkeys(read_cols))


LEGACY_CONTEXT_MEMBERSHIP = "legacy_future_live_v1"
PAST_ONLY_CONTEXT_MEMBERSHIP = "past_only_v1"


def context_membership_for(cfg: Any, *, calendar_mode: str = "supervised",
                           context_membership: str | None = None) -> str:
    """Validate explicit membership; legacy remains reproducible, not leak-free."""
    if calendar_mode not in ("supervised", "label_free"):
        raise ValueError("explicit supported calendar mode required")
    default = PAST_ONLY_CONTEXT_MEMBERSHIP if calendar_mode == "label_free" else LEGACY_CONTEXT_MEMBERSHIP
    mode = getattr(cfg, "context_membership", default)
    if type(mode) is not str or mode not in (LEGACY_CONTEXT_MEMBERSHIP, PAST_ONLY_CONTEXT_MEMBERSHIP):
        raise ValueError("unsupported context_membership")
    if context_membership is not None and context_membership != mode:
        raise ValueError("explicit context membership differs from config")
    if calendar_mode == "label_free" and mode != PAST_ONLY_CONTEXT_MEMBERSHIP:
        raise ValueError("label-free calendar requires past_only_v1")
    if mode == PAST_ONLY_CONTEXT_MEMBERSHIP:
        if cfg.normalize != "relative" or type(cfg.seq_len) is not int or cfg.seq_len != 60:
            raise ValueError("past_only_v1 requires relative/seq60")
        if (getattr(cfg, "cache_enabled", False) or getattr(cfg, "rebuild_cache", False)
                or getattr(cfg, "cache_dir", None) is not None):
            raise ValueError("past_only_v1 does not support dataset caches")
    return mode


def context_limit_for(cfg: Any) -> int:
    """context warmup 行数上限：rolling 且 role!=training 为 max(seq_len-1,251)，否则 max(seq_len-1,1)。"""
    if cfg.normalize == "rolling" and cfg.role != "training":
        return max(cfg.seq_len - 1, 251)
    return max(cfg.seq_len - 1, 1)


def _timestamp_scalar(pf: pq.ParquetFile, value: Any) -> pa.Scalar | None:
    """把日期转成与 `kline_time` 同型的 arrow scalar；非 timestamp 列返回 None（放弃下推）。"""
    field_type = pf.schema_arrow.field("kline_time").type
    if not pa.types.is_timestamp(field_type) or field_type.tz is not None:
        return None
    return pa.scalar(pd.Timestamp(value).to_datetime64(), type=field_type)


def _filter_row_group(pf: pq.ParquetFile, row_group: int, columns: list[str],
                      predicate: pc.Expression | None, *, source_row_offset: int | None = None,
                      decode_report: dict[str, int] | None = None) -> pa.Table:
    """读单个 row group 并按 arrow predicate 过滤（顺序保持文件物理顺序）。"""
    table = pf.read_row_group(row_group, columns=columns)
    if decode_report is not None:
        decode_report.update(row_group=row_group, decoded_bytes=table.nbytes,
                             code_bytes=table.column("code").nbytes, rows=table.num_rows)
    if source_row_offset is not None:
        table = table.append_column("_source_row", pa.array(
            np.arange(source_row_offset, source_row_offset + table.num_rows, dtype=np.int64)))
    if predicate is not None:
        table = table.filter(predicate)
    return table


def read_training_positions(cfg: Any, feature_cols: list[str], all_cols: list[str]) -> pd.DataFrame:
    """Explicit opt-in two-pass reader with physical positions and bounded context.

    Narrow row groups retain at most 59 pre-start rows per code plus in-range
    positions. Wide row groups decode normally, but only selected positions survive.
    Physical source rows remain columns through all filters and date sorting.
    """
    with pq.ParquetFile(cfg.parquet_path) as pf:
        return _read_training_positions(pf, cfg, feature_cols, all_cols)


def _read_training_positions(pf: pq.ParquetFile, cfg: Any, feature_cols: list[str],
                             all_cols: list[str]) -> pd.DataFrame:
    selected = read_training_calendar(pf, cfg)
    return read_training_selected(pf, cfg, feature_cols, all_cols, selected)


def _retain_training_context(frame: pd.DataFrame, cfg: Any, start: pd.Timestamp,
                              pre: dict[str, pd.DataFrame], active: list[pd.DataFrame]) -> None:
    """Own bounded prehistory buffers; RG-local group/sort references die on return."""
    in_range = cast(pd.DataFrame, frame[frame["kline_time"] >= start])
    if len(in_range):
        active.append(in_range)
    for code, part in cast(pd.DataFrame, frame[frame["kline_time"] < start]).groupby("code", sort=False):
        key = str(code)
        merged = pd.concat([pre[key], part]) if key in pre else part
        tail = merged.sort_values("kline_time").tail(context_limit_for(cfg))
        pre[key] = pd.DataFrame({"code": [key]*len(tail), "is_trading": True,
                                 "kline_time": tail["kline_time"].to_numpy(copy=True),
                                 "_source_row": tail["_source_row"].to_numpy(dtype=np.int64, copy=True)})


def read_training_calendar(pf: pq.ParquetFile, cfg: Any, *,
                            decode_reports: list[dict[str, int]] | None = None,
                            stage_guard: Any = None, calendar_mode: str = "supervised",
                            context_membership: str | None = None) -> pd.DataFrame:
    """Narrow calendar only; preserve physical locators and bounded prehistory."""
    membership = context_membership_for(cfg, calendar_mode=calendar_mode, context_membership=context_membership)
    start, end = pd.Timestamp(cfg.start_date), pd.Timestamp(cfg.end_date)
    pre: dict[str, pd.DataFrame] = {}
    active: list[pd.DataFrame] = []
    offset = 0
    for rg in range(pf.metadata.num_row_groups):
        report: dict[str, int] | None = {} if decode_reports is not None else None
        table = _filter_row_group(pf, rg, ["code", "kline_time", "is_trading"],
                                  pc.field("is_trading") == True, source_row_offset=offset, decode_report=report)
        if decode_reports is not None and report is not None:
            decode_reports.append(report)
        offset += pf.metadata.row_group(rg).num_rows
        frame = table.to_pandas()
        del table
        if frame["kline_time"].isna().any() or frame["code"].isna().any():
            raise ValueError("NaT/null source calendar")
        frame = frame[frame["kline_time"] <= end]
        _retain_training_context(frame, cfg, cast(pd.Timestamp, start), pre, active)
        del frame
        if stage_guard is not None:
            stage_guard()
    eligible = pd.concat(active, ignore_index=True) if active else pd.DataFrame(
        {"code": pd.Series(dtype=str), "kline_time": pd.Series(dtype="datetime64[ns]"),
         "is_trading": pd.Series(dtype=bool), "_source_row": pd.Series(dtype=np.int64)})
    live = set(eligible["code"])
    selected = pd.concat([*(v for k, v in pre.items() if membership == PAST_ONLY_CONTEXT_MEMBERSHIP or k in live),
                          eligible], ignore_index=True)
    selected = apply_excluded_codes_filter(cfg, selected)
    selected = apply_time_filter_with_context(selected, cfg, calendar_mode=calendar_mode, context_membership=membership)
    return selected.sort_values(["code", "kline_time"])


def read_training_selected(pf: pq.ParquetFile, cfg: Any, feature_cols: list[str],
                           all_cols: list[str], selected: pd.DataFrame, *,
                           decode_reports: list[dict[str, int]] | None = None,
                           stage_guard: Any = None) -> pd.DataFrame:
    """Decode complete selected RG chunks, take physical rows, release each RG."""
    positions = np.sort(selected["_source_row"].to_numpy(dtype=np.int64))
    pieces: list[pd.DataFrame] = []
    offset = 0
    read_cols = build_read_cols(cfg, feature_cols, all_cols)
    for rg in range(pf.metadata.num_row_groups):
        size = pf.metadata.row_group(rg).num_rows
        local = positions[(positions >= offset) & (positions < offset + size)] - offset
        if len(local):
            report: dict[str, int] | None = {} if decode_reports is not None else None
            table = _filter_row_group(pf, rg, read_cols, None, source_row_offset=offset, decode_report=report)
            taken = table.take(pa.array(local))
            if decode_reports is not None and report is not None:
                report["selected_decoded_bytes"] = taken.nbytes
                decode_reports.append(report)
            pieces.append(taken.to_pandas())
            del taken, table
            if stage_guard is not None:
                stage_guard()
        offset += size
    if not pieces:
        raise ValueError("no filtered source rows")
    wide = pd.concat(pieces, ignore_index=True)
    context_by_row = cast(pd.Series, selected.set_index("_source_row")["_transform_context"])
    wide["_transform_context"] = cast(Any, wide["_source_row"]).map(context_by_row).astype(bool)
    return wide.sort_values(["code", "kline_time"])


def resolve_context_cutoff(pf: pq.ParquetFile, cfg: Any, start: pd.Timestamp | None) -> pd.Timestamp | None:
    """求 context warmup 下推下界：全体 code 在 start 前最后 context_limit 行的最早日期。

    只读 `is_trading/code/kline_time` 三窄列（全表压缩态约 0.5GB 内、解压后分块释放），
    按 (code, kline_time) 排序后对每个 code 取倒数 context_limit 行的最小日期，再取全体
    最小值。读取 `kline_time >= cutoff` 可保证每只 code 的 context 行完整，配合下游
    `apply_time_filter_with_context` 的逐 code 精确 `tail(context_limit)` 得到与全量
    读取逐位相同的 context 行。返回 None 表示无法下推（无 start_date / 非时间列）。
    """
    if start is None:
        return None
    start_scalar = _timestamp_scalar(pf, start)
    if start_scalar is None:
        return None
    limit = context_limit_for(cfg)
    codes: list[np.ndarray] = []
    times: list[np.ndarray] = []
    for row_group in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(row_group, columns=["is_trading", "code", "kline_time"])
        mask = pc.and_(
            pc.equal(table.column("is_trading"), True),
            pc.less(table.column("kline_time"), start_scalar),
        )
        table = table.filter(mask)
        if table.num_rows:
            codes.append(table.column("code").to_numpy(zero_copy_only=False))
            times.append(table.column("kline_time").to_numpy(zero_copy_only=False))
        del table
    if not codes:
        return None
    code_idx = pd.factorize(np.concatenate(codes))[0]
    time_arr = np.concatenate(times)
    order = np.lexsort((time_arr, code_idx))
    sorted_codes = code_idx[order]
    sorted_times = time_arr[order]
    if sorted_codes.size == 0:
        return None
    boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [sorted_codes.size]))
    # 每个 code 取最后 limit 行的窗口起点；行数不足 limit 时整段参与（等价于取最早行）。
    first_in_window = np.maximum(starts, ends - limit)
    cutoff = sorted_times[first_in_window].min()
    return None if pd.isna(cutoff) else pd.Timestamp(cutoff)  # type: ignore[arg-type]


def read_parquet_streaming(cfg: Any, feature_cols: list[str], all_cols: list[str]) -> pd.DataFrame:
    """按 row group 流式读取（内存峰值 ≈ 最终 DataFrame，而非全表解压峰值）。

    与 `read_parquet_table` 的差异只有内存占用：行集合、行序、列序、dtype 完全一致。

    三个手段（按收益排序）：
    1. **row group 逐块读取**：每次只解压一个 row group（约 1M 行）后复制进预分配
       的 numpy 数组，arrow 中间态在 `del table` 后立即释放；避免 `pq.read_table`
       让全表解压态与 pandas 副本同时驻留。
    2. **`is_trading` 箭头级过滤**：在 arrow 表上过滤后再转 numpy，省掉 pandas 全表
       布尔掩码的整份复制。
    3. **`kline_time` 下推**：用 `resolve_context_cutoff` 的全局下界裁掉 start 之前
       用不到的历史（训练全集无 start_date 时自动跳过），`end_date` 同样下推。

    行数需预分配，故先用窄列过一遍拿每块行数与下界，再整列读一遍填充。
    """
    if context_membership_for(cfg) == PAST_ONLY_CONTEXT_MEMBERSHIP:
        return read_training_positions(cfg, feature_cols, all_cols)
    print(f"[ParquetDataset] 读取 parquet（流式）: {cfg.parquet_path}")
    pf = pq.ParquetFile(cfg.parquet_path)
    read_cols = build_read_cols(cfg, feature_cols, all_cols)
    total_rows = pf.metadata.num_rows
    cutoff = resolve_context_cutoff(pf, cfg, pd.to_datetime(cfg.start_date) if cfg.start_date else None)

    predicate: pc.Expression = pc.equal(pc.field("is_trading"), True)
    if cutoff is not None:
        predicate = predicate & (pc.field("kline_time") >= _timestamp_scalar(pf, cutoff))
    if cfg.end_date:
        predicate = predicate & (pc.field("kline_time") <= _timestamp_scalar(pf, cfg.end_date))

    # 第一遍：只读窄列拿每块保留行数（order 与第二遍一致，逐块校验）。
    per_group_rows = [
        _filter_row_group(pf, row_group, ["is_trading", "kline_time"], predicate).num_rows
        for row_group in range(pf.metadata.num_row_groups)
    ]
    kept_rows = int(sum(per_group_rows))
    print(f"[ParquetDataset] 原始行数: {total_rows:,}, 列数: {len(read_cols)}")
    print(f"[ParquetDataset] 流式保留行: {kept_rows:,} (drop {total_rows - kept_rows:,})")
    if cutoff is not None:
        print(f"[ParquetDataset] context 下推下界: {cutoff}")

    # 第二遍：整列读入预分配数组；非 numpy 原生型（tz-aware timestamp / 字符串等）
    # 走 arrow chunk 拼接，最后由 `Table.to_pandas()` 统一转成同 dtype。
    columns: dict[str, Any] = {}
    arrow_columns: dict[str, list[pa.Array]] = {}
    for name in read_cols:
        if name == "code":
            continue
        dtype = _numpy_dtype_for(pf, name)
        if dtype is None:
            arrow_columns[name] = []
        else:
            columns[name] = np.empty(kept_rows, dtype=dtype)
    code_chunks: list[pa.Array] = []
    offset = 0
    for row_group in range(pf.metadata.num_row_groups):
        table = _filter_row_group(pf, row_group, read_cols, predicate)
        expected = per_group_rows[row_group]
        if table.num_rows != expected:
            raise RuntimeError(f"row group {row_group} 计数不一致: {expected} != {table.num_rows}")
        if table.num_rows:
            for name in read_cols:
                if name == "code":
                    continue
                column = table.column(name)
                if name in arrow_columns:
                    arrow_columns[name].append(column.combine_chunks())
                else:
                    columns[name][offset:offset + table.num_rows] = column.to_numpy(zero_copy_only=False)
            code_chunks.append(table.column("code").combine_chunks())
            offset += table.num_rows
        del table
    if offset != kept_rows:
        raise RuntimeError(f"流式读取行数不一致: {offset} != {kept_rows}")
    for name, chunks in arrow_columns.items():
        chunked = pa.chunked_array(chunks, type=pf.schema_arrow.field(name).type)
        del chunks
        columns[name] = _to_pandas_column(chunked)
    columns["code"] = _to_pandas_column(pa.chunked_array(code_chunks, type=pf.schema_arrow.field("code").type))
    del code_chunks
    df = pd.DataFrame(columns, columns=read_cols, copy=False)
    del columns
    print(f"[ParquetDataset] 流式读取完成: {len(df):,} 行")
    return df


def _numpy_dtype_for(pf: pq.ParquetFile, name: str) -> Any:
    """目标 numpy dtype。

    只有 numpy 原生 dtype 才能预分配；pandas 扩展型（tz-aware timestamp、字符串等）
    返回 None，由调用方走 `_stream_column_as_arrow` 兜底路径。
    """
    dtype = pf.schema_arrow.field(name).type.to_pandas_dtype()
    if isinstance(dtype, np.dtype):
        return dtype
    return None


def _to_pandas_column(chunked: pa.ChunkedArray) -> Any:
    """转成与 `Table.to_pandas()` 同 dtype 的 pandas 列（按 pandas 版本自适应 str/tz 等）。"""
    return chunked.to_pandas()


def filter_is_trading(df: pd.DataFrame) -> pd.DataFrame:
    """过滤 is_trading=False 合成行（原 _load_and_prepare 过滤段逐行移动）。"""
    before = len(df)
    df = df[df["is_trading"] == True]
    print(f"[ParquetDataset] 过滤 is_trading False: {before:,} -> {len(df):,} (drop {before - len(df):,})")
    return df


def apply_excluded_codes_filter(cfg: Any, df: pd.DataFrame) -> pd.DataFrame:
    """过滤代码级黑名单（`data/excluded_codes.json`，不碰 parquet 原文件）。

    与 `filter_is_trading` 相邻执行：先剔合成行，再剔“整只股不可用”的代码全部行。
    名单为空时也打印一行可观测日志，便于确认过滤链路确实生效。
    """
    if not getattr(cfg, "exclude_codes", True):
        print("[ParquetDataset] 代码级黑名单过滤已关闭 (exclude_codes=False)")
        return df
    resolved = resolve_excluded_codes_path(getattr(cfg, "excluded_codes_path", None))
    return filter_excluded_codes(df, load_excluded_codes(resolved))


def apply_time_filter_with_context(df: pd.DataFrame, cfg: Any, *, calendar_mode: str = "supervised",
                                    context_membership: str | None = None) -> pd.DataFrame:
    """时间过滤并保留 context warmup 行（原 _load_and_prepare 时间段逐行移动）。

    context 上限：rolling 且 role!=training 为 max(seq_len-1,251)，否则 max(seq_len-1,1)；
    `_transform_context=True` 行可入窗、绝不作标签日（下游 valid_starts 过滤）。

    内存：context 选取只在 `[code, kline_time]` 窄帧上做（同序同语义的 pandas 代码
    路径），再用 `take(positions)` 一次性取行；避免对全列 DataFrame 做
    `sort_values/groupby.tail/isin/concat` 的多次整表复制（原实现峰值约 2 倍表宽）。
    """
    membership = context_membership_for(cfg, calendar_mode=calendar_mode, context_membership=context_membership)
    df["kline_time"] = pd.to_datetime(df["kline_time"])
    if cfg.start_date:
        start = pd.to_datetime(cfg.start_date)
        times = df["kline_time"].to_numpy()
        pre_mask = times < start
        eligible_mask = ~pre_mask
        context_limit = context_limit_for(cfg)
        pre_pos = np.flatnonzero(pre_mask)
        narrow = df.iloc[pre_pos][["code", "kline_time"]]
        narrow.index = pre_pos  # 位置下标，保证 context.index 即原行位置（不依赖 df.index 形态）
        context = (
            narrow.sort_values("kline_time").groupby("code", sort=False).tail(context_limit)
        )
        if membership == LEGACY_CONTEXT_MEMBERSHIP:
            eligible_codes = pd.unique(df.iloc[np.flatnonzero(eligible_mask)]["code"])
            context = context[context["code"].isin(eligible_codes)]
        context_pos = context.index.to_numpy()
        positions = np.concatenate([context_pos, np.flatnonzero(eligible_mask)])
        is_context = np.zeros(len(positions), dtype=bool)
        is_context[: len(context_pos)] = True
        df = df.take(positions).reset_index(drop=True)
        df["_transform_context"] = is_context
    else:
        df["_transform_context"] = False
    if cfg.end_date:
        df = df[df["kline_time"] <= pd.to_datetime(cfg.end_date)]
    print(f"[ParquetDataset] 时间过滤后: {len(df):,} 行, 范围 {df['kline_time'].min()} -> {df['kline_time'].max()}")
    return df


def ensure_scaler(dataset: Any, df: pd.DataFrame, cfg: Any, expected_identity: dict,
                  feature_cols: list[str], scaler_stats: dict | object | None) -> None:
    """装配归一化统计（原 _load_and_prepare 归一化分支逐行移动，含 fit/复用/防泄露红线）。"""
    from data.cached_dataset import _RollingDatasetState

    if cfg.normalize == "per_code":
        dataset.scaler_stats = None
        if scaler_stats is not None:
            if not isinstance(scaler_stats, PerCodeGroupedScaler):
                raise ValueError("外部 scaler_stats 必须是有效的 PerCodeGroupedScaler v3 对象")
            if not scaler_stats.fitted:
                raise ValueError("外部 scaler_stats 未拟合")
            if not scaler_stats.identity_manifest or not scaler_stats.identity_hash:
                raise ValueError("外部 scaler_stats 缺少训练 identity")
            scaler_stats.validate_requested_schema(feature_cols, cfg.per_code_add_mask)
            dataset.scaler_stats = scaler_stats
            print("[ParquetDataset] 使用外部传入的 scaler_stats (per_code)")
            if hasattr(dataset.scaler_stats, "feature_cols_out"):
                dataset.feature_cols_out = dataset.scaler_stats.feature_cols_out
                dataset.num_features = len(dataset.feature_cols_out)
        elif cfg.role == "training" and cfg.scaler_path and os.path.exists(cfg.scaler_path):
            try:
                cached = PerCodeGroupedScaler.load(cfg.scaler_path)
                cached.validate_requested_schema(feature_cols, cfg.per_code_add_mask)
                if cached.identity_hash != PerCodeGroupedScaler.identity_hash_for(expected_identity):
                    raise ValueError("scaler cache identity 不匹配")
                dataset.scaler_stats = cached
                print(f"[ParquetDataset] 复用匹配的 {cfg.scaler_path} PerCodeGroupedScaler")
            except (EOFError, OSError, pickle.UnpicklingError, ValueError) as e:
                print(f"[ParquetDataset] scaler cache 无效 ({e})，将在训练集重拟合")
                dataset.scaler_stats = None
            if dataset.scaler_stats is not None:
                dataset.feature_cols_out = dataset.scaler_stats.feature_cols_out
                dataset.num_features = len(dataset.feature_cols_out)
        if dataset.scaler_stats is None:
            if cfg.role != "training":
                raise ValueError(f"{cfg.role} 数据集必须提供兼容的已拟合训练 scaler")
            print(f"[ParquetDataset] 拟合 PerCodeGroupedScaler (add_mask={cfg.per_code_add_mask}) ...")
            scaler = PerCodeGroupedScaler(add_mask=cfg.per_code_add_mask)
            # 限制 feature_cols 剔除项：return_*/TOT_SHARE/volume/amount/close 已在上层 feature_cols 中剔除
            scaler.fit(df.loc[~df["_transform_context"]], feature_cols)
            scaler.set_identity(expected_identity)
            dataset.scaler_stats = scaler
            dataset.feature_cols_out = scaler.feature_cols_out
            dataset.num_features = len(dataset.feature_cols_out)
            print(f"[ParquetDataset] PerCodeGroupedScaler 拟合完成: {len(dataset.feature_cols)} -> {dataset.num_features} (per-code {len(scaler.per_code_stats)} 股)")
            if cfg.scaler_path:
                scaler.save(cfg.scaler_path)
    elif cfg.normalize == "none":
        dataset.scaler_stats = None
        dataset.feature_cols_out = list(dataset.feature_cols)
        dataset.num_features = len(dataset.feature_cols_out)
    elif cfg.normalize == "rolling":
        normalizer = RollingNormalizer(RollingNormalizationConfig(scope=cfg.rolling_scope))
        source_identity = rolling_source_identity(expected_identity)
        if scaler_stats is None:
            if cfg.role != "training":
                raise ValueError("validation rolling 数据集必须提供训练 rolling identity")
            fallback_scaler = PerCodeGroupedScaler(add_mask=cfg.per_code_add_mask)
            fallback_scaler.fit(df.loc[~df["_transform_context"]], feature_cols)
            fallback_identity = dict(expected_identity)
            fallback_identity["normalize"] = "rolling_fallback_per_code"
            fallback_scaler.set_identity(fallback_identity)
            dataset.scaler_stats = _RollingDatasetState(
                normalizer, source_identity, feature_cols, fallback_scaler
            )
        else:
            if not isinstance(scaler_stats, _RollingDatasetState):
                raise ValueError("外部 scaler_stats 必须是匹配的 rolling identity")
            scaler_stats.validate(source_identity, feature_cols, scope=cfg.rolling_scope)
            dataset.scaler_stats = scaler_stats
        dataset.feature_cols_out = normalizer.output_feature_cols(feature_cols)
        dataset.num_features = len(dataset.feature_cols_out)
        if scaler_stats is None and cfg.scaler_path:
            dataset.scaler_stats.save(cfg.scaler_path)
    elif cfg.normalize == "relative":
        # relative 无 fit / 无落盘 / 无持久 state：scaler_stats 仅是当期确定性变换器。
        scaler = RelativeScaler(feature_cols=feature_cols, add_mask=cfg.per_code_add_mask)
        if scaler_stats is not None:
            if not isinstance(scaler_stats, RelativeScaler):
                raise ValueError("外部 scaler_stats 必须是 RelativeScaler（relative 无持久 state）")
            if list(scaler_stats.feature_cols_out) != list(scaler.feature_cols_out):
                raise ValueError("relative scaler_stats feature schema 不匹配")
        dataset.scaler_stats = scaler
        dataset.feature_cols_out = scaler.feature_cols_out
        dataset.num_features = len(dataset.feature_cols_out)
    else:
        raise ValueError(f"未知 normalize: {cfg.normalize}, 可选 relative/per_code/none/rolling")


def load_and_prepare(dataset: Any, scaler_stats: dict | object | None) -> None:
    """主装配（原 ParquetDataset._load_and_prepare 逐行移动，仅 self→dataset 改名）。

    顺序恒定：特征解析→identity→cache 命中短路→读表→is_trading→时间/context→
    cs_rank/mkt（截断前全市场）→排序→max_codes→scaler 装配→旁路拼接→建窗（见 build_groups）。
    F 列序恒为 [P→R→N→G→mask]+cs+mkt；warmup 不作标签日。
    """
    cfg = dataset.config
    membership = context_membership_for(cfg)
    pf = pq.ParquetFile(cfg.parquet_path)
    feature_cols, _all_cols = resolve_feature_cols(pf, cfg)

    dataset.feature_cols = feature_cols  # 输入 raw 特征列（默认 F=51）
    dataset.feature_cols_out = list(feature_cols)  # 输出特征列（per_code 可能追加 mask）
    dataset.num_features = len(feature_cols)
    # cs_rank 配置在两条路径（缓存命中/未命中）都可用：cs 列名确定性由 feature_cols + 请求派生。
    dataset.cs_rank_features = (
        resolve_cs_rank_features(feature_cols, cfg.cs_rank_features) if cfg.cs_rank else []
    )
    dataset.cs_rank_cols = [f"cs_{column}" for column in dataset.cs_rank_features]
    # 市场因子列名即 `mkt_*` 本身（不再加前缀），不依赖 feature_cols，直接校验已知因子。
    dataset.mkt_factor_features = (
        resolve_mkt_factor_list(cfg.mkt_factor_list) if cfg.mkt_factors else []
    )
    dataset.mkt_factor_cols = list(dataset.mkt_factor_features)
    # 优先消费上游预计算面板列；整组列存在才采用，否则由下方 compute_* 本地重算。
    precomputed_cs_cols, precomputed_mkt_cols, precomputed_g9_mask = resolve_precomputed_panel_columns(
        cfg, feature_cols, _all_cols,
        allow_cs_mkt=allow_precomputed_cs_mkt(cfg, membership),
    )
    dataset.precomputed_cs_cols = precomputed_cs_cols
    dataset.precomputed_mkt_cols = precomputed_mkt_cols
    dataset.precomputed_g9_mask = False  # scaler 装配后确认输出确实含 mask 再启用
    expected_identity = scaler_identity(cfg, pf, feature_cols)
    print(f"[ParquetDataset] 特征列数: {dataset.num_features}, 特征: {feature_cols[:8]}...")

    bins = dataset.bins
    key = _cache_key_for(cfg, bins, expected_identity, feature_cols)
    if cfg.cache_enabled and not cfg.rebuild_cache:
        cache_data = FeatureCache.load(resolve_cache_root(cfg.cache_dir), key)
        if cache_data is not None:
            apply_cache_hit(dataset, cache_data, scaler_stats, expected_identity, feature_cols)
            return

    df = (read_training_positions(cfg, feature_cols, _all_cols)
          if membership == PAST_ONLY_CONTEXT_MEMBERSHIP else read_parquet_streaming(cfg, feature_cols, _all_cols))
    # is_trading 已由流式读取的箭头 predicate 过滤（恒为 True）；此处保留统一日志点。
    df = filter_is_trading(df)
    # 代码级黑名单紧随其后：只剔“整只股不可用”的代码，不读/不改 parquet 原文件。
    df = apply_excluded_codes_filter(cfg, df)
    df = apply_time_filter_with_context(df, cfg, context_membership=membership)

    # 截面 rank：必须在按 code 分组/排序与 max_codes 截断之前，在全体股票（含 context 行）
    # 的逐日截面上计算；否则 rank 只相对被保留的少数股票，语义错误。
    # 上游已按全市场 legacy 成员预计算 cs_* 时直接复用，跳过重算。
    if cfg.cs_rank and not precomputed_cs_cols:
        compute_cross_sectional_rank(df, dataset.cs_rank_features)

    # 市场因子：与 cs_rank 同处（时间过滤后、分组与 max_codes 截断前），全市场逐日计算后广播。
    if cfg.mkt_factors and not precomputed_mkt_cols:
        compute_market_factors(df, dataset.mkt_factor_features)

    # 按 code 分组排序
    df = cast(Any, df).sort_values(["code", "kline_time"]).reset_index(drop=True)

    # 限制调试股票数
    codes = df["code"].unique()
    if cfg.max_codes is not None and len(codes) > cfg.max_codes:
        keep_codes = list(codes[: cfg.max_codes])
        df = df[df["code"].isin(keep_codes)]
        print(f"[ParquetDataset] 限制 max_codes={cfg.max_codes}, 保留 {len(keep_codes)} 只, 行数 {len(df):,}")

    ensure_scaler(dataset, df, cfg, expected_identity, feature_cols, scaler_stats)
    # 预计算 g9 mask 只在 scaler 确实把 mask 追加到输出末尾时才有意义（normalize=none 或
    # feature 子集不含两融源列时没有 mask 位置）。
    dataset.precomputed_g9_mask = bool(
        precomputed_g9_mask and "g9_observed_mask" in dataset.feature_cols_out
    )

    # 截面 rank 列追加在归一化输出（含 mask）之后并旁路归一化：列名与主循环拼接顺序严格一致。
    if dataset.cs_rank_cols:
        dataset.feature_cols_out = list(dataset.feature_cols_out) + list(dataset.cs_rank_cols)
        dataset.num_features = len(dataset.feature_cols_out)

    # 市场因子列追加在 cs 列之后并旁路归一化：最终列序 [归一化输出(含 mask)] + cs + mkt。
    if dataset.mkt_factor_cols:
        dataset.feature_cols_out = list(dataset.feature_cols_out) + list(dataset.mkt_factor_cols)
        dataset.num_features = len(dataset.feature_cols_out)

    print(f"[ParquetDataset] 输出特征列数: {dataset.num_features}, 输出特征: {dataset.feature_cols_out[:8]}...")
    build_groups(dataset, df, cfg, feature_cols)
    # 标签分布统计与缓存落盘（原 _load_and_prepare 尾段逐行移动）。
    if cfg.label_mode == "excess":
        dataset._apply_excess_labels()
    elif cfg.label_mode == "crash_conditioned":
        dataset._apply_crash_conditioned_labels()
    dataset._print_label_stats()
    if cfg.cache_enabled:
        save_cache(dataset, key)


def transform_relative_group(code: str, group: pd.DataFrame, feature_cols: list[str],
                             scaler: RelativeScaler, cs_rank_cols: list[str],
                             mkt_factor_cols: list[str],
                             precomputed_g9_mask: bool = False) -> np.ndarray:
    """Transform one code in the supplied row order; caller supplies chronological rows.

    CS/MKT columns must already describe the full cross-section. This is the
    relative build_groups path without label/window eligibility or group removal.
    When `precomputed_g9_mask` is set, the parquet column replaces the locally
    derived shared mask (same position: last column of the scaler output).
    """
    feat = group[feature_cols].values.astype(np.float64)
    close = group["close"].values.astype(np.float64)
    feat = scaler.transform_code(code, feat, feature_cols, close)
    if precomputed_g9_mask:
        feat[:, -1] = group["g9_observed_mask"].to_numpy(dtype=np.float64)
    feat = append_cross_sectional_features(feat, group, cs_rank_cols, mkt_factor_cols)
    return feat.astype(np.float32)


def build_groups(dataset: Any, df: pd.DataFrame, cfg: Any, feature_cols: list[str],
                 *, capture_contributor: Any = None) -> None:
    """按 code 建分组特征与滑动窗口索引（原 _load_and_prepare 分组段逐行移动）。

    context 保留为窗口 warmup 输入：group/feat/close/open 保留全部行（context 在先），
    用 is_context 保证标签日恒为非 context 的真实交易日。
    """
    from data.cached_dataset import _RollingDatasetState

    dataset.groups: dict[str, dict] = {}
    dataset.index: list[tuple[str, int]] = []  # (code, window_start_pos)
    dataset.rolling_audit: dict[str, int | float] = {
        "total_rows": 0,
        "rolling_values": 0,
        "fallback_values": 0,
        "neutral_fallback_values": 0,
        "passthrough_values": 0,
        "missing_values": 0,
        "constant_iqr_values": 0,
        "fallback_ratio": 0.0,
    }

    total_windows = 0
    skipped_codes = 0
    grouped = df.groupby("code", sort=False)
    # per_code 分支：feat 变换移到循环内按 code 独立处理（_preprocess 已改为 per-code 内部用 close）
    for code, group in grouped:
        code = str(code)
        group = cast(Any, group).sort_values("kline_time")
        # 提取 features 矩阵 [N, num_features_in]
        feat = group[feature_cols].values.astype(np.float64)  # 先 float64 便于处理 NaN
        close = group["close"].values.astype(np.float64)
        open_arr = group["open"].values.astype(np.float64)
        # NaN 填充 + 归一化（per_code / relative 按 code 独立）
        if cfg.normalize == "per_code":
            # per-code：需传入 close 供 P 组 relative
            if isinstance(dataset.scaler_stats, PerCodeGroupedScaler):
                feat = dataset.scaler_stats.transform_code(code, feat, feature_cols, close)
        elif cfg.normalize == "relative":
            if not isinstance(dataset.scaler_stats, RelativeScaler):
                raise ValueError("relative 数据集缺少有效 preprocessing")
            feat = transform_relative_group(
                code, group, feature_cols, dataset.scaler_stats,
                dataset.cs_rank_cols, dataset.mkt_factor_cols,
                precomputed_g9_mask=getattr(dataset, "precomputed_g9_mask", False),
            )
        elif cfg.normalize == "rolling":
            if not isinstance(dataset.scaler_stats, _RollingDatasetState):
                raise ValueError("rolling 数据集缺少有效 preprocessing identity")
            frozen_fallback = dataset.scaler_stats.fallback_scaler.transform_code(
                code, feat, feature_cols, close
            )
            result = dataset.scaler_stats.normalizer.transform_code(
                feat, feature_cols, close, frozen_fallback=frozen_fallback
            )
            feat = result.values
            for key, value in vars(result.audit).items():
                dataset.rolling_audit[key] = int(dataset.rolling_audit[key]) + int(value)
        else:
            feat = dataset._preprocess_features(feat, feature_cols)

        if cfg.normalize != "relative":
            if getattr(dataset, "precomputed_g9_mask", False):
                # scaler 把 shared mask 追加在输出末尾；用上游预计算列覆盖，避免重复计算。
                feat[:, -1] = group["g9_observed_mask"].to_numpy(dtype=np.float64)
            feat = append_cross_sectional_features(
                feat, group, dataset.cs_rank_cols, dataset.mkt_factor_cols,
            )

        # context 保留为窗口 warmup 输入：group/feat/close/open_arr 保留全部行（context 在先），
        # 用 is_context 保证标签日恒为非 context 的真实交易日。
        is_context = group["_transform_context"].to_numpy()
        n = len(group)
        require_labels = getattr(cfg, "require_labels", True)
        # 推理模式只需完整历史窗口；带标签模式还需 horizon 的未来行算标签。
        min_rows = cfg.seq_len + (cfg.horizon + 1 if require_labels else 0)
        if capture_contributor is not None:
            capture_contributor(code, group, _future_ret_open_open(open_arr, cfg.horizon))
        if n < min_rows:
            skipped_codes += 1
            continue

        future_ret = _future_ret_open_open(open_arr, cfg.horizon)

        # 带标签：max_s = n - seq_len - horizon（窗口末行 + horizon 必须存在）
        # 推理：  max_s = n - seq_len + 1     （只要窗口末行存在即可出信号）
        max_s = (n - cfg.seq_len - cfg.horizon) if require_labels else (n - cfg.seq_len + 1)
        if max_s <= 0:
            skipped_codes += 1
            continue

        # 预先过滤 context 标签日；带标签模式额外要求标签非 NaN。
        # 推理模式不因未来标签缺失丢弃样本（标签只用于事后评价）。
        valid_starts = []
        for s in range(max_s):
            label_pos = s + cfg.seq_len - 1
            if is_context[label_pos]:
                continue
            if require_labels and np.isnan(future_ret[label_pos]):
                continue
            valid_starts.append(s)

        # 限制每股最大窗口数（随机采样或截断）。
        # 推理模式（require_labels=False）由 ParquetDataset 保证传入上限为 None，
        # 此处不再静默覆盖调用方值。
        if (cfg.max_windows_per_code is not None
                and len(valid_starts) > cfg.max_windows_per_code):
            # 均匀采样以保留时序覆盖
            idx = np.linspace(0, len(valid_starts) - 1, cfg.max_windows_per_code, dtype=int)
            valid_starts = [valid_starts[i] for i in idx]

        if not valid_starts:
            skipped_codes += 1
            continue

        # 存储该 code 的处理后数据
        # 为节省内存，将特征转为 float32
        feat = feat.astype(np.float32)
        future_ret = future_ret.astype(np.float32)
        # 离散化标签
        discrete = np.digitize(future_ret, dataset.bins).astype(np.int64)  # 0..len(bins)

        dataset.groups[code] = {
            "features": feat,  # [N, num_features_out]
            "future_ret": future_ret,
            "discrete": discrete,
            "kline_time": group["kline_time"].values,
            "n": n,
            "open": open_arr,
            "close": close,
        }
        for s in valid_starts:
            dataset.index.append((code, s))
        total_windows += len(valid_starts)

    print(f"[ParquetDataset] 分组完成: 保留 {len(dataset.groups)} 只股票, 跳过 {skipped_codes} 只 (长度不足/无有效标签)")
    print(f"[ParquetDataset] 总样本数 (窗口): {total_windows:,}")
    if cfg.normalize == "rolling":
        audited = int(dataset.rolling_audit["fallback_values"]) + int(
            dataset.rolling_audit["rolling_values"]
        )
        dataset.rolling_audit["fallback_ratio"] = (
            int(dataset.rolling_audit["fallback_values"]) / audited if audited else 0.0
        )
        print(
            "[ParquetDataset] rolling audit: "
            f"fallback_ratio={dataset.rolling_audit['fallback_ratio']:.6f}, "
            f"fallback={dataset.rolling_audit['fallback_values']}, "
            f"neutral={dataset.rolling_audit['neutral_fallback_values']}, "
            f"rolling={dataset.rolling_audit['rolling_values']}"
        )
    if total_windows == 0:
        raise ValueError("无有效样本，请检查数据过滤条件（is_trading/时间范围/特征列）")


def cli_main(argv: list[str] | None = None) -> None:
    """`python -m data.dataset` 调试入口（原 dataset.__main__ 逐行移动，零逻辑改动）。"""
    import argparse
    from typing import cast as _cast

    import torch
    from torch.utils.data import DataLoader

    from data.scaler import PerCodeGroupedScaler as _PerCodeGroupedScaler

    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="data/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet")
    parser.add_argument("--max_codes", type=int, default=10)
    parser.add_argument(
        "--normalize", type=str, default="relative",
        choices=["relative", "per_code", "none", "rolling"], help="归一化方式",
    )
    parser.add_argument(
        "--rolling_scope", type=str, default="e5",
        choices=["e0", "e1", "e2", "e3", "e4", "e5"], help="rolling 子集范围",
    )
    parser.add_argument("--scaler_path", type=str, default=None, help="scaler 持久化路径")
    parser.add_argument(
        "--label_mode", type=str, default="absolute", choices=["absolute", "excess", "crash_conditioned"],
        help="标签口径：absolute 原始未来收益；excess 截面超额收益；crash_conditioned 崩盘日归零",
    )
    parser.add_argument(
        "--cs_rank", action="store_true",
        help="启用逐日全市场截面 rank 特征（默认关；列 cs_<feature> 追加并旁路归一化）",
    )
    parser.add_argument(
        "--cs_rank_features", nargs="*", default=None,
        help="cs_rank 特征子集；缺省用 data/schema.DEFAULT_CS_RANK_FEATURES 的 16 个独立特征",
    )
    parser.add_argument(
        "--mkt_factors", action="store_true",
        help="启用全市场截面因子（默认关；列 mkt_* 追加在 cs 列之后并旁路归一化）",
    )
    parser.add_argument(
        "--mkt_factor_list", nargs="*", default=None,
        help="市场因子子集；缺省用 data/schema.DEFAULT_MKT_FACTOR_FEATURES 的 11 个因子",
    )
    parser.add_argument(
        "--feature_cols", nargs="*", default=None,
        help="显式特征列子集；缺省按 schema 推导（旧 parquet 缺列时可显式传入可用子集）",
    )
    args = parser.parse_args(argv)

    # 延迟导入门面，避免循环（reader 为被导入方，dataset 门面单向导入本模块）。
    from data.dataset import ParquetDataConfig, ParquetDataset

    print(f"[Test] normalize={args.normalize}, max_codes={args.max_codes}")
    cfg = ParquetDataConfig(
        parquet_path=args.parquet,
        seq_len=60,
        horizon=10,
        batch_size=64,
        num_workers=0,
        max_codes=args.max_codes,
        normalize=args.normalize,
        rolling_scope=args.rolling_scope,
        scaler_path=args.scaler_path,
        label_mode=args.label_mode,
        feature_cols=args.feature_cols,
        cs_rank=args.cs_rank,
        cs_rank_features=args.cs_rank_features,
        mkt_factors=args.mkt_factors,
        mkt_factor_list=args.mkt_factor_list,
    )
    ds = ParquetDataset(cfg)
    print(f"Dataset len: {len(ds)}")
    x, y, y_ret = ds[0]
    print(f"x shape: {x.shape}, y_cls: {y}, y_ret: {y_ret}")
    print(f"features_in: {len(ds.feature_cols)}, features_out: {ds.num_features} (out cols: {ds.feature_cols_out[:5]}... + mask {ds.feature_cols_out[-6:] if len(ds.feature_cols_out)>len(ds.feature_cols) else []})")
    print(f"seq_len: {cfg.seq_len}, num_classes: {len(cfg.bins)+1}")
    scaler = ds.scaler_stats
    if scaler is not None and hasattr(scaler, "per_code_stats"):
        per_code_stats = _cast(Any, scaler).per_code_stats
        print(f"[PerCode Stats] per-code {len(per_code_stats)} 股, mask {getattr(scaler, 'mask_cols', [])}")
        print(f"x stats: mean={x.float().mean().item():.3f} std={x.float().std().item():.3f} min={x.min().item():.3f} max={x.max().item():.3f}")
        print(f"x has_nan: {torch.isnan(x).any().item()}, has_inf: {torch.isinf(x).any().item()}")

    loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
    for bx, by, br in loader:
        print(f"batch x: {bx.shape}, y_cls: {by.shape}, y_ret: {br.shape}, y values: {by}, rets: {br}")
        print(f"batch x mean: {bx.mean().item():.4f}, std: {bx.std().item():.4f}, min: {bx.min().item():.3f}, max: {bx.max().item():.3f}")
        break

    # 测试持久化与复用（仅 per_code；rolling/relative 有独立无状态语义）
    if isinstance(scaler, _PerCodeGroupedScaler) and args.normalize == "per_code":
        import tempfile

        tmp = tempfile.mktemp(suffix="_scaler.pkl")
        scaler.save(tmp)
        print(f"[Persistence] 保存成功: {tmp}")
        cfg_val = ParquetDataConfig(**{**cfg.__dict__, "role": "validation", "scaler_path": None})
        loaded = _PerCodeGroupedScaler.load(tmp)
        ds_val = ParquetDataset(cfg_val, scaler_stats=loaded)
        print(f"[Reuse] 验证集特征数: {ds_val.num_features}, 样本数: {len(ds_val)}，与训练集一致: {ds_val.num_features == ds.num_features}")
        os.remove(tmp)
    print("[Test] 全流程验证通过")


if __name__ == "__main__":
    cli_main()
