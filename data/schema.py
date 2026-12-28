"""训练 parquet 的列 schema、特征分组与默认特征选择。"""

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

EXPORT_FACTORS = [
    "return_1d", "return_5d", "return_10d", "return_20d",
    "volatility_5d", "volatility_10d", "volatility_20d",
    "amihud", "volume_ratio_5d", "volume_ratio_10d",
    "ma_5", "ma_10", "ma_20", "ma_60",
    "ema_12", "ema_26", "macd", "dmi", "adx", "sar",
    "boll", "atr", "kelch", "std_5", "std_10", "std_20",
    "trend_duokong", "trend_shortline", "trend_duokong_dev",
    "pe", "pb", "pcf", "ps",
    "revenue_growth", "profit_growth", "revenue_growth_qoq", "profit_growth_qoq",
    "gross_margin", "net_margin", "roe", "roa", "debt_to_equity",
    "margin_balance_ratio", "margin_buy_ratio", "margin_net_buy_ratio",
    "margin_balance_chg_5d", "short_balance_ratio", "short_sell_vol_ratio",
]

BASE_COLUMNS = [
    "code", "kline_time", "open", "high", "low", "close", "volume", "amount",
    "TOT_SHARE", "is_trading",
]

# 分组注册表：组名 -> 有序特征列名（顺序即输出列序契约）。
FEATURE_GROUPS: Mapping[str, tuple[str, ...]] = {
    "P": (
        "open", "high", "low", "close", "ma_5", "ma_10", "ma_20", "ma_60",
        "ema_12", "ema_26", "sar", "trend_duokong", "trend_shortline", "macd",
        "std_5", "std_10", "std_20", "atr",
    ),
    "R": (
        "dmi", "adx", "boll", "kelch", "trend_duokong_dev",
        "volatility_5d", "volatility_10d", "volatility_20d",
        "volume_ratio_5d", "volume_ratio_10d",
        "gross_margin", "net_margin", "roe", "roa", "debt_to_equity", "amihud",
    ),
    "N": (
        "margin_balance_ratio", "margin_buy_ratio", "margin_net_buy_ratio",
        "margin_balance_chg_5d", "short_balance_ratio", "short_sell_vol_ratio",
        "margin_balance_ratio_ts", "margin_buy_ratio_ts", "margin_net_buy_ratio_ts",
        "margin_balance_chg_5d_ts", "short_balance_ratio_ts", "short_sell_vol_ratio_ts",
    ),
    "G": (
        "margin_balance_ratio_raw", "margin_buy_ratio_raw", "margin_net_buy_ratio_raw",
        "margin_balance_chg_5d_raw", "short_balance_ratio_raw", "short_sell_vol_ratio_raw",
    ),
}

# 52 列 = P(18) + R(16) + N(12) + G(6)，顺序即 feature 输出顺序。
APPROVED_RAW_FEATURES: tuple[str, ...] = tuple(
    column for columns in FEATURE_GROUPS.values() for column in columns
)

# 截面 rank（cs_rank）默认特征：研究推荐的 16 个「独立特征」，已剔除 17 个冗余价格水平列
# （open/high/low/close/ma/ema/sar/std/atr 本质同一价格水平变量，截面 rank 前需先 /close-1，暂不纳入）。
# 顺序即输出追加顺序；列名以 `cs_` 前缀追加在归一化输出末尾（旁路归一化）。
DEFAULT_CS_RANK_FEATURES: tuple[str, ...] = (
    "dmi", "adx", "boll", "kelch", "trend_duokong_dev",
    "volatility_5d", "volatility_10d", "volatility_20d",
    "volume_ratio_5d", "volume_ratio_10d", "amihud", "macd",
    "gross_margin", "net_margin", "debt_to_equity", "roe",
)

# 全市场截面因子（mkt_factors）默认列表：每日全股票共享的时间序列，广播到当日所有股票。
# 命名已自带 `mkt_` 前缀，输出时直接作为列名追加（不再加前缀），旁路归一化。
# 共 11 个：上涨占比/站上MA20占比/截面收益标准差/等权市场过去5/10/20日累计收益/
# 市场已实现波动/平均换手/涨停占比/跌停占比/截面偏度。
# 精确公式见 `ParquetDataset._compute_market_factors` docstring。
DEFAULT_MKT_FACTOR_FEATURES: tuple[str, ...] = (
    "mkt_breadth_up",
    "mkt_breadth_ma20",
    "mkt_dispersion",
    "mkt_mom_5d",
    "mkt_mom_10d",
    "mkt_mom_20d",
    "mkt_vol_20d",
    "mkt_turnover",
    "mkt_limit_up",
    "mkt_limit_down",
    "mkt_skew",
)

# 市场因子缺失（早期日期历史窗口不足/所需原始列缺席）时的中性填充：
# 占比类用 0.5（无信息先验），其余（波动/动量/偏度/涨跌停占比/换手）用 0.0。
MKT_FACTOR_NEUTRAL: dict[str, float] = {
    "mkt_breadth_up": 0.5,
    "mkt_breadth_ma20": 0.5,
    "mkt_dispersion": 0.0,
    "mkt_mom_5d": 0.0,
    "mkt_mom_10d": 0.0,
    "mkt_mom_20d": 0.0,
    "mkt_vol_20d": 0.0,
    "mkt_turnover": 0.0,
    "mkt_limit_up": 0.0,
    "mkt_limit_down": 0.0,
    "mkt_skew": 0.0,
}

G9_RAW_FEATURES = (
    "margin_balance_ratio", "margin_buy_ratio", "margin_net_buy_ratio",
    "margin_balance_chg_5d", "short_balance_ratio", "short_sell_vol_ratio",
    "margin_balance_ratio_raw", "margin_buy_ratio_raw", "margin_net_buy_ratio_raw",
    "margin_balance_chg_5d_raw", "short_balance_ratio_raw", "short_sell_vol_ratio_raw",
    "margin_balance_ratio_ts", "margin_buy_ratio_ts", "margin_net_buy_ratio_ts",
    "margin_balance_chg_5d_ts", "short_balance_ratio_ts", "short_sell_vol_ratio_ts",
)
G9_OBSERVATION_SOURCE = G9_RAW_FEATURES
G9_MASK_COLUMNS = ("g9_observed_mask",)
CS_OBSERVED_MASK_COLUMNS = ("cs_observed_mask",)

# 上游 manifest v1.5 预计算面板列（cs_* 16 + mkt_* 11 + g9_observed_mask 1 + cs_observed_mask 1 = 29）。
# cs_observed_mask 是 16 个 cs 源列 finite 占比，仅作质量/掩码诊断，不进入模型输入。
# 这些列由导出端按全市场 legacy 成员口径算好，读取后旁路使用；它们不是 raw 特征，
# 因此不进入 FEATURE_GROUPS/APPROVED_RAW_FEATURES，但必须被认作合法 parquet 列，
# 否则 `_default_feature_cols` 会把它们当 schema drift 告警并排除。
PANEL_CS_RANK_COLUMNS: tuple[str, ...] = tuple(
    f"cs_{column}" for column in DEFAULT_CS_RANK_FEATURES
)
PANEL_MKT_FACTOR_COLUMNS: tuple[str, ...] = DEFAULT_MKT_FACTOR_FEATURES
PANEL_FEATURE_COLUMNS: tuple[str, ...] = (
    *PANEL_CS_RANK_COLUMNS,
    *PANEL_MKT_FACTOR_COLUMNS,
    *G9_MASK_COLUMNS,
    *CS_OBSERVED_MASK_COLUMNS,
)

NORMALIZE_MODES = frozenset({"relative", "per_code", "rolling", "none"})

PROHIBITED_COLUMNS = {
    "code", "kline_time", "is_trading", "return_1d", "return_5d", "return_10d", "return_20d",
    "TOT_SHARE", "volume", "amount", "pe", "pb", "pcf", "ps",
    # vwap 是价格水平类冗余列（与 open/high/low/close 同量纲且高度共线），
    # 上游 61 raw 新增后明确排除，不进入训练特征。
    "vwap",
    "revenue_growth", "profit_growth", "revenue_growth_qoq", "profit_growth_qoq",
}

PREDICTION_CACHE_KEYS = ("exp_ret", "true_ret", "dates", "codes")


def validate_prediction_cache_keys(keys, source: str = "预测缓存") -> None:
    """校验回测/绘图共用的逐样本预测缓存 schema。"""
    missing = [key for key in PREDICTION_CACHE_KEYS if key not in keys]
    if missing:
        raise ValueError(
            f"{source} 缺少必需键 {missing}；旧缓存缺少 codes，请用新版 eval_bins_mapping.py 重建"
        )


def validate_prediction_cache_arrays(arrays: dict, source: str = "预测缓存") -> None:
    """校验预测缓存四个字段存在且逐样本长度一致。"""
    validate_prediction_cache_keys(arrays.keys(), source)
    lengths = {key: len(arrays[key]) for key in PREDICTION_CACHE_KEYS}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{source} 字段长度不一致: {lengths}")


def _default_feature_cols(all_columns: list[str]) -> list[str]:
    """Return the approved ordered raw feature list, rejecting schema drift."""
    missing = [col for col in APPROVED_RAW_FEATURES if col not in all_columns]
    if missing:
        raise ValueError(f"批准特征列缺失于 parquet: {missing}")
    unknown = sorted(
        set(all_columns) - set(APPROVED_RAW_FEATURES) - set(PANEL_FEATURE_COLUMNS) - PROHIBITED_COLUMNS
    )
    if unknown:
        warnings.warn(
            f"未知 parquet 列将被排除: {unknown}; 请更新 whitelist/blacklist 后再纳入训练。",
            UserWarning,
            stacklevel=2,
        )
    return list(APPROVED_RAW_FEATURES)


_COLUMN_TO_GROUP: Mapping[str, str] = {
    column: group for group, columns in FEATURE_GROUPS.items() for column in columns
}


def column_group(column: str) -> str:
    """返回列所属组名（"P"/"R"/"N"/"G"），未知列报错而非静默透传。"""
    try:
        return _COLUMN_TO_GROUP[column]
    except KeyError:
        raise ValueError(f"未知特征列: {column!r}，无法确定其分组") from None


def default_feature_cols(normalize: str) -> list[str]:
    """返回指定归一化模式下的默认特征列（与 FEATURE_GROUPS 顺序一致）。"""
    if normalize not in NORMALIZE_MODES:
        raise ValueError(f"未知归一化模式: {normalize!r}，可选 {sorted(NORMALIZE_MODES)}")
    return list(APPROVED_RAW_FEATURES)


def g9_observed_mask(frame: "pd.DataFrame") -> "np.ndarray":
    """对 G9_OBSERVATION_SOURCE 各列取 finite 后逐行 OR，返回 float32 [N] ∈ {0,1}。"""
    missing = [column for column in G9_OBSERVATION_SOURCE if column not in frame.columns]
    if missing:
        raise ValueError(f"G9 观测列缺失: {missing}")
    observed = np.zeros(len(frame), dtype=bool)
    for column in G9_OBSERVATION_SOURCE:
        observed |= np.isfinite(np.asarray(frame[column], dtype=np.float64))
    return observed.astype(np.float32)
