"""兼容 shim：显式重新导出 backtest_core.ext.ashare_ca.ashare_io.raw_market_inputs。"""

from backtest_core.ext.ashare_ca.ashare_io.raw_market_inputs import (
    KnowledgeState,
    Literal,
    Mapping,
    MarketState,
    OrderedDict,
    Path,
    RawMarketRecord,
    RawMarketWindow,
    ZoneInfo,
    annotations,
    dataclass,
    date,
    datetime,
    deque,
    isfinite,
    isnan,
    normalize_raw_market_frame,
    np,
    os,
    pa,
    pc,
    pd,
    pq,
    read_raw_market_inputs,
    time,
    timedelta,
)

__all__ = [
    "KnowledgeState", "Literal", "Mapping", "MarketState", "OrderedDict", "Path",
    "RawMarketRecord", "RawMarketWindow", "ZoneInfo", "annotations", "dataclass", "date",
    "datetime", "deque", "isfinite", "isnan", "normalize_raw_market_frame", "np", "os", "pa",
    "pc", "pd", "pq", "read_raw_market_inputs", "time", "timedelta",
]
