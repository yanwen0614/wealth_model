"""兼容 shim：显式重新导出 backtest_core.ext.ashare_ca.ashare_io.raw_market_provider。"""

from backtest_core.ext.ashare_ca.ashare_io.raw_market_provider import (
    AShareRawMarketDataProvider,
    CnnRawMarketDataProvider,
    Mapping,
    MarketBar,
    OrderedDict,
    Path,
    RawMarketRecord,
    Sequence,
    annotations,
    date,
    read_raw_market_inputs,
)

__all__ = [
    "AShareRawMarketDataProvider", "CnnRawMarketDataProvider", "Mapping", "MarketBar",
    "OrderedDict", "Path", "RawMarketRecord", "Sequence", "annotations", "date",
    "read_raw_market_inputs",
]
