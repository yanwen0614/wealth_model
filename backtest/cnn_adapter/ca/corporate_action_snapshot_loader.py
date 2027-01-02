"""兼容 shim：显式重新导出 backtest_core.ext.ashare_ca.ca_core.snapshot_loader。"""

from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import (
    ActionDescriptor,
    Any,
    CorporateActionEvent,
    CorporateActionProvider,
    CorporateActionSnapshot,
    Decimal,
    Mapping,
    MappingProxyType,
    Path,
    annotations,
    dataclass,
    date,
    descriptor_from_row,
    hashlib,
    json,
    load_corporate_action_snapshot,
)

__all__ = [
    "ActionDescriptor", "Any", "CorporateActionEvent", "CorporateActionProvider",
    "CorporateActionSnapshot", "Decimal", "Mapping", "MappingProxyType", "Path", "annotations",
    "dataclass", "date", "descriptor_from_row", "hashlib", "json",
    "load_corporate_action_snapshot",
]
