"""Explicit narrow source inventories; no features, training receipt or resume.

Identity covers source metadata/footer and the selected calendar, not all source
content or PIT truth. Every loaded inventory owns immutable payload bytes.
Logical IO counts returned read bytes; decoded bytes are Arrow Table.nbytes before
synthetic locators. Neither quantity is OS physical IO or a hard RSS proof.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass, replace
from math import prod
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data import reader
from data.training_binding import FrozenArray


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def explicit(path: str | Path) -> Path:
    if not str(path) or re.search(r"[*?\[\]]|(?:^|[^a-z0-9])latest(?:$|[^a-z0-9])", str(path), re.I):
        raise ValueError("explicit path required; no latest or glob")
    return Path(path).resolve()


def own_array(array: FrozenArray, dtype: str, shape: tuple[int, ...]) -> FrozenArray:
    """Exact immutable schema and byte ownership, shared by inventory and store."""
    if type(array) is not FrozenArray:
        raise TypeError("array must be FrozenArray")
    if (type(array.dtype) is not str or array.dtype != dtype or type(array.shape) is not tuple
            or any(type(size) is not int for size in array.shape) or array.shape != shape):
        raise ValueError("array dtype/shape differs from schema")
    if type(array.data) not in (bytes, bytearray, memoryview):
        raise TypeError("payload must be bytes or a supported byte buffer")
    data = array.data if type(array.data) is bytes else bytes(array.data)
    if len(data) != prod(shape) * np.dtype(dtype).itemsize:
        raise ValueError("payload length differs from schema")
    return array if type(array.data) is bytes else replace(array, data=data)


def config_snapshot(cfg: Any) -> tuple[str, str]:
    values = asdict(cfg) if is_dataclass(cfg) and not isinstance(cfg, type) else dict(vars(cfg))
    membership = reader.context_membership_for(cfg)
    if membership == reader.LEGACY_CONTEXT_MEMBERSHIP:
        values.pop("context_membership", None)
    else:
        values["context_membership"] = membership
    for key in ("loader", "excess_universe", "y_ret_clip", "excluded_codes_digest",
                "binding_schema", "supervised_train_bounds", "split_bounds", "source_inventory_schema"):
        values.pop(key, None)
    values["parquet_path"] = str(explicit(values["parquet_path"]))
    for key in ("start_date", "end_date"):
        value = values.get(key)
        if not isinstance(value, str) or pd.Timestamp(value).strftime("%Y-%m-%d") != value:
            raise ValueError("explicit daily training dates required")
    required = {"seq_len": 60, "horizon": 10, "normalize": "relative",
                "label_mode": "excess", "filter_is_trading": True, "max_codes": None,
                "max_windows_per_code": None, "require_labels": True}
    if (values.get("role") not in ("training", "validation")
            or any(values.get(k) != v for k, v in required.items()) or values["start_date"] > values["end_date"]):
        raise ValueError("unsupported inventory configuration")
    if values["exclude_codes"]:
        path = explicit(reader.resolve_excluded_codes_path(values["excluded_codes_path"]))
        values.update(excluded_codes_path=str(path), excluded_codes_digest=hashlib.sha256(path.read_bytes()).hexdigest())
    return json.dumps(values, sort_keys=True), digest(values)


@dataclass(frozen=True)
class LabelFreeInventoryConfig:
    """Calendar/projection configuration with no supervised role or label contract."""
    parquet_path: str | Path
    start_date: str
    end_date: str
    exclude_codes: bool = False
    excluded_codes_path: str | Path | None = None
    normalize: str = "relative"
    seq_len: int = 60
    filter_is_trading: bool = True
    max_codes: None = None
    max_windows_per_code: None = None
    cs_rank: bool = True
    mkt_factors: bool = True
    calendar_mode: str = "label_free"
    config_schema: str = "label_free_inventory_config_v1"

    @property
    def context_membership(self) -> str:
        # Fixed semantics; no extra serialized field in the label-free v1 format.
        return reader.PAST_ONLY_CONTEXT_MEMBERSHIP


def label_free_config_snapshot(cfg: Any) -> tuple[str, str]:
    values = asdict(cfg) if type(cfg) is LabelFreeInventoryConfig else dict(vars(cfg))
    values.pop("excluded_codes_digest", None)
    names = set(LabelFreeInventoryConfig.__dataclass_fields__)
    if set(values) != names:
        raise ValueError("label-free config field layout differs")
    values["parquet_path"] = str(explicit(values["parquet_path"]))
    for key in ("start_date", "end_date"):
        value = values[key]
        if type(value) is not str or pd.Timestamp(value).strftime("%Y-%m-%d") != value:
            raise ValueError("explicit daily label-free dates required")
    required = {"normalize": "relative", "seq_len": 60, "filter_is_trading": True,
                "max_codes": None, "max_windows_per_code": None, "cs_rank": True,
                "mkt_factors": True, "calendar_mode": "label_free",
                "config_schema": "label_free_inventory_config_v1"}
    if any(type(values[k]) is not type(v) or values[k] != v for k, v in required.items()):
        raise ValueError("unsupported label-free inventory configuration")
    if values["start_date"] > values["end_date"] or type(values["exclude_codes"]) is not bool:
        raise ValueError("invalid label-free interval/exclusion flag")
    if values["excluded_codes_path"] is not None:
        values["excluded_codes_path"] = str(explicit(values["excluded_codes_path"]))
    if values["exclude_codes"]:
        path = explicit(reader.resolve_excluded_codes_path(values["excluded_codes_path"]))
        values.update(excluded_codes_path=str(path), excluded_codes_digest=hashlib.sha256(path.read_bytes()).hexdigest())
    return json.dumps(values, sort_keys=True), digest(values)


@dataclass(frozen=True)
class InventoryLimits:
    max_compressed_bytes: int = 128 * 1024**2
    max_peak_bytes: int = 1024**3
    max_artifact_bytes: int = 64 * 1024**2


class LogicalReader(io.RawIOBase):
    """Count bytes returned by Python read calls; this is not OS physical IO."""
    def __init__(self, path: Path, byte_limit: int = 64*1024**2):
        self.stream = path.open("rb", buffering=0)
        self.logical_bytes = 0
        self.byte_limit = byte_limit

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        return self.stream.seek(offset, whence)

    def tell(self):
        return self.stream.tell()

    def read(self, size=-1):
        requested = size if size >= 0 else max(0, os.fstat(self.stream.fileno()).st_size-self.tell())
        if self.logical_bytes + requested > self.byte_limit:
            raise ValueError("logical source IO reservation exceeded before read")
        data = self.stream.read(size)
        if data is None:
            raise OSError("source read unavailable")
        self.logical_bytes += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        self.stream.close()
        super().close()


@dataclass(frozen=True)
class ProcessMemoryUsage:
    current_working_set_bytes: int
    peak_working_set_bytes: int
    measurement: str


def process_memory_usage() -> ProcessMemoryUsage:
    """Return distinct current/peak resident measurements or fail explicitly."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        *((name, ctypes.c_size_t) for name in (
                            "peak", "working", "paged_peak", "paged", "nonpaged_peak",
                            "nonpaged", "pagefile", "pagefile_peak"))]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        api = ctypes.WinDLL("psapi", use_last_error=True)
        api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("current/peak working-set measurement unavailable")
        return ProcessMemoryUsage(int(counters.working), int(counters.peak),
                                  "windows_PROCESS_MEMORY_COUNTERS_working_and_peak")
    if sys.platform.startswith("linux"):
        statm = Path("/proc/self/statm").read_text(encoding="ascii").split()
        if len(statm) < 2:
            raise OSError("Linux current working-set measurement unavailable")
        import resource
        current = int(statm[1]) * int(os.sysconf("SC_PAGE_SIZE"))
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        return ProcessMemoryUsage(current, peak, "linux_proc_statm_resident_and_ru_maxrss")
    raise NotImplementedError(f"current working-set measurement unsupported on {sys.platform}")


def peak_rss() -> int:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        *((name, ctypes.c_size_t) for name in (
                            "peak", "working", "paged_peak", "paged", "nonpaged_peak",
                            "nonpaged", "pagefile", "pagefile_peak"))]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        api = ctypes.WinDLL("psapi", use_last_error=True)
        api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("RSS UNKNOWN")
        return int(counters.peak)
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def current_rss() -> int:
    """Return current resident working set; never substitute lifetime peak."""
    return process_memory_usage().current_working_set_bytes


def source_identity(path: Path, stream: LogicalReader, pf: pq.ParquetFile) -> str:
    stat = path.stat()
    held = os.fstat(stream.stream.fileno())
    if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
            held.st_dev, held.st_ino, held.st_size, held.st_mtime_ns):
        raise ValueError("source path/held file identity differs")
    position = stream.tell()
    stream.seek(-8, 2)
    tail = stream.read(8)
    if len(tail) != 8 or tail[4:] != b"PAR1":
        raise ValueError("invalid parquet footer")
    footer_size = int.from_bytes(tail[:4], "little") + 8
    if footer_size > 8*1024**2 or footer_size > stat.st_size:
        raise ValueError("metadata footer exceeds supported reservation")
    stream.seek(-footer_size, 2)
    footer = hashlib.sha256(stream.read(footer_size)).hexdigest()
    stream.seek(position)
    return json.dumps({"path": str(path), "parent": str(path.parent), "size": stat.st_size,
                       "mtime_ns": stat.st_mtime_ns, "device": stat.st_dev, "inode": stat.st_ino,
                       "footer_sha256": footer, "schema_sha256": hashlib.sha256(
                           pf.schema_arrow.serialize().to_pybytes()).hexdigest(),
                       "footer_bytes": footer_size, "rows": pf.metadata.num_rows,
                       "rg_rows": [pf.metadata.row_group(r).num_rows for r in range(pf.metadata.num_row_groups)]},
                      sort_keys=True)


@contextmanager
def open_source(path: str | Path, expected_identity: str | None = None, *, logical_limit: int = 64*1024**2):
    path = explicit(path)
    with LogicalReader(path, logical_limit) as stream, pq.ParquetFile(stream, pre_buffer=False) as pf:
        identity = source_identity(path, stream, pf)
        if expected_identity is not None and identity != expected_identity:
            raise ValueError("source identity/footer drift")
        yield pf, stream, identity
        # Reopen metadata to detect source replacement or in-place footer changes.
        with LogicalReader(path, logical_limit-stream.logical_bytes) as check, pq.ParquetFile(check, pre_buffer=False) as fresh:
            after = source_identity(path, check, fresh)
            stream.logical_bytes += check.logical_bytes
        if after != identity:
            raise ValueError("source identity/footer drift during read")


@dataclass(frozen=True)
class InventoryPlan:
    source_identity_json: str
    config_json: str
    config_digest: str
    columns: tuple[str, ...]
    row_groups: tuple[int, ...]
    compressed_bytes: int
    metadata_reserve_bytes: int
    decoded_peak_estimate_bytes: int
    metadata_read_bytes: int
    limits: InventoryLimits
    metadata_io_limit: int = 64*1024**2


@dataclass(frozen=True)
class LabelFreeInventoryPlan(InventoryPlan):
    """Explicit opt-in plan; cannot be consumed by the supervised builder."""


@dataclass(frozen=True)
class PastOnlyInventoryPlan(InventoryPlan):
    """Supervised roles/labels with an explicitly distinct context contract."""


def chunk_sizes(pf: pq.ParquetFile, columns: tuple[str, ...], groups: tuple[int, ...]) -> tuple[int, int]:
    compressed, uncompressed = [], []
    for rg in groups:
        chunks = [pf.metadata.row_group(rg).column(c) for c in range(pf.metadata.num_columns)
                  if pf.metadata.row_group(rg).column(c).path_in_schema in columns]
        compressed.append(sum(c.total_compressed_size for c in chunks))
        uncompressed.append(sum(c.total_uncompressed_size for c in chunks))
    return sum(compressed), max(uncompressed, default=0)


def plan_source_inventory(explicit_source: str | Path, cfg: Any, limits: InventoryLimits, *,
                            metadata_io_limit: int = 64*1024**2) -> InventoryPlan:
    """Metadata-only proposal. No RG decoding, full-file hashing or auto-build."""
    return _plan_inventory(explicit_source, cfg, limits, metadata_io_limit, label_free=False)


def plan_label_free_source_inventory(explicit_source: str | Path, cfg: LabelFreeInventoryConfig,
                                     limits: InventoryLimits, *, metadata_io_limit: int = 64*1024**2) -> LabelFreeInventoryPlan:
    """Metadata-only label-free plan; no y or supervised eligibility fields."""
    if type(cfg) is not LabelFreeInventoryConfig:
        raise TypeError("explicit LabelFreeInventoryConfig required")
    return cast(LabelFreeInventoryPlan, _plan_inventory(explicit_source, cfg, limits, metadata_io_limit, label_free=True))


def _plan_inventory(explicit_source: str | Path, cfg: Any, limits: InventoryLimits,
                     metadata_io_limit: int, *, label_free: bool) -> InventoryPlan:
    path = explicit(explicit_source)
    if path != explicit(cfg.parquet_path):
        raise ValueError("inventory source parent/path differs from config")
    if type(limits) is not InventoryLimits or any(type(v) is not int or v <= 0 for v in asdict(limits).values()):
        raise ValueError("positive inventory limits required")
    if type(metadata_io_limit) is not int or metadata_io_limit <= 0:
        raise ValueError("positive metadata IO allowance required")
    snapshot = label_free_config_snapshot if label_free else config_snapshot
    config_json, config_digest = snapshot(cfg)
    columns = ("code", "kline_time", "is_trading")
    with open_source(path, logical_limit=metadata_io_limit) as (pf, _stream, identity):
        if str(pf.schema_arrow.field("code").type) not in ("string", "large_string"):
            raise ValueError("string source codes required")
        if not pa.types.is_boolean(pf.schema_arrow.field("is_trading").type):
            raise ValueError("boolean source trading flag required")
        time_type = pf.schema_arrow.field("kline_time").type
        if not str(time_type).startswith("timestamp[") or time_type.tz is not None:
            raise ValueError("timezone-free timestamp calendar required")
        groups = tuple(range(pf.metadata.num_row_groups))
        compressed, decoded = chunk_sizes(pf, columns, groups)
        source = json.loads(identity)
        # Code strings use an estimate until measured during the narrow pass.
        peak = decoded + max(source["rg_rows"], default=0)*96
    reserve = _stream.logical_bytes + 65536
    plan_type = (LabelFreeInventoryPlan if label_free else PastOnlyInventoryPlan
                 if reader.context_membership_for(cfg) == reader.PAST_ONLY_CONTEXT_MEMBERSHIP else InventoryPlan)
    return plan_type(identity, config_json, config_digest, columns, groups, compressed, reserve, peak,
                     _stream.logical_bytes, limits, metadata_io_limit=metadata_io_limit)


def _array(array: np.ndarray) -> FrozenArray:
    arr = np.ascontiguousarray(array)
    return FrozenArray(arr.dtype.str, arr.shape, arr.tobytes())


def _inventory_digest(inventory: Any) -> str:
    return digest({"schema": inventory.schema, "ref": inventory.inventory_ref,
                   "source": json.loads(inventory.source_identity_json), "config": inventory.config_digest,
                   "codes": inventory.codes, "report": json.loads(inventory.report_json),
                   "arrays": [(n, a.dtype, a.shape, hashlib.sha256(a.data).hexdigest()) for n, a in inventory.arrays]})


@dataclass(frozen=True)
class SourceInventory:
    schema: str
    inventory_ref: str
    source_identity_json: str
    config_json: str
    config_digest: str
    codes: tuple[str, ...]
    arrays: tuple[tuple[str, FrozenArray], ...]
    digest: str
    report_json: str

    def __post_init__(self) -> None:
        label_free = type(self) is LabelFreeSourceInventory
        supervised_past = type(self) is PastOnlySourceInventory
        for name in ("schema", "inventory_ref", "source_identity_json", "config_json",
                     "config_digest", "digest", "report_json"):
            if type(getattr(self, name)) is not str:
                raise TypeError("inventory scalar metadata must be strings")
        expected_schema = ("label_free_source_inventory_v1" if label_free else "source_inventory_past_only_v1"
                           if supervised_past else "source_inventory_v1")
        if self.schema != expected_schema or str(explicit(self.inventory_ref)) != self.inventory_ref:
            raise ValueError("inventory schema/ref differs")
        source, cfg = json.loads(self.source_identity_json), json.loads(self.config_json)
        report = json.loads(self.report_json)
        report_fields = {"logical_read_bytes", "planning_metadata_logical_bytes", "decoded_bytes", "max_rg_decoded_bytes",
                         "peak_rss_bytes", "os_io", "role"}
        if type(report) is not dict or set(report) != report_fields:
            raise ValueError("inventory report schema differs")
        if report["os_io"] != "UNKNOWN" or report["role"] != "inventory_only":
            raise ValueError("inventory report credit differs")
        if any(type(report[k]) is not int or report[k] < 0 for k in report_fields - {"os_io", "role"}):
            raise ValueError("inventory measurements must be nonnegative integers")
        source_fields = {"path", "parent", "size", "mtime_ns", "device", "inode", "footer_sha256",
                         "schema_sha256", "footer_bytes", "rows", "rg_rows"}
        if type(source) is not dict or set(source) != source_fields or type(cfg) is not dict:
            raise ValueError("inventory source/config schema differs")
        path = explicit(source["path"])
        if str(path) != source["path"] or str(path.parent) != source["parent"] or cfg["parquet_path"] != str(path):
            raise ValueError("inventory source parent/path differs")
        if self.config_digest != digest(cfg):
            raise ValueError("inventory config digest differs")
        if label_free and label_free_config_snapshot(SimpleNamespace(**cfg))[1] != self.config_digest:
            raise ValueError("label-free inventory config/schema differs")
        if not label_free:
            membership = reader.context_membership_for(SimpleNamespace(**cfg))
            if supervised_past != (membership == reader.PAST_ONLY_CONTEXT_MEMBERSHIP):
                raise ValueError("supervised inventory schema/context membership differs")
            if supervised_past and config_snapshot(SimpleNamespace(**cfg))[1] != self.config_digest:
                raise ValueError("past-only inventory configuration differs")
        for name in ("size", "mtime_ns", "device", "inode", "footer_bytes", "rows"):
            if type(source[name]) is not int or source[name] < 0:
                raise ValueError("invalid source metadata integer")
        if any(type(source[k]) is not str or not re.fullmatch("[0-9a-f]{64}", source[k])
               for k in ("schema_sha256", "footer_sha256")):
            raise ValueError("invalid source metadata digest")
        if type(source["rg_rows"]) is not list or any(type(x) is not int or x < 0 for x in source["rg_rows"]):
            raise ValueError("invalid source RG layout")
        if sum(source["rg_rows"]) != source["rows"]:
            raise ValueError("source RG counts differ")
        if type(self.codes) is not tuple or any(type(c) is not str or not c for c in self.codes):
            raise TypeError("codes must be immutable strings in a tuple")
        if tuple(sorted(set(self.codes))) != self.codes:
            raise ValueError("codes must be unique and sorted")
        if type(self.arrays) is not tuple or any(type(e) is not tuple or len(e) != 2 for e in self.arrays):
            raise TypeError("inventory arrays/entries must be tuples")
        raw = dict(self.arrays)
        if "dates" not in raw or type(raw["dates"]) is not FrozenArray or len(raw["dates"].shape) != 1:
            raise ValueError("inventory dates schema missing")
        n, c, r = raw["dates"].shape[0], len(self.codes), len(source["rg_rows"])
        if type(n) is not int or n <= 0 or n*17 > 64*1024**2:
            raise ValueError("inventory cardinality exceeds artifact bound")
        layout = (("offsets", "<i8", (c+1,)), ("dates", "<M8[D]", (n,)), ("rows", "<i8", (n,)),
                  ("context", "|b1", (n,)), *((name, "<i8", (r,)) for name in (
                      "rg_rows", "rg_selected", "rg_decoded", "rg_code_bytes")))
        if sum(prod(shape)*np.dtype(dtype).itemsize for _, dtype, shape in layout) > 64*1024**2:
            raise ValueError("inventory payload bytes exceed artifact bound")
        if tuple(name for name, _ in self.arrays) != tuple(name for name, _, _ in layout):
            raise ValueError("inventory payload layout differs")
        owned = tuple((name, own_array(arr, dtype, shape)) for (name, arr), (_, dtype, shape)
                      in zip(self.arrays, layout, strict=True))
        object.__setattr__(self, "arrays", owned)
        offsets, dates, rows, context = (self.get(k) for k in ("offsets", "dates", "rows", "context"))
        if offsets[0] != 0 or offsets[-1] != n or (np.diff(offsets) <= 0).any() or np.isnat(dates).any():
            raise ValueError("inventory partitions/calendar invalid")
        if (rows < 0).any() or (rows >= source["rows"]).any() or len(np.unique(rows)) != n:
            raise ValueError("inventory physical row identity invalid")
        if not np.array_equal(self.get("rg_rows"), source["rg_rows"]):
            raise ValueError("inventory RG source counts differ")
        selected = np.bincount(np.searchsorted(np.cumsum(self.get("rg_rows")), rows, side="right"), minlength=r)
        if not np.array_equal(selected, self.get("rg_selected")):
            raise ValueError("inventory RG selected counts differ")
        start, end = np.datetime64(cfg["start_date"], "D"), np.datetime64(cfg["end_date"], "D")
        role_invalid = not label_free and cfg["role"] not in ("training", "validation")
        if role_invalid or np.isnat(start) or np.isnat(end) or start > end or (dates > end).any():
            raise ValueError("inventory role/date range invalid")
        if not np.array_equal(context, dates < start):
            raise ValueError("inventory context/date mismatch")
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            if (np.diff(dates[lo:hi]) <= np.timedelta64(0, "D")).any() or context[lo:hi].sum() > 59:
                raise ValueError("inventory dates/context invalid")
            if not (label_free or supervised_past) and context[lo:hi].all():
                raise ValueError("inventory code has no in-range row")
        if any((self.get(k) < 0).any() for k in ("rg_decoded", "rg_code_bytes")):
            raise ValueError("negative decode measurements")
        if self.digest != _inventory_digest(self):
            raise ValueError("inventory content digest differs")

    def get(self, name: str) -> np.ndarray:
        return dict(self.arrays)[name].view()

    @property
    def row_count(self) -> int:
        return len(self.get("rows"))

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(int(n) for n in np.diff(self.get("offsets")))

    @property
    def owned_bytes(self) -> int:
        return (sum(len(a.data) for _, a in self.arrays) + len(self.source_identity_json) + len(self.config_json)
                + len(self.report_json) + sum(len(c.encode("utf-8"))+64 for c in self.codes))


@dataclass(frozen=True)
class LabelFreeSourceInventory(SourceInventory):
    """Validated all-context inventory with an independent schema and config."""


@dataclass(frozen=True)
class PastOnlySourceInventory(SourceInventory):
    """Validated supervised inventory; context membership is past-only, not label-free."""


def _guard(limits: Any, stream: LogicalReader) -> None:
    if stream.logical_bytes > limits.max_compressed_bytes:
        raise ValueError("actual logical source IO exceeds limit")
    if peak_rss() > limits.max_peak_bytes:
        raise ValueError("actual RSS exceeds limit")


def validate_inventory(inventory: SourceInventory, explicit_source: str | Path, cfg: Any) -> None:
    if type(inventory) not in (SourceInventory, LabelFreeSourceInventory, PastOnlySourceInventory):
        raise TypeError("SourceInventory required")
    if inventory.digest != _inventory_digest(inventory):
        raise ValueError("inventory digest differs")
    source = json.loads(inventory.source_identity_json)
    if source["path"] != str(explicit(explicit_source)) or source["parent"] != str(explicit(explicit_source).parent):
        raise ValueError("inventory source parent/path differs")
    snapshot = label_free_config_snapshot if type(inventory) is LabelFreeSourceInventory else config_snapshot
    _, expected_config = snapshot(cfg)
    if type(inventory) is not LabelFreeSourceInventory:
        expected_type = (PastOnlySourceInventory if reader.context_membership_for(cfg) == reader.PAST_ONLY_CONTEXT_MEMBERSHIP
                         else SourceInventory)
        if type(inventory) is not expected_type:
            raise ValueError("inventory type/context membership differs")
    if inventory.config_digest != expected_config:
        raise ValueError("inventory configuration differs")


def build_source_inventory(plan: InventoryPlan, *, inventory_ref: str | Path) -> SourceInventory:
    """Explicit narrow execution into a new snapshot; never decode features/y."""
    return _build_inventory(plan, inventory_ref, label_free=False)


def build_label_free_source_inventory(plan: LabelFreeInventoryPlan, *, inventory_ref: str | Path) -> LabelFreeSourceInventory:
    """Build validated label-free rows; context-only contributors remain present."""
    return cast(LabelFreeSourceInventory, _build_inventory(plan, inventory_ref, label_free=True))


def _build_inventory(plan: InventoryPlan, inventory_ref: str | Path, *, label_free: bool) -> SourceInventory:
    allowed = (LabelFreeInventoryPlan,) if label_free else (InventoryPlan, PastOnlyInventoryPlan)
    if type(plan) not in allowed or plan.columns != ("code", "kline_time", "is_trading"):
        raise ValueError("invalid inventory plan")
    source_metadata = json.loads(plan.source_identity_json)
    if (type(plan.row_groups) is not tuple or plan.row_groups != tuple(range(len(source_metadata["rg_rows"])))
            or plan.metadata_reserve_bytes != plan.metadata_read_bytes + 65536):
        raise ValueError("inventory plan RG/metadata layout differs")
    if plan.compressed_bytes + plan.metadata_read_bytes + plan.metadata_reserve_bytes > plan.limits.max_compressed_bytes:
        raise ValueError("predicted narrow IO exceeds limit")
    if peak_rss() + plan.decoded_peak_estimate_bytes > plan.limits.max_peak_bytes:
        raise ValueError("predicted narrow RSS exceeds limit")
    cfg = SimpleNamespace(**json.loads(plan.config_json))
    snapshot = label_free_config_snapshot if label_free else config_snapshot
    if snapshot(cfg)[1] != plan.config_digest:
        raise ValueError("inventory configuration/filter drift")
    membership = reader.context_membership_for(cfg, calendar_mode="label_free" if label_free else "supervised")
    supervised_past = not label_free and membership == reader.PAST_ONLY_CONTEXT_MEMBERSHIP
    expected_type = (LabelFreeInventoryPlan if label_free else PastOnlyInventoryPlan if supervised_past else InventoryPlan)
    if type(plan) is not expected_type:
        raise ValueError("inventory plan type/context membership differs")
    ref = explicit(inventory_ref)
    if not ref.parent.is_dir():
        raise ValueError("inventory parent must exist")
    ref.mkdir(exist_ok=False)
    reports: list[dict[str, int]] = []
    try:
        source = json.loads(plan.source_identity_json)
        with open_source(source["path"], plan.source_identity_json,
                         logical_limit=plan.limits.max_compressed_bytes-plan.metadata_read_bytes) as (pf, stream, identity):
            if chunk_sizes(pf, plan.columns, plan.row_groups)[0] != plan.compressed_bytes:
                raise ValueError("inventory plan chunk budget differs")
            calendar = reader.read_training_calendar(pf, cfg, decode_reports=reports,
                                                      stage_guard=lambda: _guard(plan.limits, stream),
                                                      calendar_mode="label_free" if label_free else "supervised",
                                                      context_membership=membership)
        _guard(plan.limits, stream)
        if snapshot(cfg)[1] != plan.config_digest:
            raise ValueError("inventory configuration/filter drift during read")
        times = calendar["kline_time"].to_numpy()
        if np.isnat(times).any() or not (times.astype("datetime64[D]").astype(times.dtype) == times).all():
            raise ValueError("invalid daily inventory calendar")
        groups = list(calendar.groupby("code", sort=False))
        counts = np.asarray([len(g) for _, g in groups], dtype=np.int64)
        rows = calendar["_source_row"].to_numpy(dtype=np.int64)
        rg_rows = np.asarray(source["rg_rows"], dtype=np.int64)
        selected = np.bincount(np.searchsorted(np.cumsum(rg_rows), rows, side="right"), minlength=len(rg_rows))
        arrays = {"offsets": np.r_[np.int64(0), np.cumsum(counts)],
                  "dates": calendar["kline_time"].to_numpy(dtype="datetime64[D]"), "rows": rows,
                  "context": calendar["_transform_context"].to_numpy(dtype=bool), "rg_rows": rg_rows,
                  "rg_selected": selected.astype(np.int64),
                  "rg_decoded": np.asarray([r["decoded_bytes"] for r in reports], dtype=np.int64),
                  "rg_code_bytes": np.asarray([r["code_bytes"] for r in reports], dtype=np.int64)}
        schema = ("label_free_source_inventory_v1" if label_free else "source_inventory_past_only_v1"
                  if supervised_past else "source_inventory_v1")
        values: dict[str, Any] = {"schema": schema, "inventory_ref": str(ref),
                      "source_identity_json": identity, "config_json": plan.config_json,
                      "config_digest": plan.config_digest, "codes": tuple(str(c) for c, _ in groups),
                      "arrays": tuple((n, _array(a)) for n, a in arrays.items()),
                      "report_json": json.dumps({"logical_read_bytes": stream.logical_bytes,
                          "planning_metadata_logical_bytes": plan.metadata_read_bytes,
                          "decoded_bytes": sum(r["decoded_bytes"] for r in reports),
                          "max_rg_decoded_bytes": max((r["decoded_bytes"] for r in reports), default=0),
                          "peak_rss_bytes": peak_rss(), "os_io": "UNKNOWN", "role": "inventory_only"})}
        values["digest"] = _inventory_digest(SimpleNamespace(**values))
        inventory_type = (LabelFreeSourceInventory if label_free else PastOnlySourceInventory
                          if supervised_past else SourceInventory)
        inventory = inventory_type(**values)
        _write_inventory(inventory, plan.limits.max_artifact_bytes)
        return inventory
    except Exception as exc:
        (ref / "failure.json").write_text(json.dumps({"status": "FAIL", "reason": str(exc)}), encoding="utf-8")
        raise


def _write_inventory(inventory: SourceInventory, max_bytes: int) -> None:
    ref = Path(inventory.inventory_ref)
    header = {name: getattr(inventory, name) for name in (
        "schema", "inventory_ref", "source_identity_json", "config_json", "config_digest", "codes", "digest", "report_json")}
    header["payloads"] = [{"name": name, "dtype": a.dtype, "shape": a.shape, "bytes": len(a.data),
                           "sha256": hashlib.sha256(a.data).hexdigest()} for name, a in inventory.arrays]
    encoded = json.dumps(header, sort_keys=True).encode()
    if (len(encoded) > 1024**2
            or sum(len(a.data) for _, a in inventory.arrays) + len(encoded) > min(max_bytes, 64*1024**2)):
        raise ValueError("inventory artifacts exceed limit")
    for name, array in inventory.arrays:
        (ref / (name+".bytes")).write_bytes(array.data)
    pending = ref / "inventory.pending"
    pending.write_bytes(encoded)
    pending.replace(ref / "inventory.json")


def load_source_inventory(inventory_ref: str | Path, expected_digest: str, *,
                          explicit_source: str | Path, cfg: Any, metadata_io_limit: int = 64*1024**2,
                          io_report: dict[str, Any] | None = None) -> SourceInventory:
    """Load one named snapshot into fresh owned bytes; never a Dataset resume."""
    if type(expected_digest) is not str or not re.fullmatch("[0-9a-f]{64}", expected_digest):
        raise ValueError("explicit inventory digest required")
    if type(metadata_io_limit) is not int or metadata_io_limit <= 0:
        raise ValueError("positive metadata IO allowance required")
    ref = explicit(inventory_ref)
    manifest = ref / "inventory.json"
    if manifest.resolve().parent != ref or manifest.stat().st_size > 1024**2:
        raise ValueError("inventory manifest parent/size invalid")
    with manifest.open("rb") as stream:
        header_bytes = stream.read(1024**2+1)
    if len(header_bytes) > 1024**2:
        raise ValueError("inventory manifest grew beyond limit")
    values = json.loads(header_bytes)
    fields = {"schema", "inventory_ref", "source_identity_json", "config_json", "config_digest",
              "codes", "digest", "report_json", "payloads"}
    if type(values) is not dict or set(values) != fields or values["inventory_ref"] != str(ref):
        raise ValueError("inventory manifest field layout/ref differs")
    if values["digest"] != expected_digest or type(values["codes"]) is not list or type(values["payloads"]) is not list:
        raise ValueError("inventory digest/codes/payload layout differs")
    source = json.loads(values["source_identity_json"])
    expected_path = explicit(explicit_source)
    if (type(source) is not dict or source.get("path") != str(expected_path)
            or source.get("parent") != str(expected_path.parent)):
        raise ValueError("inventory source parent/path differs")
    if values["config_digest"] != config_snapshot(cfg)[1]:
        raise ValueError("inventory configuration differs")
    payloads = values.pop("payloads")
    names = ("offsets", "dates", "rows", "context", "rg_rows", "rg_selected", "rg_decoded", "rg_code_bytes")
    if len(payloads) != len(names):
        raise ValueError("inventory payload count differs")
    arrays = []
    total = len(header_bytes)
    for entry, name in zip(payloads, names, strict=True):
        if type(entry) is not dict or set(entry) != {"name", "dtype", "shape", "bytes", "sha256"} or entry["name"] != name:
            raise ValueError("inventory payload field layout differs")
        if type(entry["bytes"]) is not int or entry["bytes"] < 0 or type(entry["shape"]) is not list:
            raise ValueError("invalid inventory payload metadata")
        path = ref / (name+".bytes")
        if path.resolve().parent != ref or path.stat().st_size != entry["bytes"]:
            raise ValueError("inventory payload parent/size differs")
        total += entry["bytes"]
        if total > 64*1024**2:
            raise ValueError("inventory payload budget exceeded")
        with path.open("rb") as stream:
            data = stream.read(entry["bytes"]+1)
        if len(data) != entry["bytes"]:
            raise ValueError("inventory payload size changed during load")
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("inventory payload content differs")
        arrays.append((name, FrozenArray(entry["dtype"], tuple(entry["shape"]), data)))
    values.update(codes=tuple(values["codes"]), arrays=tuple(arrays))
    membership = reader.context_membership_for(cfg)
    inventory_type = PastOnlySourceInventory if membership == reader.PAST_ONLY_CONTEXT_MEMBERSHIP else SourceInventory
    inventory = inventory_type(**values)
    validate_inventory(inventory, explicit_source, cfg)
    with open_source(explicit_source, inventory.source_identity_json,
                     logical_limit=metadata_io_limit) as (_pf, observed, _identity):
        pass
    if io_report is not None:
        io_report.update(artifact_read_bytes=total, source_metadata_logical_bytes=observed.logical_bytes,
                         peak_rss_bytes=peak_rss(), os_io="UNKNOWN")
    return inventory


def inventory_frame(inventory: SourceInventory) -> pd.DataFrame:
    counts = np.diff(inventory.get("offsets"))
    return pd.DataFrame({"code": np.repeat(np.asarray(inventory.codes), counts),
                         "kline_time": inventory.get("dates").astype("datetime64[ns]"),
                         "is_trading": True, "_source_row": inventory.get("rows"),
                         "_transform_context": inventory.get("context")})


def projection_budget(inventory: SourceInventory, pf: pq.ParquetFile, columns: tuple[str, ...],
                       baseline: int) -> tuple[tuple[int, ...], int, int, int, tuple[tuple[str, int], ...]]:
    """Exact selected cardinality/chunk IO; decoded and liveness bytes are estimates."""
    groups = tuple(int(r) for r in np.flatnonzero(inventory.get("rg_selected")))
    width = 0
    for name in columns:
        if name == "code":
            continue
        kind = pf.schema_arrow.field(name).type
        if pa.types.is_timestamp(kind):
            width += 9
        elif pa.types.is_boolean(kind):
            width += 1
        elif pa.types.is_integer(kind) or pa.types.is_floating(kind):
            width += kind.bit_width//8 + 1
        else:
            raise ValueError(f"unsupported projection type: {name}={kind}")
    compressed, decode_peak = 0, 0
    for rg in groups:
        comp, raw = chunk_sizes(pf, columns, (rg,))
        compressed += comp
        # Full RG Arrow buffers + source locators, never selected-row proportional.
        arrow = int(inventory.get("rg_code_bytes")[rg]) + int(inventory.get("rg_rows")[rg])*(width+8)
        decode_peak = max(decode_peak, comp + raw + arrow)
    n, c = inventory.row_count, len(inventory.codes)
    code_width = max(len(code.encode("utf-8")) for code in inventory.codes)
    frame = n*(width+code_width+64+8+1)
    largest_code = int(np.diff(inventory.get("offsets")).max())
    read_live = frame*2 + decode_peak
    transform_live = frame + n*(80*4 + 27*8) + largest_code*(52*8*3 + 80*4)
    freeze_live = n*(80*4*3 + 512) + (c+1)*16
    resident = inventory.owned_bytes
    base = max(512*1024**2, baseline)
    peak = base + resident + max(read_live, transform_live, freeze_live)
    artifact = n*(80*4+8+4+8+8+8+1) + (2*c+1)*8 + 51*8 + 32768
    components = (("selected_rows", n), ("runtime_baseline", base), ("inventory_resident", resident),
                  ("max_rg_decode", decode_peak), ("max_code_utf8_bytes", code_width), ("read_stage_live", read_live),
                  ("transform_stage_live", transform_live), ("freeze_binding_stage_live", freeze_live))
    return groups, compressed, peak, artifact, components


def read_inventory_projection(inventory: SourceInventory, cfg: Any, columns: tuple[str, ...],
                               limits: Any) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    """Fresh selected projection, checked against inventory calendar and locators."""
    path = explicit(cfg.parquet_path)
    validate_inventory(inventory, path, cfg)
    selected = inventory_frame(inventory)
    reports: list[dict[str, int]] = []
    with open_source(path, inventory.source_identity_json,
                     logical_limit=limits.max_compressed_bytes) as (pf, stream, _):
        wide = reader.read_training_selected(pf, cfg, list(columns), list(columns), selected,
                                             decode_reports=reports, stage_guard=lambda: _guard(limits, stream))
    _guard(limits, stream)
    expected = selected.sort_values(["code", "kline_time"])
    if (len(wide) != inventory.row_count
            or not np.array_equal(wide["is_trading"].to_numpy(), np.ones(len(wide), dtype=bool))
            or not np.array_equal(wide["code"].to_numpy(), expected["code"].to_numpy())
            or not np.array_equal(wide["kline_time"].to_numpy().astype("datetime64[ns]"),
                                  expected["kline_time"].to_numpy().astype("datetime64[ns]"))
            or not np.array_equal(wide["_source_row"], expected["_source_row"])):
        raise ValueError("selected projection code/date/trading/row differs from inventory")
    # Arrow IPC hashes the actual selected decoded columns, schema and order.
    table = pa.Table.from_pandas(wide[list(columns)+["_source_row"]], preserve_index=False)
    hasher = hashlib.sha256()
    hasher.update(table.schema.serialize().to_pybytes())
    for batch in table.to_batches(max_chunksize=4096):
        hasher.update(batch.serialize().to_pybytes())
    report = {"logical_read_bytes": stream.logical_bytes, "decoded_bytes": sum(r["decoded_bytes"] for r in reports),
              "max_rg_decoded_bytes": max((r["decoded_bytes"] for r in reports), default=0),
              "selected_rows": len(wide), "row_groups": [r["row_group"] for r in reports],
              "peak_rss_bytes": peak_rss(), "os_io": "UNKNOWN", "scope": "selected_decoded_projection"}
    return wide, hasher.hexdigest(), report
