"""Explicit label-free source projection into owned EpisodeRows.

No supervised role, y, label-valid domain, source/PIT certificate or optimizer run.
Planning reads metadata; building executes only the explicitly budgeted source.
Inventory snapshots are fresh audit artifacts, not Dataset/episode resume state.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from data.portfolio_episode_inputs import EpisodeRowStore, EpisodeSpec, ProjectionIdentity, freeze_episode_rows
from data.schema import APPROVED_RAW_FEATURES
from data.source_inventory import (
    InventoryLimits,
    LabelFreeInventoryConfig,
    LabelFreeInventoryPlan,
    LabelFreeSourceInventory,
    build_label_free_source_inventory,
    label_free_config_snapshot,
    open_source,
    peak_rss,
    plan_label_free_source_inventory,
    projection_budget,
    read_inventory_projection,
)

EPISODE_SOURCE_COLUMNS = tuple(dict.fromkeys(("code", "kline_time", "is_trading",
                                              *APPROVED_RAW_FEATURES, "volume", "TOT_SHARE")))


@dataclass(frozen=True)
class EpisodeSource:
    rows: EpisodeRowStore
    inventory: LabelFreeSourceInventory
    projection_digest: str
    report_json: str

    def __post_init__(self) -> None:
        if type(self.rows) is not EpisodeRowStore or type(self.inventory) is not LabelFreeSourceInventory:
            raise TypeError("owned rows and explicit label-free inventory required")
        if type(self.projection_digest) is not str or type(self.report_json) is not str:
            raise TypeError("immutable projection/report strings required")
        source = json.loads(self.inventory.source_identity_json)
        if (self.rows.projection.reference != self.inventory.inventory_ref
                or self.rows.projection.digest != self.projection_digest
                or self.rows.projection.source_row_count != source["rows"]):
            raise ValueError("episode rows/projection/inventory association differs")


def _check_spec(cfg: LabelFreeInventoryConfig, spec: EpisodeSpec) -> str:
    if type(cfg) is not LabelFreeInventoryConfig or type(spec) is not EpisodeSpec:
        raise TypeError("explicit label-free configuration and EpisodeSpec required")
    _, config_digest = label_free_config_snapshot(cfg)
    if (cfg.start_date, cfg.end_date, cfg.seq_len, cfg.normalize) != (
            spec.start_date, spec.end_date, spec.seq_len, spec.normalize):
        raise ValueError("source calendar and episode interval/schema differ")
    return config_digest


def plan_episode_source(explicit_source: str | Path, cfg: LabelFreeInventoryConfig, spec: EpisodeSpec,
                         limits: InventoryLimits, *, metadata_io_limit: int = 64*1024**2) -> LabelFreeInventoryPlan:
    """Explicit metadata-only proposal; never auto-build a source or row store."""
    _check_spec(cfg, spec)
    return plan_label_free_source_inventory(explicit_source, cfg, limits, metadata_io_limit=metadata_io_limit)


def build_episode_source(plan: LabelFreeInventoryPlan, cfg: LabelFreeInventoryConfig, spec: EpisodeSpec, *,
                          inventory_ref: str | Path, projection_limits: InventoryLimits,
                          metadata_io_limit: int = 64*1024**2) -> EpisodeSource:
    """Fresh narrow inventory → checked wide projection → one owned label-free store."""
    if type(plan) is not LabelFreeInventoryPlan or _check_spec(cfg, spec) != plan.config_digest:
        raise ValueError("label-free plan/config differs")
    if type(projection_limits) is not InventoryLimits or any(type(n) is not int or n <= 0
                                                            for n in asdict(projection_limits).values()):
        raise ValueError("explicit positive projection limits required")
    if type(metadata_io_limit) is not int or metadata_io_limit <= 0:
        raise ValueError("positive metadata IO limit required")
    inventory = build_label_free_source_inventory(plan, inventory_ref=inventory_ref)
    with open_source(cfg.parquet_path, inventory.source_identity_json,
                     logical_limit=metadata_io_limit) as (pf, metadata_stream, _):
        groups, compressed, predicted_peak, artifact, components = projection_budget(
            inventory, pf, EPISODE_SOURCE_COLUMNS, peak_rss())
    metadata_bytes = metadata_stream.logical_bytes
    # Reserve metadata separately from wide RG chunks, before any wide decode.
    if compressed + plan.metadata_reserve_bytes > projection_limits.max_compressed_bytes:
        raise ValueError("predicted label-free projection IO exceeds limit")
    if predicted_peak > projection_limits.max_peak_bytes or artifact > projection_limits.max_artifact_bytes:
        raise ValueError("predicted label-free projection memory/artifact exceeds limit")
    frame, projection_digest, projection_report = read_inventory_projection(
        inventory, cfg, EPISODE_SOURCE_COLUMNS, projection_limits)
    source = json.loads(inventory.source_identity_json)
    projection = ProjectionIdentity(inventory.inventory_ref, projection_digest, source["rows"],
                                    "complete_trading_cross_section")
    rows = freeze_episode_rows(frame, projection, spec)
    resident = (rows.features.nbytes + rows.dates.nbytes + rows.source_rows.nbytes + rows.context.nbytes
                + len(rows.feature_columns)*128 + len(rows.codes)*128 + len(rows.offsets)*8)
    actual_peak = peak_rss()
    if resident > projection_limits.max_artifact_bytes or actual_peak > projection_limits.max_peak_bytes:
        raise ValueError("actual owned episode rows exceed projection limits")
    report = {"schema": "label_free_episode_source_report_v1", "source_identity": source,
              "inventory_digest": inventory.digest, "projection_digest": projection_digest,
              "row_store_identity": rows.identity, "generation": rows.generation,
              "config_digest": inventory.config_digest, "columns": EPISODE_SOURCE_COLUMNS,
              "inventory": json.loads(inventory.report_json), "projection": projection_report,
              "projection_planning_metadata_logical_bytes": metadata_bytes,
              "predicted_projection_compressed_bytes": compressed, "predicted_peak_bytes": predicted_peak,
              "predicted_components": dict(components), "row_groups": groups,
              "owned_row_bytes_accounted": resident, "peak_rss_bytes": actual_peak,
              "labels_computed": False, "label_valid_filter": False, "os_physical_io": "UNKNOWN",
              "credit": "explicit_source_projection_and_owned_rows_only"}
    return EpisodeSource(rows, inventory, projection_digest, json.dumps(report, sort_keys=True, allow_nan=False))
