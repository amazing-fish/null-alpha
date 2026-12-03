"""Immutable PIT Parquet snapshot storage with SHA-256 manifest verification."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from null_alpha.contracts.canonical import canonical_json, canonical_sha256, sha256_file
from null_alpha.pit.schema import (
    ADJ_FACTORS_SCHEMA,
    BARS_DAILY_REQUIRED_SCHEMA,
    MANIFEST_SCHEMA_VERSION,
    SECURITY_MASTER_PIT_SCHEMA,
    ManifestIntegrityError,
    ManifestSchemaError,
    validate_table_schema,
)

__all__ = ["PITSnapshot", "build_snapshot", "load_snapshot"]

_TABLE_FILES = (
    ("bars_daily", "bars_daily.parquet", BARS_DAILY_REQUIRED_SCHEMA),
    ("adj_factors", "adj_factors.parquet", ADJ_FACTORS_SCHEMA),
    ("security_master_pit", "security_master_pit.parquet", SECURITY_MASTER_PIT_SCHEMA),
)


@dataclass(frozen=True)
class PITSnapshot:
    """Verified, read-only Point-in-Time market panel snapshot."""

    snapshot_id: str
    root_dir: Path
    source_kind: str
    manifest_sha256: str
    oos_lockbox_start: dt.date | None
    bars_daily: pl.DataFrame
    adj_factors: pl.DataFrame
    security_master_pit: pl.DataFrame
    manifest: dict[str, Any]

    @property
    def trade_dates(self) -> list[dt.date]:
        return self.bars_daily["trade_date"].unique().sort().to_list()

    @property
    def is_end_date(self) -> dt.date:
        dates = self.trade_dates
        if self.oos_lockbox_start is None:
            return dates[-1]
        is_dates = [d for d in dates if d < self.oos_lockbox_start]
        if not is_dates:
            raise ManifestSchemaError("oos_lockbox_start leaves zero in-sample dates")
        return is_dates[-1]

    def duckdb_connection(self) -> duckdb.DuckDBPyConnection:
        """Open an in-memory DuckDB connection with zero-copy views over snapshot tables."""
        con = duckdb.connect(database=":memory:")
        con.register("bars_daily", self.bars_daily)
        con.register("adj_factors", self.adj_factors)
        con.register("security_master_pit", self.security_master_pit)
        return con


def build_snapshot(
    root_dir: Path,
    *,
    bars_daily: pl.DataFrame,
    adj_factors: pl.DataFrame,
    security_master_pit: pl.DataFrame,
    source_kind: str = "synthetic",
    oos_lockbox_start: dt.date | None = None,
    metadata: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> PITSnapshot:
    """Validate tables, write deterministic Parquet files, and seal SHA-256 manifest.json."""
    root_dir = Path(root_dir)
    manifest_path = root_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Snapshot manifest already exists at {manifest_path}")
    root_dir.mkdir(parents=True, exist_ok=True)

    validated = {
        "bars_daily": validate_table_schema(bars_daily, BARS_DAILY_REQUIRED_SCHEMA, "bars_daily"),
        "adj_factors": validate_table_schema(adj_factors, ADJ_FACTORS_SCHEMA, "adj_factors"),
        "security_master_pit": validate_table_schema(
            security_master_pit, SECURITY_MASTER_PIT_SCHEMA, "security_master_pit"
        ),
    }

    # Check exact key alignment across the three PIT tables
    base_keys = validated["bars_daily"].select(["trade_date", "asset_id"])
    for other_name in ("adj_factors", "security_master_pit"):
        other_keys = validated[other_name].select(["trade_date", "asset_id"])
        if base_keys.height != other_keys.height or not base_keys.equals(other_keys):
            raise ManifestSchemaError(
                f"Table '{other_name}' keys (trade_date, asset_id) do not exactly match 'bars_daily'"
            )

    table_entries: dict[str, dict[str, Any]] = {}
    for table_name, filename, _ in _TABLE_FILES:
        df = validated[table_name]
        out_path = root_dir / filename
        df.write_parquet(out_path, compression="zstd", statistics=True)
        min_date = df["trade_date"].min()
        max_date = df["trade_date"].max()
        table_entries[table_name] = {
            "relative_path": filename,
            "rows": int(df.height),
            "min_date": min_date.isoformat() if isinstance(min_date, dt.date) else str(min_date),
            "max_date": max_date.isoformat() if isinstance(max_date, dt.date) else str(max_date),
            "sha256": sha256_file(out_path),
        }

    min_d = validated["bars_daily"]["trade_date"].min()
    max_d = validated["bars_daily"]["trade_date"].max()
    core_manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "source_kind": source_kind,
        "date_range": {
            "min_date": min_d.isoformat() if isinstance(min_d, dt.date) else str(min_d),
            "max_date": max_d.isoformat() if isinstance(max_d, dt.date) else str(max_d),
        },
        "oos_lockbox_start": oos_lockbox_start.isoformat() if oos_lockbox_start else None,
        "tables": table_entries,
        "metadata": metadata or {},
    }
    manifest_sha = canonical_sha256(core_manifest)
    snapshot_id = f"pit_{manifest_sha[:16]}"
    full_manifest = {
        **core_manifest,
        "snapshot_id": snapshot_id,
        "manifest_sha256": manifest_sha,
    }
    manifest_path.write_text(canonical_json(full_manifest) + "\n", encoding="utf-8")

    return PITSnapshot(
        snapshot_id=snapshot_id,
        root_dir=root_dir,
        source_kind=source_kind,
        manifest_sha256=manifest_sha,
        oos_lockbox_start=oos_lockbox_start,
        bars_daily=validated["bars_daily"],
        adj_factors=validated["adj_factors"],
        security_master_pit=validated["security_master_pit"],
        manifest=full_manifest,
    )


def load_snapshot(root_dir: Path, *, verify_hashes: bool = True) -> PITSnapshot:
    """Load an immutable PIT snapshot and verify every Parquet file's SHA-256 digest."""
    root_dir = Path(root_dir)
    manifest_path = root_dir / "manifest.json"
    if not manifest_path.exists():
        raise ManifestSchemaError(f"Missing manifest.json at {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestSchemaError(f"Malformed manifest.json: {exc}") from exc

    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ManifestSchemaError(f"Unsupported manifest schema_version: {manifest.get('schema_version')!r}")

    recorded_sha = manifest.get("manifest_sha256")
    core_manifest = {
        k: v for k, v in manifest.items() if k not in ("snapshot_id", "manifest_sha256")
    }
    computed_sha = canonical_sha256(core_manifest)
    if verify_hashes:
        if recorded_sha != computed_sha:
            raise ManifestIntegrityError(
                f"manifest_sha256 mismatch: recorded={recorded_sha}, computed={computed_sha}"
            )
        expected_id = f"pit_{computed_sha[:16]}"
        if manifest.get("snapshot_id") != expected_id:
            raise ManifestIntegrityError(
                f"snapshot_id mismatch: recorded={manifest.get('snapshot_id')!r}, expected={expected_id!r}"
            )

    tables_meta = manifest.get("tables")
    if not isinstance(tables_meta, dict):
        raise ManifestSchemaError("manifest.json missing 'tables' object")

    resolved_root = root_dir.resolve()
    loaded: dict[str, pl.DataFrame] = {}
    for table_name, _, schema in _TABLE_FILES:
        entry = tables_meta.get(table_name)
        if not isinstance(entry, dict):
            raise ManifestSchemaError(f"manifest.json missing table entry '{table_name}'")
        rel = entry.get("relative_path")
        if not isinstance(rel, str):
            raise ManifestSchemaError(f"Invalid relative_path for table '{table_name}'")
        file_path = (root_dir / rel).resolve()
        if not file_path.is_relative_to(resolved_root):
            raise ManifestIntegrityError(
                f"Table '{table_name}' path escapes snapshot root: {rel!r}"
            )
        if not file_path.exists():
            raise ManifestIntegrityError(f"Missing snapshot table file: {file_path}")
        if verify_hashes:
            actual_sha = sha256_file(file_path)
            if actual_sha != entry.get("sha256"):
                raise ManifestIntegrityError(
                    f"Table '{table_name}' SHA-256 mismatch: recorded={entry.get('sha256')}, actual={actual_sha}"
                )
        df = pl.read_parquet(file_path)
        if df.height != int(entry.get("rows", -1)):
            raise ManifestIntegrityError(
                f"Table '{table_name}' row count mismatch: recorded={entry.get('rows')}, actual={df.height}"
            )
        loaded[table_name] = validate_table_schema(df, schema, table_name)

    base_keys = loaded["bars_daily"].select(["trade_date", "asset_id"])
    for other_name in ("adj_factors", "security_master_pit"):
        other_keys = loaded[other_name].select(["trade_date", "asset_id"])
        if base_keys.height != other_keys.height or not base_keys.equals(other_keys):
            raise ManifestSchemaError(
                f"Table '{other_name}' keys (trade_date, asset_id) do not exactly match 'bars_daily'"
            )

    oos_raw = manifest.get("oos_lockbox_start")
    oos_date = dt.date.fromisoformat(oos_raw) if isinstance(oos_raw, str) else None

    return PITSnapshot(
        snapshot_id=str(manifest["snapshot_id"]),
        root_dir=root_dir,
        source_kind=str(manifest.get("source_kind", "unknown")),
        manifest_sha256=str(recorded_sha),
        oos_lockbox_start=oos_date,
        bars_daily=loaded["bars_daily"],
        adj_factors=loaded["adj_factors"],
        security_master_pit=loaded["security_master_pit"],
        manifest=manifest,
    )
