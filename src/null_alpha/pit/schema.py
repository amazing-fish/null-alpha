"""Strict Point-in-Time (PIT) Parquet table schemas and integrity errors."""

from __future__ import annotations

import polars as pl

__all__ = [
    "ADJ_FACTORS_SCHEMA",
    "BARS_DAILY_REQUIRED_SCHEMA",
    "MANIFEST_SCHEMA_VERSION",
    "SECURITY_MASTER_PIT_SCHEMA",
    "ManifestIntegrityError",
    "ManifestSchemaError",
    "validate_table_schema",
]

MANIFEST_SCHEMA_VERSION = "null_alpha.pit_snapshot.v2"


class ManifestSchemaError(ValueError):
    """Raised when a snapshot manifest or PIT Parquet table violates schema rules."""


class ManifestIntegrityError(RuntimeError):
    """Raised when on-disk Parquet files fail SHA-256 verification against manifest.json."""


BARS_DAILY_REQUIRED_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "asset_id": pl.Utf8,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "vwap": pl.Float64,
    "volume": pl.Float64,
    "amount": pl.Float64,
}

ADJ_FACTORS_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "asset_id": pl.Utf8,
    "adj_factor": pl.Float64,
    "ex_div_flag": pl.Boolean,
}

SECURITY_MASTER_PIT_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "asset_id": pl.Utf8,
    "board": pl.Utf8,
    "list_date": pl.Date,
    "delist_date": pl.Date,
    "listed_trading_days": pl.Int32,
    "is_st": pl.Boolean,
    "is_suspended": pl.Boolean,
    "prev_close": pl.Float64,
    "limit_pct": pl.Float64,
    "limit_up_price": pl.Float64,
    "limit_down_price": pl.Float64,
    "industry_l1": pl.Utf8,
    "float_mkt_cap": pl.Float64,
    "total_mkt_cap": pl.Float64,
    "adv_20d": pl.Float64,
}


def validate_table_schema(
    df: pl.DataFrame,
    required_schema: dict[str, pl.DataType],
    table_name: str,
) -> pl.DataFrame:
    """Validate required columns, dtypes, and (trade_date, asset_id) uniqueness."""
    missing = [col for col in required_schema if col not in df.columns]
    if missing:
        raise ManifestSchemaError(f"Table '{table_name}' missing required columns: {missing}")

    cast_exprs = []
    for col, expected_dtype in required_schema.items():
        actual_dtype = df.schema[col]
        if actual_dtype != expected_dtype:
            try:
                cast_exprs.append(pl.col(col).cast(expected_dtype, strict=True))
            except Exception as exc:
                raise ManifestSchemaError(
                    f"Table '{table_name}' column '{col}' expected {expected_dtype}, got {actual_dtype}"
                ) from exc
    if cast_exprs:
        df = df.with_columns(cast_exprs)

    if df.height == 0:
        raise ManifestSchemaError(f"Table '{table_name}' must not be empty")

    if df.select(["trade_date", "asset_id"]).null_count().sum_horizontal().item() > 0:
        raise ManifestSchemaError(f"Table '{table_name}' has null primary keys (trade_date, asset_id)")

    df = df.sort(["trade_date", "asset_id"])
    dup_count = df.height - df.unique(subset=["trade_date", "asset_id"]).height
    if dup_count > 0:
        raise ManifestSchemaError(f"Table '{table_name}' has {dup_count} duplicate (trade_date, asset_id) rows")
    return df
