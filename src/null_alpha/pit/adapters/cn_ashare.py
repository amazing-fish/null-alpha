"""Real China A-share Parquet adapter skeleton and default 5m aggregator."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from null_alpha.pit.adapters.base import RawPITTables
from null_alpha.pit.schema import (
    ADJ_FACTORS_SCHEMA,
    BARS_DAILY_REQUIRED_SCHEMA,
    SECURITY_MASTER_PIT_SCHEMA,
    validate_table_schema,
)

__all__ = ["CNAshareParquetAdapter", "Default5mAggregator"]


class Default5mAggregator:
    """Reference 5m-to-daily intraday feature aggregator (open 30m VWAP + realized vol)."""

    def aggregate_5m_to_daily(self, bars_5m: pl.DataFrame) -> pl.DataFrame:
        required = {"trade_date", "bar_time", "asset_id", "close", "volume", "amount"}
        missing = required - set(bars_5m.columns)
        if missing:
            raise ValueError(f"bars_5m missing columns: {sorted(missing)}")

        norm_time = (
            pl.when(pl.col("bar_time").cast(pl.Utf8).str.len_chars() == 5)
            .then(pl.col("bar_time").cast(pl.Utf8) + pl.lit(":00"))
            .otherwise(pl.col("bar_time").cast(pl.Utf8))
        )
        ordered = bars_5m.sort(["asset_id", "trade_date", "bar_time"]).with_columns(
            (pl.col("close") / pl.col("close").shift(1).over(["asset_id", "trade_date"]) - 1.0)
            .pow(2)
            .alias("_ret_sq"),
            ((norm_time >= "09:30:00") & (norm_time <= "10:00:00")).alias("_in_open30"),
        )
        return ordered.group_by(["trade_date", "asset_id"]).agg(
            pl.when(pl.col("volume").filter(pl.col("_in_open30")).sum() > 0.0)
            .then(
                pl.col("amount").filter(pl.col("_in_open30")).sum()
                / pl.col("volume").filter(pl.col("_in_open30")).sum()
            )
            .otherwise(None)
            .alias("intraday_open30_vwap"),
            pl.col("_ret_sq").sum().sqrt().alias("intraday_rv"),
        )


class CNAshareParquetAdapter:
    """Loads A-share PIT Parquet tables with optional 5m intraday feature enrichment."""

    def __init__(
        self,
        *,
        bars_file: str = "bars_daily.parquet",
        adj_file: str = "adj_factors.parquet",
        master_file: str = "security_master_pit.parquet",
        bars_5m_file: str | None = None,
    ) -> None:
        self.bars_file = bars_file
        self.adj_file = adj_file
        self.master_file = master_file
        self.bars_5m_file = bars_5m_file

    def load_tables(self, source_dir: Path) -> RawPITTables:
        source_dir = Path(source_dir)
        bars = pl.read_parquet(source_dir / self.bars_file)
        adj = pl.read_parquet(source_dir / self.adj_file)
        master = pl.read_parquet(source_dir / self.master_file)

        if self.bars_5m_file is not None:
            path_5m = source_dir / self.bars_5m_file
            if path_5m.exists():
                agg = Default5mAggregator().aggregate_5m_to_daily(pl.read_parquet(path_5m))
                bars = bars.join(agg, on=["trade_date", "asset_id"], how="left")

        return RawPITTables(
            bars_daily=validate_table_schema(bars, BARS_DAILY_REQUIRED_SCHEMA, "bars_daily"),
            adj_factors=validate_table_schema(adj, ADJ_FACTORS_SCHEMA, "adj_factors"),
            security_master_pit=validate_table_schema(
                master, SECURITY_MASTER_PIT_SCHEMA, "security_master_pit"
            ),
        )
