"""Adapter protocols for external market panels and future 5m intraday aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import polars as pl

__all__ = ["Intraday5mAggregator", "MarketDataAdapter", "RawPITTables"]


@dataclass(frozen=True)
class RawPITTables:
    """Normalized pre-snapshot tables produced by any external market data adapter."""

    bars_daily: pl.DataFrame
    adj_factors: pl.DataFrame
    security_master_pit: pl.DataFrame


class Intraday5mAggregator(Protocol):
    """Reserved interface for aggregating 5-minute bars into daily execution/volatility features."""

    def aggregate_5m_to_daily(self, bars_5m: pl.DataFrame) -> pl.DataFrame:
        """Return (trade_date, asset_id, intraday_open30_vwap, intraday_rv) aligned to daily bars."""
        ...


class MarketDataAdapter(Protocol):
    """Protocol for converting external Parquet warehouses into PITSnapshot tables."""

    def load_tables(self, source_dir: Path) -> RawPITTables: ...
