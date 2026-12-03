"""External market data adapters."""

from __future__ import annotations

from null_alpha.pit.adapters.base import Intraday5mAggregator, MarketDataAdapter, RawPITTables
from null_alpha.pit.adapters.cn_ashare import CNAshareParquetAdapter, Default5mAggregator

__all__ = [
    "CNAshareParquetAdapter",
    "Default5mAggregator",
    "Intraday5mAggregator",
    "MarketDataAdapter",
    "RawPITTables",
]
