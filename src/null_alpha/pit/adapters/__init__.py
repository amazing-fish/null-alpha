"""External market data adapters."""

from __future__ import annotations

from null_alpha.pit.adapters.base import Intraday5mAggregator, MarketDataAdapter, RawPITTables
from null_alpha.pit.adapters.cn_ashare import CNAshareParquetAdapter, Default5mAggregator
from null_alpha.pit.adapters.qlib_cn import (
    QlibBinCNAdapter,
    QlibIngestConfig,
    canonical_cn_asset_id,
    classify_cn_board,
    extract_qlib_archive,
    ingest_qlib_cn_snapshot,
    verify_qlib_archive,
)

__all__ = [
    "CNAshareParquetAdapter",
    "Default5mAggregator",
    "Intraday5mAggregator",
    "MarketDataAdapter",
    "QlibBinCNAdapter",
    "QlibIngestConfig",
    "RawPITTables",
    "canonical_cn_asset_id",
    "classify_cn_board",
    "extract_qlib_archive",
    "ingest_qlib_cn_snapshot",
    "verify_qlib_archive",
]
