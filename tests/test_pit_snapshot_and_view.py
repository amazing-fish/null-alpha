"""Tests for immutable PIT Parquet snapshots, SHA-256 tamper detection, and PITPanelView."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from null_alpha.pit.adapters.cn_ashare import CNAshareParquetAdapter, Default5mAggregator
from null_alpha.pit.schema import ManifestIntegrityError
from null_alpha.pit.snapshot import load_snapshot
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.pit.view import PITPanelView


def test_snapshot_roundtrip_and_sha256_tamper_detection(tmp_path: Path) -> None:
    snap, _ = generate_synthetic_snapshot(
        tmp_path / "snap1",
        SyntheticConfig(n_assets=30, n_days=60, seed=11),
    )
    reloaded = load_snapshot(tmp_path / "snap1")
    assert reloaded.snapshot_id == snap.snapshot_id
    assert reloaded.manifest_sha256 == snap.manifest_sha256

    # DuckDB zero-copy query works on loaded snapshot
    con = reloaded.duckdb_connection()
    row_cnt = con.execute("SELECT COUNT(*) FROM bars_daily").fetchone()[0]
    assert row_cnt == snap.bars_daily.height
    con.close()

    # Tamper a single byte in bars_daily.parquet -> must raise ManifestIntegrityError
    bars_path = tmp_path / "snap1" / "bars_daily.parquet"
    data = bytearray(bars_path.read_bytes())
    data[-1] ^= 0xFF
    bars_path.write_bytes(bytes(data))

    with pytest.raises(ManifestIntegrityError):
        load_snapshot(tmp_path / "snap1")


def test_pit_panel_view_truncates_future_rows_and_masks_future_delist_dates(tmp_path: Path) -> None:
    snap, _ = generate_synthetic_snapshot(
        tmp_path / "snap_pit",
        SyntheticConfig(n_assets=50, n_days=120, delist_fraction=0.20, seed=19),
    )
    dates = snap.trade_dates
    cutoff = dates[40]
    view = PITPanelView(snap, as_of_date=cutoff)

    assert view.bars_daily["trade_date"].max() <= cutoff
    assert view.adj_factors["trade_date"].max() <= cutoff
    assert view.security_master_pit["trade_date"].max() <= cutoff

    # Any stock delisting strictly after cutoff MUST have delist_date masked to null in view
    future_delists = view.security_master_pit.filter(
        pl.col("delist_date").is_not_null() & (pl.col("delist_date") > cutoff)
    )
    assert future_delists.height == 0

    # Meanwhile the raw full snapshot actually had delistings after cutoff
    raw_future_delists = snap.security_master_pit.filter(
        (pl.col("trade_date") <= cutoff)
        & pl.col("delist_date").is_not_null()
        & (pl.col("delist_date") > cutoff)
    )
    assert raw_future_delists.height > 0


def test_cn_ashare_adapter_and_5m_aggregator_interface(tmp_path: Path) -> None:
    snap, _ = generate_synthetic_snapshot(
        tmp_path / "src_raw",
        SyntheticConfig(n_assets=10, n_days=15, seed=3),
    )
    d0 = snap.trade_dates[0]
    first_asset = str(snap.bars_daily["asset_id"][0])
    bars_5m = pl.DataFrame(
        {
            "trade_date": [d0] * 6,
            "bar_time": ["09:35", "09:40", "09:45", "09:50", "09:55", "10:00"],
            "asset_id": [first_asset] * 6,
            "close": [10.0, 10.1, 10.2, 10.15, 10.25, 10.3],
            "volume": [1000.0] * 6,
            "amount": [10000.0, 10100.0, 10200.0, 10150.0, 10250.0, 10300.0],
        }
    ).with_columns(pl.col("trade_date").cast(pl.Date))
    bars_5m.write_parquet(tmp_path / "src_raw" / "bars_5m.parquet")

    agg = Default5mAggregator().aggregate_5m_to_daily(bars_5m)
    assert agg.height == 1
    assert abs(float(agg["intraday_open30_vwap"][0]) - 10.1666666667) < 1e-6
    assert float(agg["intraday_rv"][0]) > 0.0

    adapter = CNAshareParquetAdapter(bars_5m_file="bars_5m.parquet")
    tables = adapter.load_tables(tmp_path / "src_raw")
    assert "intraday_open30_vwap" in tables.bars_daily.columns
    assert "intraday_rv" in tables.bars_daily.columns
