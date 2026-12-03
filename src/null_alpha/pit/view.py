"""Point-in-Time truncated read-only view and anti-lookahead factor contract."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import polars as pl

from null_alpha.pit.snapshot import PITSnapshot

__all__ = [
    "FactorFn",
    "FactorProtocol",
    "FactorSpec",
    "PITPanelView",
    "evaluate_factor_panel",
]


class PITPanelView:
    """Read-only PIT slice physically truncated at ``as_of_date``.

    Guarantees:
    1. No row with ``trade_date > as_of_date`` is accessible.
    2. Future ``delist_date > as_of_date`` values are masked to ``null`` so factors
       cannot peek at upcoming delistings.
    3. Adjusted price helper multiplies OHLCV prices by cumulative ``adj_factor``
       known on or before ``as_of_date`` (never using future split/dividend factors).
    """

    __slots__ = ("_adj", "_as_of_date", "_bars", "_joined_cache", "_master")

    def __init__(
        self,
        snapshot: PITSnapshot,
        as_of_date: dt.date | None = None,
    ) -> None:
        all_dates = snapshot.trade_dates
        cutoff = as_of_date if as_of_date is not None else all_dates[-1]
        self._as_of_date = cutoff
        self._bars = snapshot.bars_daily.filter(pl.col("trade_date") <= cutoff)
        self._adj = snapshot.adj_factors.filter(pl.col("trade_date") <= cutoff)
        self._master = (
            snapshot.security_master_pit.filter(pl.col("trade_date") <= cutoff).with_columns(
                pl.when(pl.col("delist_date").is_not_null() & (pl.col("delist_date") > cutoff))
                .then(pl.lit(None, dtype=pl.Date))
                .otherwise(pl.col("delist_date"))
                .alias("delist_date")
            )
        )
        self._joined_cache: pl.DataFrame | None = None

    @property
    def as_of_date(self) -> dt.date:
        return self._as_of_date

    @property
    def bars_daily(self) -> pl.DataFrame:
        return self._bars.clone()

    @property
    def adj_factors(self) -> pl.DataFrame:
        return self._adj.clone()

    @property
    def security_master_pit(self) -> pl.DataFrame:
        return self._master.clone()

    def panel(self, *, with_adjusted_prices: bool = True) -> pl.DataFrame:
        """Return joined PIT daily panel up to ``as_of_date`` with optional PIT-adjusted prices."""
        if self._joined_cache is None:
            joined = (
                self._bars.join(self._adj, on=["trade_date", "asset_id"], how="inner")
                .join(self._master, on=["trade_date", "asset_id"], how="inner")
                .sort(["asset_id", "trade_date"])
            )
            joined = joined.with_columns(
                (pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
                (pl.col("high") * pl.col("adj_factor")).alias("adj_high"),
                (pl.col("low") * pl.col("adj_factor")).alias("adj_low"),
                (pl.col("close") * pl.col("adj_factor")).alias("adj_close"),
                (pl.col("vwap") * pl.col("adj_factor")).alias("adj_vwap"),
            ).with_columns(
                (pl.col("adj_close") / pl.col("adj_close").shift(1).over("asset_id") - 1.0).alias(
                    "daily_ret"
                )
            )
            self._joined_cache = joined.sort(["trade_date", "asset_id"])
        if with_adjusted_prices:
            return self._joined_cache.clone()
        return self._joined_cache.drop(
            ["adj_open", "adj_high", "adj_low", "adj_close", "adj_vwap", "daily_ret"]
        )


FactorFn = Callable[[PITPanelView, Mapping[str, Any]], pl.DataFrame]


class FactorProtocol(Protocol):
    """Protocol for any causal cross-sectional factor callable."""

    def __call__(self, view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame: ...


@dataclass(frozen=True)
class FactorSpec:
    """Named factor definition with default parameters and optional 2D ablation grid."""

    name: str
    fn: FactorFn
    params: dict[str, Any] = field(default_factory=dict)
    direction: int = 1  # +1: higher factor -> higher expected return; -1: lower -> higher
    param_grid: dict[str, list[Any]] | None = None
    description: str = ""


def evaluate_factor_panel(
    factor: FactorSpec,
    view: PITPanelView,
    *,
    params_override: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Evaluate a factor against a PITPanelView and normalize output to (trade_date, asset_id, factor_value)."""
    merged_params = dict(factor.params)
    if params_override:
        merged_params.update(params_override)

    raw = factor.fn(view, merged_params)
    if not isinstance(raw, pl.DataFrame):
        raise TypeError(f"Factor '{factor.name}' must return polars.DataFrame, got {type(raw).__name__}")

    required = {"trade_date", "asset_id", "factor_value"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Factor '{factor.name}' output missing required columns: {sorted(missing)}")

    out = (
        raw.select(
            pl.col("trade_date").cast(pl.Date),
            pl.col("asset_id").cast(pl.Utf8),
            (pl.col("factor_value").cast(pl.Float64) * float(factor.direction)).alias("factor_value"),
        )
        .filter(pl.col("trade_date") <= view.as_of_date)
        .with_columns(
            pl.when(pl.col("factor_value").is_finite())
            .then(pl.col("factor_value"))
            .otherwise(None)
            .alias("factor_value")
        )
        .sort(["trade_date", "asset_id"])
    )
    dup_count = out.height - out.unique(subset=["trade_date", "asset_id"]).height
    if dup_count > 0:
        raise ValueError(
            f"Factor '{factor.name}' has {dup_count} duplicate (trade_date, asset_id) rows"
        )
    return out
