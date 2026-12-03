"""Expanded China A-share mainboard price-volume trial factors (strictly causal PITPanelView)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from null_alpha.pit.view import FactorSpec, PITPanelView

__all__ = [
    "PRICE_VOLUME_ZOO",
    "amp20_factor_fn",
    "get_price_volume_factor",
    "intraday_rev20_factor_fn",
    "overnight_rev20_factor_fn",
    "pv_corr20_factor_fn",
    "skew20_factor_fn",
    "vol_shock20_factor_fn",
]


def pv_corr20_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Price-Volume Divergence: negative rolling correlation between adj_close and log(volume+1)."""
    window = int(params.get("window", 20))
    lag = int(params.get("lag", 0))
    min_s = max(5, window // 2)
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    df = panel.with_columns(
        pl.col("adj_close").alias("_p"),
        (pl.col("volume").clip(lower_bound=0.0) + 1.0).log().alias("_lv"),
    ).with_columns(
        pl.col("_p").rolling_mean(window_size=window, min_samples=min_s).over("asset_id").alias("_mp"),
        pl.col("_lv").rolling_mean(window_size=window, min_samples=min_s).over("asset_id").alias("_mv"),
        (pl.col("_p") * pl.col("_lv"))
        .rolling_mean(window_size=window, min_samples=min_s)
        .over("asset_id")
        .alias("_mpv"),
        pl.col("_p").rolling_std(window_size=window, min_samples=min_s, ddof=0).over("asset_id").alias("_sp"),
        pl.col("_lv").rolling_std(window_size=window, min_samples=min_s, ddof=0).over("asset_id").alias("_sv"),
    )
    corr = (pl.col("_mpv") - pl.col("_mp") * pl.col("_mv")) / pl.max_horizontal(
        pl.col("_sp") * pl.col("_sv"), pl.lit(1e-12)
    )
    val_expr = (-corr.clip(-1.0, 1.0)).alias("_raw_val")
    df = df.with_columns(val_expr)
    if lag > 0:
        df = df.with_columns(pl.col("_raw_val").shift(lag).over("asset_id").alias("factor_value"))
    else:
        df = df.with_columns(pl.col("_raw_val").alias("factor_value"))
    return df.select(["trade_date", "asset_id", "factor_value"])


def amp20_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Low Intraday Amplitude: negative rolling mean of (high - low) / prev_close."""
    window = int(params.get("window", 20))
    min_s = max(5, window // 2)
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    df = panel.with_columns(
        pl.col("close").shift(1).over("asset_id").alias("_prev_c"),
    ).with_columns(
        pl.when(pl.col("_prev_c") > 0.0)
        .then((pl.col("high") - pl.col("low")).clip(lower_bound=0.0) / pl.col("_prev_c"))
        .otherwise(None)
        .alias("_amp")
    )
    return (
        df.with_columns(
            (-pl.col("_amp").rolling_mean(window_size=window, min_samples=min_s).over("asset_id")).alias(
                "factor_value"
            )
        )
        .select(["trade_date", "asset_id", "factor_value"])
    )


def overnight_rev20_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Overnight Gap Reversal: negative rolling mean of overnight return (adj_open / prev_adj_close - 1)."""
    window = int(params.get("window", 20))
    min_s = max(5, window // 2)
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    df = panel.with_columns(
        pl.col("adj_close").shift(1).over("asset_id").alias("_prev_ac"),
    ).with_columns(
        pl.when(pl.col("_prev_ac") > 0.0)
        .then((pl.col("adj_open") / pl.col("_prev_ac") - 1.0).clip(-0.25, 0.25))
        .otherwise(None)
        .alias("_ovn")
    )
    return (
        df.with_columns(
            (-pl.col("_ovn").rolling_mean(window_size=window, min_samples=min_s).over("asset_id")).alias(
                "factor_value"
            )
        )
        .select(["trade_date", "asset_id", "factor_value"])
    )


def intraday_rev20_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Intraday Return Reversal: negative rolling mean of intraday return (close / open - 1)."""
    window = int(params.get("window", 20))
    min_s = max(5, window // 2)
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    df = panel.with_columns(
        pl.when(pl.col("open") > 0.0)
        .then((pl.col("close") / pl.col("open") - 1.0).clip(-0.25, 0.25))
        .otherwise(None)
        .alias("_intra")
    )
    return (
        df.with_columns(
            (-pl.col("_intra").rolling_mean(window_size=window, min_samples=min_s).over("asset_id")).alias(
                "factor_value"
            )
        )
        .select(["trade_date", "asset_id", "factor_value"])
    )


def vol_shock20_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Volume Contraction / Liquidity Shock: negative log ratio of short-term to long-term amount."""
    short_w = int(params.get("short_window", 5))
    long_w = int(params.get("long_window", 20))
    if short_w >= long_w:
        long_w = short_w + 5
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    df = panel.with_columns(
        pl.col("amount").clip(lower_bound=1.0).alias("_amt"),
    ).with_columns(
        pl.col("_amt")
        .rolling_mean(window_size=short_w, min_samples=max(2, short_w // 2))
        .over("asset_id")
        .alias("_amt_s"),
        pl.col("_amt")
        .rolling_mean(window_size=long_w, min_samples=max(5, long_w // 2))
        .over("asset_id")
        .alias("_amt_l"),
    )
    return (
        df.with_columns(
            (-(pl.col("_amt_s") / pl.max_horizontal(pl.col("_amt_l"), pl.lit(1.0))).log()).alias(
                "factor_value"
            )
        )
        .select(["trade_date", "asset_id", "factor_value"])
    )


def skew20_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Lottery Aversion / Return Skewness: negative rolling skewness of daily adjusted returns."""
    window = int(params.get("window", 20))
    min_s = max(8, window // 2)
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    df = panel.with_columns(
        pl.col("daily_ret").clip(-0.25, 0.25).alias("_r"),
    ).with_columns(
        pl.col("_r").rolling_mean(window_size=window, min_samples=min_s).over("asset_id").alias("_m1"),
        (pl.col("_r") ** 2).rolling_mean(window_size=window, min_samples=min_s).over("asset_id").alias("_m2"),
        (pl.col("_r") ** 3).rolling_mean(window_size=window, min_samples=min_s).over("asset_id").alias("_m3"),
    ).with_columns(
        (pl.col("_m2") - pl.col("_m1") ** 2).clip(lower_bound=1e-12).alias("_var"),
        (pl.col("_m3") - 3.0 * pl.col("_m1") * pl.col("_m2") + 2.0 * (pl.col("_m1") ** 3)).alias("_mu3"),
    )
    return (
        df.with_columns(
            (-(pl.col("_mu3") / (pl.col("_var") ** 1.5)).clip(-5.0, 5.0)).alias("factor_value")
        )
        .select(["trade_date", "asset_id", "factor_value"])
    )


PRICE_VOLUME_ZOO: dict[str, FactorSpec] = {
    "pv_corr20": FactorSpec(
        name="pv_corr20",
        fn=pv_corr20_factor_fn,
        params={"window": 20, "lag": 0},
        param_grid={"window": [10, 15, 20, 30], "lag": [0, 1]},
        description="20-day Price-Volume Correlation Divergence (-corr(close, log_vol))",
    ),
    "amp20": FactorSpec(
        name="amp20",
        fn=amp20_factor_fn,
        params={"window": 20},
        param_grid={"window": [10, 15, 20, 30, 40]},
        description="20-day Negative Mean Intraday Amplitude (-(high-low)/prev_close)",
    ),
    "overnight_rev20": FactorSpec(
        name="overnight_rev20",
        fn=overnight_rev20_factor_fn,
        params={"window": 20},
        param_grid={"window": [5, 10, 15, 20, 30]},
        description="20-day Overnight Return Reversal (-mean(open/prev_close - 1))",
    ),
    "intraday_rev20": FactorSpec(
        name="intraday_rev20",
        fn=intraday_rev20_factor_fn,
        params={"window": 20},
        param_grid={"window": [5, 10, 15, 20, 30]},
        description="20-day Intraday Return Reversal (-mean(close/open - 1))",
    ),
    "vol_shock20": FactorSpec(
        name="vol_shock20",
        fn=vol_shock20_factor_fn,
        params={"short_window": 5, "long_window": 20},
        param_grid={"short_window": [3, 5, 10], "long_window": [20, 30, 40]},
        description="Abnormal Amount Contraction (-log(mean_amt_5d / mean_amt_20d))",
    ),
    "skew20": FactorSpec(
        name="skew20",
        fn=skew20_factor_fn,
        params={"window": 20},
        param_grid={"window": [15, 20, 30, 40, 60]},
        description="20-day Negative Daily Return Skewness (Lottery Aversion)",
    ),
}


def get_price_volume_factor(name: str) -> FactorSpec:
    if name not in PRICE_VOLUME_ZOO:
        raise KeyError(f"Unknown price-volume factor {name!r}; available: {sorted(PRICE_VOLUME_ZOO)}")
    return PRICE_VOLUME_ZOO[name]
