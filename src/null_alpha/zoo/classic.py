"""Golden Calibration Zoo: classic cross-sectional anomalies (OpenSourceAP/CrossSection)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from null_alpha.pit.view import FactorSpec, PITPanelView

__all__ = [
    "GOLDEN_ZOO",
    "amihud_factor_fn",
    "get_golden_factor",
    "ivol_factor_fn",
    "rev21_factor_fn",
]


def rev21_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Short-Term Reversal (Jegadeesh 1990): negative cumulative return over lookback window."""
    lookback = int(params.get("lookback", 21))
    skip = int(params.get("skip_days", 0))
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    p_end = pl.col("adj_close").shift(skip).over("asset_id") if skip > 0 else pl.col("adj_close")
    p_start = pl.col("adj_close").shift(lookback + skip).over("asset_id")
    return panel.with_columns((-(p_end / p_start - 1.0)).alias("factor_value")).select(
        ["trade_date", "asset_id", "factor_value"]
    )


def ivol_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Idiosyncratic Volatility anomaly (Ang et al. 2006): negative rolling CAPM residual vol."""
    window = int(params.get("window", 21))
    beta_win = int(params.get("beta_window", 60))
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    mkt = (
        panel.group_by("trade_date")
        .agg(pl.col("daily_ret").mean().alias("_mkt_ret"))
        .sort("trade_date")
    )
    df = panel.join(mkt, on="trade_date", how="left").sort(["asset_id", "trade_date"])
    min_b = max(10, beta_win // 3)
    df = df.with_columns(
        pl.col("daily_ret").rolling_mean(window_size=beta_win, min_samples=min_b).over("asset_id").alias("_ri"),
        pl.col("_mkt_ret").rolling_mean(window_size=beta_win, min_samples=min_b).over("asset_id").alias("_rm"),
        (pl.col("daily_ret") * pl.col("_mkt_ret"))
        .rolling_mean(window_size=beta_win, min_samples=min_b)
        .over("asset_id")
        .alias("_rirm"),
        (pl.col("_mkt_ret") ** 2)
        .rolling_mean(window_size=beta_win, min_samples=min_b)
        .over("asset_id")
        .alias("_rm2"),
    ).with_columns(
        (
            (pl.col("_rirm") - pl.col("_ri") * pl.col("_rm"))
            / pl.max_horizontal(pl.col("_rm2") - pl.col("_rm") ** 2, pl.lit(1e-10))
        )
        .clip(-3.0, 5.0)
        .fill_null(1.0)
        .alias("_beta")
    )
    return (
        df.with_columns((pl.col("daily_ret") - pl.col("_beta") * pl.col("_mkt_ret")).alias("_eps"))
        .with_columns(
            (-pl.col("_eps").rolling_std(window_size=window, min_samples=max(5, window // 2)).over("asset_id")).alias(
                "factor_value"
            )
        )
        .select(["trade_date", "asset_id", "factor_value"])
    )


def amihud_factor_fn(view: PITPanelView, params: Mapping[str, Any]) -> pl.DataFrame:
    """Amihud (2002) Illiquidity anomaly: log rolling mean of |ret| / dollar_volume."""
    window = int(params.get("window", 21))
    eps_amt = float(params.get("min_amount", 1e4))
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    return (
        panel.with_columns(
            (pl.col("daily_ret").abs() / pl.col("amount").clip(lower_bound=eps_amt)).alias("_illiq")
        )
        .with_columns(
            (
                pl.col("_illiq")
                .rolling_mean(window_size=window, min_samples=max(5, window // 2))
                .over("asset_id")
                + 1e-18
            )
            .log()
            .alias("factor_value")
        )
        .select(["trade_date", "asset_id", "factor_value"])
    )


GOLDEN_ZOO: dict[str, FactorSpec] = {
    "rev21": FactorSpec(
        name="rev21",
        fn=rev21_factor_fn,
        params={"lookback": 21, "skip_days": 0},
        param_grid={"lookback": [10, 15, 21, 30], "skip_days": [0, 1, 2]},
        description="21-day Short-Term Reversal (Jegadeesh 1990)",
    ),
    "ivol": FactorSpec(
        name="ivol",
        fn=ivol_factor_fn,
        params={"window": 21, "beta_window": 60},
        param_grid={"window": [15, 21, 30], "beta_window": [40, 60, 90]},
        description="21-day Idiosyncratic Volatility Anomaly (Ang et al. 2006, negative sign)",
    ),
    "amihud": FactorSpec(
        name="amihud",
        fn=amihud_factor_fn,
        params={"window": 21, "min_amount": 1e4},
        param_grid={"window": [10, 15, 21, 30, 42]},
        description="21-day Amihud Illiquidity Premium (Amihud 2002)",
    ),
}


def get_golden_factor(name: str) -> FactorSpec:
    if name not in GOLDEN_ZOO:
        raise KeyError(f"Unknown golden factor {name!r}; available: {sorted(GOLDEN_ZOO)}")
    return GOLDEN_ZOO[name]
