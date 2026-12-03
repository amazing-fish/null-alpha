"""Cross-sectional MAD winsorization, industry/size neutralization, and 5-style orthogonalization."""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = [
    "STYLE_COLUMNS",
    "compute_pit_style_exposures",
    "mad_winsorize_array",
    "neutralize_factor_panel",
]

STYLE_COLUMNS: tuple[str, ...] = ("size", "beta", "momentum", "resid_vol", "total_vol", "liquidity")


def mad_winsorize_array(values: np.ndarray, *, n_mad: float = 5.0) -> np.ndarray:
    """Clip finite values to median +/- n_mad * 1.4826 * MAD."""
    out = np.array(values, dtype=np.float64, copy=True)
    valid = np.isfinite(out)
    if valid.sum() < 3:
        return out
    med = float(np.median(out[valid]))
    mad = float(np.median(np.abs(out[valid] - med)))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        sd = float(np.std(out[valid]))
        if sd <= 1e-12:
            return out
        scale = sd
    lo = med - n_mad * scale
    hi = med + n_mad * scale
    out[valid] = np.clip(out[valid], lo, hi)
    return out


def compute_pit_style_exposures(panel: pl.DataFrame) -> pl.DataFrame:
    """Compute 5 causal PIT style exposures (size, beta, momentum, resid_vol, liquidity).

    Strictly uses information available on or before each ``trade_date``.
    Expects ``panel`` from ``PITPanelView.panel(with_adjusted_prices=True)``.
    """
    ordered = panel.sort(["asset_id", "trade_date"])

    # Equal-weight market daily return per date
    mkt = (
        ordered.group_by("trade_date")
        .agg(pl.col("daily_ret").mean().alias("_mkt_ret"))
        .sort("trade_date")
    )
    df = ordered.join(mkt, on="trade_date", how="left").sort(["asset_id", "trade_date"])

    # Rolling 60d CAPM beta: Cov(r_i, r_m) / Var(r_m)
    df = df.with_columns(
        pl.col("daily_ret").rolling_mean(window_size=60, min_samples=20).over("asset_id").alias("_ri_m"),
        pl.col("_mkt_ret").rolling_mean(window_size=60, min_samples=20).over("asset_id").alias("_rm_m"),
        (pl.col("daily_ret") * pl.col("_mkt_ret"))
        .rolling_mean(window_size=60, min_samples=20)
        .over("asset_id")
        .alias("_rirm_m"),
        (pl.col("_mkt_ret") * pl.col("_mkt_ret"))
        .rolling_mean(window_size=60, min_samples=20)
        .over("asset_id")
        .alias("_rm2_m"),
    ).with_columns(
        (
            (pl.col("_rirm_m") - pl.col("_ri_m") * pl.col("_rm_m"))
            / pl.max_horizontal(pl.col("_rm2_m") - pl.col("_rm_m") ** 2, pl.lit(1e-10))
        )
        .clip(-3.0, 5.0)
        .fill_null(1.0)
        .alias("beta")
    )

    # Residual volatility (21d rolling std of CAPM residual)
    df = df.with_columns(
        (pl.col("daily_ret") - pl.col("beta") * pl.col("_mkt_ret")).alias("_capm_resid")
    ).with_columns(
        pl.col("float_mkt_cap").clip(lower_bound=1.0).log().alias("size"),
        (
            pl.col("adj_close").shift(5).over("asset_id")
            / pl.col("adj_close").shift(65).over("asset_id")
            - 1.0
        )
        .fill_null(
            pl.col("adj_close") / pl.col("adj_close").shift(21).over("asset_id") - 1.0
        )
        .alias("momentum"),
        pl.col("_capm_resid")
        .rolling_std(window_size=21, min_samples=10)
        .over("asset_id")
        .alias("resid_vol"),
        pl.col("daily_ret")
        .rolling_std(window_size=21, min_samples=10)
        .over("asset_id")
        .alias("total_vol"),
        (pl.col("adv_20d").clip(lower_bound=1.0) / pl.col("float_mkt_cap").clip(lower_bound=1.0))
        .log()
        .alias("liquidity"),
    )

    return df.select(
        ["trade_date", "asset_id", "industry_l1", *STYLE_COLUMNS]
    ).sort(["trade_date", "asset_id"])


def _zscore_valid(arr: np.ndarray) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if valid.sum() < 2:
        return out
    mu = float(np.mean(arr[valid]))
    sd = float(np.std(arr[valid]))
    if sd <= 1e-12:
        return np.where(valid, 0.0, np.nan)
    out[valid] = (arr[valid] - mu) / sd
    return out


def _ols_residualize(y: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Return OLS residuals y - X beta on finite rows; preserves NaN on invalid rows."""
    out = np.full_like(y, np.nan, dtype=np.float64)
    valid = np.isfinite(y) & np.all(np.isfinite(design), axis=1)
    n_valid = int(valid.sum())
    if n_valid <= design.shape[1] + 2:
        # Fail-closed: never return untreated raw factor values as orthogonalized residuals
        return out
    yv = y[valid]
    xv = design[valid]
    coef, *_ = np.linalg.lstsq(xv, yv, rcond=None)
    resid = yv - xv @ coef
    resid_sd = float(np.std(resid))
    if resid_sd <= 1e-12:
        out[valid] = 0.0
    else:
        out[valid] = (resid - float(np.mean(resid))) / resid_sd
    return out


def neutralize_factor_panel(
    factor_df: pl.DataFrame,
    style_df: pl.DataFrame,
    *,
    n_mad: float = 5.0,
    style_columns: tuple[str, ...] = STYLE_COLUMNS,
    industry_col: str | None = "industry_l1",
) -> pl.DataFrame:
    """Produce winsorized raw, industry+size neutralized, and multi-style orthogonalized signals.

    Returns ``(trade_date, asset_id, factor_raw, factor_neutral, factor_ortho)``.
    """
    joined = (
        factor_df.join(style_df, on=["trade_date", "asset_id"], how="inner")
        .sort(["trade_date", "asset_id"])
    )
    if joined.height == 0:
        return pl.DataFrame(
            schema={
                "trade_date": pl.Date,
                "asset_id": pl.Utf8,
                "factor_raw": pl.Float64,
                "factor_neutral": pl.Float64,
                "factor_ortho": pl.Float64,
            }
        )

    active_styles = tuple(col for col in style_columns if col in joined.columns)
    use_industry = industry_col is not None and industry_col in joined.columns

    dates_out: list = []
    assets_out: list[str] = []
    raw_out: list[np.ndarray] = []
    neut_out: list[np.ndarray] = []
    ortho_out: list[np.ndarray] = []

    for _, grp in joined.group_by("trade_date", maintain_order=True):
        n = grp.height
        y = grp["factor_value"].to_numpy().astype(np.float64, copy=False)
        y_win = mad_winsorize_array(y, n_mad=n_mad)
        y_raw = _zscore_valid(y_win)

        if use_industry:
            inds = grp[industry_col].to_list()
            uniq_inds = sorted(set(inds))
            ind_map = {name: i for i, name in enumerate(uniq_inds)}
            ind_mat = np.zeros((n, len(uniq_inds)), dtype=np.float64)
            for row_i, name in enumerate(inds):
                ind_mat[row_i, ind_map[name]] = 1.0
        else:
            ind_mat = np.ones((n, 1), dtype=np.float64)

        style_cols: list[np.ndarray] = []
        for col in active_styles:
            arr = grp[col].to_numpy().astype(np.float64, copy=True)
            arr = mad_winsorize_array(arr, n_mad=n_mad)
            fin = np.isfinite(arr)
            if fin.any():
                med = float(np.median(arr[fin]))
                arr[~fin] = med
            else:
                arr[:] = 0.0
            arr = _zscore_valid(arr)
            arr = np.nan_to_num(arr, nan=0.0)
            style_cols.append(arr)

        if style_cols:
            size_vec = style_cols[0].reshape(-1, 1)
            all_styles = np.column_stack(style_cols)
            x_ind_size = np.hstack([ind_mat, size_vec])
            x_ortho = np.hstack([ind_mat, all_styles])
        else:
            x_ind_size = ind_mat
            x_ortho = ind_mat

        y_neut = _ols_residualize(y_win, x_ind_size)
        y_ortho = _ols_residualize(y_win, x_ortho)

        dates_out.extend(grp["trade_date"].to_list())
        assets_out.extend(grp["asset_id"].to_list())
        raw_out.append(y_raw)
        neut_out.append(y_neut)
        ortho_out.append(y_ortho)

    return pl.DataFrame(
        {
            "trade_date": dates_out,
            "asset_id": assets_out,
            "factor_raw": np.concatenate(raw_out),
            "factor_neutral": np.concatenate(neut_out),
            "factor_ortho": np.concatenate(ortho_out),
        }
    ).with_columns(pl.col("trade_date").cast(pl.Date))
