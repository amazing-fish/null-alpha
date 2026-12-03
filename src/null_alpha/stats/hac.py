"""Overlapping-window Newey-West HAC variance, t-stat, and ICIR estimators."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats

__all__ = ["HACSummary", "newey_west_summary", "recommended_nw_lags"]


@dataclass(frozen=True)
class HACSummary:
    """Newey-West HAC inference for a (possibly overlapping) time series."""

    n_obs: int
    mean: float
    std: float
    nw_se: float
    t_stat: float
    p_value: float
    icir: float
    lags: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_obs": self.n_obs,
            "mean": self.mean,
            "std": self.std,
            "nw_se": self.nw_se,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "icir": self.icir,
            "lags": self.lags,
        }


def recommended_nw_lags(n_obs: int, horizon: int = 1) -> int:
    """Automatic Bartlett kernel bandwidth for h-step overlapping observations."""
    if n_obs <= 2:
        return 0
    newey_west_rule = math.floor(4.0 * ((n_obs / 100.0) ** (2.0 / 9.0)))
    overlap_floor = max(0, int(horizon) - 1)
    return min(n_obs - 2, max(overlap_floor, newey_west_rule))


def newey_west_summary(
    series: np.ndarray,
    *,
    horizon: int = 1,
    lags: int | None = None,
) -> HACSummary:
    """Compute Newey-West (1987) HAC standard error, two-sided t-stat, p-value, and ICIR.

    Fail-closed on degenerate inputs (< 3 finite values or near-zero variance).
    """
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 3:
        return HACSummary(
            n_obs=n, mean=0.0, std=0.0, nw_se=0.0, t_stat=0.0, p_value=1.0, icir=0.0, lags=0
        )

    mean = float(np.mean(arr))
    centered = arr - mean
    sample_var = float(np.dot(centered, centered) / (n - 1))
    std = math.sqrt(max(sample_var, 0.0))
    if std <= 1e-15:
        return HACSummary(
            n_obs=n, mean=mean, std=0.0, nw_se=0.0, t_stat=0.0, p_value=1.0, icir=0.0, lags=0
        )

    max_lag = recommended_nw_lags(n, horizon=horizon) if lags is None else min(n - 2, max(0, int(lags)))

    # Long-run variance omega = gamma_0 + 2 * sum_{l=1..L} w_l * gamma_l
    gamma_0 = float(np.dot(centered, centered) / n)
    omega = gamma_0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - (lag / (max_lag + 1.0))
        gamma_l = float(np.dot(centered[lag:], centered[:-lag]) / n)
        omega += 2.0 * weight * gamma_l

    # Guard against finite-sample negative variance estimates (fallback to unadjusted variance)
    if not math.isfinite(omega) or omega <= 0.0:
        omega = gamma_0

    # Small-sample degrees-of-freedom adjustment n / (n - 1)
    nw_var_mean = (omega / n) * (n / (n - 1.0))
    nw_se = math.sqrt(max(nw_var_mean, 0.0))
    if nw_se <= 1e-15:
        t_stat = 0.0
        p_val = 1.0
    else:
        t_stat = mean / nw_se
        p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n - 1))

    # Annualization-free period ICIR (mean / std), plus HAC-adjusted effective ICIR = t_stat / sqrt(n)
    icir = mean / std
    return HACSummary(
        n_obs=n,
        mean=mean,
        std=std,
        nw_se=nw_se,
        t_stat=float(t_stat),
        p_value=p_val,
        icir=float(icir),
        lags=max_lag,
    )
