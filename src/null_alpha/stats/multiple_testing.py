"""Multiple-testing falsification: arch SPA / StationaryBootstrap and Bailey-LdP (2014) DSR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from arch.bootstrap import SPA, StationaryBootstrap
from scipy import stats as scipy_stats

__all__ = [
    "DSRResult",
    "SPAResult",
    "compute_deflated_sharpe_ratio",
    "run_hansen_spa",
    "stationary_bootstrap_sharpe_ci",
]

_EULER_MASCHERONI = 0.5772156649015329


@dataclass(frozen=True)
class SPAResult:
    """Hansen (2005) Superior Predictive Ability / White's Reality Check test summary."""

    pvalue_consistent: float
    pvalue_lower: float
    pvalue_upper_wrc: float
    pvalue_target_model: float
    n_models: int
    n_obs: int
    block_size: int
    n_bootstrap: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "pvalue_consistent": self.pvalue_consistent,
            "pvalue_lower": self.pvalue_lower,
            "pvalue_upper_wrc": self.pvalue_upper_wrc,
            "pvalue_target_model": self.pvalue_target_model,
            "n_models": self.n_models,
            "n_obs": self.n_obs,
            "block_size": self.block_size,
            "n_bootstrap": self.n_bootstrap,
        }


@dataclass(frozen=True)
class DSRResult:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio summary."""

    dsr: float
    observed_sharpe_ann: float
    expected_max_sharpe_ann: float
    n_obs: int
    n_trials: int
    skewness: float
    excess_kurtosis: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "dsr": self.dsr,
            "observed_sharpe_ann": self.observed_sharpe_ann,
            "expected_max_sharpe_ann": self.expected_max_sharpe_ann,
            "n_obs": self.n_obs,
            "n_trials": self.n_trials,
            "skewness": self.skewness,
            "excess_kurtosis": self.excess_kurtosis,
        }


def run_hansen_spa(
    candidate_returns: np.ndarray,
    *,
    benchmark_returns: np.ndarray | None = None,
    target_col: int = 0,
    block_size: int | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> SPAResult:
    """Run Hansen SPA & White's Reality Check using ``arch.bootstrap.SPA``.

    ``candidate_returns`` has shape ``(T,)`` or ``(T, M)`` where larger return is better.
    Returns both the global family SPA p-values AND ``pvalue_target_model`` testing whether
    the audited candidate at ``target_col`` beats the benchmark after family adjustment.
    """
    models = np.asarray(candidate_returns, dtype=np.float64)
    if models.ndim == 1:
        models = models.reshape(-1, 1)
    T, M = models.shape

    if benchmark_returns is None:
        bench = np.zeros(T, dtype=np.float64)
    else:
        bench = np.asarray(benchmark_returns, dtype=np.float64).reshape(-1)
        if bench.size != T:
            raise ValueError(f"benchmark length {bench.size} != candidate length {T}")

    valid_rows = np.isfinite(bench) & np.all(np.isfinite(models), axis=1)
    bench = bench[valid_rows]
    models = models[valid_rows]
    n_obs = int(bench.size)
    if n_obs < 10 or M < 1 or not (0 <= target_col < M):
        return SPAResult(
            pvalue_consistent=1.0,
            pvalue_lower=1.0,
            pvalue_upper_wrc=1.0,
            pvalue_target_model=1.0,
            n_models=M,
            n_obs=n_obs,
            block_size=1,
            n_bootstrap=n_bootstrap,
        )

    excess = models - bench.reshape(-1, 1)
    if float(np.max(np.mean(excess, axis=0))) <= 0.0:
        return SPAResult(
            pvalue_consistent=1.0,
            pvalue_lower=1.0,
            pvalue_upper_wrc=1.0,
            pvalue_target_model=1.0,
            n_models=M,
            n_obs=n_obs,
            block_size=1,
            n_bootstrap=n_bootstrap,
        )

    stds = np.std(excess, axis=0)
    keep = stds > 1e-12
    if not np.any(keep):
        return SPAResult(
            pvalue_consistent=1.0,
            pvalue_lower=1.0,
            pvalue_upper_wrc=1.0,
            pvalue_target_model=1.0,
            n_models=M,
            n_obs=n_obs,
            block_size=1,
            n_bootstrap=n_bootstrap,
        )

    models_clean = models[:, keep]
    b_size = block_size if block_size is not None else max(2, round(n_obs ** (1.0 / 3.0)))
    rng = np.random.default_rng(seed)
    spa = SPA(
        -bench,
        -models_clean,
        block_size=b_size,
        reps=n_bootstrap,
        bootstrap="stationary",
        studentize=True,
        seed=rng,
    )
    spa.compute()
    pvals = spa.pvalues
    p_consistent = float(pvals["consistent"])

    # Compute target-model family-adjusted p-value so a strong prior trial cannot rescue a weak current factor
    target_excess = excess[:, target_col]
    target_mean = float(np.mean(target_excess))
    target_std = float(np.std(target_excess, ddof=1))
    if not keep[target_col] or target_mean <= 0.0 or target_std <= 1e-12:
        p_target = 1.0
    else:
        obs_t = target_mean / (target_std / math.sqrt(n_obs))
        # Recentered family excess matrix under H0 (mean 0 per model) resampled via StationaryBootstrap
        fam_excess = excess[:, keep]
        fam_centered = fam_excess - np.mean(fam_excess, axis=0, keepdims=True)
        fam_se = np.std(fam_excess, axis=0, ddof=1) / math.sqrt(n_obs)
        bs = StationaryBootstrap(b_size, fam_centered, seed=np.random.default_rng(seed + 101))
        ge_cnt = 0
        for (boot_mat,), _ in bs.bootstrap(n_bootstrap):
            boot_max_t = float(np.max(np.mean(boot_mat, axis=0) / np.maximum(fam_se, 1e-12)))
            if boot_max_t >= obs_t - 1e-12:
                ge_cnt += 1
        p_target = max(p_consistent, float((1.0 + ge_cnt) / (1.0 + n_bootstrap)))

    return SPAResult(
        pvalue_consistent=p_consistent,
        pvalue_lower=float(pvals["lower"]),
        pvalue_upper_wrc=float(pvals["upper"]),
        pvalue_target_model=float(min(1.0, p_target)),
        n_models=int(models_clean.shape[1]),
        n_obs=n_obs,
        block_size=b_size,
        n_bootstrap=n_bootstrap,
    )


def stationary_bootstrap_sharpe_ci(
    returns: np.ndarray,
    *,
    block_size: int | None = None,
    n_bootstrap: int = 500,
    ann_factor: float = 252.0,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 95% confidence interval for annualized Sharpe via ``arch.bootstrap.StationaryBootstrap``."""
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 10 or float(np.std(arr)) <= 1e-12:
        return {"sharpe_obs": 0.0, "ci_lower_95": 0.0, "ci_upper_95": 0.0}

    b_size = block_size if block_size is not None else max(2, round(n ** (1.0 / 3.0)))
    bs = StationaryBootstrap(b_size, arr, seed=np.random.default_rng(seed))
    sqrt_ann = math.sqrt(ann_factor)

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1))
        return float((np.mean(x) / sd) * sqrt_ann) if sd > 1e-12 else 0.0

    ci = bs.conf_int(_sr, reps=n_bootstrap, size=0.95, method="percentile")
    return {
        "sharpe_obs": _sr(arr),
        "ci_lower_95": float(ci[0, 0]),
        "ci_upper_95": float(ci[1, 0]),
    }


def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    *,
    n_trials: int = 1,
    trial_sharpes_period: np.ndarray | None = None,
    ann_factor: float = 252.0,
) -> DSRResult:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR in [0, 1]).

    Uses non-normal skewness/kurtosis adjustment and extreme-value threshold ``SR_0``
    calibrated from ``n_trials`` (and empirical cross-trial variance when available).
    """
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_obs = int(arr.size)
    if n_obs < 5 or n_trials < 1 or ann_factor <= 0.0:
        return DSRResult(0.0, 0.0, 0.0, n_obs, max(1, n_trials), 0.0, 0.0)

    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    if not math.isfinite(std_r) or std_r <= 1e-15:
        return DSRResult(0.0, 0.0, 0.0, n_obs, n_trials, 0.0, 0.0)

    sr_hat = mean_r / std_r
    sqrt_ann = math.sqrt(ann_factor)
    skew = float(scipy_stats.skew(arr, bias=False))
    ex_kurt = float(scipy_stats.kurtosis(arr, fisher=True, bias=False))

    if n_trials <= 1:
        sr_zero = 0.0
    else:
        # Cross-trial variance of period Sharpe ratios
        if trial_sharpes_period is not None:
            ts = np.asarray(trial_sharpes_period, dtype=np.float64)
            ts = ts[np.isfinite(ts)]
            var_trials = float(np.var(ts, ddof=1)) if ts.size >= 2 else (1.0 / (n_obs - 1.0))
        else:
            var_trials = 1.0 / (n_obs - 1.0)
        var_trials = max(var_trials, 1.0 / (n_obs - 1.0))

        nf = float(n_trials)
        p1 = min(1.0 - 1e-15, max(1e-15, 1.0 - 1.0 / nf))
        p2 = min(1.0 - 1e-15, max(1e-15, 1.0 - 1.0 / (nf * math.e)))
        sr_zero = math.sqrt(var_trials) * (
            (1.0 - _EULER_MASCHERONI) * float(scipy_stats.norm.ppf(p1))
            + _EULER_MASCHERONI * float(scipy_stats.norm.ppf(p2))
        )

    denom_var = 1.0 - skew * sr_hat + ((ex_kurt + 2.0) / 4.0) * (sr_hat * sr_hat)
    if not math.isfinite(denom_var) or denom_var <= 1e-12:
        dsr = 0.0
    else:
        z = ((sr_hat - sr_zero) * math.sqrt(n_obs - 1.0)) / math.sqrt(denom_var)
        dsr = float(scipy_stats.norm.cdf(z)) if math.isfinite(z) else 0.0

    return DSRResult(
        dsr=min(1.0, max(0.0, dsr)),
        observed_sharpe_ann=float(sr_hat * sqrt_ann),
        expected_max_sharpe_ann=float(sr_zero * sqrt_ann),
        n_obs=n_obs,
        n_trials=int(n_trials),
        skewness=skew,
        excess_kurtosis=ex_kurt,
    )
