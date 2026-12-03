"""Gate 1: Causal invariance probe, multi-style orthogonalization, and fast IC/quantile screening."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy import stats as scipy_stats

from null_alpha.contracts.verdict import (
    GateCheck,
    GateResult,
    GateStatus,
    GateThresholds,
    aggregate_status,
)
from null_alpha.pit.snapshot import PITSnapshot
from null_alpha.pit.view import FactorSpec, PITPanelView, evaluate_factor_panel
from null_alpha.profiles.base import MarketProfile
from null_alpha.stats.hac import newey_west_summary
from null_alpha.stats.neutralize import (
    STYLE_COLUMNS,
    compute_pit_style_exposures,
    neutralize_factor_panel,
)

__all__ = [
    "CausalCheckResult",
    "Gate1Artifacts",
    "check_causal_invariance",
    "run_gate1_hygiene",
]


@dataclass(frozen=True)
class CausalCheckResult:
    """Result of truncating the PIT panel at multiple check dates and re-evaluating."""

    passed: bool
    n_probes: int
    n_failed: int
    max_abs_diff: float
    mismatched_assets_total: int
    probe_dates: tuple[str, ...]
    failure_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_probes": self.n_probes,
            "n_failed": self.n_failed,
            "max_abs_diff": self.max_abs_diff,
            "mismatched_assets_total": self.mismatched_assets_total,
            "probe_dates": list(self.probe_dates),
            "failure_detail": self.failure_detail,
        }


@dataclass(frozen=True)
class Gate1Artifacts:
    """Gate 1 structured verdict plus reusable normalized factor & IC panels for downstream gates."""

    result: GateResult
    normalized_panel: pl.DataFrame
    daily_ic_raw: dict[int, pl.DataFrame]
    daily_ic_ortho: dict[int, pl.DataFrame]


def check_causal_invariance(
    snapshot: PITSnapshot,
    factor: FactorSpec,
    *,
    as_of_end: dt.date | None = None,
    probe_start: dt.date | None = None,
    full_factor_df: pl.DataFrame | None = None,
    n_probes: int = 5,
    tol: float = 1e-12,
) -> CausalCheckResult:
    """Verify ``factor(data[:t])[t] == factor(data[:T])[t]`` across multiple sampled probe dates."""
    end_date = as_of_end if as_of_end is not None else snapshot.is_end_date
    dates = [d for d in snapshot.trade_dates if d <= end_date]
    if len(dates) < 10:
        return CausalCheckResult(
            passed=False,
            n_probes=0,
            n_failed=1,
            max_abs_diff=float("inf"),
            mismatched_assets_total=0,
            probe_dates=(),
            failure_detail="Insufficient trading dates (<10) for causal invariance probe",
        )

    if full_factor_df is None:
        full_view = PITPanelView(snapshot, as_of_date=end_date)
        full_factor_df = evaluate_factor_panel(factor, full_view)

    # Pick interior probe dates (never the very last date, so 1-bar future leakage is exposed)
    if probe_start is not None:
        cand_indices = [i for i, d in enumerate(dates[:-1]) if d >= probe_start]
        if cand_indices:
            pos = np.linspace(0, len(cand_indices) - 1, max(1, min(n_probes, len(cand_indices))))
            probe_indices = sorted({cand_indices[round(p)] for p in pos})
        else:
            probe_indices = [len(dates) - 2]
    else:
        quantiles = np.linspace(0.35, 0.92, max(1, n_probes))
        probe_indices = sorted({min(len(dates) - 2, max(2, round(q * (len(dates) - 1)))) for q in quantiles})
    probe_dates = [dates[i] for i in probe_indices]

    max_diff = 0.0
    n_failed = 0
    mismatched_total = 0
    first_detail: str | None = None

    for p_date in probe_dates:
        trunc_view = PITPanelView(snapshot, as_of_date=p_date)
        trunc_df = evaluate_factor_panel(factor, trunc_view)

        lhs = trunc_df.filter(pl.col("trade_date") == p_date).select(
            "asset_id", pl.col("factor_value").alias("trunc_val")
        )
        rhs = full_factor_df.filter(pl.col("trade_date") == p_date).select(
            "asset_id", pl.col("factor_value").alias("full_val")
        )
        merged = lhs.join(rhs, on="asset_id", how="full", coalesce=True)
        if merged.height == 0:
            continue

        t_arr = merged["trunc_val"].to_numpy().astype(np.float64, copy=False)
        f_arr = merged["full_val"].to_numpy().astype(np.float64, copy=False)

        t_fin = np.isfinite(t_arr)
        f_fin = np.isfinite(f_arr)
        mask_mismatch = int(np.sum(t_fin != f_fin))
        both_fin = t_fin & f_fin
        probe_diff = float(np.max(np.abs(t_arr[both_fin] - f_arr[both_fin]))) if both_fin.any() else 0.0

        max_diff = max(max_diff, probe_diff)
        mismatched_total += mask_mismatch
        if mask_mismatch > 0 or probe_diff > tol:
            n_failed += 1
            if first_detail is None:
                first_detail = (
                    f"Causal violation on {p_date.isoformat()}: "
                    f"mask_mismatch={mask_mismatch}, max_abs_diff={probe_diff:.3e} > tol={tol:.1e}"
                )

    return CausalCheckResult(
        passed=(n_failed == 0),
        n_probes=len(probe_dates),
        n_failed=n_failed,
        max_abs_diff=max_diff,
        mismatched_assets_total=mismatched_total,
        probe_dates=tuple(d.isoformat() for d in probe_dates),
        failure_detail=first_detail,
    )


def _spearman_fast(x: np.ndarray, y: np.ndarray, *, min_pairs: int = 5) -> float:
    """Fast exact Spearman rank correlation with average tie-handling."""
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < min_pairs:
        return float("nan")
    rx = scipy_stats.rankdata(x[valid], method="average")
    ry = scipy_stats.rankdata(y[valid], method="average")
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-15:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def _compute_forward_returns(
    panel: pl.DataFrame,
    horizons: tuple[int, ...],
) -> pl.DataFrame:
    """Compute close-to-close PIT-adjusted forward returns for each horizon h."""
    ordered = panel.sort(["asset_id", "trade_date"])
    eval_horizons = tuple(sorted({*horizons, 1}))
    exprs = [
        (pl.col("adj_close").shift(-h).over("asset_id") / pl.col("adj_close") - 1.0).alias(f"fwd_ret_{h}")
        for h in eval_horizons
    ]
    # Also compute 1-day step returns shifted by k for decay half-life estimation
    for lag in (1, 2, 5, 10, 21):
        exprs.append(
            (
                pl.col("adj_close").shift(-(lag + 1)).over("asset_id")
                / pl.col("adj_close").shift(-lag).over("asset_id")
                - 1.0
            ).alias(f"step_ret_lag_{lag}")
        )
    return ordered.with_columns(exprs).select(
        [
            "trade_date",
            "asset_id",
            "is_suspended",
            *(f"fwd_ret_{h}" for h in eval_horizons),
            *(f"step_ret_lag_{k}" for k in (1, 2, 5, 10, 21)),
        ]
    )


def _daily_ic_series(df: pl.DataFrame, factor_col: str, ret_col: str) -> pl.DataFrame:
    dates: list[dt.date] = []
    ics: list[float] = []
    counts: list[int] = []
    for (d,), grp in df.group_by("trade_date", maintain_order=True):
        x = grp[factor_col].to_numpy().astype(np.float64, copy=False)
        y = grp[ret_col].to_numpy().astype(np.float64, copy=False)
        valid = np.isfinite(x) & np.isfinite(y)
        n_val = int(valid.sum())
        if n_val >= 5:
            ic = _spearman_fast(x, y)
            if np.isfinite(ic):
                dates.append(d)
                ics.append(ic)
                counts.append(n_val)
    return pl.DataFrame(
        {"trade_date": dates, "ic": ics, "n_assets": counts},
        schema={"trade_date": pl.Date, "ic": pl.Float64, "n_assets": pl.Int64},
    )


def _quantile_analysis(
    df: pl.DataFrame,
    factor_col: str,
    ret_col: str,
    *,
    n_quantiles: int = 5,
) -> dict[str, Any]:
    """Compute cross-sectional quantile mean returns, monotonicity Spearman rho, and turnover."""
    q_rets: dict[int, list[float]] = {q: [] for q in range(1, n_quantiles + 1)}
    prev_sets: dict[int, set[str]] = {}
    q_turnovers: dict[int, list[float]] = {q: [] for q in range(1, n_quantiles + 1)}

    for _, grp in df.group_by("trade_date", maintain_order=True):
        x = grp[factor_col].to_numpy().astype(np.float64, copy=False)
        y = grp[ret_col].to_numpy().astype(np.float64, copy=False)
        assets = grp["asset_id"].to_list()
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() < n_quantiles * 2:
            continue

        xv = x[valid]
        yv = y[valid]
        av = [assets[i] for i, ok in enumerate(valid) if ok]
        ranks = scipy_stats.rankdata(xv, method="ordinal")
        q_idx = np.minimum(
            n_quantiles,
            np.floor((ranks - 1.0) * n_quantiles / len(xv)).astype(np.int64) + 1,
        )

        cur_sets: dict[int, set[str]] = {}
        for q in range(1, n_quantiles + 1):
            mask_q = q_idx == q
            if mask_q.any():
                q_rets[q].append(float(np.mean(yv[mask_q])))
                cur_q_assets = {av[i] for i, m in enumerate(mask_q) if m}
                cur_sets[q] = cur_q_assets
                if prev_sets.get(q):
                    # Alphalens quantile_turnover: fraction of current quantile not in previous quantile
                    new_names = len(cur_q_assets - prev_sets[q])
                    q_turnovers[q].append(new_names / max(len(cur_q_assets), 1))
        prev_sets = cur_sets

    mean_by_q = {
        f"Q{q}": (float(np.mean(q_rets[q])) if q_rets[q] else 0.0)
        for q in range(1, n_quantiles + 1)
    }
    turn_by_q = {
        f"Q{q}": (float(np.mean(q_turnovers[q])) if q_turnovers[q] else 0.0)
        for q in range(1, n_quantiles + 1)
    }
    q_vals = np.array([mean_by_q[f"Q{q}"] for q in range(1, n_quantiles + 1)], dtype=np.float64)
    q_nums = np.arange(1, n_quantiles + 1, dtype=np.float64)
    mono_rho = _spearman_fast(q_nums, q_vals, min_pairs=3) if len(q_vals) >= 3 else 0.0
    if not np.isfinite(mono_rho):
        mono_rho = 0.0
    top_bottom_spread = float(q_vals[-1] - q_vals[0])

    return {
        "n_quantiles": n_quantiles,
        "mean_return_by_quantile": mean_by_q,
        "turnover_by_quantile": turn_by_q,
        "top_bottom_spread": top_bottom_spread,
        "monotonicity_spearman": float(mono_rho),
    }


def _estimate_ic_halflife(ic_by_lag: dict[int, float]) -> float | None:
    """Estimate exponential IC decay half-life from single-step forward IC at lags 0,1,2,5,10,21."""
    ic0 = ic_by_lag.get(0, 0.0)
    if not np.isfinite(ic0) or abs(ic0) < 1e-4:
        return None
    sign = 1.0 if ic0 > 0 else -1.0
    xs: list[float] = []
    ys: list[float] = []
    for lag in sorted(ic_by_lag):
        val = sign * ic_by_lag[lag]
        if np.isfinite(val) and val > 1e-4:
            xs.append(float(lag))
            ys.append(float(np.log(val)))
    if len(xs) < 2:
        return None
    slope, _ = np.polyfit(np.array(xs), np.array(ys), 1)
    if not np.isfinite(slope) or slope >= -1e-6:
        return None
    return float(-np.log(2.0) / slope)


def run_gate1_hygiene(
    snapshot: PITSnapshot,
    factor: FactorSpec,
    *,
    as_of_end: dt.date | None = None,
    horizons: tuple[int, ...] = (1, 5, 10, 21, 63),
    primary_horizon: int = 1,
    n_quantiles: int = 5,
    n_causal_probes: int = 5,
    market_profile: MarketProfile | None = None,
    thresholds: GateThresholds | None = None,
) -> Gate1Artifacts:
    """Execute Gate 1: causal invariance, profile PIT filtering, orthogonalization, IC decay & quantiles."""
    thresholds = thresholds or GateThresholds.for_profile("screening")
    if primary_horizon not in horizons:
        horizons = tuple(sorted({*horizons, primary_horizon}))

    end_date = as_of_end if as_of_end is not None else snapshot.is_end_date
    view = PITPanelView(snapshot, as_of_date=end_date)
    full_panel = view.panel(with_adjusted_prices=True)
    raw_factor_df = evaluate_factor_panel(factor, view)

    # 1. Causal invariance probe (hard fail-fast on full PIT panel)
    causal = check_causal_invariance(
        snapshot,
        factor,
        as_of_end=end_date,
        full_factor_df=raw_factor_df,
        n_probes=n_causal_probes,
        tol=thresholds.g1_causal_tol,
    )

    # Apply MarketProfile structural universe & daily PIT tradable filters
    if market_profile is not None:
        universe_panel = full_panel.filter(market_profile.filter_universe_expr())
        tradable_keys = universe_panel.filter(market_profile.filter_tradable_pit_expr()).select(
            ["trade_date", "asset_id"]
        )
        active_styles = market_profile.style_columns
        active_industry = market_profile.industry_col
        profile_id = market_profile.profile_id
    else:
        universe_panel = full_panel
        tradable_keys = universe_panel.filter(~pl.col("is_suspended")).select(["trade_date", "asset_id"])
        active_styles = STYLE_COLUMNS
        active_industry = "industry_l1"
        profile_id = "unconstrained"

    # Compute PIT style exposures on universe panel (continuous history per asset), then restrict to tradable PIT keys
    style_df = compute_pit_style_exposures(universe_panel).join(
        tradable_keys, on=["trade_date", "asset_id"], how="inner"
    )
    tradable_factor_df = raw_factor_df.join(tradable_keys, on=["trade_date", "asset_id"], how="inner")

    tradable_rows = tradable_keys.height
    valid_factor_rows = tradable_factor_df.filter(pl.col("factor_value").is_not_null()).height
    coverage = float(valid_factor_rows / max(tradable_rows, 1))

    # 2. Multi-style exposures & orthogonalization within PIT tradable universe
    norm_df = neutralize_factor_panel(
        tradable_factor_df,
        style_df,
        style_columns=active_styles,
        industry_col=active_industry,
    )

    # Style exposure correlation diagnostics (raw factor vs each canonical style)
    style_corr_df = norm_df.join(style_df, on=["trade_date", "asset_id"], how="inner")
    style_exposures: dict[str, float] = {}
    for col in active_styles:
        if col not in style_corr_df.columns:
            continue
        corrs = []
        for _, grp in style_corr_df.group_by("trade_date", maintain_order=True):
            c = _spearman_fast(
                grp["factor_raw"].to_numpy().astype(np.float64, copy=False),
                grp[col].to_numpy().astype(np.float64, copy=False),
            )
            if np.isfinite(c):
                corrs.append(c)
        style_exposures[col] = float(np.mean(corrs)) if corrs else 0.0

    # 3. Forward returns & IC decay spectrum (computed on continuous universe prices, evaluated on tradable_keys)
    fwd_df = _compute_forward_returns(universe_panel, horizons)
    eval_df = norm_df.join(fwd_df, on=["trade_date", "asset_id"], how="inner").sort(
        ["trade_date", "asset_id"]
    )

    daily_ic_raw: dict[int, pl.DataFrame] = {}
    daily_ic_ortho: dict[int, pl.DataFrame] = {}
    ic_decay_raw: dict[str, dict[str, Any]] = {}
    ic_decay_ortho: dict[str, dict[str, Any]] = {}

    for h in horizons:
        ret_col = f"fwd_ret_{h}"
        s_raw = _daily_ic_series(eval_df, "factor_raw", ret_col)
        s_ortho = _daily_ic_series(eval_df, "factor_ortho", ret_col)
        daily_ic_raw[h] = s_raw
        daily_ic_ortho[h] = s_ortho
        ic_decay_raw[str(h)] = newey_west_summary(s_raw["ic"].to_numpy(), horizon=h).to_dict()
        ic_decay_ortho[str(h)] = newey_west_summary(s_ortho["ic"].to_numpy(), horizon=h).to_dict()

    # Single-step lag IC for half-life estimation (compute 1d baseline even if caller omitted 1 from horizons)
    if "1" in ic_decay_raw:
        base_ic_raw = float(ic_decay_raw["1"]["mean"])
        base_ic_ortho = float(ic_decay_ortho["1"]["mean"])
    else:
        s1_raw = _daily_ic_series(eval_df, "factor_raw", "fwd_ret_1")
        s1_ortho = _daily_ic_series(eval_df, "factor_ortho", "fwd_ret_1")
        base_ic_raw = float(s1_raw["ic"].mean()) if s1_raw.height > 0 else 0.0
        base_ic_ortho = float(s1_ortho["ic"].mean()) if s1_ortho.height > 0 else 0.0
    step_ic_raw: dict[int, float] = {0: base_ic_raw}
    step_ic_ortho: dict[int, float] = {0: base_ic_ortho}
    for lag in (1, 2, 5, 10, 21):
        col = f"step_ret_lag_{lag}"
        sr = _daily_ic_series(eval_df, "factor_raw", col)
        so = _daily_ic_series(eval_df, "factor_ortho", col)
        step_ic_raw[lag] = float(sr["ic"].mean()) if sr.height > 0 else 0.0
        step_ic_ortho[lag] = float(so["ic"].mean()) if so.height > 0 else 0.0

    halflife_raw = _estimate_ic_halflife(step_ic_raw)
    halflife_ortho = _estimate_ic_halflife(step_ic_ortho)

    # 4. Quantile monotonicity & turnover (primary horizon)
    prim_ret_col = f"fwd_ret_{primary_horizon}"
    quant_raw = _quantile_analysis(eval_df, "factor_raw", prim_ret_col, n_quantiles=n_quantiles)
    quant_ortho = _quantile_analysis(eval_df, "factor_ortho", prim_ret_col, n_quantiles=n_quantiles)

    # 5. Evaluate Gate 1 checks (distinguishing hard REJECT vs pragmatic WARN)
    checks: list[GateCheck] = []
    rejections: list[str] = []

    if causal.passed:
        checks.append(
            GateCheck(
                name="causal_invariance",
                status="PASS",
                value=causal.max_abs_diff,
                threshold=f"<= {thresholds.g1_causal_tol:.1e}",
                reason=f"Sampled causal invariance passed across {causal.n_probes} truncated PIT probes",
            )
        )
    else:
        msg = causal.failure_detail or "Causal invariance violation detected"
        checks.append(
            GateCheck(
                name="causal_invariance",
                status="REJECT",
                value=causal.max_abs_diff,
                threshold=f"<= {thresholds.g1_causal_tol:.1e}",
                reason=msg,
            )
        )
        rejections.append(f"CAUSAL_LEAKAGE: {msg}")

    cov_status: GateStatus = "PASS" if coverage >= thresholds.g1_min_coverage else "REJECT"
    checks.append(
        GateCheck(
            name="universe_coverage",
            status=cov_status,
            value=coverage,
            threshold=f">= {thresholds.g1_min_coverage:.2f}",
            reason="Fraction of tradable panel with finite factor values",
        )
    )
    if cov_status == "REJECT":
        rejections.append(f"LOW_COVERAGE: {coverage:.3f} < {thresholds.g1_min_coverage:.2f}")

    # Primary horizon Raw & Orthogonal HAC t-stat checks
    raw_t = float(ic_decay_raw[str(primary_horizon)]["t_stat"])
    ortho_t = float(ic_decay_ortho[str(primary_horizon)]["t_stat"])

    raw_status: GateStatus
    if abs(raw_t) >= thresholds.g1_raw_tstat_pass:
        raw_status = "PASS"
    elif abs(raw_t) >= thresholds.g1_raw_tstat_reject:
        raw_status = "WARN"
    else:
        raw_status = "REJECT"
        rejections.append(
            f"INSIGNIFICANT_RAW_IC: |t_NW|={abs(raw_t):.2f} < {thresholds.g1_raw_tstat_reject:.2f}"
        )
    checks.append(
        GateCheck(
            name="raw_ic_hac_tstat",
            status=raw_status,
            value=raw_t,
            threshold=f"|t| >= {thresholds.g1_raw_tstat_pass:.2f} (reject < {thresholds.g1_raw_tstat_reject:.2f})",
            reason=f"Horizon {primary_horizon}d raw Spearman IC Newey-West t-stat",
        )
    )

    ortho_status: GateStatus
    if abs(ortho_t) >= thresholds.g1_ortho_tstat_pass:
        ortho_status = "PASS"
    elif abs(ortho_t) >= thresholds.g1_ortho_tstat_reject:
        ortho_status = "WARN"
    else:
        ortho_status = "REJECT"
        rejections.append(
            f"STYLE_DISGUISE_OR_NO_RESIDUAL_ALPHA: ortho |t_NW|={abs(ortho_t):.2f} < {thresholds.g1_ortho_tstat_reject:.2f}"
        )
    checks.append(
        GateCheck(
            name="ortho_ic_hac_tstat",
            status=ortho_status,
            value=ortho_t,
            threshold=f"|t| >= {thresholds.g1_ortho_tstat_pass:.2f} (reject < {thresholds.g1_ortho_tstat_reject:.2f})",
            reason=f"Horizon {primary_horizon}d 5-style orthogonalized residual IC Newey-West t-stat",
        )
    )

    # Quantile monotonicity (WARN in screening mode, REJECT only in strict mode)
    mono = float(quant_ortho["monotonicity_spearman"])
    if abs(mono) >= thresholds.g1_monotonicity_warn:
        mono_status: GateStatus = "PASS"
    elif thresholds.g1_monotonicity_hard_reject:
        mono_status = "REJECT"
        rejections.append(f"NON_MONOTONIC_QUANTILES: |rho|={abs(mono):.2f} < {thresholds.g1_monotonicity_warn:.2f}")
    else:
        mono_status = "WARN"
    checks.append(
        GateCheck(
            name="quantile_monotonicity",
            status=mono_status,
            value=mono,
            threshold=f"|rho| >= {thresholds.g1_monotonicity_warn:.2f}",
            reason="Spearman monotonicity across orthogonalized factor quantiles",
        )
    )

    overall = aggregate_status([c.status for c in checks])
    metrics: dict[str, Any] = {
        "as_of_end": end_date.isoformat(),
        "market_profile_id": profile_id,
        "universe_rows": int(universe_panel.height),
        "tradable_rows": int(tradable_rows),
        "primary_horizon": primary_horizon,
        "coverage": coverage,
        "causal": causal.to_dict(),
        "style_exposures": style_exposures,
        "ic_decay_raw": ic_decay_raw,
        "ic_decay_ortho": ic_decay_ortho,
        "step_ic_raw": {str(k): v for k, v in step_ic_raw.items()},
        "step_ic_ortho": {str(k): v for k, v in step_ic_ortho.items()},
        "estimated_halflife_raw": halflife_raw,
        "estimated_halflife_ortho": halflife_ortho,
        "quantiles_raw": quant_raw,
        "quantiles_ortho": quant_ortho,
    }

    result = GateResult(
        gate_id="gate1_hygiene",
        status=overall,
        checks=tuple(checks),
        metrics=metrics,
        rejection_reasons=tuple(rejections),
    )
    return Gate1Artifacts(
        result=result,
        normalized_panel=norm_df,
        daily_ic_raw=daily_ic_raw,
        daily_ic_ortho=daily_ic_ortho,
    )
