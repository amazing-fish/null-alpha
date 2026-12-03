"""Gate 4: Read-only OOS Lockbox decay audit and annual IC trend analysis (OpenSourceAP paradigm)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from null_alpha.contracts.verdict import (
    GateCheck,
    GateResult,
    GateStatus,
    GateThresholds,
    aggregate_status,
)
from null_alpha.gates.gate1_hygiene import _compute_forward_returns, _daily_ic_series
from null_alpha.gates.gate2_execution import ExecutionConfig, _perf_stats, run_gate2_execution
from null_alpha.pit.snapshot import PITSnapshot
from null_alpha.pit.view import FactorSpec, PITPanelView, evaluate_factor_panel
from null_alpha.profiles.base import MarketProfile
from null_alpha.stats.hac import newey_west_summary
from null_alpha.stats.neutralize import (
    STYLE_COLUMNS,
    compute_pit_style_exposures,
    neutralize_factor_panel,
)

__all__ = ["run_gate4_oos_audit"]


def _period_ic_trend(ic_df: pl.DataFrame) -> dict[str, Any]:
    """Compute annual (or semi-annual if < 3 calendar years) IC series and linear decay slope."""
    if ic_df.height < 10:
        return {"granularity": "year", "buckets": [], "slope_per_bucket": 0.0}

    years = ic_df.select(pl.col("trade_date").dt.year().alias("y"))["y"].unique().sort().to_list()
    if len(years) >= 3:
        granularity = "year"
        labeled = ic_df.with_columns(pl.col("trade_date").dt.year().cast(pl.Utf8).alias("bucket"))
    else:
        granularity = "half_year"
        labeled = ic_df.with_columns(
            (
                pl.col("trade_date").dt.year().cast(pl.Utf8)
                + pl.when(pl.col("trade_date").dt.month() <= 6).then(pl.lit("-H1")).otherwise(pl.lit("-H2"))
            ).alias("bucket")
        )

    grouped = (
        labeled.group_by("bucket")
        .agg(
            pl.col("ic").mean().alias("mean_ic"),
            pl.col("ic").len().alias("n_days"),
        )
        .sort("bucket")
    )
    buckets = [
        {
            "bucket": str(row["bucket"]),
            "mean_ic": float(row["mean_ic"]),
            "n_days": int(row["n_days"]),
        }
        for row in grouped.iter_rows(named=True)
    ]
    if len(buckets) >= 2:
        xs = np.arange(len(buckets), dtype=np.float64)
        ys = np.array([b["mean_ic"] for b in buckets], dtype=np.float64)
        slope = float(np.polyfit(xs, ys, 1)[0])
    else:
        slope = 0.0
    return {"granularity": granularity, "buckets": buckets, "slope_per_bucket": slope}


def run_gate4_oos_audit(
    snapshot: PITSnapshot,
    factor: FactorSpec,
    *,
    primary_horizon: int = 1,
    exec_config: ExecutionConfig | None = None,
    market_profile: MarketProfile | None = None,
    thresholds: GateThresholds | None = None,
) -> GateResult:
    """Unlock read-only OOS Lockbox to audit IS vs OOS IC/Sharpe decay and temporal IC trend."""
    thresholds = thresholds or GateThresholds.for_profile("screening")
    oos_start = snapshot.oos_lockbox_start
    if oos_start is None:
        return GateResult(
            gate_id="gate4_oos_decay",
            status="WARN",
            checks=(
                GateCheck(
                    name="oos_lockbox_presence",
                    status="WARN",
                    value=None,
                    threshold="oos_lockbox_start configured",
                    reason="Snapshot has no OOS lockbox boundary; OOS audit skipped",
                ),
            ),
            metrics={"skipped": True, "oos_lockbox_start": None},
            rejection_reasons=(),
        )

    from null_alpha.gates.gate1_hygiene import check_causal_invariance

    full_end = snapshot.trade_dates[-1]
    is_end = snapshot.is_end_date
    full_view = PITPanelView(snapshot, as_of_date=full_end)
    full_panel = full_view.panel(with_adjusted_prices=True)
    raw_factor = evaluate_factor_panel(factor, full_view)

    # Probe causality strictly inside the OOS Lockbox window (catches OOS-only lookahead branches)
    oos_causal = check_causal_invariance(
        snapshot,
        factor,
        as_of_end=full_end,
        probe_start=oos_start,
        full_factor_df=raw_factor,
        n_probes=3,
        tol=thresholds.g1_causal_tol,
    )

    if market_profile is not None:
        universe_panel = full_panel.filter(market_profile.filter_universe_expr())
        tradable_keys = universe_panel.filter(market_profile.filter_tradable_pit_expr()).select(
            ["trade_date", "asset_id"]
        )
        style_cols = market_profile.style_columns
        ind_col = market_profile.industry_col
        ann_days = market_profile.annualization_days
    else:
        universe_panel = full_panel
        tradable_keys = universe_panel.filter(~pl.col("is_suspended")).select(["trade_date", "asset_id"])
        style_cols = STYLE_COLUMNS
        ind_col = "industry_l1"
        ann_days = 252.0

    style_df = compute_pit_style_exposures(universe_panel).join(
        tradable_keys, on=["trade_date", "asset_id"], how="inner"
    )
    trad_factor = raw_factor.join(tradable_keys, on=["trade_date", "asset_id"], how="inner")
    norm_df = neutralize_factor_panel(
        trad_factor, style_df, style_columns=style_cols, industry_col=ind_col
    )

    ret_col = f"fwd_ret_{primary_horizon}"
    # Strictly isolate IS forward returns to prices <= is_end so OOS Lockbox prices NEVER leak into IS baseline
    is_universe_panel = universe_panel.filter(pl.col("trade_date") <= is_end)
    fwd_is_df = _compute_forward_returns(is_universe_panel, (primary_horizon,))
    eval_is_df = norm_df.filter(pl.col("trade_date") <= is_end).join(
        fwd_is_df, on=["trade_date", "asset_id"], how="inner"
    ).sort(["trade_date", "asset_id"])

    fwd_all_df = _compute_forward_returns(universe_panel, (primary_horizon,))
    eval_oos_df = norm_df.filter(pl.col("trade_date") >= oos_start).join(
        fwd_all_df, on=["trade_date", "asset_id"], how="inner"
    ).sort(["trade_date", "asset_id"])

    ic_raw_is = _daily_ic_series(eval_is_df, "factor_raw", ret_col)
    ic_raw_oos = _daily_ic_series(eval_oos_df, "factor_raw", ret_col)
    ic_ortho_is = _daily_ic_series(eval_is_df, "factor_ortho", ret_col)
    ic_ortho_oos = _daily_ic_series(eval_oos_df, "factor_ortho", ret_col)

    ic_raw_all = pl.concat([ic_raw_is, ic_raw_oos]).sort("trade_date")
    ic_ortho_all = pl.concat([ic_ortho_is, ic_ortho_oos]).sort("trade_date")

    raw_is_hac = newey_west_summary(ic_raw_is["ic"].to_numpy(), horizon=primary_horizon)
    raw_oos_hac = newey_west_summary(ic_raw_oos["ic"].to_numpy(), horizon=primary_horizon)
    ortho_is_hac = newey_west_summary(ic_ortho_is["ic"].to_numpy(), horizon=primary_horizon)
    ortho_oos_hac = newey_west_summary(ic_ortho_oos["ic"].to_numpy(), horizon=primary_horizon)

    g2_full = run_gate2_execution(
        snapshot,
        norm_df,
        as_of_end=full_end,
        config=exec_config,
        market_profile=market_profile,
        thresholds=thresholds,
    )
    dates_arr = g2_full.dates
    is_mask = np.array([d < oos_start for d in dates_arr], dtype=bool)
    oos_mask = np.array([d >= oos_start for d in dates_arr], dtype=bool)
    is_mask[0] = False

    primary_is_stats = _perf_stats(g2_full.primary_net_returns[is_mask], ann_factor=ann_days)
    primary_oos_stats = _perf_stats(g2_full.primary_net_returns[oos_mask], ann_factor=ann_days)
    ls_is_stats = _perf_stats(g2_full.ls_net_returns[is_mask], ann_factor=ann_days)
    ls_oos_stats = _perf_stats(g2_full.ls_net_returns[oos_mask], ann_factor=ann_days)

    ic_decay_ratio = (
        float(ortho_oos_hac.mean / ortho_is_hac.mean) if abs(ortho_is_hac.mean) > 1e-8 else 0.0
    )
    raw_ic_decay_ratio = (
        float(raw_oos_hac.mean / raw_is_hac.mean) if abs(raw_is_hac.mean) > 1e-8 else 0.0
    )
    sharpe_decay_ratio = (
        float(primary_oos_stats["sharpe"] / primary_is_stats["sharpe"])
        if abs(primary_is_stats["sharpe"]) > 1e-6
        else 0.0
    )

    same_sign = (ortho_is_hac.mean * ortho_oos_hac.mean) > 0.0
    trend_ortho = _period_ic_trend(ic_ortho_all)
    trend_raw = _period_ic_trend(ic_raw_all)

    checks: list[GateCheck] = []
    rejections: list[str] = []

    if not oos_causal.passed:
        msg = oos_causal.failure_detail or "Causal invariance violation detected in OOS window"
        checks.append(
            GateCheck(
                name="oos_causal_invariance",
                status="REJECT",
                value=oos_causal.max_abs_diff,
                threshold=f"<= {thresholds.g1_causal_tol:.1e}",
                reason=msg,
            )
        )
        rejections.append(f"OOS_CAUSAL_LEAKAGE: {msg}")
    else:
        checks.append(
            GateCheck(
                name="oos_causal_invariance",
                status="PASS",
                value=oos_causal.max_abs_diff,
                threshold=f"<= {thresholds.g1_causal_tol:.1e}",
                reason=f"Sampled full-timeline causal check passed across {oos_causal.n_probes} probes",
            )
        )

    if thresholds.g4_require_oos_same_sign:
        sign_status: GateStatus = "PASS" if same_sign else "REJECT"
        checks.append(
            GateCheck(
                name="oos_direction_consistency",
                status=sign_status,
                value=same_sign,
                threshold="sign(OOS IC) == sign(IS IC)",
                reason=f"IS ortho IC={ortho_is_hac.mean:.4f}, OOS ortho IC={ortho_oos_hac.mean:.4f}",
            )
        )
        if sign_status == "REJECT":
            rejections.append(
                f"OOS_DIRECTION_FLIP: IS_IC={ortho_is_hac.mean:.4f}, OOS_IC={ortho_oos_hac.mean:.4f}"
            )

    if ic_decay_ratio >= thresholds.g4_oos_decay_ratio_pass:
        decay_status: GateStatus = "PASS"
    elif ic_decay_ratio >= thresholds.g4_oos_decay_ratio_reject:
        decay_status = "WARN"
    else:
        decay_status = "REJECT"
        rejections.append(
            f"OOS_SEVERE_DECAY: OOS/IS IC ratio={ic_decay_ratio:.2f} < {thresholds.g4_oos_decay_ratio_reject:.2f}"
        )
    checks.append(
        GateCheck(
            name="oos_ic_retention_ratio",
            status=decay_status,
            value=ic_decay_ratio,
            threshold=f">= {thresholds.g4_oos_decay_ratio_pass:.2f} (reject < {thresholds.g4_oos_decay_ratio_reject:.2f})",
            reason="Post-lockbox OOS vs IS orthogonalized IC retention ratio",
        )
    )

    overall = aggregate_status([c.status for c in checks])
    metrics: dict[str, Any] = {
        "skipped": False,
        "market_profile_id": market_profile.profile_id if market_profile is not None else "unconstrained",
        "primary_perspective": g2_full.primary_perspective,
        "oos_lockbox_start": oos_start.isoformat(),
        "primary_horizon": primary_horizon,
        "raw_is": raw_is_hac.to_dict(),
        "raw_oos": raw_oos_hac.to_dict(),
        "ortho_is": ortho_is_hac.to_dict(),
        "ortho_oos": ortho_oos_hac.to_dict(),
        "ic_retention_ratio_ortho": ic_decay_ratio,
        "ic_retention_ratio_raw": raw_ic_decay_ratio,
        "primary_net_is": primary_is_stats,
        "primary_net_oos": primary_oos_stats,
        "ls_net_is": ls_is_stats,
        "ls_net_oos": ls_oos_stats,
        "sharpe_retention_ratio": sharpe_decay_ratio,
        "temporal_ic_trend_ortho": trend_ortho,
        "temporal_ic_trend_raw": trend_raw,
    }
    return GateResult(
        gate_id="gate4_oos_decay",
        status=overall,
        checks=tuple(checks),
        metrics=metrics,
        rejection_reasons=tuple(rejections),
    )
