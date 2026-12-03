"""Oracle 3 (Phase 1): Poison pills — 1-bar lookahead leakage and disguised style factors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from null_alpha.gates.gate1_hygiene import run_gate1_hygiene
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.pit.view import FactorSpec, PITPanelView


def test_poison_pill_1bar_lookahead_rejected_by_gate1(tmp_path: Path) -> None:
    """A factor peeking 1 bar into the future MUST be 100% caught and REJECTED by Gate 1."""
    snap, _ = generate_synthetic_snapshot(
        tmp_path / "poison1",
        SyntheticConfig(n_assets=60, n_days=120, oos_fraction=0.0, seed=31),
    )

    def leaky_1bar_factor(view: PITPanelView, params: dict[str, Any]) -> pl.DataFrame:
        p = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
        # Classic 1-bar lookahead bug: uses tomorrow's return!
        return p.with_columns(
            (pl.col("adj_close").shift(-1).over("asset_id") / pl.col("adj_close") - 1.0).alias(
                "factor_value"
            )
        ).select(["trade_date", "asset_id", "factor_value"])

    spec = FactorSpec(name="poison_1bar_lookahead", fn=leaky_1bar_factor)
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5), primary_horizon=1)

    assert g1.result.status == "REJECT"
    assert g1.result.metrics["causal"]["passed"] is False
    assert any("CAUSAL_LEAKAGE" in r for r in g1.result.rejection_reasons)


def test_poison_pill_full_sample_zscore_lookahead_rejected(tmp_path: Path) -> None:
    """A subtle full-sample time-series standardization (peeking future mean) is also caught."""
    snap, _ = generate_synthetic_snapshot(
        tmp_path / "poison1b",
        SyntheticConfig(n_assets=50, n_days=100, oos_fraction=0.0, seed=32),
    )

    def leaky_fullsample_norm(view: PITPanelView, params: dict[str, Any]) -> pl.DataFrame:
        p = view.panel(with_adjusted_prices=True)
        # Subtle leak: normalizes each asset by its FULL-sample mean/std up to view.as_of_date
        return p.with_columns(
            (
                (pl.col("adj_close") - pl.col("adj_close").mean().over("asset_id"))
                / (pl.col("adj_close").std().over("asset_id") + 1e-8)
            ).alias("factor_value")
        ).select(["trade_date", "asset_id", "factor_value"])

    spec = FactorSpec(name="poison_fullsample_norm", fn=leaky_fullsample_norm)
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5), primary_horizon=1)

    assert g1.result.status == "REJECT"
    assert g1.result.metrics["causal"]["passed"] is False
    assert any("CAUSAL_LEAKAGE" in r for r in g1.result.rejection_reasons)


def test_poison_pill_disguised_size_factor_collapses_after_orthogonalization(tmp_path: Path) -> None:
    """A disguised -ln(float_mkt_cap) factor shows strong raw IC but collapses to ~0 after orthogonalization."""
    cfg = SyntheticConfig(
        n_assets=120,
        n_days=220,
        oos_fraction=0.0,
        size_premium_daily=0.0025,  # strong small-cap return premium
        vol_premium_daily=0.0,
        reversal_strength=0.0,
        amihud_premium_daily=0.0,
        seed=41,
    )
    snap, _ = generate_synthetic_snapshot(tmp_path / "poison_size", cfg)

    def disguised_size_factor(view: PITPanelView, params: dict[str, Any]) -> pl.DataFrame:
        p = view.panel(with_adjusted_prices=False)
        return p.with_columns(
            (-pl.col("float_mkt_cap").clip(lower_bound=1.0).log()).alias("factor_value")
        ).select(["trade_date", "asset_id", "factor_value"])

    spec = FactorSpec(name="disguised_small_cap", fn=disguised_size_factor)
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5), primary_horizon=1)

    raw_t = abs(float(g1.result.metrics["ic_decay_raw"]["1"]["t_stat"]))
    ortho_t = abs(float(g1.result.metrics["ic_decay_ortho"]["1"]["t_stat"]))
    size_corr = float(g1.result.metrics["style_exposures"]["size"])

    assert raw_t > 2.5, f"Expected strong raw size IC, got t={raw_t}"
    assert size_corr < -0.95, f"Expected strong negative size loading, got {size_corr}"
    assert ortho_t < 1.65, f"Expected orthogonalized residual IC to collapse, got t={ortho_t}"
    assert g1.result.status == "REJECT"
    assert any("STYLE_DISGUISE" in r for r in g1.result.rejection_reasons)


def test_poison_pill_disguised_vol_factor_collapses_after_orthogonalization(tmp_path: Path) -> None:
    """A disguised 21d volatility factor collapses after 5-style orthogonalization."""
    cfg = SyntheticConfig(
        n_assets=120,
        n_days=220,
        oos_fraction=0.0,
        size_premium_daily=0.0,
        vol_premium_daily=-0.0030,  # strong low-vol anomaly
        reversal_strength=0.0,
        amihud_premium_daily=0.0,
        seed=42,
    )
    snap, _ = generate_synthetic_snapshot(tmp_path / "poison_vol", cfg)

    def disguised_low_vol(view: PITPanelView, params: dict[str, Any]) -> pl.DataFrame:
        p = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
        return p.with_columns(
            (-pl.col("daily_ret").rolling_std(window_size=21, min_samples=10).over("asset_id")).alias(
                "factor_value"
            )
        ).select(["trade_date", "asset_id", "factor_value"])

    spec = FactorSpec(name="disguised_low_vol", fn=disguised_low_vol)
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5), primary_horizon=1)

    raw_t = abs(float(g1.result.metrics["ic_decay_raw"]["1"]["t_stat"]))
    ortho_t = abs(float(g1.result.metrics["ic_decay_ortho"]["1"]["t_stat"]))
    vol_corr = float(g1.result.metrics["style_exposures"]["resid_vol"])

    assert raw_t > 2.0, f"Expected strong raw vol IC, got t={raw_t}"
    assert vol_corr < -0.70, f"Expected strong negative resid_vol loading, got {vol_corr}"
    assert ortho_t < 1.65, f"Expected orthogonalized residual IC to collapse, got t={ortho_t}"
    assert g1.result.status == "REJECT"


def test_poison_pill_one_line_limit_up_buy_blocked_and_carried_over(tmp_path: Path) -> None:
    """Poison Pill #4: One-line limit-up stock MUST NOT be bought on T+1; order carries over until unsealed."""
    from null_alpha.gates.gate2_execution import ExecutionConfig, run_gate2_execution
    from null_alpha.pit.snapshot import build_snapshot
    from null_alpha.pit.synthetic import generate_synthetic_bundle
    from null_alpha.profiles import CNAMainboardProfile

    cfg = SyntheticConfig(
        n_assets=25,
        n_days=90,
        oos_fraction=0.0,
        chinext_fraction=0.0,
        star_fraction=0.0,
        bse_fraction=0.0,
        delist_fraction=0.0,
        st_fraction=0.0,
        ipo_fraction=0.0,
        suspend_prob=0.0,
        split_prob=0.0,
        enforce_price_limits=True,
        daily_idio_vol=0.01,
        seed=601,
    )
    bundle = generate_synthetic_bundle(cfg)
    dates = bundle.bars_daily["trade_date"].unique().sort().to_list()
    assets = bundle.bars_daily["asset_id"].unique().sort().to_list()
    target_asset = assets[0]
    t_signal_idx = 20
    t_limit_up_date = dates[t_signal_idx + 1]
    t_unseal_date = dates[t_signal_idx + 2]

    # Force target_asset into a strict one-line +10% limit-up on t_limit_up_date (open==high==low==close==limit_up)
    # and guarantee it opens strictly below limit_up on t_unseal_date
    lim_up_val = float(
        bundle.security_master_pit.filter(
            (pl.col("trade_date") == t_limit_up_date) & (pl.col("asset_id") == target_asset)
        )["limit_up_price"][0]
    )
    bars_mod = bundle.bars_daily.with_columns(
        pl.when((pl.col("trade_date") == t_limit_up_date) & (pl.col("asset_id") == target_asset))
        .then(pl.lit(lim_up_val))
        .otherwise(pl.col("open"))
        .alias("open"),
        pl.when((pl.col("trade_date") == t_limit_up_date) & (pl.col("asset_id") == target_asset))
        .then(pl.lit(lim_up_val))
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when((pl.col("trade_date") == t_limit_up_date) & (pl.col("asset_id") == target_asset))
        .then(pl.lit(lim_up_val))
        .otherwise(pl.col("low"))
        .alias("low"),
        pl.when((pl.col("trade_date") == t_limit_up_date) & (pl.col("asset_id") == target_asset))
        .then(pl.lit(lim_up_val))
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when((pl.col("trade_date") == t_limit_up_date) & (pl.col("asset_id") == target_asset))
        .then(pl.lit(lim_up_val))
        .otherwise(pl.col("vwap"))
        .alias("vwap"),
    )
    # Ensure t_unseal_date opens at prev_close (well below limit_up)
    prev_c_unseal = float(
        bundle.security_master_pit.filter(
            (pl.col("trade_date") == t_unseal_date) & (pl.col("asset_id") == target_asset)
        )["prev_close"][0]
    )
    bars_mod = bars_mod.with_columns(
        pl.when((pl.col("trade_date") == t_unseal_date) & (pl.col("asset_id") == target_asset))
        .then(pl.lit(prev_c_unseal))
        .otherwise(pl.col("open"))
        .alias("open"),
    )

    snap = build_snapshot(
        tmp_path / "limit_up_poison",
        bars_daily=bars_mod,
        adj_factors=bundle.adj_factors,
        security_master_pit=bundle.security_master_pit,
        overwrite=True,
    )

    # Signal puts target_asset at rank #1 starting on t_signal_idx (and keeps it #1 on t_limit_up_date),
    # while previously target_asset was bottom-ranked (weight == 0.0 on day t_signal_idx!)
    t_sig_date = dates[t_signal_idx]
    norm_panel = snap.bars_daily.select(["trade_date", "asset_id"]).with_columns(
        pl.when(pl.col("asset_id") == target_asset)
        .then(pl.when(pl.col("trade_date") >= t_sig_date).then(pl.lit(100.0)).otherwise(pl.lit(-100.0)))
        .otherwise(pl.lit(0.0))
        .alias("factor_raw")
    )

    profile = CNAMainboardProfile()
    # Use rebalance_freq=2 with t_signal_idx=20 (t_limit_up_date=21 -> (21-1)%2==0 is scheduled rebalance,
    # t_unseal_date=22 -> (22-1)%2==1 is NOT a scheduled rebalance!) to prove true blocked-order carryover!
    g2 = run_gate2_execution(
        snap,
        norm_panel,
        config=ExecutionConfig.from_profile(profile, signal_col="factor_raw", n_quantiles=5, rebalance_freq=2),
        market_profile=profile,
    )

    a_pos = g2.assets.index(target_asset)
    d_lim_pos = g2.dates.index(t_limit_up_date)
    d_unseal_pos = g2.dates.index(t_unseal_date)

    # On the one-line limit-up day, target_asset MUST NOT be bought (weight strictly 0.0)
    assert g2.long_eod_weights[d_lim_pos, a_pos] == 0.0, "Phantom limit-up buy fill detected!"
    assert g2.result.metrics["blocked_buys_long"] >= 1
    # On the next day (non-rebalance day!), the carried-over pending order executes once unsealed!
    assert g2.long_eod_weights[d_unseal_pos, a_pos] > 0.05
    assert g2.max_accounting_err < 1e-12


def test_review_regressions_duplicate_keys_target_spa_and_immutable_overwrite(tmp_path: Path) -> None:
    """Regression coverage for CodeRabbit Round 1 fixes."""
    import numpy as np
    import pytest

    from null_alpha.pit.view import evaluate_factor_panel
    from null_alpha.stats.multiple_testing import run_hansen_spa

    snap_dir = tmp_path / "immut_snap"
    snap, _ = generate_synthetic_snapshot(snap_dir, SyntheticConfig(n_assets=30, n_days=40, seed=71))

    # 1. Default overwrite=False refuses silent replacement
    with pytest.raises(FileExistsError):
        generate_synthetic_snapshot(snap_dir, SyntheticConfig(n_assets=30, n_days=40, seed=72))

    # 2. Duplicate (trade_date, asset_id) factor rows rejected
    def dup_factor_fn(view: PITPanelView, params: dict[str, Any]) -> pl.DataFrame:
        p = view.bars_daily.select(["trade_date", "asset_id"]).with_columns(pl.lit(1.0).alias("factor_value"))
        return pl.concat([p, p.head(3)])

    with pytest.raises(ValueError, match="duplicate"):
        evaluate_factor_panel(FactorSpec(name="dup_fac", fn=dup_factor_fn), PITPanelView(snap))

    # 3. Strong prior trial in SPA matrix MUST NOT rescue a weak/noise current factor (target_col=0)
    rng = np.random.default_rng(707)
    weak_current = rng.normal(-0.0005, 0.01, size=200)
    strong_prior = rng.normal(0.006, 0.01, size=200)
    spa = run_hansen_spa(np.column_stack([weak_current, strong_prior]), target_col=0, n_bootstrap=300, seed=42)
    assert spa.pvalue_consistent < 0.05  # global family has a winner
    assert spa.pvalue_target_model > 0.30  # noisy current factor is NOT rescued!

    neg_current = weak_current - float(np.mean(weak_current)) - 1e-4
    spa_neg = run_hansen_spa(np.column_stack([neg_current, strong_prior]), target_col=0, n_bootstrap=300, seed=42)
    assert spa_neg.pvalue_consistent < 0.05
    assert spa_neg.pvalue_target_model == 1.0
