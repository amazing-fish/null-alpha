"""Oracle 2: Analytical ground-truth recovery (IC, half-life) and alphalens-reloaded reconciliation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import pytest

from null_alpha.gates.gate1_hygiene import run_gate1_hygiene
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.pit.view import FactorSpec, PITPanelView


def test_analytical_planted_ic_and_halflife_recovery(tmp_path: Path) -> None:
    """Planted AR(1) alpha with known Pearson IC=0.14 and halflife=8d is recovered accurately."""
    target_ic = 0.14
    target_hl = 8.0
    cfg = SyntheticConfig(
        n_assets=150,
        n_days=260,
        oos_fraction=0.0,
        chinext_fraction=0.0,
        star_fraction=0.0,
        bse_fraction=0.0,
        delist_fraction=0.0,
        st_fraction=0.0,
        ipo_fraction=0.0,
        suspend_prob=0.0,
        split_prob=0.0,
        enforce_price_limits=False,
        size_premium_daily=0.0,
        vol_premium_daily=0.0,
        reversal_strength=0.0,
        amihud_premium_daily=0.0,
        market_vol=0.005,
        daily_idio_vol=0.02,
        planted_ic=target_ic,
        planted_halflife=target_hl,
        seed=101,
    )
    snap, bundle = generate_synthetic_snapshot(tmp_path / "oracle2_snap", cfg)
    assert bundle.planted_alpha is not None
    planted = bundle.planted_alpha

    def planted_factor_fn(view: PITPanelView, params: dict[str, Any]) -> pl.DataFrame:
        return planted.filter(pl.col("trade_date") <= view.as_of_date)

    spec = FactorSpec(name="planted_ar1_alpha", fn=planted_factor_fn)
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5, 10, 21), primary_horizon=1)

    assert g1.result.status == "PASS"
    # Theoretical Spearman rank IC for Gaussian bivariate correlation rho is (6/pi)*arcsin(rho/2)
    expected_spearman_ic = (6.0 / math.pi) * math.asin(target_ic / 2.0)
    obs_ic_raw = float(g1.result.metrics["ic_decay_raw"]["1"]["mean"])
    obs_ic_ortho = float(g1.result.metrics["ic_decay_ortho"]["1"]["mean"])

    # Allow finite-sample tolerance (including small industry/market shock dilution)
    assert abs(obs_ic_raw - expected_spearman_ic) < 0.035, (obs_ic_raw, expected_spearman_ic)
    assert abs(obs_ic_ortho - expected_spearman_ic) < 0.035, (obs_ic_ortho, expected_spearman_ic)

    # Half-life recovery within +/- 3.5 days
    est_hl = g1.result.metrics["estimated_halflife_ortho"]
    assert est_hl is not None
    assert abs(float(est_hl) - target_hl) < 3.5, (est_hl, target_hl)

    # Quantiles must be strictly monotonic Q5 > Q4 > Q3 > Q2 > Q1
    assert float(g1.result.metrics["quantiles_ortho"]["monotonicity_spearman"]) >= 0.99


def test_frictionless_reconciliation_with_alphalens_reloaded(tmp_path: Path) -> None:
    """Verify Gate 1 Spearman IC and quantile returns reconcile with alphalens-reloaded."""
    alphalens = pytest.importorskip("alphalens")

    cfg = SyntheticConfig(
        n_assets=80,
        n_days=140,
        oos_fraction=0.0,
        chinext_fraction=0.0,
        star_fraction=0.0,
        bse_fraction=0.0,
        delist_fraction=0.0,
        st_fraction=0.0,
        ipo_fraction=0.0,
        suspend_prob=0.0,
        split_prob=0.0,
        enforce_price_limits=False,
        size_premium_daily=0.0,
        vol_premium_daily=0.0,
        reversal_strength=0.0,
        amihud_premium_daily=0.0,
        planted_ic=0.12,
        planted_halflife=6.0,
        seed=202,
    )
    snap, bundle = generate_synthetic_snapshot(tmp_path / "al_snap", cfg)
    assert bundle.planted_alpha is not None
    planted = bundle.planted_alpha

    spec = FactorSpec(
        name="al_reconcile_alpha",
        fn=lambda view, params: planted.filter(pl.col("trade_date") <= view.as_of_date),
    )
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5), primary_horizon=1, n_quantiles=5)

    # Build alphalens inputs from exact same PIT adjusted close prices & normalized raw factor
    view = PITPanelView(snap)
    panel_pd = view.panel(with_adjusted_prices=True).select(["trade_date", "asset_id", "adj_close"]).to_pandas()
    panel_pd["trade_date"] = pd.to_datetime(panel_pd["trade_date"])
    prices = panel_pd.pivot(index="trade_date", columns="asset_id", values="adj_close").sort_index()

    fac_pd = g1.normalized_panel.select(["trade_date", "asset_id", "factor_raw"]).to_pandas()
    fac_pd["trade_date"] = pd.to_datetime(fac_pd["trade_date"])
    fac_series = fac_pd.set_index(["trade_date", "asset_id"])["factor_raw"].sort_index()

    for horizon in (1, 5):
        fd = alphalens.utils.get_clean_factor_and_forward_returns(
            fac_series,
            prices,
            quantiles=5,
            periods=(horizon,),
            max_loss=0.35,
        )
        al_ic = alphalens.performance.factor_information_coefficient(fd)
        al_dates = set(al_ic.index.date)
        our_ic_df = g1.daily_ic_raw[horizon]
        our_dates = set(our_ic_df["trade_date"].to_list())
        shared = sorted(al_dates & our_dates)
        shared_set = set(shared)
        assert len(shared) >= 100
        al_mask = [ts.date() in shared_set for ts in al_ic.index]
        al_mean = float(al_ic.loc[al_mask, f"{horizon}D"].mean())
        our_mean = float(our_ic_df.filter(pl.col("trade_date").is_in(shared))["ic"].mean())
        assert abs(our_mean - al_mean) < 1e-4, (horizon, our_mean, al_mean)

        if horizon == 1:
            al_q_mean, _ = alphalens.performance.mean_return_by_quantile(fd, demeaned=False)
            al_spread_1d = float(al_q_mean["1D"].iloc[-1] - al_q_mean["1D"].iloc[0])
            our_spread_1d = float(g1.result.metrics["quantiles_raw"]["top_bottom_spread"])
            assert abs(our_spread_1d - al_spread_1d) < 2e-4, (our_spread_1d, al_spread_1d)
