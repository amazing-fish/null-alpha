"""Tests for Kernel/MarketProfile decoupling and cn_a_mainboard universe & PIT filtering rules."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from null_alpha.gates.gate1_hygiene import run_gate1_hygiene
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.pit.view import FactorSpec
from null_alpha.profiles import (
    CNAMainboardProfile,
    CryptoPerpProfile,
    USEquityProfile,
    get_market_profile,
)


def test_cn_a_mainboard_excludes_chinext_star_bse_and_keeps_delisted_mainboard(tmp_path: Path) -> None:
    """cn_a_mainboard keeps SH/SZ mainboard (including delisted) and strictly drops 300/301/688/689/43/83/87/92."""
    cfg = SyntheticConfig(
        n_assets=100,
        n_days=140,
        oos_fraction=0.0,
        chinext_fraction=0.12,
        star_fraction=0.10,
        bse_fraction=0.08,
        delist_fraction=0.10,
        st_fraction=0.10,
        ipo_fraction=0.08,
        seed=501,
    )
    snap, _ = generate_synthetic_snapshot(tmp_path / "mb_snap", cfg)
    profile = get_market_profile("cn_a_mainboard")
    assert isinstance(profile, CNAMainboardProfile)
    assert profile.execution_rule.primary_perspective == "long_only_excess"
    assert profile.execution_rule.settlement_lag_days == 1
    assert profile.execution_rule.default_limit_pct == 0.10
    assert profile.cost_model.sell_tax_bps == 5.0  # 0.05% sell stamp duty

    full_master = snap.security_master_pit
    # Confirm raw dirty snapshot actually contains all 5 boards
    raw_boards = set(full_master["board"].unique().to_list())
    assert {"MAIN_SH", "MAIN_SZ", "CHINEXT", "STAR", "BSE"}.issubset(raw_boards)

    # Apply structural universe filter
    mb_only = full_master.filter(profile.filter_universe_expr())
    mb_boards = set(mb_only["board"].unique().to_list())
    assert mb_boards == {"MAIN_SH", "MAIN_SZ"}

    # No excluded prefixes remain
    prefixes = {aid.split(".")[0][:3] for aid in mb_only["asset_id"].unique().to_list()}
    assert prefixes.isdisjoint({"300", "301", "688", "689"})
    prefixes_2 = {aid.split(".")[0][:2] for aid in mb_only["asset_id"].unique().to_list()}
    assert prefixes_2.isdisjoint({"43", "83", "87", "92"})

    # Historically delisted mainboard stocks MUST still be retained (no survivorship bias!)
    delisted_mb = mb_only.filter(pl.col("delist_date").is_not_null())
    assert delisted_mb.height > 0

    # Apply daily PIT tradable filter: zero ST, zero suspended, zero listed_trading_days < 60
    tradable = mb_only.filter(profile.filter_tradable_pit_expr())
    assert tradable.filter(pl.col("is_st")).height == 0
    assert tradable.filter(pl.col("is_suspended")).height == 0
    assert tradable.filter(pl.col("listed_trading_days") < 60).height == 0

    # Confirm IPO stocks enter the tradable pool once listed_trading_days reaches 60
    ipo_assets = (
        mb_only.filter(pl.col("listed_trading_days") < 60)["asset_id"].unique().to_list()
    )
    assert len(ipo_assets) > 0
    matured_ipo = tradable.filter(pl.col("asset_id").is_in(ipo_assets))
    assert matured_ipo.height > 0
    assert matured_ipo["listed_trading_days"].min() >= 60


def test_gate1_respects_cn_a_mainboard_universe_and_stubs_expose_contracts(tmp_path: Path) -> None:
    """Gate 1 evaluates strictly within cn_a_mainboard tradable universe; US/Crypto stubs conform."""
    cfg = SyntheticConfig(
        n_assets=90,
        n_days=140,
        oos_fraction=0.0,
        chinext_fraction=0.15,
        star_fraction=0.10,
        bse_fraction=0.05,
        st_fraction=0.10,
        ipo_fraction=0.08,
        planted_ic=0.14,
        planted_halflife=8.0,
        seed=502,
    )
    snap, bundle = generate_synthetic_snapshot(tmp_path / "mb_g1", cfg)
    assert bundle.planted_alpha is not None
    planted = bundle.planted_alpha

    profile = CNAMainboardProfile()
    spec = FactorSpec(
        name="planted_mb",
        fn=lambda view, params: planted.filter(pl.col("trade_date") <= view.as_of_date),
    )
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5), primary_horizon=1, market_profile=profile)

    assert g1.result.metrics["market_profile_id"] == "cn_a_mainboard"
    eval_assets = set(g1.normalized_panel["asset_id"].unique().to_list())
    for aid in eval_assets:
        code = aid.split(".")[0]
        assert not code.startswith(("300", "301", "688", "689", "43", "83", "87", "92"))

    # Verify extension stubs conform cleanly
    us = get_market_profile("us_equity")
    cr = get_market_profile("crypto_perp")
    assert isinstance(us, USEquityProfile)
    assert isinstance(cr, CryptoPerpProfile)
    assert us.execution_rule.primary_perspective == "long_short"
    assert us.cost_model.borrow_fee_bps_ann > 0.0
    assert cr.annualization_days == 365.0
    assert cr.industry_col is None
