"""Oracle 4: Accounting conservation (<1e-9), zero-cost quantile merge == benchmark, and bit-level reproducibility."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from null_alpha.contracts.audit import AuditReport
from null_alpha.contracts.verdict import GateThresholds, aggregate_status
from null_alpha.gates.gate1_hygiene import run_gate1_hygiene
from null_alpha.gates.gate2_execution import ExecutionConfig, run_gate2_execution
from null_alpha.pit.snapshot import load_snapshot
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.pit.view import FactorSpec


def test_accounting_conservation_and_frictionless_quantile_merge_equals_benchmark(tmp_path: Path) -> None:
    """Weights + cash == 1.0 (<1e-9), NAV consistent, and frictionless weighted quantile merge == benchmark."""
    cfg = SyntheticConfig(
        n_assets=80,
        n_days=140,
        oos_fraction=0.0,
        delist_fraction=0.0,
        suspend_prob=0.0,
        split_prob=0.002,
        enforce_price_limits=False,
        planted_ic=0.10,
        planted_halflife=10.0,
        seed=55,
    )
    snap, bundle = generate_synthetic_snapshot(tmp_path / "acct_snap", cfg)
    assert bundle.planted_alpha is not None
    planted = bundle.planted_alpha

    spec = FactorSpec(
        name="planted_acct",
        fn=lambda view, params: planted.filter(pl.col("trade_date") <= view.as_of_date),
    )
    from null_alpha.profiles import CNAMainboardProfile

    profile = CNAMainboardProfile()
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5), primary_horizon=1, market_profile=profile)

    g2 = run_gate2_execution(
        snap,
        g1.normalized_panel,
        config=ExecutionConfig.frictionless(signal_col="factor_raw", n_quantiles=5),
        market_profile=profile,
    )

    acct = g2.result.metrics["accounting"]
    assert acct["max_weight_sum_err"] < 1e-12
    assert acct["nav_recursion_err"] < 1e-12
    assert acct["quantile_merge_vs_benchmark_max_diff"] < 1e-12


def test_realistic_limits_suspensions_and_cost_drag_reduce_net_vs_gross(tmp_path: Path) -> None:
    """With cn_a_mainboard +/-10% limits, suspensions, 0.05% stamp duty & sqrt(ADV) impact, net < gross."""
    from null_alpha.profiles import CNAMainboardProfile

    cfg = SyntheticConfig(
        n_assets=100,
        n_days=180,
        oos_fraction=0.0,
        delist_fraction=0.08,
        suspend_prob=0.03,
        enforce_price_limits=True,
        daily_idio_vol=0.04,  # high vol triggers real limit-up/limit-down hits
        planted_ic=0.14,
        planted_halflife=5.0,
        seed=56,
    )
    snap, bundle = generate_synthetic_snapshot(tmp_path / "limits_snap", cfg)
    assert bundle.planted_alpha is not None
    planted = bundle.planted_alpha

    spec = FactorSpec(
        name="planted_realistic",
        fn=lambda view, params: planted.filter(pl.col("trade_date") <= view.as_of_date),
    )
    profile = CNAMainboardProfile()
    g1 = run_gate1_hygiene(snap, spec, horizons=(1, 5), primary_horizon=1, market_profile=profile)
    g2 = run_gate2_execution(
        snap,
        g1.normalized_panel,
        config=ExecutionConfig.from_profile(profile, signal_col="factor_ortho", exec_price="vwap"),
        market_profile=profile,
    )

    assert g2.primary_perspective == "long_only_excess"
    assert g2.max_accounting_err < 1e-9
    total_blocked = (
        g2.result.metrics["blocked_buys_long"]
        + g2.result.metrics["blocked_sells_long"]
        + g2.result.metrics["blocked_buys_short"]
        + g2.result.metrics["blocked_sells_short"]
    )
    assert total_blocked > 0
    # Net return must be strictly lower than gross return on BOTH primary LO Excess and auxiliary LS
    assert g2.result.metrics["primary_net"]["cum_return"] < g2.result.metrics["primary_gross"]["cum_return"]
    assert g2.result.metrics["long_short_net"]["cum_return"] < g2.result.metrics["long_short_gross"]["cum_return"]
    assert g2.result.metrics["avg_daily_cost_bps"] > 0.0


def test_bit_level_reproducibility_from_same_manifest_hash(tmp_path: Path) -> None:
    """Two independent runs from the same immutable snapshot produce byte-identical audit.json."""
    cfg = SyntheticConfig(
        n_assets=60,
        n_days=120,
        oos_fraction=0.2,
        planted_ic=0.12,
        planted_halflife=8.0,
        seed=77,
    )
    snap_dir = tmp_path / "repro_snap"
    _, bundle = generate_synthetic_snapshot(snap_dir, cfg)
    assert bundle.planted_alpha is not None
    planted = bundle.planted_alpha
    spec = FactorSpec(
        name="planted_repro",
        fn=lambda view, params: planted.filter(pl.col("trade_date") <= view.as_of_date),
    )

    def run_once() -> tuple[str, str]:
        loaded = load_snapshot(snap_dir, verify_hashes=True)
        thresholds = GateThresholds.for_profile("screening")
        g1 = run_gate1_hygiene(loaded, spec, horizons=(1, 5), primary_horizon=1, thresholds=thresholds)
        g2 = run_gate2_execution(loaded, g1.normalized_panel, thresholds=thresholds)
        report = AuditReport(
            factor_name=spec.name,
            factor_params=spec.params,
            snapshot_id=loaded.snapshot_id,
            manifest_sha256=loaded.manifest_sha256,
            overall_status=aggregate_status([g1.result.status, g2.result.status]),
            thresholds=thresholds,
            gates=(g1.result, g2.result),
        )
        return report.to_canonical_json(), report.digest_sha256()

    json1, sha1 = run_once()
    json2, sha2 = run_once()
    assert json1 == json2
    assert sha1 == sha2
