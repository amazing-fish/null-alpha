"""Oracle 5: Golden Calibration Zoo (REV21, IVOL, AMIHUD), Gate 4 OOS decay, HTML & CLI end-to-end."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from null_alpha.cli import main as cli_main
from null_alpha.gates.gate1_hygiene import run_gate1_hygiene
from null_alpha.gates.gate3_falsify import Gate3Config
from null_alpha.pipeline import PipelineConfig, run_falsification_pipeline
from null_alpha.pit.snapshot import load_snapshot
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.pit.view import FactorSpec
from null_alpha.report.html_renderer import render_audit_html
from null_alpha.zoo.classic import get_golden_factor


def test_golden_calibration_zoo_directions_and_style_exposures(tmp_path: Path) -> None:
    """REV21, IVOL, and AMIHUD pass causal hygiene and match academic direction & exposure consensus."""
    cfg = SyntheticConfig(
        n_assets=120,
        n_days=260,
        oos_fraction=0.20,
        size_premium_daily=0.0005,
        vol_premium_daily=-0.0018,
        reversal_strength=-0.0022,
        amihud_premium_daily=0.0018,
        seed=303,
    )
    snap, _ = generate_synthetic_snapshot(tmp_path / "zoo_snap", cfg)

    from null_alpha.profiles import CNAMainboardProfile

    profile = CNAMainboardProfile()
    # 1. REV21 (21-day short-term reversal): positive IC, survives orthogonalization cleanly
    g1_rev = run_gate1_hygiene(
        snap, get_golden_factor("rev21"), horizons=(1, 5, 21), primary_horizon=1, market_profile=profile
    )
    assert g1_rev.result.metrics["causal"]["passed"] is True
    assert g1_rev.result.metrics["market_profile_id"] == "cn_a_mainboard"
    assert float(g1_rev.result.metrics["ic_decay_raw"]["1"]["mean"]) > 0.0
    assert float(g1_rev.result.metrics["ic_decay_ortho"]["1"]["t_stat"]) > 1.96

    # 2. IVOL (negative idiosyncratic volatility): positive raw IC & strong negative resid_vol loading
    g1_ivol = run_gate1_hygiene(
        snap, get_golden_factor("ivol"), horizons=(1, 5, 21), primary_horizon=1, market_profile=profile
    )
    assert g1_ivol.result.metrics["causal"]["passed"] is True
    assert float(g1_ivol.result.metrics["ic_decay_raw"]["1"]["mean"]) > 0.0
    assert float(g1_ivol.result.metrics["style_exposures"]["resid_vol"]) < -0.75

    # 3. AMIHUD (illiquidity premium): positive raw IC & negative size / negative liquidity loadings
    g1_ami = run_gate1_hygiene(
        snap, get_golden_factor("amihud"), horizons=(1, 5, 21), primary_horizon=1, market_profile=profile
    )
    assert g1_ami.result.metrics["causal"]["passed"] is True
    assert float(g1_ami.result.metrics["ic_decay_raw"]["1"]["mean"]) > 0.0
    assert float(g1_ami.result.metrics["style_exposures"]["size"]) < -0.40
    assert float(g1_ami.result.metrics["style_exposures"]["liquidity"]) < -0.40


def test_end_to_end_4gate_pipeline_oos_lockbox_and_byte_reproducible_html(tmp_path: Path) -> None:
    """True planted alpha passes all 4 gates under cn_a_mainboard; audit.json & HTML are byte-identical."""
    cfg = SyntheticConfig(
        n_assets=120,
        n_days=240,
        oos_fraction=0.25,
        delist_fraction=0.05,
        suspend_prob=0.01,
        enforce_price_limits=True,
        size_premium_daily=0.0,
        vol_premium_daily=0.0,
        reversal_strength=0.0,
        amihud_premium_daily=0.0,
        planted_ic=0.14,
        planted_halflife=10.0,
        seed=404,
    )
    snap_dir = tmp_path / "e2e_snap"
    _, bundle = generate_synthetic_snapshot(snap_dir, cfg)
    assert bundle.planted_alpha is not None
    planted = bundle.planted_alpha

    # Smooth plateau around window=1..5 (moving average of planted alpha)
    def smooth_alpha_fn(view, params):
        w = int(params.get("smooth_w", 3))
        sub = planted.filter(pl.col("trade_date") <= view.as_of_date).sort(["asset_id", "trade_date"])
        return sub.with_columns(
            pl.col("factor_value").rolling_mean(window_size=w, min_samples=1).over("asset_id").alias("factor_value")
        )

    spec = FactorSpec(
        name="planted_smooth_alpha",
        fn=smooth_alpha_fn,
        params={"smooth_w": 3},
        param_grid={"smooth_w": [1, 2, 3, 5, 8]},
        description="Planted smooth orthogonal alpha for 4-gate E2E validation",
    )

    pipe_cfg = PipelineConfig(
        market_profile_id="cn_a_mainboard",
        profile="screening",
        horizons=(1, 5, 10, 21),
        primary_horizon=1,
        gate3_config=Gate3Config(n_permutations=200, n_bootstrap=200, cscv_subsets=8, seed=42),
        fail_fast=True,
    )

    snap1 = load_snapshot(snap_dir, verify_hashes=True)
    snap2 = load_snapshot(snap_dir, verify_hashes=True)
    rep1 = run_falsification_pipeline(snap1, spec, config=pipe_cfg)
    rep2 = run_falsification_pipeline(snap2, spec, config=pipe_cfg)

    assert rep1.market_profile_id == "cn_a_mainboard"
    assert rep1.primary_perspective == "long_only_excess"
    assert rep1.overall_status in ("PASS", "WARN")
    assert rep1.stopped_early is False
    assert len(rep1.gates) == 4
    g4 = rep1.gates[3]
    assert g4.gate_id == "gate4_oos_decay"
    assert g4.metrics["ic_retention_ratio_ortho"] > 0.50

    # Byte-identical audit.json AND deterministic offline HTML
    assert rep1.to_canonical_json() == rep2.to_canonical_json()
    assert rep1.digest_sha256() == rep2.digest_sha256()

    html1 = render_audit_html(rep1)
    html2 = render_audit_html(rep2)
    assert html1 == html2
    assert "http://" not in html1 and "https://" not in html1  # strictly zero CDN
    assert "<svg " in html1
    assert "cn_a_mainboard" in html1
    assert "long_only_excess" in html1
    assert "planted_smooth_alpha" in html1


def test_cli_end_to_end_smoke(tmp_path: Path) -> None:
    """CLI builds snapshot, audits rev21 with trial ledger, and renders offline HTML."""
    snap_dir = tmp_path / "cli_snap"
    audit_json = tmp_path / "out" / "audit.json"
    audit_html = tmp_path / "out" / "report.html"
    ledger_path = tmp_path / "out" / "trials.jsonl"

    assert cli_main(["build-synthetic", "--out", str(snap_dir), "--assets", "60", "--days", "140", "--seed", "9"]) == 0
    assert (
        cli_main(
            [
                "audit",
                "--snapshot",
                str(snap_dir),
                "--factor",
                "rev21",
                "--profile",
                "screening",
                "--skip-gate3",
                "--no-fail-fast",
                "--ledger",
                str(ledger_path),
                "--out-json",
                str(audit_json),
                "--out-html",
                str(audit_html),
            ]
        )
        == 0
    )
    assert audit_json.exists()
    assert audit_html.exists()
    assert ledger_path.exists()

    # Re-render standalone HTML purely from audit.json
    rerendered = tmp_path / "out" / "report_from_json.html"
    assert cli_main(["render", "--audit-json", str(audit_json), "--out-html", str(rerendered)]) == 0
    assert rerendered.read_text(encoding="utf-8") == audit_html.read_text(encoding="utf-8")
