"""Oracle 1: White-noise calibration (100 random factors) — Newey-West ~5% FPR and Gate 3 rejection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from null_alpha.contracts.trial_ledger import TrialLedger, TrialLedgerIntegrityError
from null_alpha.gates.gate3_falsify import Gate3Config, run_gate3_falsify
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.pit.view import FactorSpec
from null_alpha.stats.cv import (
    combinatorial_purged_cv_splits,
    compute_cscv_pbo,
    purged_embargoed_kfold,
)
from null_alpha.stats.hac import newey_west_summary
from null_alpha.stats.kernels import numba_cs_permutation_test
from null_alpha.stats.multiple_testing import compute_deflated_sharpe_ratio, run_hansen_spa


def test_white_noise_100_factors_newey_west_fpr_and_gate3_interception() -> None:
    """100 pure white-noise cross-sectional factors: NW |t|>1.96 FPR ~5%, Permutation/SPA/PBO block."""
    rng = np.random.default_rng(12345)
    T, N = 220, 80
    M = 100

    # Pure random forward returns (zero predictability)
    fwd_rets = rng.normal(0.0, 0.02, size=(T, N))

    nw_false_positives = 0
    perm_false_positives = 0
    ls_ret_matrix = np.zeros((T, M), dtype=np.float64)

    for m in range(M):
        sig = rng.standard_normal((T, N))
        # Daily Pearson IC on standardized random signals
        s_z = (sig - sig.mean(axis=1, keepdims=True)) / (sig.std(axis=1, keepdims=True) + 1e-12)
        r_z = (fwd_rets - fwd_rets.mean(axis=1, keepdims=True)) / (fwd_rets.std(axis=1, keepdims=True) + 1e-12)
        daily_ic = np.mean(s_z * r_z, axis=1)

        hac = newey_west_summary(daily_ic, horizon=1)
        if abs(hac.t_stat) > 1.96:
            nw_false_positives += 1

        # Top-bottom quintile long-short return for SPA & PBO
        k = max(1, N // 5)
        order = np.argsort(sig, axis=1)
        rows = np.arange(T)[:, None]
        top_r = np.mean(fwd_rets[rows, order[:, -k:]], axis=1)
        bot_r = np.mean(fwd_rets[rows, order[:, :k]], axis=1)
        ls_ret_matrix[:, m] = top_r - bot_r

        # Check permutation on first 20 random factors (fast & representative)
        if m < 20:
            _, pval, _ = numba_cs_permutation_test(sig, fwd_rets, 200, 1000 + m)
            if pval <= 0.05:
                perm_false_positives += 1

    # Under H0 with M=100, expected NW false positives is ~5 (binomial 99% interval: [0, 13])
    fpr_nw = nw_false_positives / M
    assert 0.01 <= fpr_nw <= 0.13, f"Unexpected Newey-West FPR={fpr_nw:.3f} ({nw_false_positives}/100)"

    # Permutation rejection rate on pure noise must stay low (~5%, <= 20% on 20 draws)
    assert perm_false_positives <= 4, f"Too many permutation false positives: {perm_false_positives}/20"

    # Even if we cherry-pick the LUCKIEST of the 100 white-noise factors:
    # 1) Hansen SPA across all 100 trials must NOT be fooled (p > 0.05)
    spa = run_hansen_spa(ls_ret_matrix, n_bootstrap=400, seed=42)
    assert spa.pvalue_consistent > 0.05, f"SPA failed to catch 100-trial data snooping: p={spa.pvalue_consistent}"

    # 2) CSCV / PBO across the 100 white-noise trials must indicate high overfitting (~0.50)
    cscv = compute_cscv_pbo(ls_ret_matrix, n_subsets=10)
    assert cscv.pbo >= 0.35, f"Expected high PBO on 100 pure-noise trials, got {cscv.pbo}"

    # 3) DSR on the luckiest white-noise factor adjusted for M=100 must stay well below 0.95
    sharpes = np.mean(ls_ret_matrix, axis=0) / (np.std(ls_ret_matrix, axis=0, ddof=1) + 1e-12)
    best_idx = int(np.argmax(sharpes))
    dsr = compute_deflated_sharpe_ratio(ls_ret_matrix[:, best_idx], n_trials=M, trial_sharpes_period=sharpes)
    assert dsr.dsr < 0.90, f"DSR failed to deflate cherry-picked white noise: DSR={dsr.dsr}"


def test_poison_pill_needle_overfit_rejected_by_gate3_ablation_and_pbo(tmp_path: Path) -> None:
    """Oracle 3 (Poison Pill #3): Single-point 'needle' overfit factor MUST be REJECTED by Gate 3."""
    cfg = SyntheticConfig(
        n_assets=70,
        n_days=140,
        oos_fraction=0.0,
        delist_fraction=0.0,
        suspend_prob=0.0,
        enforce_price_limits=False,
        size_premium_daily=0.0,
        vol_premium_daily=0.0,
        reversal_strength=0.0,
        amihud_premium_daily=0.0,
        planted_ic=0.18,
        planted_halflife=6.0,
        seed=88,
    )
    snap, bundle = generate_synthetic_snapshot(tmp_path / "needle_snap", cfg)
    assert bundle.planted_alpha is not None
    planted = bundle.planted_alpha
    rng = np.random.default_rng(999)

    # Needle factor: ONLY returns true signal at exact magic (w1=13, w2=27); all neighboring params are pure noise!
    def needle_factor_fn(view, params):
        w1 = int(params.get("w1", 13))
        w2 = int(params.get("w2", 27))
        sub = planted.filter(pl.col("trade_date") <= view.as_of_date)
        if w1 == 13 and w2 == 27:
            return sub
        local_rng = np.random.default_rng(1000 * w1 + w2)
        noise = local_rng.standard_normal(sub.height)
        return sub.with_columns(pl.Series("factor_value", noise))

    spec = FactorSpec(
        name="poison_needle_overfit",
        fn=needle_factor_fn,
        params={"w1": 13, "w2": 27},
        param_grid={"w1": [11, 13, 15], "w2": [25, 27, 29]},
    )

    norm_panel = planted.rename({"factor_value": "factor_ortho"})
    # Give a strong positive IS return series so ONLY ablation cliff catches the needle!
    ls_net = np.concatenate([[0.0], rng.normal(0.004, 0.008, size=len(snap.trade_dates) - 1)])

    g3 = run_gate3_falsify(
        snap,
        spec,
        norm_panel,
        ls_net,
        config=Gate3Config(n_permutations=200, n_bootstrap=200, cscv_subsets=8, seed=42),
    )

    assert g3.status == "REJECT"
    assert g3.metrics["ablation_2d"] is not None
    assert g3.metrics["ablation_2d"]["plateau_survival_rate"] < 0.25
    assert any("PARAMETER_CLIFF_OVERFIT" in r for r in g3.rejection_reasons)


def test_purged_embargoed_kfold_and_cpcv_have_strict_gap() -> None:
    """Purged & Embargoed K-Fold and CPCV never leak overlapping labels across boundaries."""
    n_samples = 200
    purge = 5
    embargo_pct = 0.02  # embargo = 4
    embargo = 4

    for train_idx, test_idx in purged_embargoed_kfold(
        n_samples, n_splits=5, purge_gap=purge, embargo_pct=embargo_pct
    ):
        assert set(train_idx).isdisjoint(set(test_idx))
        t_start, t_end = int(test_idx[0]), int(test_idx[-1])
        # No train sample within [t_start - purge, t_end + purge + embargo]
        assert not np.any((train_idx >= t_start - purge) & (train_idx <= t_end + purge + embargo))

    cpcv_splits = list(
        combinatorial_purged_cv_splits(n_samples, n_groups=6, n_test_groups=2, purge_gap=purge, embargo_pct=embargo_pct)
    )
    assert len(cpcv_splits) == 15  # C(6, 2) = 15
    for train_idx, test_idx in cpcv_splits:
        assert set(train_idx).isdisjoint(set(test_idx))


def test_trial_ledger_hash_chain_detects_tampering(tmp_path: Path) -> None:
    """TrialLedger tracks M across runs and raises TrialLedgerIntegrityError if edited."""
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    e1 = ledger.append(
        factor_name="f1",
        factor_params={"w": 5},
        snapshot_sha256="abc",
        gate_reached="gate1_hygiene",
        status="REJECT",
        is_sharpe=0.1,
        is_returns=[0.001, -0.002, 0.003],
    )
    e2 = ledger.append(
        factor_name="f2",
        factor_params={"w": 10},
        snapshot_sha256="abc",
        gate_reached="gate3_falsify",
        status="PASS",
        is_sharpe=1.5,
        is_returns=[0.002, 0.003, 0.001],
    )
    assert e1.trial_index == 1
    assert e2.trial_index == 2
    assert e2.prev_entry_sha256 == e1.entry_sha256
    assert len(ledger.snapshot_trials("abc")) == 2

    # Tamper line 1 (e.g., trying to hide a failed trial by changing status)
    text = ledger.path.read_text(encoding="utf-8").replace('"REJECT"', '"PASS"')
    ledger.path.write_text(text, encoding="utf-8")
    try:
        ledger.load_entries(verify=True)
        raise AssertionError("Expected TrialLedgerIntegrityError")
    except TrialLedgerIntegrityError:
        pass
