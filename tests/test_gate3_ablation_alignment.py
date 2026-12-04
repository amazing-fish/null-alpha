"""Unit & integration tests for Gate 3 rebalance_freq and signal_col ablation alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from null_alpha.gates.gate3_falsify import run_2d_parameter_ablation
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.pit.view import FactorSpec, PITPanelView
from null_alpha.profiles import get_market_profile
from null_alpha.stats.kernels import (
    numba_fast_quantile_excess_returns,
    numba_fast_quantile_ls_returns,
)


def test_numba_fast_quantile_kernels_honor_rebalance_freq() -> None:
    """Verify rebalance_freq > 1 holds drifted quantile & benchmark weights and switches quantiles on scheduled day 4."""
    # 6 days, 10 assets; day 0 picks top-2 = {8, 9} and bottom-2 = {0, 1}.
    # Days 1..3 invert the signal (non-rebalance days: hold drifted {8, 9} / {0, 1}).
    # Day 4 (scheduled rebalance) selects NEW quantiles: top-2 = {0, 1} and bottom-2 = {8, 9}.
    T, N = 6, 10
    sig = np.zeros((T, N), dtype=np.float64)
    sig[0] = np.arange(N, dtype=np.float64)
    sig[1:4] = -np.arange(N, dtype=np.float64)  # inverted signal on non-rebalance days
    sig[4:] = -np.arange(N, dtype=np.float64)  # new quantiles on scheduled rebalance day 4

    rets = np.zeros((T, N), dtype=np.float64)
    # Assets 8 and 9 earn +5% and +15% on day 0 (so weights drift!) and +2% / +8% on day 1
    rets[0, 8] = 0.05
    rets[0, 9] = 0.15
    rets[1, 8] = 0.02
    rets[1, 9] = 0.08
    # Assets 0 and 1 earn -5% on day 0 and -2% on day 1
    rets[0, 0] = -0.05
    rets[0, 1] = -0.05
    rets[1, 0] = -0.02
    rets[1, 1] = -0.02
    # Day 4 nonzero returns: newly selected top-2 {0, 1} earn +6% / +4%, bottom-2 {8, 9} earn -3% / -1%
    rets[4, 0] = 0.06
    rets[4, 1] = 0.04
    rets[4, 8] = -0.03
    rets[4, 9] = -0.01

    ex_daily = numba_fast_quantile_excess_returns(sig, rets, 0.2, 1)
    ex_hold = numba_fast_quantile_excess_returns(sig, rets, 0.2, 4)

    # Day 0 identical (both pick {8, 9} equal-weighted vs equal-weight universe)
    assert np.isclose(ex_daily[0], ex_hold[0], atol=1e-12)

    # Day 1: daily flips to {0, 1} (negative), whereas hold keeps drifted {8, 9} vs drifted equal-weight benchmark!
    w8 = 0.5 * 1.05 / (0.5 * 1.05 + 0.5 * 1.15)
    w9 = 0.5 * 1.15 / (0.5 * 1.05 + 0.5 * 1.15)
    expected_long_d1 = w8 * 0.02 + w9 * 0.08
    wb_raw = (1.0 + rets[0]) / N
    wb_d1 = wb_raw / float(np.sum(wb_raw))
    expected_bench_d1 = float(np.dot(wb_d1, rets[1]))
    assert np.isclose(ex_hold[1], expected_long_d1 - expected_bench_d1, atol=1e-12)
    assert ex_hold[1] > 0.0
    assert ex_daily[1] < 0.0

    # Day 4 (scheduled rebalance): both kernels switch to new top-2 {0, 1} and reset benchmark to equal weights
    expected_ex_d4 = 0.5 * (0.06 + 0.04) - float(np.mean(rets[4]))
    assert np.isclose(ex_hold[4], expected_ex_d4, atol=1e-12)
    assert np.isclose(ex_daily[4], expected_ex_d4, atol=1e-12)

    # Long-short kernel respects rebalance_freq, day-1 drift, and day-4 quantile switch
    ls_daily = numba_fast_quantile_ls_returns(sig, rets, 0.2, 1)
    ls_hold = numba_fast_quantile_ls_returns(sig, rets, 0.2, 4)
    assert np.isclose(ls_daily[0], ls_hold[0], atol=1e-12)
    assert np.isclose(ls_hold[1], expected_long_d1 - (-0.02), atol=1e-12)
    assert ls_hold[1] > 0.0
    assert ls_daily[1] < 0.0
    expected_ls_d4 = 0.5 * (0.06 + 0.04) - 0.5 * (-0.03 - 0.01)
    assert np.isclose(ls_hold[4], expected_ls_d4, atol=1e-12)
    assert np.isclose(ls_daily[4], expected_ls_d4, atol=1e-12)


def test_numba_kernels_follow_absolute_schedule_and_drifting_benchmark() -> None:
    """Verify absolute grid (t % step == 0), flat on sparse scheduled sessions, and drifting benchmark."""
    T, N = 10, 10
    sig = np.tile(np.arange(N, dtype=np.float64), (T, 1))
    # Leading two rows missing signals: scheduled t=0 has <5 valid pairs -> stays flat through t=0..3, enters at t=4
    sig[0:2, :] = np.nan
    # Scheduled t=8 has only 4 valid pairs (<5) -> must go flat on t=8 and t=9 (not hold stale t=4 weights)
    sig[8, 4:] = np.nan

    rets = np.full((T, N), 0.01, dtype=np.float64)
    rets[:, 8:10] = 0.05
    rets[:, 0:2] = -0.02

    ls_hold = numba_fast_quantile_ls_returns(sig, rets, 0.2, 4)
    ex_hold = numba_fast_quantile_excess_returns(sig, rets, 0.2, 4)
    assert np.allclose(ls_hold[:4], 0.0)
    assert np.allclose(ex_hold[:4], 0.0)
    assert ls_hold[4] > 0.0 and ex_hold[4] > 0.0
    assert np.allclose(ls_hold[8:], 0.0)
    assert np.allclose(ex_hold[8:], 0.0)

    # Drifting equal-weight benchmark check: asset 0 returns +100% on days 0 & 1, others 0%
    sig2 = np.tile(np.arange(N, dtype=np.float64), (4, 1))
    rets2 = np.zeros((4, N), dtype=np.float64)
    rets2[0, 0] = 1.0
    rets2[1, 0] = 1.0
    # Top-2 are {8, 9} (0% return); benchmark drifts from 1/10 on day 0 to 2/11 on day 1
    ex_drift = numba_fast_quantile_excess_returns(sig2, rets2, 0.2, 4)
    assert np.isclose(ex_drift[0], -0.1, atol=1e-12)
    assert np.isclose(ex_drift[1], -(2.0 / 11.0), atol=1e-12)


def test_gate3_ablation_neutralizes_signal_col_and_records_rebalance_freq(tmp_path: Path) -> None:
    """When signal_col='factor_ortho', ablation neutralizes variants and records rebalance_freq/signal_col."""
    snap, _ = generate_synthetic_snapshot(
        tmp_path / "snap",
        SyntheticConfig(n_assets=50, n_days=140, seed=29),
    )
    mp = get_market_profile("cn_a_mainboard")
    view = PITPanelView(snap, as_of_date=snap.is_end_date)

    # Construct a factor heavily contaminated by log(float_mkt_cap) + rev21 alpha
    def size_contaminated_rev(v: PITPanelView, params: dict[str, int]) -> pl.DataFrame:
        lb = int(params.get("lookback", 21))
        p = v.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
        rev = -(pl.col("adj_close") / pl.col("adj_close").shift(lb).over("asset_id") - 1.0)
        return p.with_columns(
            (5.0 * pl.col("float_mkt_cap").clip(lower_bound=1.0).log() + rev).alias("factor_value")
        ).select(["trade_date", "asset_id", "factor_value"])

    spec = FactorSpec(
        name="size_contaminated_rev",
        fn=size_contaminated_rev,
        params={"lookback": 21},
        param_grid={"lookback": [15, 21, 30]},
    )

    res_ortho = run_2d_parameter_ablation(
        view,
        spec,
        rebalance_freq=5,
        signal_col="factor_ortho",
        market_profile=mp,
    )
    res_raw = run_2d_parameter_ablation(
        view,
        spec,
        rebalance_freq=5,
        signal_col="factor_raw",
        market_profile=mp,
    )
    res_noprofile = run_2d_parameter_ablation(
        view,
        spec,
        rebalance_freq=5,
        signal_col="factor_raw",
        market_profile=None,
    )
    assert res_ortho is not None and res_raw is not None and res_noprofile is not None
    assert res_ortho.rebalance_freq == 5
    assert res_ortho.signal_col == "factor_ortho"
    d = res_ortho.to_dict()
    assert d["rebalance_freq"] == 5
    assert d["signal_col"] == "factor_ortho"
    # Neutralizing the huge size contamination changes the ablation return series materially
    assert not np.allclose(res_ortho.returns_matrix, res_raw.returns_matrix)

    with pytest.raises(ValueError, match="rebalance_freq"):
        run_2d_parameter_ablation(view, spec, rebalance_freq=0)
    with pytest.raises(ValueError, match="signal_col"):
        run_2d_parameter_ablation(view, spec, signal_col="invalid_col")


def test_gate3_suspended_holdings_retain_weight_and_block_new_selection() -> None:
    """Suspended holdings keep weight with 0.0 return and resume later; suspension still blocks new selection."""
    T, N = 5, 11
    sig = np.tile(np.arange(N, dtype=np.float64), (T, 1))
    elig = np.ones((T, N), dtype=np.bool_)

    # Asset 10 is suspended on day 0 -> must NOT be selected into top-2 or benchmark on rebalance day 0!
    elig[0, 10] = False
    sig[0, 10] = np.nan

    # Day 0 selects from 10 eligible assets {0..9}: k=2 -> top-2 {8, 9}, bottom-2 {0, 1}, benchmark 1/10 each
    rets = np.zeros((T, N), dtype=np.float64)
    # Asset 10 has a huge return on day 0, which must NOT affect day-0 long or benchmark since it was ineligible
    rets[0, 10] = 0.50

    # Day 1 (mid-hold): held asset 9 is suspended (elig=False, ret=0.0); asset 8 earns 0.0 -> asset 9 keeps 0.5 weight!
    elig[1, 9] = False
    sig[1, 9] = np.nan
    rets[1, 9] = 0.0

    # Day 2 (mid-hold): asset 9 resumes and earns +10% (all others 0%) -> proves asset 9 kept its 0.5 long weight & 1/10 bench weight!
    rets[2, 9] = 0.10

    # Day 3 (mid-hold): asset 9 is delisted (NaN) -> exits cleanly; surviving held asset 8 earns +4% (all others 0%)
    rets[3, 9] = np.nan
    rets[3, 8] = 0.04

    ex = numba_fast_quantile_excess_returns(sig, rets, 0.2, 4, elig)
    ls = numba_fast_quantile_ls_returns(sig, rets, 0.2, 4)

    # Day 0: asset 10 excluded from both long & benchmark -> both earn 0.0
    assert np.isclose(ex[0], 0.0, atol=1e-12)
    assert np.isclose(ls[0], 0.0, atol=1e-12)
    # Day 1: suspended asset 9 earns 0.0 and retains weight
    assert np.isclose(ex[1], 0.0, atol=1e-12)
    assert np.isclose(ls[1], 0.0, atol=1e-12)
    # Day 2: resumed asset 9 has 0.5 weight in long leg and 1/10 weight in benchmark!
    assert np.isclose(ex[2], 0.5 * 0.10 - 0.10 * 0.10, atol=1e-12)
    assert np.isclose(ls[2], 0.5 * 0.10, atol=1e-12)
    # Day 3: delisted asset 9 (NaN) dropped; surviving long asset 8 (100% of remaining long) earns +4%,
    # benchmark surviving 9 equal-weighted assets (each 1/9) earns 0.04 / 9
    assert np.isclose(ex[3], 0.04 - (0.04 / 9.0), atol=1e-12)
    assert np.isclose(ls[3], 0.04, atol=1e-12)
