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
    """Verify rebalance_freq > 1 holds initial quantile picks with exact weight drift between rebalances."""
    # 6 days, 10 assets; day 0 picks top-2 = assets {8, 9} and bottom-2 = {0, 1}.
    # Days 1..3 flip the signal completely, so daily rebalance would flip holdings while rebalance_freq=4 holds {8, 9}.
    T, N = 6, 10
    sig = np.zeros((T, N), dtype=np.float64)
    sig[0] = np.arange(N, dtype=np.float64)
    sig[1:4] = -np.arange(N, dtype=np.float64)  # inverted signal on non-rebalance days
    sig[4:] = np.arange(N, dtype=np.float64)

    rets = np.zeros((T, N), dtype=np.float64)
    # Assets 8 and 9 earn +10% on day 0 and +5% on day 1; asset 9 earns +15% on day 0 so weights drift!
    rets[0, 8] = 0.05
    rets[0, 9] = 0.15
    rets[1, 8] = 0.02
    rets[1, 9] = 0.08
    # Assets 0 and 1 earn -5% on day 0 and -2% on day 1
    rets[0, 0] = -0.05
    rets[0, 1] = -0.05
    rets[1, 0] = -0.02
    rets[1, 1] = -0.02

    ex_daily = numba_fast_quantile_excess_returns(sig, rets, 0.2, 1)
    ex_hold = numba_fast_quantile_excess_returns(sig, rets, 0.2, 4)

    # Day 0 identical (both pick {8, 9} equal-weighted)
    assert np.isclose(ex_daily[0], ex_hold[0], atol=1e-12)
    # Day 1: daily flips to {0, 1} (negative), whereas hold keeps drifted {8, 9} (positive)!
    w8 = 0.5 * 1.05 / (0.5 * 1.05 + 0.5 * 1.15)
    w9 = 0.5 * 1.15 / (0.5 * 1.05 + 0.5 * 1.15)
    expected_long_d1 = w8 * 0.02 + w9 * 0.08
    expected_bench_d1 = float(np.mean(rets[1]))
    assert np.isclose(ex_hold[1], expected_long_d1 - expected_bench_d1, atol=1e-12)
    assert ex_hold[1] > 0.0
    assert ex_daily[1] < 0.0

    # Long-short kernel also respects rebalance_freq and weight drift
    ls_daily = numba_fast_quantile_ls_returns(sig, rets, 0.2, 1)
    ls_hold = numba_fast_quantile_ls_returns(sig, rets, 0.2, 4)
    assert np.isclose(ls_daily[0], ls_hold[0], atol=1e-12)
    assert np.isclose(ls_hold[1], expected_long_d1 - (-0.02), atol=1e-12)
    assert ls_hold[1] > 0.0
    assert ls_daily[1] < 0.0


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
    assert res_ortho is not None and res_raw is not None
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
