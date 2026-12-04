"""Gate 3: High-compute statistical falsification (1,000x Permutation, 2D Plateau, CSCV/PBO, SPA, DSR)."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import polars as pl

from null_alpha.contracts.trial_ledger import TrialLedger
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
from null_alpha.stats.cv import CSCVCVResult, compute_cscv_pbo
from null_alpha.stats.kernels import (
    numba_block_signflip_permutation,
    numba_cs_permutation_test,
    numba_fast_quantile_excess_returns,
    numba_fast_quantile_ls_returns,
)
from null_alpha.stats.multiple_testing import (
    DSRResult,
    SPAResult,
    compute_deflated_sharpe_ratio,
    run_hansen_spa,
    stationary_bootstrap_sharpe_ci,
)
from null_alpha.stats.neutralize import (
    STYLE_COLUMNS,
    compute_pit_style_exposures,
    neutralize_factor_panel,
)

__all__ = [
    "Ablation2DResult",
    "Gate3Config",
    "run_2d_parameter_ablation",
    "run_gate3_falsify",
]


@dataclass(frozen=True)
class Gate3Config:
    """Runtime settings for Gate 3 statistical falsification."""

    n_permutations: int = 1000
    block_size: int = 5
    n_bootstrap: int = 500
    cscv_subsets: int = 10
    seed: int = 42
    top_frac: float = 0.20


@dataclass(frozen=True)
class Ablation2DResult:
    """2D (or 1D) parameter grid evaluation for plateau vs needle-cliff detection."""

    param_names: tuple[str, ...]
    axis_values: tuple[tuple[Any, ...], ...]
    sharpe_grid: list[list[float]]
    center_coords: tuple[int, int]
    center_sharpe: float
    neighbor_median_sharpe: float
    plateau_survival_rate: float
    cliff_ratio: float
    returns_matrix: np.ndarray  # shape (T, K)
    rebalance_freq: int = 1
    signal_col: str = "factor_ortho"

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_names": list(self.param_names),
            "axis_values": [list(ax) for ax in self.axis_values],
            "sharpe_grid": self.sharpe_grid,
            "center_coords": list(self.center_coords),
            "center_sharpe": self.center_sharpe,
            "neighbor_median_sharpe": self.neighbor_median_sharpe,
            "plateau_survival_rate": self.plateau_survival_rate,
            "cliff_ratio": self.cliff_ratio,
            "n_grid_points": int(self.returns_matrix.shape[1]),
            "rebalance_freq": int(self.rebalance_freq),
            "signal_col": self.signal_col,
        }


def _build_aligned_signal_and_fwd_ret(
    panel: pl.DataFrame,
    factor_df: pl.DataFrame,
    signal_col: str,
    *,
    tradable_keys: pl.DataFrame | None = None,
) -> tuple[list[dt.date], list[str], np.ndarray, np.ndarray]:
    """Build dense (T, N) signal and next-day adjusted forward return matrices."""
    dates = panel["trade_date"].unique().sort().to_list()
    assets = panel["asset_id"].unique().sort().to_list()
    d_map = {d: i for i, d in enumerate(dates)}
    a_map = {a: i for i, a in enumerate(assets)}
    T, N = len(dates), len(assets)

    fwd = (
        panel.sort(["asset_id", "trade_date"])
        .with_columns(
            (pl.col("adj_close").shift(-1).over("asset_id") / pl.col("adj_close") - 1.0).alias(
                "fwd_ret_1"
            )
        )
        .select(["trade_date", "asset_id", "fwd_ret_1"])
    )
    if tradable_keys is not None:
        fwd = fwd.join(tradable_keys, on=["trade_date", "asset_id"], how="inner")

    ret_mat = np.full((T, N), np.nan, dtype=np.float64)
    if fwd.height > 0:
        ft = np.array([d_map[d] for d in fwd["trade_date"].to_list()], dtype=np.int64)
        fa = np.array([a_map[a] for a in fwd["asset_id"].to_list()], dtype=np.int64)
        ret_mat[ft, fa] = fwd["fwd_ret_1"].to_numpy().astype(np.float64, copy=False)

    sig_mat = np.full((T, N), np.nan, dtype=np.float64)
    valid_d = set(dates)
    valid_a = set(assets)
    sub = factor_df.filter(
        pl.col("trade_date").is_in(list(valid_d)) & pl.col("asset_id").is_in(list(valid_a))
    )
    if tradable_keys is not None:
        sub = sub.join(tradable_keys, on=["trade_date", "asset_id"], how="inner")
    if sub.height > 0:
        st = np.array([d_map[d] for d in sub["trade_date"].to_list()], dtype=np.int64)
        sa = np.array([a_map[a] for a in sub["asset_id"].to_list()], dtype=np.int64)
        sig_mat[st, sa] = sub[signal_col].to_numpy().astype(np.float64, copy=False)

    return dates, assets, sig_mat, ret_mat


def _ann_sharpe(rets: np.ndarray, *, ann_days: float = 252.0) -> float:
    arr = rets[np.isfinite(rets)]
    if arr.size < 5:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float((np.mean(arr) / sd) * math.sqrt(ann_days))


def run_2d_parameter_ablation(
    view: PITPanelView,
    factor: FactorSpec,
    *,
    top_frac: float = 0.20,
    rebalance_freq: int = 1,
    signal_col: str = "factor_ortho",
    market_profile: MarketProfile | None = None,
) -> Ablation2DResult | None:
    """Evaluate 1D or 2D parameter grid via Numba kernel to detect plateau vs needle-cliff overfitting."""
    if rebalance_freq < 1:
        raise ValueError(f"rebalance_freq must be >= 1, got {rebalance_freq}")
    if signal_col not in ("factor_raw", "factor_neutral", "factor_ortho"):
        raise ValueError(
            f"Unsupported signal_col {signal_col!r}; expected 'factor_raw', 'factor_neutral', or 'factor_ortho'"
        )
    if not factor.param_grid:
        return None
    items = list(factor.param_grid.items())[:2]
    if not items:
        return None

    if len(items) == 1:
        p1_name, p1_vals = items[0]
        p2_name, p2_vals = "_fixed", [0]
        is_1d = True
    else:
        (p1_name, p1_vals), (p2_name, p2_vals) = items
        is_1d = False

    panel = view.panel(with_adjusted_prices=True)
    if market_profile is not None:
        panel = panel.filter(market_profile.filter_universe_expr())
        tradable_keys = panel.filter(market_profile.filter_tradable_pit_expr()).select(
            ["trade_date", "asset_id"]
        )
        style_cols = market_profile.style_columns
        ind_col = market_profile.industry_col
        ann_days = market_profile.annualization_days
        use_lo_excess = market_profile.execution_rule.primary_perspective == "long_only_excess"
    else:
        tradable_keys = panel.filter(~pl.col("is_suspended")).select(["trade_date", "asset_id"])
        style_cols = STYLE_COLUMNS
        ind_col = "industry_l1"
        ann_days = 252.0
        use_lo_excess = False

    # Pre-compute PIT style exposures once outside the grid loop so factor_raw, factor_neutral,
    # and factor_ortho all match Gate 1 / Gate 2 winsorization, z-scoring, and style-row joins.
    style_df = compute_pit_style_exposures(panel).join(
        tradable_keys, on=["trade_date", "asset_id"], how="inner"
    )

    dates = panel["trade_date"].unique().sort().to_list()
    assets = panel["asset_id"].unique().sort().to_list()
    d_map = {d: i for i, d in enumerate(dates)}
    a_map = {a: i for i, a in enumerate(assets)}
    valid_d = set(dates)
    valid_a = set(assets)
    T, N = len(dates), len(assets)

    date_idx_df = pl.DataFrame(
        {"trade_date": dates, "_d_idx": list(range(T))},
        schema={"trade_date": pl.Date, "_d_idx": pl.Int64},
    )
    # Separate held-position valuation from rebalance selection eligibility:
    # alive holdings earn 0.0 during suspended sessions and exit (NaN) only when no longer alive.
    fwd = (
        panel.join(date_idx_df, on="trade_date", how="inner")
        .sort(["asset_id", "trade_date"])
        .with_columns(
            pl.col("_d_idx").shift(-1).over("asset_id").alias("_next_d_idx"),
            pl.col("adj_close").shift(-1).over("asset_id").alias("_next_adj_close"),
            pl.col("is_suspended").shift(-1).over("asset_id").fill_null(False).alias("_next_susp"),
        )
        .with_columns(
            pl.when(pl.col("_next_d_idx") == (pl.col("_d_idx") + 1))
            .then(
                pl.when(pl.col("_next_susp"))
                .then(0.0)
                .when(
                    pl.col("adj_close").is_finite()
                    & (pl.col("adj_close") > 0.0)
                    & pl.col("_next_adj_close").is_finite()
                )
                .then(pl.col("_next_adj_close") / pl.col("adj_close") - 1.0)
                .otherwise(None)
            )
            .otherwise(None)
            .alias("fwd_ret_1")
        )
        .select(["trade_date", "asset_id", "fwd_ret_1"])
    )
    ret_mat = np.full((T, N), np.nan, dtype=np.float64)
    if fwd.height > 0:
        ft = np.array([d_map[d] for d in fwd["trade_date"].to_list()], dtype=np.int64)
        fa = np.array([a_map[a] for a in fwd["asset_id"].to_list()], dtype=np.int64)
        ret_mat[ft, fa] = fwd["fwd_ret_1"].to_numpy().astype(np.float64, copy=False)

    elig_mat = np.zeros((T, N), dtype=np.bool_)
    if tradable_keys.height > 0:
        et = np.array([d_map[d] for d in tradable_keys["trade_date"].to_list()], dtype=np.int64)
        ea = np.array([a_map[a] for a in tradable_keys["asset_id"].to_list()], dtype=np.int64)
        elig_mat[et, ea] = True

    n1, n2 = len(p1_vals), len(p2_vals)
    sharpe_grid = [[0.0 for _ in range(n2)] for _ in range(n1)]
    ret_cols: list[np.ndarray] = []

    for i, v1 in enumerate(p1_vals):
        for j, v2 in enumerate(p2_vals):
            override = {p1_name: v1} if is_1d else {p1_name: v1, p2_name: v2}
            fac_df = evaluate_factor_panel(factor, view, params_override=override).join(
                tradable_keys, on=["trade_date", "asset_id"], how="inner"
            )
            sig_df = neutralize_factor_panel(
                fac_df, style_df, style_columns=style_cols, industry_col=ind_col
            )

            sig_mat = np.full((T, N), np.nan, dtype=np.float64)
            sub = sig_df.filter(
                pl.col("trade_date").is_in(list(valid_d)) & pl.col("asset_id").is_in(list(valid_a))
            )
            if sub.height > 0:
                st = np.array([d_map[d] for d in sub["trade_date"].to_list()], dtype=np.int64)
                sa = np.array([a_map[a] for a in sub["asset_id"].to_list()], dtype=np.int64)
                sig_mat[st, sa] = sub[signal_col].to_numpy().astype(np.float64, copy=False)

            port_r = (
                numba_fast_quantile_excess_returns(
                    sig_mat, ret_mat, top_frac, rebalance_freq, elig_mat
                )
                if use_lo_excess
                else numba_fast_quantile_ls_returns(sig_mat, ret_mat, top_frac, rebalance_freq)
            )
            sr = _ann_sharpe(port_r[:-1], ann_days=ann_days)
            sharpe_grid[i][j] = round(sr, 6)
            ret_cols.append(port_r[:-1])

    c1 = (
        p1_vals.index(factor.params[p1_name])
        if p1_name in factor.params and factor.params[p1_name] in p1_vals
        else None
    )
    c2 = (
        0
        if is_1d
        else (
            p2_vals.index(factor.params[p2_name])
            if p2_name in factor.params and factor.params[p2_name] in p2_vals
            else None
        )
    )
    if c1 is None or c2 is None:
        flat_best = int(np.argmax(np.asarray(sharpe_grid)))
        c1, c2 = divmod(flat_best, n2)

    center_sr = float(sharpe_grid[c1][c2])
    neighbors: list[float] = []
    for di, dj in product((-1, 0, 1), (-1, 0, 1)):
        if di == 0 and dj == 0:
            continue
        ni, nj = c1 + di, c2 + dj
        if 0 <= ni < n1 and 0 <= nj < n2:
            neighbors.append(float(sharpe_grid[ni][nj]))

    if neighbors and abs(center_sr) > 1e-6:
        sign = 1.0 if center_sr > 0 else -1.0
        survived = sum(1 for v in neighbors if (sign * v) >= 0.40 * abs(center_sr))
        survival_rate = float(survived / len(neighbors))
        neighbor_med = float(np.median(neighbors))
        cliff_ratio = float((sign * neighbor_med) / abs(center_sr))
    else:
        survival_rate = 1.0 if not neighbors else 0.0
        neighbor_med = center_sr
        cliff_ratio = 1.0 if not neighbors else 0.0

    ret_matrix = np.column_stack(ret_cols) if ret_cols else np.empty((max(0, T - 1), 0))
    return Ablation2DResult(
        param_names=(p1_name,) if is_1d else (p1_name, p2_name),
        axis_values=(tuple(p1_vals),) if is_1d else (tuple(p1_vals), tuple(p2_vals)),
        sharpe_grid=sharpe_grid,
        center_coords=(int(c1), int(c2)),
        center_sharpe=center_sr,
        neighbor_median_sharpe=neighbor_med,
        plateau_survival_rate=survival_rate,
        cliff_ratio=cliff_ratio,
        returns_matrix=ret_matrix,
        rebalance_freq=int(rebalance_freq),
        signal_col=signal_col,
    )


def run_gate3_falsify(
    snapshot: PITSnapshot,
    factor: FactorSpec,
    normalized_panel: pl.DataFrame,
    primary_net_returns: np.ndarray,
    *,
    as_of_end: dt.date | None = None,
    signal_col: str = "factor_ortho",
    rebalance_freq: int = 1,
    trial_ledger: TrialLedger | None = None,
    market_profile: MarketProfile | None = None,
    config: Gate3Config | None = None,
    thresholds: GateThresholds | None = None,
) -> GateResult:
    """Execute Gate 3 statistical falsification on primary perspective returns (LO Excess for mainboard)."""
    cfg = config or Gate3Config()
    thresholds = thresholds or GateThresholds.for_profile("screening")
    end_date = as_of_end if as_of_end is not None else snapshot.is_end_date
    ann_days = market_profile.annualization_days if market_profile is not None else 252.0
    perspective = (
        market_profile.execution_rule.primary_perspective
        if market_profile is not None
        else "long_only_excess"
    )

    view = PITPanelView(snapshot, as_of_date=end_date)
    panel = view.panel(with_adjusted_prices=True)
    tradable_keys: pl.DataFrame | None = None
    if market_profile is not None:
        panel = panel.filter(market_profile.filter_universe_expr())
    else:
        tradable_keys = panel.filter(~pl.col("is_suspended")).select(["trade_date", "asset_id"])

    # 1. 1,000x Cross-sectional signal-return permutation + block sign-flip return permutation
    _, _, sig_mat, ret_mat = _build_aligned_signal_and_fwd_ret(
        panel, normalized_panel, signal_col, tradable_keys=tradable_keys
    )
    obs_cs_ic, cs_perm_pval, cs_perm_dist = numba_cs_permutation_test(
        sig_mat[:-1], ret_mat[:-1], cfg.n_permutations, cfg.seed
    )

    net_r = np.asarray(primary_net_returns[1:], dtype=np.float64)
    net_r = net_r[np.isfinite(net_r)]
    obs_ts_sr, ts_perm_pval, _ = numba_block_signflip_permutation(
        net_r, cfg.block_size, cfg.n_permutations, cfg.seed + 1
    )

    # 2. 2D Parameter Plateau / Cliff Ablation aligned with execution rebalance_freq and signal_col
    ablation = run_2d_parameter_ablation(
        view,
        factor,
        top_frac=cfg.top_frac,
        rebalance_freq=rebalance_freq,
        signal_col=signal_col,
        market_profile=market_profile,
    )

    # 3. Multi-trial matrix from TrialLedger + ablation grid + current factor
    from null_alpha.contracts.canonical import canonical_json

    prior_cols: list[np.ndarray] = []
    sharpe_by_config: dict[tuple[str, str], float] = {}
    distinct_configs: set[tuple[str, str]] = {(factor.name, canonical_json(factor.params))}
    if trial_ledger is not None:
        entries = trial_ledger.snapshot_trials(snapshot.manifest_sha256)
        for e in entries:
            cfg_key = (e.factor_name, canonical_json(e.factor_params))
            distinct_configs.add(cfg_key)
            if len(e.is_returns) == net_r.size:
                prior_cols.append(np.asarray(e.is_returns, dtype=np.float64))
            if math.isfinite(e.is_sharpe):
                sharpe_by_config[cfg_key] = e.is_sharpe / math.sqrt(ann_days)

    grid_cols: list[np.ndarray] = []
    grid_keys: list[tuple[str, str]] = []
    if ablation is not None and ablation.returns_matrix.shape[1] >= 2:
        axes = ablation.axis_values
        pnames = ablation.param_names
        if len(pnames) == 1:
            for v1 in axes[0]:
                cfg_p = dict(factor.params)
                cfg_p[pnames[0]] = v1
                gk = (factor.name, canonical_json(cfg_p))
                distinct_configs.add(gk)
                grid_keys.append(gk)
        elif len(pnames) == 2:
            for v1 in axes[0]:
                for v2 in axes[1]:
                    cfg_p = dict(factor.params)
                    cfg_p[pnames[0]] = v1
                    cfg_p[pnames[1]] = v2
                    gk = (factor.name, canonical_json(cfg_p))
                    distinct_configs.add(gk)
                    grid_keys.append(gk)

        T_grid = ablation.returns_matrix.shape[0]
        for k in range(ablation.returns_matrix.shape[1]):
            col = ablation.returns_matrix[:, k]
            if T_grid == net_r.size:
                grid_cols.append(col)
            elif T_grid > net_r.size and net_r.size > 0:
                grid_cols.append(col[-net_r.size :])

    # Keep BOTH prior ledger trials AND grid variants in the SPA family alongside current factor at col 0
    spa_cols = (
        [net_r]
        + [c for c in prior_cols if c.size == net_r.size]
        + [c for c in grid_cols if c.size == net_r.size]
    )
    spa_matrix = np.column_stack(spa_cols) if net_r.size >= 10 else np.empty((0, 0))

    spa_res: SPAResult = run_hansen_spa(
        spa_matrix,
        target_col=0,
        block_size=cfg.block_size,
        n_bootstrap=cfg.n_bootstrap,
        seed=cfg.seed + 2,
    )
    bs_ci = stationary_bootstrap_sharpe_ci(
        net_r,
        block_size=cfg.block_size,
        n_bootstrap=cfg.n_bootstrap,
        ann_factor=ann_days,
        seed=cfg.seed + 3,
    )

    # Count union of distinct searched configurations across ledger, ablation grid, and current trial
    m_trials = max(1, len(distinct_configs))
    if ablation is not None and ablation.returns_matrix.shape[1] >= 2:
        for k in range(ablation.returns_matrix.shape[1]):
            col = ablation.returns_matrix[:, k]
            sd = float(np.std(col, ddof=1)) if col.size > 2 else 0.0
            if sd > 1e-12 and k < len(grid_keys):
                sharpe_by_config.setdefault(grid_keys[k], float(np.mean(col) / sd))

    dedup_sharpes = list(sharpe_by_config.values())
    dsr_res: DSRResult = compute_deflated_sharpe_ratio(
        net_r,
        n_trials=m_trials,
        trial_sharpes_period=(np.asarray(dedup_sharpes) if len(dedup_sharpes) >= 2 else None),
        ann_factor=ann_days,
    )

    # 4. CSCV / PBO
    cscv_res: CSCVCVResult | None = None
    if ablation is not None and ablation.returns_matrix.shape[1] >= 2:
        cscv_res = compute_cscv_pbo(ablation.returns_matrix, n_subsets=cfg.cscv_subsets)
    elif spa_matrix.ndim == 2 and spa_matrix.shape[1] >= 2:
        cscv_res = compute_cscv_pbo(spa_matrix, n_subsets=cfg.cscv_subsets)

    # 5. Evaluate Gate 3 checks
    checks: list[GateCheck] = []
    rejections: list[str] = []

    perm_status: GateStatus = "PASS" if cs_perm_pval <= thresholds.g3_perm_pvalue_reject else "REJECT"
    checks.append(
        GateCheck(
            name="permutation_test_1000x",
            status=perm_status,
            value=cs_perm_pval,
            threshold=f"<= {thresholds.g3_perm_pvalue_reject:.2f}",
            reason=f"Cross-sectional {cfg.n_permutations}x permutation p-value (ts_block_p={ts_perm_pval:.4f})",
        )
    )
    if perm_status == "REJECT":
        rejections.append(f"PERMUTATION_FAILED: cs_p={cs_perm_pval:.4f} > {thresholds.g3_perm_pvalue_reject:.2f}")

    if ablation is not None:
        surv = ablation.plateau_survival_rate
        if surv >= thresholds.g3_plateau_survival_pass:
            plat_status: GateStatus = "PASS"
        elif surv >= thresholds.g3_plateau_survival_reject:
            plat_status = "WARN"
        else:
            plat_status = "REJECT"
            rejections.append(
                f"PARAMETER_CLIFF_OVERFIT: plateau_survival={surv:.2f} < {thresholds.g3_plateau_survival_reject:.2f}"
            )
        checks.append(
            GateCheck(
                name="parameter_plateau_ablation",
                status=plat_status,
                value=surv,
                threshold=f">= {thresholds.g3_plateau_survival_pass:.2f} (reject < {thresholds.g3_plateau_survival_reject:.2f})",
                reason=f"2D parameter neighbor survival rate (cliff_ratio={ablation.cliff_ratio:.2f})",
            )
        )

    if cscv_res is not None:
        if cscv_res.n_combinations == 0:
            # Fail-closed: insufficient history for CSCV cannot produce PASS
            pbo_status = "WARN" if thresholds.profile == "screening" else "REJECT"
            pbo_reason = (
                f"Insufficient observations for {cscv_res.n_subsets}-subset CSCV "
                f"(0 combinations across {cscv_res.n_strategies} variants)"
            )
            if pbo_status == "REJECT":
                rejections.append(f"CSCV_INSUFFICIENT_DATA: {pbo_reason}")
        elif cscv_res.pbo <= thresholds.g3_pbo_warn:
            pbo_status = "PASS"
            pbo_reason = (
                f"CSCV PBO={cscv_res.pbo:.3f}, P(OOS loss)={cscv_res.prob_oos_loss:.3f} "
                f"over {cscv_res.n_strategies} variants"
            )
        elif cscv_res.pbo <= thresholds.g3_pbo_reject:
            pbo_status = "WARN"
            pbo_reason = (
                f"Moderate CSCV PBO={cscv_res.pbo:.3f}, P(OOS loss)={cscv_res.prob_oos_loss:.3f} "
                f"over {cscv_res.n_strategies} variants"
            )
        elif cscv_res.prob_oos_loss <= 0.15 and thresholds.profile == "screening":
            pbo_status = "WARN"
            pbo_reason = (
                f"Flat plateau rank swap: PBO={cscv_res.pbo:.3f} but P(OOS loss)="
                f"{cscv_res.prob_oos_loss:.3f} <= 0.15 across {cscv_res.n_strategies} variants"
            )
        else:
            pbo_status = "REJECT"
            pbo_reason = (
                f"CSCV overfitting: PBO={cscv_res.pbo:.3f}, P(OOS loss)={cscv_res.prob_oos_loss:.3f} "
                f"over {cscv_res.n_strategies} variants"
            )
            rejections.append(
                f"HIGH_PBO_OVERFIT: PBO={cscv_res.pbo:.3f} > {thresholds.g3_pbo_reject:.2f} "
                f"(prob_oos_loss={cscv_res.prob_oos_loss:.3f})"
            )
        checks.append(
            GateCheck(
                name="cscv_pbo",
                status=pbo_status,
                value=cscv_res.pbo,
                threshold=f"<= {thresholds.g3_pbo_warn:.2f} (reject > {thresholds.g3_pbo_reject:.2f} with OOS loss)",
                reason=pbo_reason,
            )
        )

    # Gate 3 SPA decision uses target-model family-adjusted p-value (prevents strong prior trial rescuing weak current factor)
    target_spa_p = spa_res.pvalue_target_model
    if target_spa_p <= thresholds.g3_spa_pvalue_pass:
        spa_status: GateStatus = "PASS"
    elif target_spa_p <= thresholds.g3_spa_pvalue_reject:
        spa_status = "WARN"
    else:
        spa_status = "REJECT"
        rejections.append(
            f"SPA_NOT_SIGNIFICANT: p_target={target_spa_p:.4f} > {thresholds.g3_spa_pvalue_reject:.2f} "
            f"(family_consistent={spa_res.pvalue_consistent:.4f})"
        )
    checks.append(
        GateCheck(
            name="hansen_spa",
            status=spa_status,
            value=target_spa_p,
            threshold=f"<= {thresholds.g3_spa_pvalue_pass:.2f} (reject > {thresholds.g3_spa_pvalue_reject:.2f})",
            reason=(
                f"Target-model family-adjusted SPA p={target_spa_p:.4f} on {perspective} across "
                f"{spa_res.n_models} models (global SPA={spa_res.pvalue_consistent:.4f}, WRC={spa_res.pvalue_upper_wrc:.4f})"
            ),
        )
    )

    if dsr_res.dsr >= thresholds.g3_dsr_pass:
        dsr_status: GateStatus = "PASS"
    elif dsr_res.dsr >= thresholds.g3_dsr_reject:
        dsr_status = "WARN"
    else:
        dsr_status = "REJECT"
        rejections.append(f"LOW_DEFLATED_SHARPE: DSR={dsr_res.dsr:.3f} < {thresholds.g3_dsr_reject:.2f} (M={m_trials})")
    checks.append(
        GateCheck(
            name="deflated_sharpe_ratio",
            status=dsr_status,
            value=dsr_res.dsr,
            threshold=f">= {thresholds.g3_dsr_pass:.2f} (reject < {thresholds.g3_dsr_reject:.2f})",
            reason=f"Bailey-LdP DSR on {perspective} adjusted for M={m_trials} trials",
        )
    )

    overall = aggregate_status([c.status for c in checks])
    metrics: dict[str, Any] = {
        "as_of_end": end_date.isoformat(),
        "market_profile_id": market_profile.profile_id if market_profile is not None else "unconstrained",
        "primary_perspective": perspective,
        "effective_trials_m": m_trials,
        "permutation": {
            "n_permutations": cfg.n_permutations,
            "cs_observed_ic": float(obs_cs_ic),
            "cs_pvalue": float(cs_perm_pval),
            "cs_null_std": float(np.std(cs_perm_dist)),
            "ts_block_observed_sharpe": float(obs_ts_sr),
            "ts_block_pvalue": float(ts_perm_pval),
        },
        "ablation_2d": ablation.to_dict() if ablation is not None else None,
        "cscv_pbo": cscv_res.to_dict() if cscv_res is not None else None,
        "spa": spa_res.to_dict(),
        "stationary_bootstrap_ci": bs_ci,
        "dsr": dsr_res.to_dict(),
    }

    return GateResult(
        gate_id="gate3_falsify",
        status=overall,
        checks=tuple(checks),
        metrics=metrics,
        rejection_reasons=tuple(rejections),
    )
