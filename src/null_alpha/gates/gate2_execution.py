"""Gate 2: MarketProfile-driven T+1 Open/VWAP execution, price-limit carryover, ExTopN & ADV impact."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import polars as pl
from scipy import stats as scipy_stats

from null_alpha.contracts.verdict import (
    GateCheck,
    GateResult,
    GateStatus,
    GateThresholds,
    aggregate_status,
)
from null_alpha.pit.snapshot import PITSnapshot
from null_alpha.pit.view import PITPanelView
from null_alpha.profiles.base import MarketProfile, PrimaryPerspective

__all__ = [
    "ConcentrationSummary",
    "ExecutionConfig",
    "Gate2Artifacts",
    "LegSimulationResult",
    "compute_extopn_concentration",
    "run_gate2_execution",
]

ExecPriceMode = Literal["open", "vwap"]


@dataclass(frozen=True)
class ExecutionConfig:
    """Cross-sectional execution and transaction cost parameters (populated from MarketProfile)."""

    signal_col: Literal["factor_ortho", "factor_raw", "factor_neutral"] = "factor_ortho"
    n_quantiles: int = 5
    exec_price: ExecPriceMode = "open"
    rebalance_freq: int = 1
    enforce_limits: bool = True
    commission_bps: float = 3.0  # bilateral commission per side
    stamp_duty_bps: float = 5.0  # sell-side tax (0.05% for China A-shares)
    impact_coeff: float = 0.15  # eta in eta * sigma_20d * sqrt(trade_notional / ADV_20d)
    portfolio_notional: float = 10_000_000.0
    annualization_days: float = 252.0
    primary_perspective: PrimaryPerspective = "long_only_excess"
    extopn_dates: int = 5
    extopn_assets: int = 5

    @classmethod
    def from_profile(
        cls,
        profile: MarketProfile,
        *,
        signal_col: Literal["factor_ortho", "factor_raw", "factor_neutral"] = "factor_ortho",
        n_quantiles: int = 5,
        exec_price: ExecPriceMode = "open",
        rebalance_freq: int = 1,
    ) -> ExecutionConfig:
        """Build ExecutionConfig directly from a pluggable MarketProfile."""
        return cls(
            signal_col=signal_col,
            n_quantiles=n_quantiles,
            exec_price=exec_price,
            rebalance_freq=rebalance_freq,
            enforce_limits=profile.execution_rule.enforce_price_limits,
            commission_bps=profile.cost_model.commission_bps,
            stamp_duty_bps=profile.cost_model.sell_tax_bps,
            impact_coeff=profile.cost_model.impact_coeff,
            portfolio_notional=profile.cost_model.portfolio_notional,
            annualization_days=profile.annualization_days,
            primary_perspective=profile.execution_rule.primary_perspective,
        )

    @classmethod
    def frictionless(
        cls,
        *,
        signal_col: Literal["factor_ortho", "factor_raw", "factor_neutral"] = "factor_raw",
        n_quantiles: int = 5,
        primary_perspective: PrimaryPerspective = "long_only_excess",
    ) -> ExecutionConfig:
        """Zero-cost, unconstrained configuration for accounting conservation & alphalens checks."""
        return cls(
            signal_col=signal_col,
            n_quantiles=n_quantiles,
            exec_price="open",
            rebalance_freq=1,
            enforce_limits=False,
            commission_bps=0.0,
            stamp_duty_bps=0.0,
            impact_coeff=0.0,
            primary_perspective=primary_perspective,
        )


@dataclass(frozen=True)
class ConcentrationSummary:
    """ExTopN concentration check transplanted & extended from mu-5x governance."""

    total_pnl: float
    top_n: int
    top_n_share: float | None
    pnl_excluding_top_n: float
    top_contributors: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_pnl": self.total_pnl,
            "top_n": self.top_n,
            "top_n_share": self.top_n_share,
            "pnl_excluding_top_n": self.pnl_excluding_top_n,
            "top_contributors": list(self.top_contributors),
        }


@dataclass(frozen=True)
class LegSimulationResult:
    """Daily gross/net returns, NAV, turnover, blocked trades, weight trail, and accounting diagnostics."""

    dates: tuple[dt.date, ...]
    assets: tuple[str, ...]
    gross_returns: np.ndarray
    exec_to_exec_gross_returns: np.ndarray
    net_returns: np.ndarray
    explicit_costs: np.ndarray
    impact_costs: np.ndarray
    one_way_turnover: np.ndarray
    gross_nav: np.ndarray
    net_nav: np.ndarray
    eod_weights: np.ndarray  # shape (T, N)
    max_weight_sum_err: float
    blocked_buys: int
    blocked_sells: int
    asset_pnl: dict[str, float]
    asset_gross_pnl: dict[str, float]
    asset_cost: dict[str, float]


@dataclass(frozen=True)
class Gate2Artifacts:
    """Gate 2 structured verdict plus daily primary (LO Excess) and auxiliary (LS) series."""

    result: GateResult
    dates: tuple[dt.date, ...]
    assets: tuple[str, ...]
    primary_perspective: PrimaryPerspective
    primary_gross_returns: np.ndarray
    primary_net_returns: np.ndarray
    ls_gross_returns: np.ndarray
    ls_net_returns: np.ndarray
    lo_excess_gross_returns: np.ndarray
    lo_excess_net_returns: np.ndarray
    benchmark_returns: np.ndarray
    quantile_gross_returns: dict[int, np.ndarray]
    quantile_counts: dict[int, np.ndarray]
    long_eod_weights: np.ndarray
    max_accounting_err: float


def compute_extopn_concentration(
    items: list[tuple[str, float]],
    *,
    top_n: int = 5,
) -> ConcentrationSummary:
    """Measure dependence of aggregate PnL/return on the Top-N positive contributors."""
    if top_n < 0:
        raise ValueError("top_n must be non-negative")
    total_pnl = math.fsum(v for _, v in items)
    indexed_winners = [(idx, key, val) for idx, (key, val) in enumerate(items) if val > 0.0]
    ranked = sorted(indexed_winners, key=lambda x: (-x[2], x[0]))
    top_slice = ranked[:top_n]
    top_sum = math.fsum(val for _, _, val in top_slice)
    share = (top_sum / total_pnl) if total_pnl > 1e-15 else None
    return ConcentrationSummary(
        total_pnl=total_pnl,
        top_n=top_n,
        top_n_share=share,
        pnl_excluding_top_n=math.fsum((total_pnl, -top_sum)),
        top_contributors=tuple({"key": key, "contribution": val} for _, key, val in top_slice),
    )


def _perf_stats(returns: np.ndarray, *, ann_factor: float = 252.0) -> dict[str, float]:
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return {
            "n_days": int(n),
            "cum_return": 0.0,
            "ann_return": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
        }
    nav = np.cumprod(1.0 + arr)
    cum_ret = float(nav[-1] - 1.0)
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    ann_ret = float(mean_r * ann_factor)
    ann_vol = float(std_r * math.sqrt(ann_factor))
    sharpe = float((mean_r / std_r) * math.sqrt(ann_factor)) if std_r > 1e-15 else 0.0
    peaks = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    dd = nav / np.maximum(peaks, 1e-15) - 1.0
    max_dd = float(np.min(dd))
    return {
        "n_days": int(n),
        "cum_return": cum_ret,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }


def _build_market_cube(
    panel: pl.DataFrame,
    exec_price: ExecPriceMode,
    tradable_expr: pl.Expr | None = None,
) -> tuple[list[dt.date], list[str], dict[str, np.ndarray]]:
    """Convert PIT panel into dense (T, N) numpy arrays preserving unadjusted & adjusted prices separately."""
    dates = panel["trade_date"].unique().sort().to_list()
    assets = panel["asset_id"].unique().sort().to_list()
    d_map = {d: i for i, d in enumerate(dates)}
    a_map = {a: i for i, a in enumerate(assets)}
    T, N = len(dates), len(assets)

    trad_col = (
        tradable_expr.alias("_pit_tradable")
        if tradable_expr is not None
        else (~pl.col("is_suspended")).alias("_pit_tradable")
    )
    enriched = panel.sort(["asset_id", "trade_date"]).with_columns(
        pl.col("daily_ret")
        .rolling_std(window_size=20, min_samples=5)
        .shift(1)
        .over("asset_id")
        .fill_null(0.02)
        .alias("sigma_20d_lag1"),
        pl.col("adv_20d")
        .shift(1)
        .over("asset_id")
        .fill_null(pl.col("adv_20d"))
        .alias("adv_20d_lag1"),
        pl.when(pl.col("limit_up_price").is_not_null())
        .then(pl.col("limit_up_price"))
        .when(
            pl.col("prev_close").is_not_null()
            & (pl.col("prev_close") > 0.0)
            & pl.col("limit_pct").is_not_null()
            & (pl.col("limit_pct") > 0.0)
        )
        .then((pl.col("prev_close") * (1.0 + pl.col("limit_pct"))).round(2))
        .otherwise(None)
        .alias("_eff_limit_up"),
        pl.when(pl.col("limit_down_price").is_not_null())
        .then(pl.col("limit_down_price"))
        .when(
            pl.col("prev_close").is_not_null()
            & (pl.col("prev_close") > 0.0)
            & pl.col("limit_pct").is_not_null()
            & (pl.col("limit_pct") > 0.0)
        )
        .then((pl.col("prev_close") * (1.0 - pl.col("limit_pct"))).round(2))
        .otherwise(None)
        .alias("_eff_limit_down"),
        trad_col,
    )

    alive = np.zeros((T, N), dtype=bool)
    is_susp = np.zeros((T, N), dtype=bool)
    pit_tradable = np.zeros((T, N), dtype=bool)
    raw_exec = np.full((T, N), np.nan, dtype=np.float64)
    adj_exec = np.full((T, N), np.nan, dtype=np.float64)
    adj_close = np.full((T, N), np.nan, dtype=np.float64)
    lim_up = np.full((T, N), np.nan, dtype=np.float64)
    lim_dn = np.full((T, N), np.nan, dtype=np.float64)
    adv20 = np.full((T, N), np.nan, dtype=np.float64)
    sigma20 = np.full((T, N), 0.02, dtype=np.float64)

    t_idx = np.array([d_map[d] for d in enriched["trade_date"].to_list()], dtype=np.int64)
    a_idx = np.array([a_map[a] for a in enriched["asset_id"].to_list()], dtype=np.int64)

    open_v = enriched["open"].to_numpy().astype(np.float64, copy=False)
    vwap_v = enriched["vwap"].to_numpy().astype(np.float64, copy=False)
    adj_f_v = enriched["adj_factor"].to_numpy().astype(np.float64, copy=False)
    raw_px = np.where(np.isfinite(vwap_v) & (vwap_v > 0), vwap_v, open_v) if exec_price == "vwap" else open_v

    alive[t_idx, a_idx] = True
    is_susp[t_idx, a_idx] = enriched["is_suspended"].to_numpy().astype(bool, copy=False)
    pit_tradable[t_idx, a_idx] = enriched["_pit_tradable"].to_numpy().astype(bool, copy=False)
    raw_exec[t_idx, a_idx] = raw_px
    adj_exec[t_idx, a_idx] = raw_px * adj_f_v
    adj_close[t_idx, a_idx] = enriched["adj_close"].to_numpy().astype(np.float64, copy=False)
    lim_up[t_idx, a_idx] = enriched["_eff_limit_up"].to_numpy().astype(np.float64, copy=False)
    lim_dn[t_idx, a_idx] = enriched["_eff_limit_down"].to_numpy().astype(np.float64, copy=False)
    adv20_raw = enriched["adv_20d_lag1"].to_numpy().astype(np.float64, copy=False)
    adv20[t_idx, a_idx] = np.where(np.isfinite(adv20_raw) & (adv20_raw > 0.0), adv20_raw, np.nan)
    sigma20[t_idx, a_idx] = np.clip(
        np.nan_to_num(enriched["sigma_20d_lag1"].to_numpy().astype(np.float64, copy=False), nan=0.02),
        0.002,
        0.20,
    )

    cube = {
        "alive": alive,
        "is_susp": is_susp,
        "pit_tradable": pit_tradable,
        "raw_exec": raw_exec,
        "adj_exec": adj_exec,
        "adj_close": adj_close,
        "lim_up": lim_up,
        "lim_dn": lim_dn,
        "adv20": adv20,
        "sigma20": sigma20,
    }
    return dates, assets, cube


def _simulate_weight_schedule(
    dates: list[dt.date],
    assets: list[str],
    cube: dict[str, np.ndarray],
    target_weights: np.ndarray,  # shape (T, N): target decided at t-1 close, executed at day t
    cfg: ExecutionConfig,
    *,
    market_profile: MarketProfile | None = None,
) -> LegSimulationResult:
    """Exact weight-conserving daily T+1 execution simulator driven by MarketProfile rules."""
    T, N = target_weights.shape
    alive = cube["alive"]
    is_susp = cube["is_susp"]
    pit_tradable = cube["pit_tradable"]
    raw_exec = cube["raw_exec"]
    adj_exec = cube["adj_exec"]
    adj_close = cube["adj_close"]
    lim_up = cube["lim_up"]
    lim_dn = cube["lim_dn"]
    adv20 = cube["adv20"]
    sigma20 = cube["sigma20"]

    w_eod = np.zeros(N, dtype=np.float64)
    w_cash = 1.0
    eod_weights_hist = np.zeros((T, N), dtype=np.float64)
    pending_target = np.zeros(N, dtype=np.float64)
    pending_mask = np.zeros(N, dtype=bool)

    gross_rets = np.zeros(T, dtype=np.float64)
    net_rets = np.zeros(T, dtype=np.float64)
    m_on_arr = np.ones(T, dtype=np.float64)
    m_intra_arr = np.ones(T, dtype=np.float64)
    exp_costs = np.zeros(T, dtype=np.float64)
    imp_costs = np.zeros(T, dtype=np.float64)
    turnovers = np.zeros(T, dtype=np.float64)
    asset_pnl = np.zeros(N, dtype=np.float64)
    asset_gross_pnl = np.zeros(N, dtype=np.float64)
    asset_cost_acc = np.zeros(N, dtype=np.float64)

    max_w_err = 0.0
    blocked_buys = 0
    blocked_sells = 0
    eps = 1e-6

    comm_rate = cfg.commission_bps * 1e-4
    stamp_rate = cfg.stamp_duty_bps * 1e-4

    for t in range(1, T):
        # 1. Delisted holdings liquidated into cash at final trading close
        gone = (w_eod > 0.0) & (~alive[t])
        if gone.any():
            w_cash += float(np.sum(w_eod[gone]))
            w_eod[gone] = 0.0
            pending_mask[gone] = False
            pending_target[gone] = 0.0

        # 2. Overnight mark-to-market: t-1 adj_close -> t adj_exec
        prev_c = adj_close[t - 1]
        cur_e = adj_exec[t]
        valid_on = alive[t] & alive[t - 1] & np.isfinite(prev_c) & np.isfinite(cur_e) & (prev_c > 0)
        r_on = np.where(valid_on & (~is_susp[t]), cur_e / np.where(valid_on, prev_c, 1.0) - 1.0, 0.0)

        m_on = w_cash + float(np.dot(w_eod, 1.0 + r_on))
        if m_on <= 1e-12:
            m_on = 1.0
        m_on_arr[t] = m_on
        w_pre = (w_eod * (1.0 + r_on)) / m_on
        w_cash_pre = w_cash / m_on

        # 3. Scheduled rebalance OR carryover retry of previously blocked/cash-scaled orders
        do_rebal = ((t - 1) % max(cfg.rebalance_freq, 1)) == 0
        has_retry = (not do_rebal) and bool(np.any(pending_mask))
        if do_rebal or has_retry:
            if do_rebal:
                w_tgt = np.where(alive[t], target_weights[t], 0.0)
                desired = w_tgt - w_pre
                pending_mask[:] = False
                pending_target[:] = 0.0
            else:
                w_tgt = np.where(pending_mask & alive[t], pending_target, w_pre)
                desired = np.where(pending_mask, w_tgt - w_pre, 0.0)

            base_tradable = alive[t] & (~is_susp[t]) & np.isfinite(raw_exec[t]) & (raw_exec[t] > 0)
            if cfg.enforce_limits:
                if market_profile is not None:
                    can_buy = market_profile.can_buy_mask(raw_exec[t], lim_up[t], is_susp[t], alive[t])
                    can_sell = market_profile.can_sell_mask(raw_exec[t], lim_dn[t], is_susp[t], alive[t])
                else:
                    can_buy = base_tradable & (~np.isfinite(lim_up[t]) | (raw_exec[t] < lim_up[t] - eps))
                    can_sell = base_tradable & (~np.isfinite(lim_dn[t]) | (raw_exec[t] > lim_dn[t] + eps))
            else:
                can_buy = base_tradable
                can_sell = base_tradable

            # Execution-day PIT eligibility (e.g., newly ST on day t) always gates NEW buys; sells remain allowed
            can_buy = can_buy & pit_tradable[t]

            want_buy = desired > 1e-12
            want_sell = desired < -1e-12
            blocked_buy_mask = want_buy & (~can_buy)
            blocked_sell_mask = want_sell & (~can_sell)
            blocked_buys += int(np.sum(blocked_buy_mask))
            blocked_sells += int(np.sum(blocked_sell_mask))

            fills = np.where(want_buy & can_buy, desired, np.where(want_sell & can_sell, desired, 0.0))

            buys = np.maximum(fills, 0.0)
            sells = np.maximum(-fills, 0.0)
            avail_cash = w_cash_pre + float(np.sum(sells))
            total_buy = float(np.sum(buys))
            cash_scaled_buy = np.zeros(N, dtype=bool)
            if total_buy > avail_cash + 1e-12 and total_buy > 0.0:
                scale = max(0.0, avail_cash / total_buy)
                buys *= scale
                fills = buys - sells
                cash_scaled_buy = want_buy & can_buy & (buys < desired - 1e-12)

            # Persist quote-blocked AND cash-scaled unfilled orders for carryover retry
            still_blocked = blocked_buy_mask | blocked_sell_mask | cash_scaled_buy
            pending_mask = still_blocked
            pending_target = np.where(still_blocked, w_tgt, 0.0)
        else:
            fills = np.zeros(N, dtype=np.float64)
            buys = np.zeros(N, dtype=np.float64)
            sells = np.zeros(N, dtype=np.float64)

        w_post = np.maximum(w_pre + fills, 0.0)
        w_cash_post = 1.0 - float(np.sum(w_post))
        max_w_err = max(max_w_err, abs((float(np.sum(w_post)) + w_cash_post) - 1.0))

        # 4. Transaction costs: bilateral commission + sell stamp duty + sqrt(ADV) impact (filled assets only)
        buy_to = float(np.sum(buys))
        sell_to = float(np.sum(sells))
        one_way = 0.5 * (buy_to + sell_to)
        exp_cost_vec = comm_rate * (buys + sells) + stamp_rate * sells
        exp_cost = float(np.sum(exp_cost_vec))

        imp_cost_vec = np.zeros(N, dtype=np.float64)
        if cfg.impact_coeff > 0.0 and (buy_to + sell_to) > 0.0:
            abs_d = np.abs(fills)
            filled = abs_d > 0.0
            if np.any(filled):
                adv_filled = adv20[t][filled]
                # Conservative fallback for missing ADV on a filled asset: 1% of portfolio notional
                safe_adv = np.where(
                    np.isfinite(adv_filled) & (adv_filled > 0.0),
                    adv_filled,
                    max(cfg.portfolio_notional * 0.01, 1.0),
                )
                participation = (abs_d[filled] * cfg.portfolio_notional) / np.maximum(safe_adv, 1.0)
                imp_cost_vec[filled] = (
                    abs_d[filled] * cfg.impact_coeff * sigma20[t][filled] * np.sqrt(participation)
                )
        imp_cost = float(np.sum(imp_cost_vec))
        total_cost = min(exp_cost + imp_cost, 0.99)

        # 5. Intraday mark-to-market: t adj_exec -> t adj_close
        cur_c = adj_close[t]
        valid_intra = alive[t] & np.isfinite(cur_e) & np.isfinite(cur_c) & (cur_e > 0)
        r_intra = np.where(valid_intra & (~is_susp[t]), cur_c / np.where(valid_intra, cur_e, 1.0) - 1.0, 0.0)

        m_intra = w_cash_post + float(np.dot(w_post, 1.0 + r_intra))
        if m_intra <= 1e-12:
            m_intra = 1.0
        m_intra_arr[t] = m_intra

        gross_ret = m_on * m_intra - 1.0
        net_ret = m_on * (1.0 - total_cost) * m_intra - 1.0

        # Track gross contribution and realized cost per asset separately for exact LO & LS net attribution
        gross_contrib = w_eod * r_on + m_on * w_post * r_intra
        cost_contrib = m_on * (exp_cost_vec + imp_cost_vec) * m_intra
        asset_gross_pnl += gross_contrib
        asset_cost_acc += cost_contrib
        asset_pnl += gross_contrib - cost_contrib

        gross_rets[t] = gross_ret
        net_rets[t] = net_ret
        exp_costs[t] = exp_cost
        imp_costs[t] = imp_cost
        turnovers[t] = one_way

        w_eod = (w_post * (1.0 + r_intra)) / m_intra
        w_cash = w_cash_post / m_intra
        eod_weights_hist[t] = w_eod
        max_w_err = max(max_w_err, abs((float(np.sum(w_eod)) + w_cash) - 1.0))

    exec_to_exec = np.zeros(T, dtype=np.float64)
    if T > 2:
        exec_to_exec[1 : T - 1] = m_intra_arr[1 : T - 1] * m_on_arr[2:T] - 1.0

    gross_nav = np.cumprod(1.0 + gross_rets)
    net_nav = np.cumprod(1.0 + net_rets)

    return LegSimulationResult(
        dates=tuple(dates),
        assets=tuple(assets),
        gross_returns=gross_rets,
        exec_to_exec_gross_returns=exec_to_exec,
        net_returns=net_rets,
        explicit_costs=exp_costs,
        impact_costs=imp_costs,
        one_way_turnover=turnovers,
        gross_nav=gross_nav,
        net_nav=net_nav,
        eod_weights=eod_weights_hist,
        max_weight_sum_err=max_w_err,
        blocked_buys=blocked_buys,
        blocked_sells=blocked_sells,
        asset_pnl={assets[i]: float(asset_pnl[i]) for i in range(N)},
        asset_gross_pnl={assets[i]: float(asset_gross_pnl[i]) for i in range(N)},
        asset_cost={assets[i]: float(asset_cost_acc[i]) for i in range(N)},
    )


def run_gate2_execution(
    snapshot: PITSnapshot,
    normalized_panel: pl.DataFrame,
    *,
    as_of_end: dt.date | None = None,
    config: ExecutionConfig | None = None,
    market_profile: MarketProfile | None = None,
    thresholds: GateThresholds | None = None,
) -> Gate2Artifacts:
    """Execute Gate 2 realistic portfolio backtest, cost drag, ExTopN, and conservation checks."""
    if config is not None:
        cfg = config
    elif market_profile is not None:
        cfg = ExecutionConfig.from_profile(market_profile)
    else:
        cfg = ExecutionConfig()
    thresholds = thresholds or GateThresholds.for_profile("screening")

    end_date = as_of_end if as_of_end is not None else snapshot.is_end_date
    view = PITPanelView(snapshot, as_of_date=end_date)
    panel = view.panel(with_adjusted_prices=True)
    trad_expr: pl.Expr | None = None
    if market_profile is not None:
        panel = panel.filter(market_profile.filter_universe_expr())
        trad_expr = market_profile.filter_tradable_pit_expr()

    dates, assets, cube = _build_market_cube(panel, cfg.exec_price, tradable_expr=trad_expr)
    T, N = len(dates), len(assets)
    d_map = {d: i for i, d in enumerate(dates)}
    a_map = {a: i for i, a in enumerate(assets)}

    sig_mat = np.full((T, N), np.nan, dtype=np.float64)
    sub_sig = normalized_panel.filter(pl.col("trade_date") <= end_date)
    if sub_sig.height > 0:
        valid_dates_set = set(dates)
        valid_assets_set = set(assets)
        sub_sig = sub_sig.filter(
            pl.col("trade_date").is_in(list(valid_dates_set))
            & pl.col("asset_id").is_in(list(valid_assets_set))
        )
        if sub_sig.height > 0:
            t_arr = np.array([d_map[d] for d in sub_sig["trade_date"].to_list()], dtype=np.int64)
            a_arr = np.array([a_map[a] for a in sub_sig["asset_id"].to_list()], dtype=np.int64)
            sig_mat[t_arr, a_arr] = sub_sig[cfg.signal_col].to_numpy().astype(np.float64, copy=False)

    Q = cfg.n_quantiles
    q_targets = {q: np.zeros((T, N), dtype=np.float64) for q in range(1, Q + 1)}
    q_counts = {q: np.zeros(T, dtype=np.int64) for q in range(1, Q + 1)}
    bench_targets = np.zeros((T, N), dtype=np.float64)

    alive = cube["alive"]
    pit_tradable = cube["pit_tradable"]
    for t in range(1, T):
        # Prior-close market eligibility (no next-session quote lookahead!)
        mkt_elig = alive[t - 1] & pit_tradable[t - 1]
        n_mkt = int(np.sum(mkt_elig))
        if n_mkt > 0:
            bench_targets[t, mkt_elig] = 1.0 / n_mkt

        sig_prev = sig_mat[t - 1]
        factor_elig = mkt_elig & np.isfinite(sig_prev)
        n_elig = int(np.sum(factor_elig))
        if n_elig < Q:
            continue

        idx_elig = np.where(factor_elig)[0]
        ranks = scipy_stats.rankdata(sig_prev[idx_elig], method="ordinal")
        q_assign = np.minimum(Q, np.floor((ranks - 1.0) * Q / n_elig).astype(np.int64) + 1)
        for q in range(1, Q + 1):
            members = idx_elig[q_assign == q]
            cnt = int(members.size)
            q_counts[q][t] = cnt
            if cnt > 0:
                q_targets[q][t, members] = 1.0 / cnt

    # Tradable equal-weight benchmark uses same fill restrictions as factor legs (with 0 fees)
    bench_cfg = ExecutionConfig(
        signal_col=cfg.signal_col,
        n_quantiles=Q,
        exec_price=cfg.exec_price,
        rebalance_freq=cfg.rebalance_freq,
        enforce_limits=cfg.enforce_limits,
        commission_bps=0.0,
        stamp_duty_bps=0.0,
        impact_coeff=0.0,
        annualization_days=cfg.annualization_days,
        primary_perspective=cfg.primary_perspective,
    )
    bench_sim = _simulate_weight_schedule(
        dates, assets, cube, bench_targets, bench_cfg, market_profile=market_profile
    )

    q_sims: dict[int, LegSimulationResult] = {}
    for q in range(1, Q + 1):
        q_sims[q] = _simulate_weight_schedule(
            dates, assets, cube, q_targets[q], cfg, market_profile=market_profile
        )

    long_sim = q_sims[Q]
    short_sim = q_sims[1]

    # Long-Only Excess over tradable universe benchmark (PRIMARY for cn_a_mainboard)
    lo_excess_gross = long_sim.gross_returns - bench_sim.gross_returns
    lo_excess_net = long_sim.net_returns - bench_sim.gross_returns
    lo_cost = long_sim.explicit_costs + long_sim.impact_costs

    # Pure Long-Short Q_top - Q_bottom (AUXILIARY for cn_a_mainboard; primary for US/Crypto)
    ls_gross = long_sim.gross_returns - short_sim.gross_returns
    ls_cost = lo_cost + (short_sim.explicit_costs + short_sim.impact_costs)
    ls_net = ls_gross - ls_cost

    perspective = (
        market_profile.execution_rule.primary_perspective
        if market_profile is not None
        else cfg.primary_perspective
    )
    if perspective == "long_only_excess":
        primary_gross = lo_excess_gross
        primary_net = lo_excess_net
        primary_asset_items = [
            (aid, float(long_sim.asset_pnl.get(aid, 0.0) - bench_sim.asset_pnl.get(aid, 0.0)))
            for aid in assets
        ]
        primary_cost_series = lo_cost
        primary_to_series = long_sim.one_way_turnover
    else:
        primary_gross = ls_gross
        primary_net = ls_net
        primary_asset_items = [
            (
                aid,
                float(
                    (long_sim.asset_gross_pnl.get(aid, 0.0) - short_sim.asset_gross_pnl.get(aid, 0.0))
                    - (long_sim.asset_cost.get(aid, 0.0) + short_sim.asset_cost.get(aid, 0.0))
                ),
            )
            for aid in assets
        ]
        primary_cost_series = ls_cost
        primary_to_series = 0.5 * (long_sim.one_way_turnover + short_sim.one_way_turnover)

    # Accounting conservation check: rebalance-to-rebalance weighted quantile merge == benchmark
    total_counts = np.zeros(T, dtype=np.float64)
    merged_q_exec = np.zeros(T, dtype=np.float64)
    for q in range(1, Q + 1):
        total_counts += q_counts[q]
    for q in range(1, Q + 1):
        share_q = np.where(total_counts > 0, q_counts[q] / np.maximum(total_counts, 1.0), 0.0)
        merged_q_exec += share_q * q_sims[q].exec_to_exec_gross_returns

    nav_err = (
        float(abs(long_sim.net_nav[-1] - np.prod(1.0 + long_sim.net_returns)))
        if long_sim.net_nav.size > 0
        else 0.0
    )
    max_w_err = max(bench_sim.max_weight_sum_err, *(sim.max_weight_sum_err for sim in q_sims.values()))
    merge_bench_diff = (
        float(np.max(np.abs(merged_q_exec[1 : T - 1] - bench_sim.exec_to_exec_gross_returns[1 : T - 1])))
        if T > 2
        else 0.0
    )

    # ExTopN concentration on primary perspective net returns (by Date & by Asset)
    date_items = [(dates[t].isoformat(), float(primary_net[t])) for t in range(1, T)]
    extopn_dates = compute_extopn_concentration(date_items, top_n=cfg.extopn_dates)
    extopn_assets = compute_extopn_concentration(primary_asset_items, top_n=cfg.extopn_assets)

    ann = cfg.annualization_days
    lo_gross_stats = _perf_stats(lo_excess_gross[1:], ann_factor=ann)
    lo_net_stats = _perf_stats(lo_excess_net[1:], ann_factor=ann)
    ls_gross_stats = _perf_stats(ls_gross[1:], ann_factor=ann)
    ls_net_stats = _perf_stats(ls_net[1:], ann_factor=ann)
    primary_net_stats = lo_net_stats if perspective == "long_only_excess" else ls_net_stats
    primary_gross_stats = lo_gross_stats if perspective == "long_only_excess" else ls_gross_stats

    avg_one_way_to = float(np.mean(primary_to_series[1:])) if T > 1 else 0.0
    avg_daily_cost_bps = float(np.mean(primary_cost_series[1:]) * 1e4) if T > 1 else 0.0

    # Gate 2 checks
    checks: list[GateCheck] = []
    rejections: list[str] = []

    acct_status: GateStatus = "PASS" if (max_w_err < 1e-9 and nav_err < 1e-9) else "REJECT"
    checks.append(
        GateCheck(
            name="accounting_conservation",
            status=acct_status,
            value=max(max_w_err, nav_err),
            threshold="< 1e-9",
            reason="Portfolio weights + cash == 1.0 and NAV recursion consistency",
        )
    )
    if acct_status == "REJECT":
        rejections.append(f"ACCOUNTING_ERROR: max_err={max(max_w_err, nav_err):.3e}")

    primary_sharpe = primary_net_stats["sharpe"]
    if primary_sharpe >= thresholds.g2_min_primary_sharpe_pass:
        sharpe_status: GateStatus = "PASS"
    elif primary_sharpe > thresholds.g2_min_primary_sharpe_reject:
        sharpe_status = "WARN"
    else:
        sharpe_status = "REJECT"
        rejections.append(
            f"NET_ALPHA_WIPED_OUT_BY_COSTS ({perspective}): "
            f"net_sharpe={primary_sharpe:.2f} <= {thresholds.g2_min_primary_sharpe_reject:.2f}"
        )
    checks.append(
        GateCheck(
            name="primary_net_sharpe",
            status=sharpe_status,
            value=primary_sharpe,
            threshold=f">= {thresholds.g2_min_primary_sharpe_pass:.2f} (reject <= {thresholds.g2_min_primary_sharpe_reject:.2f})",
            reason=f"After-cost ({perspective}) annualized Sharpe (fees + sell tax + sqrt-ADV impact)",
        )
    )

    ex_date_ok = extopn_dates.pnl_excluding_top_n > 0.0
    ex_asset_ok = extopn_assets.pnl_excluding_top_n > 0.0
    if ex_date_ok and ex_asset_ok:
        high_share = (
            (extopn_dates.top_n_share is not None and extopn_dates.top_n_share > thresholds.g2_max_topn_share_warn)
            or (extopn_assets.top_n_share is not None and extopn_assets.top_n_share > thresholds.g2_max_topn_share_warn)
        )
        ex_status: GateStatus = "WARN" if high_share else "PASS"
    elif thresholds.g2_extopn_hard_reject:
        ex_status = "REJECT"
        rejections.append(
            f"EXTOPN_CONCENTRATION_COLLAPSE: ex_dates={extopn_dates.pnl_excluding_top_n:.4f}, "
            f"ex_assets={extopn_assets.pnl_excluding_top_n:.4f}"
        )
    else:
        ex_status = "WARN"
    checks.append(
        GateCheck(
            name="extopn_concentration",
            status=ex_status,
            value=extopn_dates.pnl_excluding_top_n,
            threshold="ExTopN > 0 (dates & assets)",
            reason=f"Dependence of {perspective} net PnL on Top-N extreme days and Top-N extreme stocks",
        )
    )

    overall = aggregate_status([c.status for c in checks])
    metrics: dict[str, Any] = {
        "as_of_end": end_date.isoformat(),
        "market_profile_id": market_profile.profile_id if market_profile is not None else "unconstrained",
        "primary_perspective": perspective,
        "signal_col": cfg.signal_col,
        "exec_price": cfg.exec_price,
        "enforce_limits": cfg.enforce_limits,
        "primary_gross": primary_gross_stats,
        "primary_net": primary_net_stats,
        "long_only_excess_gross": lo_gross_stats,
        "long_only_excess_net": lo_net_stats,
        "long_short_gross": ls_gross_stats,
        "long_short_net": ls_net_stats,
        "avg_one_way_turnover": avg_one_way_to,
        "avg_daily_cost_bps": avg_daily_cost_bps,
        "blocked_buys_long": long_sim.blocked_buys,
        "blocked_sells_long": long_sim.blocked_sells,
        "blocked_buys_short": short_sim.blocked_buys,
        "blocked_sells_short": short_sim.blocked_sells,
        "extopn_dates": extopn_dates.to_dict(),
        "extopn_assets": extopn_assets.to_dict(),
        "accounting": {
            "max_weight_sum_err": max_w_err,
            "nav_recursion_err": nav_err,
            "quantile_merge_vs_benchmark_max_diff": merge_bench_diff,
        },
        "quantile_ann_gross_returns": {
            f"Q{q}": _perf_stats(q_sims[q].gross_returns[1:], ann_factor=ann)["ann_return"]
            for q in range(1, Q + 1)
        },
    }

    return Gate2Artifacts(
        result=GateResult(
            gate_id="gate2_execution",
            status=overall,
            checks=tuple(checks),
            metrics=metrics,
            rejection_reasons=tuple(rejections),
        ),
        dates=tuple(dates),
        assets=tuple(assets),
        primary_perspective=perspective,
        primary_gross_returns=primary_gross,
        primary_net_returns=primary_net,
        ls_gross_returns=ls_gross,
        ls_net_returns=ls_net,
        lo_excess_gross_returns=lo_excess_gross,
        lo_excess_net_returns=lo_excess_net,
        benchmark_returns=bench_sim.gross_returns,
        quantile_gross_returns={q: q_sims[q].gross_returns for q in range(1, Q + 1)},
        quantile_counts=q_counts,
        long_eod_weights=long_sim.eod_weights,
        max_accounting_err=max(max_w_err, nav_err),
    )
