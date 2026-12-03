"""High-fidelity Point-in-Time synthetic China A-share multi-board panel generator."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from null_alpha.pit.snapshot import PITSnapshot, build_snapshot

__all__ = [
    "SW_L1_INDUSTRIES",
    "SyntheticConfig",
    "SyntheticMarketBundle",
    "generate_synthetic_bundle",
    "generate_synthetic_snapshot",
]

SW_L1_INDUSTRIES: tuple[str, ...] = (
    "SW_BANK",
    "SW_ELEC",
    "SW_PHARM",
    "SW_FOOD",
    "SW_CHEM",
    "SW_MACH",
    "SW_AUTO",
    "SW_UTIL",
)


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters for generating realistic PIT A-share market snapshots (mainboard + optional non-mainboard)."""

    n_assets: int = 120
    n_days: int = 320
    n_industries: int = 8
    start_date: dt.date = dt.date(2020, 1, 2)
    oos_fraction: float = 0.25
    seed: int = 42

    # Multi-board raw pool composition (for testing cn_a_mainboard exclusion boundary)
    chinext_fraction: float = 0.08  # 300/301 ChiNext (+/-20%)
    star_fraction: float = 0.05  # 688/689 STAR (+/-20%)
    bse_fraction: float = 0.03  # 83xxxx BSE (+/-30%)

    # Market microstructure realism
    delist_fraction: float = 0.06
    st_fraction: float = 0.06
    ipo_fraction: float = 0.05  # newly listed mid-sample with listed_trading_days < 60
    suspend_prob: float = 0.012
    split_prob: float = 0.0015
    enforce_price_limits: bool = True

    # Return DGP & optional planted signals
    daily_idio_vol: float = 0.018
    market_vol: float = 0.010
    size_premium_daily: float = 0.0005  # small-cap premium (-log_mkt_cap)
    vol_premium_daily: float = -0.0006  # low-vol / IVOL anomaly
    reversal_strength: float = -0.0012  # 21d short-term reversal
    amihud_premium_daily: float = 0.0005  # illiquidity premium

    # Optional planted orthogonal analytical alpha (for Oracle 2)
    planted_ic: float = 0.0
    planted_halflife: float = 10.0


@dataclass(frozen=True)
class SyntheticMarketBundle:
    """Generated raw PIT tables plus optional ground-truth planted signal."""

    bars_daily: pl.DataFrame
    adj_factors: pl.DataFrame
    security_master_pit: pl.DataFrame
    oos_lockbox_start: dt.date | None
    planted_alpha: pl.DataFrame | None = None


def _business_dates(start: dt.date, n_days: int) -> list[dt.date]:
    dates: list[dt.date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)
    return dates


def _assign_boards_and_tickers(
    n_assets: int,
    *,
    chinext_fraction: float,
    star_fraction: float,
    bse_fraction: float,
) -> tuple[list[str], list[str], np.ndarray]:
    """Assign realistic A-share board labels, stock codes, and base daily limit percentages."""
    n_chi = round(n_assets * max(0.0, chinext_fraction))
    n_star = round(n_assets * max(0.0, star_fraction))
    n_bse = round(n_assets * max(0.0, bse_fraction))
    n_main = max(1, n_assets - n_chi - n_star - n_bse)

    asset_ids: list[str] = []
    boards: list[str] = []
    base_limits = np.full(n_assets, 0.10, dtype=np.float64)

    idx = 0
    for m in range(n_main):
        if idx >= n_assets:
            break
        if m % 2 == 0:
            prefix = "600" if (m // 2) % 2 == 0 else "601"
            asset_ids.append(f"{prefix}{m:03d}.SH")
            boards.append("MAIN_SH")
        else:
            prefix = "000" if (m // 2) % 2 == 0 else "002"
            asset_ids.append(f"{prefix}{m:03d}.SZ")
            boards.append("MAIN_SZ")
        base_limits[idx] = 0.10
        idx += 1

    for c in range(n_chi):
        if idx >= n_assets:
            break
        prefix = "300" if c % 2 == 0 else "301"
        asset_ids.append(f"{prefix}{c:03d}.SZ")
        boards.append("CHINEXT")
        base_limits[idx] = 0.20
        idx += 1

    for s in range(n_star):
        if idx >= n_assets:
            break
        prefix = "688" if s % 2 == 0 else "689"
        asset_ids.append(f"{prefix}{s:03d}.SH")
        boards.append("STAR")
        base_limits[idx] = 0.20
        idx += 1

    for b in range(n_bse):
        if idx >= n_assets:
            break
        prefix = "83" if b % 2 == 0 else "87"
        asset_ids.append(f"{prefix}{b:04d}.BJ")
        boards.append("BSE")
        base_limits[idx] = 0.30
        idx += 1

    return asset_ids, boards, base_limits


def generate_synthetic_bundle(cfg: SyntheticConfig | None = None) -> SyntheticMarketBundle:
    """Generate PIT daily bars, independent adj_factors, security master, and optional planted alpha."""
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)

    dates = _business_dates(cfg.start_date, cfg.n_days)
    T = len(dates)
    N = cfg.n_assets
    asset_ids, boards, base_limits = _assign_boards_and_tickers(
        N,
        chinext_fraction=cfg.chinext_fraction,
        star_fraction=cfg.star_fraction,
        bse_fraction=cfg.bse_fraction,
    )

    # Shenwan L1 industries
    ind_palette = [
        SW_L1_INDUSTRIES[i] if i < len(SW_L1_INDUSTRIES) else f"SW_IND_{i}"
        for i in range(cfg.n_industries)
    ]
    industries = np.array([ind_palette[idx % cfg.n_industries] for idx in range(N)], dtype=object)

    # ST / *ST status (applies to mainboard/ChiNext; ST limit is 5% on mainboard)
    is_main_asset = np.array([b in ("MAIN_SH", "MAIN_SZ") for b in boards], dtype=bool)
    is_st_asset = (rng.random(N) < cfg.st_fraction) & is_main_asset
    limit_pct_asset = np.where(is_st_asset, 0.05, base_limits)

    # Listing trading days & IPO / delisting lifecycle
    initial_listed_days = np.full(N, 250, dtype=np.int32)
    list_day_idx = np.zeros(N, dtype=np.int64)
    if cfg.ipo_fraction > 0.0 and T > 30:
        n_ipo = max(1, round(N * cfg.ipo_fraction))
        main_indices = np.where(is_main_asset)[0]
        if main_indices.size >= n_ipo:
            ipo_assets = rng.choice(main_indices, size=n_ipo, replace=False)
            list_day_idx[ipo_assets] = rng.integers(0, max(1, min(30, T // 4)), size=n_ipo)
            initial_listed_days[ipo_assets] = 1

    list_dates = np.array(
        [
            dates[list_day_idx[i]]
            if initial_listed_days[i] == 1
            else (dates[0] - dt.timedelta(days=365))
            for i in range(N)
        ],
        dtype=object,
    )

    delist_day_idx = np.full(N, T + 10, dtype=np.int64)
    if cfg.delist_fraction > 0.0:
        n_delist = max(1, round(N * cfg.delist_fraction))
        elig_delist = np.where(is_main_asset & (initial_listed_days >= 60))[0]
        if elig_delist.size >= n_delist:
            delist_assets = rng.choice(elig_delist, size=n_delist, replace=False)
            low_d = max(40, int(T * 0.35))
            high_d = max(low_d + 1, int(T * 0.90))
            delist_day_idx[delist_assets] = rng.integers(low_d, high_d, size=n_delist)
    delist_dates = np.array([dates[d] if d < T else None for d in delist_day_idx], dtype=object)

    # Initial latent characteristics
    log_cap = rng.normal(22.5, 1.3, size=N)  # ~ 6e9 CNY median
    betas = np.clip(rng.normal(1.0, 0.30, size=N), 0.3, 2.0)
    base_vol = np.clip(cfg.daily_idio_vol * np.exp(rng.normal(0.0, 0.35, size=N)), 0.006, 0.055)
    base_turnover = np.clip(np.exp(rng.normal(-4.0, 0.7, size=N)), 0.002, 0.15)
    base_turnover = np.clip(base_turnover * np.exp(0.15 * (log_cap - 22.5)), 0.001, 0.20)

    # Pre-generate planted AR(1) alpha signal if requested
    planted_mat = np.zeros((T, N), dtype=np.float64)
    if abs(cfg.planted_ic) > 0.0:
        phi = 0.5 ** (1.0 / max(cfg.planted_halflife, 1e-6))
        innov_scale = np.sqrt(max(1.0 - phi * phi, 1e-12))
        s = rng.standard_normal(N)
        for t in range(T):
            if t > 0:
                s = phi * s + innov_scale * rng.standard_normal(N)
            s_cs = (s - s.mean()) / (s.std() + 1e-12)
            planted_mat[t] = s_cs

    # Pre-allocate T x N arrays
    open_p = np.full((T, N), np.nan, dtype=np.float64)
    high_p = np.full((T, N), np.nan, dtype=np.float64)
    low_p = np.full((T, N), np.nan, dtype=np.float64)
    close_p = np.full((T, N), np.nan, dtype=np.float64)
    vwap_p = np.full((T, N), np.nan, dtype=np.float64)
    volume_a = np.full((T, N), np.nan, dtype=np.float64)
    amount_a = np.full((T, N), np.nan, dtype=np.float64)
    adj_f = np.full((T, N), np.nan, dtype=np.float64)
    ex_div = np.zeros((T, N), dtype=bool)
    is_susp = np.zeros((T, N), dtype=bool)
    listed_days_a = np.zeros((T, N), dtype=np.int32)
    prev_close_a = np.full((T, N), np.nan, dtype=np.float64)
    lim_up_a = np.full((T, N), np.nan, dtype=np.float64)
    lim_dn_a = np.full((T, N), np.nan, dtype=np.float64)
    float_cap_a = np.full((T, N), np.nan, dtype=np.float64)
    total_cap_a = np.full((T, N), np.nan, dtype=np.float64)
    adv20_a = np.full((T, N), np.nan, dtype=np.float64)
    alive_mask = np.zeros((T, N), dtype=bool)

    # State variables
    cur_close = rng.uniform(8.0, 60.0, size=N)
    cur_adj = np.ones(N, dtype=np.float64)
    cur_shares = np.exp(log_cap) / cur_close
    float_ratio = rng.uniform(0.55, 0.95, size=N)
    mkt_rets = rng.normal(0.0002, cfg.market_vol, size=T)
    ind_shocks = rng.normal(0.0, 0.006, size=(T, cfg.n_industries))
    ind_idx = np.array([idx % cfg.n_industries for idx in range(N)], dtype=np.int64)

    adj_close_hist = np.full((T, N), np.nan, dtype=np.float64)
    ret_hist = np.zeros((T, N), dtype=np.float64)
    amt_hist = np.full((T, N), np.nan, dtype=np.float64)

    for t in range(T):
        alive = (t >= list_day_idx) & (t <= delist_day_idx)
        alive_mask[t] = alive
        listed_days_a[t] = np.where(alive, initial_listed_days + (t - list_day_idx), 0).astype(np.int32)

        # Corporate splits (rare)
        split_today = alive & (t > list_day_idx + 5) & (rng.random(N) < cfg.split_prob)
        split_ratio = np.where(split_today, 2.0, 1.0)
        ex_div[t] = split_today

        p_prev = cur_close / split_ratio
        cur_adj = cur_adj * split_ratio
        cur_shares = cur_shares * split_ratio

        prev_close_a[t] = np.where(alive, p_prev, np.nan)
        lim_up = np.round(p_prev * (1.0 + limit_pct_asset), 4)
        lim_dn = np.round(p_prev * (1.0 - limit_pct_asset), 4)
        lim_up_a[t] = np.where(alive, lim_up, np.nan)
        lim_dn_a[t] = np.where(alive, lim_dn, np.nan)

        susp_today = alive & (t > list_day_idx + 2) & (rng.random(N) < cfg.suspend_prob)
        is_susp[t] = susp_today

        if t >= 22:
            past_21d = adj_close_hist[t - 1] / np.maximum(adj_close_hist[t - 22], 1e-12) - 1.0
            past_21d_z = _cs_zscore(past_21d, alive)
            past_vol = np.nanstd(ret_hist[t - 21 : t], axis=0)
            past_vol_z = _cs_zscore(past_vol, alive)
            ratio_slice = np.abs(ret_hist[t - 21 : t]) / np.maximum(
                np.where(np.isfinite(amt_hist[t - 21 : t]), amt_hist[t - 21 : t], 1e4), 1e4
            )
            past_amihud = np.mean(ratio_slice, axis=0)
            past_amihud_z = _cs_zscore(np.log(past_amihud + 1e-18), alive)
        else:
            past_21d_z = np.zeros(N)
            past_vol_z = np.zeros(N)
            past_amihud_z = np.zeros(N)

        cur_mkt_cap = np.maximum(p_prev * cur_shares, 1e6)
        size_z = _cs_zscore(np.log(cur_mkt_cap), alive)

        mu_ret = (
            betas * mkt_rets[t]
            + ind_shocks[t, ind_idx]
            + (-cfg.size_premium_daily) * size_z
            + cfg.vol_premium_daily * past_vol_z
            + cfg.reversal_strength * past_21d_z
            + cfg.amihud_premium_daily * past_amihud_z
        )

        eps = rng.normal(0.0, base_vol, size=N)
        if abs(cfg.planted_ic) > 0.0 and t > 0:
            rho = float(np.clip(cfg.planted_ic, -0.95, 0.95))
            sigma_r = cfg.daily_idio_vol
            planted_component = rho * sigma_r * planted_mat[t - 1]
            eps = np.sqrt(1.0 - rho * rho) * sigma_r * rng.standard_normal(N)
            total_ret = mu_ret + planted_component + eps
        else:
            total_ret = mu_ret + eps

        open_ret = 0.25 * total_ret + rng.normal(0.0, 0.004, size=N)
        raw_open = p_prev * (1.0 + open_ret)
        raw_close = p_prev * (1.0 + total_ret)

        if cfg.enforce_price_limits:
            o = np.clip(raw_open, lim_dn, lim_up)
            c = np.clip(raw_close, lim_dn, lim_up)
        else:
            o = np.maximum(raw_open, 0.05)
            c = np.maximum(raw_close, 0.05)

        intraday_spread = np.abs(rng.normal(0.0, 0.006, size=N))
        h = np.maximum(o, c) * (1.0 + intraday_spread)
        l = np.minimum(o, c) * (1.0 - intraday_spread)
        if cfg.enforce_price_limits:
            h = np.clip(h, lim_dn, lim_up)
            l = np.clip(l, lim_dn, lim_up)
        else:
            l = np.maximum(l, 0.01)

        vw = 0.35 * o + 0.35 * c + 0.15 * h + 0.15 * l
        day_turn = base_turnover * np.exp(rng.normal(0.0, 0.45, size=N)) * (1.0 + 4.0 * np.abs(total_ret))
        vol = np.maximum(cur_shares * float_ratio * day_turn, 100.0)
        amt = vol * vw

        o = np.where(susp_today, p_prev, o)
        h = np.where(susp_today, p_prev, h)
        l = np.where(susp_today, p_prev, l)
        c = np.where(susp_today, p_prev, c)
        vw = np.where(susp_today, np.nan, vw)
        vol = np.where(susp_today, 0.0, vol)
        amt = np.where(susp_today, 0.0, amt)

        open_p[t] = np.where(alive, o, np.nan)
        high_p[t] = np.where(alive, h, np.nan)
        low_p[t] = np.where(alive, l, np.nan)
        close_p[t] = np.where(alive, c, np.nan)
        vwap_p[t] = np.where(alive, vw, np.nan)
        volume_a[t] = np.where(alive, vol, np.nan)
        amount_a[t] = np.where(alive, amt, np.nan)
        adj_f[t] = np.where(alive, cur_adj, np.nan)

        tot_cap = c * cur_shares
        flt_cap = tot_cap * float_ratio
        total_cap_a[t] = np.where(alive, tot_cap, np.nan)
        float_cap_a[t] = np.where(alive, flt_cap, np.nan)

        amt_hist[t] = np.where(alive, amt, np.nan)
        w_start = max(0, t - 19)
        window_amt = amt_hist[w_start : t + 1]
        valid_cnt = np.sum(np.isfinite(window_amt), axis=0)
        adv20 = np.where(valid_cnt > 0, np.nansum(window_amt, axis=0) / np.maximum(valid_cnt, 1), 1.0)
        adv20_a[t] = np.where(alive, np.maximum(adv20, 1.0), np.nan)

        adj_close_hist[t] = np.where(alive, c * cur_adj, np.nan)
        if t > 0:
            ret_hist[t] = np.where(
                alive & alive_mask[t - 1],
                adj_close_hist[t] / np.maximum(adj_close_hist[t - 1], 1e-12) - 1.0,
                0.0,
            )
        cur_close = np.where(alive, c, cur_close)

    t_idx, a_idx = np.where(alive_mask)
    date_col = [dates[i] for i in t_idx]
    asset_col = [asset_ids[i] for i in a_idx]

    bars_daily = pl.DataFrame(
        {
            "trade_date": date_col,
            "asset_id": asset_col,
            "open": open_p[t_idx, a_idx],
            "high": high_p[t_idx, a_idx],
            "low": low_p[t_idx, a_idx],
            "close": close_p[t_idx, a_idx],
            "vwap": vwap_p[t_idx, a_idx],
            "volume": volume_a[t_idx, a_idx],
            "amount": amount_a[t_idx, a_idx],
        }
    ).with_columns(pl.col("trade_date").cast(pl.Date))

    adj_factors = pl.DataFrame(
        {
            "trade_date": date_col,
            "asset_id": asset_col,
            "adj_factor": adj_f[t_idx, a_idx],
            "ex_div_flag": ex_div[t_idx, a_idx],
        }
    ).with_columns(pl.col("trade_date").cast(pl.Date))

    security_master_pit = pl.DataFrame(
        {
            "trade_date": date_col,
            "asset_id": asset_col,
            "board": [boards[i] for i in a_idx],
            "list_date": [list_dates[i] for i in a_idx],
            "delist_date": [delist_dates[i] for i in a_idx],
            "listed_trading_days": listed_days_a[t_idx, a_idx],
            "is_st": is_st_asset[a_idx],
            "is_suspended": is_susp[t_idx, a_idx],
            "prev_close": prev_close_a[t_idx, a_idx],
            "limit_pct": limit_pct_asset[a_idx],
            "limit_up_price": lim_up_a[t_idx, a_idx],
            "limit_down_price": lim_dn_a[t_idx, a_idx],
            "industry_l1": [industries[i] for i in a_idx],
            "float_mkt_cap": float_cap_a[t_idx, a_idx],
            "total_mkt_cap": total_cap_a[t_idx, a_idx],
            "adv_20d": adv20_a[t_idx, a_idx],
        }
    ).with_columns(
        pl.col("trade_date").cast(pl.Date),
        pl.col("list_date").cast(pl.Date),
        pl.col("delist_date").cast(pl.Date),
        pl.col("listed_trading_days").cast(pl.Int32),
    )

    oos_date: dt.date | None = None
    if cfg.oos_fraction > 0.0:
        oos_idx = round(T * (1.0 - cfg.oos_fraction))
        oos_idx = min(max(oos_idx, 1), T - 1)
        oos_date = dates[oos_idx]

    planted_df: pl.DataFrame | None = None
    if abs(cfg.planted_ic) > 0.0:
        planted_df = pl.DataFrame(
            {
                "trade_date": date_col,
                "asset_id": asset_col,
                "factor_value": planted_mat[t_idx, a_idx],
            }
        ).with_columns(pl.col("trade_date").cast(pl.Date))

    return SyntheticMarketBundle(
        bars_daily=bars_daily,
        adj_factors=adj_factors,
        security_master_pit=security_master_pit,
        oos_lockbox_start=oos_date,
        planted_alpha=planted_df,
    )


def generate_synthetic_snapshot(
    root_dir: Path,
    cfg: SyntheticConfig | None = None,
    *,
    overwrite: bool = False,
) -> tuple[PITSnapshot, SyntheticMarketBundle]:
    """Generate and persist a verified immutable synthetic PIT snapshot."""
    cfg = cfg or SyntheticConfig()
    bundle = generate_synthetic_bundle(cfg)
    snap = build_snapshot(
        root_dir,
        bars_daily=bundle.bars_daily,
        adj_factors=bundle.adj_factors,
        security_master_pit=bundle.security_master_pit,
        source_kind="synthetic",
        oos_lockbox_start=bundle.oos_lockbox_start,
        metadata={"seed": cfg.seed, "n_assets": cfg.n_assets, "n_days": cfg.n_days},
        overwrite=overwrite,
    )
    return snap, bundle


def _cs_zscore(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask & np.isfinite(values)
    if valid.sum() < 2:
        return np.zeros_like(values)
    mu = float(np.mean(values[valid]))
    sd = float(np.std(values[valid]))
    if sd <= 1e-12:
        return np.zeros_like(values)
    out = np.zeros_like(values)
    out[valid] = np.clip((values[valid] - mu) / sd, -4.0, 4.0)
    return out
