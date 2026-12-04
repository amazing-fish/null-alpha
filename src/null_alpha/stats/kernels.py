"""Numba-accelerated kernels for 1,000x Monte Carlo permutation tests and 2D parameter ablation."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

__all__ = [
    "numba_block_signflip_permutation",
    "numba_cs_permutation_test",
    "numba_fast_quantile_excess_returns",
    "numba_fast_quantile_ls_returns",
]


@njit(cache=True)
def numba_block_signflip_permutation(
    returns: np.ndarray,
    block_size: int,
    n_perms: int,
    seed: int,
) -> tuple[float, float, np.ndarray]:
    """Deterministic block sign-flip permutation test preserving short-horizon autocorrelation.

    Returns ``(observed_sharpe_ann, p_value, permuted_sharpes_ann)`` using Phipson-Smyth
    finite-sample p-value ``(1 + count(null >= obs)) / (1 + n_perms)``.
    """
    n = returns.shape[0]
    perm_sharpes = np.zeros(n_perms, dtype=np.float64)
    if n < 5 or block_size < 1 or n_perms < 1:
        return 0.0, 1.0, perm_sharpes

    obs_mean = 0.0
    for i in range(n):
        obs_mean += returns[i]
    obs_mean /= n

    var_sum = 0.0
    for i in range(n):
        d = returns[i] - obs_mean
        var_sum += d * d
    if var_sum <= 1e-24:
        return 0.0, 1.0, perm_sharpes

    sqrt_ann = math.sqrt(252.0)
    obs_std = math.sqrt(var_sum / (n - 1))
    obs_sr = (obs_mean / obs_std) * sqrt_ann

    n_blocks = (n + block_size - 1) // block_size
    np.random.seed(seed)
    ge_count = 0
    buf = np.empty(n, dtype=np.float64)

    for p in range(n_perms):
        for b in range(n_blocks):
            sign = 1.0 if np.random.random() >= 0.5 else -1.0
            start = b * block_size
            end = min(n, start + block_size)
            for i in range(start, end):
                buf[i] = sign * returns[i]

        m = 0.0
        for i in range(n):
            m += buf[i]
        m /= n
        vs = 0.0
        for i in range(n):
            d = buf[i] - m
            vs += d * d
        sr = (m / math.sqrt(vs / (n - 1))) * sqrt_ann if vs > 1e-24 else 0.0
        perm_sharpes[p] = sr
        if sr >= obs_sr - 1e-12:
            ge_count += 1

    pval = (1.0 + ge_count) / (1.0 + n_perms)
    return obs_sr, pval, perm_sharpes


@njit(cache=True)
def numba_cs_permutation_test(
    signal_mat: np.ndarray,
    fwd_ret_mat: np.ndarray,
    n_perms: int,
    seed: int,
) -> tuple[float, float, np.ndarray]:
    """1,000x cross-sectional return-shuffling Monte Carlo permutation test.

    On each trading day t, permutes cross-sectional asset returns across valid assets,
    destroying factor-return alignment while preserving exact marginal cross-sectional
    distributions and volatility regimes.
    """
    T, N = signal_mat.shape
    perm_stats = np.zeros(n_perms, dtype=np.float64)
    if T < 5 or N < 6 or n_perms < 1:
        return 0.0, 1.0, perm_stats

    # Pre-extract valid standardized signals & centered returns per day for blazing speed
    # We compute cross-sectional standardized dot-product (Pearson IC proxy on ranks/z-scores)
    day_counts = np.zeros(T, dtype=np.int64)
    sig_clean = np.zeros((T, N), dtype=np.float64)
    ret_clean = np.zeros((T, N), dtype=np.float64)

    obs_sum = 0.0
    valid_days = 0
    for t in range(T):
        cnt = 0
        for j in range(N):
            s = signal_mat[t, j]
            r = fwd_ret_mat[t, j]
            if not math.isnan(s) and not math.isnan(r):
                sig_clean[t, cnt] = s
                ret_clean[t, cnt] = r
                cnt += 1
        day_counts[t] = cnt
        if cnt >= 5:
            # Standardize both vectors on day t so dot/cnt == exact Pearson correlation
            sm = 0.0
            rm = 0.0
            for j in range(cnt):
                sm += sig_clean[t, j]
                rm += ret_clean[t, j]
            sm /= cnt
            rm /= cnt
            sv = 0.0
            rv = 0.0
            for j in range(cnt):
                ds = sig_clean[t, j] - sm
                dr = ret_clean[t, j] - rm
                sig_clean[t, j] = ds
                ret_clean[t, j] = dr
                sv += ds * ds
                rv += dr * dr
            if sv > 1e-20 and rv > 1e-20:
                inv_s = 1.0 / math.sqrt(sv)
                inv_r = 1.0 / math.sqrt(rv)
                dot = 0.0
                for j in range(cnt):
                    sig_clean[t, j] *= inv_s
                    ret_clean[t, j] *= inv_r
                    dot += sig_clean[t, j] * ret_clean[t, j]
                obs_sum += dot
                valid_days += 1
            else:
                day_counts[t] = 0
        else:
            day_counts[t] = 0

    if valid_days < 5:
        return 0.0, 1.0, perm_stats

    obs_mean_ic = obs_sum / valid_days
    obs_abs = abs(obs_mean_ic)

    np.random.seed(seed)
    ge_count = 0
    idx_buf = np.empty(N, dtype=np.int64)

    for p in range(n_perms):
        p_sum = 0.0
        for t in range(T):
            cnt = day_counts[t]
            if cnt == 0:
                continue
            for j in range(cnt):
                idx_buf[j] = j
            # Fisher-Yates shuffle on [0..cnt-1]
            for j in range(cnt - 1, 0, -1):
                k = np.random.randint(0, j + 1)
                tmp = idx_buf[j]
                idx_buf[j] = idx_buf[k]
                idx_buf[k] = tmp
            dot = 0.0
            for j in range(cnt):
                dot += sig_clean[t, j] * ret_clean[t, idx_buf[j]]
            p_sum += dot
        p_ic = p_sum / valid_days
        perm_stats[p] = p_ic
        # Two-sided test against |obs_mean_ic|
        if abs(p_ic) >= obs_abs - 1e-12:
            ge_count += 1

    pval = (1.0 + ge_count) / (1.0 + n_perms)
    return obs_mean_ic, pval, perm_stats


@njit(cache=True)
def numba_fast_quantile_ls_returns(
    signal_mat: np.ndarray,
    fwd_ret_mat: np.ndarray,
    top_frac: float = 0.2,
    rebalance_freq: int = 1,
) -> np.ndarray:
    """Fast Numba top-minus-bottom quantile long-short daily return series with optional multi-day holding."""
    T, N = signal_mat.shape
    step = max(rebalance_freq, 1)
    ls_rets = np.zeros(T, dtype=np.float64)
    vals = np.empty(N, dtype=np.float64)
    rets = np.empty(N, dtype=np.float64)
    aidx = np.empty(N, dtype=np.int64)

    if step == 1:
        for t in range(T):
            cnt = 0
            for j in range(N):
                s = signal_mat[t, j]
                r = fwd_ret_mat[t, j]
                if not math.isnan(s) and not math.isnan(r):
                    vals[cnt] = s
                    rets[cnt] = r
                    cnt += 1
            if cnt < 5:
                ls_rets[t] = 0.0
                continue
            k = max(1, int(cnt * top_frac))
            order = np.argsort(vals[:cnt])
            bot_sum = 0.0
            top_sum = 0.0
            for i in range(k):
                bot_sum += rets[order[i]]
                top_sum += rets[order[cnt - 1 - i]]
            ls_rets[t] = (top_sum / k) - (bot_sum / k)
        return ls_rets

    w_long = np.zeros(N, dtype=np.float64)
    w_short = np.zeros(N, dtype=np.float64)
    has_pos = False

    for t in range(T):
        if (t % step) == 0:
            for j in range(N):
                w_long[j] = 0.0
                w_short[j] = 0.0
            has_pos = False
            cnt = 0
            for j in range(N):
                s = signal_mat[t, j]
                r = fwd_ret_mat[t, j]
                if not math.isnan(s) and not math.isnan(r):
                    vals[cnt] = s
                    aidx[cnt] = j
                    cnt += 1
            if cnt >= 5:
                k = max(1, int(cnt * top_frac))
                order = np.argsort(vals[:cnt])
                inv_k = 1.0 / k
                for i in range(k):
                    w_short[aidx[order[i]]] = inv_k
                    w_long[aidx[order[cnt - 1 - i]]] = inv_k
                has_pos = True

        if not has_pos:
            ls_rets[t] = 0.0
            continue

        l_wsum = 0.0
        l_rsum = 0.0
        s_wsum = 0.0
        s_rsum = 0.0
        for j in range(N):
            r = fwd_ret_mat[t, j]
            if not math.isnan(r):
                wl = w_long[j]
                if wl > 0.0:
                    l_wsum += wl
                    l_rsum += wl * r
                ws = w_short[j]
                if ws > 0.0:
                    s_wsum += ws
                    s_rsum += ws * r

        if l_wsum <= 1e-12 or s_wsum <= 1e-12:
            ls_rets[t] = 0.0
            for j in range(N):
                w_long[j] = 0.0
                w_short[j] = 0.0
            has_pos = False
            continue

        ls_rets[t] = (l_rsum / l_wsum) - (s_rsum / s_wsum)

        # Drift held weights forward by realized daily returns between scheduled rebalances
        new_l_sum = 0.0
        new_s_sum = 0.0
        for j in range(N):
            r = fwd_ret_mat[t, j]
            if not math.isnan(r):
                gross = 1.0 + r
                gross = max(gross, 0.0)
                if w_long[j] > 0.0:
                    w_long[j] = w_long[j] * gross
                    new_l_sum += w_long[j]
                if w_short[j] > 0.0:
                    w_short[j] = w_short[j] * gross
                    new_s_sum += w_short[j]
            else:
                w_long[j] = 0.0
                w_short[j] = 0.0

        if new_l_sum > 1e-12 and new_s_sum > 1e-12:
            for j in range(N):
                w_long[j] /= new_l_sum
                w_short[j] /= new_s_sum
        else:
            for j in range(N):
                w_long[j] = 0.0
                w_short[j] = 0.0
            has_pos = False

    return ls_rets


@njit(cache=True)
def numba_fast_quantile_excess_returns(
    signal_mat: np.ndarray,
    fwd_ret_mat: np.ndarray,
    top_frac: float = 0.2,
    rebalance_freq: int = 1,
    elig_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Fast Numba top-quantile minus equal-weight universe excess daily return series."""
    T, N = signal_mat.shape
    step = max(rebalance_freq, 1)
    ex_rets = np.zeros(T, dtype=np.float64)
    vals = np.empty(N, dtype=np.float64)
    rets = np.empty(N, dtype=np.float64)
    aidx = np.empty(N, dtype=np.int64)

    if step == 1:
        for t in range(T):
            cnt = 0
            all_cnt = 0
            all_sum = 0.0
            for j in range(N):
                if elig_mat is not None and not elig_mat[t, j]:
                    continue
                r = fwd_ret_mat[t, j]
                if not math.isnan(r):
                    all_sum += r
                    all_cnt += 1
                    s = signal_mat[t, j]
                    if not math.isnan(s):
                        vals[cnt] = s
                        rets[cnt] = r
                        cnt += 1
            if cnt < 5 or all_cnt == 0:
                ex_rets[t] = 0.0
                continue
            k = max(1, int(cnt * top_frac))
            order = np.argsort(vals[:cnt])
            top_sum = 0.0
            for i in range(k):
                top_sum += rets[order[cnt - 1 - i]]
            ex_rets[t] = (top_sum / k) - (all_sum / all_cnt)
        return ex_rets

    w_long = np.zeros(N, dtype=np.float64)
    w_bench = np.zeros(N, dtype=np.float64)
    has_pos = False
    has_bench = False

    for t in range(T):
        if (t % step) == 0:
            for j in range(N):
                w_long[j] = 0.0
                w_bench[j] = 0.0
            has_pos = False
            has_bench = False

            cnt = 0
            all_cnt = 0
            for j in range(N):
                if elig_mat is not None and not elig_mat[t, j]:
                    continue
                r = fwd_ret_mat[t, j]
                if not math.isnan(r):
                    all_cnt += 1
                    s = signal_mat[t, j]
                    if not math.isnan(s):
                        vals[cnt] = s
                        aidx[cnt] = j
                        cnt += 1

            if all_cnt > 0:
                inv_b = 1.0 / all_cnt
                for j in range(N):
                    if (elig_mat is None or elig_mat[t, j]) and not math.isnan(fwd_ret_mat[t, j]):
                        w_bench[j] = inv_b
                has_bench = True

            if cnt >= 5:
                k = max(1, int(cnt * top_frac))
                order = np.argsort(vals[:cnt])
                inv_k = 1.0 / k
                for i in range(k):
                    w_long[aidx[order[cnt - 1 - i]]] = inv_k
                has_pos = True

        # Evaluate & drift benchmark holdings on the same rebalance schedule as Gate 2
        bench_valid = False
        bench_ret = 0.0
        if has_bench:
            b_wsum = 0.0
            b_rsum = 0.0
            for j in range(N):
                r = fwd_ret_mat[t, j]
                wb = w_bench[j]
                if not math.isnan(r) and wb > 0.0:
                    b_wsum += wb
                    b_rsum += wb * r
            if b_wsum > 1e-12:
                bench_ret = b_rsum / b_wsum
                bench_valid = True
                new_b_sum = 0.0
                for j in range(N):
                    r = fwd_ret_mat[t, j]
                    if not math.isnan(r) and w_bench[j] > 0.0:
                        gross = 1.0 + r
                        gross = max(gross, 0.0)
                        w_bench[j] = w_bench[j] * gross
                        new_b_sum += w_bench[j]
                    else:
                        w_bench[j] = 0.0
                if new_b_sum > 1e-12:
                    for j in range(N):
                        w_bench[j] /= new_b_sum
                else:
                    for j in range(N):
                        w_bench[j] = 0.0
                    has_bench = False
            else:
                for j in range(N):
                    w_bench[j] = 0.0
                has_bench = False

        # Evaluate & drift long-leg holdings
        long_valid = False
        long_ret = 0.0
        if has_pos:
            l_wsum = 0.0
            l_rsum = 0.0
            for j in range(N):
                r = fwd_ret_mat[t, j]
                wl = w_long[j]
                if not math.isnan(r) and wl > 0.0:
                    l_wsum += wl
                    l_rsum += wl * r
            if l_wsum > 1e-12:
                long_ret = l_rsum / l_wsum
                long_valid = True
                new_l_sum = 0.0
                for j in range(N):
                    r = fwd_ret_mat[t, j]
                    if not math.isnan(r) and w_long[j] > 0.0:
                        gross = 1.0 + r
                        gross = max(gross, 0.0)
                        w_long[j] = w_long[j] * gross
                        new_l_sum += w_long[j]
                    else:
                        w_long[j] = 0.0
                if new_l_sum > 1e-12:
                    for j in range(N):
                        w_long[j] /= new_l_sum
                else:
                    for j in range(N):
                        w_long[j] = 0.0
                    has_pos = False
            else:
                for j in range(N):
                    w_long[j] = 0.0
                has_pos = False

        if long_valid and bench_valid:
            ex_rets[t] = long_ret - bench_ret
        else:
            ex_rets[t] = 0.0

    return ex_rets
