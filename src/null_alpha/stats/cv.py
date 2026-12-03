"""CSCV / PBO (aligned to Bailey et al. 2016 & pypbo), Purged & Embargoed K-Fold, and CPCV (AFML)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

__all__ = [
    "CSCVCVResult",
    "combinatorial_purged_cv_splits",
    "compute_cscv_pbo",
    "purged_embargoed_kfold",
]


@dataclass(frozen=True)
class CSCVCVResult:
    """Combinatorially Symmetric Cross-Validation (CSCV) & Probability of Backtest Overfitting."""

    pbo: float
    prob_oos_loss: float
    n_subsets: int
    n_combinations: int
    n_strategies: int
    logit_mean: float
    logit_median: float
    is_oos_slope: float
    logits: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pbo": self.pbo,
            "prob_oos_loss": self.prob_oos_loss,
            "n_subsets": self.n_subsets,
            "n_combinations": self.n_combinations,
            "n_strategies": self.n_strategies,
            "logit_mean": self.logit_mean,
            "logit_median": self.logit_median,
            "is_oos_slope": self.is_oos_slope,
            "logits": list(self.logits),
        }


def _col_sharpe(mat: np.ndarray) -> np.ndarray:
    """Fast vectorized Sharpe proxy across columns of (T, K) return matrix."""
    means = np.mean(mat, axis=0)
    stds = np.std(mat, axis=0, ddof=1)
    return np.where(stds > 1e-12, means / stds, -1e9)


def compute_cscv_pbo(
    returns_matrix: np.ndarray,
    *,
    n_subsets: int = 10,
) -> CSCVCVResult:
    """Compute CSCV and PBO = P(lambda <= 0) following Bailey, Borwein, LdP & Zhu (2016) / pypbo.

    ``returns_matrix`` has shape ``(T, K)`` where each column is a strategy/parameter variant.
    When ``K < 2`` or ``T < n_subsets * 4``, fails closed with ``pbo = 1.0``.
    """
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"returns_matrix must be 2D (T, K), got shape {mat.shape}")
    if n_subsets < 4 or n_subsets % 2 != 0:
        raise ValueError("n_subsets must be an even integer >= 4")

    valid_rows = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid_rows]
    T, K = mat.shape
    if K < 2 or T < n_subsets * 4:
        return CSCVCVResult(
            pbo=1.0,
            prob_oos_loss=1.0,
            n_subsets=n_subsets,
            n_combinations=0,
            n_strategies=K,
            logit_mean=0.0,
            logit_median=0.0,
            is_oos_slope=0.0,
            logits=(),
        )

    # Trim oldest remainder rows so all S subsets have identical length
    block_len = T // n_subsets
    trimmed = mat[T - block_len * n_subsets :]
    blocks = [trimmed[i * block_len : (i + 1) * block_len] for i in range(n_subsets)]

    half = n_subsets // 2
    all_idx = set(range(n_subsets))
    logits: list[float] = []
    is_best_list: list[float] = []
    oos_best_list: list[float] = []
    oos_losses = 0

    for train_idx in combinations(range(n_subsets), half):
        test_idx = tuple(sorted(all_idx - set(train_idx)))
        is_mat = np.vstack([blocks[i] for i in train_idx])
        oos_mat = np.vstack([blocks[i] for i in test_idx])

        is_scores = _col_sharpe(is_mat)
        oos_scores = _col_sharpe(oos_mat)

        best_k = int(np.argmax(is_scores))
        is_best_list.append(float(is_scores[best_k]))
        oos_best_val = float(oos_scores[best_k])
        oos_best_list.append(oos_best_val)
        if oos_best_val <= 0.0:
            oos_losses += 1

        # Relative OOS rank in (0, 1): rankdata assigns 1 (worst) .. K (best)
        oos_ranks = scipy_stats.rankdata(oos_scores, method="average")
        omega_bar = float(oos_ranks[best_k]) / (K + 1.0)
        omega_bar = min(1.0 - 1e-12, max(1e-12, omega_bar))
        logits.append(math.log(omega_bar / (1.0 - omega_bar)))

    logits_arr = np.asarray(logits, dtype=np.float64)
    pbo = float(np.mean(logits_arr <= 0.0))
    prob_loss = float(oos_losses / len(logits))

    is_arr = np.asarray(is_best_list, dtype=np.float64)
    oos_arr = np.asarray(oos_best_list, dtype=np.float64)
    if float(np.std(is_arr)) > 1e-12:
        slope = float(np.polyfit(is_arr, oos_arr, 1)[0])
    else:
        slope = 0.0

    return CSCVCVResult(
        pbo=pbo,
        prob_oos_loss=prob_loss,
        n_subsets=n_subsets,
        n_combinations=len(logits),
        n_strategies=K,
        logit_mean=float(np.mean(logits_arr)),
        logit_median=float(np.median(logits_arr)),
        is_oos_slope=slope,
        logits=tuple(round(float(x), 6) for x in logits_arr),
    )


def purged_embargoed_kfold(
    n_samples: int,
    *,
    n_splits: int = 5,
    purge_gap: int = 5,
    embargo_pct: float = 0.01,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """AFML Ch. 7 Purged & Embargoed K-Fold splitter eliminating label-overlap leakage."""
    if n_splits < 2 or n_samples < n_splits * 2:
        raise ValueError("Invalid n_samples / n_splits for purged_embargoed_kfold")
    embargo = max(0, math.ceil(n_samples * embargo_pct))
    purge = max(0, int(purge_gap))
    indices = np.arange(n_samples, dtype=np.int64)
    folds = np.array_split(indices, n_splits)

    for fold in folds:
        test_start = int(fold[0])
        test_end = int(fold[-1])
        left_cut = max(0, test_start - purge)
        right_cut = min(n_samples, test_end + 1 + purge + embargo)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[left_cut:right_cut] = False
        yield indices[train_mask], fold


def combinatorial_purged_cv_splits(
    n_samples: int,
    *,
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_gap: int = 5,
    embargo_pct: float = 0.01,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """AFML Ch. 12 Combinatorial Purged Cross-Validation (CPCV) generating C(N, k) splits."""
    if n_groups < 3 or not (1 <= n_test_groups < n_groups):
        raise ValueError("Require n_groups >= 3 and 1 <= n_test_groups < n_groups")
    embargo = max(0, math.ceil(n_samples * embargo_pct))
    purge = max(0, int(purge_gap))
    indices = np.arange(n_samples, dtype=np.int64)
    groups = np.array_split(indices, n_groups)

    for test_g_ids in combinations(range(n_groups), n_test_groups):
        test_idx = np.concatenate([groups[g] for g in test_g_ids])
        train_mask = np.ones(n_samples, dtype=bool)
        for g in test_g_ids:
            g_start = int(groups[g][0])
            g_end = int(groups[g][-1])
            left_cut = max(0, g_start - purge)
            right_cut = min(n_samples, g_end + 1 + purge + embargo)
            train_mask[left_cut:right_cut] = False
        yield indices[train_mask], test_idx
