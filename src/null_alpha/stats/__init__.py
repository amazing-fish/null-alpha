"""Statistical inference, multiple-testing, cross-validation, and Numba kernels."""

from __future__ import annotations

from null_alpha.stats.cv import (
    CSCVCVResult,
    combinatorial_purged_cv_splits,
    compute_cscv_pbo,
    purged_embargoed_kfold,
)
from null_alpha.stats.hac import HACSummary, newey_west_summary, recommended_nw_lags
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
    mad_winsorize_array,
    neutralize_factor_panel,
)

__all__ = [
    "STYLE_COLUMNS",
    "CSCVCVResult",
    "DSRResult",
    "HACSummary",
    "SPAResult",
    "combinatorial_purged_cv_splits",
    "compute_cscv_pbo",
    "compute_deflated_sharpe_ratio",
    "compute_pit_style_exposures",
    "mad_winsorize_array",
    "neutralize_factor_panel",
    "newey_west_summary",
    "numba_block_signflip_permutation",
    "numba_cs_permutation_test",
    "numba_fast_quantile_excess_returns",
    "numba_fast_quantile_ls_returns",
    "purged_embargoed_kfold",
    "recommended_nw_lags",
    "run_hansen_spa",
    "stationary_bootstrap_sharpe_ci",
]
