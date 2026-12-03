"""Built-in factor zoos (Golden Calibration + A-share Price-Volume) and dynamic plugin loader."""

from __future__ import annotations

from null_alpha.zoo.classic import (
    GOLDEN_ZOO,
    amihud_factor_fn,
    get_golden_factor,
    ivol_factor_fn,
    rev21_factor_fn,
)
from null_alpha.zoo.loader import (
    ALL_BUILTIN_ZOO,
    FACTOR_GROUPS,
    resolve_factor_list,
    resolve_factor_spec,
)
from null_alpha.zoo.price_volume import (
    PRICE_VOLUME_ZOO,
    amp20_factor_fn,
    get_price_volume_factor,
    intraday_rev20_factor_fn,
    overnight_rev20_factor_fn,
    pv_corr20_factor_fn,
    skew20_factor_fn,
    vol_shock20_factor_fn,
)

__all__ = [
    "ALL_BUILTIN_ZOO",
    "FACTOR_GROUPS",
    "GOLDEN_ZOO",
    "PRICE_VOLUME_ZOO",
    "amihud_factor_fn",
    "amp20_factor_fn",
    "get_golden_factor",
    "get_price_volume_factor",
    "intraday_rev20_factor_fn",
    "ivol_factor_fn",
    "overnight_rev20_factor_fn",
    "pv_corr20_factor_fn",
    "resolve_factor_list",
    "resolve_factor_spec",
    "rev21_factor_fn",
    "skew20_factor_fn",
    "vol_shock20_factor_fn",
]
