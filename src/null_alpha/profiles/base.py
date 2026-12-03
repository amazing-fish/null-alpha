"""Market-agnostic MarketProfile protocol separating Kernel from market-specific rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

import numpy as np
import polars as pl

__all__ = [
    "CostModelSpec",
    "ExecutionRuleSpec",
    "MarketProfile",
    "PrimaryPerspective",
]

PrimaryPerspective = Literal["long_only_excess", "long_short"]


@dataclass(frozen=True)
class CostModelSpec:
    """Explicit fee, short-borrow/funding, and square-root ADV market impact parameters."""

    commission_bps: float = 3.0
    sell_tax_bps: float = 5.0  # e.g. China A-share 0.05% sell stamp duty
    borrow_fee_bps_ann: float = 0.0  # US equity short-borrow extension hook
    funding_rate_col: str | None = None  # Crypto perpetual funding-rate extension hook
    impact_coeff: float = 0.15
    portfolio_notional: float = 10_000_000.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionRuleSpec:
    """Market settlement, price-limit, shorting, and primary return perspective rules."""

    settlement_lag_days: int = 1  # T+1 -> 1; T+0 -> 0
    enforce_price_limits: bool = True
    default_limit_pct: float | None = 0.10
    shorting_allowed: bool = False
    primary_perspective: PrimaryPerspective = "long_only_excess"
    price_limit_eps: float = 1e-6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MarketProfile(Protocol):
    """Pluggable market adapter protocol consumed by the market-agnostic Kernel."""

    @property
    def profile_id(self) -> str: ...
    @property
    def display_name(self) -> str: ...
    @property
    def annualization_days(self) -> float: ...
    @property
    def cost_model(self) -> CostModelSpec: ...
    @property
    def execution_rule(self) -> ExecutionRuleSpec: ...
    @property
    def style_columns(self) -> tuple[str, ...]: ...
    @property
    def industry_col(self) -> str | None: ...

    def filter_universe_expr(self) -> pl.Expr:
        """Polars expression defining structural market universe membership (keeps delisted)."""
        ...

    def filter_tradable_pit_expr(self) -> pl.Expr:
        """Polars expression defining daily PIT tradable eligibility (e.g. non-ST, non-IPO)."""
        ...

    def can_buy_mask(
        self,
        raw_exec: np.ndarray,
        limit_up: np.ndarray,
        is_susp: np.ndarray,
        alive: np.ndarray,
    ) -> np.ndarray:
        """Boolean mask of assets eligible for buy fills at unadjusted execution price."""
        ...

    def can_sell_mask(
        self,
        raw_exec: np.ndarray,
        limit_down: np.ndarray,
        is_susp: np.ndarray,
        alive: np.ndarray,
    ) -> np.ndarray:
        """Boolean mask of assets eligible for sell fills at unadjusted execution price."""
        ...

    def to_dict(self) -> dict[str, Any]: ...
