"""Reserved MarketProfile extension stubs for US equities and crypto perpetuals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from null_alpha.profiles.base import CostModelSpec, ExecutionRuleSpec

__all__ = ["CryptoPerpProfile", "USEquityProfile"]


@dataclass(frozen=True)
class USEquityProfile:
    """Extension stub for US equities (T+0, no daily price limits, short borrow fee)."""

    profile_id: str = "us_equity"
    display_name: str = "US Equities (Stub)"
    annualization_days: float = 252.0
    cost_model: CostModelSpec = field(
        default_factory=lambda: CostModelSpec(
            commission_bps=1.0,
            sell_tax_bps=0.0,
            borrow_fee_bps_ann=30.0,
            funding_rate_col=None,
            impact_coeff=0.10,
            portfolio_notional=10_000_000.0,
        )
    )
    execution_rule: ExecutionRuleSpec = field(
        default_factory=lambda: ExecutionRuleSpec(
            settlement_lag_days=0,
            enforce_price_limits=False,
            default_limit_pct=None,
            shorting_allowed=True,
            primary_perspective="long_short",
        )
    )
    style_columns: tuple[str, ...] = (
        "size",
        "beta",
        "momentum",
        "resid_vol",
        "total_vol",
        "liquidity",
    )
    industry_col: str | None = "industry_l1"

    def filter_universe_expr(self) -> pl.Expr:
        return pl.lit(True)

    def filter_tradable_pit_expr(self) -> pl.Expr:
        return ~pl.col("is_suspended")

    def can_buy_mask(
        self, raw_exec: np.ndarray, limit_up: np.ndarray, is_susp: np.ndarray, alive: np.ndarray
    ) -> np.ndarray:
        return alive & (~is_susp) & np.isfinite(raw_exec) & (raw_exec > 0.0)

    def can_sell_mask(
        self, raw_exec: np.ndarray, limit_down: np.ndarray, is_susp: np.ndarray, alive: np.ndarray
    ) -> np.ndarray:
        return alive & (~is_susp) & np.isfinite(raw_exec) & (raw_exec > 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "annualization_days": self.annualization_days,
            "cost_model": self.cost_model.to_dict(),
            "execution_rule": self.execution_rule.to_dict(),
            "style_columns": list(self.style_columns),
            "industry_col": self.industry_col,
        }


@dataclass(frozen=True)
class CryptoPerpProfile:
    """Extension stub for crypto perpetual futures (365d, T+0, funding rate, no industry dummies)."""

    profile_id: str = "crypto_perp"
    display_name: str = "Crypto Perpetuals (Stub)"
    annualization_days: float = 365.0
    cost_model: CostModelSpec = field(
        default_factory=lambda: CostModelSpec(
            commission_bps=4.0,
            sell_tax_bps=0.0,
            borrow_fee_bps_ann=0.0,
            funding_rate_col="funding_rate",
            impact_coeff=0.20,
            portfolio_notional=1_000_000.0,
        )
    )
    execution_rule: ExecutionRuleSpec = field(
        default_factory=lambda: ExecutionRuleSpec(
            settlement_lag_days=0,
            enforce_price_limits=False,
            default_limit_pct=None,
            shorting_allowed=True,
            primary_perspective="long_short",
        )
    )
    style_columns: tuple[str, ...] = ("size", "beta", "momentum", "total_vol", "liquidity")
    industry_col: str | None = None

    def filter_universe_expr(self) -> pl.Expr:
        return pl.lit(True)

    def filter_tradable_pit_expr(self) -> pl.Expr:
        return ~pl.col("is_suspended")

    def can_buy_mask(
        self, raw_exec: np.ndarray, limit_up: np.ndarray, is_susp: np.ndarray, alive: np.ndarray
    ) -> np.ndarray:
        return alive & (~is_susp) & np.isfinite(raw_exec) & (raw_exec > 0.0)

    def can_sell_mask(
        self, raw_exec: np.ndarray, limit_down: np.ndarray, is_susp: np.ndarray, alive: np.ndarray
    ) -> np.ndarray:
        return alive & (~is_susp) & np.isfinite(raw_exec) & (raw_exec > 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "annualization_days": self.annualization_days,
            "cost_model": self.cost_model.to_dict(),
            "execution_rule": self.execution_rule.to_dict(),
            "style_columns": list(self.style_columns),
            "industry_col": self.industry_col,
        }
