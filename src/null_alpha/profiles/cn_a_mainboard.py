"""Stage 1 MarketProfile: China A-share Shanghai/Shenzhen Mainboard (cn_a_mainboard)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from null_alpha.profiles.base import CostModelSpec, ExecutionRuleSpec

__all__ = [
    "EXCLUDED_PREFIXES",
    "MAINBOARD_BOARDS",
    "MAINBOARD_PREFIXES",
    "CNAMainboardProfile",
]

MAINBOARD_BOARDS: tuple[str, ...] = ("MAIN_SH", "MAIN_SZ")
MAINBOARD_PREFIXES: tuple[str, ...] = ("600", "601", "603", "605", "000", "001", "002", "003")
# Explicitly excluded: ChiNext (300/301), STAR (688/689), BSE (43/83/87/92)
EXCLUDED_PREFIXES: tuple[str, ...] = ("300", "301", "688", "689", "43", "83", "87", "92")


@dataclass(frozen=True)
class CNAMainboardProfile:
    """Shanghai/Shenzhen Mainboard ordinary A-share profile.

    - Universe: MAIN_SH / MAIN_SZ (including delisted mainboard stocks); strictly excludes
      ChiNext (300/301), STAR (688/689), and BSE (43/83/87/92).
    - Daily PIT tradable filter: excludes ST/*ST, suspended stocks, and IPOs with
      ``listed_trading_days < min_listed_trading_days`` (default 60).
    - Execution: strict T+1, unified +/-10% price limits checked strictly on unadjusted prices,
      bilateral commission + 0.05% sell stamp duty + sqrt-ADV impact.
    - Primary decision perspective: Long-Only Excess over tradable mainboard benchmark.
    """

    profile_id: str = "cn_a_mainboard"
    display_name: str = "China A-Share Mainboard (SH/SZ)"
    annualization_days: float = 252.0
    min_listed_trading_days: int = 60
    cost_model: CostModelSpec = field(
        default_factory=lambda: CostModelSpec(
            commission_bps=3.0,
            sell_tax_bps=5.0,  # 0.05% sell stamp duty
            borrow_fee_bps_ann=0.0,
            funding_rate_col=None,
            impact_coeff=0.15,
            portfolio_notional=10_000_000.0,
        )
    )
    execution_rule: ExecutionRuleSpec = field(
        default_factory=lambda: ExecutionRuleSpec(
            settlement_lag_days=1,
            enforce_price_limits=True,
            default_limit_pct=0.10,
            shorting_allowed=False,
            primary_perspective="long_only_excess",
            price_limit_eps=1e-6,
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
        """Keep SH/SZ mainboard stocks (including delisted); reject ChiNext/STAR/BSE by board & code."""
        code = pl.col("asset_id").str.split(".").list.first()
        in_main_prefix = pl.any_horizontal([code.str.starts_with(p) for p in MAINBOARD_PREFIXES])
        not_excluded = ~pl.any_horizontal([code.str.starts_with(p) for p in EXCLUDED_PREFIXES])
        return pl.col("board").is_in(list(MAINBOARD_BOARDS)) & in_main_prefix & not_excluded

    def filter_tradable_pit_expr(self) -> pl.Expr:
        """Daily PIT filter removing ST/*ST, suspended stocks, and sub-60-day new listings."""
        return (
            (~pl.col("is_st"))
            & (~pl.col("is_suspended"))
            & (pl.col("listed_trading_days") >= self.min_listed_trading_days)
        )

    def can_buy_mask(
        self,
        raw_exec: np.ndarray,
        limit_up: np.ndarray,
        is_susp: np.ndarray,
        alive: np.ndarray,
    ) -> np.ndarray:
        """Unadjusted price check: cannot buy suspended or limit-up locked stocks."""
        tradable = alive & (~is_susp) & np.isfinite(raw_exec) & (raw_exec > 0.0)
        if not self.execution_rule.enforce_price_limits:
            return tradable
        eps = self.execution_rule.price_limit_eps
        return tradable & (~np.isfinite(limit_up) | (raw_exec < limit_up - eps))

    def can_sell_mask(
        self,
        raw_exec: np.ndarray,
        limit_down: np.ndarray,
        is_susp: np.ndarray,
        alive: np.ndarray,
    ) -> np.ndarray:
        """Unadjusted price check: cannot sell suspended or limit-down locked stocks."""
        tradable = alive & (~is_susp) & np.isfinite(raw_exec) & (raw_exec > 0.0)
        if not self.execution_rule.enforce_price_limits:
            return tradable
        eps = self.execution_rule.price_limit_eps
        return tradable & (~np.isfinite(limit_down) | (raw_exec > limit_down + eps))

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "annualization_days": self.annualization_days,
            "min_listed_trading_days": self.min_listed_trading_days,
            "cost_model": self.cost_model.to_dict(),
            "execution_rule": self.execution_rule.to_dict(),
            "style_columns": list(self.style_columns),
            "industry_col": self.industry_col,
        }
