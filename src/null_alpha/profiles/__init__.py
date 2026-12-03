"""Pluggable MarketProfile adapters and registry."""

from __future__ import annotations

from null_alpha.profiles.base import (
    CostModelSpec,
    ExecutionRuleSpec,
    MarketProfile,
    PrimaryPerspective,
)
from null_alpha.profiles.cn_a_mainboard import (
    EXCLUDED_PREFIXES,
    MAINBOARD_BOARDS,
    MAINBOARD_PREFIXES,
    CNAMainboardProfile,
)
from null_alpha.profiles.stubs import CryptoPerpProfile, USEquityProfile

__all__ = [
    "EXCLUDED_PREFIXES",
    "MAINBOARD_BOARDS",
    "MAINBOARD_PREFIXES",
    "MARKET_PROFILES",
    "CNAMainboardProfile",
    "CostModelSpec",
    "CryptoPerpProfile",
    "ExecutionRuleSpec",
    "MarketProfile",
    "PrimaryPerspective",
    "USEquityProfile",
    "get_market_profile",
]

MARKET_PROFILES: dict[str, MarketProfile] = {
    "cn_a_mainboard": CNAMainboardProfile(),
    "us_equity": USEquityProfile(),
    "crypto_perp": CryptoPerpProfile(),
}


def get_market_profile(profile_id: str = "cn_a_mainboard") -> MarketProfile:
    """Resolve a registered MarketProfile by identifier."""
    if profile_id not in MARKET_PROFILES:
        raise KeyError(f"Unknown market profile {profile_id!r}; available: {sorted(MARKET_PROFILES)}")
    return MARKET_PROFILES[profile_id]
