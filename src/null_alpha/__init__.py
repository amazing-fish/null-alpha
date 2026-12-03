"""null-alpha: Cross-sectional multi-factor falsification and backtesting laboratory."""

from __future__ import annotations

from null_alpha.contracts import AuditReport, GateThresholds, TrialLedger
from null_alpha.pipeline import PipelineConfig, run_falsification_pipeline
from null_alpha.pit import (
    FactorSpec,
    PITPanelView,
    PITSnapshot,
    SyntheticConfig,
    build_snapshot,
    generate_synthetic_snapshot,
    load_snapshot,
)
from null_alpha.profiles import (
    MARKET_PROFILES,
    CNAMainboardProfile,
    CryptoPerpProfile,
    MarketProfile,
    USEquityProfile,
    get_market_profile,
)
from null_alpha.report import render_audit_html, write_audit_html
from null_alpha.zoo import GOLDEN_ZOO, get_golden_factor

__version__ = "0.1.0"

__all__ = [
    "GOLDEN_ZOO",
    "MARKET_PROFILES",
    "AuditReport",
    "CNAMainboardProfile",
    "CryptoPerpProfile",
    "FactorSpec",
    "GateThresholds",
    "MarketProfile",
    "PITPanelView",
    "PITSnapshot",
    "PipelineConfig",
    "SyntheticConfig",
    "TrialLedger",
    "USEquityProfile",
    "__version__",
    "build_snapshot",
    "generate_synthetic_snapshot",
    "get_golden_factor",
    "get_market_profile",
    "load_snapshot",
    "render_audit_html",
    "run_falsification_pipeline",
    "write_audit_html",
]
