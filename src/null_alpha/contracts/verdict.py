"""Gate status, pragmatic screening vs strict threshold profiles, and verdict contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

__all__ = [
    "GateCheck",
    "GateProfile",
    "GateResult",
    "GateStatus",
    "GateThresholds",
    "aggregate_status",
]

GateStatus = Literal["PASS", "WARN", "REJECT"]
GateProfile = Literal["screening", "strict"]


def aggregate_status(statuses: list[GateStatus] | tuple[GateStatus, ...]) -> GateStatus:
    """Fail-closed status aggregation: any REJECT -> REJECT; else any WARN -> WARN; else PASS."""
    if any(s == "REJECT" for s in statuses):
        return "REJECT"
    if any(s == "WARN" for s in statuses):
        return "WARN"
    return "PASS"


@dataclass(frozen=True)
class GateCheck:
    """Single named falsification check with observed value, threshold, and verdict."""

    name: str
    status: GateStatus
    value: float | int | bool | str | None
    threshold: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateResult:
    """Structured output for one gate in the 4-stage pipeline."""

    gate_id: str
    status: GateStatus
    checks: tuple[GateCheck, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "status": self.status,
            "checks": [c.to_dict() for c in self.checks],
            "metrics": self.metrics,
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class GateThresholds:
    """Configurable thresholds supporting fast 'screening' (default) and 'strict' profiles.

    In 'screening' mode, only fatal pseudo-alpha flaws (causal leakage, pure style disguise,
    no statistical edge, negative net return, severe overfitting) trigger REJECT; secondary
    imperfections (e.g. slight non-monotonicity or concentration) emit WARN so ordinary valid
    factors are not killed prematurely.
    """

    profile: GateProfile = "screening"

    # Gate 1: Causal hygiene & fast screening
    g1_causal_tol: float = 1e-12
    g1_raw_tstat_reject: float = 1.65
    g1_raw_tstat_pass: float = 1.96
    g1_ortho_tstat_reject: float = 1.65
    g1_ortho_tstat_pass: float = 1.96
    g1_monotonicity_warn: float = 0.70
    g1_monotonicity_hard_reject: bool = False  # WARN by default; True in strict mode
    g1_min_coverage: float = 0.50

    # Gate 2: Execution & cost attribution (evaluated on profile.primary_perspective)
    g2_min_primary_sharpe_reject: float = 0.0
    g2_min_primary_sharpe_pass: float = 0.50
    g2_extopn_hard_reject: bool = False  # WARN if ExTopN turns negative in screening; True in strict
    g2_max_topn_share_warn: float = 0.50

    # Gate 3: Statistical falsification
    g3_perm_pvalue_reject: float = 0.05
    g3_spa_pvalue_reject: float = 0.10
    g3_spa_pvalue_pass: float = 0.05
    g3_pbo_reject: float = 0.50
    g3_pbo_warn: float = 0.35
    g3_dsr_reject: float = 0.50
    g3_dsr_pass: float = 0.90
    g3_plateau_survival_reject: float = 0.25  # catches single-point needle overfitting
    g3_plateau_survival_pass: float = 0.50

    # Gate 4: OOS decay audit
    g4_oos_decay_ratio_reject: float = 0.20
    g4_oos_decay_ratio_pass: float = 0.50
    g4_require_oos_same_sign: bool = True

    @classmethod
    def for_profile(cls, profile: GateProfile = "screening") -> GateThresholds:
        if profile == "screening":
            return cls(profile="screening")
        if profile == "strict":
            return cls(
                profile="strict",
                g1_raw_tstat_reject=1.96,
                g1_raw_tstat_pass=2.50,
                g1_ortho_tstat_reject=1.96,
                g1_ortho_tstat_pass=2.50,
                g1_monotonicity_warn=0.80,
                g1_monotonicity_hard_reject=True,
                g2_min_primary_sharpe_reject=0.30,
                g2_min_primary_sharpe_pass=0.80,
                g2_extopn_hard_reject=True,
                g2_max_topn_share_warn=0.35,
                g3_perm_pvalue_reject=0.05,
                g3_spa_pvalue_reject=0.05,
                g3_spa_pvalue_pass=0.05,
                g3_pbo_reject=0.30,
                g3_pbo_warn=0.20,
                g3_dsr_reject=0.95,
                g3_dsr_pass=0.95,
                g3_plateau_survival_reject=0.50,
                g3_plateau_survival_pass=0.65,
                g4_oos_decay_ratio_reject=0.50,
                g4_oos_decay_ratio_pass=0.65,
                g4_require_oos_same_sign=True,
            )
        raise ValueError(f"Unknown gate profile: {profile!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
