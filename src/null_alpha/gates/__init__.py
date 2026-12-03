"""Four-stage fail-fast falsification gates."""

from __future__ import annotations

from null_alpha.gates.gate1_hygiene import (
    CausalCheckResult,
    Gate1Artifacts,
    check_causal_invariance,
    run_gate1_hygiene,
)
from null_alpha.gates.gate2_execution import (
    ConcentrationSummary,
    ExecutionConfig,
    Gate2Artifacts,
    LegSimulationResult,
    compute_extopn_concentration,
    run_gate2_execution,
)
from null_alpha.gates.gate3_falsify import (
    Ablation2DResult,
    Gate3Config,
    run_2d_parameter_ablation,
    run_gate3_falsify,
)
from null_alpha.gates.gate4_oos import run_gate4_oos_audit

__all__ = [
    "Ablation2DResult",
    "CausalCheckResult",
    "ConcentrationSummary",
    "ExecutionConfig",
    "Gate1Artifacts",
    "Gate2Artifacts",
    "Gate3Config",
    "LegSimulationResult",
    "check_causal_invariance",
    "compute_extopn_concentration",
    "run_2d_parameter_ablation",
    "run_gate1_hygiene",
    "run_gate2_execution",
    "run_gate3_falsify",
    "run_gate4_oos_audit",
]
