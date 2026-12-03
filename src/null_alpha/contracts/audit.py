"""Immutable AuditReport contract serialized deterministically to audit.json."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from null_alpha.contracts.canonical import canonical_json, canonical_sha256
from null_alpha.contracts.verdict import GateResult, GateStatus, GateThresholds

__all__ = ["AUDIT_SCHEMA_VERSION", "AuditReport"]

AUDIT_SCHEMA_VERSION = "null_alpha.audit.v1"


@dataclass(frozen=True)
class AuditReport:
    """Deterministic fact artifact produced by the falsification pipeline."""

    factor_name: str
    factor_params: dict[str, Any]
    snapshot_id: str
    manifest_sha256: str
    overall_status: GateStatus
    thresholds: GateThresholds
    gates: tuple[GateResult, ...]
    market_profile_id: str = "cn_a_mainboard"
    primary_perspective: str = "long_only_excess"
    stopped_early: bool = False
    stopped_at_gate: str | None = None
    trial_count_m: int = 1
    schema_version: str = AUDIT_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        rejection_reasons: list[str] = []
        for gate in self.gates:
            rejection_reasons.extend(gate.rejection_reasons)
        return {
            "schema_version": self.schema_version,
            "market_profile_id": self.market_profile_id,
            "primary_perspective": self.primary_perspective,
            "factor_name": self.factor_name,
            "factor_params": self.factor_params,
            "snapshot_id": self.snapshot_id,
            "manifest_sha256": self.manifest_sha256,
            "overall_status": self.overall_status,
            "stopped_early": self.stopped_early,
            "stopped_at_gate": self.stopped_at_gate,
            "trial_count_m": self.trial_count_m,
            "rejection_reasons": rejection_reasons,
            "thresholds": self.thresholds.to_dict(),
            "gates": {g.gate_id: g.to_dict() for g in self.gates},
            "metadata": self.metadata,
        }

    def to_canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    def digest_sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def write_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_canonical_json() + "\n", encoding="utf-8")
        return path
