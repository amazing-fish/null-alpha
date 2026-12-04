"""Four-stage serial Fail-Fast falsification pipeline orchestrator decoupled via MarketProfile."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from null_alpha.contracts.audit import AuditReport
from null_alpha.contracts.trial_ledger import TrialLedger
from null_alpha.contracts.verdict import (
    GateProfile,
    GateResult,
    GateThresholds,
    aggregate_status,
)
from null_alpha.gates.gate1_hygiene import run_gate1_hygiene
from null_alpha.gates.gate2_execution import ExecutionConfig, run_gate2_execution
from null_alpha.gates.gate3_falsify import Gate3Config, run_gate3_falsify
from null_alpha.gates.gate4_oos import run_gate4_oos_audit
from null_alpha.pit.snapshot import PITSnapshot
from null_alpha.pit.view import FactorSpec
from null_alpha.profiles import get_market_profile
from null_alpha.profiles.base import MarketProfile

__all__ = ["PipelineConfig", "run_falsification_pipeline"]


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the 4-stage serial falsification pipeline."""

    market_profile_id: str = "cn_a_mainboard"
    profile: GateProfile = "screening"
    thresholds: GateThresholds | None = None
    horizons: tuple[int, ...] = (1, 5, 10, 21, 63)
    primary_horizon: int = 1
    n_quantiles: int = 5
    exec_config: ExecutionConfig | None = None
    gate3_config: Gate3Config = field(default_factory=Gate3Config)
    fail_fast: bool = True
    run_gate3: bool = True
    run_gate4: bool = True
    record_trial: bool = True


def run_falsification_pipeline(
    snapshot: PITSnapshot,
    factor: FactorSpec,
    *,
    config: PipelineConfig | None = None,
    market_profile: MarketProfile | None = None,
    trial_ledger_path: Path | None = None,
) -> AuditReport:
    """Run Gate 1 -> Gate 2 -> Gate 3 -> Gate 4 in fail-fast order under a MarketProfile."""
    cfg = config or PipelineConfig()
    m_profile = market_profile or get_market_profile(cfg.market_profile_id)
    thresholds = cfg.thresholds or GateThresholds.for_profile(cfg.profile)
    exec_cfg = cfg.exec_config or ExecutionConfig.from_profile(m_profile, n_quantiles=cfg.n_quantiles)
    ledger = TrialLedger(trial_ledger_path) if trial_ledger_path is not None else None

    gates: list[GateResult] = []
    stopped_early = False
    stopped_at: str | None = None
    is_sharpe_for_ledger = 0.0
    is_returns_for_ledger = None

    # Gate 1: Causal Hygiene & Fast Screening (IS only, filtered by MarketProfile)
    g1 = run_gate1_hygiene(
        snapshot,
        factor,
        as_of_end=snapshot.is_end_date,
        horizons=cfg.horizons,
        primary_horizon=cfg.primary_horizon,
        n_quantiles=cfg.n_quantiles,
        market_profile=m_profile,
        thresholds=thresholds,
    )
    gates.append(g1.result)

    if cfg.fail_fast and g1.result.status == "REJECT":
        stopped_early = True
        stopped_at = g1.result.gate_id
    else:
        # Gate 2: Realistic Execution & Cost Attribution (IS only)
        g2 = run_gate2_execution(
            snapshot,
            g1.normalized_panel,
            as_of_end=snapshot.is_end_date,
            config=exec_cfg,
            market_profile=m_profile,
            thresholds=thresholds,
        )
        gates.append(g2.result)
        is_sharpe_for_ledger = float(g2.result.metrics["primary_net"]["sharpe"])
        is_returns_for_ledger = g2.primary_net_returns[1:]

        if cfg.fail_fast and g2.result.status == "REJECT":
            stopped_early = True
            stopped_at = g2.result.gate_id
        else:
            # Gate 3: High-compute Statistical Falsification (IS only, primary perspective)
            if cfg.run_gate3:
                g3 = run_gate3_falsify(
                    snapshot,
                    factor,
                    g1.normalized_panel,
                    g2.primary_net_returns,
                    as_of_end=snapshot.is_end_date,
                    signal_col=exec_cfg.signal_col,
                    rebalance_freq=exec_cfg.rebalance_freq,
                    trial_ledger=ledger,
                    market_profile=m_profile,
                    config=cfg.gate3_config,
                    thresholds=thresholds,
                )
                gates.append(g3)
                if cfg.fail_fast and g3.status == "REJECT":
                    stopped_early = True
                    stopped_at = g3.gate_id

            # Gate 4: OOS Lockbox Decay Audit
            if not stopped_early and cfg.run_gate4:
                g4 = run_gate4_oos_audit(
                    snapshot,
                    factor,
                    primary_horizon=cfg.primary_horizon,
                    exec_config=exec_cfg,
                    market_profile=m_profile,
                    thresholds=thresholds,
                )
                gates.append(g4)

    overall = aggregate_status([g.status for g in gates])
    last_gate_id = gates[-1].gate_id

    trial_count_m = 1
    if ledger is not None:
        if cfg.record_trial:
            ledger.append(
                factor_name=factor.name,
                factor_params=dict(factor.params),
                snapshot_sha256=snapshot.manifest_sha256,
                gate_reached=last_gate_id,
                status=overall,
                is_sharpe=is_sharpe_for_ledger,
                is_returns=is_returns_for_ledger,
            )
        trial_count_m = max(1, len(ledger.snapshot_trials(snapshot.manifest_sha256)))

    meta: dict[str, Any] = {
        "description": factor.description,
        "gate_profile": thresholds.profile,
        "market_profile": m_profile.to_dict(),
        "fail_fast": cfg.fail_fast,
        "is_end_date": snapshot.is_end_date.isoformat(),
        "oos_lockbox_start": (
            snapshot.oos_lockbox_start.isoformat() if snapshot.oos_lockbox_start else None
        ),
    }

    return AuditReport(
        factor_name=factor.name,
        factor_params=dict(factor.params),
        snapshot_id=snapshot.snapshot_id,
        manifest_sha256=snapshot.manifest_sha256,
        overall_status=overall,
        thresholds=thresholds,
        gates=tuple(gates),
        market_profile_id=m_profile.profile_id,
        primary_perspective=m_profile.execution_rule.primary_perspective,
        stopped_early=stopped_early,
        stopped_at_gate=stopped_at,
        trial_count_m=trial_count_m,
        metadata=meta,
    )
