"""Multi-factor batch trial runner producing per-factor audits and a canonical comparison summary."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from null_alpha.contracts.audit import AuditReport
from null_alpha.contracts.canonical import canonical_json, canonical_sha256, sanitize_json
from null_alpha.pipeline import PipelineConfig, run_falsification_pipeline
from null_alpha.pit.snapshot import PITSnapshot
from null_alpha.pit.view import FactorSpec
from null_alpha.profiles.base import MarketProfile
from null_alpha.report.html_renderer import write_audit_html

__all__ = [
    "BatchAuditSummary",
    "BatchFactorRow",
    "run_batch_audit",
]

_STATUS_RANK = {"PASS": 0, "WARN": 1, "REJECT": 2}


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned.strip("._") or "factor"


def _extract_row(
    report: AuditReport,
    *,
    json_relpath: str,
    html_relpath: str | None,
) -> BatchFactorRow:
    gate_map = {g.gate_id: g for g in report.gates}
    g1 = gate_map.get("gate1_hygiene")
    g2 = gate_map.get("gate2_execution")
    g3 = gate_map.get("gate3_falsify")
    g4 = gate_map.get("gate4_oos_decay")

    raw_ic_t: float | None = None
    ortho_ic: float | None = None
    ortho_ic_t: float | None = None
    monotonicity: float | None = None
    if g1 is not None:
        h_key = str(g1.metrics.get("primary_horizon", 1))
        raw_h = g1.metrics.get("ic_decay_raw", {}).get(h_key, {})
        ort_h = g1.metrics.get("ic_decay_ortho", {}).get(h_key, {})
        raw_ic_t = raw_h.get("t_stat")
        ortho_ic = ort_h.get("mean")
        ortho_ic_t = ort_h.get("t_stat")
        monotonicity = g1.metrics.get("quantiles_ortho", {}).get("monotonicity_spearman")

    lo_sharpe: float | None = None
    lo_ann_ret: float | None = None
    ls_sharpe: float | None = None
    turnover: float | None = None
    extopn_dates_pnl: float | None = None
    if g2 is not None:
        lo_m = g2.metrics.get("primary_net", {})
        ls_m = g2.metrics.get("long_short_net", {})
        lo_sharpe = lo_m.get("sharpe")
        lo_ann_ret = lo_m.get("ann_return")
        ls_sharpe = ls_m.get("sharpe")
        turnover = g2.metrics.get("avg_one_way_turnover")
        extopn_dates_pnl = g2.metrics.get("extopn_dates", {}).get("pnl_excluding_top_n")

    perm_p: float | None = None
    plateau_rate: float | None = None
    pbo: float | None = None
    spa_p: float | None = None
    dsr: float | None = None
    if g3 is not None:
        perm_p = g3.metrics.get("permutation", {}).get("cs_pvalue")
        plateau_rate = g3.metrics.get("ablation_2d", {}).get("plateau_survival_rate")
        pbo = g3.metrics.get("cscv_pbo", {}).get("pbo")
        spa_p = g3.metrics.get("spa", {}).get("pvalue_target_model")
        dsr = g3.metrics.get("dsr", {}).get("dsr")

    oos_ic_ret: float | None = None
    oos_sharpe: float | None = None
    if g4 is not None and not g4.metrics.get("skipped", False):
        oos_ic_ret = g4.metrics.get("ic_retention_ratio_ortho")
        oos_sharpe = g4.metrics.get("primary_net_oos", {}).get("sharpe")

    reasons: list[str] = []
    for gate in report.gates:
        for r in gate.rejection_reasons:
            reasons.append(f"[{gate.gate_id}] {r}")
    if not reasons:
        for gate in report.gates:
            for c in gate.checks:
                if c.status == "WARN":
                    reasons.append(f"[{gate.gate_id}] WARN {c.name}: {c.reason}")

    return BatchFactorRow(
        factor_name=report.factor_name,
        description=str(report.metadata.get("description", "")),
        overall_status=report.overall_status,
        stopped_at_gate=report.stopped_at_gate,
        gate_statuses={g.gate_id: g.status for g in report.gates},
        raw_ic_t=raw_ic_t,
        ortho_ic=ortho_ic,
        ortho_ic_t=ortho_ic_t,
        monotonicity=monotonicity,
        primary_net_sharpe=lo_sharpe,
        primary_net_ann_return=lo_ann_ret,
        long_short_net_sharpe=ls_sharpe,
        avg_one_way_turnover=turnover,
        extopn_dates_pnl=extopn_dates_pnl,
        perm_p_value=perm_p,
        plateau_survival=plateau_rate,
        pbo=pbo,
        spa_p_value=spa_p,
        dsr=dsr,
        oos_ic_retention=oos_ic_ret,
        oos_primary_sharpe=oos_sharpe,
        trial_count_m=report.trial_count_m,
        primary_reason=reasons[0] if reasons else "All gates passed",
        audit_digest=report.digest_sha256(),
        json_relpath=json_relpath,
        html_relpath=html_relpath,
    )


@dataclass(frozen=True)
class BatchFactorRow:
    """Compact cross-factor comparison row derived strictly from one factor's AuditReport."""

    factor_name: str
    description: str
    overall_status: str
    stopped_at_gate: str | None
    gate_statuses: dict[str, str]
    raw_ic_t: float | None
    ortho_ic: float | None
    ortho_ic_t: float | None
    monotonicity: float | None
    primary_net_sharpe: float | None
    primary_net_ann_return: float | None
    long_short_net_sharpe: float | None
    avg_one_way_turnover: float | None
    extopn_dates_pnl: float | None
    perm_p_value: float | None
    plateau_survival: float | None
    pbo: float | None
    spa_p_value: float | None
    dsr: float | None
    oos_ic_retention: float | None
    oos_primary_sharpe: float | None
    trial_count_m: int
    primary_reason: str
    audit_digest: str
    json_relpath: str
    html_relpath: str | None

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(
            {
                "factor_name": self.factor_name,
                "description": self.description,
                "overall_status": self.overall_status,
                "stopped_at_gate": self.stopped_at_gate,
                "gate_statuses": self.gate_statuses,
                "raw_ic_t": self.raw_ic_t,
                "ortho_ic": self.ortho_ic,
                "ortho_ic_t": self.ortho_ic_t,
                "monotonicity": self.monotonicity,
                "primary_net_sharpe": self.primary_net_sharpe,
                "primary_net_ann_return": self.primary_net_ann_return,
                "long_short_net_sharpe": self.long_short_net_sharpe,
                "avg_one_way_turnover": self.avg_one_way_turnover,
                "extopn_dates_pnl": self.extopn_dates_pnl,
                "perm_p_value": self.perm_p_value,
                "plateau_survival": self.plateau_survival,
                "pbo": self.pbo,
                "spa_p_value": self.spa_p_value,
                "dsr": self.dsr,
                "oos_ic_retention": self.oos_ic_retention,
                "oos_primary_sharpe": self.oos_primary_sharpe,
                "trial_count_m": self.trial_count_m,
                "primary_reason": self.primary_reason,
                "audit_digest": self.audit_digest,
                "json_relpath": self.json_relpath,
                "html_relpath": self.html_relpath,
            }
        )


@dataclass(frozen=True)
class BatchAuditSummary:
    """Canonical batch falsification scoreboard across multiple candidate factors."""

    schema_version: str
    snapshot_id: str
    manifest_sha256: str
    market_profile_id: str
    primary_perspective: str
    gate_profile: str
    is_end_date: str
    oos_lockbox_start: str | None
    n_factors: int
    counts: dict[str, int]
    snapshot_metadata: dict[str, Any]
    rows: tuple[BatchFactorRow, ...]

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(
            {
                "schema_version": self.schema_version,
                "snapshot_id": self.snapshot_id,
                "manifest_sha256": self.manifest_sha256,
                "market_profile_id": self.market_profile_id,
                "primary_perspective": self.primary_perspective,
                "gate_profile": self.gate_profile,
                "is_end_date": self.is_end_date,
                "oos_lockbox_start": self.oos_lockbox_start,
                "n_factors": self.n_factors,
                "counts": self.counts,
                "snapshot_metadata": self.snapshot_metadata,
                "rows": [r.to_dict() for r in self.rows],
            }
        )

    def to_canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    def digest_sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_canonical_json() + "\n", encoding="utf-8")
        return path


def _allocate_unique_stems(factors: Sequence[FactorSpec]) -> list[str]:
    used_stems: set[str] = set()
    allocated: list[str] = []
    for factor in factors:
        base = _safe_filename(factor.name)
        candidate = base
        suffix = 2
        while candidate in used_stems:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_stems.add(candidate)
        allocated.append(candidate)
    return allocated


def run_batch_audit(
    snapshot: PITSnapshot,
    factors: Sequence[FactorSpec],
    out_dir: Path,
    *,
    config: PipelineConfig | None = None,
    market_profile: MarketProfile | None = None,
    trial_ledger_path: Path | None = None,
    render_factor_html: bool = True,
    verbose: bool = False,
) -> tuple[BatchAuditSummary, list[AuditReport]]:
    """Audit multiple candidate factors sequentially against one verified snapshot and shared ledger."""
    if not factors:
        raise ValueError("factors must contain at least one FactorSpec")
    out_dir = Path(out_dir)
    cfg = config or PipelineConfig()
    ledger_path = trial_ledger_path if trial_ledger_path is not None else (out_dir / "trials.jsonl")
    stems = _allocate_unique_stems(factors)

    # Pre-validate every output file and ledger path against snapshot root before writing
    snap_resolved = snapshot.root_dir.expanduser().resolve()
    ledger_resolved = ledger_path.expanduser().resolve()
    if ledger_resolved == snap_resolved or snap_resolved in ledger_resolved.parents:
        raise ValueError(
            f"Trial ledger path {ledger_path} must not reside inside verified snapshot directory {snapshot.root_dir}"
        )
    planned_outputs = [out_dir / "batch_summary.json", out_dir / "batch_scoreboard.html"]
    for stem in stems:
        planned_outputs.append(out_dir / f"{stem}_audit.json")
        if render_factor_html:
            planned_outputs.append(out_dir / f"{stem}_report.html")
    for planned in planned_outputs:
        p_res = planned.expanduser().resolve()
        if p_res == snap_resolved or snap_resolved in p_res.parents:
            raise ValueError(
                f"Batch output path {planned} must not reside inside verified snapshot directory {snapshot.root_dir}"
            )
        if p_res == ledger_resolved:
            raise ValueError(
                f"Batch output path {planned} must not overwrite shared TrialLedger {ledger_path}"
            )

    out_dir.mkdir(parents=True, exist_ok=True)

    reports: list[AuditReport] = []
    rows: list[BatchFactorRow] = []
    total = len(factors)

    for idx, (factor, stem) in enumerate(zip(factors, stems, strict=True)):
        report = run_falsification_pipeline(
            snapshot,
            factor,
            config=cfg,
            market_profile=market_profile,
            trial_ledger_path=ledger_path,
        )
        reports.append(report)

        json_name = f"{stem}_audit.json"
        html_name = f"{stem}_report.html" if render_factor_html else None
        report.write_json(out_dir / json_name)
        if html_name is not None:
            write_audit_html(report, out_dir / html_name)

        row = _extract_row(report, json_relpath=json_name, html_relpath=html_name)
        rows.append(row)
        if verbose:
            sh = f"{row.primary_net_sharpe:+.2f}" if row.primary_net_sharpe is not None else "n/a"
            ot = f"{row.ortho_ic_t:+.2f}" if row.ortho_ic_t is not None else "n/a"
            print(
                f"  [{idx + 1}/{total}] {row.factor_name:16s} -> {row.overall_status:6s} "
                f"(ortho_t={ot}, net_sharpe={sh})",
                flush=True,
            )

    # Rank: PASS > WARN > REJECT, then descending primary_net_sharpe, then factor_name
    rows.sort(
        key=lambda r: (
            _STATUS_RANK.get(r.overall_status, 9),
            -(r.primary_net_sharpe if r.primary_net_sharpe is not None else -1e9),
            r.factor_name,
        )
    )

    counts = {
        "PASS": sum(1 for r in rows if r.overall_status == "PASS"),
        "WARN": sum(1 for r in rows if r.overall_status == "WARN"),
        "REJECT": sum(1 for r in rows if r.overall_status == "REJECT"),
    }
    first = reports[0]
    summary = BatchAuditSummary(
        schema_version="null_alpha.batch_summary.v1",
        snapshot_id=snapshot.snapshot_id,
        manifest_sha256=snapshot.manifest_sha256,
        market_profile_id=first.market_profile_id,
        primary_perspective=first.primary_perspective,
        gate_profile=str(first.metadata.get("gate_profile", cfg.profile)),
        is_end_date=snapshot.is_end_date.isoformat(),
        oos_lockbox_start=(
            snapshot.oos_lockbox_start.isoformat() if snapshot.oos_lockbox_start else None
        ),
        n_factors=len(rows),
        counts=counts,
        snapshot_metadata=dict(snapshot.manifest.get("metadata", {})),
        rows=tuple(rows),
    )
    summary.write_json(out_dir / "batch_summary.json")
    return summary, reports
