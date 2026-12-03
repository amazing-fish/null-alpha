"""Tamper-evident append-only Trial Ledger tracking total trials M across experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from null_alpha.contracts.canonical import canonical_json, canonical_sha256

__all__ = ["TrialEntry", "TrialLedger", "TrialLedgerIntegrityError"]


class TrialLedgerIntegrityError(RuntimeError):
    """Raised when the hash-chained trial ledger has been tampered with or corrupted."""


@dataclass(frozen=True)
class TrialEntry:
    """One immutable candidate evaluation recorded in the experiment ledger."""

    trial_index: int
    factor_name: str
    factor_params: dict[str, Any]
    snapshot_sha256: str
    gate_reached: str
    status: str
    is_sharpe: float
    prev_entry_sha256: str
    entry_sha256: str
    is_returns: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_index": self.trial_index,
            "factor_name": self.factor_name,
            "factor_params": self.factor_params,
            "snapshot_sha256": self.snapshot_sha256,
            "gate_reached": self.gate_reached,
            "status": self.status,
            "is_sharpe": self.is_sharpe,
            "is_returns": list(self.is_returns),
            "prev_entry_sha256": self.prev_entry_sha256,
            "entry_sha256": self.entry_sha256,
        }


_GENESIS_HASH = "0" * 64


class TrialLedger:
    """Append-only JSONL ledger with SHA-256 hash chaining to prevent hiding failed trials."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load_entries(self, *, verify: bool = True) -> list[TrialEntry]:
        if not self.path.exists():
            return []
        entries: list[TrialEntry] = []
        expected_prev = _GENESIS_HASH
        for lineno, raw_line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrialLedgerIntegrityError(f"Malformed JSON at line {lineno}: {exc}") from exc

            recorded_sha = obj.get("entry_sha256")
            prev_sha = obj.get("prev_entry_sha256")
            core = {k: v for k, v in obj.items() if k != "entry_sha256"}
            computed_sha = canonical_sha256(core)
            if verify:
                if prev_sha != expected_prev:
                    raise TrialLedgerIntegrityError(
                        f"Ledger hash chain broken at line {lineno}: expected prev={expected_prev}, got {prev_sha}"
                    )
                if recorded_sha != computed_sha:
                    raise TrialLedgerIntegrityError(
                        f"Ledger entry tampered at line {lineno}: recorded={recorded_sha}, computed={computed_sha}"
                    )
            expected_prev = str(recorded_sha)
            entries.append(
                TrialEntry(
                    trial_index=int(obj["trial_index"]),
                    factor_name=str(obj["factor_name"]),
                    factor_params=dict(obj.get("factor_params", {})),
                    snapshot_sha256=str(obj["snapshot_sha256"]),
                    gate_reached=str(obj["gate_reached"]),
                    status=str(obj["status"]),
                    is_sharpe=float(obj["is_sharpe"]),
                    prev_entry_sha256=str(prev_sha),
                    entry_sha256=str(recorded_sha),
                    is_returns=tuple(float(x) for x in obj.get("is_returns", ())),
                )
            )
        return entries

    def append(
        self,
        *,
        factor_name: str,
        factor_params: dict[str, Any],
        snapshot_sha256: str,
        gate_reached: str,
        status: str,
        is_sharpe: float,
        is_returns: np.ndarray | list[float] | None = None,
    ) -> TrialEntry:
        """Append a new trial record with chained SHA-256 integrity under an exclusive file lock."""
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                existing = self.load_entries(verify=True)
                prev_sha = existing[-1].entry_sha256 if existing else _GENESIS_HASH
                next_idx = len(existing) + 1
                rets_list = (
                    [
                        round(float(x), 8)
                        for x in np.asarray(is_returns, dtype=np.float64)
                        if np.isfinite(x)
                    ]
                    if is_returns is not None
                    else []
                )
                core = {
                    "trial_index": next_idx,
                    "factor_name": factor_name,
                    "factor_params": factor_params,
                    "snapshot_sha256": snapshot_sha256,
                    "gate_reached": gate_reached,
                    "status": status,
                    "is_sharpe": float(is_sharpe) if np.isfinite(is_sharpe) else 0.0,
                    "is_returns": rets_list,
                    "prev_entry_sha256": prev_sha,
                }
                entry_sha = canonical_sha256(core)
                full = {**core, "entry_sha256": entry_sha}

                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(canonical_json(full) + "\n")
                    fh.flush()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

        return TrialEntry(
            trial_index=next_idx,
            factor_name=factor_name,
            factor_params=factor_params,
            snapshot_sha256=snapshot_sha256,
            gate_reached=gate_reached,
            status=status,
            is_sharpe=core["is_sharpe"],
            prev_entry_sha256=prev_sha,
            entry_sha256=entry_sha,
            is_returns=tuple(rets_list),
        )

    def snapshot_trials(self, snapshot_sha256: str) -> list[TrialEntry]:
        """Return all verified trial entries associated with a specific snapshot."""
        return [e for e in self.load_entries(verify=True) if e.snapshot_sha256 == snapshot_sha256]
