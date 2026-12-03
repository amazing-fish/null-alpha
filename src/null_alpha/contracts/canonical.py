"""Deterministic JSON serialization, SHA-256 hashing, and finite-value guards."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "canonical_json",
    "canonical_sha256",
    "is_finite",
    "sanitize_json",
    "sha256_file",
]


def is_finite(value: Any) -> bool:
    """Return True iff value is a real int/float (excluding bool) and finite."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def sanitize_json(value: Any) -> Any:
    """Recursively normalize objects for strict canonical JSON (non-finite floats -> None)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        # Normalize -0.0 to 0.0 for bit-level determinism
        return 0.0 if value == 0.0 else value
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return sanitize_json(value.to_dict())
    if hasattr(value, "item") and callable(value.item):
        return sanitize_json(value.item())
    if isinstance(value, Mapping):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [sanitize_json(v) for v in value]
    return str(value)


def canonical_json(payload: Any) -> str:
    """Serialize payload into deterministic ASCII JSON without NaN/Inf."""
    return json.dumps(
        sanitize_json(payload),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def canonical_sha256(payload: Any) -> str:
    """Compute SHA-256 hex digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Compute streaming SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
