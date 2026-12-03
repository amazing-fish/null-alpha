"""Architecture dependency boundary and offline isolation contract tests."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "src" / "null_alpha"

CORE_SUBPACKAGES = ("contracts", "pit", "stats", "gates")
FORBIDDEN_CORE_IMPORTS = (
    "null_alpha.cli",
    "null_alpha.data_fetch",
    "null_alpha.report",
    "alphalens",
    "matplotlib",
    "seaborn",
    "requests",
    "urllib",
    "http",
    "smtplib",
)


def _extract_imports(source: str, *, package: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    found: list[tuple[int, str]] = []
    pkg_parts = package.split(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base_len = max(0, len(pkg_parts) - (node.level - 1))
                prefix = ".".join(pkg_parts[:base_len])
                resolved = f"{prefix}.{node.module}" if (prefix and node.module) else (node.module or prefix)
            else:
                resolved = node.module or ""
            if resolved:
                found.append((node.lineno, resolved))
                for alias in node.names:
                    if alias.name != "*":
                        found.append((node.lineno, f"{resolved}.{alias.name}"))
    return found


def _package_for_file(py_file: Path) -> str:
    rel = py_file.relative_to(REPO_ROOT / "src")
    return ".".join(rel.parts[:-1])


def test_core_packages_have_no_forbidden_imports() -> None:
    violations: list[str] = []
    for subpkg in CORE_SUBPACKAGES:
        sub_dir = PKG_ROOT / subpkg
        if not sub_dir.exists():
            continue
        for py_file in sorted(sub_dir.rglob("*.py")):
            pkg = _package_for_file(py_file)
            for lineno, mod in _extract_imports(py_file.read_text(encoding="utf-8"), package=pkg):
                if any(mod == bad or mod.startswith(bad + ".") for bad in FORBIDDEN_CORE_IMPORTS):
                    violations.append(f"{py_file.relative_to(REPO_ROOT)}:{lineno}: imports {mod}")
    assert violations == [], "Core architectural boundary violations:\n" + "\n".join(violations)


def test_kernel_never_imports_concrete_market_profiles() -> None:
    """Kernel (contracts/pit/stats/gates) may import profiles.base only, never concrete markets."""
    forbidden_concrete = (
        "null_alpha.profiles.cn_a_mainboard",
        "null_alpha.profiles.stubs",
    )
    violations: list[str] = []
    for subpkg in CORE_SUBPACKAGES:
        sub_dir = PKG_ROOT / subpkg
        if not sub_dir.exists():
            continue
        for py_file in sorted(sub_dir.rglob("*.py")):
            pkg = _package_for_file(py_file)
            for lineno, mod in _extract_imports(py_file.read_text(encoding="utf-8"), package=pkg):
                if mod == "null_alpha.profiles" or any(
                    mod == bad or mod.startswith(bad + ".") for bad in forbidden_concrete
                ):
                    violations.append(f"{py_file.relative_to(REPO_ROOT)}:{lineno}: imports {mod}")
    assert violations == [], "Kernel imported concrete MarketProfile:\n" + "\n".join(violations)


def test_contracts_package_has_zero_heavy_numerical_dependencies() -> None:
    violations: list[str] = []
    for py_file in sorted((PKG_ROOT / "contracts").rglob("*.py")):
        pkg = _package_for_file(py_file)
        for lineno, mod in _extract_imports(py_file.read_text(encoding="utf-8"), package=pkg):
            if any(mod == bad or mod.startswith(bad + ".") for bad in ("polars", "duckdb", "arch", "numba", "scipy")):
                violations.append(f"{py_file.relative_to(REPO_ROOT)}:{lineno}: imports {mod}")
    assert violations == []


def test_core_runs_completely_offline_in_fresh_interpreter() -> None:
    code = """
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot

with TemporaryDirectory() as tmp, patch.object(socket, "create_connection", side_effect=AssertionError("network")):
    snap, _ = generate_synthetic_snapshot(Path(tmp), SyntheticConfig(n_assets=20, n_days=40, seed=7))
    assert snap.bars_daily.height > 0
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res.returncode == 0, res.stderr
