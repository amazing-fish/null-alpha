"""Dynamic CLI factor loader supporting built-in zoo names and custom Python factor plugins."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from null_alpha.pit.view import FactorSpec
from null_alpha.zoo.classic import GOLDEN_ZOO
from null_alpha.zoo.price_volume import PRICE_VOLUME_ZOO

__all__ = [
    "ALL_BUILTIN_ZOO",
    "FACTOR_GROUPS",
    "resolve_factor_list",
    "resolve_factor_spec",
]

ALL_BUILTIN_ZOO: dict[str, FactorSpec] = {**GOLDEN_ZOO, **PRICE_VOLUME_ZOO}

FACTOR_GROUPS: dict[str, tuple[str, ...]] = {
    "classic": tuple(GOLDEN_ZOO.keys()),
    "golden": tuple(GOLDEN_ZOO.keys()),
    "price_volume": tuple(PRICE_VOLUME_ZOO.keys()),
    "all": tuple(ALL_BUILTIN_ZOO.keys()),
}


def _load_module_from_path(py_path: Path) -> Any:
    resolved = py_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Custom factor plugin file not found: {resolved}")
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    mod_name = f"null_alpha_user_plugin_{resolved.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(mod_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Python module from {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _coerce_to_factor_spec(obj: Any, *, fallback_name: str) -> FactorSpec:
    if isinstance(obj, FactorSpec):
        return obj
    if callable(obj):
        return FactorSpec(
            name=getattr(obj, "__name__", fallback_name) or fallback_name,
            fn=obj,
            params={},
            param_grid={},
            description=(obj.__doc__ or f"Custom factor plugin '{fallback_name}'").strip().splitlines()[0],
        )
    raise TypeError(
        f"Custom factor object '{fallback_name}' must be a FactorSpec or callable(view, params) -> DataFrame; "
        f"got {type(obj).__name__}"
    )


def _apply_params_override(spec: FactorSpec, params_override: Mapping[str, Any] | None) -> FactorSpec:
    if not params_override:
        return spec
    merged = dict(spec.params)
    merged.update(params_override)
    return FactorSpec(
        name=spec.name,
        fn=spec.fn,
        params=merged,
        param_grid=dict(spec.param_grid) if spec.param_grid is not None else None,
        description=spec.description,
        direction=spec.direction,
    )


def _split_plugin_spec(spec_str: str) -> tuple[str, str | None]:
    """Split 'path/to/file.py:attr' or 'pkg.mod:attr' safely (preserving Windows drive prefixes)."""
    idx = spec_str.rfind(":")
    is_win_drive = (
        idx == 1
        and spec_str[0].isalpha()
        and len(spec_str) > 2
        and spec_str[2] in ("\\", "/")
    )
    if idx == -1 or is_win_drive:
        return spec_str, None
    target, attr = spec_str[:idx].strip(), spec_str[idx + 1 :].strip()
    if not attr:
        raise ValueError(f"Empty symbol name after ':' in factor spec {spec_str!r}")
    return target, attr


def _load_target_module(target: str) -> Any:
    path_candidate = Path(target)
    if target.endswith(".py") or "/" in target or "\\" in target or path_candidate.is_file():
        return _load_module_from_path(path_candidate)
    return importlib.import_module(target)


def resolve_factor_spec(
    spec_str: str,
    *,
    params_override: Mapping[str, Any] | None = None,
) -> FactorSpec:
    """Resolve a single built-in factor name or 'path.py:symbol' / 'module:symbol' plugin to FactorSpec."""
    key = spec_str.strip()
    if not key:
        raise ValueError("Factor specification must not be empty")

    if key in ALL_BUILTIN_ZOO:
        return _apply_params_override(ALL_BUILTIN_ZOO[key], params_override)

    target, attr = _split_plugin_spec(key)
    if attr is None:
        raise KeyError(
            f"Unknown factor {key!r}. Available built-ins: {sorted(ALL_BUILTIN_ZOO)}. "
            "For custom plugins, use 'path/to/file.py:factor_fn' or 'module.path:FACTOR_SPEC'."
        )

    module = _load_target_module(target)
    if not hasattr(module, attr):
        raise AttributeError(f"Symbol {attr!r} not found in factor plugin {target!r}")
    raw_obj = getattr(module, attr)
    spec = _coerce_to_factor_spec(raw_obj, fallback_name=attr)
    return _apply_params_override(spec, params_override)


def resolve_factor_list(
    specs: list[str] | tuple[str, ...],
    *,
    params_override: Mapping[str, Any] | None = None,
) -> list[FactorSpec]:
    """Resolve group aliases ('all', 'classic', 'price_volume'), built-ins, and file/module plugins."""
    resolved: list[FactorSpec] = []
    seen_names: set[str] = set()

    for raw in specs:
        for token in (t.strip() for t in raw.split(",") if t.strip()):
            if token in FACTOR_GROUPS:
                for name in FACTOR_GROUPS[token]:
                    spec = _apply_params_override(ALL_BUILTIN_ZOO[name], params_override)
                    if spec.name not in seen_names:
                        seen_names.add(spec.name)
                        resolved.append(spec)
                continue

            if token in ALL_BUILTIN_ZOO:
                spec = _apply_params_override(ALL_BUILTIN_ZOO[token], params_override)
                if spec.name not in seen_names:
                    seen_names.add(spec.name)
                    resolved.append(spec)
                continue

            target, attr = _split_plugin_spec(token)
            if attr is None:
                # Allow passing a .py file directly if it exports FACTORS (dict or list of FactorSpec)
                module = _load_target_module(target)
                registry = getattr(module, "FACTORS", None)
                if registry is None:
                    raise KeyError(
                        f"Unknown factor {token!r}; to load a whole file without ':symbol', "
                        "export a top-level FACTORS dict or list of FactorSpec."
                    )
                items = registry.values() if isinstance(registry, Mapping) else registry
                for item in items:
                    spec = _apply_params_override(
                        _coerce_to_factor_spec(item, fallback_name=Path(target).stem),
                        params_override,
                    )
                    if spec.name not in seen_names:
                        seen_names.add(spec.name)
                        resolved.append(spec)
            else:
                spec = resolve_factor_spec(token, params_override=params_override)
                if spec.name not in seen_names:
                    seen_names.add(spec.name)
                    resolved.append(spec)

    if not resolved:
        raise ValueError("No factors resolved from specifications")
    return resolved
