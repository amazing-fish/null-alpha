"""Point-in-Time (PIT) raw market panel layer."""

from __future__ import annotations

from null_alpha.pit.schema import (
    ADJ_FACTORS_SCHEMA,
    BARS_DAILY_REQUIRED_SCHEMA,
    MANIFEST_SCHEMA_VERSION,
    SECURITY_MASTER_PIT_SCHEMA,
    ManifestIntegrityError,
    ManifestSchemaError,
    validate_table_schema,
)
from null_alpha.pit.snapshot import PITSnapshot, build_snapshot, load_snapshot
from null_alpha.pit.synthetic import (
    SyntheticConfig,
    SyntheticMarketBundle,
    generate_synthetic_bundle,
    generate_synthetic_snapshot,
)
from null_alpha.pit.view import (
    FactorFn,
    FactorProtocol,
    FactorSpec,
    PITPanelView,
    evaluate_factor_panel,
)

__all__ = [
    "ADJ_FACTORS_SCHEMA",
    "BARS_DAILY_REQUIRED_SCHEMA",
    "MANIFEST_SCHEMA_VERSION",
    "SECURITY_MASTER_PIT_SCHEMA",
    "FactorFn",
    "FactorProtocol",
    "FactorSpec",
    "ManifestIntegrityError",
    "ManifestSchemaError",
    "PITPanelView",
    "PITSnapshot",
    "SyntheticConfig",
    "SyntheticMarketBundle",
    "build_snapshot",
    "evaluate_factor_panel",
    "generate_synthetic_bundle",
    "generate_synthetic_snapshot",
    "load_snapshot",
    "validate_table_schema",
]
