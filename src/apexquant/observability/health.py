"""System Health, Storage Telemetry, and Runtime Reproducibility Observability."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from ..core.config import settings
from ..core.versioning import get_environment_manifest


def collect_system_health(data_pipeline: Any, metadata_store: Any) -> Dict[str, Any]:
    """Captures honest storage backend, package versions, safety locks, and provider health."""
    manifest = get_environment_manifest(repo_root=settings.project_root)
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "epistemic_posture": {
            "research_mode": settings.research.research_mode,
            "allow_live_execution": settings.research.allow_live_execution,
            "broker_configured": settings.broker.broker_type,
        },
        "storage": {
            "metadata_backend": getattr(metadata_store, "backend", "sqlite"),
            "backend_fallback_reason": getattr(metadata_store, "backend_fallback_reason", None),
            "schema_version": metadata_store.get_schema_version(),
            "analytical_engine": "duckdb" if data_pipeline.analytical_store.has_duckdb else "sqlite_fallback",
            "dataset_format": "parquet" if data_pipeline.analytical_store.has_pyarrow else "csv.gz",
        },
        "security": {
            "bearer_auth_enabled": bool(settings.security.api_auth_token),
            "rate_limit_per_minute": settings.security.max_requests_per_minute,
            "cors_origins": settings.security.allowed_origins,
        },
        "environment": manifest,
    }
