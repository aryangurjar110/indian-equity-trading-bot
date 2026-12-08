"""Backward-compatible re-export of canonical configuration in `apexquant.core.config`."""

from apexquant.core.config import (
    AIConfig,
    BrokerConfig,
    MarketConfig,
    ResearchConfig,
    RiskConfig,
    SecurityConfig,
    StatutoryCostConfig,
    StorageConfig,
    SystemConfig,
    resolve_project_root,
    settings,
)

__all__ = [
    "AIConfig",
    "BrokerConfig",
    "MarketConfig",
    "ResearchConfig",
    "RiskConfig",
    "SecurityConfig",
    "StatutoryCostConfig",
    "StorageConfig",
    "SystemConfig",
    "resolve_project_root",
    "settings",
]
