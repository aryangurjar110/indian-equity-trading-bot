"""Backward-compatible wrapper around canonical `apexquant.features.FeatureRegistry`."""

from apexquant.features import (
    FEATURE_VERSION,
    FeatureDefinition,
    FeatureRegistry,
    attach_point_in_time_events,
    compute_price_features,
    compute_volatility_features,
    compute_volume_features,
)

QuantFeatureEngine = FeatureRegistry
FEATURE_CATALOG = FeatureRegistry().get_catalog()

__all__ = [
    "FEATURE_CATALOG",
    "FEATURE_VERSION",
    "FeatureDefinition",
    "FeatureRegistry",
    "QuantFeatureEngine",
    "attach_point_in_time_events",
    "compute_price_features",
    "compute_volatility_features",
    "compute_volume_features",
]
