"""Research, market intelligence, data provenance, and experiment schemas for ApexQuant."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class EpistemicStatus(str, Enum):
    """Distinguishes observed facts from estimates, hypotheses, and simulations."""
    OBSERVED_MARKET_DATA = "OBSERVED_MARKET_DATA"
    STATISTICAL_ASSOCIATION = "STATISTICAL_ASSOCIATION"
    MODEL_ESTIMATE = "MODEL_ESTIMATE"
    RESEARCH_HYPOTHESIS = "RESEARCH_HYPOTHESIS"
    HISTORICAL_SIMULATION = "HISTORICAL_SIMULATION"
    VERIFIED_OUTCOME = "VERIFIED_OUTCOME"


class EventCategory(str, Enum):
    """Granular corporate and macroeconomic event classification."""
    EARNINGS_SURPRISE = "EARNINGS_SURPRISE"
    REVENUE_ANNOUNCEMENT = "REVENUE_ANNOUNCEMENT"
    PROFIT_WARNING = "PROFIT_WARNING"
    MANAGEMENT_CHANGE = "MANAGEMENT_CHANGE"
    MERGERS_AND_ACQUISITIONS = "MERGERS_AND_ACQUISITIONS"
    REGULATORY_DEVELOPMENT = "REGULATORY_DEVELOPMENT"
    GOVERNMENT_POLICY = "GOVERNMENT_POLICY"
    LEGAL_DEVELOPMENT = "LEGAL_DEVELOPMENT"
    CORPORATE_GOVERNANCE = "CORPORATE_GOVERNANCE"
    CAPITAL_EXPENDITURE = "CAPITAL_EXPENDITURE"
    DIVIDEND_ANNOUNCEMENT = "DIVIDEND_ANNOUNCEMENT"
    MACROECONOMIC_EVENT = "MACROECONOMIC_EVENT"
    SECTOR_EVENT = "SECTOR_EVENT"
    GENERAL_MARKET_NEWS = "GENERAL_MARKET_NEWS"


class VerificationStatus(str, Enum):
    """Verification state for ingested corporate and market events."""
    UNVERIFIED = "UNVERIFIED"
    EXCHANGE_CORROBORATED = "EXCHANGE_CORROBORATED"
    MULTI_SOURCE_CORROBORATED = "MULTI_SOURCE_CORROBORATED"
    DISPUTED = "DISPUTED"


class DataProvenance(BaseModel):
    """Full lineage metadata for any ingested market dataset."""
    provider: str
    dataset_version: str
    symbol: str
    category: Literal[
        "historical_ohlcv",
        "intraday_ohlcv",
        "index_data",
        "sector_data",
        "corporate_actions",
        "financial_statements",
        "earnings_announcements",
        "corporate_announcements",
        "economic_indicators",
        "news_events",
    ]
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source_timezone: str = "Asia/Kolkata"
    is_adjusted: bool = False
    is_complete: bool = True
    reliability_score: float = Field(default=0.8, ge=0.0, le=1.0)
    checksum_sha256: str = ""
    limitations: List[str] = Field(default_factory=list)


class DataQualityReport(BaseModel):
    """Diagnostic quality report computed from an ingested market dataset."""
    symbol: str
    dataset_version: str
    provider: str
    row_count: int = Field(ge=0)
    missing_value_count: int = Field(default=0, ge=0)
    missingness_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    duplicate_timestamp_count: int = Field(default=0, ge=0)
    invalid_ohlc_count: int = Field(default=0, ge=0)
    non_monotonic_timestamp_count: int = Field(default=0, ge=0)
    stale_age_seconds: Optional[float] = None
    is_stale: bool = False
    source_completeness_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    warnings: List[str] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CorporateActionRecord(BaseModel):
    """Corporate action record (splits, bonuses, dividends, rights) for adjustment awareness."""
    symbol: str
    action_type: Literal["DIVIDEND", "SPLIT", "BONUS", "RIGHTS", "MERGER"]
    ex_date: datetime
    ratio_or_amount: float
    currency: str = "INR"
    source: str = "exchange_feed"
    notes: str = ""


class MarketEventRecord(BaseModel):
    """Structured event record separating event time from publication and extraction times."""
    event_id: str
    company_id: str
    symbol: Optional[str] = None
    event_category: EventCategory
    source: str
    source_reliability: float = Field(default=0.6, ge=0.0, le=1.0)
    publication_timestamp: datetime
    event_timestamp: datetime
    extraction_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    affected_entities: List[str] = Field(default_factory=list)
    event_description: str
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    model_version: str = "event-taxonomy-v1.0"
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    dedup_hash: str = ""
    earnings_surprise_pct: Optional[float] = None


class HypothesisSpec(BaseModel):
    """Formal specification for a testable quantitative research hypothesis."""
    research_question: str
    null_hypothesis: str
    alternative_hypothesis: str
    dataset_definition: str
    measurement_period: str
    feature_definitions: List[str]
    statistical_method: str
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class StatisticalTestResult(BaseModel):
    """Transparent statistical inference result with explicit assumptions and limitations."""
    epistemic_status: EpistemicStatus = EpistemicStatus.STATISTICAL_ASSOCIATION
    hypothesis: HypothesisSpec
    sample_size: int = Field(ge=0)
    test_statistic: float
    p_value: float = Field(ge=0.0, le=1.0)
    adjusted_p_value: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    multiple_testing_method: Optional[str] = None
    effect_size: float
    effect_size_metric: str
    confidence_interval_low: float
    confidence_interval_high: float
    confidence_level: float = 0.95
    assumptions: List[str] = Field(default_factory=list)
    statistical_limitations: List[str] = Field(default_factory=list)
    conclusion: str
    reject_null: bool = False
    reproducibility_metadata: Dict[str, Any] = Field(default_factory=dict)


class RegimeObservation(BaseModel):
    """Chronological market regime observation evaluated strictly up to current timestamp."""
    timestamp: datetime
    symbol_or_index: str
    regime_label: Literal[
        "HIGH_VOLATILITY",
        "LOW_VOLATILITY",
        "TRENDING_UP",
        "TRENDING_DOWN",
        "SIDEWAYS",
        "HIGH_VOLUME",
        "MARKET_STRESS",
        "SECTOR_STRENGTH",
        "SECTOR_WEAKNESS",
        "UNCERTAIN",
    ]
    method: str
    probabilities: Dict[str, float] = Field(default_factory=dict)
    realized_volatility_ann: float = 0.0
    trend_slope: float = 0.0
    volume_zscore: float = 0.0


class ModelArtifactMetadata(BaseModel):
    """Model registry metadata tracking provenance, calibration, and empirical performance."""
    model_id: str
    model_name: str
    model_version: str
    model_family: str
    task_type: Literal["classification", "regression", "regime"]
    feature_version: str
    dataset_version: str
    training_period: str
    validation_period: str
    random_seed: int = 42
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    metrics: Dict[str, float] = Field(default_factory=dict)
    calibration_metrics: Dict[str, float] = Field(default_factory=dict)
    feature_importance: Dict[str, float] = Field(default_factory=dict)
    is_baseline: bool = False
    is_calibrated: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    limitations: List[str] = Field(default_factory=list)


class ExperimentRecord(BaseModel):
    """Reproducible experiment tracking record."""
    experiment_id: str
    experiment_name: str
    research_hypothesis: str
    dataset_version: str
    feature_version: str
    model_version: str
    training_period: str
    validation_period: str
    test_period: str
    random_seed: int = 42
    configuration: Dict[str, Any] = Field(default_factory=dict)
    git_commit_hash: str = "unknown"
    metrics: Dict[str, Any] = Field(default_factory=dict)
    results_summary: str
    limitations: List[str] = Field(default_factory=list)
    epistemic_status: EpistemicStatus = EpistemicStatus.HISTORICAL_SIMULATION
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
