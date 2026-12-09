"""Unified Pydantic domain, execution simulation, and research data contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    SL = "SL"
    SL_M = "SL-M"


class OrderStatus(str, Enum):
    PENDING_RISK = "PENDING_RISK"
    SUBMITTED = "SUBMITTED"
    OPEN = "OPEN"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class ProductType(str, Enum):
    MIS = "MIS"
    CNC = "CNC"


class Bar(BaseModel):
    """OHLCV Bar representation with timezone-aware datetime."""

    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    oi: Optional[int] = 0

    def is_valid(self) -> bool:
        """Validates core positive price and OHLC ordering invariants."""
        return (
            self.open > 0
            and self.high > 0
            and self.low > 0
            and self.close > 0
            and self.high >= self.low
            and self.high >= max(self.open, self.close)
            and self.low <= min(self.open, self.close)
            and self.volume >= 0
        )


class Tick(BaseModel):
    """Real-time market tick or quote."""

    symbol: str
    timestamp: datetime
    last_price: float
    bid: float = 0.0
    ask: float = 0.0
    bid_qty: int = 0
    ask_qty: int = 0
    volume: int = 0

    @property
    def spread(self) -> float:
        """Absolute bid-ask spread when Level-1 depth is available."""
        if self.bid > 0 and self.ask > 0:
            return round(self.ask - self.bid, 2)
        return 0.0

    @property
    def spread_pct(self) -> float:
        """Relative bid-ask spread percentage."""
        if self.last_price > 0 and self.spread > 0:
            return self.spread / self.last_price
        return 0.0


class Instrument(BaseModel):
    """NSE/BSE Equity instrument metadata."""

    symbol: str
    exchange: str = "NSE"
    tick_size: float = 0.05
    lot_size: int = 1
    upper_circuit: float = 0.0
    lower_circuit: float = 0.0
    sector: Optional[str] = "General"
    is_tradable: bool = True


class Order(BaseModel):
    """Order representation with lifecycle tracking."""

    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType = OrderType.MARKET
    product: ProductType = ProductType.MIS
    quantity: int = Field(gt=0)
    price: float = 0.0
    trigger_price: float = 0.0
    stop_loss: Optional[float] = None
    target_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING_RISK
    rejection_reason: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    filled_at: Optional[datetime] = None
    filled_quantity: int = 0
    average_fill_price: float = 0.0


class Position(BaseModel):
    """Open or closed trading position."""

    symbol: str
    product: ProductType = ProductType.MIS
    quantity: int = 0
    average_entry_price: float = 0.0
    current_price: float = 0.0
    stop_loss: float = 0.0
    target_price: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl_val: Optional[float] = None
    opened_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    trailing_stop: Optional[float] = None

    @property
    def unrealized_pnl(self) -> float:
        """Mark-to-market unrealized profit/loss in INR."""
        if self.unrealized_pnl_val is not None:
            return round(self.unrealized_pnl_val, 2)
        if self.quantity == 0 or self.average_entry_price == 0:
            return 0.0
        if self.quantity > 0:
            return round((self.current_price - self.average_entry_price) * self.quantity, 2)
        return round((self.average_entry_price - self.current_price) * abs(self.quantity), 2)

    @unrealized_pnl.setter
    def unrealized_pnl(self, val: float) -> None:
        self.unrealized_pnl_val = float(val)

    @property
    def position_value(self) -> float:
        """Signed notional market value of position."""
        return self.quantity * self.current_price


class PortfolioState(BaseModel):
    """Instantaneous account equity, cash, and exposure state."""

    cash: float
    total_equity: float
    peak_equity: float
    daily_starting_equity: float
    daily_realized_pnl: float = 0.0
    positions: Dict[str, Position] = Field(default_factory=dict)
    open_orders: Dict[str, Order] = Field(default_factory=dict)

    @property
    def total_unrealized_pnl(self) -> float:
        return sum(pos.unrealized_pnl for pos in self.positions.values())

    @property
    def total_portfolio_value(self) -> float:
        if self.total_equity is not None:
            return max(0.0, self.total_equity)
        return max(0.0, self.cash + sum(pos.position_value for pos in self.positions.values()))

    @property
    def daily_total_pnl(self) -> float:
        return self.daily_realized_pnl + self.total_unrealized_pnl

    @property
    def daily_loss_pct(self) -> float:
        if self.daily_starting_equity <= 0:
            return 0.0
        pnl = self.daily_total_pnl
        if pnl < 0:
            return abs(pnl) / self.daily_starting_equity
        return 0.0

    @property
    def current_drawdown_pct(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        dd = (self.peak_equity - self.total_portfolio_value) / self.peak_equity
        return max(0.0, dd)

    @property
    def total_exposure_pct(self) -> float:
        total_val = self.total_portfolio_value
        if total_val <= 0:
            return 0.0
        invested = sum(pos.position_value for pos in self.positions.values())
        return invested / total_val


class StrategySignal(BaseModel):
    """Quantitative signal generated by a strategy."""

    symbol: str
    action: str
    strategy_name: str
    entry_price: float = 0.0
    suggested_stop_loss: float = 0.0
    suggested_target: float = 0.0
    timeframe: str = "15m"
    confidence: float = 0.5
    rationale: str = ""
    indicators: Dict[str, float] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AIAnalysisOutput(BaseModel):
    """Structured LLM advisory output (uncalibrated semantic thesis)."""

    symbol: str
    action: str = Field(description="Must be BUY, SELL, or HOLD")
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    market_regime: str
    risk_level: str
    invalidating_conditions: List[str] = Field(default_factory=list)


class RiskDecision(BaseModel):
    """Deterministic risk rule check outcome."""

    approved: bool
    action: str
    symbol: str
    reason: str
    checked_rules: List[str] = Field(default_factory=list)
    adjusted_quantity: int = 0
    stop_loss: float = 0.0
    risk_amount_inr: float = 0.0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EpistemicStatus(str, Enum):
    """Distinguishes observed market facts from estimates, hypotheses, and simulations."""

    OBSERVED_MARKET_DATA = "OBSERVED_MARKET_DATA"
    STATISTICAL_ASSOCIATION = "STATISTICAL_ASSOCIATION"
    MODEL_ESTIMATE = "MODEL_ESTIMATE"
    RESEARCH_HYPOTHESIS = "RESEARCH_HYPOTHESIS"
    HISTORICAL_SIMULATION = "HISTORICAL_SIMULATION"
    SAMPLE_SYNTHETIC_DATA = "SAMPLE_SYNTHETIC_DATA"
    VERIFIED_OUTCOME = "VERIFIED_OUTCOME"


class EventCategory(str, Enum):
    """Granular Indian corporate and macroeconomic event taxonomy."""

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
    """Verification status of parsed corporate and news disclosures."""

    UNVERIFIED = "UNVERIFIED"
    EXCHANGE_CORROBORATED = "EXCHANGE_CORROBORATED"
    MULTI_SOURCE_CORROBORATED = "MULTI_SOURCE_CORROBORATED"
    DISPUTED = "DISPUTED"


class DataProvenance(BaseModel):
    """Lineage and completeness metadata for ingested datasets."""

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
    """Dataset quality metrics covering missingness, duplicates, outliers, and staleness."""

    symbol: str
    dataset_version: str
    provider: str
    row_count: int = Field(ge=0)
    missing_value_count: int = Field(default=0, ge=0)
    missingness_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    duplicate_timestamp_count: int = Field(default=0, ge=0)
    invalid_ohlc_count: int = Field(default=0, ge=0)
    outlier_jump_count: int = Field(default=0, ge=0)
    non_monotonic_timestamp_count: int = Field(default=0, ge=0)
    stale_age_seconds: Optional[float] = None
    is_stale: bool = False
    source_completeness_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    warnings: List[str] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CorporateActionRecord(BaseModel):
    """Corporate action record (splits, bonuses, dividends, rights, mergers)."""

    symbol: str
    action_type: Literal["DIVIDEND", "SPLIT", "BONUS", "RIGHTS", "MERGER"]
    ex_date: datetime
    ratio_or_amount: float
    currency: str = "INR"
    source: str = "exchange_feed"
    notes: str = ""


class MarketEventRecord(BaseModel):
    """Structured event record separating physical event time from public disclosure time."""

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
    model_version: str = "event-taxonomy-v2.0"
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    dedup_hash: str = ""
    earnings_surprise_pct: Optional[float] = None


class HypothesisSpec(BaseModel):
    """Formal specification of a testable quantitative research hypothesis."""

    research_question: str
    null_hypothesis: str
    alternative_hypothesis: str
    dataset_definition: str
    measurement_period: str
    feature_definitions: List[str]
    statistical_method: str
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class StatisticalTestResult(BaseModel):
    """Statistical inference result explicitly reporting limitations and uncertainty."""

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
    """Chronological market regime state estimated strictly from data <= timestamp."""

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
    """Model registry metadata linking artifacts, calibration diagnostics, and baseline lift."""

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
    artifact_path: Optional[str] = None
    artifact_sha256: Optional[str] = None
    is_baseline: bool = False
    is_calibrated: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    limitations: List[str] = Field(default_factory=list)


class ExperimentRecord(BaseModel):
    """Immutable experiment metadata supporting deterministic reproduction."""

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
