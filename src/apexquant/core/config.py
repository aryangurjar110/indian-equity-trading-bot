"""Centralized Pydantic settings for ApexQuant Quantitative Research & Simulation Platform.

All credentials and sensitive tokens are read strictly from environment variables
or .env files without hardcoded defaults. Research mode stays active with real-money
live execution locked off by default.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


def resolve_project_root() -> Path:
    """Resolves workspace repository root containing pyproject.toml cleanly across layouts."""
    env_root = os.getenv("APEXQUANT_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        if (ancestor / "pyproject.toml").exists():
            return ancestor
    return here.parents[3]


class MarketConfig(BaseModel):
    """Indian equity market parameters (NSE/BSE)."""

    timezone: str = "Asia/Kolkata"
    exchange: str = "NSE"
    market_open_time: str = "09:15"
    market_close_time: str = "15:30"
    intraday_squareoff_time: str = "15:15"
    pre_market_open_time: str = "09:00"
    trading_start_buffer_minutes: int = 0
    tick_size: float = 0.05
    circuit_limit_buffer_pct: float = 1.5


class RiskConfig(BaseModel):
    """Independent deterministic risk management parameters."""

    max_position_size_pct: float = Field(default=0.10, description="Max 10% of portfolio in single stock")
    max_risk_per_trade_pct: float = Field(default=0.015, description="Max 1.5% of total portfolio equity at risk per trade")
    max_portfolio_exposure_pct: float = Field(default=0.80, description="Max 80% capital invested; 20% cash reserve")
    max_daily_loss_pct: float = Field(default=0.02, description="Max 2% loss per day; triggers hard halt")
    max_drawdown_pct: float = Field(default=0.06, description="Max 6% total drawdown; halts all trading")
    max_open_positions: int = Field(default=5, description="Max 5 simultaneous open positions")
    max_spread_pct: float = Field(default=0.0025, description="Max 0.25% bid-ask spread allowed")
    max_volume_pct_per_bar: float = Field(default=0.01, description="Max 1% of bar volume to limit impact")
    consecutive_api_failure_limit: int = Field(default=3, description="Triggers kill switch after 3 API failures")
    max_rejected_orders_window: int = Field(default=5, description="Max rejected orders in window before halt")


class AIConfig(BaseModel):
    """Gemini AI Analysis configuration."""

    api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", ""))
    model_name: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    confidence_threshold: float = Field(default=0.70, description="Min AI confidence to permit trade (0-1)")
    enable_ai_analysis: bool = Field(default=True, description="Toggle AI analysis component")
    request_timeout_seconds: float = 15.0
    max_retries: int = 2


def _default_broker_type() -> Literal["paper", "kite", "groww"]:
    raw = os.getenv("BROKER_TYPE", "paper").strip().lower()
    if raw == "kite":
        return "kite"
    if raw == "groww":
        return "groww"
    return "paper"


class BrokerConfig(BaseModel):
    """Broker execution credentials and parameters (defaults strictly to paper)."""

    broker_type: Literal["paper", "kite", "groww"] = Field(default_factory=_default_broker_type)
    kite_api_key: str = Field(default_factory=lambda: os.getenv("KITE_API_KEY", ""))
    kite_api_secret: str = Field(default_factory=lambda: os.getenv("KITE_API_SECRET", ""))
    kite_access_token: str = Field(default_factory=lambda: os.getenv("KITE_ACCESS_TOKEN", ""))
    groww_api_key: str = Field(default_factory=lambda: os.getenv("GROWW_API_KEY", ""))
    groww_api_secret: str = Field(default_factory=lambda: os.getenv("GROWW_API_SECRET", ""))
    groww_access_token: str = Field(default_factory=lambda: os.getenv("GROWW_ACCESS_TOKEN", ""))
    groww_whitelisted_ip: str = Field(
        default_factory=lambda: os.getenv("GROWW_WHITELISTED_IP", os.getenv("STATIC_IP", ""))
    )
    paper_initial_capital: float = Field(
        default_factory=lambda: float(os.getenv("INITIAL_CAPITAL", "500000.0"))
    )
    paper_slippage_pct: float = Field(default=0.0005, description="0.05% realistic execution slippage")


class StatutoryCostConfig(BaseModel):
    """Indian statutory charges and taxes for NSE equity trades (MIS/CNC)."""

    brokerage_per_order_max: float = 20.0
    brokerage_intraday_pct: float = 0.0005
    brokerage_delivery_pct: float = 0.0010
    brokerage_pct: float = 0.0005
    stt_delivery_buy_pct: float = 0.001
    stt_delivery_sell_pct: float = 0.001
    stt_intraday_sell_pct: float = 0.00025
    nse_turnover_fee_pct: float = 0.0000297
    sebi_turnover_fee_pct: float = 0.000001
    ipft_turnover_fee_pct: float = 0.000001
    stamp_duty_delivery_pct: float = 0.00015
    stamp_duty_intraday_pct: float = 0.00003
    gst_pct: float = 0.18
    dp_charge_base_inr: float = Field(
        default=20.0,
        description="CDSL (Rs 3.50) + Groww DP (Rs 16.50) base fee per CNC delivery sell scrip (order >= Rs 100).",
    )
    dp_charge_small_order_inr: float = Field(
        default=3.50,
        description="CDSL depository fee only when CNC delivery sell value is below Rs 100.",
    )


class ResearchConfig(BaseModel):
    """Quantitative research and validation safety controls."""

    research_mode: bool = Field(
        default_factory=lambda: os.getenv("RESEARCH_MODE", "true").lower() == "true"
    )
    allow_live_execution: bool = Field(
        default_factory=lambda: os.getenv("ALLOW_LIVE_EXECUTION", "false").lower() == "true",
        description="Real-money execution is disabled by default during research development.",
    )
    default_random_seed: int = 42
    multiple_testing_alpha: float = 0.05
    min_statistical_sample_size: int = 30
    require_calibrated_probabilities: bool = True


class StorageConfig(BaseModel):
    """Multi-tier research data storage settings."""

    postgres_dsn: str = Field(default_factory=lambda: os.getenv("POSTGRES_DSN", ""))
    redis_url: str = Field(default_factory=lambda: os.getenv("REDIS_URL", ""))
    parquet_dir: str = "data/datasets"
    model_artifacts_dir: str = "data/models"
    experiments_db: str = "data/research_metadata.db"
    market_cache_ttl_seconds: int = 300


class SecurityConfig(BaseModel):
    """API authentication, CORS, and request throttling controls."""

    api_auth_token: str = Field(default_factory=lambda: os.getenv("APEXQUANT_API_TOKEN", ""))
    allowed_origins: List[str] = Field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv(
                "CORS_ALLOWED_ORIGINS",
                "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000",
            ).split(",")
            if o.strip()
        ]
    )
    max_requests_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MIN", "120"))


class SystemConfig(BaseModel):
    """Master configuration aggregate."""

    project_root: Path = Field(default_factory=resolve_project_root)
    data_dir: Path = Field(default_factory=lambda: resolve_project_root() / "data")
    logs_dir: Path = Field(default_factory=lambda: resolve_project_root() / "logs")
    market: MarketConfig = Field(default_factory=MarketConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    ai: AIConfig = Field(default_factory=AIConfig)
    broker: BrokerConfig = Field(default_factory=BrokerConfig)
    costs: StatutoryCostConfig = Field(default_factory=StatutoryCostConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    def validate_setup(self) -> List[str]:
        """Validates configuration sanity and returns warnings or error strings."""
        issues: List[str] = []
        if self.research.research_mode and self.research.allow_live_execution:
            issues.append(
                "Research mode is active alongside ALLOW_LIVE_EXECUTION=true; "
                "live orders remain blocked by risk guard unless explicitly switched."
            )
        if self.broker.broker_type == "kite" and not self.research.research_mode:
            if not self.broker.kite_api_key or not self.broker.kite_access_token:
                issues.append("Kite broker chosen but KITE_API_KEY or KITE_ACCESS_TOKEN is not set.")
        elif self.broker.broker_type == "groww" and not self.research.research_mode:
            if not self.broker.groww_api_key or not self.broker.groww_access_token:
                issues.append("Groww broker chosen but GROWW_API_KEY or GROWW_ACCESS_TOKEN is not set.")
        if self.ai.enable_ai_analysis and not self.ai.api_key:
            issues.append("AI analysis enabled but GEMINI_API_KEY is not set. AI inference runs in fallback mode.")
        return issues


settings = SystemConfig()
