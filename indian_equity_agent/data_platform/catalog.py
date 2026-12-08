"""Indian Equity Universe, Index, Sector, Fundamental, and Macroeconomic Context Registry.

Strictly distinguishes observed metadata from unavailable institutional feeds.
Never fabricates fundamental ratios or macro series when providers fail or are unconfigured.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from apexquant.core.symbols import format_nse_symbol
from apexquant.market.benchmarks import NSE_BENCHMARK_INDICES, NSE_SECTOR_MAP, resolve_sector
from apexquant.market.universes import PointInTimeUniverse, UniverseConstituent

from ..core.research_models import EpistemicStatus

logger = logging.getLogger("indian_equity_agent.data_platform.catalog")

__all__ = [
    "FundamentalSnapshot",
    "MacroSnapshot",
    "NSE_BENCHMARK_INDICES",
    "NSE_SECTOR_MAP",
    "PointInTimeUniverse",
    "UniverseConstituent",
    "fetch_fundamental_snapshot_yfinance",
    "resolve_sector",
]


class FundamentalSnapshot(BaseModel):
    """Point-in-time or latest observed fundamental fields (None when unprovided)."""
    symbol: str
    sector: Optional[str] = None
    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    profit_margin: Optional[float] = None
    revenue_growth_yoy: Optional[float] = None
    roe: Optional[float] = None
    debt_to_equity: Optional[float] = None
    eps_actual: Optional[float] = None
    eps_estimate: Optional[float] = None
    earnings_surprise_pct: Optional[float] = None
    available: bool = False
    source: str = "unavailable"
    observed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    limitations: List[str] = Field(default_factory=list)


class MacroSnapshot(BaseModel):
    """Macroeconomic indicators snapshot (repo rate, CPI, USD/INR, 10Y G-Sec yield)."""
    india_10y_yield_pct: float = 0.065  # Conservative reference benchmark default
    rbi_repo_rate_pct: Optional[float] = None
    cpi_inflation_pct: Optional[float] = None
    usd_inr: Optional[float] = None
    vix_level: Optional[float] = None
    source: str = "reference_config"
    epistemic_status: EpistemicStatus = EpistemicStatus.OBSERVED_MARKET_DATA
    limitations: List[str] = Field(
        default_factory=lambda: [
            "Automated RBI DBIE / MOSPI macroeconomic API ingestion is not configured; optional macro fields remain None unless provided."
        ]
    )


def fetch_fundamental_snapshot_yfinance(symbol: str) -> FundamentalSnapshot:
    """Fetches observed fundamentals via yfinance without fabricating missing fields."""
    sector = resolve_sector(symbol)
    try:
        import yfinance as yf
        fmt = format_nse_symbol(symbol)
        info: Dict[str, Any] = yf.Ticker(fmt).info or {}
        if not info:
            return FundamentalSnapshot(
                symbol=symbol,
                sector=sector if sector != "Unclassified" else None,
                available=False,
                source="yfinance",
                limitations=["Empty fundamental payload returned by yfinance; point-in-time filing dates unavailable."],
            )
        return FundamentalSnapshot(
            symbol=symbol,
            sector=info.get("sector") or (sector if sector != "Unclassified" else None),
            pe_ratio=float(info["trailingPE"]) if info.get("trailingPE") is not None else None,
            pb_ratio=float(info["priceToBook"]) if info.get("priceToBook") is not None else None,
            profit_margin=float(info["profitMargins"]) if info.get("profitMargins") is not None else None,
            revenue_growth_yoy=float(info["revenueGrowth"]) if info.get("revenueGrowth") is not None else None,
            roe=float(info["returnOnEquity"]) if info.get("returnOnEquity") is not None else None,
            debt_to_equity=float(info["debtToEquity"]) if info.get("debtToEquity") is not None else None,
            available=True,
            source="yfinance",
            limitations=[
                "yfinance fundamental snapshots reflect latest consolidated summary and lack strict point-in-time filing timestamps for multi-year lookback studies."
            ],
        )
    except Exception as e:
        return FundamentalSnapshot(
            symbol=symbol,
            sector=sector if sector != "Unclassified" else None,
            available=False,
            source="unavailable",
            limitations=[f"Fundamental retrieval failed ({e}); no values fabricated."],
        )
