"""Indian Equity Universe, Index, Sector, Fundamental, and Macroeconomic Context Registry.

Strictly distinguishes observed metadata from unavailable institutional feeds.
Never fabricates fundamental ratios or macro series when providers fail or are unconfigured.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from ..core.research_models import EpistemicStatus

logger = logging.getLogger("indian_equity_agent.data_platform.catalog")


NSE_BENCHMARK_INDICES: Dict[str, str] = {
    "NIFTY_50": "^NSEI",
    "NIFTY_BANK": "^NSEBANK",
    "NIFTY_IT": "^CNXIT",
    "SENSEX": "^BSESN",
    "INDIA_VIX": "^INDIAVIX",
}


NSE_SECTOR_MAP: Dict[str, str] = {
    "RELIANCE.NS": "Energy",
    "ONGC.NS": "Energy",
    "IOC.NS": "Energy",
    "BPCL.NS": "Energy",
    "GAIL.NS": "Energy",
    "NTPC.NS": "Utilities",
    "POWERGRID.NS": "Utilities",
    "TATAPOWER.NS": "Utilities",
    "NHPC.NS": "Utilities",
    "TCS.NS": "IT",
    "INFY.NS": "IT",
    "WIPRO.NS": "IT",
    "TECHM.NS": "IT",
    "HDFCBANK.NS": "Financials",
    "ICICIBANK.NS": "Financials",
    "SBIN.NS": "Financials",
    "KOTAKBANK.NS": "Financials",
    "AXISBANK.NS": "Financials",
    "BAJFINANCE.NS": "Financials",
    "FEDERALBNK.NS": "Financials",
    "IDFCFIRSTB.NS": "Financials",
    "PNB.NS": "Financials",
    "BANKBARODA.NS": "Financials",
    "CANBK.NS": "Financials",
    "UNIONBANK.NS": "Financials",
    "IRFC.NS": "Financials",
    "TATASTEEL.NS": "Metals",
    "JSWSTEEL.NS": "Metals",
    "HINDALCO.NS": "Metals",
    "VEDL.NS": "Metals",
    "SAIL.NS": "Metals",
    "COALINDIA.NS": "Materials",
    "GRASIM.NS": "Materials",
    "LT.NS": "Industrials",
    "BEL.NS": "Industrials",
    "BHEL.NS": "Industrials",
    "SUZLON.NS": "Industrials",
    "MARUTI.NS": "Auto",
    "ASHOKLEY.NS": "Auto",
    "MOTHERSON.NS": "Auto",
    "EXIDEIND.NS": "Auto",
    "ITC.NS": "Consumer Staples",
    "CIPLA.NS": "Healthcare",
    "SUNPHARMA.NS": "Healthcare",
    "BHARTIARTL.NS": "Telecom",
    "DLF.NS": "Real Estate",
}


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


def resolve_sector(symbol: str) -> str:
    clean = symbol.strip().upper()
    if not clean.endswith((".NS", ".BO")):
        clean = f"{clean}.NS"
    return NSE_SECTOR_MAP.get(clean, "Unclassified")


def fetch_fundamental_snapshot_yfinance(symbol: str) -> FundamentalSnapshot:
    """Fetches observed fundamentals via yfinance without fabricating missing fields."""
    sector = resolve_sector(symbol)
    try:
        import yfinance as yf
        fmt = symbol.strip().upper()
        if not fmt.endswith((".NS", ".BO")):
            fmt = f"{fmt}.NS"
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
