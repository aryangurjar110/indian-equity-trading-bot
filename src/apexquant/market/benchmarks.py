"""Indian market benchmark indices, sector mappings, and market-clock exports."""

from __future__ import annotations

from typing import Dict

from ..core.symbols import format_nse_symbol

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
    "HDFC.NS": "Financials",
    "MINDTREE.NS": "IT",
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


def resolve_sector(symbol: str) -> str:
    """Resolves GICS/NSE industry sector for canonical Indian tickers."""
    return NSE_SECTOR_MAP.get(format_nse_symbol(symbol), "Unclassified")
