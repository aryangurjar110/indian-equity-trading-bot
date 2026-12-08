"""Canonical Indian equity symbol normalization utilities (NSE/BSE/Indices)."""

from __future__ import annotations


def normalize_symbol(symbol: str) -> str:
    """Strips exchange suffixes (.NS/.BO) and normalizes whitespace and case."""
    clean = (symbol or "").strip().upper()
    if clean.endswith(".NS") or clean.endswith(".BO"):
        return clean[:-3]
    return clean


def format_nse_symbol(symbol: str) -> str:
    """Formats an equity ticker for NSE market data feeds unless already index/exchange-qualified."""
    clean = (symbol or "").strip().upper()
    if not clean:
        return ""
    if clean.startswith("^") or clean.endswith((".NS", ".BO")):
        return clean
    return f"{clean}.NS"


def format_bse_symbol(symbol: str) -> str:
    """Formats an equity ticker for BSE market data feeds unless already index/exchange-qualified."""
    clean = (symbol or "").strip().upper()
    if not clean:
        return ""
    if clean.startswith("^") or clean.endswith((".NS", ".BO")):
        return clean
    return f"{clean}.BO"


def extract_exchange(symbol: str) -> str:
    """Returns canonical exchange identifier ('NSE', 'BSE', or 'INDEX') from ticker."""
    clean = (symbol or "").strip().upper()
    if clean.startswith("^"):
        return "INDEX"
    if clean.endswith(".BO"):
        return "BSE"
    return "NSE"


def is_index_symbol(symbol: str) -> bool:
    """Returns True if ticker refers to a market or sector benchmark index."""
    return (symbol or "").strip().startswith("^")
