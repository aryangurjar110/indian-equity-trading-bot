"""Entity resolution for Indian listed equities, subsidiaries, and sectors."""

from __future__ import annotations

import re
from typing import List, Tuple

from ..market.benchmarks import resolve_sector

ENTITY_PATTERNS: List[Tuple[str, str, str]] = [
    # Subsidiaries & multi-word corporate names FIRST to prevent prefix conflation
    (r"\bTATA CONSULTANCY\b|\bTCS\b", "TCS", "TCS.NS"),
    (r"\bTATA STEEL\b|\bTATASTEEL\b", "TATASTEEL", "TATASTEEL.NS"),
    (r"\bTATA POWER\b|\bTATAPOWER\b", "TATAPOWER", "TATAPOWER.NS"),
    (r"\bTATA MOTORS\b|\bTATAMOTORS\b|\bJAGUAR LAND ROVER\b", "TATAMOTORS", "TATAMOTORS.NS"),
    (r"\bJIO PLATFORMS\b|\bRELIANCE RETAIL\b|\bRELIANCE INDUSTRIES\b|\bRELIANCE\b|\bRIL\b", "RELIANCE", "RELIANCE.NS"),
    (r"\bHDFC BANK\b|\bHDFCBANK\b", "HDFCBANK", "HDFCBANK.NS"),
    (r"\bICICI BANK\b|\bICICIBANK\b", "ICICIBANK", "ICICIBANK.NS"),
    (r"\bSTATE BANK OF INDIA\b|\bSTATE BANK\b|\bSBIN\b|\bSBI\b", "SBIN", "SBIN.NS"),
    (r"\bKOTAK MAHINDRA\b|\bKOTAKBANK\b", "KOTAKBANK", "KOTAKBANK.NS"),
    (r"\bAXIS BANK\b|\bAXISBANK\b", "AXISBANK", "AXISBANK.NS"),
    (r"\bINFOSYS\b|\bINFY\b", "INFY", "INFY.NS"),
    (r"\bWIPRO\b", "WIPRO", "WIPRO.NS"),
    (r"\bTECH MAHINDRA\b|\bTECHM\b", "TECHM", "TECHM.NS"),
    (r"\bLTIMINDTREE\b|\bMINDTREE\b|\bLTIM\b", "LTIM", "LTIM.NS"),
    (r"\bBAJAJ FINANCE\b|\bBAJFINANCE\b", "BAJFINANCE", "BAJFINANCE.NS"),
    (r"\bBHARTI AIRTEL\b|\bAIRTEL\b|\bBHARTIARTL\b", "BHARTIARTL", "BHARTIARTL.NS"),
    (r"\bLARSEN\b|\bL&T\b", "LT", "LT.NS"),
    (r"\bBHARAT ELECTRONICS\b|\bBEL\b", "BEL", "BEL.NS"),
    (r"\bPUNJAB NATIONAL BANK\b|\bPNB\b", "PNB", "PNB.NS"),
    (r"\bIDFC FIRST\b|\bIDFCFIRSTB\b", "IDFCFIRSTB", "IDFCFIRSTB.NS"),
    (r"\bFEDERAL BANK\b|\bFEDERALBNK\b", "FEDERALBNK", "FEDERALBNK.NS"),
    (r"\bMOTHERSON\b|\bSAMVARDHANA\b", "MOTHERSON", "MOTHERSON.NS"),
    (r"\bSUZLON\b", "SUZLON", "SUZLON.NS"),
    (r"\bONGC\b|\bOIL AND NATURAL GAS\b", "ONGC", "ONGC.NS"),
    (r"\bINDIAN OIL\b|\bIOC\b", "IOC", "IOC.NS"),
    (r"\bGAIL\b", "GAIL", "GAIL.NS"),
    (r"\bNTPC\b", "NTPC", "NTPC.NS"),
    (r"\bCOAL INDIA\b|\bCOALINDIA\b", "COALINDIA", "COALINDIA.NS"),
    (r"\bMARUTI SUZUKI\b|\bMARUTI\b", "MARUTI", "MARUTI.NS"),
    (r"\bSUN PHARMA\b|\bSUNPHARMA\b", "SUNPHARMA", "SUNPHARMA.NS"),
    (r"\bCIPLA\b", "CIPLA", "CIPLA.NS"),
    (r"\bDLF\b", "DLF", "DLF.NS"),
    (r"\bVEDANTA\b|\bVEDL\b", "VEDL", "VEDL.NS"),
    (r"\bSAIL\b|\bSTEEL AUTHORITY\b", "SAIL", "SAIL.NS"),
    (r"\bITC\b", "ITC", "ITC.NS"),
    (r"\bIRFC\b", "IRFC", "IRFC.NS"),
    (r"\bRBI\b|\bRESERVE BANK OF INDIA\b|\bSEBI\b|\bNIFTY\b|\bSENSEX\b|\bINFLATION\b|\bGDP\b", "INDIA_MACRO", "^NSEI"),
]


def resolve_entities_with_sectors(text: str) -> List[dict]:
    """Extracts company IDs, NSE symbols, and GICS/NSE sector tags without sibling conflation."""
    upper = (text or "").upper()
    results: List[dict] = []
    seen = set()
    for pattern, company_id, symbol in ENTITY_PATTERNS:
        if re.search(pattern, upper) and company_id not in seen:
            seen.add(company_id)
            results.append({
                "company_id": company_id,
                "symbol": symbol,
                "sector": resolve_sector(symbol) if not symbol.startswith("^") else "Macro",
            })
    return results
