"""Event Intelligence Engine for Indian Equities.

Classifies financial news, exchange disclosures, and macro headlines into
14 standardized event categories with explicit entity resolution, deduplication,
and separation of event_timestamp vs publication_timestamp vs extraction_timestamp.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..core.research_models import (
    EventCategory,
    MarketEventRecord,
    VerificationStatus,
)
from ..market_data.calendar import IndianMarketCalendar

ENTITY_ALIAS_MAP: List[Tuple[str, str, str]] = [
    # Specific longest aliases BEFORE shorter prefixes to prevent Tata-group conflation
    (r"\bTATA CONSULTANCY\b|\bTCS\b", "TCS", "TCS.NS"),
    (r"\bTATA STEEL\b|\bTATASTEEL\b", "TATASTEEL", "TATASTEEL.NS"),
    (r"\bTATA POWER\b|\bTATAPOWER\b", "TATAPOWER", "TATAPOWER.NS"),
    (r"\bTATA MOTORS\b|\bTATAMOTORS\b", "TATAMOTORS", "TATAMOTORS.NS"),
    (r"\bMOTHERSON\b|\bSAMVARDHANA\b", "MOTHERSON", "MOTHERSON.NS"),
    (r"\bRELIANCE INDUSTRIES\b|\bRELIANCE\b|\bRIL\b", "RELIANCE", "RELIANCE.NS"),
    (r"\bHDFC BANK\b|\bHDFCBANK\b", "HDFCBANK", "HDFCBANK.NS"),
    (r"\bICICI BANK\b|\bICICIBANK\b", "ICICIBANK", "ICICIBANK.NS"),
    (r"\bSTATE BANK OF INDIA\b|\bSTATE BANK\b|\bSBIN\b|\bSBI\b", "SBIN", "SBIN.NS"),
    (r"\bKOTAK MAHINDRA\b|\bKOTAKBANK\b", "KOTAKBANK", "KOTAKBANK.NS"),
    (r"\bAXIS BANK\b|\bAXISBANK\b", "AXISBANK", "AXISBANK.NS"),
    (r"\bINFOSYS\b|\bINFY\b", "INFY", "INFY.NS"),
    (r"\bWIPRO\b", "WIPRO", "WIPRO.NS"),
    (r"\bTECH MAHINDRA\b|\bTECHM\b", "TECHM", "TECHM.NS"),
    (r"\bBAJAJ FINANCE\b|\bBAJFINANCE\b", "BAJFINANCE", "BAJFINANCE.NS"),
    (r"\bBHARTI AIRTEL\b|\bAIRTEL\b", "BHARTIARTL", "BHARTIARTL.NS"),
    (r"\bLARSEN\b|\bL&T\b", "LT", "LT.NS"),
    (r"\bBHARAT ELECTRONICS\b|\bBEL\b", "BEL", "BEL.NS"),
    (r"\bPUNJAB NATIONAL BANK\b|\bPNB\b", "PNB", "PNB.NS"),
    (r"\bIDFC FIRST\b|\bIDFCFIRSTB\b", "IDFCFIRSTB", "IDFCFIRSTB.NS"),
    (r"\bFEDERAL BANK\b|\bFEDERALBNK\b", "FEDERALBNK", "FEDERALBNK.NS"),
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
    (r"\bRBI\b|\bRESERVE BANK OF INDIA\b|\bNIFTY\b|\bSENSEX\b|\bINFLATION\b|\bGDP\b", "INDIA_MACRO", "^NSEI"),
]

CATEGORY_RULES: List[Tuple[EventCategory, Tuple[str, ...]]] = [
    (EventCategory.EARNINGS_SURPRISE, ("q1", "q2", "q3", "q4", "quarterly", "eps", "net profit", "results beat", "results miss", "pat ", "ebitda")),
    (EventCategory.PROFIT_WARNING, ("profit warning", "margin contraction", "guidance cut", "lowered outlook", "net loss", "weak demand")),
    (EventCategory.REVENUE_ANNOUNCEMENT, ("revenue", "topline", "sales growth", "order book", "contract win", "order win")),
    (EventCategory.MERGERS_AND_ACQUISITIONS, ("merger", "acquisition", "acquire", "buyout", "stake sale", "demerger", "joint venture")),
    (EventCategory.MANAGEMENT_CHANGE, ("ceo", "cfo", "md ", "resigns", "appointed", "board member", "leadership change")),
    (EventCategory.DIVIDEND_ANNOUNCEMENT, ("dividend", "buyback", "bonus issue", "stock split", "payout")),
    (EventCategory.CAPITAL_EXPENDITURE, ("capex", "plant expansion", "commissioning", "facility", "greenfield", "investment plan")),
    (EventCategory.REGULATORY_DEVELOPMENT, ("sebi", "rbi ", "regulatory", "compliance", "inspection", "usfda", "clearance", "approval")),
    (EventCategory.LEGAL_DEVELOPMENT, ("lawsuit", "court", "nclt", "arbitration", "penalty", "fine", "investigation", "litigation")),
    (EventCategory.CORPORATE_GOVERNANCE, ("auditor", "fraud", "insider", "governance", "pledge", "resignation of independent")),
    (EventCategory.GOVERNMENT_POLICY, ("budget", "tariff", "subsidy", "pli scheme", "excise", "ministry", "policy")),
    (EventCategory.MACROECONOMIC_EVENT, ("repo rate", "cpi", "inflation", "gdp", "iip", "pmi", "fed rate", "crude oil")),
    (EventCategory.SECTOR_EVENT, ("sector", "banking index", "it sector", "steel prices", "auto sales", "telecom tariff")),
]

POSITIVE_LEXICON = {
    "beat", "beats", "surge", "surges", "growth", "profit", "upgrade", "approved",
    "expansion", "record", "outperform", "dividend", "buyback", "strong", "gain",
    "order", "win", "clearance", "rally", "increase", "higher", "positive",
}
NEGATIVE_LEXICON = {
    "miss", "misses", "warning", "cut", "loss", "decline", "drop", "downgrade",
    "penalty", "fine", "lawsuit", "investigation", "fraud", "contraction", "weak",
    "slump", "default", "resigns", "ban", "delay", "lower", "negative",
}
SOURCE_RELIABILITY_PRIORS = {
    "nse_exchange": 0.98,
    "bse_exchange": 0.98,
    "sebi": 0.97,
    "rbi": 0.97,
    "reuters": 0.88,
    "economic_times": 0.78,
    "livemint": 0.78,
    "business_standard": 0.78,
    "google_rss": 0.65,
    "social_unverified": 0.35,
}


class EventIntelligenceEngine:
    """Deterministic + extensible corporate & macro event taxonomy and resolution pipeline."""

    MODEL_VERSION = "event-taxonomy-v1.1"

    def resolve_entities(self, text: str) -> List[Tuple[str, str]]:
        """Resolves company names/tickers using word-boundary patterns without alias conflation."""
        upper = text.upper()
        found: List[Tuple[str, str]] = []
        seen_ids = set()
        for pattern, comp_id, sym in ENTITY_ALIAS_MAP:
            if re.search(pattern, upper) and comp_id not in seen_ids:
                seen_ids.add(comp_id)
                found.append((comp_id, sym))
        return found

    @staticmethod
    def classify_category(text: str) -> Tuple[EventCategory, float]:
        low = text.lower()
        best_cat = EventCategory.GENERAL_MARKET_NEWS
        best_hits = 0
        for cat, keywords in CATEGORY_RULES:
            hits = sum(1 for kw in keywords if kw in low)
            if hits > best_hits:
                best_hits = hits
                best_cat = cat
        confidence = min(0.95, 0.45 + 0.15 * best_hits) if best_hits > 0 else 0.35
        return best_cat, round(confidence, 3)

    @staticmethod
    def score_sentiment(text: str) -> float:
        tokens = re.findall(r"\b[a-z]+\b", text.lower())
        if not tokens:
            return 0.0
        pos = sum(1 for t in tokens if t in POSITIVE_LEXICON)
        neg = sum(1 for t in tokens if t in NEGATIVE_LEXICON)
        denom = pos + neg
        if denom == 0:
            return 0.0
        return round((pos - neg) / denom, 4)

    @staticmethod
    def compute_dedup_hash(company_id: str, category: EventCategory, text: str, event_date: datetime) -> str:
        norm_text = re.sub(r"\W+", " ", text.lower()).strip()
        day_str = event_date.strftime("%Y-%m-%d")
        raw = f"{company_id}|{category.value}|{day_str}|{norm_text[:120]}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def process_raw_item(
        self,
        title: str,
        body: str = "",
        source: str = "google_rss",
        publication_timestamp: Optional[datetime] = None,
        event_timestamp: Optional[datetime] = None,
        symbol_hint: Optional[str] = None,
        verification_status: VerificationStatus = VerificationStatus.UNVERIFIED,
        earnings_surprise_pct: Optional[float] = None,
    ) -> MarketEventRecord:
        """Converts raw news/announcement text into a strictly structured MarketEventRecord."""
        now_utc = datetime.now(timezone.utc)
        pub_ts = IndianMarketCalendar.to_ist(publication_timestamp) if publication_timestamp else IndianMarketCalendar.now_ist()
        ev_ts = IndianMarketCalendar.to_ist(event_timestamp) if event_timestamp else pub_ts

        combined = f"{title}. {body}".strip()
        entities = self.resolve_entities(combined)
        if entities:
            comp_id, resolved_sym = entities[0]
            affected = [c for c, _ in entities]
        elif symbol_hint:
            clean = symbol_hint.strip().upper()
            comp_id = clean.replace(".NS", "").replace(".BO", "")
            resolved_sym = clean if clean.endswith((".NS", ".BO")) else f"{clean}.NS"
            affected = [comp_id]
        else:
            comp_id = "INDIA_MARKET"
            resolved_sym = None
            affected = []

        cat, conf = self.classify_category(combined)
        sentiment = self.score_sentiment(combined)
        src_key = source.lower().strip()
        reliability = SOURCE_RELIABILITY_PRIORS.get(src_key, 0.55)
        if verification_status in (VerificationStatus.EXCHANGE_CORROBORATED, VerificationStatus.MULTI_SOURCE_CORROBORATED):
            reliability = max(reliability, 0.90)

        dedup = self.compute_dedup_hash(comp_id, cat, title, ev_ts)

        return MarketEventRecord(
            event_id=f"EVT_{uuid.uuid4().hex[:12]}",
            company_id=comp_id,
            symbol=resolved_sym,
            event_category=cat,
            source=source,
            source_reliability=reliability,
            publication_timestamp=pub_ts,
            event_timestamp=ev_ts,
            extraction_timestamp=now_utc,
            affected_entities=affected,
            event_description=title[:400],
            sentiment_score=sentiment,
            model_version=self.MODEL_VERSION,
            extraction_confidence=conf,
            verification_status=verification_status,
            dedup_hash=dedup,
            earnings_surprise_pct=earnings_surprise_pct,
        )

    def deduplicate_events(self, events: List[MarketEventRecord]) -> List[MarketEventRecord]:
        """Deduplicates event records keeping highest verification/reliability entry per dedup_hash."""
        best: Dict[str, MarketEventRecord] = {}
        for ev in events:
            key = ev.dedup_hash or ev.event_id
            prev = best.get(key)
            if prev is None or ev.source_reliability > prev.source_reliability:
                best[key] = ev
        return sorted(best.values(), key=lambda x: x.publication_timestamp)
