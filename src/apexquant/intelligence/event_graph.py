"""Event Novelty, Historical Analog Retrieval, Primary/Secondary Reliability, and Source Disagreement."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import timedelta
from typing import Any, Dict, List

import numpy as np

from ..core.schemas import MarketEventRecord

PRIMARY_SOURCES = {"nse_exchange", "bse_exchange", "sebi", "rbi"}
SECONDARY_PRESS = {"reuters", "economic_times", "livemint", "business_standard", "bloomberg", "pti"}

STOPWORDS = {
    "the", "a", "an", "in", "on", "of", "for", "to", "and", "or", "with", "by", "at", "from",
    "ltd", "limited", "india", "indian", "shares", "stock", "stocks", "company", "reports", "says",
}


def _tokenize(text: str) -> Counter:
    tokens = [w for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in STOPWORDS]
    return Counter(tokens)


def _cosine_counter(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    num = sum(a[k] * b[k] for k in common)
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return float(num / den) if den > 1e-12 else 0.0


def classify_source_tier(source: str) -> str:
    """Distinguishes primary exchange/regulator releases from secondary press or unverified feeds."""
    s = (source or "").strip().lower()
    if s in PRIMARY_SOURCES:
        return "PRIMARY_OFFICIAL"
    if s in SECONDARY_PRESS:
        return "SECONDARY_PRESS"
    return "UNVERIFIED_AGGREGATOR"


def assess_event_novelty_and_analogs(
    candidate: MarketEventRecord,
    prior_events: List[MarketEventRecord],
    novelty_window_days: int = 30,
    duplicate_similarity_threshold: float = 0.65,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Measures semantic novelty and retrieves causal historical analogs published strictly < candidate time."""
    cand_vec = _tokenize(candidate.event_description)
    c_pub = candidate.publication_timestamp
    cutoff = c_pub - timedelta(days=novelty_window_days)

    same_entity_recent: List[Dict[str, Any]] = []
    same_cat_analogs: List[Dict[str, Any]] = []

    for ev in prior_events:
        if ev.publication_timestamp >= c_pub or ev.event_id == candidate.event_id:
            continue
        sim = _cosine_counter(cand_vec, _tokenize(ev.event_description))
        if ev.company_id == candidate.company_id and ev.publication_timestamp >= cutoff:
            same_entity_recent.append({"event": ev, "similarity": sim})
        if ev.event_category == candidate.event_category:
            same_cat_analogs.append({
                "event_id": ev.event_id,
                "company_id": ev.company_id,
                "publication_timestamp": ev.publication_timestamp.isoformat(),
                "sentiment_score": ev.sentiment_score,
                "similarity": round(sim, 4),
                "description": ev.event_description,
            })

    max_recent_sim = max((item["similarity"] for item in same_entity_recent), default=0.0)
    novelty_score = round(max(0.0, 1.0 - max_recent_sim), 4)
    is_echo = max_recent_sim >= duplicate_similarity_threshold

    analogs = sorted(same_cat_analogs, key=lambda x: float(x["similarity"]), reverse=True)[:top_k]
    return {
        "event_id": candidate.event_id,
        "source_tier": classify_source_tier(candidate.source),
        "novelty_score": novelty_score,
        "max_recent_similarity": round(max_recent_sim, 4),
        "is_repeated_narrative": is_echo,
        "historical_analogs": analogs,
    }


def analyze_sentiment_disagreement(events: List[MarketEventRecord]) -> Dict[str, Any]:
    """Compares sentiment divergence across primary filings, press, and aggregators."""
    if not events:
        return {"count": 0, "disputed": False, "sentiment_spread": 0.0, "sentiment_std": 0.0}

    scores = [float(ev.sentiment_score) for ev in events]
    spread = max(scores) - min(scores)
    std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0

    primary_scores = [ev.sentiment_score for ev in events if classify_source_tier(ev.source) == "PRIMARY_OFFICIAL"]
    secondary_scores = [ev.sentiment_score for ev in events if classify_source_tier(ev.source) != "PRIMARY_OFFICIAL"]
    tier_gap = (
        abs(float(np.mean(primary_scores)) - float(np.mean(secondary_scores)))
        if primary_scores and secondary_scores
        else 0.0
    )

    return {
        "count": len(events),
        "mean_sentiment": round(float(np.mean(scores)), 4),
        "sentiment_std": round(std, 4),
        "sentiment_spread": round(spread, 4),
        "primary_vs_secondary_gap": round(tier_gap, 4),
        "disputed": bool(spread >= 0.60 or tier_gap >= 0.50),
        "epistemic_caveat": "Consensus sentiment polarity is descriptive and never implies guaranteed future returns.",
    }
