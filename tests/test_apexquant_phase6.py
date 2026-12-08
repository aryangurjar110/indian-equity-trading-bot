"""ApexQuant V2 Phase 6 Tests: Entity Subsidiaries, Novelty Echo Detection, Disagreement, Historical Analogs."""

from __future__ import annotations

from datetime import datetime, timedelta

from apexquant.core.schemas import EventCategory, MarketEventRecord, VerificationStatus
from apexquant.intelligence import (
    analyze_sentiment_disagreement,
    assess_event_novelty_and_analogs,
    classify_source_tier,
    resolve_entities_with_sectors,
)
from indian_equity_agent.market_data.calendar import IST


def test_entity_resolution_subsidiaries_and_sector_mapping():
    ents = resolve_entities_with_sectors("Jio Platforms subscriber expansion boosts Reliance Retail outlook vs TCS deals")
    ids = [e["company_id"] for e in ents]
    assert "RELIANCE" in ids and "TCS" in ids
    assert "TATASTEEL" not in ids
    rel = next(e for e in ents if e["company_id"] == "RELIANCE")
    assert rel["sector"] == "Energy"


def test_event_novelty_duplicate_narrative_and_causal_analogs():
    base_ts = IST.localize(datetime(2026, 3, 1, 10, 0))
    prior = MarketEventRecord(
        event_id="E_HIST",
        company_id="INFY",
        symbol="INFY.NS",
        event_category=EventCategory.REVENUE_ANNOUNCEMENT,
        source="nse_exchange",
        source_reliability=0.98,
        publication_timestamp=base_ts,
        event_timestamp=base_ts,
        event_description="Infosys wins 500M cloud migration contract in Europe",
        sentiment_score=0.80,
        extraction_confidence=0.90,
        verification_status=VerificationStatus.EXCHANGE_CORROBORATED,
    )
    future_leak = MarketEventRecord(
        event_id="E_FUTURE",
        company_id="INFY",
        symbol="INFY.NS",
        event_category=EventCategory.REVENUE_ANNOUNCEMENT,
        source="reuters",
        source_reliability=0.88,
        publication_timestamp=base_ts + timedelta(days=20),
        event_timestamp=base_ts + timedelta(days=20),
        event_description="Future announcement not yet observable",
        sentiment_score=0.50,
        extraction_confidence=0.85,
        verification_status=VerificationStatus.UNVERIFIED,
    )
    echo_cand = MarketEventRecord(
        event_id="E_ECHO",
        company_id="INFY",
        symbol="INFY.NS",
        event_category=EventCategory.REVENUE_ANNOUNCEMENT,
        source="google_rss",
        source_reliability=0.65,
        publication_timestamp=base_ts + timedelta(hours=3),
        event_timestamp=base_ts,
        event_description="Infosys wins 500M cloud migration contract deal",
        sentiment_score=0.70,
        extraction_confidence=0.80,
        verification_status=VerificationStatus.UNVERIFIED,
    )

    out = assess_event_novelty_and_analogs(echo_cand, [prior, future_leak])
    assert out["is_repeated_narrative"] is True
    assert out["novelty_score"] < 0.35
    analog_ids = [a["event_id"] for a in out["historical_analogs"]]
    assert "E_HIST" in analog_ids
    assert "E_FUTURE" not in analog_ids


def test_source_tier_and_sentiment_disagreement():
    ts = IST.localize(datetime(2026, 3, 5, 11, 0))
    official = MarketEventRecord(
        event_id="E_OFF",
        company_id="HDFCBANK",
        symbol="HDFCBANK.NS",
        event_category=EventCategory.REGULATORY_DEVELOPMENT,
        source="rbi",
        source_reliability=0.97,
        publication_timestamp=ts,
        event_timestamp=ts,
        event_description="RBI compliance notice clarifies corrective norms",
        sentiment_score=-0.6,
        extraction_confidence=0.85,
        verification_status=VerificationStatus.EXCHANGE_CORROBORATED,
    )
    blog = MarketEventRecord(
        event_id="E_BLOG",
        company_id="HDFCBANK",
        symbol="HDFCBANK.NS",
        event_category=EventCategory.REGULATORY_DEVELOPMENT,
        source="social_unverified",
        source_reliability=0.35,
        publication_timestamp=ts + timedelta(minutes=20),
        event_timestamp=ts,
        event_description="Bank growth unaffected strong rally expected",
        sentiment_score=0.8,
        extraction_confidence=0.60,
        verification_status=VerificationStatus.UNVERIFIED,
    )
    assert classify_source_tier("rbi") == "PRIMARY_OFFICIAL"
    assert classify_source_tier("social_unverified") == "UNVERIFIED_AGGREGATOR"
    rep = analyze_sentiment_disagreement([official, blog])
    assert rep["disputed"] is True
    assert rep["primary_vs_secondary_gap"] == 1.4
