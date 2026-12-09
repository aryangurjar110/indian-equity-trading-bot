"""ApexQuant V2 Phase 2 Tests: Corporate Actions, PIT Universe, Outlier Audits, Parquet/DuckDB, Honest DB Fallback."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from apexquant.core.schemas import CorporateActionRecord
from apexquant.data import AnalyticalDatasetStore, MetadataStore, audit_ohlcv_dataframe
from apexquant.data.storage.metadata_store import SCHEMA_VERSION
from apexquant.market import PointInTimeUniverse, adjust_ohlcv_for_actions, resolve_sector
from indian_equity_agent.market_data.calendar import IST


def test_corporate_action_split_and_dividend_continuity():
    dates = pd.to_datetime(
        [
            IST.localize(datetime(2025, 3, 10, 15, 30)),
            IST.localize(datetime(2025, 3, 11, 15, 30)),
            IST.localize(datetime(2025, 3, 12, 15, 30)),
            IST.localize(datetime(2025, 3, 13, 15, 30)),
        ]
    )
    # 2:1 split on 2025-03-12 drops nominal price from 2000 to 1000 cleanly without return shock once adjusted
    raw = pd.DataFrame(
        {
            "open": [1990.0, 2000.0, 1000.0, 1010.0],
            "high": [2010.0, 2015.0, 1012.0, 1020.0],
            "low": [1985.0, 1995.0, 995.0, 1005.0],
            "close": [2000.0, 2000.0, 1000.0, 1010.0],
            "volume": [1000, 1000, 2000, 2200],
        },
        index=dates,
    )
    actions = [
        CorporateActionRecord(
            symbol="RELIANCE.NS",
            action_type="SPLIT",
            ex_date=IST.localize(datetime(2025, 3, 12, 9, 15)),
            ratio_or_amount=2.0,
        ),
        CorporateActionRecord(
            symbol="RELIANCE.NS",
            action_type="DIVIDEND",
            ex_date=IST.localize(datetime(2025, 3, 13, 9, 15)),
            ratio_or_amount=10.0,
        ),
    ]
    adj_df, applied = adjust_ohlcv_for_actions(raw, actions, adjust_dividends=True)
    assert applied is True
    # Adjusted bar prior to 2:1 split matches ~990.0 (1000 * (1000-10)/1000), continuous across split
    assert adj_df["close"].iloc[1] == pytest.approx(990.0, rel=1e-4)
    assert adj_df["volume"].iloc[1] == 2000


def test_point_in_time_universe_prevents_survivorship_bias():
    uni = PointInTimeUniverse()
    before_merger = [c.symbol for c in uni.constituents_at(date(2022, 6, 1))]
    after_merger = [c.symbol for c in uni.constituents_at(date(2024, 6, 1))]
    early_pre_irfc = [c.symbol for c in uni.constituents_at(date(2020, 6, 1))]

    assert "HDFC.NS" in before_merger
    assert "HDFC.NS" not in after_merger
    assert "IRFC.NS" not in early_pre_irfc
    assert "IRFC.NS" in after_merger

    audit = uni.survivorship_audit(date(2020, 1, 1), date(2025, 1, 1))
    assert "HDFC.NS" in audit["delisted_or_merged_in_window"]
    assert "MINDTREE.NS" in audit["delisted_or_merged_in_window"]
    assert "IRFC.NS" in audit["late_listings_in_window"]
    assert len(audit["warnings"]) >= 2
    assert resolve_sector("hdfcbank") == "Financials"


def test_outlier_jump_detection_and_duckdb_parquet_storage(tmp_path):
    dates = pd.to_datetime(
        [
            IST.localize(datetime(2026, 2, 2, 15, 30)),
            IST.localize(datetime(2026, 2, 3, 15, 30)),
            IST.localize(datetime(2026, 2, 4, 15, 30)),
        ]
    )
    df = pd.DataFrame(
        {
            "open": [100.0, 140.0, 142.0],
            "high": [101.0, 142.0, 143.0],
            "low": [99.0, 139.0, 140.0],
            "close": [100.0, 140.0, 141.0],
            "volume": [1000, 1500, 1600],
        },
        index=dates,
    )
    clean, rep = audit_ohlcv_dataframe("TEST.NS", df, "mock", "v1", reference_time=dates[-1])
    assert rep.outlier_jump_count == 1
    assert any("unexplained adjacent close jumps" in w for w in rep.warnings)

    store = AnalyticalDatasetStore(base_dir=tmp_path / "datasets")
    assert store.has_pyarrow is True
    assert store.has_duckdb is True
    saved = store.save_dataset("historical_ohlcv/TEST.NS_1d", clean)
    assert saved["format"] == "parquet"
    assert saved["path"].exists()

    res = store.query_parquet_file(saved["path"], sql_where="close >= 140.0")
    assert len(res) == 2

    sql_agg = store.query_dataframe(clean, "SELECT COUNT(*) AS cnt, MAX(close) AS max_c FROM dataset")
    assert int(sql_agg["cnt"].iloc[0]) == 3
    assert float(sql_agg["max_c"].iloc[0]) == pytest.approx(141.0)


def test_metadata_store_honest_postgres_fallback(tmp_path):
    store = MetadataStore(
        db_path=tmp_path / "meta.db",
        postgres_dsn="postgresql://invalid_user:bad@127.0.0.1:1/nonexistent_db",
    )
    assert store.backend == "sqlite_fallback"
    assert store.backend_fallback_reason is not None
    store.register_company("RELIANCE.NS", "Reliance Industries", sector="Energy")
    assert store.get_schema_version() == SCHEMA_VERSION
    assert store.get_schema_version() >= 3
