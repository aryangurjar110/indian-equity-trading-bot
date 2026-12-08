"""Phase 2 Tests: Provenance, Dataset Versioning, Quality Audits, Provider Fallback, and Storage."""

from datetime import datetime, timedelta
import pandas as pd
import pytest

from indian_equity_agent.core.models import Bar, Instrument, Tick
from indian_equity_agent.data_platform import MarketDataPipeline
from indian_equity_agent.data_platform.catalog import resolve_sector
from indian_equity_agent.market_data.base_source import MarketDataSource
from indian_equity_agent.market_data.calendar import IST
from indian_equity_agent.market_data.mock_live_source import MockMarketDataSource
from indian_equity_agent.storage import AnalyticalDatasetStore, MetadataStore


class FailingProvider(MarketDataSource):
    def get_historical_bars(self, symbol, start_date=None, end_date=None, interval="1d", limit=None, **kwargs):
        raise RuntimeError("429 Too Many Requests from upstream API")

    def get_quote(self, symbol):
        raise RuntimeError("Unavailable")

    def get_instrument(self, symbol):
        raise RuntimeError("Unavailable")


def test_audit_ohlcv_removes_duplicates_sorts_and_excludes_invalid(tmp_path):
    store = MetadataStore(db_path=tmp_path / "meta.db")
    ast = AnalyticalDatasetStore(base_dir=tmp_path / "ds")
    pipe = MarketDataPipeline(metadata_store=store, analytical_store=ast)

    t0 = IST.localize(datetime(2026, 9, 1, 9, 15))
    t1 = t0 + timedelta(days=1)
    t2 = t0 + timedelta(days=2)

    # Deliberately out-of-order, duplicated t1, and corrupted OHLC (high < low) at index 3
    df = pd.DataFrame({
        "symbol": ["RELIANCE", "RELIANCE", "RELIANCE", "RELIANCE"],
        "open": [100.0, 102.0, 102.5, 105.0],
        "high": [103.0, 104.0, 104.5, 90.0],  # Invalid high < low on row 3
        "low": [99.0, 101.0, 101.0, 100.0],
        "close": [101.0, 103.0, 103.5, 102.0],
        "volume": [1000, 1200, 1500, 1000],
    }, index=[t1, t0, t1, t2])

    clean, report = pipe.audit_ohlcv_dataframe("RELIANCE", df, provider="unit_test", dataset_version="v_test")
    assert report.duplicate_timestamp_count == 1
    assert report.invalid_ohlc_count == 1
    assert report.non_monotonic_timestamp_count >= 1
    assert len(clean) == 2
    assert clean.index.is_monotonic_increasing


def test_provider_fallback_and_versioned_persistence(tmp_path):
    store = MetadataStore(db_path=tmp_path / "meta.db")
    ast = AnalyticalDatasetStore(base_dir=tmp_path / "ds")
    pipe = MarketDataPipeline(
        providers={
            "broken_primary": FailingProvider(),
            "mock_backup": MockMarketDataSource(seed=7),
        },
        metadata_store=store,
        analytical_store=ast,
        min_request_interval_seconds=0.0,
    )

    df, prov, qual = pipe.ingest_ohlcv(
        symbol="RELIANCE",
        category="historical_ohlcv",
        interval="1d",
        start_date=IST.localize(datetime(2026, 8, 1)),
        end_date=IST.localize(datetime(2026, 9, 1)),
        provider_priority=["broken_primary", "mock_backup"],
        persist=True,
    )

    assert not df.empty
    assert prov.provider == "mock_backup"
    assert len(prov.checksum_sha256) == 64
    assert pipe.provider_health["broken_primary"].failure_count == 1
    assert pipe.provider_health["mock_backup"].success_count == 1

    versions = store.list_dataset_versions(symbol="RELIANCE")
    assert len(versions) == 1
    assert versions[0]["checksum_sha256"] == prov.checksum_sha256

    loaded = ast.load_dataset(path=tmp_path / "ds" / "historical_ohlcv_RELIANCE_1d" / f"{prov.dataset_version}.{ 'parquet' if ast.has_pyarrow else 'csv.gz' }")
    assert len(loaded) == len(df)

    # Analytical SQL query test (DuckDB or SQLite fallback)
    qdf = ast.query_dataframe(df, "SELECT COUNT(*) AS n, AVG(close) AS avg_close FROM dataset")
    assert int(qdf["n"].iloc[0]) == len(df)


def test_unavailable_provider_never_fabricates_data(tmp_path):
    store = MetadataStore(db_path=tmp_path / "meta.db")
    ast = AnalyticalDatasetStore(base_dir=tmp_path / "ds")
    pipe = MarketDataPipeline(
        providers={"broken": FailingProvider()},
        metadata_store=store,
        analytical_store=ast,
        min_request_interval_seconds=0.0,
    )
    df, prov, qual = pipe.ingest_ohlcv("TCS", provider_priority=["broken"])
    assert df.empty
    assert prov.is_complete is False
    assert qual.row_count == 0
    assert resolve_sector("TCS") == "IT"
