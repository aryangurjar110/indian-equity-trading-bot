"""Data Acquisition, Provider Abstraction, Provenance, Quality Auditing, and Rate-Limiting Pipeline."""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import pandas as pd

from ..config import settings
from ..core.models import Bar
from ..core.research_models import (
    CorporateActionRecord,
    DataProvenance,
    DataQualityReport,
)
from ..market_data.base_source import MarketDataSource
from ..market_data.calendar import IndianMarketCalendar
from ..market_data.validator import MarketDataValidator
from ..storage import AnalyticalDatasetStore, MetadataStore

logger = logging.getLogger("indian_equity_agent.data_platform")


class ProviderHealth:
    """Tracks reliability, request counts, rate-limit cooldowns, and failure streaks per provider."""

    def __init__(self, name: str):
        self.name = name
        self.success_count = 0
        self.failure_count = 0
        self.last_error: Optional[str] = None
        self.last_success_at: Optional[datetime] = None
        self.rate_limited_until: float = 0.0

    @property
    def reliability_score(self) -> float:
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.85
        return round((self.success_count + 1.0) / (total + 2.0), 3)

    def record_success(self) -> None:
        self.success_count += 1
        self.last_error = None
        self.last_success_at = datetime.now(timezone.utc)

    def record_failure(self, err: str, is_rate_limit: bool = False, backoff_seconds: float = 15.0) -> None:
        self.failure_count += 1
        self.last_error = err
        if is_rate_limit:
            self.rate_limited_until = time.time() + backoff_seconds


class MarketDataPipeline:
    """Centralized, provenance-aware market data acquisition & validation orchestrator."""

    def __init__(
        self,
        providers: Optional[Dict[str, MarketDataSource]] = None,
        metadata_store: Optional[MetadataStore] = None,
        analytical_store: Optional[AnalyticalDatasetStore] = None,
        validator: Optional[MarketDataValidator] = None,
        min_request_interval_seconds: float = 0.05,
    ):
        self.providers: Dict[str, MarketDataSource] = providers or {}
        self.provider_health: Dict[str, ProviderHealth] = {
            name: ProviderHealth(name) for name in self.providers
        }
        self.metadata_store = metadata_store or MetadataStore()
        self.analytical_store = analytical_store or AnalyticalDatasetStore()
        self.validator = validator or MarketDataValidator()
        self.min_request_interval_seconds = min_request_interval_seconds
        self._last_request_ts: Dict[str, float] = {}

    def register_provider(self, name: str, provider: MarketDataSource) -> None:
        self.providers[name] = provider
        if name not in self.provider_health:
            self.provider_health[name] = ProviderHealth(name)

    def _throttle(self, provider_name: str) -> None:
        now = time.time()
        health = self.provider_health.get(provider_name)
        if health and now < health.rate_limited_until:
            time.sleep(min(1.0, health.rate_limited_until - now))
        prev = self._last_request_ts.get(provider_name, 0.0)
        elapsed = now - prev
        if elapsed < self.min_request_interval_seconds:
            time.sleep(self.min_request_interval_seconds - elapsed)
        self._last_request_ts[provider_name] = time.time()

    @staticmethod
    def bars_to_dataframe(bars: List[Bar]) -> pd.DataFrame:
        """Normalizes timestamps to IST and builds structured OHLCV DataFrame without synthesizing rows."""
        if not bars:
            return pd.DataFrame(columns=["symbol", "open", "high", "low", "close", "volume", "oi"])

        rows = []
        for b in bars:
            ist_ts = IndianMarketCalendar.to_ist(b.timestamp)
            rows.append({
                "timestamp": ist_ts,
                "symbol": b.symbol.strip().upper(),
                "open": float(b.open),
                "high": float(b.high),
                "low": float(b.low),
                "close": float(b.close),
                "volume": int(b.volume),
                "oi": int(b.oi or 0),
            })
        df = pd.DataFrame(rows)
        df.set_index("timestamp", inplace=True)
        return df

    def audit_ohlcv_dataframe(
        self,
        symbol: str,
        df: pd.DataFrame,
        provider: str,
        dataset_version: str,
        expected_rows: Optional[int] = None,
        stale_threshold_seconds: float = 86400.0 * 3,
        reference_time: Optional[datetime] = None,
    ) -> Tuple[pd.DataFrame, DataQualityReport]:
        """Performs missing-data, duplicate-timestamp, monotonicity, OHLC structural, and staleness audits.

        Returns (deduplicated_sorted_clean_df, DataQualityReport). Does NOT fabricate missing bars.
        """
        warnings: List[str] = []
        if df.empty:
            report = DataQualityReport(
                symbol=symbol,
                dataset_version=dataset_version,
                provider=provider,
                row_count=0,
                source_completeness_pct=0.0,
                is_stale=True,
                warnings=["Empty dataset retrieved from provider"],
            )
            return df.copy(), report

        work = df.copy()
        work.index = pd.to_datetime(work.index)
        if work.index.tz is None:
            work.index = work.index.tz_localize("Asia/Kolkata")
        else:
            work.index = work.index.tz_convert("Asia/Kolkata")

        non_mono = (
            int((work.index.to_series().diff().dropna() < pd.Timedelta(0)).sum())
            if len(work) > 1
            else 0
        )
        dup_count = int(work.index.duplicated().sum())
        if dup_count > 0:
            warnings.append(f"Detected and removed {dup_count} duplicate timestamp rows.")
            work = work[~work.index.duplicated(keep="last")]

        if not work.index.is_monotonic_increasing:
            work = work.sort_index()
            warnings.append("Input timestamps were non-monotonic; sorted chronologically.")

        numeric_cols = [c for c in ("open", "high", "low", "close", "volume") if c in work.columns]
        missing_count = int(work[numeric_cols].isna().sum().sum())
        total_cells = max(1, len(work) * len(numeric_cols))
        missing_pct = round(missing_count / total_cells * 100.0, 2)
        if missing_count > 0:
            warnings.append(f"Found {missing_count} missing OHLCV cells ({missing_pct}%).")

        invalid_mask = (
            (work["open"] <= 0)
            | (work["high"] <= 0)
            | (work["low"] <= 0)
            | (work["close"] <= 0)
            | (work["high"] < work["low"])
            | (work["high"] < work[["open", "close"]].max(axis=1))
            | (work["low"] > work[["open", "close"]].min(axis=1))
            | (work["volume"] < 0)
        )
        invalid_count = int(invalid_mask.fillna(True).sum())
        if invalid_count > 0:
            warnings.append(f"Excluded {invalid_count} rows failing OHLC structural integrity invariants.")
            work = work[~invalid_mask.fillna(True)]

        ref_dt = IndianMarketCalendar.to_ist(reference_time or IndianMarketCalendar.now_ist())
        stale_age: Optional[float] = None
        is_stale = False
        if not work.empty:
            last_ts = work.index[-1].to_pydatetime()
            stale_age = round((ref_dt - last_ts).total_seconds(), 2)
            if stale_age > stale_threshold_seconds:
                is_stale = True
                warnings.append(f"Latest observation is {stale_age:.0f}s old (> threshold {stale_threshold_seconds:.0f}s).")

        completeness = 100.0
        if expected_rows and expected_rows > 0:
            completeness = round(min(100.0, (len(work) / expected_rows) * 100.0), 2)

        report = DataQualityReport(
            symbol=symbol,
            dataset_version=dataset_version,
            provider=provider,
            row_count=int(len(work)),
            missing_value_count=missing_count,
            missingness_pct=missing_pct,
            duplicate_timestamp_count=dup_count,
            invalid_ohlc_count=invalid_count,
            non_monotonic_timestamp_count=non_mono,
            stale_age_seconds=stale_age,
            is_stale=is_stale,
            source_completeness_pct=completeness,
            warnings=warnings,
        )
        return work, report

    def ingest_ohlcv(
        self,
        symbol: str,
        category: str = "historical_ohlcv",
        interval: str = "1d",
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        provider_priority: Optional[List[str]] = None,
        persist: bool = True,
    ) -> Tuple[pd.DataFrame, DataProvenance, DataQualityReport]:
        """Fetches OHLCV from registered providers in fallback order, validates, versions, and optionally stores."""
        order = provider_priority or list(self.providers.keys())
        last_error = "No data providers configured"

        for name in order:
            source = self.providers.get(name)
            if source is None:
                continue
            self._throttle(name)
            try:
                bars = source.get_historical_bars(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    interval=interval,
                )
                raw_df = self.bars_to_dataframe(bars)
                if raw_df.empty:
                    self.provider_health[name].record_failure("Empty OHLCV result")
                    last_error = f"{name} returned empty OHLCV for {symbol}"
                    continue

                self.provider_health[name].record_success()
                checksum = self.analytical_store.compute_dataframe_checksum(raw_df)
                dataset_version = f"{symbol.replace('.', '_')}_{interval}_{checksum[:10]}"

                clean_df, quality = self.audit_ohlcv_dataframe(
                    symbol=symbol,
                    df=raw_df,
                    provider=name,
                    dataset_version=dataset_version,
                )

                limitations = list(quality.warnings)
                if category == "intraday_ohlcv":
                    limitations.append(
                        "Free providers may provide incomplete historical intraday coverage and typically omit order-book depth."
                    )

                provenance = DataProvenance(
                    provider=name,
                    dataset_version=dataset_version,
                    symbol=symbol,
                    category=category,  # type: ignore[arg-type]
                    is_adjusted=False,
                    is_complete=(quality.source_completeness_pct >= 95.0 and not quality.is_stale),
                    reliability_score=self.provider_health[name].reliability_score,
                    checksum_sha256=self.analytical_store.compute_dataframe_checksum(clean_df) if not clean_df.empty else checksum,
                    limitations=limitations,
                )

                if persist and not clean_df.empty:
                    saved = self.analytical_store.save_dataset(
                        name=f"{category}/{symbol}_{interval}",
                        df=clean_df,
                        version=dataset_version,
                    )
                    self.metadata_store.register_dataset_version(
                        provenance=provenance,
                        quality=quality,
                        storage_path=saved["path"],
                    )

                return clean_df, provenance, quality

            except Exception as e:
                err_s = str(e)
                is_rl = "429" in err_s or "rate" in err_s.lower()
                if name in self.provider_health:
                    self.provider_health[name].record_failure(err_s, is_rate_limit=is_rl)
                last_error = f"{name} error: {err_s}"
                logger.warning("Data ingestion failed on provider %s for %s: %s", name, symbol, err_s)

        # Return explicit empty provenance without fabricating OHLCV bars
        empty_df = pd.DataFrame(columns=["symbol", "open", "high", "low", "close", "volume", "oi"])
        empty_prov = DataProvenance(
            provider="none",
            dataset_version=f"{symbol.replace('.', '_')}_unavailable",
            symbol=symbol,
            category=category,  # type: ignore[arg-type]
            is_complete=False,
            reliability_score=0.0,
            limitations=[last_error, "No data fabricated for unavailable range."],
        )
        empty_qual = DataQualityReport(
            symbol=symbol,
            dataset_version=empty_prov.dataset_version,
            provider="none",
            row_count=0,
            source_completeness_pct=0.0,
            is_stale=True,
            warnings=[last_error],
        )
        return empty_df, empty_prov, empty_qual

    def fetch_corporate_actions_yfinance(self, symbol: str) -> List[CorporateActionRecord]:
        """Fetches real dividend/split history via yfinance when reachable; returns [] cleanly if unavailable."""
        records: List[CorporateActionRecord] = []
        try:
            import yfinance as yf
            fmt = symbol if symbol.endswith((".NS", ".BO")) else f"{symbol}.NS"
            t = yf.Ticker(fmt)
            actions = getattr(t, "actions", None)
            if actions is not None and not actions.empty:
                for idx, row in actions.iterrows():
                    dt = IndianMarketCalendar.to_ist(pd.to_datetime(idx).to_pydatetime())
                    div = float(row.get("Dividends", 0.0) or 0.0)
                    split = float(row.get("Stock Splits", 0.0) or 0.0)
                    if div > 0:
                        records.append(CorporateActionRecord(
                            symbol=symbol,
                            action_type="DIVIDEND",
                            ex_date=dt,
                            ratio_or_amount=div,
                            source="yfinance",
                        ))
                    if split > 0:
                        records.append(CorporateActionRecord(
                            symbol=symbol,
                            action_type="SPLIT",
                            ex_date=dt,
                            ratio_or_amount=split,
                            source="yfinance",
                        ))
            if records:
                self.metadata_store.save_corporate_actions(records)
        except Exception as e:
            logger.info("Corporate action fetch unavailable for %s: %s", symbol, e)
        return records

    def get_observability_snapshot(self) -> Dict[str, Any]:
        """Returns live provider reliability, dataset coverage, and storage status."""
        versions = self.metadata_store.list_dataset_versions(limit=25)
        return {
            "storage": {
                "metadata_backend": self.metadata_store.backend,
                "schema_version": self.metadata_store.get_schema_version(),
                "analytical_engine": "duckdb" if self.analytical_store.has_duckdb else "sqlite_fallback",
                "dataset_format": "parquet" if self.analytical_store.has_pyarrow else "csv.gz",
            },
            "providers": {
                name: {
                    "reliability_score": h.reliability_score,
                    "success_count": h.success_count,
                    "failure_count": h.failure_count,
                    "last_error": h.last_error,
                }
                for name, h in self.provider_health.items()
            },
            "recent_datasets": versions,
        }
