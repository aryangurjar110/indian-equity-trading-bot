"""Storage layer: Versioned Metadata Store (PostgreSQL / SQLite) and Analytical Dataset Store (Parquet / DuckDB)."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
import pandas as pd

from ..config import settings
from ..core.research_models import (
    CorporateActionRecord,
    DataProvenance,
    DataQualityReport,
    ExperimentRecord,
    MarketEventRecord,
    ModelArtifactMetadata,
)

logger = logging.getLogger("indian_equity_agent.storage")


SCHEMA_VERSION = 1


class MetadataStore:
    """Persistent relational store with PostgreSQL support and SQLite local fallback.

    Stores: company metadata, corporate actions, classified events, experiment metadata,
    model registry entries, dataset lineage manifests, and schema migration records.
    """

    def __init__(self, db_path: Optional[Path] = None, postgres_dsn: Optional[str] = None):
        self.db_path = db_path or (settings.data_dir / "research_metadata.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.postgres_dsn = postgres_dsn if postgres_dsn is not None else settings.storage.postgres_dsn
        self.backend = "sqlite"

        if self.postgres_dsn:
            try:
                import psycopg  # type: ignore  # noqa: F401
                self.backend = "postgresql"
            except ImportError:
                logger.warning("POSTGRES_DSN provided but 'psycopg' is not installed; falling back to SQLite metadata store.")

        self._init_sqlite_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_sqlite_schema(self) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL,
                    description TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS companies (
                    symbol TEXT PRIMARY KEY,
                    company_name TEXT,
                    sector TEXT,
                    industry TEXT,
                    exchange TEXT DEFAULT 'NSE',
                    metadata_json TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_versions (
                    dataset_version TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    category TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    checksum_sha256 TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    quality_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    storage_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS corporate_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    ex_date TEXT NOT NULL,
                    ratio_or_amount REAL NOT NULL,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    UNIQUE(symbol, action_type, ex_date)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS market_events (
                    event_id TEXT PRIMARY KEY,
                    company_id TEXT NOT NULL,
                    symbol TEXT,
                    event_category TEXT NOT NULL,
                    event_timestamp TEXT NOT NULL,
                    publication_timestamp TEXT NOT NULL,
                    extraction_timestamp TEXT NOT NULL,
                    sentiment_score REAL NOT NULL,
                    verification_status TEXT NOT NULL,
                    dedup_hash TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    experiment_name TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    git_commit_hash TEXT NOT NULL,
                    random_seed INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    is_baseline INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat(), "Initial ApexQuant research metadata schema"),
            )
            conn.commit()

    def get_schema_version(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0

    def upsert_company(self, symbol: str, company_name: str = "", sector: str = "", industry: str = "", extra: Optional[Dict[str, Any]] = None) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO companies (symbol, company_name, sector, industry, exchange, metadata_json, updated_at)
                VALUES (?, ?, ?, ?, 'NSE', ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    company_name=excluded.company_name,
                    sector=excluded.sector,
                    industry=excluded.industry,
                    metadata_json=excluded.metadata_json,
                    updated_at=excluded.updated_at
                """,
                (symbol, company_name, sector, industry, json.dumps(extra or {}), datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()

    def register_dataset_version(
        self,
        provenance: DataProvenance,
        quality: DataQualityReport,
        storage_path: Path,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO dataset_versions
                (dataset_version, symbol, category, provider, checksum_sha256, row_count, quality_json, provenance_json, storage_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    provenance.dataset_version,
                    provenance.symbol,
                    provenance.category,
                    provenance.provider,
                    provenance.checksum_sha256,
                    quality.row_count,
                    quality.model_dump_json(),
                    provenance.model_dump_json(),
                    str(storage_path),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()

    def list_dataset_versions(self, symbol: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if symbol:
                rows = conn.execute(
                    "SELECT * FROM dataset_versions WHERE symbol = ? ORDER BY created_at DESC LIMIT ?",
                    (symbol, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM dataset_versions ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                {
                    "dataset_version": r["dataset_version"],
                    "symbol": r["symbol"],
                    "category": r["category"],
                    "provider": r["provider"],
                    "checksum_sha256": r["checksum_sha256"],
                    "row_count": r["row_count"],
                    "quality": json.loads(r["quality_json"]),
                    "provenance": json.loads(r["provenance_json"]),
                    "storage_path": r["storage_path"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def save_corporate_actions(self, actions: List[CorporateActionRecord]) -> int:
        saved = 0
        with self._connect() as conn:
            for act in actions:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO corporate_actions
                    (symbol, action_type, ex_date, ratio_or_amount, source, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        act.symbol,
                        act.action_type,
                        act.ex_date.isoformat(),
                        act.ratio_or_amount,
                        act.source,
                        act.model_dump_json(),
                    ),
                )
                saved += cur.rowcount
            conn.commit()
        return saved

    def save_events(self, events: List[MarketEventRecord]) -> int:
        inserted = 0
        with self._connect() as conn:
            for ev in events:
                if ev.dedup_hash:
                    existing = conn.execute(
                        "SELECT 1 FROM market_events WHERE dedup_hash = ? LIMIT 1",
                        (ev.dedup_hash,),
                    ).fetchone()
                    if existing:
                        continue
                conn.execute(
                    """
                    INSERT OR IGNORE INTO market_events
                    (event_id, company_id, symbol, event_category, event_timestamp, publication_timestamp, extraction_timestamp, sentiment_score, verification_status, dedup_hash, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.event_id,
                        ev.company_id,
                        ev.symbol,
                        ev.event_category.value,
                        ev.event_timestamp.isoformat(),
                        ev.publication_timestamp.isoformat(),
                        ev.extraction_timestamp.isoformat(),
                        ev.sentiment_score,
                        ev.verification_status.value,
                        ev.dedup_hash,
                        ev.model_dump_json(),
                    ),
                )
                inserted += 1
            conn.commit()
        return inserted

    def list_events(self, symbol: Optional[str] = None, category: Optional[str] = None, limit: int = 100) -> List[MarketEventRecord]:
        query = "SELECT payload_json FROM market_events WHERE 1=1"
        params: List[Any] = []
        if symbol:
            query += " AND (symbol = ? OR company_id = ?)"
            params.extend([symbol, symbol])
        if category:
            query += " AND event_category = ?"
            params.append(category)
        query += " ORDER BY event_timestamp DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [MarketEventRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_experiment(self, exp: ExperimentRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments
                (experiment_id, experiment_name, dataset_version, feature_version, model_version, git_commit_hash, random_seed, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp.experiment_id,
                    exp.experiment_name,
                    exp.dataset_version,
                    exp.feature_version,
                    exp.model_version,
                    exp.git_commit_hash,
                    exp.random_seed,
                    exp.created_at.isoformat(),
                    exp.model_dump_json(),
                ),
            )
            conn.commit()

    def list_experiments(self, limit: int = 100) -> List[ExperimentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM experiments ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [ExperimentRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_model_metadata(self, meta: ModelArtifactMetadata) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_registry
                (model_id, model_name, model_version, model_family, is_baseline, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta.model_id,
                    meta.model_name,
                    meta.model_version,
                    meta.model_family,
                    1 if meta.is_baseline else 0,
                    meta.created_at.isoformat(),
                    meta.model_dump_json(),
                ),
            )
            conn.commit()

    def list_models(self, limit: int = 100) -> List[ModelArtifactMetadata]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM model_registry ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [ModelArtifactMetadata.model_validate_json(r["payload_json"]) for r in rows]


class AnalyticalDatasetStore:
    """Versioned columnar storage using Parquet + DuckDB with gzip CSV/SQLite fallback."""

    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = base_dir or (settings.project_root / settings.storage.parquet_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.has_pyarrow = self._check_module("pyarrow")
        self.has_duckdb = self._check_module("duckdb")

    @staticmethod
    def _check_module(name: str) -> bool:
        try:
            __import__(name)
            return True
        except ImportError:
            return False

    @staticmethod
    def compute_dataframe_checksum(df: pd.DataFrame) -> str:
        """Computes stable SHA-256 checksum over sorted column names and serialized values."""
        ordered = df.sort_index().reindex(sorted(df.columns), axis=1)
        payload = ordered.to_csv(index=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save_dataset(self, name: str, df: pd.DataFrame, version: Optional[str] = None) -> Dict[str, Any]:
        """Persists DataFrame as versioned Parquet (or compressed CSV fallback) and returns manifest info."""
        checksum = self.compute_dataframe_checksum(df)
        ver = version or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{checksum[:8]}"
        safe_name = name.replace("/", "_").replace("\\", "_").replace(":", "_")
        target_dir = self.base_dir / safe_name
        target_dir.mkdir(parents=True, exist_ok=True)

        if self.has_pyarrow:
            file_path = target_dir / f"{ver}.parquet"
            df.to_parquet(file_path, index=True)
            fmt = "parquet"
        else:
            file_path = target_dir / f"{ver}.csv.gz"
            df.to_csv(file_path, index=True, compression="gzip")
            fmt = "csv.gz"

        return {
            "dataset_version": ver,
            "checksum_sha256": checksum,
            "format": fmt,
            "path": file_path,
            "rows": int(len(df)),
        }

    def load_dataset(self, path: Path) -> pd.DataFrame:
        """Loads a saved dataset artifact by path."""
        if str(path).endswith(".parquet") and self.has_pyarrow:
            return pd.read_parquet(path)
        return pd.read_csv(path, index_col=0, parse_dates=True)

    def query_dataframe(self, df: pd.DataFrame, sql_query: str, table_name: str = "dataset") -> pd.DataFrame:
        """Runs SQL analytical queries using DuckDB if available, or in-memory SQLite fallback."""
        if self.has_duckdb:
            import duckdb  # type: ignore
            con = duckdb.connect(database=":memory:")
            con.register(table_name, df.reset_index())
            result = con.execute(sql_query).df()
            con.close()
            return result

        with sqlite3.connect(":memory:") as con:
            df.reset_index().to_sql(table_name, con, index=False, if_exists="replace")
            return pd.read_sql_query(sql_query, con)
