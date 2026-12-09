"""Relational Metadata Store supporting SQLite and real PostgreSQL backends."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from ...core.config import settings
from ...core.schemas import (
    CorporateActionRecord,
    DataProvenance,
    DataQualityReport,
    ExperimentRecord,
    MarketEventRecord,
    ModelArtifactMetadata,
)

logger = logging.getLogger("apexquant.data.storage.metadata")

SCHEMA_VERSION = 3

_DDL_SQLITE = [
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL,
        description TEXT NOT NULL
    )
    """,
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
    """,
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
    """,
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
    """,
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
    """,
    """
    CREATE TABLE IF NOT EXISTS experiments (
        experiment_id TEXT PRIMARY KEY,
        experiment_name TEXT NOT NULL,
        dataset_version TEXT NOT NULL,
        feature_version TEXT NOT NULL,
        model_version TEXT NOT NULL,
        git_commit_hash TEXT,
        random_seed INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )
    """,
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
    """,
    """
    CREATE TABLE IF NOT EXISTS falsify_reports (
        batch_id TEXT PRIMARY KEY,
        data_source_type TEXT NOT NULL,
        date_range TEXT NOT NULL,
        seed INTEGER NOT NULL,
        total_generated INTEGER NOT NULL,
        falsified_count INTEGER NOT NULL,
        inconclusive_count INTEGER NOT NULL,
        survived_provisional_count INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )
    """,
]

_DDL_POSTGRES = [
    stmt.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY").replace("REAL", "DOUBLE PRECISION")
    for stmt in _DDL_SQLITE
]


class MetadataStore:
    """Persistent relational store with true PostgreSQL dialect support and honest SQLite fallback."""

    def __init__(self, db_path: Optional[Path] = None, postgres_dsn: Optional[str] = None):
        self.db_path = db_path or (settings.data_dir / "research_metadata.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.postgres_dsn = postgres_dsn if postgres_dsn is not None else settings.storage.postgres_dsn
        self.backend: str = "sqlite"
        self.backend_fallback_reason: Optional[str] = None

        if self.postgres_dsn:
            if self._try_init_postgres():
                self.backend = "postgresql"
            else:
                self.backend = "sqlite_fallback"
                self._init_sqlite_schema()
        else:
            self._init_sqlite_schema()

    def _ph(self) -> str:
        return "%s" if self.backend == "postgresql" else "?"

    def _try_init_postgres(self) -> bool:
        try:
            import psycopg  # type: ignore
            from psycopg.rows import dict_row  # type: ignore

            with psycopg.connect(self.postgres_dsn, row_factory=dict_row, connect_timeout=3) as conn:
                with conn.cursor() as cur:
                    for stmt in _DDL_POSTGRES:
                        cur.execute(stmt)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, applied_at, description) "
                        "VALUES (%s, %s, %s) ON CONFLICT (version) DO NOTHING",
                        (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat(), "ApexQuant V2 schema"),
                    )
                conn.commit()
            return True
        except Exception as e:
            self.backend_fallback_reason = str(e)
            logger.warning("PostgreSQL initialization unavailable (%s); falling back honestly to SQLite.", e)
            return False

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self.backend == "postgresql":
            import psycopg  # type: ignore
            from psycopg.rows import dict_row  # type: ignore

            conn = psycopg.connect(self.postgres_dsn, row_factory=dict_row)
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        else:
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
            for stmt in _DDL_SQLITE:
                cur.execute(stmt)
            cur.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat(), "ApexQuant V2 schema"),
            )

    def _exec_write(self, sql_sqlite: str, sql_pg: str, params: tuple[Any, ...]) -> int:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql_pg if self.backend == "postgresql" else sql_sqlite, params)
            return int(getattr(cur, "rowcount", 0) or 0)

    def _exec_fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        if self.backend == "postgresql":
            sql = sql.replace("?", "%s")
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            rows = cur.fetchall()
            return [dict(r) for r in rows]

    def get_schema_version(self) -> int:
        rows = self._exec_fetchall("SELECT MAX(version) AS v FROM schema_migrations")
        return int(rows[0]["v"]) if rows and rows[0].get("v") is not None else 0

    def register_company(
        self,
        symbol: str,
        company_name: str,
        sector: str = "Unclassified",
        industry: str = "Unknown",
        exchange: str = "NSE",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        params = (
            symbol,
            company_name,
            sector,
            industry,
            exchange,
            json.dumps(metadata or {}),
            datetime.now(timezone.utc).isoformat(),
        )
        self._exec_write(
            """
            INSERT OR REPLACE INTO companies
            (symbol, company_name, sector, industry, exchange, metadata_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            """
            INSERT INTO companies
            (symbol, company_name, sector, industry, exchange, metadata_json, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (symbol) DO UPDATE SET
              company_name=EXCLUDED.company_name, sector=EXCLUDED.sector,
              industry=EXCLUDED.industry, exchange=EXCLUDED.exchange,
              metadata_json=EXCLUDED.metadata_json, updated_at=EXCLUDED.updated_at
            """,
            params,
        )

    def register_dataset_version(
        self,
        provenance: DataProvenance,
        quality: DataQualityReport,
        storage_path: Path,
    ) -> None:
        params = (
            provenance.dataset_version,
            provenance.symbol,
            provenance.category,
            provenance.provider,
            provenance.checksum_sha256,
            quality.row_count,
            quality.model_dump_json(),
            provenance.model_dump_json(),
            str(storage_path),
            provenance.fetched_at.isoformat(),
        )
        self._exec_write(
            """
            INSERT OR REPLACE INTO dataset_versions
            (dataset_version, symbol, category, provider, checksum_sha256, row_count, quality_json, provenance_json, storage_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            """
            INSERT INTO dataset_versions
            (dataset_version, symbol, category, provider, checksum_sha256, row_count, quality_json, provenance_json, storage_path, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (dataset_version) DO UPDATE SET
              row_count=EXCLUDED.row_count, quality_json=EXCLUDED.quality_json,
              provenance_json=EXCLUDED.provenance_json, storage_path=EXCLUDED.storage_path
            """,
            params,
        )

    def list_dataset_versions(self, symbol: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        if symbol:
            rows = self._exec_fetchall(
                "SELECT * FROM dataset_versions WHERE symbol = ? ORDER BY created_at DESC LIMIT ?",
                (symbol, limit),
            )
        else:
            rows = self._exec_fetchall(
                "SELECT * FROM dataset_versions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
        out: List[Dict[str, Any]] = []
        for d in rows:
            d["quality"] = json.loads(d.pop("quality_json", "{}"))
            d["provenance"] = json.loads(d.pop("provenance_json", "{}"))
            out.append(d)
        return out

    def save_corporate_actions(self, actions: List[CorporateActionRecord]) -> int:
        saved = 0
        for act in actions:
            saved += self._exec_write(
                """
                INSERT OR IGNORE INTO corporate_actions
                (symbol, action_type, ex_date, ratio_or_amount, source, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                """
                INSERT INTO corporate_actions
                (symbol, action_type, ex_date, ratio_or_amount, source, payload_json)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (symbol, action_type, ex_date) DO NOTHING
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
        return saved

    def list_corporate_actions(self, symbol: str) -> List[CorporateActionRecord]:
        rows = self._exec_fetchall(
            "SELECT payload_json FROM corporate_actions WHERE symbol = ? ORDER BY ex_date ASC",
            (symbol,),
        )
        return [CorporateActionRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_events(self, events: List[MarketEventRecord]) -> int:
        inserted = 0
        for ev in events:
            if ev.dedup_hash:
                existing = self._exec_fetchall(
                    "SELECT 1 AS hit FROM market_events WHERE dedup_hash = ? LIMIT 1",
                    (ev.dedup_hash,),
                )
                if existing:
                    continue
            inserted += self._exec_write(
                """
                INSERT OR IGNORE INTO market_events
                (event_id, company_id, symbol, event_category, event_timestamp, publication_timestamp, extraction_timestamp, sentiment_score, verification_status, dedup_hash, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                """
                INSERT INTO market_events
                (event_id, company_id, symbol, event_category, event_timestamp, publication_timestamp, extraction_timestamp, sentiment_score, verification_status, dedup_hash, payload_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (event_id) DO NOTHING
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
        rows = self._exec_fetchall(query, tuple(params))
        return [MarketEventRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_experiment(self, exp: ExperimentRecord) -> None:
        self._exec_write(
            """
            INSERT OR REPLACE INTO experiments
            (experiment_id, experiment_name, dataset_version, feature_version, model_version, git_commit_hash, random_seed, created_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            """
            INSERT INTO experiments
            (experiment_id, experiment_name, dataset_version, feature_version, model_version, git_commit_hash, random_seed, created_at, payload_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (experiment_id) DO UPDATE SET
              payload_json=EXCLUDED.payload_json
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

    def list_experiments(self, limit: int = 100) -> List[ExperimentRecord]:
        rows = self._exec_fetchall(
            "SELECT payload_json FROM experiments ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return [ExperimentRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_model_metadata(self, meta: ModelArtifactMetadata) -> None:
        self._exec_write(
            """
            INSERT OR REPLACE INTO model_registry
            (model_id, model_name, model_version, model_family, is_baseline, created_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            """
            INSERT INTO model_registry
            (model_id, model_name, model_version, model_family, is_baseline, created_at, payload_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (model_id) DO UPDATE SET payload_json=EXCLUDED.payload_json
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

    def list_models(self, limit: int = 100) -> List[ModelArtifactMetadata]:
        rows = self._exec_fetchall(
            "SELECT payload_json FROM model_registry ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return [ModelArtifactMetadata.model_validate_json(r["payload_json"]) for r in rows]

    def save_falsify_report(self, batch: Any) -> None:
        self._exec_write(
            """
            INSERT OR REPLACE INTO falsify_reports
            (batch_id, data_source_type, date_range, seed, total_generated, falsified_count, inconclusive_count, survived_provisional_count, created_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            """
            INSERT INTO falsify_reports
            (batch_id, data_source_type, date_range, seed, total_generated, falsified_count, inconclusive_count, survived_provisional_count, created_at, payload_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (batch_id) DO UPDATE SET payload_json=EXCLUDED.payload_json
            """,
            (
                batch.batch_id,
                batch.data_source_type.value,
                batch.date_range,
                int(batch.seed),
                int(batch.total_generated),
                int(batch.falsified_count),
                int(batch.inconclusive_count),
                int(batch.survived_provisional_count),
                batch.created_at_utc.isoformat(),
                batch.model_dump_json(),
            ),
        )

    def list_falsify_reports(self, limit: int = 25) -> List[Dict[str, Any]]:
        rows = self._exec_fetchall(
            "SELECT batch_id, data_source_type, date_range, seed, total_generated, falsified_count, inconclusive_count, survived_provisional_count, created_at FROM falsify_reports ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return rows

    def get_falsify_report(self, batch_id: str) -> Optional[Dict[str, Any]]:
        rows = self._exec_fetchall(
            "SELECT payload_json FROM falsify_reports WHERE batch_id = ? LIMIT 1",
            (batch_id,),
        )
        if not rows:
            return None
        return json.loads(rows[0]["payload_json"])
