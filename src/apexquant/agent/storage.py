"""Durable SQLite WAL + PostgreSQL persistence for autonomous agent tasks, events, and memory."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from ..core.config import settings
from .contracts import (
    AgentEventRecord,
    AgentTaskRecord,
    AgentTaskState,
    MemoryEntry,
    MemoryKind,
)
from .security import sanitize_payload

logger = logging.getLogger("apexquant.agent.storage")

AGENT_DDL_SQLITE = [
    """
    CREATE TABLE IF NOT EXISTS agent_tasks (
        task_id TEXT PRIMARY KEY,
        idempotency_key TEXT UNIQUE,
        objective TEXT NOT NULL,
        symbol_hint TEXT,
        task_type TEXT NOT NULL,
        priority INTEGER NOT NULL DEFAULT 5,
        state TEXT NOT NULL,
        use_mock INTEGER NOT NULL DEFAULT 0,
        retry_count INTEGER NOT NULL DEFAULT 0,
        checkpoint_step INTEGER NOT NULL DEFAULT 0,
        tool_calls_used INTEGER NOT NULL DEFAULT 0,
        llm_calls_used INTEGER NOT NULL DEFAULT 0,
        worker_id TEXT,
        lease_expires_at TEXT,
        error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        payload_json TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_agent_tasks_state_prio ON agent_tasks(state, priority DESC, created_at ASC)",
    """
    CREATE TABLE IF NOT EXISTS agent_task_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        timestamp TEXT NOT NULL,
        event_type TEXT NOT NULL,
        level TEXT NOT NULL,
        step_id TEXT,
        tool_name TEXT,
        summary TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_agent_events_task_seq ON agent_task_events(task_id, seq ASC)",
    """
    CREATE TABLE IF NOT EXISTS agent_memory (
        memory_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        namespace TEXT NOT NULL,
        subject TEXT NOT NULL,
        version INTEGER NOT NULL DEFAULT 1,
        epistemic_status TEXT NOT NULL,
        confidence REAL NOT NULL DEFAULT 0.5,
        checksum_sha256 TEXT NOT NULL,
        created_at TEXT NOT NULL,
        expires_at TEXT,
        payload_json TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_agent_memory_kind_sub ON agent_memory(kind, subject, created_at DESC)",
]

AGENT_DDL_POSTGRES = [
    stmt.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY").replace("REAL", "DOUBLE PRECISION")
    for stmt in AGENT_DDL_SQLITE
]


class AgentPersistenceStore:
    """Thread-safe durable store for agent task queues, event logs, checkpoints, and memory."""

    def __init__(self, db_path: Optional[Path] = None, postgres_dsn: Optional[str] = None) -> None:
        self.db_path = db_path or (settings.data_dir / "research_metadata.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.postgres_dsn = postgres_dsn if postgres_dsn is not None else settings.storage.postgres_dsn
        self.backend: str = "sqlite"
        self.backend_fallback_reason: Optional[str] = None
        self._lock = threading.RLock()

        if self.postgres_dsn:
            if self._try_init_postgres():
                self.backend = "postgresql"
            else:
                self.backend = "sqlite_fallback"
                self._init_sqlite()
        else:
            self._init_sqlite()

    def _try_init_postgres(self) -> bool:
        try:
            import psycopg  # type: ignore
            from psycopg.rows import dict_row  # type: ignore

            with psycopg.connect(self.postgres_dsn, row_factory=dict_row, connect_timeout=3) as conn:
                with conn.cursor() as cur:
                    for stmt in AGENT_DDL_POSTGRES:
                        cur.execute(stmt)
                conn.commit()
            return True
        except Exception as exc:
            self.backend_fallback_reason = str(exc)
            logger.warning("Agent PostgreSQL store unavailable (%s); using SQLite WAL.", exc)
            return False

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        with self._lock:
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
                conn = sqlite3.connect(self.db_path, timeout=15.0)
                conn.row_factory = sqlite3.Row
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA busy_timeout=5000")
                    yield conn
                    conn.commit()
                finally:
                    conn.close()

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            for stmt in AGENT_DDL_SQLITE:
                cur.execute(stmt)

    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.backend == "postgresql" else sql

    def get_by_idempotency_key(self, key: str) -> Optional[AgentTaskRecord]:
        if not key:
            return None
        with self._connect() as conn:
            row = conn.execute(
                self._q("SELECT payload_json FROM agent_tasks WHERE idempotency_key = ?"),
                (key,),
            ).fetchone()
            if not row:
                return None
            return AgentTaskRecord.model_validate_json(row["payload_json"])

    def save_task(self, task: AgentTaskRecord) -> AgentTaskRecord:
        task.updated_at = datetime.now(timezone.utc)
        sanitized_dict = sanitize_payload(task.model_dump(mode="json"))
        payload_json = json.dumps(sanitized_dict)
        params = (
            task.task_id,
            task.idempotency_key,
            task.objective[:2000],
            task.symbol_hint,
            task.task_type,
            int(task.priority),
            task.state.value,
            1 if task.use_mock else 0,
            int(task.retry_count),
            int(task.checkpoint_step),
            int(task.tool_calls_used),
            int(task.llm_calls_used),
            task.worker_id,
            task.lease_expires_at.isoformat() if task.lease_expires_at else None,
            task.error,
            task.created_at.isoformat(),
            task.updated_at.isoformat(),
            task.started_at.isoformat() if task.started_at else None,
            task.completed_at.isoformat() if task.completed_at else None,
            payload_json,
        )
        sql_sqlite = """
            INSERT OR REPLACE INTO agent_tasks (
                task_id, idempotency_key, objective, symbol_hint, task_type, priority,
                state, use_mock, retry_count, checkpoint_step, tool_calls_used,
                llm_calls_used, worker_id, lease_expires_at, error,
                created_at, updated_at, started_at, completed_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        sql_pg = """
            INSERT INTO agent_tasks (
                task_id, idempotency_key, objective, symbol_hint, task_type, priority,
                state, use_mock, retry_count, checkpoint_step, tool_calls_used,
                llm_calls_used, worker_id, lease_expires_at, error,
                created_at, updated_at, started_at, completed_at, payload_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (task_id) DO UPDATE SET
                state=EXCLUDED.state,
                retry_count=EXCLUDED.retry_count,
                checkpoint_step=EXCLUDED.checkpoint_step,
                tool_calls_used=EXCLUDED.tool_calls_used,
                llm_calls_used=EXCLUDED.llm_calls_used,
                worker_id=EXCLUDED.worker_id,
                lease_expires_at=EXCLUDED.lease_expires_at,
                error=EXCLUDED.error,
                updated_at=EXCLUDED.updated_at,
                started_at=EXCLUDED.started_at,
                completed_at=EXCLUDED.completed_at,
                payload_json=EXCLUDED.payload_json
        """
        with self._connect() as conn:
            conn.execute(sql_pg if self.backend == "postgresql" else sql_sqlite, params)
        return task

    def get_task(self, task_id: str) -> Optional[AgentTaskRecord]:
        with self._connect() as conn:
            row = conn.execute(
                self._q("SELECT payload_json FROM agent_tasks WHERE task_id = ?"),
                (task_id,),
            ).fetchone()
            if not row:
                return None
            return AgentTaskRecord.model_validate_json(row["payload_json"])

    def list_tasks(
        self,
        state: Optional[AgentTaskState] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[AgentTaskRecord]:
        sql = "SELECT payload_json FROM agent_tasks "
        params: List[Any] = []
        if state is not None:
            sql += "WHERE state = ? "
            params.append(state.value)
        sql += "ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([max(1, min(200, int(limit))), max(0, int(offset))])
        with self._connect() as conn:
            rows = conn.execute(self._q(sql), tuple(params)).fetchall()
            return [AgentTaskRecord.model_validate_json(r["payload_json"]) for r in rows]

    def count_by_state(self) -> Dict[str, int]:
        counts: Dict[str, int] = {s.value: 0 for s in AgentTaskState}
        with self._connect() as conn:
            rows = conn.execute("SELECT state, COUNT(*) AS cnt FROM agent_tasks GROUP BY state").fetchall()
            for r in rows:
                counts[str(r["state"])] = int(r["cnt"])
        return counts

    def claim_next_task(self, worker_id: str, lease_seconds: int = 120) -> Optional[AgentTaskRecord]:
        """Atomically claims highest-priority QUEUED or RETRYING task for worker execution."""
        with self._connect() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT payload_json FROM agent_tasks WHERE state IN (?, ?) "
                    "ORDER BY priority DESC, created_at ASC LIMIT 1"
                ),
                (AgentTaskState.QUEUED.value, AgentTaskState.RETRYING.value),
            ).fetchall()
            if not rows:
                return None
            task = AgentTaskRecord.model_validate_json(rows[0]["payload_json"])
            now = datetime.now(timezone.utc)
            task.state = AgentTaskState.PLANNING if task.plan is None else AgentTaskState.RUNNING
            task.worker_id = worker_id
            task.lease_expires_at = now + timedelta(seconds=lease_seconds)
            task.started_at = task.started_at or now
            task.updated_at = now
            payload_json = json.dumps(sanitize_payload(task.model_dump(mode="json")))
            res = conn.execute(
                self._q(
                    "UPDATE agent_tasks SET state=?, worker_id=?, lease_expires_at=?, started_at=?, updated_at=?, payload_json=? "
                    "WHERE task_id=? AND state IN (?, ?)"
                ),
                (
                    task.state.value,
                    task.worker_id,
                    task.lease_expires_at.isoformat(),
                    task.started_at.isoformat(),
                    task.updated_at.isoformat(),
                    payload_json,
                    task.task_id,
                    AgentTaskState.QUEUED.value,
                    AgentTaskState.RETRYING.value,
                ),
            )
            if getattr(res, "rowcount", 1) == 0:
                return None
            return task

    def recover_interrupted_tasks(self, current_worker_id: str) -> List[Dict[str, Any]]:
        """Recovers tasks left in PLANNING/RUNNING/VERIFYING after server/worker crash."""
        recovered: List[Dict[str, Any]] = []
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            rows = conn.execute(
                self._q("SELECT payload_json FROM agent_tasks WHERE state IN (?, ?, ?)"),
                (
                    AgentTaskState.PLANNING.value,
                    AgentTaskState.RUNNING.value,
                    AgentTaskState.VERIFYING.value,
                ),
            ).fetchall()
            for r in rows:
                task = AgentTaskRecord.model_validate_json(r["payload_json"])
                # Recover if lease expired OR left by an earlier worker process
                lease_expired = task.lease_expires_at is None or task.lease_expires_at <= now
                different_worker = task.worker_id != current_worker_id
                if not (lease_expired or different_worker):
                    continue
                if task.retry_count < task.budget.max_retries:
                    task.retry_count += 1
                    task.state = AgentTaskState.RETRYING
                    task.error = "Recovered after worker restart; resuming from checkpoint."
                else:
                    task.state = AgentTaskState.NEEDS_ATTENTION
                    task.error = "Task interrupted and exhausted automatic retry budget."
                task.worker_id = None
                task.lease_expires_at = None
                task.updated_at = now
                recovered.append({"task_id": task.task_id, "new_state": task.state.value, "retry_count": task.retry_count})

        for rec in recovered:
            t_obj = self.get_task(rec["task_id"])
            if t_obj is not None:
                if rec["new_state"] == AgentTaskState.RETRYING.value:
                    t_obj.retry_count = rec["retry_count"]
                    t_obj.state = AgentTaskState.RETRYING
                    t_obj.error = "Recovered after worker restart; resuming from checkpoint."
                else:
                    t_obj.state = AgentTaskState.NEEDS_ATTENTION
                    t_obj.error = "Task interrupted and exhausted automatic retry budget."
                t_obj.worker_id = None
                t_obj.lease_expires_at = None
                self.save_task(t_obj)
                self.append_event(
                    AgentEventRecord(
                        event_id=f"EVT_{uuid.uuid4().hex[:12]}",
                        task_id=t_obj.task_id,
                        event_type="RETRY" if t_obj.state == AgentTaskState.RETRYING else "WARNING",
                        level="WARNING",
                        summary=f"Startup recovery moved task from interrupted state to {t_obj.state.value} (checkpoint step {t_obj.checkpoint_step}).",
                    )
                )
        return recovered

    def append_event(self, event: AgentEventRecord) -> AgentEventRecord:
        sanitized_payload = sanitize_payload(event.payload)
        sanitized_summary = str(sanitize_payload(event.summary))
        with self._connect() as conn:
            row = conn.execute(
                self._q("SELECT COALESCE(MAX(seq), 0) AS max_seq FROM agent_task_events WHERE task_id = ?"),
                (event.task_id,),
            ).fetchone()
            next_seq = int(row["max_seq"]) + 1 if row else 1
            event.seq = next_seq
            event.summary = sanitized_summary
            event.payload = sanitized_payload
            conn.execute(
                self._q(
                    """
                    INSERT INTO agent_task_events
                    (event_id, task_id, seq, timestamp, event_type, level, step_id, tool_name, summary, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """
                ),
                (
                    event.event_id,
                    event.task_id,
                    next_seq,
                    event.timestamp.isoformat(),
                    event.event_type,
                    event.level,
                    event.step_id,
                    event.tool_name,
                    sanitized_summary,
                    json.dumps(sanitized_payload),
                ),
            )
        return event

    def get_events(self, task_id: str, since_seq: int = 0, limit: int = 200) -> List[AgentEventRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT event_id, task_id, seq, timestamp, event_type, level, step_id, tool_name, summary, payload_json "
                    "FROM agent_task_events WHERE task_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?"
                ),
                (task_id, max(0, int(since_seq)), max(1, min(500, int(limit)))),
            ).fetchall()
            out: List[AgentEventRecord] = []
            for r in rows:
                out.append(
                    AgentEventRecord(
                        event_id=r["event_id"],
                        task_id=r["task_id"],
                        seq=int(r["seq"]),
                        timestamp=datetime.fromisoformat(r["timestamp"]),
                        event_type=r["event_type"],
                        level=r["level"],
                        step_id=r["step_id"],
                        tool_name=r["tool_name"],
                        summary=r["summary"],
                        payload=json.loads(r["payload_json"]),
                    )
                )
            return out

    def save_memory(self, entry: MemoryEntry) -> MemoryEntry:
        payload_json = json.dumps(sanitize_payload(entry.model_dump(mode="json")))
        params = (
            entry.memory_id,
            entry.kind.value,
            entry.namespace,
            entry.subject,
            int(entry.version),
            entry.epistemic_status,
            float(entry.confidence),
            entry.checksum_sha256,
            entry.created_at.isoformat(),
            entry.expires_at.isoformat() if entry.expires_at else None,
            payload_json,
        )
        sql_sqlite = """
            INSERT OR REPLACE INTO agent_memory
            (memory_id, kind, namespace, subject, version, epistemic_status, confidence, checksum_sha256, created_at, expires_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        sql_pg = """
            INSERT INTO agent_memory
            (memory_id, kind, namespace, subject, version, epistemic_status, confidence, checksum_sha256, created_at, expires_at, payload_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (memory_id) DO UPDATE SET
                version=EXCLUDED.version,
                confidence=EXCLUDED.confidence,
                checksum_sha256=EXCLUDED.checksum_sha256,
                payload_json=EXCLUDED.payload_json
        """
        with self._connect() as conn:
            conn.execute(sql_pg if self.backend == "postgresql" else sql_sqlite, params)
        return entry

    def list_memory(
        self,
        kind: Optional[MemoryKind] = None,
        subject: Optional[str] = None,
        limit: int = 50,
    ) -> List[MemoryEntry]:
        safe_limit = max(1, min(200, int(limit)))
        if kind is not None and subject:
            sql = "SELECT payload_json FROM agent_memory WHERE kind = ? AND subject = ? ORDER BY created_at DESC LIMIT ?"
            params: tuple[Any, ...] = (kind.value, subject, safe_limit)
        elif kind is not None:
            sql = "SELECT payload_json FROM agent_memory WHERE kind = ? ORDER BY created_at DESC LIMIT ?"
            params = (kind.value, safe_limit)
        elif subject:
            sql = "SELECT payload_json FROM agent_memory WHERE subject = ? ORDER BY created_at DESC LIMIT ?"
            params = (subject, safe_limit)
        else:
            sql = "SELECT payload_json FROM agent_memory ORDER BY created_at DESC LIMIT ?"
            params = (safe_limit,)
        with self._connect() as conn:
            rows = conn.execute(self._q(sql), params).fetchall()
            return [MemoryEntry.model_validate_json(r["payload_json"]) for r in rows]

    def prune_expired_memory(self, now: Optional[datetime] = None) -> int:
        ref = (now or datetime.now(timezone.utc)).isoformat()
        with self._connect() as conn:
            res = conn.execute(
                self._q("DELETE FROM agent_memory WHERE expires_at IS NOT NULL AND expires_at <= ?"),
                (ref,),
            )
            return int(getattr(res, "rowcount", 0) or 0)
