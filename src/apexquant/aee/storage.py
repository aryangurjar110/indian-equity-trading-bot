"""Transactional SQLite WAL + PostgreSQL persistence for ApexQuant AEE audit history."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from ..core.config import settings
from .contracts import (
    AEETaskRecord,
    AEETaskStatus,
    ApprovalDecisionRecord,
    ApprovalStatus,
    BenchmarkMeasurement,
    EvaluationScorecard,
    ExperimentRecord,
    QuantResearchAuditReport,
    RollbackRecord,
    TestSuiteResult,
    WorkerLifecycleState,
)

logger = logging.getLogger("apexquant.aee.storage")

AEE_DDL_SQLITE = [
    """
    CREATE TABLE IF NOT EXISTS aee_worker_state (
        worker_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        aee_branch TEXT NOT NULL,
        active_task_id TEXT,
        active_experiment_id TEXT,
        consecutive_failures INTEGER NOT NULL DEFAULT 0,
        cycle_count INTEGER NOT NULL DEFAULT 0,
        tokens_used_total INTEGER NOT NULL DEFAULT 0,
        started_at TEXT,
        paused_at TEXT,
        last_heartbeat TEXT,
        config_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_tasks (
        task_id TEXT PRIMARY KEY,
        task_type TEXT NOT NULL,
        status TEXT NOT NULL,
        objective TEXT NOT NULL,
        dedup_key TEXT,
        priority INTEGER NOT NULL DEFAULT 5,
        experiment_id TEXT,
        error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        payload_json TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_aee_tasks_status ON aee_tasks(status, priority DESC, created_at ASC)",
    "CREATE INDEX IF NOT EXISTS idx_aee_tasks_dedup ON aee_tasks(dedup_key, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS aee_experiments (
        experiment_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        status TEXT NOT NULL,
        aee_branch TEXT NOT NULL,
        baseline_commit TEXT NOT NULL,
        candidate_commit TEXT,
        rollback_ref TEXT,
        baseline_score REAL,
        candidate_score REAL,
        score_delta REAL,
        proposal_title TEXT,
        rejection_reason TEXT,
        created_at TEXT NOT NULL,
        completed_at TEXT,
        payload_json TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_aee_exp_created ON aee_experiments(created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS aee_patches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id TEXT NOT NULL,
        file_path TEXT NOT NULL,
        before_sha256 TEXT NOT NULL,
        after_sha256 TEXT NOT NULL,
        diff_text TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_test_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id TEXT NOT NULL,
        stage TEXT NOT NULL,
        passed INTEGER NOT NULL,
        failed INTEGER NOT NULL,
        skipped INTEGER NOT NULL,
        errors INTEGER NOT NULL,
        elapsed_s REAL NOT NULL,
        stdout_tail TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_benchmarks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id TEXT NOT NULL,
        stage TEXT NOT NULL,
        elapsed_s REAL,
        peak_memory_mb REAL,
        cpu_seconds REAL,
        metrics_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_scores (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id TEXT NOT NULL,
        baseline_score REAL,
        current_score REAL,
        delta REAL,
        confidence REAL NOT NULL,
        measured_at TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_commits (
        commit_sha TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        branch_name TEXT NOT NULL,
        parent_sha TEXT NOT NULL,
        rollback_ref TEXT NOT NULL,
        message TEXT NOT NULL,
        tests_passed INTEGER NOT NULL,
        tests_failed INTEGER NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_rollbacks (
        rollback_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        from_commit TEXT NOT NULL,
        to_commit TEXT NOT NULL,
        rollback_ref TEXT NOT NULL,
        restored_commit_sha TEXT,
        reason TEXT NOT NULL,
        operator TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_approvals (
        approval_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        commit_sha TEXT NOT NULL,
        source_branch TEXT NOT NULL,
        target_branch TEXT NOT NULL,
        status TEXT NOT NULL,
        reviewer TEXT,
        notes TEXT,
        merged_commit_sha TEXT,
        created_at TEXT NOT NULL,
        decided_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_quant_audits (
        audit_id TEXT PRIMARY KEY,
        experiment_id TEXT,
        modules_scanned INTEGER NOT NULL,
        findings_count INTEGER NOT NULL,
        report_sha256 TEXT NOT NULL,
        created_at TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS aee_audit_events (
        event_id TEXT PRIMARY KEY,
        experiment_id TEXT,
        task_id TEXT,
        level TEXT NOT NULL,
        category TEXT NOT NULL,
        message TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_aee_events_created ON aee_audit_events(created_at DESC)",
]

AEE_DDL_POSTGRES = [
    stmt.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY").replace("REAL", "DOUBLE PRECISION")
    for stmt in AEE_DDL_SQLITE
]


class AEEPersistenceStore:
    """Thread-safe transactional repository store for AEE experiments, scores, commits, and audit logs."""

    def __init__(self, db_path: Optional[Path] = None, postgres_dsn: Optional[str] = None) -> None:
        self.db_path = db_path or (settings.data_dir / "aee_history.db")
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
                    for stmt in AEE_DDL_POSTGRES:
                        cur.execute(stmt)
                conn.commit()
            return True
        except Exception as exc:
            self.backend_fallback_reason = str(exc)
            logger.warning("AEE PostgreSQL unavailable (%s); using SQLite WAL.", exc)
            return False

    def _init_sqlite(self) -> None:
        with self._sqlite_conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            for stmt in AEE_DDL_SQLITE:
                conn.execute(stmt)

    @contextmanager
    def _sqlite_conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def save_worker_state(
        self,
        worker_id: str,
        status: WorkerLifecycleState,
        aee_branch: str,
        active_task_id: Optional[str],
        active_experiment_id: Optional[str],
        consecutive_failures: int,
        cycle_count: int,
        tokens_used_total: int,
        started_at: Optional[datetime],
        paused_at: Optional[datetime],
        last_heartbeat: Optional[datetime],
        config: Dict[str, Any],
    ) -> None:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_worker_state (
                    worker_id, status, aee_branch, active_task_id, active_experiment_id,
                    consecutive_failures, cycle_count, tokens_used_total, started_at,
                    paused_at, last_heartbeat, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    status=excluded.status,
                    aee_branch=excluded.aee_branch,
                    active_task_id=excluded.active_task_id,
                    active_experiment_id=excluded.active_experiment_id,
                    consecutive_failures=excluded.consecutive_failures,
                    cycle_count=excluded.cycle_count,
                    tokens_used_total=excluded.tokens_used_total,
                    started_at=excluded.started_at,
                    paused_at=excluded.paused_at,
                    last_heartbeat=excluded.last_heartbeat,
                    config_json=excluded.config_json
                """,
                (
                    worker_id,
                    status.value,
                    aee_branch,
                    active_task_id,
                    active_experiment_id,
                    consecutive_failures,
                    cycle_count,
                    tokens_used_total,
                    started_at.isoformat() if started_at else None,
                    paused_at.isoformat() if paused_at else None,
                    last_heartbeat.isoformat() if last_heartbeat else None,
                    json.dumps(config),
                ),
            )

    def get_worker_state(self, worker_id: str = "aee-worker-primary") -> Optional[Dict[str, Any]]:
        with self._lock, self._sqlite_conn() as conn:
            row = conn.execute("SELECT * FROM aee_worker_state WHERE worker_id = ?", (worker_id,)).fetchone()
            if not row:
                return None
            out = dict(row)
            out["config"] = json.loads(out.pop("config_json", "{}"))
            return out

    def save_task(self, task: AEETaskRecord) -> AEETaskRecord:
        task.updated_at = datetime.now(timezone.utc)
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_tasks (
                    task_id, task_type, status, objective, dedup_key, priority, experiment_id,
                    error, created_at, updated_at, started_at, completed_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status=excluded.status,
                    experiment_id=excluded.experiment_id,
                    error=excluded.error,
                    updated_at=excluded.updated_at,
                    started_at=excluded.started_at,
                    completed_at=excluded.completed_at,
                    payload_json=excluded.payload_json
                """,
                (
                    task.task_id,
                    task.task_type,
                    task.status.value,
                    task.objective,
                    task.dedup_key,
                    task.priority,
                    task.experiment_id,
                    task.error,
                    task.created_at.isoformat(),
                    task.updated_at.isoformat(),
                    task.started_at.isoformat() if task.started_at else None,
                    task.completed_at.isoformat() if task.completed_at else None,
                    task.model_dump_json(),
                ),
            )
        return task

    def has_recent_dedup_key(self, dedup_key: str) -> bool:
        if not dedup_key:
            return False
        with self._lock, self._sqlite_conn() as conn:
            row = conn.execute(
                "SELECT task_id FROM aee_tasks WHERE dedup_key = ? AND status IN ('QUEUED', 'RUNNING', 'COMPLETED') LIMIT 1",
                (dedup_key,),
            ).fetchone()
            return row is not None

    def claim_next_queued_task(self) -> Optional[AEETaskRecord]:
        with self._lock, self._sqlite_conn() as conn:
            row = conn.execute(
                "SELECT payload_json FROM aee_tasks WHERE status = ? ORDER BY priority DESC, created_at ASC LIMIT 1",
                (AEETaskStatus.QUEUED.value,),
            ).fetchone()
            if not row:
                return None
            task = AEETaskRecord.model_validate_json(row["payload_json"])
            task.status = AEETaskStatus.RUNNING
            task.started_at = datetime.now(timezone.utc)
            task.updated_at = task.started_at
            conn.execute(
                "UPDATE aee_tasks SET status = ?, started_at = ?, updated_at = ?, payload_json = ? WHERE task_id = ?",
                (
                    task.status.value,
                    task.started_at.isoformat(),
                    task.updated_at.isoformat(),
                    task.model_dump_json(),
                    task.task_id,
                ),
            )
            return task

    def recover_interrupted_tasks(self) -> int:
        """Moves any RUNNING tasks orphaned across restarts back to QUEUED cleanly."""
        recovered = 0
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM aee_tasks WHERE status = ?",
                (AEETaskStatus.RUNNING.value,),
            ).fetchall()
            for row in rows:
                task = AEETaskRecord.model_validate_json(row["payload_json"])
                task.status = AEETaskStatus.QUEUED
                task.updated_at = datetime.now(timezone.utc)
                task.error = "Re-queued automatically after worker restart."
                conn.execute(
                    "UPDATE aee_tasks SET status = ?, error = ?, updated_at = ?, payload_json = ? WHERE task_id = ?",
                    (task.status.value, task.error, now_iso, task.model_dump_json(), task.task_id),
                )
                recovered += 1
        return recovered

    def list_tasks(self, limit: int = 50) -> List[AEETaskRecord]:
        with self._lock, self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM aee_tasks ORDER BY created_at DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            ).fetchall()
            return [AEETaskRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_experiment(self, exp: ExperimentRecord) -> ExperimentRecord:
        b_score = exp.scorecard.baseline_score if exp.scorecard else None
        c_score = exp.scorecard.current_score if exp.scorecard else None
        d_score = exp.scorecard.delta if exp.scorecard else None
        title = exp.proposal.title if exp.proposal else None
        cand_commit = exp.candidate_commit
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_experiments (
                    experiment_id, task_id, status, aee_branch, baseline_commit, candidate_commit,
                    rollback_ref, baseline_score, candidate_score, score_delta, proposal_title,
                    rejection_reason, created_at, completed_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    status=excluded.status,
                    candidate_commit=excluded.candidate_commit,
                    rollback_ref=excluded.rollback_ref,
                    baseline_score=excluded.baseline_score,
                    candidate_score=excluded.candidate_score,
                    score_delta=excluded.score_delta,
                    proposal_title=excluded.proposal_title,
                    rejection_reason=excluded.rejection_reason,
                    completed_at=excluded.completed_at,
                    payload_json=excluded.payload_json
                """,
                (
                    exp.experiment_id,
                    exp.task_id,
                    exp.status.value,
                    exp.aee_branch,
                    exp.baseline_commit,
                    cand_commit,
                    exp.rollback_ref,
                    b_score,
                    c_score,
                    d_score,
                    title,
                    exp.rejection_reason,
                    exp.created_at.isoformat(),
                    exp.completed_at.isoformat() if exp.completed_at else None,
                    exp.model_dump_json(),
                ),
            )
        return exp

    def get_experiment(self, experiment_id: str) -> Optional[ExperimentRecord]:
        with self._lock, self._sqlite_conn() as conn:
            row = conn.execute(
                "SELECT payload_json FROM aee_experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            return ExperimentRecord.model_validate_json(row["payload_json"]) if row else None

    def list_experiments(self, limit: int = 50) -> List[ExperimentRecord]:
        with self._lock, self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM aee_experiments ORDER BY created_at DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            ).fetchall()
            return [ExperimentRecord.model_validate_json(r["payload_json"]) for r in rows]

    def record_patch_artifact(
        self, experiment_id: str, file_path: str, before_sha: str, after_sha: str, diff_text: str
    ) -> None:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_patches (experiment_id, file_path, before_sha256, after_sha256, diff_text, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (experiment_id, file_path, before_sha, after_sha, diff_text, datetime.now(timezone.utc).isoformat()),
            )

    def record_test_run(self, experiment_id: str, res: TestSuiteResult) -> None:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_test_runs (experiment_id, stage, passed, failed, skipped, errors, elapsed_s, stdout_tail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    res.stage,
                    res.passed,
                    res.failed,
                    res.skipped,
                    res.errors,
                    res.elapsed_s,
                    res.stdout_tail[-3000:],
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def record_benchmark(self, experiment_id: str, bm: BenchmarkMeasurement) -> None:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_benchmarks (experiment_id, stage, elapsed_s, peak_memory_mb, cpu_seconds, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    bm.stage,
                    bm.elapsed_s,
                    bm.peak_memory_mb,
                    bm.cpu_seconds,
                    bm.model_dump_json(),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def record_scorecard(self, scorecard: EvaluationScorecard) -> None:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_scores (experiment_id, baseline_score, current_score, delta, confidence, measured_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scorecard.experiment_id,
                    scorecard.baseline_score,
                    scorecard.current_score,
                    scorecard.delta,
                    scorecard.confidence,
                    scorecard.measured_at.isoformat(),
                    scorecard.model_dump_json(),
                ),
            )

    def get_latest_scorecard(self) -> Optional[EvaluationScorecard]:
        with self._lock, self._sqlite_conn() as conn:
            row = conn.execute("SELECT payload_json FROM aee_scores ORDER BY id DESC LIMIT 1").fetchone()
            return EvaluationScorecard.model_validate_json(row["payload_json"]) if row else None

    def record_commit(
        self,
        commit_sha: str,
        experiment_id: str,
        branch_name: str,
        parent_sha: str,
        rollback_ref: str,
        message: str,
        tests_passed: int,
        tests_failed: int,
    ) -> None:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO aee_commits (
                    commit_sha, experiment_id, branch_name, parent_sha, rollback_ref,
                    message, tests_passed, tests_failed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    commit_sha,
                    experiment_id,
                    branch_name,
                    parent_sha,
                    rollback_ref,
                    message,
                    tests_passed,
                    tests_failed,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def list_commits(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM aee_commits ORDER BY created_at DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_approval(self, rec: ApprovalDecisionRecord) -> ApprovalDecisionRecord:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_approvals (
                    approval_id, experiment_id, commit_sha, source_branch, target_branch,
                    status, reviewer, notes, merged_commit_sha, created_at, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(approval_id) DO UPDATE SET
                    status=excluded.status,
                    reviewer=excluded.reviewer,
                    notes=excluded.notes,
                    merged_commit_sha=excluded.merged_commit_sha,
                    decided_at=excluded.decided_at
                """,
                (
                    rec.approval_id,
                    rec.experiment_id,
                    rec.commit_sha,
                    rec.source_branch,
                    rec.target_branch,
                    rec.status.value,
                    rec.reviewer,
                    rec.notes,
                    rec.merged_commit_sha,
                    rec.created_at.isoformat(),
                    rec.decided_at.isoformat() if rec.decided_at else None,
                ),
            )
        return rec

    def get_approval(self, approval_id: str) -> Optional[ApprovalDecisionRecord]:
        with self._lock, self._sqlite_conn() as conn:
            row = conn.execute("SELECT * FROM aee_approvals WHERE approval_id = ?", (approval_id,)).fetchone()
            return _row_to_approval(dict(row)) if row else None

    def list_approvals(self, status: Optional[ApprovalStatus] = None, limit: int = 50) -> List[ApprovalDecisionRecord]:
        with self._lock, self._sqlite_conn() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM aee_approvals WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status.value, max(1, min(200, int(limit)))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM aee_approvals ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(200, int(limit))),),
                ).fetchall()
            return [_row_to_approval(dict(r)) for r in rows]

    def record_rollback(self, rec: RollbackRecord) -> RollbackRecord:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_rollbacks (
                    rollback_id, experiment_id, from_commit, to_commit, rollback_ref,
                    restored_commit_sha, reason, operator, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.rollback_id,
                    rec.experiment_id,
                    rec.from_commit,
                    rec.to_commit,
                    rec.rollback_ref,
                    rec.restored_commit_sha,
                    rec.reason,
                    rec.operator,
                    rec.created_at.isoformat(),
                ),
            )
        return rec

    def list_rollbacks(self, limit: int = 30) -> List[RollbackRecord]:
        with self._lock, self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM aee_rollbacks ORDER BY created_at DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            ).fetchall()
            out: List[RollbackRecord] = []
            for r in rows:
                d = dict(r)
                out.append(
                    RollbackRecord(
                        rollback_id=d["rollback_id"],
                        experiment_id=d["experiment_id"],
                        from_commit=d["from_commit"],
                        to_commit=d["to_commit"],
                        rollback_ref=d["rollback_ref"],
                        restored_commit_sha=d.get("restored_commit_sha"),
                        reason=d["reason"],
                        operator=d["operator"],
                        created_at=datetime.fromisoformat(d["created_at"]),
                    )
                )
            return out

    def save_quant_audit(self, report: QuantResearchAuditReport) -> QuantResearchAuditReport:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO aee_quant_audits (
                    audit_id, experiment_id, modules_scanned, findings_count,
                    report_sha256, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.audit_id,
                    report.experiment_id,
                    len(report.modules_scanned),
                    len(report.findings),
                    report.report_sha256,
                    report.created_at.isoformat(),
                    report.model_dump_json(),
                ),
            )
        return report

    def list_quant_audits(self, limit: int = 20) -> List[QuantResearchAuditReport]:
        with self._lock, self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM aee_quant_audits ORDER BY created_at DESC LIMIT ?",
                (max(1, min(100, int(limit))),),
            ).fetchall()
            return [QuantResearchAuditReport.model_validate_json(r["payload_json"]) for r in rows]

    def log_event(
        self,
        category: str,
        message: str,
        level: str = "INFO",
        experiment_id: Optional[str] = None,
        task_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock, self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO aee_audit_events (
                    event_id, experiment_id, task_id, level, category, message, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"EVT_{uuid.uuid4().hex[:12]}",
                    experiment_id,
                    task_id,
                    level,
                    category,
                    message[:1000],
                    json.dumps(payload or {}),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def list_events(self, limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock, self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM aee_audit_events ORDER BY created_at DESC LIMIT ?",
                (max(1, min(300, int(limit))),),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json", "{}"))
                out.append(d)
            return out


def _row_to_approval(d: Dict[str, Any]) -> ApprovalDecisionRecord:
    return ApprovalDecisionRecord(
        approval_id=d["approval_id"],
        experiment_id=d["experiment_id"],
        commit_sha=d["commit_sha"],
        source_branch=d["source_branch"],
        target_branch=d["target_branch"],
        status=ApprovalStatus(d["status"]),
        reviewer=d.get("reviewer"),
        notes=d.get("notes"),
        merged_commit_sha=d.get("merged_commit_sha"),
        created_at=datetime.fromisoformat(d["created_at"]),
        decided_at=datetime.fromisoformat(d["decided_at"]) if d.get("decided_at") else None,
    )
