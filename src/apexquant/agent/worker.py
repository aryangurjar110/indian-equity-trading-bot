"""Durable DB-backed Background Worker Engine with Crash Recovery, Exponential Backoff, and Concurrency Control."""

from __future__ import annotations

import concurrent.futures
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from .contracts import (
    TERMINAL_TASK_STATES,
    AgentBudget,
    AgentEventRecord,
    AgentTaskRecord,
    AgentTaskState,
)
from .memory import AgentMemoryStore
from .orchestrator import AgentOrchestrator
from .planner import DynamicPlanner
from .providers import DeterministicHeuristicProvider, GeminiModelProvider
from .security import AgentPolicyGuard
from .storage import AgentPersistenceStore
from .tools import ToolRegistry, build_default_tool_registry

logger = logging.getLogger("apexquant.agent.worker")


class AgentBackgroundWorker:
    """Persistent priority queue worker with lease heartbeats, startup recovery, and bounded concurrency."""

    def __init__(
        self,
        store: Optional[AgentPersistenceStore] = None,
        memory: Optional[AgentMemoryStore] = None,
        registry: Optional[ToolRegistry] = None,
        llm_provider: Optional[GeminiModelProvider] = None,
        runtime_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        max_concurrency: int = 2,
        poll_interval_seconds: float = 0.75,
    ) -> None:
        self.worker_id = f"worker-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.store = store or AgentPersistenceStore()
        self.memory = memory or AgentMemoryStore(self.store)
        self.registry = registry or build_default_tool_registry(runtime_provider=runtime_provider)
        self.llm_provider = llm_provider or GeminiModelProvider()
        self.heuristic_provider = DeterministicHeuristicProvider()
        self.planner = DynamicPlanner(
            tool_registry=self.registry,
            llm_provider=self.llm_provider,
            heuristic_provider=self.heuristic_provider,
        )
        self.orchestrator = AgentOrchestrator(
            store=self.store,
            memory=self.memory,
            registry=self.registry,
            planner=self.planner,
            llm_provider=self.llm_provider,
        )

        self.max_concurrency = max(1, min(8, int(max_concurrency)))
        self.poll_interval_seconds = max(0.1, float(poll_interval_seconds))
        self.started_at: Optional[datetime] = None
        self.last_heartbeat: Optional[datetime] = None
        self.recovered_on_startup: List[Dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._supervisor_thread: Optional[threading.Thread] = None
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._active_lock = threading.Lock()
        self._active_futures: Dict[str, concurrent.futures.Future[AgentTaskRecord]] = {}
        self._retry_backoff_until: Dict[str, float] = {}

    @property
    def is_running(self) -> bool:
        return bool(self._supervisor_thread and self._supervisor_thread.is_alive() and not self._stop_event.is_set())

    def start(self) -> None:
        """Recovers interrupted tasks from DB and starts background worker supervisor thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self.started_at = datetime.now(timezone.utc)
        self.last_heartbeat = self.started_at
        self.recovered_on_startup = self.store.recover_interrupted_tasks(self.worker_id)
        if self.recovered_on_startup:
            logger.warning("Recovered %d interrupted agent task(s) cleanly on startup.", len(self.recovered_on_startup))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_concurrency, thread_name_prefix="aq-agent")
        self._supervisor_thread = threading.Thread(target=self._run_loop, name="aq-agent-supervisor", daemon=True)
        self._supervisor_thread.start()

    def stop(self, timeout_seconds: float = 3.0) -> None:
        """Gracefully halts queue dispatch and flushes pending shutdown state."""
        self._stop_event.set()
        self._wake_event.set()
        if self._supervisor_thread and self._supervisor_thread.is_alive():
            self._supervisor_thread.join(timeout=timeout_seconds)
        if self._executor:
            self._executor.shutdown(wait=False, cancel_futures=False)
            self._executor = None

    def submit_task(
        self,
        objective: str,
        symbol_hint: Optional[str] = None,
        task_type: str = "autonomous_research",
        priority: int = 5,
        use_mock: bool = False,
        budget: Optional[AgentBudget] = None,
        idempotency_key: Optional[str] = None,
    ) -> AgentTaskRecord:
        """Creates and persists a durable QUEUED task (enforces idempotency & policy validation)."""
        ok, err, _ = AgentPolicyGuard.validate_objective(objective)
        if not ok:
            raise ValueError(err or "Objective rejected by safety policy.")

        if idempotency_key:
            existing = self.store.get_by_idempotency_key(idempotency_key.strip())
            if existing is not None:
                return existing

        task = AgentTaskRecord(
            task_id=f"TSK_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            idempotency_key=idempotency_key.strip() if idempotency_key else None,
            objective=objective.strip(),
            symbol_hint=symbol_hint.strip().upper() if symbol_hint and symbol_hint.strip() else None,
            task_type=task_type,
            priority=max(1, min(10, int(priority))),
            state=AgentTaskState.QUEUED,
            use_mock=bool(use_mock),
            budget=budget or AgentBudget(),
        )
        self.store.save_task(task)
        self.store.append_event(
            AgentEventRecord(
                event_id=f"EVT_{uuid.uuid4().hex[:12]}",
                task_id=task.task_id,
                event_type="STATE_CHANGE",
                level="INFO",
                summary=f"Task queued (priority={task.priority}, use_mock={task.use_mock}).",
                payload={"state": task.state.value},
            )
        )
        self._wake_event.set()
        return task

    def cancel_task(self, task_id: str) -> Optional[AgentTaskRecord]:
        task = self.store.get_task(task_id)
        if not task:
            return None
        if task.state in TERMINAL_TASK_STATES:
            return task
        task.state = AgentTaskState.CANCELLED
        task.completed_at = datetime.now(timezone.utc)
        task.error = "Cancelled by operator."
        self.store.save_task(task)
        self.store.append_event(
            AgentEventRecord(
                event_id=f"EVT_{uuid.uuid4().hex[:12]}",
                task_id=task.task_id,
                event_type="STATE_CHANGE",
                level="WARNING",
                summary="Task cancelled by operator.",
                payload={"state": AgentTaskState.CANCELLED.value},
            )
        )
        return task

    def pause_task(self, task_id: str) -> Optional[AgentTaskRecord]:
        task = self.store.get_task(task_id)
        if not task:
            return None
        if task.state in TERMINAL_TASK_STATES or task.state == AgentTaskState.PAUSED:
            return task
        task.state = AgentTaskState.PAUSED
        self.store.save_task(task)
        self.store.append_event(
            AgentEventRecord(
                event_id=f"EVT_{uuid.uuid4().hex[:12]}",
                task_id=task.task_id,
                event_type="STATE_CHANGE",
                level="WARNING",
                summary="Task paused by operator.",
                payload={"state": AgentTaskState.PAUSED.value},
            )
        )
        return task

    def resume_task(self, task_id: str) -> Optional[AgentTaskRecord]:
        task = self.store.get_task(task_id)
        if not task:
            return None
        if task.state not in (AgentTaskState.PAUSED, AgentTaskState.NEEDS_ATTENTION):
            return task
        task.state = AgentTaskState.QUEUED
        task.worker_id = None
        task.lease_expires_at = None
        self.store.save_task(task)
        self.store.append_event(
            AgentEventRecord(
                event_id=f"EVT_{uuid.uuid4().hex[:12]}",
                task_id=task.task_id,
                event_type="STATE_CHANGE",
                level="INFO",
                summary="Task resumed and re-queued for execution.",
                payload={"state": AgentTaskState.QUEUED.value},
            )
        )
        self._wake_event.set()
        return task

    def _execute_claimed(self, claimed: AgentTaskRecord) -> AgentTaskRecord:
        try:
            return self.orchestrator.run_task(claimed, worker_id=self.worker_id)
        except Exception as exc:
            logger.error("Worker execution exception on %s: %s", claimed.task_id, exc, exc_info=True)
            latest = self.store.get_task(claimed.task_id) or claimed
            if latest.retry_count < latest.budget.max_retries:
                latest.retry_count += 1
                latest.state = AgentTaskState.RETRYING
                latest.error = f"Transient worker error (retry {latest.retry_count}/{latest.budget.max_retries}): {exc}"
                delay = min(60.0, float(2 ** latest.retry_count))
                self._retry_backoff_until[latest.task_id] = time.monotonic() + delay
                latest.worker_id = None
                latest.lease_expires_at = None
                self.store.save_task(latest)
                self.store.append_event(
                    AgentEventRecord(
                        event_id=f"EVT_{uuid.uuid4().hex[:12]}",
                        task_id=latest.task_id,
                        event_type="RETRY",
                        level="WARNING",
                        summary=f"Scheduled exponential backoff retry #{latest.retry_count} in {delay:.0f}s.",
                        payload={"error": str(exc)},
                    )
                )
            else:
                latest.state = AgentTaskState.NEEDS_ATTENTION
                latest.error = f"Exhausted max retries ({latest.budget.max_retries}): {exc}"
                latest.completed_at = datetime.now(timezone.utc)
                self.store.save_task(latest)
                self.store.append_event(
                    AgentEventRecord(
                        event_id=f"EVT_{uuid.uuid4().hex[:12]}",
                        task_id=latest.task_id,
                        event_type="ERROR",
                        level="ERROR",
                        summary=latest.error,
                    )
                )
            return latest

    def process_next_sync(self) -> Optional[AgentTaskRecord]:
        """Synchronously claims and executes one eligible task (ideal for CLI & deterministic tests)."""
        claimed = self.store.claim_next_task(self.worker_id, lease_seconds=180)
        if not claimed:
            return None
        return self._execute_claimed(claimed)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.last_heartbeat = datetime.now(timezone.utc)
            self._prune_finished_futures()

            with self._active_lock:
                slots = max(0, self.max_concurrency - len(self._active_futures))

            dispatched = False
            while slots > 0 and not self._stop_event.is_set():
                claimed = self.store.claim_next_task(self.worker_id, lease_seconds=180)
                if not claimed:
                    break
                backoff_until = self._retry_backoff_until.get(claimed.task_id, 0.0)
                if backoff_until > time.monotonic():
                    # Re-queue cleanly without dropping slot if backoff timer has not elapsed
                    claimed.state = AgentTaskState.RETRYING
                    claimed.worker_id = None
                    claimed.lease_expires_at = None
                    self.store.save_task(claimed)
                    break

                if self._executor:
                    fut = self._executor.submit(self._execute_claimed, claimed)
                    with self._active_lock:
                        self._active_futures[claimed.task_id] = fut
                    dispatched = True
                    slots -= 1

            if not dispatched:
                self._wake_event.wait(timeout=self.poll_interval_seconds)
                self._wake_event.clear()

    def _prune_finished_futures(self) -> None:
        with self._active_lock:
            done_ids = [tid for tid, f in self._active_futures.items() if f.done()]
            for tid in done_ids:
                self._active_futures.pop(tid, None)

    def get_status(self) -> Dict[str, Any]:
        self._prune_finished_futures()
        counts = self.store.count_by_state()
        with self._active_lock:
            active_ids = list(self._active_futures.keys())
        return {
            "online": self.is_running,
            "worker_id": self.worker_id,
            "mode": "AUTONOMOUS_RESEARCH_SIMULATION",
            "max_concurrency": self.max_concurrency,
            "active_tasks": len(active_ids),
            "active_task_ids": active_ids,
            "queue_depth": counts.get(AgentTaskState.QUEUED.value, 0) + counts.get(AgentTaskState.RETRYING.value, 0),
            "counts_by_state": counts,
            "recovered_on_startup": len(self.recovered_on_startup),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "providers": {
                "gemini": self.llm_provider.health_snapshot(),
                "heuristic_fallback": self.heuristic_provider.health_snapshot(),
            },
        }

    def get_health(self) -> Dict[str, Any]:
        counts = self.store.count_by_state()
        return {
            "status": "HEALTHY" if (self.is_running or self.store is not None) else "DEGRADED",
            "worker_online": self.is_running,
            "worker_id": self.worker_id,
            "storage_backend": self.store.backend,
            "storage_fallback_reason": self.store.backend_fallback_reason,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "queue_depth": counts.get(AgentTaskState.QUEUED.value, 0),
            "recovered_tasks_on_boot": self.recovered_on_startup,
            "providers": {
                "gemini": self.llm_provider.health_snapshot(),
                "heuristic_fallback": self.heuristic_provider.health_snapshot(),
            },
        }

    def get_metrics(self) -> Dict[str, Any]:
        tasks = self.store.list_tasks(limit=200)
        latencies_ms: List[float] = []
        verified_ok = 0
        verified_tot = 0
        total_tool_calls = 0
        for t in tasks:
            total_tool_calls += t.tool_calls_used
            if t.started_at and t.completed_at:
                latencies_ms.append(max(0.0, (t.completed_at - t.started_at).total_seconds() * 1000.0))
            if t.verification is not None:
                verified_tot += 1
                if t.verification.verification_passed:
                    verified_ok += 1

        counts = self.store.count_by_state()
        avg_lat = round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0
        comp_n = counts.get(AgentTaskState.COMPLETED.value, 0)
        fail_n = counts.get(AgentTaskState.FAILED.value, 0)
        tot_term = comp_n + fail_n
        return {
            "total_tasks": sum(counts.values()),
            "counts_by_state": counts,
            "completion_rate_pct": round((comp_n / tot_term) * 100.0, 2) if tot_term > 0 else 0.0,
            "verification_pass_rate_pct": round((verified_ok / verified_tot) * 100.0, 2) if verified_tot > 0 else 0.0,
            "avg_task_latency_ms": avg_lat,
            "total_tool_calls": total_tool_calls,
            "tool_metrics": self.registry.list_catalog(),
            "provider_metrics": self.llm_provider.health_snapshot(),
        }


def run_standalone_worker() -> None:
    """Dedicated standalone worker process entrypoint for separated multi-process deployments."""
    worker = AgentBackgroundWorker()
    worker.start()
    logger.info("ApexQuant standalone agent worker running (%s)...", worker.worker_id)
    try:
        while True:
            time.sleep(2.0)
    except KeyboardInterrupt:
        worker.stop()


if __name__ == "__main__":
    run_standalone_worker()
