"""Unified Versioned Autonomous Agent REST & Server-Sent Events API (/api/v1/agent/*)."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, Callable, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..api.security import verify_api_access
from .contracts import AgentBudget, AgentTaskState, MemoryKind
from .worker import AgentBackgroundWorker

agent_v1_router = APIRouter(prefix="/api/v1/agent", tags=["autonomous-agent"])

_worker_instance: Optional[AgentBackgroundWorker] = None
_runtime_provider: Optional[Callable[[], Dict[str, Any]]] = None


def configure_agent_runtime(provider: Callable[[], Dict[str, Any]]) -> None:
    """Binds live platform singletons (shared_broker, risk_engine, kill_switch) into the agent worker."""
    global _runtime_provider
    _runtime_provider = provider


def get_agent_worker() -> AgentBackgroundWorker:
    global _worker_instance
    if _worker_instance is None:
        _worker_instance = AgentBackgroundWorker(runtime_provider=_runtime_provider)
    return _worker_instance


def set_agent_worker(worker: Optional[AgentBackgroundWorker]) -> None:
    global _worker_instance
    _worker_instance = worker


class CreateAgentTaskRequest(BaseModel):
    objective: str = Field(min_length=3, max_length=2000)
    symbol_hint: Optional[str] = Field(default=None, max_length=24)
    task_type: str = Field(default="autonomous_research", max_length=64)
    priority: int = Field(default=5, ge=1, le=10)
    use_mock: bool = False
    idempotency_key: Optional[str] = Field(default=None, max_length=128)
    max_steps: int = Field(default=8, ge=1, le=20)
    max_tool_calls: int = Field(default=14, ge=1, le=35)
    timeout_seconds: float = Field(default=90.0, gt=1.0, le=600.0)


@agent_v1_router.post("/tasks", dependencies=[Depends(verify_api_access)])
def create_agent_task(
    req: CreateAgentTaskRequest,
    idempotency_key: Annotated[Optional[str], Header(alias="Idempotency-Key")] = None,
) -> Dict[str, Any]:
    """Queues an autonomous multi-step goal for background execution with idempotency support."""
    worker = get_agent_worker()
    idem = (req.idempotency_key or idempotency_key or "").strip() or None
    budget = AgentBudget(
        max_steps=req.max_steps,
        max_tool_calls=req.max_tool_calls,
        timeout_seconds=req.timeout_seconds,
    )
    try:
        task = worker.submit_task(
            objective=req.objective,
            symbol_hint=req.symbol_hint,
            task_type=req.task_type,
            priority=req.priority,
            use_mock=req.use_mock,
            budget=budget,
            idempotency_key=idem,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"task_id": task.task_id, "state": task.state.value, "task": task.model_dump(mode="json")}


@agent_v1_router.get("/tasks")
def list_agent_tasks(
    state: Annotated[Optional[str], Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Dict[str, Any]:
    worker = get_agent_worker()
    parsed_state: Optional[AgentTaskState] = None
    if state:
        try:
            parsed_state = AgentTaskState(state.upper())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid task state '{state}'.") from exc
    tasks = worker.store.list_tasks(state=parsed_state, limit=limit, offset=offset)
    return {
        "count": len(tasks),
        "limit": limit,
        "offset": offset,
        "tasks": [t.model_dump(mode="json") for t in tasks],
    }


@agent_v1_router.get("/tasks/{task_id}")
def get_agent_task(task_id: str) -> Dict[str, Any]:
    worker = get_agent_worker()
    task = worker.store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return {"task": task.model_dump(mode="json")}


@agent_v1_router.post("/tasks/{task_id}/cancel", dependencies=[Depends(verify_api_access)])
def cancel_agent_task(task_id: str) -> Dict[str, Any]:
    worker = get_agent_worker()
    task = worker.cancel_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return {"task_id": task.task_id, "state": task.state.value, "task": task.model_dump(mode="json")}


@agent_v1_router.post("/tasks/{task_id}/pause", dependencies=[Depends(verify_api_access)])
def pause_agent_task(task_id: str) -> Dict[str, Any]:
    worker = get_agent_worker()
    task = worker.pause_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return {"task_id": task.task_id, "state": task.state.value, "task": task.model_dump(mode="json")}


@agent_v1_router.post("/tasks/{task_id}/resume", dependencies=[Depends(verify_api_access)])
def resume_agent_task(task_id: str) -> Dict[str, Any]:
    worker = get_agent_worker()
    task = worker.resume_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return {"task_id": task.task_id, "state": task.state.value, "task": task.model_dump(mode="json")}


@agent_v1_router.get("/tasks/{task_id}/events")
def get_agent_task_events(
    task_id: str,
    since_seq: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> Dict[str, Any]:
    worker = get_agent_worker()
    task = worker.store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    events = worker.store.get_events(task_id, since_seq=since_seq, limit=limit)
    return {
        "task_id": task_id,
        "state": task.state.value,
        "events": [e.model_dump(mode="json") for e in events],
    }


def format_sse_frame(event_name: str, payload: Dict[str, Any], event_id: Optional[str] = None) -> str:
    """Formats a compliant Server-Sent Events frame cleanly."""
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event_name}")
    lines.append(f"data: {json.dumps(payload)}")
    return "\n".join(lines) + "\n\n"


@agent_v1_router.get("/tasks/{task_id}/stream")
async def stream_agent_task_events(
    task_id: str,
    since_seq: Annotated[int, Query(ge=0)] = 0,
):
    """Streams live task events and state transitions via Server-Sent Events (SSE)."""
    worker = get_agent_worker()
    task = worker.store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

    async def _gen():
        last_seq = since_seq
        for _ in range(300):  # bounded max stream lifetime (~150s)
            events = worker.store.get_events(task_id, since_seq=last_seq, limit=100)
            for ev in events:
                last_seq = max(last_seq, ev.seq)
                yield format_sse_frame(ev.event_type, ev.model_dump(mode="json"), event_id=str(ev.seq))

            cur = worker.store.get_task(task_id)
            if not cur:
                break
            if cur.state.value in ("COMPLETED", "FAILED", "CANCELLED"):
                yield format_sse_frame("TASK_DONE", {"task_id": task_id, "state": cur.state.value}, event_id=str(last_seq))
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(_gen(), media_type="text/event-stream")


@agent_v1_router.get("/status")
def get_agent_status() -> Dict[str, Any]:
    return get_agent_worker().get_status()


@agent_v1_router.get("/tools")
def list_agent_tools() -> Dict[str, Any]:
    catalog = get_agent_worker().registry.list_catalog()
    return {"count": len(catalog), "tools": catalog}


@agent_v1_router.get("/health")
def get_agent_health() -> Dict[str, Any]:
    return get_agent_worker().get_health()


@agent_v1_router.get("/memory")
def list_agent_memory(
    kind: Annotated[Optional[str], Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> Dict[str, Any]:
    worker = get_agent_worker()
    parsed_kind: Optional[MemoryKind] = None
    if kind:
        try:
            parsed_kind = MemoryKind(kind.lower())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid memory kind '{kind}'.") from exc
    entries = worker.memory.list_entries(kind=parsed_kind, limit=limit)
    return {"count": len(entries), "entries": entries}


@agent_v1_router.get("/metrics")
def get_agent_metrics() -> Dict[str, Any]:
    return get_agent_worker().get_metrics()
