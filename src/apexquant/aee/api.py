"""Versioned REST API (/api/v1/aee/*) for the ApexQuant Autonomous Engineering System."""

from __future__ import annotations

import os
from typing import Annotated, Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ..api.security import verify_api_access
from .contracts import ApprovalStatus
from .llm_client import AEELLMUnavailableError
from .worker import AEEWorkerEngine

aee_v1_router = APIRouter(prefix="/api/v1/aee", tags=["autonomous-engineering-engine"])

_aee_worker_instance: Optional[AEEWorkerEngine] = None


def get_aee_worker() -> AEEWorkerEngine:
    global _aee_worker_instance
    if _aee_worker_instance is None:
        _aee_worker_instance = AEEWorkerEngine()
    return _aee_worker_instance


def set_aee_worker(worker: Optional[AEEWorkerEngine]) -> None:
    global _aee_worker_instance
    _aee_worker_instance = worker


class WorkerControlRequest(BaseModel):
    action: str = Field(pattern="^(start|pause|stop)$")


class RunCycleRequest(BaseModel):
    objective: str = Field(
        default="Inspect repository, identify a genuine defect, patch in isolated worktree, validate, and score",
        min_length=5,
        max_length=1500,
    )
    run_full_tests: bool = False
    include_quant_audit: bool = True


class ApprovalDecisionRequest(BaseModel):
    decision: str = Field(pattern="^(APPROVE|REJECT|approve|reject)$")
    reviewer: str = Field(default="human-operator", min_length=2, max_length=100)
    notes: str = Field(default="", max_length=1000)
    merge_to_main: bool = False


class RollbackRequest(BaseModel):
    experiment_id: Optional[str] = None
    rollback_ref: Optional[str] = None
    reason: str = Field(default="Operator rollback via AEE dashboard", min_length=3, max_length=500)
    operator: str = Field(default="operator", min_length=2, max_length=100)


@aee_v1_router.get("/status")
def get_aee_status() -> Dict[str, Any]:
    return get_aee_worker().get_status()


@aee_v1_router.post("/worker/control", dependencies=[Depends(verify_api_access)])
def control_aee_worker(req: WorkerControlRequest) -> Dict[str, Any]:
    worker = get_aee_worker()
    if req.action == "start":
        return worker.start()
    if req.action == "pause":
        return worker.pause()
    return worker.stop()


@aee_v1_router.post("/cycles/run", dependencies=[Depends(verify_api_access)])
def run_aee_cycle(req: RunCycleRequest) -> Dict[str, Any]:
    """Triggers a bounded engineering improvement cycle (requires real LLM availability)."""
    worker = get_aee_worker()
    try:
        exp = worker.run_single_cycle(
            objective=req.objective,
            run_full_tests=req.run_full_tests,
            include_quant_audit=req.include_quant_audit,
        )
        return {"experiment_id": exp.experiment_id, "status": exp.status.value, "experiment": exp.model_dump(mode="json")}
    except AEELLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=f"UNAVAILABLE: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@aee_v1_router.post("/quant-audit/run", dependencies=[Depends(verify_api_access)])
def run_aee_quant_audit() -> Dict[str, Any]:
    rep = get_aee_worker().run_quant_audit()
    return {"audit_id": rep.audit_id, "report": rep.model_dump(mode="json")}


@aee_v1_router.get("/experiments")
def list_aee_experiments(limit: Annotated[int, Query(ge=1, le=200)] = 30) -> Dict[str, Any]:
    exps = get_aee_worker().store.list_experiments(limit=limit)
    return {"count": len(exps), "experiments": [e.model_dump(mode="json") for e in exps]}


@aee_v1_router.get("/experiments/{experiment_id}")
def get_aee_experiment(experiment_id: str) -> Dict[str, Any]:
    exp = get_aee_worker().store.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    return {"experiment": exp.model_dump(mode="json")}


@aee_v1_router.get("/scores/latest")
def get_latest_aee_scores() -> Dict[str, Any]:
    sc = get_aee_worker().store.get_latest_scorecard()
    if not sc:
        return {"status": "UNAVAILABLE", "scorecard": None, "reason": "No measured experiment scorecard exists yet."}
    return {"status": "MEASURED", "scorecard": sc.model_dump(mode="json")}


@aee_v1_router.get("/quant-audits")
def list_aee_quant_audits(limit: Annotated[int, Query(ge=1, le=100)] = 15) -> Dict[str, Any]:
    audits = get_aee_worker().store.list_quant_audits(limit=limit)
    return {"count": len(audits), "audits": [a.model_dump(mode="json") for a in audits]}


@aee_v1_router.get("/approvals")
def list_aee_approvals(
    status: Annotated[Optional[str], Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 40,
) -> Dict[str, Any]:
    parsed: Optional[ApprovalStatus] = None
    if status:
        try:
            parsed = ApprovalStatus(status.upper())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid approval status '{status}'.") from exc
    items = get_aee_worker().store.list_approvals(status=parsed, limit=limit)
    return {"count": len(items), "approvals": [a.model_dump(mode="json") for a in items]}


@aee_v1_router.post("/approvals/{approval_id}/decide", dependencies=[Depends(verify_api_access)])
def decide_aee_approval(approval_id: str, req: ApprovalDecisionRequest) -> Dict[str, Any]:
    try:
        rec = get_aee_worker().git_manager.decide_approval(
            approval_id=approval_id,
            decision=req.decision,
            reviewer=req.reviewer,
            notes=req.notes,
            merge_to_main=req.merge_to_main,
        )
        return {"approval": rec.model_dump(mode="json")}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@aee_v1_router.get("/rollbacks")
def list_aee_rollbacks(limit: Annotated[int, Query(ge=1, le=100)] = 20) -> Dict[str, Any]:
    items = get_aee_worker().store.list_rollbacks(limit=limit)
    return {"count": len(items), "rollbacks": [r.model_dump(mode="json") for r in items]}


@aee_v1_router.post("/rollbacks", dependencies=[Depends(verify_api_access)])
def trigger_aee_rollback(req: RollbackRequest) -> Dict[str, Any]:
    try:
        rec = get_aee_worker().git_manager.rollback_aee_branch(
            experiment_id=req.experiment_id,
            rollback_ref=req.rollback_ref,
            reason=req.reason,
            operator=req.operator,
        )
        return {"rollback": rec.model_dump(mode="json")}
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@aee_v1_router.get("/events")
def list_aee_events(limit: Annotated[int, Query(ge=1, le=300)] = 80) -> Dict[str, Any]:
    return {"events": get_aee_worker().store.list_events(limit=limit)}


def should_auto_start_aee() -> bool:
    return os.getenv("AEE_AUTO_START", "false").strip().lower() == "true"
