"""Typed Pydantic domain contracts for the ApexQuant Autonomous Intelligence Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class AgentTaskState(str, Enum):
    """Lifecycle states of a persistent background autonomous agent task."""

    QUEUED = "QUEUED"
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    PAUSED = "PAUSED"
    RETRYING = "RETRYING"
    NEEDS_ATTENTION = "NEEDS_ATTENTION"


TERMINAL_TASK_STATES = {
    AgentTaskState.COMPLETED,
    AgentTaskState.FAILED,
    AgentTaskState.CANCELLED,
}

ACTIVE_TASK_STATES = {
    AgentTaskState.QUEUED,
    AgentTaskState.PLANNING,
    AgentTaskState.RUNNING,
    AgentTaskState.VERIFYING,
    AgentTaskState.RETRYING,
}


class PermissionTier(str, Enum):
    """Least-privilege execution permission tiers for registered tools."""

    READ_ONLY = "READ_ONLY"
    COMPUTE = "COMPUTE"
    SIMULATION = "SIMULATION"
    RISK_PROPOSAL_ONLY = "RISK_PROPOSAL_ONLY"


class MemoryKind(str, Enum):
    """Strict isolation across the five persistent memory namespaces."""

    WORKING = "working"
    TASK_HISTORY = "task_history"
    USER_CONFIG = "user_config"
    VERIFIED_KNOWLEDGE = "verified_knowledge"
    STRATEGY_PERFORMANCE = "strategy_performance"


class AgentBudget(BaseModel):
    """Hard resource bounds preventing runaway loops and excessive API spend."""

    max_steps: int = Field(default=8, ge=1, le=20)
    max_tool_calls: int = Field(default=14, ge=1, le=35)
    max_llm_calls: int = Field(default=6, ge=0, le=15)
    max_replans: int = Field(default=2, ge=0, le=5)
    max_retries: int = Field(default=2, ge=0, le=5)
    timeout_seconds: float = Field(default=90.0, gt=1.0, le=600.0)


class ToolSpec(BaseModel):
    """Schema-verified metadata descriptor for an agent-callable platform tool."""

    name: str
    description: str
    category: str
    permission: PermissionTier = PermissionTier.READ_ONLY
    timeout_seconds: float = Field(default=20.0, gt=0.1, le=120.0)
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    output_schema: Dict[str, Any] = Field(default_factory=dict)
    max_calls_per_task: int = Field(default=4, ge=1, le=20)
    requires_network: bool = False


class ToolExecutionResult(BaseModel):
    """Structured tool output separating verified execution status from raw payload."""

    tool_name: str
    step_id: str
    success: bool
    status: Literal["OK", "ERROR", "TIMEOUT", "PERMISSION_DENIED", "VALIDATION_ERROR", "UNAVAILABLE"] = "OK"
    elapsed_ms: float = 0.0
    data_source_type: str = "SYSTEM"
    summary: str = ""
    output: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PlanStep(BaseModel):
    """Single bounded subtask node in a DAG / sequential execution plan."""

    step_id: str
    tool_name: str
    purpose: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(default_factory=list)
    status: Literal["PENDING", "RUNNING", "COMPLETED", "FAILED", "SKIPPED"] = "PENDING"
    required: bool = True
    output_summary: str = ""
    error: Optional[str] = None


class ExecutionPlan(BaseModel):
    """Structured plan linking user objective, dependencies, and tool sequence."""

    objective: str
    planner_mode: Literal["llm_structured", "deterministic_heuristic"] = "deterministic_heuristic"
    rationale_summary: str
    detected_symbols: List[str] = Field(default_factory=list)
    steps: List[PlanStep] = Field(default_factory=list)
    revision: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class VerificationReport(BaseModel):
    """Independent post-execution epistemic & quality verification report."""

    verification_passed: bool
    completeness_score: float = Field(ge=0.0, le=1.0)
    data_trustworthy: bool
    epistemic_separation_valid: bool = True
    observed_facts: List[str] = Field(default_factory=list)
    statistical_associations: List[str] = Field(default_factory=list)
    model_estimates: List[str] = Field(default_factory=list)
    hypotheses: List[str] = Field(default_factory=list)
    contradicting_evidence: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)
    needs_replan: bool = False
    replan_reason: Optional[str] = None
    verified_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AgentEventRecord(BaseModel):
    """Observable append-only telemetry event without exposing raw hidden chain-of-thought."""

    event_id: str
    task_id: str
    seq: int = 0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: Literal[
        "STATE_CHANGE",
        "PLAN",
        "REPLAN",
        "REASONING_SUMMARY",
        "TOOL_CALL",
        "TOOL_RESULT",
        "VERIFICATION",
        "RETRY",
        "WARNING",
        "ERROR",
        "CONCLUSION",
    ]
    level: Literal["INFO", "SUCCESS", "WARNING", "ERROR"] = "INFO"
    step_id: Optional[str] = None
    tool_name: Optional[str] = None
    summary: str
    payload: Dict[str, Any] = Field(default_factory=dict)


class AgentTaskRecord(BaseModel):
    """Full persistent record of an autonomous agent task."""

    task_id: str
    idempotency_key: Optional[str] = None
    objective: str
    symbol_hint: Optional[str] = None
    task_type: str = "autonomous_research"
    priority: int = Field(default=5, ge=1, le=10)
    state: AgentTaskState = AgentTaskState.QUEUED
    use_mock: bool = False
    budget: AgentBudget = Field(default_factory=AgentBudget)
    plan: Optional[ExecutionPlan] = None
    verification: Optional[VerificationReport] = None
    result: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    retry_count: int = 0
    checkpoint_step: int = 0
    tool_calls_used: int = 0
    llm_calls_used: int = 0
    worker_id: Optional[str] = None
    lease_expires_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class MemoryEntry(BaseModel):
    """Versioned, integrity-verified persistent memory record."""

    memory_id: str
    kind: MemoryKind
    namespace: str = "default"
    subject: str
    version: int = 1
    content: Dict[str, Any] = Field(default_factory=dict)
    provenance: str = "agent_verified"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    epistemic_status: str = "OBSERVED_MARKET_DATA"
    checksum_sha256: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: Optional[datetime] = None
