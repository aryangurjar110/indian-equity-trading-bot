"""ApexQuant Autonomous Intelligence Engine (`apexquant.agent`)."""

from .api import agent_v1_router, configure_agent_runtime, get_agent_worker, set_agent_worker
from .contracts import (
    AgentBudget,
    AgentEventRecord,
    AgentTaskRecord,
    AgentTaskState,
    ExecutionPlan,
    MemoryEntry,
    MemoryKind,
    PermissionTier,
    PlanStep,
    ToolExecutionResult,
    ToolSpec,
    VerificationReport,
)
from .memory import AgentMemoryStore
from .orchestrator import AgentOrchestrator
from .planner import DynamicPlanner
from .providers import DeterministicHeuristicProvider, GeminiModelProvider, ModelProvider
from .security import AgentPolicyGuard, detect_prompt_injection, sanitize_external_text, sanitize_payload
from .storage import AgentPersistenceStore
from .tools import ToolRegistry, build_default_tool_registry
from .verifier import SelfEvaluatorVerifier
from .worker import AgentBackgroundWorker

__all__ = [
    "AgentBackgroundWorker",
    "AgentBudget",
    "AgentEventRecord",
    "AgentMemoryStore",
    "AgentOrchestrator",
    "AgentPersistenceStore",
    "AgentPolicyGuard",
    "AgentTaskRecord",
    "AgentTaskState",
    "DeterministicHeuristicProvider",
    "DynamicPlanner",
    "ExecutionPlan",
    "GeminiModelProvider",
    "MemoryEntry",
    "MemoryKind",
    "ModelProvider",
    "PermissionTier",
    "PlanStep",
    "SelfEvaluatorVerifier",
    "ToolExecutionResult",
    "ToolRegistry",
    "ToolSpec",
    "VerificationReport",
    "agent_v1_router",
    "build_default_tool_registry",
    "configure_agent_runtime",
    "detect_prompt_injection",
    "get_agent_worker",
    "sanitize_external_text",
    "sanitize_payload",
    "set_agent_worker",
]
