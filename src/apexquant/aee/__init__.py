"""ApexQuant Autonomous Software Engineering System (AEE)."""

from .analyzer import AEERepoAnalyzer
from .api import aee_v1_router, get_aee_worker, set_aee_worker, should_auto_start_aee
from .contracts import (
    AEETaskRecord,
    AEETaskStatus,
    ApprovalDecisionRecord,
    ApprovalStatus,
    BudgetPolicy,
    EvaluationScorecard,
    ExperimentRecord,
    ExperimentStatus,
    ImprovementProposal,
    PatchEdit,
    QuantResearchAuditReport,
    RepoIssue,
    RollbackRecord,
    ValidationReport,
    WorkerLifecycleState,
)
from .git_ops import AEE_DEV_BRANCH, AEEGitManager
from .llm_client import AEELiveLLMClient, AEELLMUnavailableError
from .quant_auditor import AEEQuantAuditor
from .scoring import AEEScorer
from .security import AEESecurityGuard
from .storage import AEEPersistenceStore
from .worker import AEEWorkerEngine
from .worktree_runner import AEEWorktreeRunner

__all__ = [
    "AEE_DEV_BRANCH",
    "AEEGitManager",
    "AEELiveLLMClient",
    "AEELLMUnavailableError",
    "AEEPersistenceStore",
    "AEEQuantAuditor",
    "AEERepoAnalyzer",
    "AEEScorer",
    "AEESecurityGuard",
    "AEETaskRecord",
    "AEETaskStatus",
    "AEEWorkerEngine",
    "AEEWorktreeRunner",
    "ApprovalDecisionRecord",
    "ApprovalStatus",
    "BudgetPolicy",
    "EvaluationScorecard",
    "ExperimentRecord",
    "ExperimentStatus",
    "ImprovementProposal",
    "PatchEdit",
    "QuantResearchAuditReport",
    "RepoIssue",
    "RollbackRecord",
    "ValidationReport",
    "WorkerLifecycleState",
    "aee_v1_router",
    "get_aee_worker",
    "set_aee_worker",
    "should_auto_start_aee",
]
