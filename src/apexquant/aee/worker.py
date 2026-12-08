"""Continuous Bounded AEE Worker, Persistent Queue, and Experiment Orchestrator."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from .. import __version__ as APEX_VERSION
from ..core.config import settings
from .analyzer import AEERepoAnalyzer
from .contracts import (
    AEETaskRecord,
    AEETaskStatus,
    BudgetPolicy,
    ExperimentRecord,
    ExperimentStatus,
    ImprovementProposal,
    QuantResearchAuditReport,
    WorkerLifecycleState,
)
from .git_ops import AEE_DEV_BRANCH, AEEGitManager
from .llm_client import AEELiveLLMClient, AEELLMUnavailableError
from .quant_auditor import AEEQuantAuditor
from .scoring import AEEScorer
from .storage import AEEPersistenceStore
from .worktree_runner import AEEWorktreeRunner

logger = logging.getLogger("apexquant.aee.worker")


def resolve_git_binary() -> str:
    env_override = os.getenv("AEE_GIT_BIN", "").strip()
    if env_override and Path(env_override).exists():
        return env_override
    env_git = shutil.which("git")
    if env_git:
        return env_git
    for base in (Path(settings.project_root), Path(__file__).resolve().parents[3]):
        bundled = base / "mingit" / "cmd" / "git.exe"
        if bundled.exists():
            return str(bundled)
    return "git"


class AEEWorkerEngine:
    """Persistent bounded worker orchestrating repository inspection, patching, validation, scoring, and Git commits."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        store: Optional[AEEPersistenceStore] = None,
        llm_client: Optional[AEELiveLLMClient] = None,
        budget: Optional[BudgetPolicy] = None,
        git_bin: Optional[str] = None,
        worker_id: str = "aee-worker-primary",
    ) -> None:
        self.repo_root = (repo_root or settings.project_root).resolve()
        self.store = store or AEEPersistenceStore()
        self.llm_client = llm_client or AEELiveLLMClient()
        self.budget = budget or BudgetPolicy()
        self.git_bin = git_bin or resolve_git_binary()
        self.worker_id = worker_id

        self.analyzer = AEERepoAnalyzer(self.repo_root, self.git_bin)
        self.worktree_runner = AEEWorktreeRunner(self.repo_root, self.git_bin)
        self.git_manager = AEEGitManager(self.repo_root, self.git_bin, self.store)
        self.quant_auditor = AEEQuantAuditor(self.repo_root)

        self._lock = threading.RLock()
        self._cycle_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.status: WorkerLifecycleState = WorkerLifecycleState.STOPPED
        self.active_task_id: Optional[str] = None
        self.active_experiment_id: Optional[str] = None
        self.consecutive_failures: int = 0
        self.cycle_count: int = 0
        self.tokens_used_total: int = 0
        self.started_at: Optional[datetime] = None
        self.paused_at: Optional[datetime] = None
        self.last_heartbeat: Optional[datetime] = None
        self.recovered_on_startup: int = 0
        self.last_error: Optional[str] = None
        self._rejected_fingerprints: set[str] = set()

        self._restore_persistent_state()

    def _restore_persistent_state(self) -> None:
        prev = self.store.get_worker_state(self.worker_id)
        if prev:
            self.consecutive_failures = int(prev.get("consecutive_failures", 0) or 0)
            self.cycle_count = int(prev.get("cycle_count", 0) or 0)
            self.tokens_used_total = int(prev.get("tokens_used_total", 0) or 0)
            raw_st = str(prev.get("status", "STOPPED"))
            if raw_st == WorkerLifecycleState.PAUSED.value:
                self.status = WorkerLifecycleState.PAUSED

        # Recover orphaned worktrees and re-queue any interrupted RUNNING tasks
        self.worktree_runner.cleanup_worktree(None, None)
        self.recovered_on_startup = self.store.recover_interrupted_tasks()
        if self.recovered_on_startup > 0:
            self.store.log_event(
                "RECOVERY",
                f"Recovered {self.recovered_on_startup} interrupted AEE task(s) cleanly across worker restart.",
                level="WARNING",
            )

        for exp in self.store.list_experiments(limit=100):
            if exp.status == ExperimentStatus.REJECTED and exp.proposal and exp.proposal.fingerprint:
                self._rejected_fingerprints.add(exp.proposal.fingerprint)

        self._persist_state()

    def _persist_state(self) -> None:
        self.last_heartbeat = datetime.now(timezone.utc)
        self.store.save_worker_state(
            worker_id=self.worker_id,
            status=self.status,
            aee_branch=AEE_DEV_BRANCH,
            active_task_id=self.active_task_id,
            active_experiment_id=self.active_experiment_id,
            consecutive_failures=self.consecutive_failures,
            cycle_count=self.cycle_count,
            tokens_used_total=self.tokens_used_total,
            started_at=self.started_at,
            paused_at=self.paused_at,
            last_heartbeat=self.last_heartbeat,
            config=self.budget.model_dump(mode="json"),
        )

    def start(self) -> Dict[str, Any]:
        """Starts the continuous bounded AEE worker loop (never runs if previously locked STOPPED only cleanly)."""
        with self._lock:
            self._stop_evt.clear()
            self.paused_at = None
            if not self.started_at:
                self.started_at = datetime.now(timezone.utc)
            self.status = WorkerLifecycleState.RUNNING if self.llm_client.is_configured() else WorkerLifecycleState.UNAVAILABLE
            if self.status == WorkerLifecycleState.UNAVAILABLE:
                self.last_error = self.llm_client.last_error
            self._persist_state()
            self.store.log_event("WORKER", f"AEE worker start requested -> status={self.status.value}.")
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="ApexQuantAEEWorker", daemon=True)
                self._thread.start()
        return self.get_status()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            self.status = WorkerLifecycleState.PAUSED
            self.paused_at = datetime.now(timezone.utc)
            self._persist_state()
            self.store.log_event("WORKER", "AEE worker paused by operator.")
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._stop_evt.set()
            self.status = WorkerLifecycleState.STOPPED
            self._persist_state()
            self.store.log_event("WORKER", "AEE worker stopped by operator.")
        t = self._thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)
        return self.get_status()

    def enqueue_task(self, task_type: str, objective: str, dedup_key: Optional[str] = None, priority: int = 5) -> AEETaskRecord:
        if dedup_key and self.store.has_recent_dedup_key(dedup_key):
            raise ValueError(f"Duplicate task ignored (dedup_key='{dedup_key}').")
        rec = AEETaskRecord(
            task_id=f"AEET_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            task_type=task_type,  # type: ignore[arg-type]
            objective=objective,
            dedup_key=dedup_key,
            priority=priority,
        )
        return self.store.save_task(rec)

    def _loop(self) -> None:
        next_periodic_at = time.monotonic() + float(self.budget.cycle_interval_seconds)
        while not self._stop_evt.is_set():
            try:
                if self.status == WorkerLifecycleState.RUNNING and self.active_experiment_id is None and not self._cycle_lock.locked():
                    queued = self.store.claim_next_queued_task()
                    if queued is not None:
                        self._execute_task_record(queued)
                    elif time.monotonic() >= next_periodic_at:
                        if self.cycle_count < self.budget.max_cycles_per_session:
                            self.run_single_cycle()
                        next_periodic_at = time.monotonic() + float(self.budget.cycle_interval_seconds)
                self._persist_state()
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("AEE worker loop iteration exception: %s", exc)
            self._stop_evt.wait(timeout=1.0)

    def _execute_task_record(self, task: AEETaskRecord) -> ExperimentRecord | QuantResearchAuditReport | None:
        self.active_task_id = task.task_id
        self._persist_state()
        try:
            if task.task_type == "quant_audit":
                rep = self.run_quant_audit(experiment_id=task.experiment_id)
                task.status = AEETaskStatus.COMPLETED
                task.completed_at = datetime.now(timezone.utc)
                self.store.save_task(task)
                return rep

            exp = self.run_single_cycle(objective=task.objective, existing_task=task)
            return exp
        except Exception as exc:
            task.status = AEETaskStatus.FAILED
            task.error = str(exc)
            task.completed_at = datetime.now(timezone.utc)
            self.store.save_task(task)
            self.consecutive_failures += 1
            self._check_failure_cutoff()
            return None
        finally:
            self.active_task_id = None
            self.active_experiment_id = None
            self._persist_state()

    def _check_failure_cutoff(self) -> None:
        if self.consecutive_failures >= self.budget.max_consecutive_failures:
            self.status = WorkerLifecycleState.PAUSED
            self.paused_at = datetime.now(timezone.utc)
            self.store.log_event(
                "SAFETY_HALT",
                f"Worker auto-paused after {self.consecutive_failures} consecutive failures.",
                level="ERROR",
            )

    def run_quant_audit(self, experiment_id: Optional[str] = None) -> QuantResearchAuditReport:
        rep = self.quant_auditor.run_audit(experiment_id=experiment_id)
        self.store.save_quant_audit(rep)
        self.store.log_event(
            "QUANT_AUDIT",
            f"Quant audit {rep.audit_id} scanned {len(rep.modules_scanned)} modules ({len(rep.findings)} findings).",
            experiment_id=experiment_id,
            payload={"audit_id": rep.audit_id, "sha256": rep.report_sha256},
        )
        return rep

    def run_single_cycle(
        self,
        objective: str = "Inspect repository, fix one verified code/type/lint/quant defect safely",
        run_full_tests: bool = True,
        include_quant_audit: bool = True,
        existing_task: Optional[AEETaskRecord] = None,
    ) -> ExperimentRecord:
        """Runs one complete bounded autonomous engineering cycle via the configured real LLM."""
        if not self.llm_client.is_configured():
            self.status = WorkerLifecycleState.UNAVAILABLE
            self.last_error = self.llm_client.last_error
            self._persist_state()
            raise AEELLMUnavailableError(self.llm_client.last_error or "Real LLM credentials unavailable.")

        with self._cycle_lock:
            task = existing_task or self.enqueue_task(task_type="engineering_cycle", objective=objective)
            task.status = AEETaskStatus.RUNNING
            task.started_at = task.started_at or datetime.now(timezone.utc)
            self.store.save_task(task)

            try:
                baseline_commit = self.git_manager.ensure_aee_branch("HEAD")
                inspect_wt = Path(tempfile.mkdtemp(prefix="apex_aee_inspect_"))
                ok_wt, wt_err = self.worktree_runner.create_isolated_worktree(inspect_wt, baseline_commit, new_branch=None)
                if not ok_wt:
                    raise RuntimeError(f"Inspection worktree creation failed: {wt_err}")
                try:
                    inspection = self.analyzer.inspect_repository(inspect_wt)
                    proposal = self.analyzer.generate_improvement_proposal(
                        llm_client=self.llm_client,
                        inspection=inspection,
                        target_root=inspect_wt,
                        budget=self.budget,
                        rejected_fingerprints=self._rejected_fingerprints,
                    )
                finally:
                    self.worktree_runner.cleanup_worktree(inspect_wt, None)
                    shutil.rmtree(inspect_wt, ignore_errors=True)
                self.tokens_used_total += proposal.tokens_used
            except AEELLMUnavailableError as exc:
                self.status = WorkerLifecycleState.UNAVAILABLE
                self.last_error = str(exc)
                task.status = AEETaskStatus.FAILED
                task.error = str(exc)
                task.completed_at = datetime.now(timezone.utc)
                self.store.save_task(task)
                self._persist_state()
                raise
            except Exception as exc:
                task.status = AEETaskStatus.FAILED
                task.error = str(exc)
                task.completed_at = datetime.now(timezone.utc)
                self.store.save_task(task)
                self.consecutive_failures += 1
                self._check_failure_cutoff()
                raise

            return self.run_candidate_patch_experiment(
                proposal=proposal,
                objective=objective,
                run_full_tests=run_full_tests,
                include_quant_audit=include_quant_audit,
                task=task,
                dependency_status=inspection.get("dependencies"),
                baseline_commit=baseline_commit,
            )

    def run_candidate_patch_experiment(
        self,
        proposal: ImprovementProposal,
        objective: str = "Validate candidate code patch in isolated worktree",
        run_full_tests: bool = True,
        include_quant_audit: bool = False,
        task: Optional[AEETaskRecord] = None,
        dependency_status: Optional[Dict[str, Any]] = None,
        baseline_commit: Optional[str] = None,
    ) -> ExperimentRecord:
        """Executes isolated worktree validation, scoring, rejection or commit cleanly."""
        self.cycle_count += 1
        base_sha = baseline_commit or self.git_manager.ensure_aee_branch("HEAD")
        exp_id = f"EXP_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        task_obj = task or self.enqueue_task(task_type="candidate_patch", objective=objective)
        task_obj.experiment_id = exp_id
        task_obj.status = AEETaskStatus.RUNNING
        task_obj.started_at = task_obj.started_at or datetime.now(timezone.utc)
        self.store.save_task(task_obj)

        exp = ExperimentRecord(
            experiment_id=exp_id,
            task_id=task_obj.task_id,
            status=ExperimentStatus.VALIDATING,
            aee_branch=AEE_DEV_BRANCH,
            baseline_commit=base_sha,
            proposal=proposal,
        )
        self.active_experiment_id = exp_id
        self.store.save_experiment(exp)
        self._persist_state()

        dep_info = dependency_status or self.analyzer.inspect_dependency_status()
        quant_rep: Optional[QuantResearchAuditReport] = (
            self.run_quant_audit(experiment_id=exp_id) if include_quant_audit else None
        )

        commit_holder: Dict[str, Any] = {}

        def _on_verified_commit(cand_wt: Path, rep: Any) -> Dict[str, Any]:
            new_sha, rbk_tag, apr = self.git_manager.commit_verified_worktree(cand_wt, exp_id, proposal, rep)
            commit_holder["commit_sha"] = new_sha
            commit_holder["rollback_ref"] = rbk_tag
            commit_holder["approval"] = apr
            return commit_holder

        validation, snapshots, _ = self.worktree_runner.execute_validation_experiment(
            experiment_id=exp_id,
            baseline_commit=base_sha,
            proposal=proposal,
            budget=self.budget,
            run_full_tests=run_full_tests,
            on_verified_commit_cb=_on_verified_commit,
        )

        for snap in snapshots:
            self.store.record_patch_artifact(
                exp_id, snap["file_path"], snap["before_sha256"], snap["after_sha256"], validation.diff_text
            )
        if validation.tests_baseline:
            self.store.record_test_run(exp_id, validation.tests_baseline)
        if validation.tests_candidate:
            self.store.record_test_run(exp_id, validation.tests_candidate)
        if validation.benchmark_baseline:
            self.store.record_benchmark(exp_id, validation.benchmark_baseline)
        if validation.benchmark_candidate:
            self.store.record_benchmark(exp_id, validation.benchmark_candidate)

        scorecard = AEEScorer.score_experiment(
            validation=validation,
            ast_baseline=validation.ast_baseline,
            ast_candidate=validation.ast_candidate,
            dependency_status=dep_info,
            quant_audit=quant_rep,
            recovery_verified=self.recovered_on_startup > 0 if self.recovered_on_startup > 0 else None,
        )
        self.store.record_scorecard(scorecard)

        exp.validation = validation
        exp.scorecard = scorecard
        exp.completed_at = datetime.now(timezone.utc)

        if validation.validation_passed and commit_holder.get("commit_sha"):
            exp.status = ExperimentStatus.COMMITTED
            exp.candidate_commit = commit_holder["commit_sha"]
            exp.rollback_ref = commit_holder["rollback_ref"]
            task_obj.status = AEETaskStatus.COMPLETED
            self.consecutive_failures = 0
        else:
            exp.status = ExperimentStatus.REJECTED
            exp.rejection_reason = validation.rejection_reason or "Validation failed."
            task_obj.status = AEETaskStatus.REJECTED
            task_obj.error = exp.rejection_reason
            if proposal.fingerprint:
                self._rejected_fingerprints.add(proposal.fingerprint)
            self.consecutive_failures += 1
            self.store.log_event(
                "EXPERIMENT_REJECTED",
                f"Experiment {exp_id} rejected cleanly (no commit): {exp.rejection_reason}",
                level="WARNING",
                experiment_id=exp_id,
                task_id=task_obj.task_id,
            )

        task_obj.completed_at = exp.completed_at
        self.store.save_task(task_obj)
        self.store.save_experiment(exp)
        self._check_failure_cutoff()
        self.active_experiment_id = None
        self._persist_state()
        return exp

    def get_status(self) -> Dict[str, Any]:
        llm_st = self.llm_client.availability_status()
        git_info = self.git_manager.current_repo_info()
        exps = self.store.list_experiments(limit=50)
        latest_exp = exps[0] if exps else None
        latest_score = self.store.get_latest_scorecard()
        latest_test = latest_exp.validation.tests_candidate if (latest_exp and latest_exp.validation) else None
        pending_approvals = self.store.list_approvals()

        return {
            "worker_id": self.worker_id,
            "worker_status": self.status.value,
            "llm": llm_st,
            "repository_version": APEX_VERSION,
            "git": git_info,
            "active_task_id": self.active_task_id,
            "active_experiment_id": self.active_experiment_id,
            "recovered_on_startup": self.recovered_on_startup,
            "consecutive_failures": self.consecutive_failures,
            "cycle_count": self.cycle_count,
            "tokens_used_total": self.tokens_used_total,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "paused_at": self.paused_at.isoformat() if self.paused_at else None,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "last_error": self.last_error,
            "budget": self.budget.model_dump(mode="json"),
            "storage_backend": self.store.backend,
            "tests": {
                "passed": latest_test.passed if latest_test else None,
                "failed": latest_test.failed if latest_test else None,
                "skipped": latest_test.skipped if latest_test else None,
                "errors": latest_test.errors if latest_test else None,
                "elapsed_s": latest_test.elapsed_s if latest_test else None,
                "status": latest_test.status if latest_test else "UNAVAILABLE",
            },
            "scores": {
                "baseline_score": latest_score.baseline_score if latest_score else None,
                "current_score": latest_score.current_score if latest_score else None,
                "delta": latest_score.delta if latest_score else None,
                "engineering_score": (
                    latest_score.dimensions["engineering"].current_score
                    if (latest_score and "engineering" in latest_score.dimensions)
                    else None
                ),
                "quantitative_research_score": (
                    latest_score.dimensions["quantitative_research"].current_score
                    if (latest_score and "quantitative_research" in latest_score.dimensions)
                    else None
                ),
                "confidence": latest_score.confidence if latest_score else None,
                "measured_at": latest_score.measured_at.isoformat() if latest_score else None,
                "unavailable_metrics": latest_score.unavailable_metrics if latest_score else ["all_metrics_unmeasured"],
            },
            "counts": {
                "experiments_total": len(exps),
                "experiments_committed": sum(1 for e in exps if e.status == ExperimentStatus.COMMITTED),
                "experiments_rejected": sum(1 for e in exps if e.status == ExperimentStatus.REJECTED),
                "approvals_pending": sum(1 for a in pending_approvals if a.status.value == "PENDING_HUMAN_REVIEW"),
            },
        }


def run_standalone_aee_worker() -> None:
    """Dedicated persistent AEE worker CLI entrypoint (`python -m apexquant.aee.worker`)."""
    engine = AEEWorkerEngine()
    st = engine.start()
    logger.info("ApexQuant AEE worker running (%s, llm=%s)...", engine.worker_id, st["llm"]["status"])
    try:
        while True:
            time.sleep(2.0)
    except KeyboardInterrupt:
        engine.stop()


if __name__ == "__main__":
    run_standalone_aee_worker()
