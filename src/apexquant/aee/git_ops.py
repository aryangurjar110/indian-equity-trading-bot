"""Dedicated AEE Branch Commit, Rollback, and Human Approval Gate Controller."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .contracts import (
    ApprovalDecisionRecord,
    ApprovalStatus,
    ImprovementProposal,
    RollbackRecord,
    ValidationReport,
)
from .storage import AEEPersistenceStore

logger = logging.getLogger("apexquant.aee.git")
AEE_DEV_BRANCH = "aee/autonomous-dev"


class AEEGitManager:
    """Executes safe non-destructive Git commits, rollback refs, and human-gated merges."""

    def __init__(self, repo_root: Path, git_bin: str, store: AEEPersistenceStore) -> None:
        self.repo_root = repo_root.resolve()
        self.git_bin = git_bin
        self.store = store

    def _run_git(self, args: List[str], cwd: Optional[Path] = None, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [self.git_bin, *args],
            cwd=str((cwd or self.repo_root).resolve()),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def current_repo_info(self) -> Dict[str, str]:
        main_branch = self._run_git(["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip() or "main"
        main_head = self._run_git(["rev-parse", "HEAD"]).stdout.strip() or "unknown"
        aee_head = self._run_git(["rev-parse", f"refs/heads/{AEE_DEV_BRANCH}"]).stdout.strip()
        if not aee_head:
            aee_head = main_head
        return {
            "main_branch": main_branch,
            "main_commit": main_head,
            "aee_branch": AEE_DEV_BRANCH,
            "aee_commit": aee_head,
        }

    def ensure_aee_branch(self, base_ref: str = "HEAD") -> str:
        """Ensures `aee/autonomous-dev` exists without altering checked-out user branch."""
        check = self._run_git(["rev-parse", "--verify", f"refs/heads/{AEE_DEV_BRANCH}"])
        if check.returncode == 0:
            return check.stdout.strip()

        base_sha = self._run_git(["rev-parse", base_ref]).stdout.strip()
        if not base_sha:
            raise RuntimeError(f"Could not resolve base Git ref '{base_ref}'.")
        proc = self._run_git(["branch", AEE_DEV_BRANCH, base_sha])
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to create '{AEE_DEV_BRANCH}': {proc.stderr.strip()}")
        return base_sha

    def commit_verified_worktree(
        self,
        cand_worktree: Path,
        experiment_id: str,
        proposal: ImprovementProposal,
        validation: ValidationReport,
    ) -> Tuple[str, str, ApprovalDecisionRecord]:
        """Commits validated worktree changes onto `aee/autonomous-dev` and creates rollback ref."""
        baseline_sha = validation.baseline_commit
        rollback_tag = f"aee-rollback-{experiment_id}"
        rollback_ref = f"refs/aee/rollbacks/{experiment_id}"

        # 1. Preserve immutable rollback pointers to exact pre-experiment baseline
        self._run_git(["update-ref", rollback_ref, baseline_sha])
        self._run_git(["tag", "-f", rollback_tag, baseline_sha])

        # 2. Stage ONLY validated changed files inside isolated worktree
        if not validation.changed_files:
            raise RuntimeError("Refusing empty commit: no changed files recorded.")
        add_proc = self._run_git(["add", "--", *validation.changed_files], cwd=cand_worktree)
        if add_proc.returncode != 0:
            raise RuntimeError(f"Git add failed in worktree: {add_proc.stderr.strip()}")

        passed_n = validation.tests_candidate.passed if validation.tests_candidate else 0
        failed_n = validation.tests_candidate.failed if validation.tests_candidate else 0
        collected_n = validation.tests_candidate.collected if validation.tests_candidate else passed_n

        commit_msg = (
            f"aee({proposal.category}): {proposal.title}\n\n"
            f"Experiment-ID: {experiment_id}\n"
            f"Baseline-Commit: {baseline_sha}\n"
            f"Rollback-Ref: {rollback_tag}\n"
            f"Tests-Passed: {passed_n}/{collected_n} (failed={failed_n})\n"
            f"Model: {proposal.model_used or 'operator'}\n"
            f"Rationale: {proposal.explanation}\n"
        )
        c_proc = self._run_git(["commit", "-m", commit_msg], cwd=cand_worktree)
        if c_proc.returncode != 0:
            raise RuntimeError(f"Git commit failed in worktree: {(c_proc.stderr or c_proc.stdout).strip()}")

        new_sha = self._run_git(["rev-parse", "HEAD"], cwd=cand_worktree).stdout.strip()
        if not new_sha:
            raise RuntimeError("Could not resolve candidate commit SHA after commit.")

        # 3. Advance dedicated AEE branch atomically via compare-and-swap (main untouched)
        upd = self._run_git(["update-ref", f"refs/heads/{AEE_DEV_BRANCH}", new_sha, baseline_sha])
        if upd.returncode != 0:
            raise RuntimeError(
                f"Failed to advance '{AEE_DEV_BRANCH}' from {baseline_sha[:8]} to {new_sha[:8]}: {upd.stderr.strip()}"
            )

        self.store.record_commit(
            commit_sha=new_sha,
            experiment_id=experiment_id,
            branch_name=AEE_DEV_BRANCH,
            parent_sha=baseline_sha,
            rollback_ref=rollback_tag,
            message=commit_msg,
            tests_passed=passed_n,
            tests_failed=failed_n,
        )

        approval = ApprovalDecisionRecord(
            approval_id=f"APR_{uuid.uuid4().hex[:10]}",
            experiment_id=experiment_id,
            commit_sha=new_sha,
            source_branch=AEE_DEV_BRANCH,
            target_branch="main",
            status=ApprovalStatus.PENDING_HUMAN_REVIEW,
        )
        self.store.save_approval(approval)
        self.store.log_event(
            "GIT_COMMIT",
            f"Committed verified experiment {experiment_id} to {AEE_DEV_BRANCH} ({new_sha[:8]}); queued human approval.",
            experiment_id=experiment_id,
            payload={"commit_sha": new_sha, "rollback_ref": rollback_tag, "approval_id": approval.approval_id},
        )
        return new_sha, rollback_tag, approval

    def rollback_aee_branch(
        self,
        experiment_id: Optional[str] = None,
        rollback_ref: Optional[str] = None,
        reason: str = "Operator rollback requested",
        operator: str = "operator",
    ) -> RollbackRecord:
        """Restores exact previous candidate state on `aee/autonomous-dev` via non-destructive revert commit."""
        info = self.current_repo_info()
        from_sha = info["aee_commit"]

        target_sha = ""
        resolved_ref = rollback_ref or ""
        exp_id = experiment_id or "manual"

        if experiment_id:
            exp = self.store.get_experiment(experiment_id)
            if exp:
                target_sha = exp.baseline_commit
                resolved_ref = exp.rollback_ref or f"aee-rollback-{experiment_id}"
        if not target_sha and resolved_ref:
            p = self._run_git(["rev-parse", "--verify", resolved_ref])
            if p.returncode == 0:
                target_sha = p.stdout.strip()
        if not target_sha:
            raise ValueError("Unable to resolve rollback target commit from experiment_id or rollback_ref.")

        if from_sha == target_sha:
            rec = RollbackRecord(
                rollback_id=f"RBK_{uuid.uuid4().hex[:10]}",
                experiment_id=exp_id,
                from_commit=from_sha,
                to_commit=target_sha,
                rollback_ref=resolved_ref or target_sha[:8],
                restored_commit_sha=from_sha,
                reason=f"{reason} (already at target state)",
                operator=operator,
            )
            return self.store.record_rollback(rec)

        wt_dir = Path(tempfile.mkdtemp(prefix="apex_aee_rbk_"))
        rbk_branch = f"aee/rbk/{uuid.uuid4().hex[:8]}"
        try:
            add = self._run_git(["worktree", "add", "-b", rbk_branch, str(wt_dir), from_sha])
            if add.returncode != 0:
                raise RuntimeError(f"Rollback worktree creation failed: {add.stderr.strip()}")

            # Replace index & working tree inside temp worktree with exact target snapshot without rewriting history
            self._run_git(["read-tree", "-u", "--reset", target_sha], cwd=wt_dir)
            diff_cached = self._run_git(["diff", "--cached", "--quiet"], cwd=wt_dir)
            if diff_cached.returncode == 0:
                restored_sha = from_sha
            else:
                msg = (
                    f"aee(rollback): Restore {AEE_DEV_BRANCH} to {target_sha[:8]}\n\n"
                    f"Experiment-ID: {exp_id}\n"
                    f"From-Commit: {from_sha}\n"
                    f"Restored-Target: {target_sha}\n"
                    f"Rollback-Ref: {resolved_ref}\n"
                    f"Reason: {reason}\n"
                )
                cm = self._run_git(["commit", "-m", msg], cwd=wt_dir)
                if cm.returncode != 0:
                    raise RuntimeError(f"Rollback commit failed: {(cm.stderr or cm.stdout).strip()}")
                restored_sha = self._run_git(["rev-parse", "HEAD"], cwd=wt_dir).stdout.strip()
                upd = self._run_git(["update-ref", f"refs/heads/{AEE_DEV_BRANCH}", restored_sha, from_sha])
                if upd.returncode != 0:
                    raise RuntimeError(f"Failed advancing rollback commit on {AEE_DEV_BRANCH}: {upd.stderr.strip()}")
        finally:
            try:
                self._run_git(["worktree", "remove", "--force", str(wt_dir)])
            except Exception as exc:
                logger.debug("Rollback worktree remove skipped for %s: %s", wt_dir, exc)
            shutil.rmtree(wt_dir, ignore_errors=True)
            self._run_git(["worktree", "prune"])
            self._run_git(["branch", "-D", rbk_branch])

        rec = RollbackRecord(
            rollback_id=f"RBK_{uuid.uuid4().hex[:10]}",
            experiment_id=exp_id,
            from_commit=from_sha,
            to_commit=target_sha,
            rollback_ref=resolved_ref or target_sha[:8],
            restored_commit_sha=restored_sha,
            reason=reason,
            operator=operator,
        )
        self.store.record_rollback(rec)
        self.store.log_event(
            "ROLLBACK",
            f"Rolled back {AEE_DEV_BRANCH} from {from_sha[:8]} to snapshot {target_sha[:8]} (commit {restored_sha[:8]}).",
            level="WARNING",
            experiment_id=exp_id,
            payload=rec.model_dump(mode="json"),
        )
        return rec

    def decide_approval(
        self,
        approval_id: str,
        decision: str,
        reviewer: str = "human-operator",
        notes: str = "",
        merge_to_main: bool = False,
    ) -> ApprovalDecisionRecord:
        """Records explicit human approval/rejection; optional merge to main only when working tree is clean."""
        rec = self.store.get_approval(approval_id)
        if not rec:
            raise KeyError(f"Approval record '{approval_id}' not found.")

        dec_up = decision.strip().upper()
        if dec_up not in ("APPROVE", "APPROVED", "REJECT", "REJECTED"):
            raise ValueError("Decision must be APPROVE or REJECT.")

        rec.reviewer = reviewer
        rec.notes = notes
        rec.decided_at = datetime.now(timezone.utc)

        if dec_up.startswith("REJECT"):
            rec.status = ApprovalStatus.REJECTED
            self.store.save_approval(rec)
            self.store.log_event("APPROVAL", f"Human rejected {rec.commit_sha[:8]} ({approval_id}).", experiment_id=rec.experiment_id)
            return rec

        rec.status = ApprovalStatus.APPROVED
        if merge_to_main:
            st = self._run_git(["status", "--porcelain"]).stdout.strip()
            cur_br = self._run_git(["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
            if st:
                raise RuntimeError("Cannot merge to main while repository working tree has uncommitted changes.")
            if cur_br != "main":
                raise RuntimeError(f"Must be checked out on 'main' before merging (currently on '{cur_br}').")
            mg = self._run_git(["merge", "--no-ff", rec.commit_sha, "-m", f"Merge human-approved AEE commit {rec.commit_sha[:8]} ({rec.experiment_id})"])
            if mg.returncode != 0:
                self._run_git(["merge", "--abort"])
                raise RuntimeError(f"Human-approved merge failed: {(mg.stderr or mg.stdout).strip()}")
            rec.merged_commit_sha = self._run_git(["rev-parse", "HEAD"]).stdout.strip()
            rec.status = ApprovalStatus.MERGED_TO_MAIN

        self.store.save_approval(rec)
        self.store.log_event(
            "APPROVAL",
            f"Human decision {rec.status.value} for {rec.commit_sha[:8]} (merged={bool(rec.merged_commit_sha)}).",
            experiment_id=rec.experiment_id,
        )
        return rec
