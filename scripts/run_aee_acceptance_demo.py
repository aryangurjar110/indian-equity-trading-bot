"""Real 12-Step Mandatory Acceptance Test Demonstration for ApexQuant AEE."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apexquant.aee.api import (
    get_aee_status,
    get_latest_aee_scores,
    list_aee_approvals,
    list_aee_events,
    list_aee_experiments,
    list_aee_rollbacks,
    set_aee_worker,
)
from apexquant.aee.contracts import (
    AEETaskRecord,
    AEETaskStatus,
    BudgetPolicy,
    ExperimentStatus,
    ImprovementProposal,
    PatchEdit,
)
from apexquant.aee.llm_client import AEELiveLLMClient
from apexquant.aee.storage import AEEPersistenceStore
from apexquant.aee.worker import AEEWorkerEngine, resolve_git_binary

web_app = importlib.import_module("indian_equity_agent.web.app")


def _git(*args: str) -> str:
    git_bin = resolve_git_binary()
    proc = subprocess.run([git_bin, *args], cwd=str(ROOT), capture_output=True, text=True, check=True)  # noqa: S603
    return proc.stdout.strip()


def main() -> int:
    report: dict = {"steps": {}}
    store = AEEPersistenceStore(db_path=ROOT / "data" / "aee_history.db", postgres_dsn="")
    llm = AEELiveLLMClient()
    budget = BudgetPolicy(command_timeout_seconds=300.0, max_consecutive_failures=5)

    # 1. Start agent & verify real LLM connectivity (fail closed if unavailable)
    online = llm.verify_connectivity()
    worker = AEEWorkerEngine(repo_root=ROOT, store=store, llm_client=llm, budget=budget)
    st_boot = worker.start()
    assert online and st_boot["llm"]["available"], f"Real LLM unavailable: {st_boot['llm']}"
    report["steps"]["1_agent_started"] = {"worker_status": st_boot["worker_status"], "llm_status": st_boot["llm"]["status"], "model": st_boot["llm"]["model"]}

    # 2 & 3. Inspect real repo & detect genuine issues
    main_before = _git("rev-parse", "main")
    insp = worker.analyzer.inspect_repository(ROOT)
    mod_issues = insp.get("modifiable_issues", [])
    assert len(mod_issues) > 0, "No modifiable issues found by real repository inspection."
    report["steps"]["2_3_repo_inspected_and_issue_found"] = {
        "files_scanned": insp["ast_metrics"]["files_scanned"],
        "mypy_count": insp["mypy_count"],
        "ruff_count": insp["ruff_count"],
        "bandit_count": insp["bandit_count"],
        "top_issue": mod_issues[0].model_dump(),
    }

    # 8. Reject a failed/broken candidate patch cleanly without committing
    broken_prop = ImprovementProposal(
        title="Reject broken app.py syntax/regression test",
        category="bugfix",
        issue_summary="Deliberate broken candidate patch validation check",
        explanation="Proves AEE rejects patches that break AST/ruff/pytest checks.",
        edits=[
            PatchEdit(
                file_path="indian_equity_agent/web/app.py",
                target_snippet="def _current_trading_mode() -> str:",
                replacement_snippet="def _current_trading_mode() -> str:\n    undefined_symbol_error()",
            )
        ],
        targeted_tests=["tests/test_aee_phase11.py"],
    )
    exp_bad = worker.run_candidate_patch_experiment(broken_prop, run_full_tests=False, include_quant_audit=False)
    assert exp_bad.status == ExperimentStatus.REJECTED and exp_bad.candidate_commit is None
    report["steps"]["8_failed_change_rejected"] = {
        "experiment_id": exp_bad.experiment_id,
        "status": exp_bad.status.value,
        "rejection_reason": exp_bad.rejection_reason,
    }

    # Reset consecutive_failures after deliberate negative test before live LLM cycle 1 & 2
    worker.consecutive_failures = 0

    # 4, 5, 6, 7, 9. Real LLM patch #1 -> isolated worktree -> full tests -> scores -> commit on aee/autonomous-dev
    exp_1 = worker.run_single_cycle(
        objective="Fix the highest-priority genuine type or lint defect in non-protected Python files safely.",
        run_full_tests=True,
        include_quant_audit=True,
    )
    assert exp_1.status == ExperimentStatus.COMMITTED and exp_1.candidate_commit is not None
    commit_1 = exp_1.candidate_commit
    commit_1_tree = _git("rev-parse", f"{commit_1}^{{tree}}")
    assert _git("rev-parse", "main") == main_before, "main branch MUST stay untouched!"

    report["steps"]["4_to_9_real_cycle_1_committed"] = {
        "experiment_id": exp_1.experiment_id,
        "proposal_title": exp_1.proposal.title if exp_1.proposal else None,
        "changed_files": exp_1.validation.changed_files if exp_1.validation else [],
        "diff_lines": (exp_1.validation.diff_lines_added + exp_1.validation.diff_lines_removed) if exp_1.validation else 0,
        "tests_passed": exp_1.validation.tests_candidate.passed if (exp_1.validation and exp_1.validation.tests_candidate) else None,
        "tests_failed": exp_1.validation.tests_candidate.failed if (exp_1.validation and exp_1.validation.tests_candidate) else None,
        "baseline_score": exp_1.scorecard.baseline_score if exp_1.scorecard else None,
        "candidate_score": exp_1.scorecard.current_score if exp_1.scorecard else None,
        "score_delta": exp_1.scorecard.delta if exp_1.scorecard else None,
        "commit_sha": commit_1,
        "rollback_ref": exp_1.rollback_ref,
        "main_commit_unchanged": main_before,
    }

    # Cycle #2 -> second verified commit on aee/autonomous-dev, then Rollback to commit_1!
    exp_2 = worker.run_single_cycle(
        objective="Fix the next remaining genuine type or lint defect cleanly without breaking tests.",
        run_full_tests=False,
        include_quant_audit=False,
    )
    assert exp_2.status == ExperimentStatus.COMMITTED and exp_2.candidate_commit is not None
    commit_2 = exp_2.candidate_commit

    # 12. Rollback restores exact previous candidate state (commit_1 tree)
    rbk = worker.git_manager.rollback_aee_branch(
        experiment_id=exp_2.experiment_id,
        reason="Step 12 Acceptance Test: verify exact tree restoration to previous candidate state",
        operator="acceptance-demo",
    )
    head_after_rbk = _git("rev-parse", "refs/heads/aee/autonomous-dev")
    tree_after_rbk = _git("rev-parse", f"{head_after_rbk}^{{tree}}")
    assert tree_after_rbk == commit_1_tree, "Rollback did not restore commit_1 exact tree!"
    report["steps"]["12_rollback_restored_previous_candidate"] = {
        "rolled_back_from": commit_2,
        "target_candidate_commit": commit_1,
        "restored_commit": rbk.restored_commit_sha,
        "tree_sha_matches_commit_1": True,
        "rollback_id": rbk.rollback_id,
    }

    # 10. Worker resumes interrupted task cleanly across restart
    worker.stop()
    interrupted = AEETaskRecord(
        task_id="AEET_DEMO_RESTART_QUANT",
        task_type="quant_audit",
        status=AEETaskStatus.RUNNING,
        priority=10,
        objective="Quant audit interrupted before simulated worker restart",
    )
    store.save_task(interrupted)
    resumed_worker = AEEWorkerEngine(repo_root=ROOT, store=store, llm_client=llm, budget=budget)
    assert resumed_worker.recovered_on_startup >= 1
    claimed = store.claim_next_queued_task()
    assert claimed is not None and claimed.task_id == "AEET_DEMO_RESTART_QUANT"
    resumed_worker._execute_task_record(claimed)
    reloaded = [t for t in store.list_tasks(limit=20) if t.task_id == "AEET_DEMO_RESTART_QUANT"][0]
    assert reloaded.status == AEETaskStatus.COMPLETED
    report["steps"]["10_worker_resumed_after_restart"] = {
        "recovered_on_startup": resumed_worker.recovered_on_startup,
        "resumed_task_status": reloaded.status.value,
    }

    # 11. Dashboard & API read actual persisted state
    set_aee_worker(resumed_worker)
    try:
        dash_status = get_aee_status()
        dash_exps = list_aee_experiments(limit=10)
        dash_scores = get_latest_aee_scores()
        dash_aprs = list_aee_approvals(limit=10)
        dash_rbks = list_aee_rollbacks(limit=10)
        dash_evts = list_aee_events(limit=10)
        html = web_app.aee_console_html()
        assert "START WORKER" in html and len(dash_exps["experiments"]) >= 3
        report["steps"]["11_dashboard_real_persisted_state"] = {
            "worker_status": dash_status["worker_status"],
            "aee_branch": dash_status["git"]["aee_branch"],
            "aee_commit": dash_status["git"]["aee_commit"],
            "experiments_count": dash_exps["count"],
            "latest_score": dash_scores["scorecard"]["current_score"],
            "approvals_count": dash_aprs["count"],
            "rollbacks_count": dash_rbks["count"],
            "events_count": len(dash_evts["events"]),
            "html_bytes": len(html),
        }
    finally:
        resumed_worker.stop()
        set_aee_worker(None)

    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
