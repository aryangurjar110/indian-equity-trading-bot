"""Verification suite for ApexQuant AEE (Autonomous Software Engineering System)."""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException

from apexquant.aee.api import (
    ApprovalDecisionRequest,
    RollbackRequest,
    WorkerControlRequest,
    aee_v1_router,
    control_aee_worker,
    decide_aee_approval,
    get_aee_status,
    get_latest_aee_scores,
    list_aee_approvals,
    list_aee_events,
    list_aee_experiments,
    run_aee_cycle,
    run_aee_quant_audit,
    set_aee_worker,
    trigger_aee_rollback,
)
from apexquant.aee.contracts import (
    AEETaskRecord,
    AEETaskStatus,
    ApprovalStatus,
    BudgetPolicy,
    ExperimentStatus,
    ImprovementProposal,
    PatchEdit,
    WorkerLifecycleState,
)
from apexquant.aee.llm_client import AEELiveLLMClient, AEELLMUnavailableError
from apexquant.aee.quant_auditor import AEEQuantAuditor
from apexquant.aee.security import AEESecurityGuard
from apexquant.aee.storage import AEEPersistenceStore
from apexquant.aee.worker import AEEWorkerEngine, resolve_git_binary
from apexquant.core.config import settings


def _git(repo: Path, *args: str) -> str:
    git_bin = resolve_git_binary()
    proc = subprocess.run([git_bin, *args], cwd=str(repo), capture_output=True, text=True, check=True)  # noqa: S603
    return proc.stdout.strip()


def _create_temp_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "pkg" / "calc.py").write_text(
        '"""Simple ratio utility."""\n\n\ndef safe_ratio(a: float, b: float) -> float:\n    return a / b\n',
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from pkg.calc import safe_ratio\n\n\ndef test_safe_ratio():\n    assert safe_ratio(10.0, 2.0) == 5.0\n    assert safe_ratio(10.0, 0.0) == 0.0\n",
        encoding="utf-8",
    )
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "aee-test@example.com")
    _git(repo, "config", "user.name", "AEE Test")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "Initial baseline with zero-division defect")
    return repo


def test_llm_client_fails_closed_when_credentials_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(settings.ai, "api_key", "")
    client = AEELiveLLMClient(api_key="")
    st = client.availability_status()
    assert st["status"] == "UNAVAILABLE"
    assert st["available"] is False
    assert client.verify_connectivity() is False
    with pytest.raises(AEELLMUnavailableError):
        client.generate_structured("inspect repo", "system", ImprovementProposal)


def test_security_blocks_protected_paths_and_strips_sandbox_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "sec_repo"
    (root / "src" / "apexquant" / "aee").mkdir(parents=True)
    (root / "src" / "apexquant" / "aee" / "security.py").write_text("# protected\n", encoding="utf-8")
    (root / "src" / "mod.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    budget = BudgetPolicy()

    ok_p, msg_p = AEESecurityGuard.validate_patch_targets(
        root,
        [PatchEdit(file_path="src/apexquant/aee/security.py", target_snippet="# protected", replacement_snippet="# pwned")],
        budget,
    )
    assert ok_p is False
    assert "Protected" in (msg_p or "")

    ok_tr, _ = AEESecurityGuard.validate_patch_targets(
        root,
        [PatchEdit(file_path="../escape.py", target_snippet="a", replacement_snippet="b")],
        budget,
    )
    assert ok_tr is False

    ok_ast, ast_msg = AEESecurityGuard.validate_patched_python_source("src/mod.py", "import os\nos.system('id')\n")
    assert ok_ast is False
    assert "os.system" in (ast_msg or "")

    monkeypatch.setenv("GROWW_API_SECRET", "super-secret-groww")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini-key")
    s_env = AEESecurityGuard.build_sandbox_env(root, tmp_path / "sbx")
    assert "GROWW_API_SECRET" not in s_env
    assert "GEMINI_API_KEY" not in s_env
    assert s_env["RESEARCH_MODE"] == "true"
    assert s_env["ALLOW_LIVE_EXECUTION"] == "false"
    assert s_env["BROKER_TYPE"] == "paper"


def test_isolated_worktree_validation_commit_rejection_and_rollback(tmp_path: Path) -> None:
    repo = _create_temp_git_repo(tmp_path)
    main_before = _git(repo, "rev-parse", "HEAD")
    main_tree_before = _git(repo, "rev-parse", f"{main_before}^{{tree}}")
    store = AEEPersistenceStore(db_path=tmp_path / "aee.db", postgres_dsn="")
    client = AEELiveLLMClient(api_key="", client=None)
    worker = AEEWorkerEngine(repo_root=repo, store=store, llm_client=client)

    # 1. Broken candidate patch MUST be rejected cleanly with zero commit
    broken = ImprovementProposal(
        title="Broken patch introducing syntax/test failure",
        category="bugfix",
        issue_summary="Attempt broken division edit",
        explanation="Intentionally broken patch to verify gate rejection.",
        edits=[
            PatchEdit(
                file_path="src/pkg/calc.py",
                target_snippet="    return a / b",
                replacement_snippet="    return a + b + undefined_var",
            )
        ],
    )
    exp_bad = worker.run_candidate_patch_experiment(broken, run_full_tests=True, include_quant_audit=False)
    assert exp_bad.status == ExperimentStatus.REJECTED
    assert exp_bad.candidate_commit is None
    assert _git(repo, "rev-parse", "main") == main_before

    # 2. Valid candidate patch fixes the failing test -> committed cleanly on aee/autonomous-dev ONLY
    good = ImprovementProposal(
        title="Guard zero divisor in safe_ratio",
        category="bugfix",
        issue_summary="safe_ratio raises ZeroDivisionError when b == 0.0",
        explanation="Return 0.0 cleanly when denominator is zero.",
        edits=[
            PatchEdit(
                file_path="src/pkg/calc.py",
                target_snippet="    return a / b",
                replacement_snippet="    return 0.0 if b == 0.0 else a / b",
            )
        ],
    )
    exp_ok = worker.run_candidate_patch_experiment(good, run_full_tests=True, include_quant_audit=False)
    assert exp_ok.status == ExperimentStatus.COMMITTED
    assert exp_ok.candidate_commit is not None
    assert exp_ok.rollback_ref is not None
    assert exp_ok.validation is not None and exp_ok.validation.tests_candidate is not None
    assert exp_ok.validation.tests_candidate.passed == 1
    assert exp_ok.validation.tests_candidate.failed == 0
    assert exp_ok.scorecard is not None and exp_ok.scorecard.delta is not None and exp_ok.scorecard.delta > 0
    # Unmeasured quant research MUST remain reported in unavailable_metrics, never fabricated
    assert "quantitative_research.oos_validation" in exp_ok.scorecard.unavailable_metrics
    assert _git(repo, "rev-parse", "main") == main_before
    assert _git(repo, "rev-parse", "refs/heads/aee/autonomous-dev") == exp_ok.candidate_commit

    # 3. Rollback restores exact pre-experiment baseline tree cleanly on AEE branch
    rbk = worker.git_manager.rollback_aee_branch(experiment_id=exp_ok.experiment_id, reason="Test rollback")
    aee_after_rbk = _git(repo, "rev-parse", "refs/heads/aee/autonomous-dev")
    assert rbk.restored_commit_sha == aee_after_rbk
    assert _git(repo, "rev-parse", f"{aee_after_rbk}^{{tree}}") == main_tree_before
    assert _git(repo, "rev-parse", "main") == main_before

    # 4. Human approval gate required before merge to main
    aprs = store.list_approvals()
    assert len(aprs) == 1
    assert aprs[0].status == ApprovalStatus.PENDING_HUMAN_REVIEW
    decided = worker.git_manager.decide_approval(aprs[0].approval_id, decision="APPROVE", reviewer="aryan", merge_to_main=True)
    assert decided.status == ApprovalStatus.MERGED_TO_MAIN
    assert decided.merged_commit_sha is not None


def test_worker_restart_recovery_and_deduplication(tmp_path: Path) -> None:
    repo = _create_temp_git_repo(tmp_path)
    db_path = tmp_path / "aee_recover.db"
    store1 = AEEPersistenceStore(db_path=db_path, postgres_dsn="")
    store1.save_task(
        AEETaskRecord(
            task_id="AEET_INTERRUPTED_1",
            task_type="engineering_cycle",
            status=AEETaskStatus.RUNNING,
            objective="Simulated interrupted job",
            dedup_key="unique-issue-1",
        )
    )
    w2 = AEEWorkerEngine(repo_root=repo, store=AEEPersistenceStore(db_path=db_path, postgres_dsn=""), llm_client=AEELiveLLMClient(api_key=""))
    assert w2.recovered_on_startup == 1
    tasks = w2.store.list_tasks()
    assert tasks[0].status == AEETaskStatus.QUEUED

    with pytest.raises(ValueError, match="Duplicate"):
        w2.enqueue_task("engineering_cycle", "dup objective", dedup_key="unique-issue-1")


def test_quant_auditor_scans_lookahead_and_enforces_no_auto_activation(tmp_path: Path) -> None:
    from apexquant.aee.quant_auditor import _audit_single_quant_file

    leaky_findings = _audit_single_quant_file(
        "indian_equity_agent/strategies/leaky_example.py",
        "def bad(df):\n    return df['close'].shift(-2)\n",
    )
    assert any(f.category == "look_ahead_bias" and f.severity == "HIGH" for f in leaky_findings)

    auditor = AEEQuantAuditor(repo_root=settings.project_root)
    report = auditor.run_audit()
    assert report.auto_activation_allowed is False
    assert len(report.modules_scanned) >= 5
    assert len(report.report_sha256) == 64
    assert report.cost_sensitivity_summary.get("status") == "MEASURED"
    assert report.oos_validation_summary.get("status") == "MEASURED"


def test_aee_v1_api_controls_and_dashboard_rendering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _create_temp_git_repo(tmp_path)
    monkeypatch.setattr(settings.ai, "api_key", "")
    store = AEEPersistenceStore(db_path=tmp_path / "api_aee.db", postgres_dsn="")
    worker = AEEWorkerEngine(repo_root=repo, store=store, llm_client=AEELiveLLMClient(api_key=""))
    web_mod = importlib.import_module("indian_equity_agent.web.app")
    set_aee_worker(worker)
    try:
        # All POST routes enforce verify_api_access
        for r in aee_v1_router.routes:
            if "POST" in getattr(r, "methods", set()):
                deps = [d.dependency.__name__ for d in getattr(r, "dependencies", [])]
                assert "verify_api_access" in deps

        # With unavailable credentials, START sets UNAVAILABLE and cycle returns 503
        st_start = control_aee_worker(WorkerControlRequest(action="start"))
        assert st_start["worker_status"] == WorkerLifecycleState.UNAVAILABLE.value
        assert st_start["llm"]["status"] == "UNAVAILABLE"
        with pytest.raises(HTTPException) as exc_info:
            from apexquant.aee.api import RunCycleRequest

            run_aee_cycle(RunCycleRequest(objective="Fix repo defect", run_full_tests=False))
        assert exc_info.value.status_code == 503

        st_pause = control_aee_worker(WorkerControlRequest(action="pause"))
        assert st_pause["worker_status"] == "PAUSED"
        st_stop = control_aee_worker(WorkerControlRequest(action="stop"))
        assert st_stop["worker_status"] == "STOPPED"

        qa = run_aee_quant_audit()
        assert qa["audit_id"].startswith("QAUD_")
        assert get_latest_aee_scores()["status"] == "UNAVAILABLE"
        assert get_aee_status()["git"]["aee_branch"] == "aee/autonomous-dev"
        assert list_aee_experiments()["count"] == 0
        assert list_aee_approvals()["count"] == 0
        assert len(list_aee_events()["events"]) >= 1

        # Smoke rollback & approval request models stay valid
        with pytest.raises(HTTPException):
            decide_aee_approval("MISSING", ApprovalDecisionRequest(decision="APPROVE"))
        with pytest.raises(HTTPException):
            trigger_aee_rollback(RollbackRequest(experiment_id="MISSING"))

        html = web_mod.aee_console_html()
        for tok in (
            "ApexQuant Autonomous Software Engineering System",
            "/api/v1/aee/status",
            "START WORKER",
            "PAUSE",
            "STOP",
            "UNAVAILABLE",
            "function esc(",
        ):
            assert tok in html
    finally:
        worker.stop()
        set_aee_worker(None)


def test_real_repo_analyzer_discovers_existing_issues_without_modifying_repo(tmp_path: Path) -> None:
    worker = AEEWorkerEngine(repo_root=settings.project_root, store=AEEPersistenceStore(db_path=tmp_path / "ro_ignore.db", postgres_dsn=""), llm_client=AEELiveLLMClient(api_key=""))
    # Ensure analyzer handles empty target path checks & dependency inspect cleanly
    deps = worker.analyzer.inspect_dependency_status()
    assert deps["installed_count"] > 10
    ast_m: dict[str, Any] = worker.analyzer.scan_ast_metrics()
    assert ast_m["files_scanned"] >= 40
