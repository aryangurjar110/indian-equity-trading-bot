"""Isolated Git Worktree Runner & Sandboxed Validation Pipeline for ApexQuant AEE."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .analyzer import AEERepoAnalyzer, run_bandit_json, run_mypy_check, run_ruff_json
from .contracts import (
    BenchmarkMeasurement,
    BudgetPolicy,
    CommandCheckResult,
    ImprovementProposal,
    PatchEdit,
    TestSuiteResult,
    ValidationReport,
)
from .security import AEESecurityGuard

logger = logging.getLogger("apexquant.aee.worktree")


class AEEWorktreeRunner:
    """Runs baseline vs candidate experiments strictly inside isolated Git worktrees."""

    def __init__(self, repo_root: Path, git_bin: str) -> None:
        self.repo_root = repo_root.resolve()
        self.git_bin = git_bin

    def _run_git(self, args: List[str], cwd: Optional[Path] = None, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [self.git_bin, *args],
            cwd=str((cwd or self.repo_root).resolve()),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def create_isolated_worktree(self, target_dir: Path, ref: str, new_branch: Optional[str] = None) -> Tuple[bool, str]:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        args = ["worktree", "add"]
        if new_branch:
            args.extend(["-b", new_branch, str(target_dir), ref])
        else:
            args.extend(["--detach", str(target_dir), ref])
        proc = self._run_git(args)
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout).strip()
        return True, str(target_dir)

    def cleanup_worktree(self, target_dir: Optional[Path], branch_name: Optional[str] = None) -> None:
        if target_dir is not None:
            try:
                self._run_git(["worktree", "remove", "--force", str(target_dir)])
            except Exception as exc:
                logger.debug("Ignoring worktree remove error for %s: %s", target_dir, exc)
            shutil.rmtree(target_dir, ignore_errors=True)
        try:
            self._run_git(["worktree", "prune"])
        except Exception as exc:
            logger.debug("Ignoring worktree prune error: %s", exc)
        if branch_name:
            try:
                self._run_git(["branch", "-D", branch_name])
            except Exception as exc:
                logger.debug("Ignoring candidate branch cleanup error for %s: %s", branch_name, exc)

    def apply_proposal_edits(
        self,
        worktree_dir: Path,
        edits: List[PatchEdit],
        budget: BudgetPolicy,
    ) -> Tuple[bool, Optional[str], List[Dict[str, str]], str, int, int]:
        """Applies verified edits in worktree and returns diff + integrity hashes."""
        ok_targets, err_targets = AEESecurityGuard.validate_patch_targets(worktree_dir, edits, budget)
        if not ok_targets:
            return False, err_targets, [], "", 0, 0

        snapshots: List[Dict[str, str]] = []
        touched_files: set[str] = set()

        for edit in edits:
            rel = AEESecurityGuard.normalize_rel_path(edit.file_path)
            target_file = (worktree_dir / rel).resolve()
            before_text = target_file.read_text(encoding="utf-8")
            if edit.target_snippet not in before_text:
                return False, f"Target snippet not found verbatim in '{rel}'.", [], "", 0, 0
            count = before_text.count(edit.target_snippet)
            if count > 1:
                return False, f"Ambiguous target snippet ({count} matches) in '{rel}'.", [], "", 0, 0

            after_text = before_text.replace(edit.target_snippet, edit.replacement_snippet, 1)
            if after_text == before_text:
                return False, f"Patch produced zero content change in '{rel}'.", [], "", 0, 0

            ok_ast, err_ast = AEESecurityGuard.validate_patched_python_source(
                rel, after_text, previous_source=before_text
            )
            if not ok_ast:
                return False, err_ast, [], "", 0, 0

            target_file.write_text(after_text, encoding="utf-8")
            touched_files.add(rel)
            snapshots.append(
                {
                    "file_path": rel,
                    "before_sha256": hashlib.sha256(before_text.encode("utf-8")).hexdigest(),
                    "after_sha256": hashlib.sha256(after_text.encode("utf-8")).hexdigest(),
                }
            )

        diff_proc = self._run_git(["diff"], cwd=worktree_dir)
        diff_text = diff_proc.stdout or ""
        if not diff_text.strip():
            return False, "Git diff is empty after applying edits.", [], "", 0, 0

        added = sum(1 for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in diff_text.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        if (added + removed) > budget.max_diff_lines:
            return (
                False,
                f"Diff size ({added + removed} lines) exceeds limit ({budget.max_diff_lines}).",
                snapshots,
                diff_text,
                added,
                removed,
            )
        return True, None, snapshots, diff_text, added, removed

    def run_pytest_stage(
        self,
        worktree_dir: Path,
        env: Dict[str, str],
        sandbox_tmp: Path,
        stage: str,
        target_tests: Optional[List[str]] = None,
        timeout_s: float = 150.0,
    ) -> TestSuiteResult:
        """Executes pytest inside sanitized worktree environment and parses real pass/fail counts."""
        base_temp = sandbox_tmp / f"pytest_{stage}"
        base_temp.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            f"--basetemp={base_temp}",
            "-q",
            "--tb=short",
            "-o",
            "cache_dir=" + str(base_temp / ".cache"),
        ]
        default_dirs = [d for d in ("tests", "indian_equity_agent/tests") if (worktree_dir / d).exists()]
        if not default_dirs:
            default_dirs = ["."]
        if target_tests:
            existing = [t for t in target_tests if (worktree_dir / t).exists()]
            cmd.extend(existing if existing else default_dirs)
        else:
            cmd.extend(default_dirs)
        # Filter Windows asyncio socketpair tests only when running the full repo suite
        if not target_tests and (worktree_dir / "indian_equity_agent/tests/test_trader_service.py").exists():
            cmd.extend(["-k", "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints"])

        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=str(worktree_dir), env=env, capture_output=True, text=True, timeout=timeout_s)  # noqa: S603
            elapsed = round(time.monotonic() - t0, 3)
            output = (proc.stdout or "") + "\n" + (proc.stderr or "")
            parsed = _parse_pytest_counts(output)
            return TestSuiteResult(
                stage="baseline" if stage == "baseline" else "candidate",
                collected=parsed["collected"],
                passed=parsed["passed"],
                failed=parsed["failed"],
                skipped=parsed["skipped"],
                errors=parsed["errors"],
                deselected=parsed["deselected"],
                elapsed_s=elapsed,
                failing_tests=parsed["failing_tests"],
                stdout_tail=output[-2500:],
                status="MEASURED" if parsed["passed"] + parsed["failed"] + parsed["errors"] > 0 else "FAILED",
            )
        except Exception as exc:
            return TestSuiteResult(
                stage="baseline" if stage == "baseline" else "candidate",
                elapsed_s=round(time.monotonic() - t0, 3),
                stdout_tail=str(exc),
                status="FAILED",
                errors=1,
            )

    def run_benchmark_stage(
        self,
        worktree_dir: Path,
        env: Dict[str, str],
        stage: str,
        timeout_s: float = 45.0,
    ) -> BenchmarkMeasurement:
        """Measures real import, feature, vectorized backtest speed, memory, and CPU inside worktree."""
        if (worktree_dir / "indian_equity_agent/execution/cost_calculator.py").exists():
            bench_code = (
                "import json, time, tracemalloc, numpy as np, pandas as pd\n"
                "tracemalloc.start()\n"
                "t_wall0 = time.perf_counter()\n"
                "t_cpu0 = time.process_time()\n"
                "from indian_equity_agent.web.app import app\n"
                "from indian_equity_agent.execution.cost_calculator import IndianCostCalculator\n"
                "from apexquant.backtesting.vectorized import VectorizedPortfolioEngine\n"
                "rng = np.random.default_rng(42)\n"
                "rets = rng.normal(0.0005, 0.015, size=(250, 5))\n"
                "prices = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), columns=[f'S{i}' for i in range(5)])\n"
                "weights = pd.DataFrame(0.15, index=prices.index, columns=prices.columns)\n"
                "VectorizedPortfolioEngine(initial_capital=500000.0).simulate_weights(prices, weights)\n"
                "calc = IndianCostCalculator()\n"
                "for _ in range(100):\n"
                "    calc.calculate_roundtrip_costs(10, 1000.0, 1015.0)\n"
                "t_cpu = time.process_time() - t_cpu0\n"
                "t_wall = time.perf_counter() - t_wall0\n"
                "_, peak = tracemalloc.get_traced_memory()\n"
                "tracemalloc.stop()\n"
                "print(json.dumps({'elapsed_s': round(t_wall, 4), 'cpu_seconds': round(t_cpu, 4), 'cpu_utilization_pct': round(min(100.0, (t_cpu / max(1e-6, t_wall)) * 100.0), 2), 'peak_memory_mb': round(peak / (1024.0 * 1024.0), 3), 'routes_loaded': len(app.routes)}))\n"
            )
        else:
            bench_code = (
                "import json, time, tracemalloc\n"
                "tracemalloc.start()\n"
                "t_wall0 = time.perf_counter()\n"
                "t_cpu0 = time.process_time()\n"
                "tot = sum(i * i for i in range(5000))\n"
                "t_cpu = time.process_time() - t_cpu0\n"
                "t_wall = time.perf_counter() - t_wall0\n"
                "_, peak = tracemalloc.get_traced_memory()\n"
                "tracemalloc.stop()\n"
                "print(json.dumps({'elapsed_s': round(t_wall, 4), 'cpu_seconds': round(t_cpu, 4), 'cpu_utilization_pct': round(min(100.0, (t_cpu / max(1e-6, t_wall)) * 100.0), 2), 'peak_memory_mb': round(peak / (1024.0 * 1024.0), 3), 'routes_loaded': 1, 'checksum': tot}))\n"
            )
        try:
            proc = subprocess.run(  # noqa: S603
                [sys.executable, "-c", bench_code],
                cwd=str(worktree_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                return BenchmarkMeasurement(
                    stage="baseline" if stage == "baseline" else "candidate",
                    status="FAILED",
                    details={"error": (proc.stderr or proc.stdout)[-800:]},
                )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip().startswith("{")]
            payload = json.loads(lines[-1])
            el = float(payload["elapsed_s"])
            return BenchmarkMeasurement(
                stage="baseline" if stage == "baseline" else "candidate",
                elapsed_s=el,
                peak_memory_mb=float(payload["peak_memory_mb"]),
                cpu_seconds=float(payload["cpu_seconds"]),
                cpu_utilization_pct=float(payload["cpu_utilization_pct"]),
                throughput_ops_sec=round(100.0 / max(1e-4, el), 2),
                details=payload,
                status="MEASURED",
            )
        except Exception as exc:
            return BenchmarkMeasurement(
                stage="baseline" if stage == "baseline" else "candidate",
                status="FAILED",
                details={"error": str(exc)},
            )

    def run_static_gates(self, worktree_dir: Path, env: Dict[str, str], target_files: List[str]) -> Dict[str, Any]:
        ruff_cnt, _, ruff_out = run_ruff_json(worktree_dir, env)
        mypy_cnt, _, mypy_out = run_mypy_check(worktree_dir, env, check_untyped=True)
        bandit_cnt, _, bandit_out = run_bandit_json(worktree_dir, env)
        ast_m = AEERepoAnalyzer(worktree_dir, self.git_bin).scan_ast_metrics(worktree_dir)

        # Also run targeted mypy directly on modified files to ensure strict cleanliness
        targeted_mypy_errs = 0
        targeted_out = ""
        py_mods = [f for f in target_files if f.endswith(".py") and (worktree_dir / f).exists()]
        if py_mods:
            try:
                p = subprocess.run(  # noqa: S603
                    [sys.executable, "-m", "mypy", "--check-untyped-defs", *py_mods],
                    cwd=str(worktree_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=45.0,
                )
                targeted_out = (p.stdout or "") + "\n" + (p.stderr or "")
                targeted_mypy_errs = sum(1 for ln in targeted_out.splitlines() if ": error:" in ln)
            except Exception as exc:
                targeted_out = str(exc)

        return {
            "ruff_count": ruff_cnt,
            "ruff_out": ruff_out,
            "mypy_count": mypy_cnt,
            "mypy_out": mypy_out,
            "targeted_mypy_errors": targeted_mypy_errs,
            "targeted_mypy_out": targeted_out[-800:],
            "bandit_count": bandit_cnt,
            "bandit_out": bandit_out,
            "ast_metrics": ast_m,
        }

    def execute_validation_experiment(
        self,
        experiment_id: str,
        baseline_commit: str,
        proposal: ImprovementProposal,
        budget: BudgetPolicy,
        run_full_tests: bool = True,
        on_verified_commit_cb: Optional[Any] = None,
    ) -> Tuple[ValidationReport, List[Dict[str, str]], Optional[Dict[str, Any]]]:
        """Creates isolated baseline & candidate worktrees, runs full validation gates, and rejects regressions."""
        wt_root = Path(tempfile.mkdtemp(prefix=f"apex_aee_{experiment_id}_"))
        base_wt = wt_root / "baseline"
        cand_wt = wt_root / "candidate"
        sandbox_tmp = wt_root / "sandbox_tmp"
        cand_branch = f"aee/exp/{experiment_id}"

        checks: List[CommandCheckResult] = []
        snapshots: List[Dict[str, str]] = []
        extra_meta: Dict[str, Any] = {}
        commit_result: Optional[Dict[str, Any]] = None

        try:
            ok_b, msg_b = self.create_isolated_worktree(base_wt, baseline_commit, new_branch=None)
            ok_c, msg_c = self.create_isolated_worktree(cand_wt, baseline_commit, new_branch=cand_branch)
            if not ok_b or not ok_c:
                rep = ValidationReport(
                    experiment_id=experiment_id,
                    worktree_path=str(cand_wt),
                    baseline_commit=baseline_commit,
                    candidate_branch=cand_branch,
                    validation_passed=False,
                    rejection_reason=f"Worktree creation failed: {msg_b} {msg_c}".strip(),
                )
                return rep, [], None

            base_env = AEESecurityGuard.build_sandbox_env(base_wt, sandbox_tmp / "base", git_bin=self.git_bin)
            cand_env = AEESecurityGuard.build_sandbox_env(cand_wt, sandbox_tmp / "cand", git_bin=self.git_bin)

            # Apply patch in candidate worktree BEFORE running gates
            ok_patch, patch_err, snapshots, diff_text, added, removed = self.apply_proposal_edits(
                cand_wt, proposal.edits, budget
            )
            changed_files = [s["file_path"] for s in snapshots]
            if not ok_patch:
                rep = ValidationReport(
                    experiment_id=experiment_id,
                    worktree_path=str(cand_wt),
                    baseline_commit=baseline_commit,
                    candidate_branch=cand_branch,
                    validation_passed=False,
                    rejection_reason=patch_err or "Patch application failed.",
                    changed_files=changed_files,
                    diff_text=diff_text,
                    diff_lines_added=added,
                    diff_lines_removed=removed,
                )
                return rep, snapshots, None

            # Baseline measurements
            base_static = self.run_static_gates(base_wt, base_env, changed_files)
            base_bench = self.run_benchmark_stage(base_wt, base_env, "baseline")
            base_tests = self.run_pytest_stage(
                base_wt,
                base_env,
                sandbox_tmp,
                "baseline",
                target_tests=None if run_full_tests else proposal.targeted_tests,
                timeout_s=budget.command_timeout_seconds,
            )

            # Candidate measurements
            cand_static = self.run_static_gates(cand_wt, cand_env, changed_files)
            cand_bench = self.run_benchmark_stage(cand_wt, cand_env, "candidate")
            cand_tests = self.run_pytest_stage(
                cand_wt,
                cand_env,
                sandbox_tmp,
                "candidate",
                target_tests=None if run_full_tests else proposal.targeted_tests,
                timeout_s=budget.command_timeout_seconds,
            )

            extra_meta["baseline_ast"] = base_static["ast_metrics"]
            extra_meta["candidate_ast"] = cand_static["ast_metrics"]

            checks.extend(
                [
                    CommandCheckResult(
                        stage="ruff",
                        command=["ruff", "check"],
                        exit_code=0 if (cand_static["ruff_count"] or 0) == 0 else 1,
                        passed=(cand_static["ruff_count"] is not None)
                        and (cand_static["ruff_count"] <= (base_static["ruff_count"] or 0)),
                        elapsed_s=0.0,
                        stdout_tail=str(cand_static["ruff_out"])[-500:],
                    ),
                    CommandCheckResult(
                        stage="mypy",
                        command=["mypy", "--check-untyped-defs"],
                        exit_code=0 if (cand_static["targeted_mypy_errors"] == 0) else 1,
                        passed=(
                            cand_static["mypy_count"] is not None
                            and cand_static["mypy_count"] <= (base_static["mypy_count"] or 0)
                            and cand_static["targeted_mypy_errors"] == 0
                        ),
                        elapsed_s=0.0,
                        stdout_tail=str(cand_static["targeted_mypy_out"])[-500:],
                    ),
                    CommandCheckResult(
                        stage="bandit",
                        command=["bandit", "-ll"],
                        exit_code=0 if (cand_static["bandit_count"] or 0) == 0 else 1,
                        passed=(cand_static["bandit_count"] is not None)
                        and (cand_static["bandit_count"] <= (base_static["bandit_count"] or 0)),
                        elapsed_s=0.0,
                        stdout_tail=str(cand_static["bandit_out"])[-500:],
                    ),
                    CommandCheckResult(
                        stage="pytest",
                        command=["pytest"],
                        exit_code=0 if (cand_tests.failed == 0 and cand_tests.errors == 0 and cand_tests.passed > 0) else 1,
                        passed=(cand_tests.failed == 0 and cand_tests.errors == 0 and cand_tests.passed >= base_tests.passed and cand_tests.passed > 0),
                        elapsed_s=cand_tests.elapsed_s,
                        stdout_tail=cand_tests.stdout_tail[-500:],
                    ),
                ]
            )

            rejection_reasons: List[str] = []
            if cand_static["ruff_count"] is None or cand_static["ruff_count"] > (base_static["ruff_count"] or 0):
                rejection_reasons.append(
                    f"Ruff regression: baseline={base_static['ruff_count']}, candidate={cand_static['ruff_count']}"
                )
            if cand_static["mypy_count"] is None or cand_static["mypy_count"] > (base_static["mypy_count"] or 0):
                rejection_reasons.append(
                    f"Mypy regression: baseline={base_static['mypy_count']}, candidate={cand_static['mypy_count']}"
                )
            if cand_static["targeted_mypy_errors"] > 0:
                rejection_reasons.append(
                    f"Modified file still contains {cand_static['targeted_mypy_errors']} mypy error(s)."
                )
            if cand_static["bandit_count"] is None or cand_static["bandit_count"] > (base_static["bandit_count"] or 0):
                rejection_reasons.append(
                    f"Bandit security regression: baseline={base_static['bandit_count']}, candidate={cand_static['bandit_count']}"
                )
            if cand_tests.status != "MEASURED" or cand_tests.failed > 0 or cand_tests.errors > 0 or cand_tests.passed == 0:
                rejection_reasons.append(
                    f"Test suite failed: passed={cand_tests.passed}, failed={cand_tests.failed}, errors={cand_tests.errors}"
                )
            if cand_bench.status == "FAILED":
                rejection_reasons.append("Candidate benchmark / app import health check failed.")

            passed_all = len(rejection_reasons) == 0
            rep = ValidationReport(
                experiment_id=experiment_id,
                worktree_path=str(cand_wt),
                baseline_commit=baseline_commit,
                candidate_branch=cand_branch,
                validation_passed=passed_all,
                rejection_reason="; ".join(rejection_reasons) if rejection_reasons else None,
                changed_files=changed_files,
                diff_text=diff_text,
                diff_lines_added=added,
                diff_lines_removed=removed,
                checks=checks,
                ruff_errors_baseline=base_static["ruff_count"],
                ruff_errors_candidate=cand_static["ruff_count"],
                mypy_errors_baseline=base_static["mypy_count"],
                mypy_errors_candidate=cand_static["mypy_count"],
                bandit_high_medium_baseline=base_static["bandit_count"],
                bandit_high_medium_candidate=cand_static["bandit_count"],
                tests_baseline=base_tests,
                tests_candidate=cand_tests,
                benchmark_baseline=base_bench,
                benchmark_candidate=cand_bench,
                ast_baseline=extra_meta.get("baseline_ast", {}),
                ast_candidate=extra_meta.get("candidate_ast", {}),
            )

            if passed_all and on_verified_commit_cb is not None:
                commit_result = on_verified_commit_cb(cand_wt, rep)
            return rep, snapshots, commit_result
        finally:
            self.cleanup_worktree(base_wt, None)
            self.cleanup_worktree(cand_wt, cand_branch)
            shutil.rmtree(wt_root, ignore_errors=True)


def _parse_pytest_counts(output: str) -> Dict[str, Any]:
    counts: Dict[str, Any] = {
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "errors": 0,
        "deselected": 0,
        "collected": 0,
        "failing_tests": [],
    }
    for key in ("passed", "failed", "skipped", "errors", "error", "deselected"):
        m = re.findall(rf"(\d+)\s+{key}\b", output)
        if m:
            norm = "errors" if key == "error" else key
            counts[norm] = max(counts[norm], int(m[-1]))

    for line in output.splitlines():
        if line.startswith("FAILED "):
            counts["failing_tests"].append(line[7:].strip()[:200])

    counts["collected"] = counts["passed"] + counts["failed"] + counts["skipped"] + counts["errors"] + counts["deselected"]
    return counts
