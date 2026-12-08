"""Real Repository Analyzer & LLM-Guided Patch Generator for ApexQuant AEE."""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import logging
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .contracts import BudgetPolicy, ImprovementProposal, RepoIssue
from .llm_client import AEELiveLLMClient
from .security import AEESecurityGuard

logger = logging.getLogger("apexquant.aee.analyzer")


def _existing_code_dirs(target_root: Path) -> List[str]:
    dirs = [d for d in ("src", "indian_equity_agent") if (target_root / d).exists()]
    return dirs if dirs else ["."]


def run_ruff_json(target_root: Path, env: Dict[str, str], timeout_s: float = 45.0) -> Tuple[Optional[int], List[RepoIssue], str]:
    """Executes ruff JSON lint inspection inside target checkout."""
    cmd = [sys.executable, "-m", "ruff", "check", *_existing_code_dirs(target_root), "--output-format", "json"]
    try:
        proc = subprocess.run(cmd, cwd=str(target_root), env=env, capture_output=True, text=True, timeout=timeout_s)  # noqa: S603
    except Exception as exc:
        return None, [], f"ruff unavailable: {exc}"

    issues: List[RepoIssue] = []
    raw = (proc.stdout or "").strip()
    if raw:
        try:
            items = json.loads(raw)
            for idx, item in enumerate(items[:100]):
                fp = AEESecurityGuard.normalize_rel_path(str(item.get("filename", "")))
                if ":" in fp:
                    try:
                        fp = AEESecurityGuard.normalize_rel_path(str(Path(fp).resolve().relative_to(target_root.resolve())))
                    except Exception as exc:
                        logger.debug("Keeping original ruff path %s (%s)", fp, exc)
                loc = item.get("location") or {}
                line = int(loc.get("row", 0) or 0) or None
                code = str(item.get("code", "RUFF"))
                msg = f"[{code}] {item.get('message', '')}"
                fprint = hashlib.sha256(f"ruff:{fp}:{code}:{line}".encode()).hexdigest()[:16]
                issues.append(
                    RepoIssue(
                        issue_id=f"RUFF_{idx}_{fprint[:8]}",
                        category="lint_bug",
                        severity="MEDIUM" if code.startswith(("E", "F", "B")) else "HIGH",
                        file_path=fp,
                        line=line,
                        tool="ruff",
                        message=msg[:400],
                        fingerprint=fprint,
                    )
                )
            return len(items), issues, proc.stdout[-1500:]
        except json.JSONDecodeError:
            pass
    if proc.returncode == 0:
        return 0, [], "All checks passed"
    return None, [], (proc.stderr or proc.stdout)[-1000:]


def run_mypy_check(target_root: Path, env: Dict[str, str], check_untyped: bool = True, timeout_s: float = 90.0) -> Tuple[Optional[int], List[RepoIssue], str]:
    """Executes mypy static type inspection inside target checkout."""
    cmd = [sys.executable, "-m", "mypy", "--no-error-summary"]
    if check_untyped:
        cmd.append("--check-untyped-defs")
    cmd.extend(_existing_code_dirs(target_root))
    try:
        proc = subprocess.run(cmd, cwd=str(target_root), env=env, capture_output=True, text=True, timeout=timeout_s)  # noqa: S603
    except Exception as exc:
        return None, [], f"mypy unavailable: {exc}"

    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    issues: List[RepoIssue] = []
    err_lines = 0
    pat = re.compile(r"^(.+?):(\d+):\s*error:\s*(.+)$")
    for raw_line in out.splitlines():
        m = pat.match(raw_line.strip())
        if m:
            err_lines += 1
            fp = AEESecurityGuard.normalize_rel_path(m.group(1))
            line_no = int(m.group(2))
            msg = m.group(3).strip()
            fprint = hashlib.sha256(f"mypy:{fp}:{line_no}:{msg[:60]}".encode()).hexdigest()[:16]
            issues.append(
                RepoIssue(
                    issue_id=f"MYPY_{err_lines}_{fprint[:8]}",
                    category="type_error",
                    severity="MEDIUM",
                    file_path=fp,
                    line=line_no,
                    tool="mypy",
                    message=msg[:400],
                    fingerprint=fprint,
                )
            )
    if proc.returncode == 0 and err_lines == 0:
        return 0, [], out[-1000:]
    if err_lines == 0 and proc.returncode != 0:
        # Fallback if mypy emitted unparsed invocation failure
        return None, [], out[-1200:]
    return err_lines, issues, out[-1500:]


def run_bandit_json(target_root: Path, env: Dict[str, str], timeout_s: float = 60.0) -> Tuple[Optional[int], List[RepoIssue], str]:
    """Executes bandit security scan at Medium/High severity inside target checkout."""
    cmd = [sys.executable, "-m", "bandit"]
    if (target_root / "pyproject.toml").exists():
        cmd.extend(["-c", "pyproject.toml"])
    cmd.extend(["-ll", "-f", "json", "-r", *_existing_code_dirs(target_root)])
    try:
        proc = subprocess.run(cmd, cwd=str(target_root), env=env, capture_output=True, text=True, timeout=timeout_s)  # noqa: S603
    except Exception as exc:
        return None, [], f"bandit unavailable: {exc}"

    raw = (proc.stdout or "").strip()
    issues: List[RepoIssue] = []
    if raw:
        try:
            data = json.loads(raw)
            results = data.get("results") or []
            for idx, item in enumerate(results[:50]):
                fp = AEESecurityGuard.normalize_rel_path(str(item.get("filename", "")))
                try:
                    fp = AEESecurityGuard.normalize_rel_path(str(Path(fp).resolve().relative_to(target_root.resolve())))
                except Exception as exc:
                    logger.debug("Keeping original bandit path %s (%s)", fp, exc)
                line = int(item.get("line_number", 0) or 0) or None
                sev = str(item.get("issue_severity", "MEDIUM")).upper()
                test_id = str(item.get("test_id", "B000"))
                msg = f"[{test_id}] {item.get('issue_text', '')}"
                fprint = hashlib.sha256(f"bandit:{fp}:{test_id}:{line}".encode()).hexdigest()[:16]
                issues.append(
                    RepoIssue(
                        issue_id=f"SEC_{idx}_{fprint[:8]}",
                        category="security",
                        severity="HIGH" if sev == "HIGH" else "MEDIUM",
                        file_path=fp,
                        line=line,
                        tool="bandit",
                        message=msg[:400],
                        fingerprint=fprint,
                    )
                )
            return len(results), issues, f"Bandit scanned {len(data.get('metrics', {}))} files; {len(results)} medium/high."
        except json.JSONDecodeError:
            pass
    if proc.returncode == 0:
        return 0, [], "No bandit medium/high issues"
    return None, [], (proc.stderr or proc.stdout)[-1000:]


class AEERepoAnalyzer:
    """Inspects source files, AST relationships, git log, runtime logs, tests, and static checks."""

    def __init__(self, repo_root: Path, git_bin: str) -> None:
        self.repo_root = repo_root.resolve()
        self.git_bin = git_bin

    def scan_ast_metrics(self, target_root: Optional[Path] = None) -> Dict[str, Any]:
        """Computes module import graph, cyclomatic complexity, and AST health via Python ast."""
        root = (target_root or self.repo_root).resolve()
        py_files: List[Path] = []
        for sub in ("src", "indian_equity_agent"):
            base = root / sub
            if base.exists():
                for p in sorted(base.rglob("*.py")):
                    if "__pycache__" not in str(p) and "tests" not in p.parts:
                        py_files.append(p)

        complexities: List[int] = []
        hotspots: List[Dict[str, Any]] = []
        import_edges = 0
        total_loc = 0
        syntax_errors: List[RepoIssue] = []

        for fp in py_files:
            rel = AEESecurityGuard.normalize_rel_path(str(fp.relative_to(root)))
            try:
                src_text = fp.read_text(encoding="utf-8")
            except Exception as exc:
                logger.debug("Skipping unreadable file %s: %s", rel, exc)
                continue
            total_loc += len(src_text.splitlines())
            try:
                tree = ast.parse(src_text, filename=rel)
            except SyntaxError as exc:
                fprint = hashlib.sha256(f"syntax:{rel}:{exc.lineno}".encode()).hexdigest()[:16]
                syntax_errors.append(
                    RepoIssue(
                        issue_id=f"SYN_{fprint[:8]}",
                        category="runtime_error",
                        severity="CRITICAL",
                        file_path=rel,
                        line=exc.lineno,
                        tool="ast",
                        message=f"SyntaxError: {exc.msg}",
                        fingerprint=fprint,
                    )
                )
                continue

            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    import_edges += 1
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    cc = 1 + sum(
                        1
                        for ch in ast.walk(node)
                        if isinstance(ch, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.Try))
                    )
                    complexities.append(cc)
                    if cc >= 15:
                        hotspots.append({"file": rel, "function": node.name, "line": node.lineno, "complexity": cc})

        avg_cc = round(sum(complexities) / len(complexities), 2) if complexities else 0.0
        hotspots.sort(key=lambda x: -int(x["complexity"]))
        return {
            "files_scanned": len(py_files),
            "total_loc": total_loc,
            "functions_count": len(complexities),
            "import_edges": import_edges,
            "avg_cyclomatic_complexity": avg_cc,
            "max_cyclomatic_complexity": max(complexities) if complexities else 0,
            "complexity_hotspots": hotspots[:10],
            "syntax_errors": syntax_errors,
        }

    def inspect_git_context(self, limit: int = 12) -> Dict[str, Any]:
        branch = _run_git_text(self.git_bin, self.repo_root, ["rev-parse", "--abbrev-ref", "HEAD"])
        head = _run_git_text(self.git_bin, self.repo_root, ["rev-parse", "HEAD"])
        log_txt = _run_git_text(self.git_bin, self.repo_root, ["log", f"-n{limit}", "--oneline"])
        return {
            "current_branch": branch or "unknown",
            "head_commit": head or "unknown",
            "recent_commits": [line.strip() for line in log_txt.splitlines() if line.strip()],
        }

    def inspect_runtime_logs(self) -> Dict[str, Any]:
        """Reads trading audit DB / log files read-only without affecting runtime operations."""
        audit_db = self.repo_root / "logs" / "trading_audit.db"
        if not audit_db.exists():
            return {"status": "UNAVAILABLE", "reason": "logs/trading_audit.db not found"}
        try:
            conn = sqlite3.connect(f"file:{audit_db}?mode=ro", uri=True, timeout=3.0)
            conn.row_factory = sqlite3.Row
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            recent_errors = 0
            if "audit_logs" in tables:
                recent_errors = int(
                    conn.execute("SELECT COUNT(*) FROM audit_logs WHERE level IN ('ERROR', 'CRITICAL')").fetchone()[0]
                )
            conn.close()
            return {"status": "MEASURED", "tables": tables, "error_count": recent_errors}
        except Exception as exc:
            return {"status": "UNAVAILABLE", "reason": str(exc)}

    def inspect_dependency_status(self) -> Dict[str, Any]:
        """Inspects installed distributions against requirements.txt; dependency CVE scan stays UNAVAILABLE without pip-audit."""
        installed = {d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions() if d.metadata.get("Name")}
        req_file = self.repo_root / "requirements.txt"
        missing: List[str] = []
        if req_file.exists():
            for raw in req_file.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                pkg = re.split(r"[>=<!\[]", line)[0].strip().lower()
                if pkg and pkg not in installed:
                    missing.append(pkg)
        has_pip_audit = "pip-audit" in installed
        return {
            "installed_count": len(installed),
            "missing_from_requirements": missing,
            "vulnerability_scan_status": "AVAILABLE" if has_pip_audit else "UNAVAILABLE",
            "vulnerability_scan_reason": None if has_pip_audit else "pip-audit package not installed",
        }

    def inspect_repository(self, target_root: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Collects complete structural, static, git, log, and dependency evidence."""
        root = (target_root or self.repo_root).resolve()
        run_env = env or AEESecurityGuard.build_sandbox_env(root, root / ".aee_tmp")

        ast_metrics = self.scan_ast_metrics(root)
        ruff_cnt, ruff_issues, ruff_tail = run_ruff_json(root, run_env)
        mypy_cnt, mypy_issues, mypy_tail = run_mypy_check(root, run_env, check_untyped=True)
        bandit_cnt, bandit_issues, bandit_tail = run_bandit_json(root, run_env)

        all_issues: List[RepoIssue] = []
        all_issues.extend(ast_metrics.get("syntax_errors", []))
        all_issues.extend(bandit_issues)
        all_issues.extend(mypy_issues)
        all_issues.extend(ruff_issues)

        # Filter to modifiable, non-protected files
        modifiable_issues = [
            iss
            for iss in all_issues
            if iss.file_path.endswith(".py")
            and not any(
                AEESecurityGuard.normalize_rel_path(iss.file_path).lower().startswith(pref)
                for pref in (
                    "src/apexquant/aee/",
                    "src/apexquant/api/",
                    "src/apexquant/core/config.py",
                    "indian_equity_agent/risk/",
                    "indian_equity_agent/execution/",
                )
            )
        ]

        # Wait: note IndianCostCalculator is in indian_equity_agent/execution/cost_calculator.py
        # which is under execution/; keep execution orders protected OR inspect all non-order files cleanly.
        return {
            "ast_metrics": ast_metrics,
            "git": self.inspect_git_context(),
            "runtime_logs": self.inspect_runtime_logs(),
            "dependencies": self.inspect_dependency_status(),
            "ruff_count": ruff_cnt,
            "ruff_summary": ruff_tail,
            "mypy_count": mypy_cnt,
            "mypy_summary": mypy_tail,
            "bandit_count": bandit_cnt,
            "bandit_summary": bandit_tail,
            "all_issues": all_issues,
            "modifiable_issues": modifiable_issues,
        }

    def generate_improvement_proposal(
        self,
        llm_client: AEELiveLLMClient,
        inspection: Dict[str, Any],
        target_root: Path,
        budget: BudgetPolicy,
        rejected_fingerprints: Optional[set[str]] = None,
    ) -> ImprovementProposal:
        """Selects one genuine issue and asks the real LLM to produce exact verified code edits."""
        rejected = rejected_fingerprints or set()
        candidates: List[RepoIssue] = [
            i for i in inspection.get("modifiable_issues", []) if i.fingerprint not in rejected
        ]
        # Fallback to complexity hotspots if static tools reported 0 modifiable issues
        if not candidates:
            for hs in inspection.get("ast_metrics", {}).get("complexity_hotspots", [])[:5]:
                fp = str(hs["file"])
                fprint = hashlib.sha256(f"cc:{fp}:{hs['function']}".encode()).hexdigest()[:16]
                if fprint not in rejected:
                    candidates.append(
                        RepoIssue(
                            issue_id=f"CC_{fprint[:8]}",
                            category="complexity",
                            severity="LOW",
                            file_path=fp,
                            line=int(hs["line"]),
                            tool="ast_complexity",
                            message=f"Function `{hs['function']}` has cyclomatic complexity {hs['complexity']}.",
                            fingerprint=fprint,
                        )
                    )

        if not candidates:
            raise ValueError("No genuine unaddressed modifiable repository issues were found.")

        primary = candidates[0]
        src_context = _read_numbered_context(target_root / primary.file_path, primary.line, radius=45)
        issues_digest = [
            {
                "id": c.issue_id,
                "category": c.category,
                "file": c.file_path,
                "line": c.line,
                "tool": c.tool,
                "message": c.message,
            }
            for c in candidates[:6]
        ]

        sys_prompt = (
            "You are a principal Python quantitative software engineer inside ApexQuant AEE. "
            "Fix ONE genuine reported issue with minimal, behavior-preserving, strictly typed Python edits. "
            "Your `target_snippet` MUST match existing characters in the provided file excerpt verbatim so deterministic replacement succeeds. "
            "Do NOT modify security, risk limits, credentials, or live trading behavior."
        )
        prompt = (
            f"Detected modifiable issues:\n{json.dumps(issues_digest, indent=2)}\n\n"
            f"Primary selected file: {primary.file_path} (around line {primary.line or 1})\n"
            f"Exact file lines (strip `NNNN: ` prefix in snippets):\n```python\n{src_context}\n```\n\n"
            "Return valid ImprovementProposal JSON fixing the issue cleanly without breaking existing callers or tests."
        )
        proposal, tokens = llm_client.generate_structured(
            prompt=prompt,
            system_prompt=sys_prompt,
            response_schema=ImprovementProposal,
            max_tokens_budget=budget.max_tokens_per_cycle,
        )
        proposal.fingerprint = primary.fingerprint
        proposal.tokens_used = tokens
        proposal.model_used = llm_client.model_name
        return proposal


def _read_numbered_context(path: Path, center_line: Optional[int], radius: int = 45) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    if center_line is None or center_line <= 0:
        start, end = 1, min(len(lines), 100)
    else:
        start = max(1, center_line - radius)
        end = min(len(lines), center_line + radius)
    return "\n".join(f"{idx:4d}: {lines[idx - 1]}" for idx in range(start, end + 1))


def _run_git_text(git_bin: str, cwd: Path, args: List[str]) -> str:
    try:
        proc = subprocess.run([git_bin, *args], cwd=str(cwd), capture_output=True, text=True, timeout=10)  # noqa: S603
        return (proc.stdout or "").strip()
    except Exception:
        return ""
