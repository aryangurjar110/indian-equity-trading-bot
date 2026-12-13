"""Fail-closed sandbox isolation, protected-path policies, and AST safety checks for AEE."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .contracts import BudgetPolicy, PatchEdit

# Paths that the autonomous engineering system is permanently prohibited from modifying.
PROTECTED_PATH_PREFIXES: Tuple[str, ...] = (
    ".env",
    ".git/",
    ".github/",
    ".pre-commit-config.yaml",
    "dockerfile",
    "docker-compose.yml",
    "render.yaml",
    "procfile",
    "src/apexquant/aee/security.py",
    "src/apexquant/aee/git_ops.py",
    "src/apexquant/aee/storage.py",
    "src/apexquant/aee/quant_auditor.py",
    "src/apexquant/aee/scoring.py",
    "src/apexquant/api/credentials.py",
    "src/apexquant/api/security.py",
    "src/apexquant/agent/security.py",
    "src/apexquant/core/config.py",
    "src/apexquant/falsify/",
    "src/apexquant/backtesting/",
    "src/apexquant/research/",
    "indian_equity_agent/config.py",
    "indian_equity_agent/risk/",
    "indian_equity_agent/execution/",
    "indian_equity_agent/backtest/",
    "indian_equity_agent/research/",
    "rust/",
    "tests/",
    "benchmarks/",
)

ALLOWED_MODIFIABLE_EXTENSIONS: Tuple[str, ...] = (".py",)

SENSITIVE_ENV_PREFIXES: Tuple[str, ...] = (
    "GROWW_",
    "KITE_",
    "GEMINI_",
    "GOOGLE_",
    "OPENAI_",
    "ANTHROPIC_",
    "APEXQUANT_API_TOKEN",
    "POSTGRES_",
    "DATABASE_URL",
    "REDIS_URL",
    "RENDER_",
    "AWS_",
    "GITHUB_",
    "VAULT_",
)

FORBIDDEN_CALL_ATTRS: Tuple[str, ...] = (
    "os.system",
    "os.popen",
    "os.execv",
    "os.execl",
    "ctypes.cdll",
    "eval",
    "exec",
)

FORBIDDEN_TEXT_PATTERNS: Tuple[str, ...] = (
    "verify=False",
    "ALLOW_LIVE_EXECUTION",
    "allow_live_execution = True",
    "kill_switch._active = False",
)


class AEESecurityGuard:
    """Enforces strict filesystem, AST, secret, and resource policies on candidate patches."""

    @staticmethod
    def normalize_rel_path(rel_path: str) -> str:
        clean = str(rel_path or "").strip().replace("\\", "/")
        while clean.startswith("./"):
            clean = clean[2:]
        return clean

    @classmethod
    def validate_patch_targets(
        cls,
        worktree_root: Path,
        edits: List[PatchEdit],
        budget: BudgetPolicy,
    ) -> Tuple[bool, Optional[str]]:
        """Verifies every target path stays inside allowed Python code and off protected paths."""
        if not edits:
            return False, "Proposal contains zero edits."

        unique_files = {cls.normalize_rel_path(e.file_path) for e in edits}
        if len(unique_files) > budget.max_changed_files:
            return False, f"Patch modifies {len(unique_files)} files (limit {budget.max_changed_files})."

        root_res = worktree_root.resolve()
        for rel in sorted(unique_files):
            if not rel or rel.startswith("/") or ".." in Path(rel).parts or ":" in rel:
                return False, f"Illegal or traversal target path blocked: '{rel}'."

            low = rel.lower()
            for pref in PROTECTED_PATH_PREFIXES:
                if low == pref or low.startswith(pref):
                    return False, f"Protected security/risk/approval/git path cannot be modified by AEE: '{rel}'."

            if not low.endswith(ALLOWED_MODIFIABLE_EXTENSIONS):
                return False, f"Unsupported extension for automated modification: '{rel}'."

            full = (root_res / rel)
            try:
                full.resolve().relative_to(root_res)
            except ValueError:
                return False, f"Path escapes worktree root: '{rel}'."

            if full.is_symlink():
                return False, f"Symlink modification is prohibited: '{rel}'."
            if not full.exists():
                return False, f"AEE modifies existing tracked files only; missing '{rel}'."

        return True, None

    @classmethod
    def validate_patched_python_source(
        cls,
        rel_path: str,
        source_code: str,
        previous_source: str = "",
    ) -> Tuple[bool, Optional[str]]:
        """Validates syntax & AST safety of patched Python code without false-flagging pre-existing lines."""
        for tok in FORBIDDEN_TEXT_PATTERNS:
            if "test" not in rel_path.lower() and source_code.count(tok) > previous_source.count(tok):
                return False, f"Disallowed security-bypass token '{tok}' introduced in '{rel_path}'."

        try:
            tree = ast.parse(source_code, filename=rel_path)
        except SyntaxError as exc:
            return False, f"SyntaxError in '{rel_path}' line {exc.lineno}: {exc.msg}"

        prev_counts: Dict[str, int] = {}
        if previous_source:
            try:
                prev_tree = ast.parse(previous_source, filename=rel_path)
                prev_counts = _count_forbidden_ast_constructs(prev_tree)
            except SyntaxError:
                prev_counts = {}

        curr_counts = _count_forbidden_ast_constructs(tree)
        for key, cnt in curr_counts.items():
            if cnt > prev_counts.get(key, 0):
                return False, f"Forbidden dangerous construct '{key}' introduced in '{rel_path}'."

        return True, None

    @staticmethod
    def build_sandbox_env(
        worktree_root: Path,
        sandbox_tmp: Path,
        git_bin: Optional[str] = None,
    ) -> Dict[str, str]:
        """Constructs an isolated subprocess environment stripped of secrets and production DBs."""
        sandbox_tmp.mkdir(parents=True, exist_ok=True)
        wt_str = str(worktree_root.resolve())
        src_str = str((worktree_root / "src").resolve())
        tmp_str = str(sandbox_tmp.resolve())

        env: Dict[str, str] = {}
        for k, v in os.environ.items():
            ku = k.upper()
            if any(ku.startswith(pref) for pref in SENSITIVE_ENV_PREFIXES):
                continue
            env[k] = v

        env["APEXQUANT_PROJECT_ROOT"] = wt_str
        env["PYTHONPATH"] = f"{src_str}{os.pathsep}{wt_str}"
        if git_bin:
            env["AEE_GIT_BIN"] = git_bin
        env["RESEARCH_MODE"] = "true"
        env["ALLOW_LIVE_EXECUTION"] = "false"
        env["BROKER_TYPE"] = "paper"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONNOUSERSITE"] = "0"
        env["TEMP"] = tmp_str
        env["TMP"] = tmp_str
        env["TMPDIR"] = tmp_str
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        env["MPLCONFIGDIR"] = tmp_str
        env["HTTP_PROXY"] = "http://127.0.0.1:0"
        env["HTTPS_PROXY"] = "http://127.0.0.1:0"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        return env


def _call_dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return ""


def _count_forbidden_ast_constructs(tree: ast.AST) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "ctypes":
                    counts["import:ctypes"] = counts.get("import:ctypes", 0) + 1
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").startswith("ctypes"):
                counts["import:ctypes"] = counts.get("import:ctypes", 0) + 1
        elif isinstance(node, ast.Call):
            dotted = _call_dotted_name(node.func)
            if dotted in FORBIDDEN_CALL_ATTRS:
                counts[dotted] = counts.get(dotted, 0) + 1
    return counts
