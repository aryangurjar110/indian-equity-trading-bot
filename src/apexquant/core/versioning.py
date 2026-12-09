"""Deterministic hashing, dataset versioning, and runtime provenance helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


def hash_dict(payload: Dict[str, Any]) -> str:
    """Computes a canonical SHA-256 hex digest over sorted JSON-serializable mappings."""
    serialized = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def hash_dataframe(df: pd.DataFrame) -> str:
    """Computes a stable SHA-256 checksum over sorted column names and rows."""
    if df.empty:
        return hashlib.sha256(b"EMPTY_DATAFRAME").hexdigest()
    ordered = df.sort_index().reindex(sorted(df.columns), axis=1)
    payload = ordered.to_csv(index=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_file(path: Path) -> str:
    """Streams file bytes to compute SHA-256 without loading large artifacts into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit_hash(repo_root: Optional[Path] = None) -> str:
    """Returns current short Git commit SHA, or 'unavailable' when outside a Git checkout."""
    git_exe = shutil.which("git")
    if not git_exe:
        return "unavailable"
    try:
        res = subprocess.run(  # noqa: S603 - static args, resolved git binary
            [git_exe, "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return "unavailable"


def get_environment_manifest(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Captures exact software versions for experiment reproducibility metadata."""
    from .._rust_backend import rust_backend_status

    tracked_pkgs = (
        "numpy",
        "pandas",
        "pydantic",
        "scipy",
        "statsmodels",
        "scikit-learn",
        "duckdb",
        "pyarrow",
        "mlflow",
        "polars",
    )
    versions: Dict[str, str] = {}
    for pkg in tracked_pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"

    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": get_git_commit_hash(repo_root=repo_root),
        "rust_extension": rust_backend_status(),
        "packages": versions,
    }
