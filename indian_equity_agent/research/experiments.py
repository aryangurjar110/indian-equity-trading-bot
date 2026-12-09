"""Centralized Reproducible Experiment Tracking Registry (SQLite + optional MLflow dual-logging)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..config import settings
from ..core.research_models import EpistemicStatus, ExperimentRecord
from ..storage import MetadataStore

logger = logging.getLogger("indian_equity_agent.research.experiments")


def _get_git_commit_hash() -> str:
    git_bin = shutil.which("git")
    if not git_bin:
        return "unavailable"
    try:
        res = subprocess.run(  # noqa: S603
            [git_bin, "rev-parse", "--short", "HEAD"],
            cwd=settings.project_root,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception as exc:
        logger.debug("Git commit hash unavailable: %s", exc)
    return "unavailable"


class ExperimentTracker:
    """Manages reproducible experiment execution, logging, and structured comparisons."""

    def __init__(self, metadata_store: Optional[MetadataStore] = None):
        self.metadata_store = metadata_store or MetadataStore()
        self.has_mlflow = self._check_mlflow()

    @staticmethod
    def _check_mlflow() -> bool:
        try:
            import os

            os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
            import mlflow  # type: ignore  # noqa: F401
            return True
        except ImportError:
            return False

    def record_experiment(
        self,
        experiment_name: str,
        research_hypothesis: str,
        dataset_version: str,
        feature_version: str,
        model_version: str,
        training_period: str,
        validation_period: str,
        test_period: str,
        metrics: Dict[str, Any],
        results_summary: str,
        configuration: Optional[Dict[str, Any]] = None,
        limitations: Optional[List[str]] = None,
        random_seed: int = 42,
        epistemic_status: EpistemicStatus = EpistemicStatus.HISTORICAL_SIMULATION,
        experiment_id: Optional[str] = None,
    ) -> ExperimentRecord:
        exp_id = experiment_id or f"EXP_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        commit_hash = _get_git_commit_hash()

        record = ExperimentRecord(
            experiment_id=exp_id,
            experiment_name=experiment_name,
            research_hypothesis=research_hypothesis,
            dataset_version=dataset_version,
            feature_version=feature_version,
            model_version=model_version,
            training_period=training_period,
            validation_period=validation_period,
            test_period=test_period,
            random_seed=random_seed,
            configuration=configuration or {},
            git_commit_hash=commit_hash,
            metrics=metrics,
            results_summary=results_summary,
            limitations=limitations or [],
            epistemic_status=epistemic_status,
        )
        self.metadata_store.save_experiment(record)
        self._mirror_to_mlflow(record)
        return record

    def _mirror_to_mlflow(self, record: ExperimentRecord) -> None:
        if not self.has_mlflow:
            return
        try:
            import mlflow  # type: ignore
            mlflow.set_experiment("ApexQuant_NSE_Research")
            with mlflow.start_run(run_name=f"{record.experiment_name}_{record.experiment_id}"):
                mlflow.log_params({
                    "dataset_version": record.dataset_version,
                    "feature_version": record.feature_version,
                    "model_version": record.model_version,
                    "random_seed": record.random_seed,
                    "git_commit": record.git_commit_hash,
                })
                numeric_metrics = {
                    k: float(v)
                    for k, v in record.metrics.items()
                    if isinstance(v, (int, float))
                }
                if numeric_metrics:
                    mlflow.log_metrics(numeric_metrics)
        except Exception as e:
            logger.debug("Optional MLflow logging skipped: %s", e)

    def compare_experiments(self, experiment_ids: Optional[List[str]] = None, metric_keys: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Returns side-by-side comparison preserving full original metadata."""
        all_exps = self.metadata_store.list_experiments(limit=200)
        if experiment_ids:
            id_set = set(experiment_ids)
            selected = [e for e in all_exps if e.experiment_id in id_set]
        else:
            selected = all_exps

        rows = []
        for e in selected:
            row: Dict[str, Any] = {
                "experiment_id": e.experiment_id,
                "experiment_name": e.experiment_name,
                "dataset_version": e.dataset_version,
                "feature_version": e.feature_version,
                "model_version": e.model_version,
                "random_seed": e.random_seed,
                "epistemic_status": e.epistemic_status.value,
                "created_at": e.created_at.isoformat(),
                "results_summary": e.results_summary,
                "limitations": e.limitations,
            }
            if metric_keys:
                for mk in metric_keys:
                    row[mk] = e.metrics.get(mk)
            else:
                row["metrics"] = e.metrics
            rows.append(row)
        return rows
