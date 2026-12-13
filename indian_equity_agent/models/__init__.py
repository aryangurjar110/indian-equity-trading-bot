"""Quantitative Modelling Abstraction Layer, Baselines, Ensembles, and Model Registry.

Implements simple baselines alongside interpretable linear and tree-ensemble
models in pure deterministic NumPy (with optional scikit-learn interoperability),
strictly requiring validation-only probability calibration, baseline benchmarking,
and persistent model version tracking.
"""

from __future__ import annotations

import math
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core.research_models import ModelArtifactMetadata
from ..storage import MetadataStore
from .evaluation import ModelEvaluator


class BaseQuantModel(ABC):
    """Unified quantitative model contract with versioning and reproducible seeds."""

    def __init__(self, model_name: str, model_family: str, task_type: str, seed: int = 42):
        self.model_name = model_name
        self.model_family = model_family
        self.task_type = task_type
        self.seed = seed
        self.feature_names: List[str] = []
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseQuantModel":
        pass

    @abstractmethod
    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        """For classification returns P(y=1); for regression returns point estimates."""
        pass

    def _prepare_X(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if fit:
            self.feature_names = list(X.columns)
            arr = X.to_numpy(dtype=float)
            self._col_medians = np.nanmedian(arr, axis=0)
            self._col_medians = np.where(np.isnan(self._col_medians), 0.0, self._col_medians)
            mu = np.nanmean(np.where(np.isnan(arr), self._col_medians, arr), axis=0)
            sd = np.nanstd(np.where(np.isnan(arr), self._col_medians, arr), axis=0)
            self._mean = np.where(np.isnan(mu), 0.0, mu)
            self._std = np.where((sd < 1e-8) | np.isnan(sd), 1.0, sd)
            imputed = np.where(np.isnan(arr), self._col_medians, arr)
            return (imputed - self._mean) / self._std

        sub = X[self.feature_names] if self.feature_names else X
        arr = sub.to_numpy(dtype=float)
        imputed = np.where(np.isnan(arr), self._col_medians, arr)
        return (imputed - self._mean) / self._std


class HistoricalMeanBaseline(BaseQuantModel):
    """Simple regression baseline predicting historical training mean."""

    def __init__(self, seed: int = 42):
        super().__init__("HistoricalMeanBaseline", "baseline_mean", "regression", seed)
        self.mean_y = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HistoricalMeanBaseline":
        self.feature_names = list(X.columns)
        arr = np.asarray(y, dtype=float)
        self.mean_y = float(np.nanmean(arr)) if len(arr) > 0 else 0.0
        self.is_fitted = True
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.mean_y, dtype=float)


class MajorityClassBaseline(BaseQuantModel):
    """Simple binary classification baseline predicting empirical base rate P(y=1)."""

    def __init__(self, seed: int = 42):
        super().__init__("MajorityClassBaseline", "baseline_majority", "classification", seed)
        self.base_rate = 0.5

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MajorityClassBaseline":
        self.feature_names = list(X.columns)
        arr = np.asarray(y, dtype=float)
        self.base_rate = float(np.clip(np.nanmean(arr), 1e-4, 1.0 - 1e-4))
        self.is_fitted = True
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.base_rate, dtype=float)


class RidgeLinearModel(BaseQuantModel):
    """Closed-form L2-regularized linear regression baseline/model."""

    def __init__(self, l2_alpha: float = 1.0, seed: int = 42):
        super().__init__("RidgeLinearModel", "linear_ridge", "regression", seed)
        self.l2_alpha = l2_alpha
        self.weights = np.zeros(0)
        self.bias = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeLinearModel":
        Z = self._prepare_X(X, fit=True)
        yv = np.asarray(y, dtype=float)
        mask = np.isfinite(yv)
        Z, yv = Z[mask], yv[mask]
        self.bias = float(np.mean(yv)) if len(yv) > 0 else 0.0
        yc = yv - self.bias
        k = Z.shape[1]
        reg = self.l2_alpha * np.eye(k)
        self.weights = np.linalg.solve(Z.T @ Z + reg, Z.T @ yc)
        self.is_fitted = True
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        Z = self._prepare_X(X, fit=False)
        return self.bias + Z @ self.weights

    def feature_weights(self) -> Dict[str, float]:
        return {nm: round(float(w), 6) for nm, w in zip(self.feature_names, self.weights, strict=False)}


class LogisticRegressionModel(BaseQuantModel):
    """L2-regularized binary logistic regression trained via gradient ascent with convergence."""

    def __init__(self, l2_alpha: float = 1.0, lr: float = 0.1, n_iter: int = 400, seed: int = 42):
        super().__init__("LogisticRegressionModel", "logistic_regression", "classification", seed)
        self.l2_alpha = l2_alpha
        self.lr = lr
        self.n_iter = n_iter
        self.weights = np.zeros(0)
        self.bias = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LogisticRegressionModel":
        Z = self._prepare_X(X, fit=True)
        yv = np.asarray(y, dtype=float)
        mask = np.isfinite(yv)
        Z, yv = Z[mask], yv[mask]
        n, k = Z.shape
        self.weights = np.zeros(k, dtype=float)
        self.bias = 0.0

        for _ in range(self.n_iter):
            logits = np.clip(self.bias + Z @ self.weights, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            err = probs - yv
            grad_w = (Z.T @ err) / max(1, n) + (self.l2_alpha / max(1, n)) * self.weights
            grad_b = float(np.mean(err))
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        self.is_fitted = True
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        Z = self._prepare_X(X, fit=False)
        logits = np.clip(self.bias + Z @ self.weights, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def feature_weights(self) -> Dict[str, float]:
        return {nm: round(float(w), 6) for nm, w in zip(self.feature_names, self.weights, strict=False)}


class _DecisionStump:
    """Single depth-1 regression tree used by gradient boosting & bagging."""

    def __init__(self):
        self.feature_idx: int = 0
        self.threshold: float = 0.0
        self.left_val: float = 0.0
        self.right_val: float = 0.0

    def fit(self, X: np.ndarray, residuals: np.ndarray, feature_subset: np.ndarray) -> None:
        best_loss = float("inf")
        for f_idx in feature_subset:
            col = X[:, f_idx]
            thresholds = np.quantile(col, [0.2, 0.4, 0.5, 0.6, 0.8])
            for th in np.unique(thresholds):
                left = col <= th
                right = ~left
                if not np.any(left) or not np.any(right):
                    continue
                lv = float(np.mean(residuals[left]))
                rv = float(np.mean(residuals[right]))
                loss = float(np.sum((residuals[left] - lv) ** 2) + np.sum((residuals[right] - rv) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    self.feature_idx = int(f_idx)
                    self.threshold = float(th)
                    self.left_val = lv
                    self.right_val = rv

    def predict(self, X: np.ndarray) -> np.ndarray:
        mask = X[:, self.feature_idx] <= self.threshold
        return np.where(mask, self.left_val, self.right_val)


class GradientBoostedClassifier(BaseQuantModel):
    """Log-loss gradient boosted decision stumps ensemble (pure NumPy, deterministic)."""

    def __init__(self, n_estimators: int = 40, learning_rate: float = 0.1, subsample_features: float = 0.8, seed: int = 42):
        super().__init__("GradientBoostedClassifier", "gradient_boosting", "classification", seed)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.subsample_features = subsample_features
        self.stumps: List[_DecisionStump] = []
        self.init_logit = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GradientBoostedClassifier":
        Z = self._prepare_X(X, fit=True)
        yv = np.asarray(y, dtype=float)
        mask = np.isfinite(yv)
        Z, yv = Z[mask], yv[mask]
        n, k = Z.shape
        rng = np.random.default_rng(self.seed)

        p0 = float(np.clip(np.mean(yv), 1e-4, 1.0 - 1e-4))
        self.init_logit = math.log(p0 / (1.0 - p0))
        f_pred = np.full(n, self.init_logit, dtype=float)
        self.stumps = []

        sub_k = max(1, int(math.ceil(k * self.subsample_features)))
        all_idx = np.arange(k)
        for _ in range(self.n_estimators):
            probs = 1.0 / (1.0 + np.exp(-np.clip(f_pred, -20.0, 20.0)))
            pseudo_resid = yv - probs
            feats = rng.choice(all_idx, size=sub_k, replace=False) if sub_k < k else all_idx
            stump = _DecisionStump()
            stump.fit(Z, pseudo_resid, feats)
            f_pred += self.learning_rate * stump.predict(Z)
            self.stumps.append(stump)

        self.is_fitted = True
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        Z = self._prepare_X(X, fit=False)
        f_pred = np.full(len(Z), self.init_logit, dtype=float)
        for s in self.stumps:
            f_pred += self.learning_rate * s.predict(Z)
        return 1.0 / (1.0 + np.exp(-np.clip(f_pred, -20.0, 20.0)))


class RandomForestStumpsClassifier(BaseQuantModel):
    """Bagged random-feature decision stump forest classifier."""

    def __init__(self, n_estimators: int = 50, max_features_ratio: float = 0.6, seed: int = 42):
        super().__init__("RandomForestClassifier", "random_forest", "classification", seed)
        self.n_estimators = n_estimators
        self.max_features_ratio = max_features_ratio
        self.stumps: List[_DecisionStump] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestStumpsClassifier":
        Z = self._prepare_X(X, fit=True)
        yv = np.asarray(y, dtype=float)
        mask = np.isfinite(yv)
        Z, yv = Z[mask], yv[mask]
        n, k = Z.shape
        rng = np.random.default_rng(self.seed)
        sub_k = max(1, int(math.ceil(k * self.max_features_ratio)))
        all_idx = np.arange(k)

        self.stumps = []
        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n, size=n)
            feats = rng.choice(all_idx, size=sub_k, replace=False) if sub_k < k else all_idx
            stump = _DecisionStump()
            stump.fit(Z[boot_idx], yv[boot_idx], feats)
            self.stumps.append(stump)
        self.is_fitted = True
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        Z = self._prepare_X(X, fit=False)
        preds = np.mean([s.predict(Z) for s in self.stumps], axis=0)
        return np.clip(preds, 1e-4, 1.0 - 1e-4)


class PlattProbabilityCalibrator:
    """Fits 1D logistic Platt scaling strictly on holdout validation predictions."""

    def __init__(self):
        self.a = 1.0
        self.b = 0.0
        self.is_fitted = False

    def fit(self, raw_probs: np.ndarray, y_val: np.ndarray) -> "PlattProbabilityCalibrator":
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-5, 1.0 - 1e-5)
        logits = np.log(p / (1.0 - p))
        yv = np.asarray(y_val, dtype=float)
        a, b = 1.0, 0.0
        for _ in range(300):
            z = np.clip(a * logits + b, -20.0, 20.0)
            q = 1.0 / (1.0 + np.exp(-z))
            err = q - yv
            a -= 0.05 * float(np.mean(err * logits))
            b -= 0.05 * float(np.mean(err))
        self.a, self.b = float(a), float(b)
        self.is_fitted = True
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            return np.asarray(raw_probs, dtype=float)
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-5, 1.0 - 1e-5)
        logits = np.log(p / (1.0 - p))
        z = np.clip(self.a * logits + self.b, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-z))


class QuantModelRegistry:
    """Trains, calibrates, persists fitted artifacts/checksums, compares vs baselines, and reloads models."""

    def __init__(self, metadata_store: Optional[MetadataStore] = None, artifact_dir: Optional[Path] = None):
        self.metadata_store = metadata_store or MetadataStore()
        self.artifact_dir = artifact_dir or (self.metadata_store.db_path.parent / "models")
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_permutation_importance(
        model: BaseQuantModel,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Measures validation metric degradation when shuffling each feature column."""
        if not model.feature_names or X_val.empty:
            return {}
        rng = np.random.default_rng(seed)
        base_pred = model.predict_raw(X_val)
        if model.task_type == "classification":
            base_score = ModelEvaluator.classification_metrics(y_val, base_pred)["log_loss"]
        else:
            base_score = ModelEvaluator.regression_metrics(y_val, base_pred)["rmse"]

        importances: Dict[str, float] = {}
        for col in model.feature_names:
            perm_df = X_val.copy()
            perm_df[col] = rng.permutation(perm_df[col].to_numpy())
            p_pred = model.predict_raw(perm_df)
            if model.task_type == "classification":
                perm_score = ModelEvaluator.classification_metrics(y_val, p_pred)["log_loss"]
            else:
                perm_score = ModelEvaluator.regression_metrics(y_val, p_pred)["rmse"]
            importances[col] = round(max(0.0, perm_score - base_score), 6)
        return dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))

    def train_and_evaluate_chronological(
        self,
        model: BaseQuantModel,
        baseline_model: BaseQuantModel,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        dataset_version: str,
        feature_version: str,
        training_period: str,
        validation_period: str,
        calibrate_probs: bool = True,
        purge_gap: int = 5,
    ) -> Tuple[ModelArtifactMetadata, Optional[PlattProbabilityCalibrator]]:
        """Chronological train/validation pipeline ensuring calibration is never fit on train split or contiguous horizon labels."""
        baseline_model.fit(X_train, y_train)
        model.fit(X_train, y_train)

        base_val_pred = baseline_model.predict_raw(X_val)
        raw_val_pred = model.predict_raw(X_val)

        calibrator: Optional[PlattProbabilityCalibrator] = None
        eval_pred = raw_val_pred
        base_eval_pred = base_val_pred
        X_eval = X_val
        y_eval = y_val
        eff_purge = max(0, int(purge_gap))
        if model.task_type == "classification" and calibrate_probs and len(X_val) >= 20 + eff_purge:
            # Fit Platt scaling on first validation slice, purge `eff_purge` bars to prevent overlapping-label leakage,
            # and score strictly post-purge tail validation slice.
            usable = len(X_val) - eff_purge
            cal_end = usable // 2
            eval_start = cal_end + eff_purge
            if cal_end >= 10 and (len(X_val) - eval_start) >= 10:
                calibrator = PlattProbabilityCalibrator().fit(raw_val_pred[:cal_end], np.asarray(y_val)[:cal_end])
                X_eval = X_val.iloc[eval_start:] if hasattr(X_val, "iloc") else X_val[eval_start:]
                y_eval = y_val.iloc[eval_start:] if hasattr(y_val, "iloc") else y_val[eval_start:]
                eval_pred = calibrator.transform(raw_val_pred[eval_start:])
                base_eval_pred = base_val_pred[eval_start:]

        if model.task_type == "classification":
            metrics = ModelEvaluator.classification_metrics(y_eval, eval_pred)
            base_metrics = ModelEvaluator.classification_metrics(y_eval, base_eval_pred)
            raw_full_metrics = ModelEvaluator.classification_metrics(y_val, raw_val_pred)
            scalar_metrics = {
                k: float(v)
                for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
            scalar_metrics["baseline_roc_auc"] = base_metrics.get("roc_auc", 0.5)
            scalar_metrics["baseline_log_loss"] = base_metrics.get("log_loss", 0.693)
            scalar_metrics["auc_lift_over_baseline"] = round(scalar_metrics.get("roc_auc", 0.5) - scalar_metrics["baseline_roc_auc"], 4)
            scalar_metrics["raw_full_val_roc_auc"] = float(raw_full_metrics.get("roc_auc", 0.5))
            scalar_metrics["eval_sample_count"] = float(len(eval_pred))
            cal_metrics = {
                "brier_score": metrics.get("brier_score", 0.25),
                "ece": metrics.get("ece", 0.0),
                "log_loss": metrics.get("log_loss", 0.693),
            }
        else:
            metrics = ModelEvaluator.regression_metrics(y_eval, eval_pred)
            base_metrics = ModelEvaluator.regression_metrics(y_eval, base_eval_pred)
            scalar_metrics = dict(metrics)
            scalar_metrics["baseline_rmse"] = base_metrics.get("rmse", 0.0)
            cal_metrics = {}

        feat_imp = self.compute_permutation_importance(model, X_eval, y_eval, seed=model.seed)
        model_id = f"MDL_{model.model_family}_{uuid.uuid4().hex[:8]}"
        art_path: Optional[str] = None
        art_sha: Optional[str] = None
        try:
            from apexquant.models.persistence import save_artifact_file

            target = self.artifact_dir / f"{model_id}.json"
            art_sha = save_artifact_file(target, model, calibrator)
            art_path = str(target)
        except TypeError:
            # Optional external estimators (e.g., Sklearn/PyTorch) log metadata cleanly without unsafe pickle
            pass

        meta = ModelArtifactMetadata(
            model_id=model_id,
            model_name=model.model_name,
            model_version="v1.0",
            model_family=model.model_family,
            task_type=model.task_type,  # type: ignore[arg-type]
            feature_version=feature_version,
            dataset_version=dataset_version,
            training_period=training_period,
            validation_period=validation_period,
            random_seed=model.seed,
            metrics=scalar_metrics,
            calibration_metrics=cal_metrics,
            feature_importance=feat_imp,
            artifact_path=art_path,
            artifact_sha256=art_sha,
            is_baseline=("baseline" in model.model_family),
            is_calibrated=(calibrator is not None),
            limitations=[
                "Validation performance does not guarantee future out-of-sample generalization.",
                "Model predictions must never be interpreted as uncalibrated deterministic outcomes.",
            ],
        )
        self.metadata_store.save_model_metadata(meta)
        return meta, calibrator

    def load_model(
        self,
        model_id: str,
    ) -> Tuple[BaseQuantModel, Optional[PlattProbabilityCalibrator], ModelArtifactMetadata]:
        """Reloads persisted model weights + calibrator after verifying SHA-256 integrity."""
        from apexquant.models.persistence import load_artifact_file

        matches = [m for m in self.metadata_store.list_models(limit=200) if m.model_id == model_id]
        if not matches:
            raise KeyError(f"Model '{model_id}' not found in registry.")
        meta = matches[0]
        if not meta.artifact_path:
            raise ValueError(f"Model '{model_id}' has no persisted artifact path.")
        model, calibrator = load_artifact_file(Path(meta.artifact_path), expected_sha256=meta.artifact_sha256)
        return model, calibrator, meta
