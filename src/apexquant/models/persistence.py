"""Tamper-evident JSON model artifact serialization & deterministic reload (zero pickle risk)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from indian_equity_agent.models import (
    BaseQuantModel,
    GradientBoostedClassifier,
    HistoricalMeanBaseline,
    LogisticRegressionModel,
    MajorityClassBaseline,
    PlattProbabilityCalibrator,
    RandomForestStumpsClassifier,
    RidgeLinearModel,
    _DecisionStump,
)

from ..core.exceptions import ResearchIntegrityError
from ..core.versioning import hash_file


def _encode_stumps(stumps: List[_DecisionStump]) -> List[Dict[str, Any]]:
    return [
        {
            "feature_idx": int(s.feature_idx),
            "threshold": float(s.threshold),
            "left_val": float(s.left_val),
            "right_val": float(s.right_val),
        }
        for s in stumps
    ]


def _decode_stumps(items: List[Dict[str, Any]]) -> List[_DecisionStump]:
    out: List[_DecisionStump] = []
    for item in items:
        s = _DecisionStump()
        s.feature_idx = int(item["feature_idx"])
        s.threshold = float(item["threshold"])
        s.left_val = float(item["left_val"])
        s.right_val = float(item["right_val"])
        out.append(s)
    return out


def serialize_model_bundle(
    model: BaseQuantModel,
    calibrator: Optional[PlattProbabilityCalibrator] = None,
) -> Dict[str, Any]:
    """Serializes pure-NumPy model parameters, normalization statistics, and Platt calibrator cleanly."""
    payload: Dict[str, Any] = {
        "model_class": model.__class__.__name__,
        "model_name": model.model_name,
        "model_family": model.model_family,
        "task_type": model.task_type,
        "seed": int(model.seed),
        "feature_names": list(model.feature_names),
        "is_fitted": bool(model.is_fitted),
        "prep": {
            "col_medians": [float(x) for x in getattr(model, "_col_medians", [])],
            "mean": [float(x) for x in getattr(model, "_mean", [])],
            "std": [float(x) for x in getattr(model, "_std", [])],
        },
        "params": {},
        "calibrator": None,
    }

    if isinstance(model, HistoricalMeanBaseline):
        payload["params"] = {"mean_y": float(model.mean_y)}
    elif isinstance(model, MajorityClassBaseline):
        payload["params"] = {"base_rate": float(model.base_rate)}
    elif isinstance(model, RidgeLinearModel):
        payload["params"] = {
            "l2_alpha": float(model.l2_alpha),
            "bias": float(model.bias),
            "weights": [float(x) for x in model.weights],
        }
    elif isinstance(model, LogisticRegressionModel):
        payload["params"] = {
            "l2_alpha": float(model.l2_alpha),
            "lr": float(model.lr),
            "n_iter": int(model.n_iter),
            "bias": float(model.bias),
            "weights": [float(x) for x in model.weights],
        }
    elif isinstance(model, GradientBoostedClassifier):
        payload["params"] = {
            "n_estimators": int(model.n_estimators),
            "learning_rate": float(model.learning_rate),
            "subsample_features": float(model.subsample_features),
            "init_logit": float(model.init_logit),
            "stumps": _encode_stumps(model.stumps),
        }
    elif isinstance(model, RandomForestStumpsClassifier):
        payload["params"] = {
            "n_estimators": int(model.n_estimators),
            "max_features_ratio": float(model.max_features_ratio),
            "stumps": _encode_stumps(model.stumps),
        }
    else:
        raise TypeError(f"JSON serialization unsupported for custom model class '{model.__class__.__name__}'")

    if calibrator is not None and calibrator.is_fitted:
        payload["calibrator"] = {"a": float(calibrator.a), "b": float(calibrator.b)}

    return payload


def deserialize_model_bundle(payload: Dict[str, Any]) -> Tuple[BaseQuantModel, Optional[PlattProbabilityCalibrator]]:
    """Reconstructs exact fitted BaseQuantModel and optional calibrator from JSON bundle."""
    cls_name = payload["model_class"]
    seed = int(payload.get("seed", 42))
    params = payload.get("params", {})

    model: BaseQuantModel
    if cls_name == "HistoricalMeanBaseline":
        m = HistoricalMeanBaseline(seed=seed)
        m.mean_y = float(params["mean_y"])
        model = m
    elif cls_name == "MajorityClassBaseline":
        m2 = MajorityClassBaseline(seed=seed)
        m2.base_rate = float(params["base_rate"])
        model = m2
    elif cls_name == "RidgeLinearModel":
        m3 = RidgeLinearModel(l2_alpha=float(params["l2_alpha"]), seed=seed)
        m3.bias = float(params["bias"])
        m3.weights = np.asarray(params["weights"], dtype=float)
        model = m3
    elif cls_name == "LogisticRegressionModel":
        m4 = LogisticRegressionModel(
            l2_alpha=float(params["l2_alpha"]),
            lr=float(params["lr"]),
            n_iter=int(params["n_iter"]),
            seed=seed,
        )
        m4.bias = float(params["bias"])
        m4.weights = np.asarray(params["weights"], dtype=float)
        model = m4
    elif cls_name == "GradientBoostedClassifier":
        m5 = GradientBoostedClassifier(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            subsample_features=float(params["subsample_features"]),
            seed=seed,
        )
        m5.init_logit = float(params["init_logit"])
        m5.stumps = _decode_stumps(params["stumps"])
        model = m5
    elif cls_name == "RandomForestStumpsClassifier":
        m6 = RandomForestStumpsClassifier(
            n_estimators=int(params["n_estimators"]),
            max_features_ratio=float(params["max_features_ratio"]),
            seed=seed,
        )
        m6.stumps = _decode_stumps(params["stumps"])
        model = m6
    else:
        raise ValueError(f"Unknown serialized model class '{cls_name}'")

    model.feature_names = list(payload.get("feature_names", []))
    model.is_fitted = bool(payload.get("is_fitted", True))
    prep = payload.get("prep", {})
    if prep.get("mean"):
        model._col_medians = np.asarray(prep["col_medians"], dtype=float)  # type: ignore[attr-defined]
        model._mean = np.asarray(prep["mean"], dtype=float)  # type: ignore[attr-defined]
        model._std = np.asarray(prep["std"], dtype=float)  # type: ignore[attr-defined]

    calibrator: Optional[PlattProbabilityCalibrator] = None
    cal_data = payload.get("calibrator")
    if isinstance(cal_data, dict):
        calibrator = PlattProbabilityCalibrator()
        calibrator.a = float(cal_data["a"])
        calibrator.b = float(cal_data["b"])
        calibrator.is_fitted = True

    return model, calibrator


def save_artifact_file(
    artifact_path: Path,
    model: BaseQuantModel,
    calibrator: Optional[PlattProbabilityCalibrator] = None,
) -> str:
    """Writes tamper-evident JSON weights and returns SHA-256 digest."""
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = serialize_model_bundle(model, calibrator)
    artifact_path.write_text(json.dumps(bundle, indent=2, sort_keys=True), encoding="utf-8")
    return hash_file(artifact_path)


def load_artifact_file(
    artifact_path: Path,
    expected_sha256: Optional[str] = None,
) -> Tuple[BaseQuantModel, Optional[PlattProbabilityCalibrator]]:
    """Loads artifact after verifying SHA-256 integrity checksum."""
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact missing at {artifact_path}")
    if expected_sha256:
        actual = hash_file(artifact_path)
        if actual != expected_sha256:
            raise ResearchIntegrityError(
                f"SHA-256 mismatch on model artifact {artifact_path.name}: expected {expected_sha256}, got {actual}"
            )
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    return deserialize_model_bundle(payload)
