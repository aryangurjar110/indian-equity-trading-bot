"""ApexQuant V2 Phase 4 Tests: Tamper-Evident Model Reload, Sklearn Wrapper, Partial Dependence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apexquant.core.exceptions import ResearchIntegrityError
from apexquant.models import SklearnHistogramGBMClassifier, partial_dependence_1d
from indian_equity_agent.models import (
    GradientBoostedClassifier,
    LogisticRegressionModel,
    MajorityClassBaseline,
    QuantModelRegistry,
)
from indian_equity_agent.storage import MetadataStore


def _synthetic_signal_dataset(seed: int = 42, n: int = 240):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "f_mom": rng.normal(0, 1, n),
        "f_vol": rng.uniform(0.1, 0.5, n),
        "f_noise": rng.normal(0, 1, n),
    })
    logits = 1.6 * X["f_mom"] - 0.8 * X["f_vol"]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = pd.Series((probs > 0.52).astype(int))
    return X.iloc[:150], y.iloc[:150], X.iloc[150:], y.iloc[150:]


def test_model_registry_saves_and_reloads_exact_predictions_and_detects_tamper(tmp_path):
    X_tr, y_tr, X_val, y_val = _synthetic_signal_dataset(seed=11)
    store = MetadataStore(db_path=tmp_path / "models_meta.db")
    registry = QuantModelRegistry(metadata_store=store, artifact_dir=tmp_path / "artifacts")

    for model in (LogisticRegressionModel(seed=11), GradientBoostedClassifier(seed=11)):
        meta, cal = registry.train_and_evaluate_chronological(
            model=model,
            baseline_model=MajorityClassBaseline(seed=11),
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_val,
            y_val=y_val,
            dataset_version="ds_signal_v1",
            feature_version="feat_v2",
            training_period="2024",
            validation_period="2025",
        )
        assert meta.artifact_path is not None and meta.artifact_sha256 is not None
        assert meta.metrics["roc_auc"] > 0.70

        raw_orig = model.predict_raw(X_val)
        cal_orig = cal.transform(raw_orig) if cal else raw_orig

        reloaded_model, reloaded_cal, _ = registry.load_model(meta.model_id)
        raw_reloaded = reloaded_model.predict_raw(X_val)
        cal_reloaded = reloaded_cal.transform(raw_reloaded) if reloaded_cal else raw_reloaded

        assert np.allclose(raw_orig, raw_reloaded, atol=1e-12)
        assert np.allclose(cal_orig, cal_reloaded, atol=1e-12)

        # Verify SHA-256 tamper protection
        Path(meta.artifact_path).write_text('{"tampered": true}', encoding="utf-8")
        with pytest.raises(ResearchIntegrityError):
            registry.load_model(meta.model_id)


def test_sklearn_gbm_and_partial_dependence(tmp_path):
    X_tr, y_tr, X_val, y_val = _synthetic_signal_dataset(seed=22)
    store = MetadataStore(db_path=tmp_path / "sk_meta.db")
    registry = QuantModelRegistry(metadata_store=store, artifact_dir=tmp_path / "sk_art")

    gbm = SklearnHistogramGBMClassifier(max_iter=50, max_depth=3, seed=22)
    meta, cal = registry.train_and_evaluate_chronological(
        model=gbm,
        baseline_model=MajorityClassBaseline(seed=22),
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_val,
        y_val=y_val,
        dataset_version="ds_signal_v1",
        feature_version="feat_v2",
        training_period="2024",
        validation_period="2025",
    )
    assert meta.metrics["roc_auc"] > 0.75
    assert cal is not None

    pdp = partial_dependence_1d(gbm, X_val, "f_mom", n_grid=8)
    assert len(pdp) >= 5
    # Strongly positive monotonic weight on f_mom -> highest quantile predicts higher probability than lowest
    assert pdp[-1]["mean_prediction"] > pdp[0]["mean_prediction"]
