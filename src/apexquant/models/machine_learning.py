"""Scikit-learn adapters (HistGradientBoosting, RandomForest, LogisticRegression) conforming to BaseQuantModel."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from indian_equity_agent.models import BaseQuantModel


class SklearnHistogramGBMClassifier(BaseQuantModel):
    """Depth-aware HistGradientBoosting classifier via scikit-learn with fallback guard."""

    def __init__(self, max_iter: int = 80, max_depth: int = 3, learning_rate: float = 0.08, seed: int = 42):
        super().__init__("SklearnHistGBMClassifier", "sklearn_hist_gbm", "classification", seed)
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self._estimator: Optional[object] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SklearnHistogramGBMClassifier":
        from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore

        Z = self._prepare_X(X, fit=True)
        yv = np.asarray(y, dtype=int)
        clf = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.seed,
        )
        clf.fit(Z, yv)
        self._estimator = clf
        self.is_fitted = True
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        if not self._estimator:
            raise RuntimeError("Model must be fitted before predict_raw.")
        Z = self._prepare_X(X, fit=False)
        probs = self._estimator.predict_proba(Z)[:, 1]  # type: ignore[attr-defined]
        return np.clip(np.asarray(probs, dtype=float), 1e-5, 1.0 - 1e-5)
