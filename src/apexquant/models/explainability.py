"""Model explainability: Permutation importance and 1D Partial Dependence curves."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from indian_equity_agent.models import BaseQuantModel


def partial_dependence_1d(
    model: BaseQuantModel,
    X_ref: pd.DataFrame,
    feature_name: str,
    n_grid: int = 12,
) -> List[Dict[str, float]]:
    """Computes average model marginal prediction across quantile grid of a single feature."""
    if feature_name not in X_ref.columns or X_ref.empty:
        return []
    col = X_ref[feature_name].dropna().to_numpy(dtype=float)
    if len(col) == 0:
        return []
    grid = np.unique(np.quantile(col, np.linspace(0.05, 0.95, n_grid)))
    curve: List[Dict[str, float]] = []
    work = X_ref.copy()
    for val in grid:
        work[feature_name] = float(val)
        preds = model.predict_raw(work)
        curve.append({
            "feature_value": round(float(val), 6),
            "mean_prediction": round(float(np.mean(preds)), 6),
        })
    return curve
