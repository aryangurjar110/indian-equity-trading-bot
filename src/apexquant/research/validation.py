"""Chronological validation, purged walk-forward splitting, and causal invariance checks."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


class ChronologicalSplitter:
    """Chronological train/validation/test and purged/embargoed walk-forward splits."""

    @staticmethod
    def train_val_test_split(
        n_rows: int,
        train_frac: float = 0.6,
        val_frac: float = 0.2,
        purge_gap: int = 5,
    ) -> Tuple[slice, slice, slice]:
        t1 = max(1, int(n_rows * train_frac))
        v0 = min(n_rows - 1, t1 + purge_gap)
        v1 = min(n_rows - 1, v0 + max(1, int(n_rows * val_frac)))
        te0 = min(n_rows, v1 + purge_gap)
        return slice(0, t1), slice(v0, v1), slice(te0, n_rows)

    @staticmethod
    def purged_walk_forward_splits(
        n_rows: int,
        n_folds: int = 4,
        train_min: int = 80,
        purge_gap: int = 5,
        embargo_gap: int = 5,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generates expanding walk-forward indices respecting purge and embargo boundaries."""
        if n_rows <= train_min + purge_gap + n_folds:
            return []
        test_span = max(10, (n_rows - train_min - purge_gap) // n_folds)
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for f in range(n_folds):
            test_start = train_min + f * test_span
            test_end = min(n_rows, test_start + test_span)
            train_end = max(0, test_start - purge_gap)
            if train_end < 20 or test_end <= test_start:
                continue
            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)
            splits.append((train_idx, test_idx))
        return splits

    @staticmethod
    def purged_date_walk_forward_splits(
        dates: Sequence[Any],
        n_folds: int = 4,
        train_min_dates: int = 80,
        purge_dates: int = 5,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Date-level purged expanding walk-forward splits for multi-symbol panels.

        Splits strictly by unique chronological dates so simultaneous multi-stock rows
        never compress a forward-horizon purge gap below `purge_dates` trading sessions.
        """
        date_idx = pd.Index(dates)
        unique_dates = date_idx.unique().sort_values()
        n_dates = len(unique_dates)
        if n_dates <= train_min_dates + purge_dates + n_folds:
            return []

        date_splits = ChronologicalSplitter.purged_walk_forward_splits(
            n_rows=n_dates,
            n_folds=n_folds,
            train_min=train_min_dates,
            purge_gap=purge_dates,
        )
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        for tr_d_idx, te_d_idx in date_splits:
            tr_mask = date_idx.isin(unique_dates[tr_d_idx])
            te_mask = date_idx.isin(unique_dates[te_d_idx])
            tr_pos = np.flatnonzero(tr_mask)
            te_pos = np.flatnonzero(te_mask)
            if len(tr_pos) >= 20 and len(te_pos) >= 5:
                out.append((tr_pos, te_pos))
        return out


def verify_causal_feature_invariance(
    feature_fn: Callable[[pd.DataFrame], pd.DataFrame],
    df: pd.DataFrame,
    cutoff_fracs: Tuple[float, ...] = (0.5, 0.75),
    atol: float = 1e-10,
) -> Dict[str, Any]:
    """Tests whether truncating future bars > k alters any computed feature row <= k."""
    if df.empty or len(df) < 10:
        return {"passed": False, "reason": "Insufficient bars for causality audit", "violations": []}

    full_feat = feature_fn(df)
    numeric_cols = [c for c in full_feat.columns if pd.api.types.is_numeric_dtype(full_feat[c])]
    violations: List[str] = []

    for frac in cutoff_fracs:
        k = max(5, min(len(df) - 1, int(len(df) * frac)))
        prefix_feat = feature_fn(df.iloc[:k])
        for col in numeric_cols:
            if col not in prefix_feat.columns:
                continue
            a = full_feat[col].iloc[:k].to_numpy(dtype=float)
            b = prefix_feat[col].iloc[:k].to_numpy(dtype=float)
            mask = np.isfinite(a) & np.isfinite(b)
            if bool(np.any(np.isnan(a) != np.isnan(b))):
                violations.append(f"{col}@{k}: NaN mask shifted when future bars added")
                continue
            if bool(np.any(mask)):
                diff = float(np.max(np.abs(a[mask] - b[mask])))
                if diff > atol:
                    violations.append(f"{col}@{k}: max_abs_diff={diff:.3e} > {atol:.1e}")

    return {
        "passed": len(violations) == 0,
        "columns_checked": len(numeric_cols),
        "cutoffs_checked": list(cutoff_fracs),
        "violations": violations,
    }
