"""Example 02: Data Quality Audit, Prefix-Causal Feature Check, & Purged Walk-Forward Baseline Comparison.

Loads `datasets/sample_nse_synthetic_ohlcv.csv` (SAMPLE_SYNTHETIC_DATA), verifies OHLCV structural
invariants, runs causal prefix-truncation invariance checks on FeatureRegistry, and compares L2 Logistic
Regression against MajorityClassBaseline across purged expanding walk-forward folds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from apexquant.data.validation import audit_ohlcv_dataframe
from apexquant.features import FeatureRegistry
from apexquant.research.validation import ChronologicalSplitter, verify_causal_feature_invariance
from indian_equity_agent.models import LogisticRegressionModel, MajorityClassBaseline
from indian_equity_agent.models.evaluation import ModelEvaluator


def main() -> None:
    csv_path = _ROOT / "datasets" / "sample_nse_synthetic_ohlcv.csv"
    df_all = pd.read_csv(csv_path)
    df = df_all[df_all["symbol"] == "RELIANCE.NS"].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()

    clean_df, quality = audit_ohlcv_dataframe(
        symbol="RELIANCE.NS",
        df=df,
        provider="sample_synthetic_csv",
        dataset_version="sample_nse_synthetic_v1",
    )

    registry = FeatureRegistry()
    invariance = verify_causal_feature_invariance(
        feature_fn=registry.compute_market_features,
        df=clean_df,
        cutoff_fracs=(0.45, 0.72),
    )

    feats = registry.build_feature_matrix(clean_df)
    feats["target_up"] = (clean_df["close"].shift(-5) > clean_df["close"]).astype(float)
    fcols = ["ret_1", "ret_5", "ret_20", "realized_vol_20", "drawdown_20"]
    aligned = feats[fcols + ["target_up"]].dropna()

    folds = ChronologicalSplitter.purged_walk_forward_splits(
        n_rows=len(aligned),
        n_folds=3,
        train_min=120,
        purge_gap=6,
        embargo_gap=5,
    )

    fold_summaries = []
    for idx, (tr_idx, te_idx) in enumerate(folds, start=1):
        train_df = aligned.iloc[tr_idx]
        test_df = aligned.iloc[te_idx]

        cand = LogisticRegressionModel(seed=42)
        base = MajorityClassBaseline()
        cand.fit(train_df[fcols], train_df["target_up"])
        base.fit(train_df[fcols], train_df["target_up"])

        y_test = test_df["target_up"].to_numpy()
        c_eval = ModelEvaluator.classification_metrics(y_test, cand.predict_raw(test_df[fcols]))
        b_eval = ModelEvaluator.classification_metrics(y_test, base.predict_raw(test_df[fcols]))
        fold_summaries.append(
            {
                "fold": idx,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "candidate_log_loss": c_eval["log_loss"],
                "baseline_log_loss": b_eval["log_loss"],
                "candidate_roc_auc": c_eval["roc_auc"],
            }
        )

    print(
        json.dumps(
            {
                "epistemic_status": "SAMPLE_SYNTHETIC_DATA",
                "quality_rows": quality.row_count,
                "ohlc_violations": quality.invalid_ohlc_count,
                "prefix_causality_passed": bool(invariance.get("passed", False)),
                "walk_forward_folds": fold_summaries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
