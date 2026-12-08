"""Formal Quantitative Hypothesis Execution Engine decoupled from HTTP transport."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from indian_equity_agent.models import (
    BaseQuantModel,
    MajorityClassBaseline,
    QuantModelRegistry,
)
from indian_equity_agent.research.experiments import ExperimentTracker
from indian_equity_agent.research.statistics import StatisticalResearchEngine

from ..core.schemas import EpistemicStatus, ExperimentRecord, HypothesisSpec
from .validation import ChronologicalSplitter


class QuantitativeHypothesisRunner:
    """Executes an end-to-end chronological quantitative hypothesis study and logs ExperimentRecord."""

    def __init__(
        self,
        stats_engine: Optional[StatisticalResearchEngine] = None,
        model_registry: Optional[QuantModelRegistry] = None,
        experiment_tracker: Optional[ExperimentTracker] = None,
    ):
        self.stats = stats_engine or StatisticalResearchEngine()
        self.registry = model_registry or QuantModelRegistry()
        self.tracker = experiment_tracker or ExperimentTracker()

    def evaluate(
        self,
        spec: HypothesisSpec,
        feat_df: pd.DataFrame,
        feature_cols: List[str],
        model: BaseQuantModel,
        horizon_bars: int = 5,
        dataset_version: str = "unspecified",
        feature_version: str = "quant-features-v2.0",
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Runs statistical OLS-HAC + chronological baseline comparison + Bayesian update."""
        fwd_ret = (feat_df["close"].shift(-horizon_bars) / feat_df["close"]) - 1.0
        target_bin = (fwd_ret > 0.0).astype(int)

        valid = feat_df[feature_cols].notna().all(axis=1) & fwd_ret.notna()
        X_all = feat_df.loc[valid, feature_cols]
        y_bin = target_bin.loc[valid]
        y_ret = fwd_ret.loc[valid]
        if len(X_all) < 50:
            raise ValueError(f"Insufficient aligned rows ({len(X_all)} < 50) after warmup.")

        tr_sl, va_sl, te_sl = ChronologicalSplitter.train_val_test_split(
            len(X_all), 0.55, 0.25, purge_gap=horizon_bars
        )
        X_tr, y_tr = X_all.iloc[tr_sl], y_bin.iloc[tr_sl]
        X_eval, y_eval = X_all.iloc[va_sl.start : te_sl.stop], y_bin.iloc[va_sl.start : te_sl.stop]
        y_ret_eval = y_ret.iloc[va_sl.start : te_sl.stop].to_numpy()
        if len(X_tr) < 20 or len(X_eval) < 15:
            raise ValueError("Insufficient observations in train/eval split after purge gap.")

        # 1. Statistical inference with Newey-West HAC for overlapping horizons > 1
        ols_res = self.stats.ols_regression(
            y=y_ret.iloc[tr_sl].to_numpy(),
            X=X_tr,
            hac_lags=max(1, horizon_bars - 1) if horizon_bars > 1 else None,
        )
        pvals = [float(c["p_value"]) for c in ols_res.get("coefficients", [])[1:]]
        mt_res = self.stats.multiple_testing_correction(pvals, method="benjamini_hochberg", alpha=spec.alpha)

        # 2. Out-of-sample model evaluation vs baseline
        baseline = MajorityClassBaseline(seed=seed)
        model_meta, calibrator = self.registry.train_and_evaluate_chronological(
            model=model,
            baseline_model=baseline,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_eval,
            y_val=y_eval,
            dataset_version=dataset_version,
            feature_version=feature_version,
            training_period=f"{X_tr.index[0].date()}..{X_tr.index[-1].date()}",
            validation_period=f"{X_eval.index[0].date()}..{X_eval.index[-1].date()}",
        )

        raw_p = model.predict_raw(X_eval)
        cal_p = calibrator.transform(raw_p) if calibrator else raw_p
        mask_pos = cal_p >= 0.5
        cond_res = self.stats.conditional_return_analysis(
            returns=y_ret_eval,
            condition_mask=mask_pos,
            condition_name=f"{model.model_family}_P>=0.5",
        )
        hits = int(np.sum(y_eval.to_numpy()[mask_pos] == 1)) if bool(np.any(mask_pos)) else 0
        trials = int(np.sum(mask_pos))
        bayes_hit = self.stats.bayesian_beta_binomial(successes=hits, trials=trials, seed=seed)

        exp: ExperimentRecord = self.tracker.record_experiment(
            experiment_name=f"{model.model_family}_h{horizon_bars}",
            research_hypothesis=spec.research_question,
            dataset_version=dataset_version,
            feature_version=feature_version,
            model_version=model_meta.model_id,
            training_period=model_meta.training_period,
            validation_period=model_meta.validation_period,
            test_period="chronological_holdout_evaluated",
            random_seed=seed,
            configuration={"horizon_bars": horizon_bars, "features": feature_cols, "spec": spec.model_dump()},
            metrics=model_meta.metrics,
            results_summary=(
                f"OOS ROC-AUC={model_meta.metrics.get('roc_auc', 0.5):.3f} vs baseline="
                f"{model_meta.metrics.get('baseline_roc_auc', 0.5):.3f}; "
                f"FDR-rejected features={sum(1 for r in mt_res.get('rejected', []) if r)}/{len(pvals)}."
            ),
            limitations=[
                "Overlapping multi-bar returns introduce serial correlation handled via Newey-West HAC.",
                "Positive or negative statistical associations never constitute causal proof.",
            ],
            epistemic_status=EpistemicStatus.STATISTICAL_ASSOCIATION,
        )

        return {
            "experiment": exp,
            "model_metadata": model_meta,
            "ols_regression": ols_res,
            "multiple_testing": mt_res,
            "conditional_returns": cond_res,
            "bayesian_hit_rate": bayes_hit,
            "calibrated_probs": cal_p,
        }
