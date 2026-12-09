# MODEL EVALUATION REPORT — ApexQuant NSE

**Evaluated Systems:** Baseline & ML classifiers (`indian_equity_agent/models/`), Regime estimators (`indian_equity_agent/regimes/`), & TAMPER-EVIDENT Artifact Persistence (`src/apexquant/models/`)  
**Evaluation Standard:** Strictly chronological purged train / calibration / test separation; baselines evaluated identically alongside ML ensembles; negative empirical findings preserved transparently.

---

## 1. Chronological Evaluation Architecture & Audit Fixes

1. **Purge Gap & Non-Random Splits**: All model evaluations enforce strict chronological ordering (`ChronologicalSplitter.purged_walk_forward_splits` / `train_val_test_split`) with `purge_gap >= horizon_bars` separating training targets from validation/test periods.
2. **Holdout Platt Calibration Fix (`FIX-01`)**: `QuantModelRegistry.train_and_evaluate_chronological` previously fit `PlattProbabilityCalibrator` on `X_val[:half]` while scoring metrics on ALL `X_val`. Now:
   - `PlattProbabilityCalibrator` fits strictly on `raw_val_pred[:half]`.
   - Final calibrated classification metrics (`roc_auc`, `pr_auc`, `brier_score`, `log_loss`, `ece`) and validation permutation feature importances evaluate strictly on the disjoint holdout half `[half:]` (`eval_sample_count = len(X_val) - half`), with `raw_full_val_roc_auc` logged separately.
3. **Artifact Integrity (`persistence.py`)**: All pure-NumPy model weights, standardization statistics, decision stumps, and Platt parameters serialize deterministically to JSON guarded by SHA-256 checksums (`zero pickle deserialization`). Reloading produces `max_abs_diff == 0.0` predictions (`test_model_registry_saves_and_reloads_exact_predictions_and_detects_tamper`).

---

## 2. Empirical Baseline vs ML Comparison (`OBSERVED_MARKET_DATA`, 2020–2026)

From the executed flagship study [`RESEARCH_STUDY.md`](RESEARCH_STUDY.md) on real daily NSE large-cap equities (`HDFCBANK.NS`, `ICICIBANK.NS`, `INFY.NS`, `RELIANCE.NS`, `TCS.NS`, out-of-sample test `n = 2,930` rows after 50% train, 5d purge gap, 15% Platt calibration, 5d purge gap):

| Model | OOS ROC-AUC | OOS Log Loss | OOS Brier | OOS ECE | Low-Vol AUC (`n=2,855`) | High-Vol AUC (`n=75`) | beats `MajorityClass`? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`MajorityClassBaseline`** | **0.5000** | **0.6999** | **0.2534** | **0.0593** | **0.5000** | 0.5000 | Benchmark Floor |
| `LogisticL2` (+ Platt) | 0.4976 | 0.7047 | 0.2557 | 0.0756 | 0.4970 | 0.5270 | **No** (`-0.0024` AUC, worse Log Loss) |
| `RandomForest` (Stumps + Platt) | 0.4774 | 0.7040 | 0.2554 | 0.0696 | 0.4805 | **0.5363** | **No** (`-0.0226` AUC, worse Log Loss) |
| `GradientBoost` (Stumps + Platt) | 0.4798 | 0.7043 | 0.2555 | 0.0737 | 0.4829 | 0.5336 | **No** (`-0.0202` AUC, worse Log Loss) |

### Walk-Forward Sensitivity Summary (`purge_gap = 5` bars)
- Across `3-fold` and `5-fold` purged expanding walk-forward splits (`2022–2026`), `MajorityClassBaseline` achieves lower or equal Log Loss than BOTH `LogisticL2` and `GradientBoost` in **`6 of 8` out-of-sample fold windows**.
- Synthetic sanity benchmarks (`test_apexquant_phase4.py`, `test_phase4_intelligence.py`) pass `ROC-AUC > 0.75` ONLY because an explicit synthetic logistic signal `1.6 * f_mom - 0.8 * f_vol` is injected—confirming implementation correctness (`SklearnHistogramGBMClassifier`, `LogisticRegressionModel`, `GradientBoostedClassifier`, `RandomForestStumpsClassifier`) while **real NSE daily 5-day return prediction fails to beat random/base-rate probability floors**.

---

## 3. Calibration, Feature Shift & Regime Conclusions

- **Root Cause of OOS Model Underperformance**: `11 of 12` technical & volatility features shifted distributionally (`BH FDR < 0.05`) between `2020–2023` (high COVID volatility & lower rupee turnover) and `2023–2026` (`PSI > 0.37` on realized/Parkinson/Garman-Klass/rolling-60 vol & `1.079` on `amihud_illiq_20`). Fitting un-adapted models over raw volatility/liquidity scales induces miscalibrated out-of-sample shifts (`ECE 0.070–0.076` vs `MajorityClass` `0.0593`).
- **Actionable Recommendation**: Do **not** deploy `LogisticL2`, `RandomForest`, or `GradientBoost` daily directional classifiers for live capital allocation based on current features. Only deploy HMM/quantile volatility regime estimation as a deterministic risk/position-sizing signal, and normalize volatility/illiquidity features causally relative to trailing expanding windows before re-testing directional hypotheses.
