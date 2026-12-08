# MODEL CARD — ApexQuant Quantitative Models & Regime Detectors

## 1. Intended Use & Scope
The models implemented in `indian_equity_agent/models/` and `indian_equity_agent/regimes/` are **quantitative research estimators** intended for exploratory hypothesis evaluation net of friction in Indian equity daily/intraday bar datasets. They are **not** certified standalone autonomous capital allocators.

---

## 2. Implemented Model Families (`models/__init__.py`)

| Model Class | Family | Purpose | Key Assumptions |
| :--- | :--- | :--- | :--- |
| `HistoricalMeanBaseline` | Regression Baseline | Predicts constant training mean $y$ | Required floor benchmark for regression experiments |
| `MajorityClassBaseline` | Classification Baseline | Predicts empirical class base rate $P(y=1)$ | Required floor benchmark for binary classification & log-loss comparisons |
| `RidgeLinearModel` | Penalized OLS | Interpretable linear factor model with $L_2$ ridge shrinkage ($\alpha$) | Linearity of standardized causal features; no collinearity explosion |
| `LogisticRegressionModel` | Generalized Linear Model | Binary directional classification with $L_2$ penalty | Monotonic log-odds relationship |
| `GradientBoostedClassifier` | Additive Decision Stumps | Captures shallow non-linear threshold interactions via log-loss boosting | Stationary interaction structure between train and test folds |
| `RandomForestStumpsClassifier` | Bagged Ensemble | Bootstrap-aggregated random-feature stumps reducing variance | Sensitive to non-stationary regime shifts |
| `PlattProbabilityCalibrator` | Post-hoc Calibrator | Maps raw logits to calibrated probabilities on validation slice | Monotonic logit distortion; requires held-out validation samples ($\ge 20$) |

---

## 3. Chronological Regime Models (`regimes/__init__.py`)

1. **Bayesian Quantile Regime Classifier**: Uses strictly backward rolling volatility quantiles (33rd/75th/95th percentiles), trend slope, and volume z-scores to emit smoothed regime probabilities. Zero future observations used.
2. **Diagonal Gaussian Mixture Model (EM)**: Clusters standardized volatility/return states unsupervised on a chronological training window.
3. **1D Gaussian HMM (Baum-Welch + Causal Forward Filter)**: Fits state transitions on historical training returns/volatility, then runs **strict Forward recursion $P(S_t \mid x_{1:t})$** at evaluation time rather than bidirectional Viterbi/Baum-Welch smoothing (`gamma`), preventing look-ahead leakage.
4. **K-Means Regime Clustering**: Seeded deterministic standardization & clustering baseline.

---

## 4. Evaluation, Attribution & Drift Metrics (`models/evaluation.py`)

- **Discrimination**: Accuracy, Precision, Recall, F1, Exact Rank ROC-AUC, Trapezoidal PR-AUC.
- **Calibration**: Brier Score, Log Loss, Expected Calibration Error (ECE across 10 probability bins), and reliability coordinates.
- **Attribution**: Validation-set Permutation Feature Importance (measures out-of-sample Log Loss / RMSE degradation per shuffled feature).
- **Drift Detection**: Population Stability Index (PSI; threshold $>0.25$ indicates major shift) and Two-Sample Kolmogorov-Smirnov test.

---

## 5. Known Failure Modes & Non-Guarantees
- Financial signal-to-noise ratios in daily equities are typically very low ($R^2 \approx 0$ out of sample is common); synthetic test benchmarks pass discrimination checks because signal is injected deliberately in tests, whereas real NSE data frequently produces negative or flat benchmark-relative results.
- Calibrated probabilities remain sensitive to structural macro breaks (e.g., RBI rate surprises, election shocks, regulatory changes).
- LLM outputs from `GeminiMarketAnalyst` represent unstructured semantic priors mapped to Pydantic JSON schemas—never calibrated empirical probabilities.
