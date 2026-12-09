# RESEARCH METHODOLOGY

ApexQuant applies formal empirical research discipline to financial data exploration, econometric hypothesis testing, regime estimation, and strategy validation.

---

## 1. Epistemic Classification Standard

Every quantitative output in ApexQuant carries an explicit `EpistemicStatus`:

| Classification | Definition | Prohibited Misinterpretation |
| :--- | :--- | :--- |
| `OBSERVED_MARKET_DATA` | Direct historical OHLCV (`yfinance`) or verified exchange filings | Still subject to vendor survivorship & corporate action dividend caveats |
| `STATISTICAL_ASSOCIATION` | Correlation, conditional return difference, PSI shift, or event-window CAR | **Never presented as proof of causation** |
| `MODEL_ESTIMATE` | Uncalibrated or Platt-calibrated score emitted by a fitted model | **Never interpreted as a guaranteed market outcome** |
| `RESEARCH_HYPOTHESIS` | Formal testable `HypothesisSpec` ($H_0$ vs $H_1$) | Provisional until replicated out-of-sample |
| `HISTORICAL_SIMULATION` | Backtest equity curve, drawdown, and Sharpe net of statutory friction | **Never described as evidence of future profitability or live returns** |
| `SAMPLE_SYNTHETIC_DATA` | Deterministic seeded geometric random walk / synthetic regression test series | **Strictly sandbox/offline testing only — never presented as observed market data** |

---

## 2. Statistical Hypothesis Testing Protocol

Implemented in `indian_equity_agent/research/statistics.py` and verified numerically against `scipy.stats` and `statsmodels`:
- **Parametric & Non-Parametric Comparisons**: One-sample Student $t$-test, Welch unequal-variance two-sample $t$-test (Hedges' $g$ + 95% CI), tie-corrected Mann-Whitney $U$ test, and jarque-Bera / skewness / excess kurtosis summaries.
- **Serial Dependence & Resampling**: Ljung-Box $Q$ autocorrelation test, seeded IID and **circular-block bootstrap** (`block_size >= 1`) preserving local overlapping-return autocorrelation, plus **Newey-West (Bartlett kernel) HAC** and **MacKinnon-White HC3** robust OLS standard errors.
- **Stationarity & Cointegration**: Augmented Dickey-Fuller (`statsmodels.tsa.stattools.adfuller` MacKinnon response surfaces) and two-step Engle-Granger cointegration with residual mean-reversion half-life estimation.
- **Multiple-Hypothesis Correction**: Bonferroni, Holm-Bonferroni, and **Benjamini-Hochberg FDR** (`alpha = 0.05`) applied whenever scanning multiple features or pairs.
- **Bayesian Updating**: Conjugate Beta-Binomial and Normal-Normal posteriors.

---

## 3. Event Study & Regime Methods

- **Event Study (`indian_equity_agent/research/event_study.py`)**: OLS market model estimated strictly on pre-event window `[-90, -11]`, evaluated out-of-window `[-1, +5]` via Cross-Sectional $t$ and Boehmer-Musumeci-Poulsen (BMP) standardized $t$-tests.
- **Market Regimes (`indian_equity_agent/regimes/__init__.py`)**:
  - Chronological trailing-quantile regime classifier (`classify_series_chronological`).
  - Diagonal GMM + causal prediction (`fit_gmm_diagonal`, `predict_gmm_causal`).
  - 1D Gaussian HMM fit strictly on historical training slices (`fit_gaussian_hmm_forward`) and filtered causally forward $P(S_t \mid x_{1:t})$ via `filter_hmm_causal` (avoiding bidirectional Viterbi/Baum-Welch smoothing leakage).
  - Causal K-Means standardization & state assignment (`fit_kmeans_regimes`, `predict_kmeans_causal`, added in `3ce218a`).

---

## 4. Leakage Prevention, Disjoint Calibration & Reproducibility

1. **Zero Backward-Fill**: Indicators and features prohibit `.bfill()` and scale parameters only on training splits.
2. **Purged Chronological Splits (`ChronologicalSplitter`)**: Separates training targets from evaluation indices using `purge_gap >= horizon_bars`, preventing overlapping forward-return label leakage.
3. **Disjoint Out-of-Sample Platt Calibration (`3ce218a`)**: `PlattProbabilityCalibrator` is fit strictly on validation subset `[:half]`, while all post-calibration metrics (`ROC-AUC`, `PR-AUC`, `Brier`, `Log Loss`, `ECE`, and permutation feature importance) are scored strictly on held-out subset `[half:]` (`eval_sample_count = len(X_val) - half`).
4. **Isolated Simulation Accounting (`82ae04d`)**: `BacktestEngine.run()` executes strictly with in-memory `KillSwitch(persist=False)` so simulated losses never leak into or read from production `data/kill_switch_state.json`.
5. **Immutable Experiment Registry**: Positive, negative, and inconclusive experiments are recorded identically with dataset checksum, Git hash, seed, and metric comparisons against `MajorityClassBaseline` / `HistoricalMeanBaseline` (see [`RESEARCH_STUDY.md`](RESEARCH_STUDY.md)).
