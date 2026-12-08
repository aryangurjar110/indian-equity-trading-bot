# RESEARCH METHODOLOGY

ApexQuant applies formal empirical research discipline to financial data exploration and strategy validation.

---

## 1. Epistemic Classification Standard

Every quantitative output in ApexQuant carries an explicit `EpistemicStatus`:

| Classification | Definition | Prohibited Misinterpretation |
| :--- | :--- | :--- |
| `OBSERVED_MARKET_DATA` | Direct historical OHLCV or verified corporate filings | Not free from vendor survivorship or delayed reporting |
| `STATISTICAL_ASSOCIATION` | Correlation, conditional return diff, or event-window abnormal return | **Never presented as proof of causation** |
| `MODEL_ESTIMATE` | Uncalibrated or calibrated score predicted by a fitted model | **Never interpreted as a guaranteed outcome** |
| `RESEARCH_HYPOTHESIS` | Formal testable `HypothesisSpec` ($H_0$ vs $H_1$) | Provisional until surviving out-of-sample replication |
| `HISTORICAL_SIMULATION` | Backtest equity curve, drawdown, and Sharpe net of estimated friction | **Never described as proof of future profitability** |

---

## 2. Statistical Hypothesis Testing Protocol

Every hypothesis evaluation implemented in `research/statistics.py` specifies and records:
1. Research question, null hypothesis ($H_0$), and alternative hypothesis ($H_1$).
2. Dataset definition, measurement window, and feature definitions.
3. Sample size ($n$), test statistic, exact/approximate $p$-value, effect size (Pearson $r$, Cohen's $d$, Hedges' $g$, or CAAR), and confidence interval.
4. Explicit statistical assumptions (e.g., finite variance, weak serial dependence) and finite-sample warnings when $n < 30$.

### Parametric, Non-Parametric, and Resampling Toolkit
- **Means & Differences**: One-sample Student $t$-test, Welch unequal-variance two-sample $t$-test, tie-corrected Mann-Whitney $U$ test.
- **Bootstrap Uncertainty**: Seeded IID and circular-block bootstrap (`block_size >= 1`) preserving short-horizon serial dependence in financial return series.
- **Regression**: OLS linear regression using MacKinnon-White **HC3** heteroskedasticity-consistent covariance estimates.
- **Time-Series & Pair Studies**: Ljung-Box autocorrelation test, Augmented Dickey-Fuller ($\Delta y_t = \alpha + \gamma y_{t-1} + \dots$), and Engle-Granger two-step cointegration with residual half-life estimation ($-\ln 2 / \ln(1 + \gamma)$).
- **Multiple-Testing Control**: Bonferroni, step-down Holm-Bonferroni, and Benjamini-Hochberg False Discovery Rate (FDR) adjustment when testing multiple indicators, lags, or stocks simultaneously.
- **Bayesian Inference**: Conjugate Beta-Binomial (for event/trade hit rates) and Normal-Normal (for mean return shrinkage under informative priors).

---

## 3. Event Study Methodology

Implemented in `research/event_study.py` following Campbell-Lo-MacKinlay conventions:
- **Pre-Event Estimation Window** (default `[-90, -11]` bars): Estimates OLS market model $R_{i,t} = \alpha_i + \beta_i R_{m,t} + \varepsilon_{i,t}$ strictly prior to the event window to eliminate estimation contamination.
- **Event Window** (default `[-1, +5]` bars): Measures abnormal returns $AR_{i,t} = R_{i,t} - (\hat{\alpha}_i + \hat{\beta}_i R_{m,t})$, $CAR_i$, and Standardized $CAR_i$.
- **Significance**: Evaluates both Cross-Sectional $t$-test and Boehmer-Musumeci-Poulsen (BMP) standardized $t$-test while warning on cross-event clustering and gross-of-cost caveats.

---

## 4. Chronological Splits, Leakage Prevention & Calibration

1. **Zero Backward-Fill**: Indicators (`indicators/technical.py`, `features/`) strictly prohibit `.bfill()`. Causal equivalence is enforced by regression tests (`test_causal_feature_slicing_equivalence`).
2. **Chronological Train / Val / Test & Purge Gaps**: `ChronologicalSplitter` enforces monotonic time splits with configurable `purge_gap` bars between training targets and validation/test start timestamps to block overlapping forward-horizon label leakage.
3. **Calibration Separation**: Probability calibrators (`PlattProbabilityCalibrator`) are fit strictly on holdout validation scores (`first half of val`) and evaluated out-of-sample, audited with Brier Score, Log Loss, ECE, and 10-bin reliability diagrams.
4. **Baseline Benchmarking**: Models are always reported alongside simple baselines (`MajorityClassBaseline`, `HistoricalMeanBaseline`, and buy-and-hold benchmark curves). Negative and inconclusive outcomes are logged identically to positive runs in `ExperimentTracker`.
