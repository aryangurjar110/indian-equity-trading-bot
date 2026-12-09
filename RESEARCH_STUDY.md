# Flagship Quantitative Research Study: Market Regime Detection and Statistical Feature Stability in Indian Equities

**Study ID:** `APEXQUANT_STUDY_01`  
**Epistemic Data Source:** `OBSERVED_MARKET_DATA` (Daily historical NSE OHLCV via Yahoo Finance)  
**Benchmark Index:** `^NSEI` (Nifty 50 Index)  
**Equity Universe:** `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`  
**Sample Period:** `2020-01-29` to `2026-11-23` (**8,435 aligned panel observations**, `seed=42`)  
**Reproducibility Script:** [`scripts/run_regime_feature_stability_study.py`](scripts/run_regime_feature_stability_study.py)  
**Configuration:** [`configs/regime_stability_study.json`](configs/regime_stability_study.json)  
**Raw Results Artifact:** [`reports/regime_feature_stability_results.json`](reports/regime_feature_stability_results.json)  

> **Core Empirical Finding (Honest Negative/Mixed Result):**  
> On real historical NSE large-cap daily equities (`2020–2026`), causal Hidden Markov regimes strongly separate future short-horizon volatility ($p = 0.000471$, Hedges' $g = 1.6303$), yet **11 of 12 quantitative features exhibit statistically significant distributional shift (BH FDR $\alpha = 0.05$)** between early (`2020–2023`) and late (`2023–2026`) samples. Consequently, out-of-sample 5-day directional classifiers (`LogisticL2` AUC `0.4976`, `RandomForest` AUC `0.4774`, `GradientBoost` AUC `0.4798`) **do not outperform** the simple `MajorityClassBaseline` (`Log Loss = 0.6999` vs `0.7040–0.7047`, `Brier = 0.2534` vs `0.2554–0.2557`), and a rule-based trend-following simulation returns `-2.78%` vs `+181.73%` buy-and-hold on `RELIANCE.NS` after statutory costs.

---

## 1. Research Questions & Experimental Design

1. **Q1:** Are market regimes statistically distinguishable (volatility & conditional returns)?
2. **Q2:** Do selected quantitative features remain statistically stable across market periods and regimes?
3. **Q3:** Does model predictive performance deteriorate or shift under market regime changes?
4. **Q4:** Are conclusions robust across different chronological purged walk-forward windows (`3` vs `5` folds)?
5. **Q5:** Do simple baselines perform similarly to complex tree-based machine learning models?

### Anti-Leakage Methodology
- **Causal Features (`QuantFeatureEngine` / `FeatureRegistry`)**: Every feature at date $t$ depends strictly on bars $\le t$; zero `.bfill()`, zero full-series mean/std scaling.
- **Causal Regime Inference (`fit_gaussian_hmm_forward` + `filter_hmm_causal`)**: A 2-state Gaussian HMM is fit solely on the first half of `^NSEI` log-returns (`n_train = 854` bars), and out-of-sample probabilities $P(\text{High-Vol} \mid r_{1:t})$ on the remaining `n_oos = 855` bars are evaluated via strict **Forward filtering** (no bidirectional Viterbi/Baum-Welch smoothing).
- **Purged Chronological Splits & OOS Calibration**: All splits insert `purge_gap = 5` trading bars equal to the 5-day forward return horizon `horizon_bars = 5`. Logistic Platt calibrators are fit strictly on a dedicated held-out calibration window (`15%` of dates) disjoint from both training (`50%`) and final test (`35%`, `n = 2,930` rows).

---

## 2. Empirical Results

### Q1. Are Market Regimes Statistically Distinguishable? (`STATISTICAL_ASSOCIATION`)

![Benchmark Timeline & Causal HMM High-Vol Probability](docs/figures/regime_timeline.svg)

Evaluating strictly out-of-sample `^NSEI` dates (`n_oos = 855` daily bars, `850` non-missing forward 5-day windows):
- **HMM Regime Parameters (fit on first half only):**
  - Low-Volatility State 0: $\mu = +0.000918$, $\sigma = 0.008882$, self-persistence $P_{00} = 0.9838$.
  - High-Volatility State 1: $\mu = -0.003317$, $\sigma = 0.033586$, self-persistence $P_{11} = 0.8545$.
- **Out-of-Sample Forward 5-Day Annualized Volatility Separation:**
  - High-Vol Regime ($n_A = 20$): Mean = `0.2180` (`21.80%` ann.)
  - Low-Vol Regime ($n_B = 830$): Mean = `0.1095` (`10.95%` ann.)
  - **Welch Two-Sample $t$-test:** $t = 4.2002$, $\text{df} = 19.3$, $p = 0.000471$, **Hedges' $g = 1.6303$** (95% CI: `[0.0545, 0.1625]`).
  - **Non-Parametric Mann-Whitney $U$:** $U = 2457.0$, $z = 5.3853$, $p < 10^{-6}$, rank-biserial $r = 0.704$.
- **Out-of-Sample Forward 5-Day Returns:**
  - High-Vol Regime mean return: `+0.024725` (block-bootstrap `block_size=5` 95% CI: `[+0.009201, +0.037136]`).
  - Low-Vol Regime mean return: `+0.001525` (block-bootstrap 95% CI: `[-0.000706, +0.003903]`).
  - Welch $t = 3.7268$, $p = 0.001389$, Hedges' $g = 1.2544$.

> **Q1 Statistical Limitations:** Only `2.34%` (`n_A = 20`) of `^NSEI` out-of-sample bars exceeded $P(\text{High-Vol}) \ge 0.5$ because the training window (`2020–2023`) included the extreme 2020 COVID volatility regime ($\sigma = 0.0336$), whereas the `2023–2026` test period experienced much milder index volatility peaks. Overlapping 5-day horizons introduce serial correlation not removed by unadjusted Welch $t$-tests; block bootstrapping (`block_size=5`) preserves local dependence cleanly.

---

### Q2. Do Selected Features Remain Stable Across Periods & Regimes? (`STATISTICAL_ASSOCIATION`)

![Feature Population Stability Index Early vs Late](docs/figures/feature_stability_psi.svg)

Splitting the 8,435 panel observations chronologically at the midpoint date into Early vs Late subperiods, and computing Population Stability Index (`PSI`), Two-Sample Kolmogorov-Smirnov (`KS`) tests with **Benjamini-Hochberg FDR** adjustment across 12 hypotheses, and Rank Information Coefficient (Spearman $\rho$ vs `fwd_ret_5d`):

| Feature | PSI (Early vs Late) | PSI (Low vs High Vol) | KS $p$-value (BH Adj) | Shifted ($\text{FDR}<0.05$) | Rank IC Early | Rank IC Late | Rank IC High-Vol |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `roll_vol_60` (`rolling_vol_60`) | **1.1127** | 1.9278 | `0.000000` | Yes | `+0.0738` | `-0.0214` | `+0.1882` |
| `amihud_illiq_20` | **1.0792** | 0.9097 | `0.000000` | Yes | `+0.0501` | `+0.0108` | `+0.0629` |
| `garman_klass_vol_20` | **0.7313** | 2.7793 | `0.000000` | Yes | `+0.0503` | `-0.0093` | `+0.1387` |
| `parkinson_vol_20` | **0.6810** | 2.6409 | `0.000000` | Yes | `+0.0459` | `-0.0107` | `+0.1397` |
| `realized_vol_20` | **0.3734** | 2.2288 | `0.000000` | Yes | `+0.0350` | `+0.0026` | `+0.1199` |
| `ret_20` | 0.1063 | 0.6511 | `0.000000` | Yes | `-0.0011` | `+0.0096` | `+0.0145` |
| `relative_strength_20` | 0.0735 | 0.1264 | `0.000000` | Yes | `-0.0219` | `-0.0096` | `-0.0351` |
| `ret_1` | 0.0712 | 1.0550 | `0.000000` | Yes | `-0.0081` | `-0.0052` | `-0.0150` |
| `rolling_beta_60` | 0.0559 | 0.1320 | `0.000000` | Yes | `-0.0064` | `-0.0178` | `+0.0158` |
| `ret_5` | 0.0522 | 0.5083 | `0.000000` | Yes | `+0.0180` | `-0.0174` | `+0.1050` |
| `drawdown_20` | 0.0308 | 0.7977 | `0.000041` | Yes | `-0.0145` | `-0.0067` | `-0.0202` |
| `volume_z_20` | **0.0038** | 0.2418 | `0.133979` | **No** | `-0.0095` | `+0.0052` | `-0.1671` |

> **Q2 Answer:** **No.** Eleven of twelve features exhibit statistically significant distribution shift across time (`11/12` rejected after BH FDR correction). Raw volatility levels and Amihud rupee illiquidity show major shifts (`PSI > 0.37` up to `1.11`, reflecting 2020–2021 volatility decay and rising market rupee turnover), whereas normalized `volume_z_20` (`PSI = 0.0038`, `KS BH p = 0.134`) remains distributionally stable across calendar halves—though its return correlation flips sign (`+0.0006` Low-Vol vs `-0.1671` High-Vol). Across almost all features, Spearman predictive IC collapses toward `[-0.02, +0.01]` in the late half and flips sign on `ret_5` and volatility factors.

---

### Q3 & Q5. Model Performance Across Regimes & Comparison vs Simple Baselines (`MODEL_ESTIMATE`)

![OOS ROC-AUC Across Volatility Regimes](docs/figures/model_comparison_regimes.svg)

Chronological out-of-sample evaluation (`n_oos = 2,930` rows after train `50%`, `5d` purge gap, Platt calibration `15%`, `5d` purge gap):

| Model | OOS ROC-AUC | OOS Log Loss | OOS Brier | OOS ECE | Low-Vol AUC (`n=2,855`) | High-Vol AUC (`n=75`) | High vs Low Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`MajorityClass` Baseline** | **0.5000** | **0.6999** | **0.2534** | **0.0593** | **0.5000** | 0.5000 | `0.0000` |
| `LogisticL2` (Platt Calibrated) | 0.4976 | 0.7047 | 0.2557 | 0.0756 | 0.4970 | 0.5270 | `+0.0300` |
| `RandomForest` (Stumps + Platt) | 0.4774 | 0.7040 | 0.2554 | 0.0696 | 0.4805 | **0.5363** | `+0.0558` |
| `GradientBoost` (Stumps + Platt) | 0.4798 | 0.7043 | 0.2555 | 0.0737 | 0.4829 | 0.5336 | `+0.0507` |

> **Q3 & Q5 Answers:**
> - **Baseline Dominance (Q5):** Simple `MajorityClassBaseline` achieves the lowest Log Loss (`0.6999`) and lowest Brier score (`0.2534`) overall out-of-sample, outperforming linear `LogisticL2` (`0.7047`) and non-linear ensembles `RandomForest` (`0.7040`) and `GradientBoost` (`0.7043`). Complex models overfit transient `2020–2023` volatility/illiquidity regimes that fail to generalize to calmer `2024–2026` markets.
> - **Regime Shift Behavior (Q3):** Overall predictive ranking falls below `0.50` in the majority Low-Vol state (`n=2,855`, `0.4805–0.4970`), while showing weak elevation (`0.5270–0.5363`) over a tiny High-Vol subset (`n=75` panel rows, representing just ~15 underlying stress calendar days across 5 stocks—insufficient statistical power to establish actionable edge).

---

### Q4. Walk-Forward Window Sensitivity & Net-of-Cost Simulation (`HISTORICAL_SIMULATION`)

#### Purged Expanding Walk-Forward (`purge_gap = 5` bars)

| Validation Schedule | Fold Range (Test) | `Majority` Log Loss | `LogisticL2` AUC (LL) | `GradientBoost` AUC (LL) |
| :--- | :--- | ---: | ---: | ---: |
| **3-Fold WF** — Fold 1 | `2022-02-10..2023-09-08` | **0.6913** | 0.4791 (`0.6946`) | 0.5100 (`0.6914`) |
| **3-Fold WF** — Fold 2 | `2023-09-11..2025-04-16` | **0.6918** | 0.4486 (`0.6954`) | 0.4730 (`0.6927`) |
| **3-Fold WF** — Fold 3 | `2025-04-17..2026-11-16` | 0.7011 | 0.4998 (**0.6997**) | 0.4818 (`0.7017`) |
| **5-Fold WF** — Fold 1 | `2022-02-10..2023-01-19` | 0.6948 | 0.5111 (**0.6939**) | 0.5405 (`0.6942`) |
| **5-Fold WF** — Fold 2 | `2023-01-20..2024-01-04` | **0.6880** | 0.4714 (`0.6950`) | 0.4639 (`0.6891`) |
| **5-Fold WF** — Fold 3 | `2024-01-05..2024-12-19` | **0.6878** | 0.4558 (`0.6926`) | 0.4366 (`0.6890`) |
| **5-Fold WF** — Fold 4 | `2024-12-20..2025-12-01` | **0.6964** | 0.4621 (`0.6970`) | 0.4928 (`0.6966`) |
| **5-Fold WF** — Fold 5 | `2025-12-02..2026-11-13` | **0.7077** | 0.5140 (`0.7077`) | 0.4786 (`0.7084`) |

- Across `3-fold` and `5-fold` purged windows alike, neither `LogisticL2` (mean AUC `0.4758` in 3-fold, `0.4829` in 5-fold) nor `GradientBoost` (mean AUC `0.4883` in 3-fold, `0.4825` in 5-fold) consistently beats the `MajorityClassBaseline` on probability scoring (`6/8` fold windows favor `MajorityClass` on Log Loss).

#### Historical Strategy Simulation & Transaction Cost Sensitivity (`RELIANCE.NS`, `next_open`)
- **Buy-and-Hold `RELIANCE.NS` Benchmark Return:** **`+181.73%`**
- **`TrendFollowingStrategy` (`1.0x` statutory charges, `5 bps` slippage):** `-2.78%` (`-₹13,887.83`), `23` trades, `Max Drawdown 6.26%`, `Sharpe -4.38`, `Total Statutory Charges ₹3,609.08` (halts entries upon breaching 6% simulation drawdown limit).
- **`2.0x` Cost / `20 bps` Slippage Stress:** Returns degrade to `-3.06%` / `-3.02%` / `-3.00%` (net `-₹15,016.95` to `-₹15,291.36`, Sharpe `-4.42` to `-4.46`).

---

## 3. Research Conclusions & Explicit Limitations

1. **Regimes Exist for Risk/Volatility Clustering, Not Simple Directional Alpha:** Causal HMM transitions clearly identify persistence in realized volatility ($g = 1.6303$), making regime estimation useful for volatility scaling and risk budgeting rather than naive directional market timing.
2. **Survivorship & Universe Limitations:** All 5 selected heavyweights (`HDFCBANK`, `ICICIBANK`, `INFY`, `RELIANCE`, `TCS`) are surviving Nifty 50 constituents (`BROAD_NSE_UNIVERSE` survivorship limitation); multi-year panel inference over surviving mega-caps does not capture delistings or index reconstitutions (`PointInTimeUniverse` should be populated with historical exchange membership lists for broader studies).
3. **Corporate Action / Dividend Caveat:** `YFinanceSource` uses `auto_adjust=False` (adjusting historical splits while leaving raw unadjusted dividend cashflows out of spot closes); zero unexplained `>20%` single-day price jumps occurred across these 5 equities during validation.
4. **Offline Deterministic Verification Mode:** When live `yfinance` access is unavailable, pass `--offline-synthetic` to run the identical workflow cleanly on seeded `SAMPLE_SYNTHETIC_DATA`.

---

## 4. Independent Reproduction Command

```bash
python scripts/run_regime_feature_stability_study.py
# Or explicitly force deterministic offline synthetic mode:
python scripts/run_regime_feature_stability_study.py --offline-synthetic
```
