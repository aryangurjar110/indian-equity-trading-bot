# APEXQUANT FALSIFY — Autonomous Research & Falsification Report (`FLSBATCH_20261209_112521_e9d29b`)

**Data Source Epistemic Type:** `OBSERVED_MARKET_DATA`  
**Universe:** `RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS`  
**Sample Window:** `2021-12-10..2026-12-09`  
**Random Seed:** `42`  
**Generated (UTC):** `2026-12-09T05:55:37.996210+00:00`

> **Epistemic Standard:** APEXQUANT FALSIFY prioritizes disproof over confirmation. Passing OOS checks yields PROVISIONAL survival only — never guaranteed live alpha; synthetic runs validate pipeline behavior and never represent market evidence.

---

## 1. Executive Summary

Evaluated 6 quantitative hypotheses over 2021-12-10..2026-12-09 (OBSERVED_MARKET_DATA): 5 FALSIFIED, 1 INCONCLUSIVE, 0 SURVIVED_PROVISIONAL (multiple-testing FDR significant: 2/6, critical leakage flags: 0).

- **Hypotheses Generated:** `6`
- **FALSIFIED:** `5`
- **INCONCLUSIVE:** `1`
- **SURVIVED PROVISIONAL:** `0`
- **REJECTED (Invalid/Unavailable Data):** `0`
- **Critical Leakage Alerts:** `0`
- **Multiple-Testing BH FDR Significant (`alpha = 0.05`):** `2/6`

---

## 2. Hypothesis-by-Hypothesis Verdict Matrix

| ID | Category | Verdict | OOS ROC-AUC | Model Log Loss | Baseline Log Loss | Placebo $p$ | BH FDR Adj $p$ | Net Trade Return (1x+5bps) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HYP_FALSIFY_01_MOMENTUM_20D` | `momentum` | **FALSIFIED** | 0.4271 | 0.7115 | 0.6972 | 0.3210 | 0.2873 | -0.5949% |
| `HYP_FALSIFY_02_RSI_MEAN_REVERSION` | `mean_reversion` | **FALSIFIED** | 0.4516 | 0.7159 | 0.6998 | 0.4444 | 0.0123 | -0.4358% |
| `HYP_FALSIFY_03_LOW_VOL_ANOMALY` | `volatility_clustering` | **FALSIFIED** | 0.4523 | 0.7119 | 0.6987 | 0.9136 | 0.2850 | -0.6818% |
| `HYP_FALSIFY_04_AMIHUD_ILLIQUIDITY` | `liquidity_illiquidity` | **FALSIFIED** | 0.4489 | 0.7100 | 0.6987 | 0.3333 | 0.2873 | -0.7810% |
| `HYP_FALSIFY_05_NIFTY_REL_STRENGTH` | `relative_strength_beta` | **FALSIFIED** | 0.4590 | 0.7065 | 0.6972 | 0.8642 | 0.2850 | -0.7756% |
| `HYP_FALSIFY_06_VOLUME_SURGE_BREAKOUT` | `volume_breakout` | **INCONCLUSIVE** | 0.4848 | 0.7091 | 0.6981 | 0.0247 | 0.0007 | +0.0153% |

---

## 3. Detailed Hypothesis Audits, Walk-Forward Folds & Cost Sensitivity

### HYP_FALSIFY_01_MOMENTUM_20D: 20-Day Cross-Time Momentum Continuation — `FALSIFIED`
- **Research Question:** Does positive 20-day price momentum predict 5-bar positive returns in [RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS] beyond MajorityClassBaseline and net of NSE costs?
- **Null Hypothesis ($H_0$):** 20-day momentum carries zero out-of-sample predictive lift or fails net of statutory NSE charges.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-10_2026-12-09` (`68a1e2dc9491|ce734bea28a3|031ffbc9c9fa|964ceb892671|d025295e0444`, `n = 6049` aligned rows)
- **Conclusion:** FALSIFIED (20-Day Cross-Time Momentum Continuation): Disproved under out-of-sample scrutiny — Failed out-of-sample baseline Log Loss (0.7115 vs baseline 0.6972; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.3210 >= 0.05). | Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- Failed out-of-sample baseline Log Loss (0.7115 vs baseline 0.6972; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.3210 >= 0.05).
- Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-10..2026-12-09; multi-year equity tests retain surviving-constituent selection bias.
- `[HIGH] in_sample_overfitting_collapse`: Overfitting gap detected: train ROC-AUC=0.5179 collapses to OOS=0.4271 (gap=+0.0908).

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2022-01-07..2024-01-25` | `2024-05-15..2024-08-26` | 6b | 0.5232 | 0.6914 | 0.6786 | +0.0091% | 46 |
| 2 | `2022-01-07..2024-08-23` | `2024-12-06..2025-03-17` | 6b | 0.4431 | 0.6978 | 0.7097 | -1.4496% | 22 |
| 3 | `2022-01-07..2025-03-13` | `2025-07-01..2025-10-09` | 6b | 0.4681 | 0.7333 | 0.7017 | -1.1832% | 26 |
| 4 | `2022-01-07..2025-10-08` | `2026-01-21..2026-05-07` | 6b | 0.4501 | 0.7367 | 0.7048 | -2.9650% | 18 |
| 5 | `2022-01-07..2026-05-06` | `2026-08-18..2026-11-30` | 6b | 0.4764 | 0.6982 | 0.6925 | +0.7676% | 30 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 138 | -0.1768% | 0.0000% | -0.1768% | -28.57% | +3.91% |
| 1.0x Statutory NSE + 5 bps Slippage | 138 | -0.1768% | 0.4181% | -0.5949% | -59.99% | +3.91% |
| 1.5x Statutory NSE + 10 bps Slippage | 138 | -0.1768% | 0.6766% | -0.8535% | -72.08% | +3.91% |
| 2.0x Stress Impact + 20 bps Slippage | 138 | -0.1768% | 1.0342% | -1.2110% | -83.04% | +3.91% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_02_RSI_MEAN_REVERSION: Short-Horizon Oversold RSI(14) Mean Reversion — `FALSIFIED`
- **Research Question:** Do oversold pullbacks (RSI-14 < 38) rebound over the next 5-bar horizon after NSE brokerage, STT, stamp & slippage?
- **Null Hypothesis ($H_0$):** Oversold RSI-14 pullbacks show no genuine OOS rebound edge above base rate after transaction friction.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-10_2026-12-09` (`68a1e2dc9491|ce734bea28a3|031ffbc9c9fa|964ceb892671|d025295e0444`, `n = 6124` aligned rows)
- **Conclusion:** FALSIFIED (Short-Horizon Oversold RSI(14) Mean Reversion): Disproved under out-of-sample scrutiny — Failed out-of-sample baseline Log Loss (0.7159 vs baseline 0.6998; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.4444 >= 0.05). | Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- Failed out-of-sample baseline Log Loss (0.7159 vs baseline 0.6998; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.4444 >= 0.05).
- Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-10..2026-12-09; multi-year equity tests retain surviving-constituent selection bias.

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2021-12-17..2024-01-12` | `2024-05-03..2024-08-16` | 6b | 0.5019 | 0.6891 | 0.6787 | +0.9644% | 8 |
| 2 | `2021-12-17..2024-08-13` | `2024-11-28..2025-03-07` | 6b | 0.4758 | 0.7001 | 0.7102 | -0.9136% | 23 |
| 3 | `2021-12-17..2025-03-06` | `2025-06-24..2025-10-06` | 6b | 0.6437 | 0.7678 | 0.7050 | -0.0906% | 24 |
| 4 | `2021-12-17..2025-10-03` | `2026-01-16..2026-05-06` | 6b | 0.4980 | 0.7188 | 0.7062 | -1.3640% | 39 |
| 5 | `2021-12-17..2026-05-05` | `2026-08-17..2026-12-01` | 6b | 0.4312 | 0.7039 | 0.6923 | +1.1927% | 19 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 112 | -0.0176% | 0.0000% | -0.0176% | -8.91% | +1.18% |
| 1.0x Statutory NSE + 5 bps Slippage | 112 | -0.0176% | 0.4182% | -0.4358% | -43.06% | +1.18% |
| 1.5x Statutory NSE + 10 bps Slippage | 112 | -0.0176% | 0.6770% | -0.6946% | -57.46% | +1.18% |
| 2.0x Stress Impact + 20 bps Slippage | 112 | -0.0176% | 1.0348% | -1.0524% | -71.61% | +1.18% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_03_LOW_VOL_ANOMALY: Low-Volatility Defensive Risk-Adjusted Outperformance — `FALSIFIED`
- **Research Question:** Does lower causal realized & Garman-Klass volatility predict superior 5-bar directional stability vs high-volatility regimes?
- **Null Hypothesis ($H_0$):** Volatility conditioning adds zero OOS classification skill or positive net-of-cost return vs baseline.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-10_2026-12-09` (`68a1e2dc9491|ce734bea28a3|031ffbc9c9fa|964ceb892671|d025295e0444`, `n = 6099` aligned rows)
- **Conclusion:** FALSIFIED (Low-Volatility Defensive Risk-Adjusted Outperformance): Disproved under out-of-sample scrutiny — Failed out-of-sample baseline Log Loss (0.7119 vs baseline 0.6987; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.9136 >= 0.05). | Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- Failed out-of-sample baseline Log Loss (0.7119 vs baseline 0.6987; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.9136 >= 0.05).
- Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-10..2026-12-09; multi-year equity tests retain surviving-constituent selection bias.
- `[HIGH] in_sample_overfitting_collapse`: Overfitting gap detected: train ROC-AUC=0.5497 collapses to OOS=0.4523 (gap=+0.0974).

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2021-12-24..2024-01-16` | `2024-05-07..2024-08-20` | 6b | 0.3584 | 0.6888 | 0.6780 | +1.6741% | 13 |
| 2 | `2021-12-24..2024-08-19` | `2024-12-02..2025-03-11` | 6b | 0.5162 | 0.6970 | 0.7119 | -1.6810% | 16 |
| 3 | `2021-12-24..2025-03-10` | `2025-06-26..2025-10-07` | 6b | 0.4806 | 0.7607 | 0.7039 | -0.8846% | 51 |
| 4 | `2021-12-24..2025-10-06` | `2026-01-19..2026-05-06` | 6b | 0.4753 | 0.7153 | 0.7052 | -1.8634% | 3 |
| 5 | `2021-12-24..2026-05-05` | `2026-08-17..2026-12-01` | 6b | 0.4794 | 0.6976 | 0.6925 | -0.8065% | 6 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 89 | -0.2642% | 0.0000% | -0.2642% | -23.64% | +2.60% |
| 1.0x Statutory NSE + 5 bps Slippage | 89 | -0.2642% | 0.4176% | -0.6818% | -47.45% | +2.60% |
| 1.5x Statutory NSE + 10 bps Slippage | 89 | -0.2642% | 0.6760% | -0.9401% | -58.32% | +2.60% |
| 2.0x Stress Impact + 20 bps Slippage | 89 | -0.2642% | 1.0331% | -1.2973% | -69.78% | +2.60% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_04_AMIHUD_ILLIQUIDITY: Amihud Rupee Illiquidity Rebound Hypothesis — `FALSIFIED`
- **Research Question:** Does elevated causal Amihud illiquidity forecast positive 5-bar compensation in Indian large-cap equities after impact costs?
- **Null Hypothesis ($H_0$):** Amihud illiquidity offers no genuine compensation net of realistic slippage and statutory fees.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-10_2026-12-09` (`68a1e2dc9491|ce734bea28a3|031ffbc9c9fa|964ceb892671|d025295e0444`, `n = 6099` aligned rows)
- **Conclusion:** FALSIFIED (Amihud Rupee Illiquidity Rebound Hypothesis): Disproved under out-of-sample scrutiny — Failed out-of-sample baseline Log Loss (0.7100 vs baseline 0.6987; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.3333 >= 0.05). | Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- Failed out-of-sample baseline Log Loss (0.7100 vs baseline 0.6987; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.3333 >= 0.05).
- Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] feature_distribution_shift_psi`: Major non-stationarity (PSI > 0.25) in 1/4 feature(s): {'amihud_illiq_20': 0.4325}
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-10..2026-12-09; multi-year equity tests retain surviving-constituent selection bias.

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2021-12-24..2024-01-16` | `2024-05-07..2024-08-20` | 6b | 0.4613 | 0.6882 | 0.6780 | -4.0815% | 1 |
| 2 | `2021-12-24..2024-08-19` | `2024-12-02..2025-03-11` | 6b | 0.5436 | 0.6959 | 0.7119 | -1.6729% | 6 |
| 3 | `2021-12-24..2025-03-10` | `2025-06-26..2025-10-07` | 6b | 0.5246 | 0.7480 | 0.7039 | -0.1845% | 1 |
| 4 | `2021-12-24..2025-10-06` | `2026-01-19..2026-05-06` | 6b | 0.4533 | 0.7233 | 0.7052 | -0.3776% | 7 |
| 5 | `2021-12-24..2026-05-05` | `2026-08-17..2026-12-01` | 6b | 0.5786 | 0.6945 | 0.6925 | -0.6122% | 31 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 46 | -0.3635% | 0.0000% | -0.3635% | -18.04% | +2.60% |
| 1.0x Statutory NSE + 5 bps Slippage | 46 | -0.3635% | 0.4175% | -0.7810% | -32.44% | +2.60% |
| 1.5x Statutory NSE + 10 bps Slippage | 46 | -0.3635% | 0.6757% | -1.0392% | -40.08% | +2.60% |
| 2.0x Stress Impact + 20 bps Slippage | 46 | -0.3635% | 1.0326% | -1.3961% | -49.26% | +2.60% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_05_NIFTY_REL_STRENGTH: Nifty-50 (^NSEI) Relative Strength Persistence — `FALSIFIED`
- **Research Question:** Do equities exhibiting positive 20-day relative strength vs ^NSEI persist over 5-bar horizons after transaction charges?
- **Null Hypothesis ($H_0$):** Outperformance vs ^NSEI reverses or disappears out of sample once adjusted for base rate and fees.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-10_2026-12-09` (`68a1e2dc9491|ce734bea28a3|031ffbc9c9fa|964ceb892671|d025295e0444`, `n = 6049` aligned rows)
- **Conclusion:** FALSIFIED (Nifty-50 (^NSEI) Relative Strength Persistence): Disproved under out-of-sample scrutiny — Failed out-of-sample baseline Log Loss (0.7065 vs baseline 0.6972; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=0.9877, spread p=0.8642 >= 0.05). | Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- Failed out-of-sample baseline Log Loss (0.7065 vs baseline 0.6972; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=0.9877, spread p=0.8642 >= 0.05).
- Eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-10..2026-12-09; multi-year equity tests retain surviving-constituent selection bias.
- `[HIGH] in_sample_overfitting_collapse`: Overfitting gap detected: train ROC-AUC=0.5405 collapses to OOS=0.4590 (gap=+0.0815).

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2022-01-07..2024-01-25` | `2024-05-15..2024-08-26` | 6b | 0.4678 | 0.6898 | 0.6786 | +0.0885% | 34 |
| 2 | `2022-01-07..2024-08-23` | `2024-12-06..2025-03-17` | 6b | 0.6697 | 0.6901 | 0.7097 | -1.0132% | 40 |
| 3 | `2022-01-07..2025-03-13` | `2025-07-01..2025-10-09` | 6b | 0.4935 | 0.7435 | 0.7017 | -1.3712% | 22 |
| 4 | `2022-01-07..2025-10-08` | `2026-01-21..2026-05-07` | 6b | 0.5559 | 0.7096 | 0.7048 | -2.5382% | 26 |
| 5 | `2022-01-07..2026-05-06` | `2026-08-18..2026-11-30` | 6b | 0.3766 | 0.6996 | 0.6925 | +0.2675% | 41 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 161 | -0.3579% | 0.0000% | -0.3579% | -49.89% | +3.91% |
| 1.0x Statutory NSE + 5 bps Slippage | 161 | -0.3579% | 0.4177% | -0.7756% | -74.53% | +3.91% |
| 1.5x Statutory NSE + 10 bps Slippage | 161 | -0.3579% | 0.6761% | -1.0340% | -83.27% | +3.91% |
| 2.0x Stress Impact + 20 bps Slippage | 161 | -0.3579% | 1.0332% | -1.3911% | -90.65% | +3.91% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_06_VOLUME_SURGE_BREAKOUT: Institutional Volume Surge (+1.5 SD) Continuation — `INCONCLUSIVE`
- **Research Question:** Do abnormal positive volume surges (volume_z_20 > 1.5 with ret_1 > 0) sustain positive 5-bar returns after costs?
- **Null Hypothesis ($H_0$):** Volume breakout signals fail out of sample or suffer instant mean reversion net of brokerage/STT.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-10_2026-12-09` (`68a1e2dc9491|ce734bea28a3|031ffbc9c9fa|964ceb892671|d025295e0444`, `n = 6084` aligned rows)
- **Conclusion:** INCONCLUSIVE (Institutional Volume Surge (+1.5 SD) Continuation): Cannot confirm genuine edge — Failed out-of-sample baseline Log Loss (0.7091 vs baseline 0.6981; beat baseline in 2/5 folds).

**Falsification / Disproof Grounds:**
- Failed out-of-sample baseline Log Loss (0.7091 vs baseline 0.6981; beat baseline in 2/5 folds).

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-10..2026-12-09; multi-year equity tests retain surviving-constituent selection bias.

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2021-12-29..2024-01-18` | `2024-05-09..2024-08-21` | 6b | 0.5150 | 0.6857 | 0.6784 | -0.5312% | 10 |
| 2 | `2021-12-29..2024-08-20` | `2024-12-03..2025-03-12` | 6b | 0.5728 | 0.6952 | 0.7117 | -2.4756% | 8 |
| 3 | `2021-12-29..2025-03-11` | `2025-06-27..2025-10-08` | 6b | 0.5816 | 0.7640 | 0.7027 | -0.2220% | 7 |
| 4 | `2021-12-29..2025-10-07` | `2026-01-19..2026-05-07` | 6b | 0.4878 | 0.6997 | 0.7046 | +0.7138% | 9 |
| 5 | `2021-12-29..2026-05-05` | `2026-08-17..2026-11-30` | 6b | 0.4675 | 0.7011 | 0.6926 | +1.2368% | 17 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 51 | +0.4346% | 0.0000% | +0.4346% | +19.28% | +3.93% |
| 1.0x Statutory NSE + 5 bps Slippage | 51 | +0.4346% | 0.4194% | +0.0153% | -3.66% | +3.93% |
| 1.5x Statutory NSE + 10 bps Slippage | 51 | +0.4346% | 0.6789% | -0.2443% | -15.62% | +3.93% |
| 2.0x Stress Impact + 20 bps Slippage | 51 | +0.4346% | 1.0380% | -0.6034% | -29.80% | +3.93% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`


---

## Leakage Canary Probe Verification

- **Canary Suite Passed**: `True`
- **Production Causal Features Clean**: `True`
- **Injected Future Shift Caught (Prefix Causality)**: `True`
- **Injected Future Return Caught (Target Correlation)**: `True`
