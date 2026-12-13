# APEXQUANT FALSIFY — Autonomous Research & Falsification Report (`FLSBATCH_20261210_123543_45cdf6`)

**Data Source Epistemic Type:** `OBSERVED_MARKET_DATA`  
**Universe:** `RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS`  
**Sample Window:** `2021-12-13..2026-12-10`  
**Random Seed:** `42`  
**Generated (UTC):** `2026-12-10T07:05:58.275954+00:00`

> **Epistemic Standard:** APEXQUANT FALSIFY prioritizes disproof over confirmation. Passing OOS checks yields PROVISIONAL survival only — never guaranteed live alpha; synthetic runs validate pipeline behavior and never represent market evidence.

---

## 1. Executive Summary

Evaluated 6 quantitative hypotheses over 2021-12-13..2026-12-10 (OBSERVED_MARKET_DATA): 5 FALSIFIED, 1 INCONCLUSIVE, 0 SURVIVED_PROVISIONAL (multiple-testing FDR significant: 0/6, critical leakage flags: 0).

- **Hypotheses Generated:** `6`
- **FALSIFIED:** `5`
- **INCONCLUSIVE:** `1`
- **SURVIVED PROVISIONAL:** `0`
- **REJECTED (Invalid/Unavailable Data):** `0`
- **Critical Leakage Alerts:** `0`
- **Multiple-Testing BH FDR Significant (`alpha = 0.05`):** `0/6`

---

## 2. Hypothesis-by-Hypothesis Verdict Matrix

| ID | Category | Combined | Rule Verdict | ML Verdict | OOS ROC-AUC | Model LL | Base LL | Placebo $p$ | BH FDR $p$ | Net Return (1x+5bps) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HYP_FALSIFY_01_MOMENTUM_20D` | `momentum` | **FALSIFIED** | `FAIL_COSTS_OR_NO_EDGE` | `FAILS_BASELINE` | 0.4302 | 0.7161 | 0.6975 | 0.3333 | 1.0000 | -0.6492% |
| `HYP_FALSIFY_02_RSI_MEAN_REVERSION` | `mean_reversion` | **FALSIFIED** | `FAIL_COSTS_OR_NO_EDGE` | `FAILS_BASELINE` | 0.4480 | 0.7161 | 0.6984 | 0.3580 | 1.0000 | -0.4156% |
| `HYP_FALSIFY_03_LOW_VOL_ANOMALY` | `volatility_clustering` | **FALSIFIED** | `FAIL_COSTS_OR_NO_EDGE` | `FAILS_BASELINE` | 0.4574 | 0.7126 | 0.6982 | 0.9630 | 1.0000 | -0.7915% |
| `HYP_FALSIFY_04_AMIHUD_ILLIQUIDITY` | `liquidity_illiquidity` | **FALSIFIED** | `FAIL_COSTS_OR_NO_EDGE` | `FAILS_BASELINE` | 0.4689 | 0.7111 | 0.6982 | 0.2346 | 1.0000 | -0.6500% |
| `HYP_FALSIFY_05_NIFTY_REL_STRENGTH` | `relative_strength_beta` | **FALSIFIED** | `FAIL_COSTS_OR_NO_EDGE` | `FAILS_BASELINE` | 0.4502 | 0.7119 | 0.6975 | 0.9012 | 1.0000 | -0.7634% |
| `HYP_FALSIFY_06_VOLUME_SURGE_BREAKOUT` | `volume_breakout` | **INCONCLUSIVE** | `PASS_NET_EXPECTANCY` | `FAILS_BASELINE` | 0.4790 | 0.7099 | 0.6978 | 0.0370 | 1.0000 | +0.0583% |

---

## 3. Detailed Hypothesis Audits, Walk-Forward Folds & Cost Sensitivity

### HYP_FALSIFY_01_MOMENTUM_20D: 20-Day Cross-Time Momentum Continuation — `FALSIFIED`
- **Research Question:** Does positive 20-day price momentum predict 5-bar positive returns in [RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS] beyond MajorityClassBaseline and net of NSE costs?
- **Null Hypothesis ($H_0$):** 20-day momentum carries zero out-of-sample predictive lift or fails net of statutory NSE charges.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-13_2026-12-10` (`d53c57c7af67|f251623cb7a6|d27b84bfee56|26b72ee227c5|f67128c5aa7c`, `n = 6050` aligned rows)
- **Conclusion:** FALSIFIED (20-Day Cross-Time Momentum Continuation) [Rule=FAIL_COSTS_OR_NO_EDGE | ML=FAILS_BASELINE]: Disproved under out-of-sample scrutiny — ML classifier failed OOS baseline Log Loss (0.7161 vs expanding baseline 0.6975; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.3333 >= 0.05). | Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- ML classifier failed OOS baseline Log Loss (0.7161 vs expanding baseline 0.6975; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.3333 >= 0.05).
- Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-13..2026-12-10; multi-year equity tests retain surviving-constituent selection bias.
- `[HIGH] in_sample_overfitting_collapse`: Overfitting gap detected: train ROC-AUC=0.5175 collapses to OOS=0.4302 (gap=+0.0873).

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2022-01-10..2024-01-18` | `2024-05-21..2024-08-26` | 6b | 0.5059 | 0.6968 | 0.6803 | +0.0039% | 45 |
| 2 | `2022-01-10..2024-08-16` | `2024-12-10..2025-03-13` | 6b | 0.4445 | 0.6937 | 0.7107 | -2.1496% | 18 |
| 3 | `2022-01-10..2025-03-05` | `2025-07-02..2025-10-07` | 6b | 0.4993 | 0.7439 | 0.7020 | -1.1489% | 23 |
| 4 | `2022-01-10..2025-09-26` | `2026-01-21..2026-05-04` | 6b | 0.4584 | 0.7484 | 0.7019 | -2.7018% | 16 |
| 5 | `2022-01-10..2026-04-23` | `2026-08-17..2026-11-23` | 6b | 0.4871 | 0.6977 | 0.6922 | +1.0358% | 26 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 127 | -0.1831% | 0.0000% | -0.1831% | -27.04% | -2.21% |
| 1.0x Statutory NSE + 5 bps Slippage | 127 | -0.1831% | 0.4661% | -0.6492% | -59.75% | -2.21% |
| 1.5x Statutory NSE + 10 bps Slippage | 127 | -0.1831% | 0.7487% | -0.9318% | -71.98% | -2.21% |
| 2.0x Stress Impact + 20 bps Slippage | 127 | -0.1831% | 1.1302% | -1.3133% | -82.83% | -2.21% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_02_RSI_MEAN_REVERSION: Short-Horizon Oversold RSI(14) Mean Reversion — `FALSIFIED`
- **Research Question:** Do oversold pullbacks (RSI-14 < 38) rebound over the next 5-bar horizon after NSE brokerage, STT, stamp & slippage?
- **Null Hypothesis ($H_0$):** Oversold RSI-14 pullbacks show no genuine OOS rebound edge above base rate after transaction friction.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-13_2026-12-10` (`d53c57c7af67|f251623cb7a6|d27b84bfee56|26b72ee227c5|f67128c5aa7c`, `n = 6125` aligned rows)
- **Conclusion:** FALSIFIED (Short-Horizon Oversold RSI(14) Mean Reversion) [Rule=FAIL_COSTS_OR_NO_EDGE | ML=FAILS_BASELINE]: Disproved under out-of-sample scrutiny — ML classifier failed OOS baseline Log Loss (0.7161 vs expanding baseline 0.6984; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.3580 >= 0.05). | Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- ML classifier failed OOS baseline Log Loss (0.7161 vs expanding baseline 0.6984; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=1.0000, spread p=0.3580 >= 0.05).
- Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-13..2026-12-10; multi-year equity tests retain surviving-constituent selection bias.
- `[HIGH] in_sample_overfitting_collapse`: Overfitting gap detected: train ROC-AUC=0.5319 collapses to OOS=0.4480 (gap=+0.0839).

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2021-12-20..2024-01-05` | `2024-05-08..2024-08-14` | 6b | 0.5043 | 0.6833 | 0.6774 | +1.4899% | 7 |
| 2 | `2021-12-20..2024-08-06` | `2024-12-02..2025-03-06` | 6b | 0.4741 | 0.6996 | 0.7117 | -0.9618% | 23 |
| 3 | `2021-12-20..2025-02-25` | `2025-06-26..2025-10-01` | 6b | 0.6465 | 0.7565 | 0.7064 | -0.3132% | 23 |
| 4 | `2021-12-20..2025-09-23` | `2026-01-19..2026-04-30` | 6b | 0.4875 | 0.7390 | 0.7042 | -1.2753% | 38 |
| 5 | `2021-12-20..2026-04-22` | `2026-08-17..2026-11-25` | 6b | 0.4291 | 0.7023 | 0.6921 | +1.1390% | 19 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 110 | +0.0508% | 0.0000% | +0.0508% | -1.72% | -0.10% |
| 1.0x Statutory NSE + 5 bps Slippage | 110 | +0.0508% | 0.4664% | -0.4156% | -41.24% | -0.10% |
| 1.5x Statutory NSE + 10 bps Slippage | 110 | +0.0508% | 0.7492% | -0.6984% | -57.03% | -0.10% |
| 2.0x Stress Impact + 20 bps Slippage | 110 | +0.0508% | 1.1311% | -1.0803% | -71.88% | -0.10% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_03_LOW_VOL_ANOMALY: Low-Volatility Defensive Risk-Adjusted Outperformance — `FALSIFIED`
- **Research Question:** Does lower causal realized & Garman-Klass volatility predict superior 5-bar directional stability vs high-volatility regimes?
- **Null Hypothesis ($H_0$):** Volatility conditioning adds zero OOS classification skill or positive net-of-cost return vs baseline.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-13_2026-12-10` (`d53c57c7af67|f251623cb7a6|d27b84bfee56|26b72ee227c5|f67128c5aa7c`, `n = 6100` aligned rows)
- **Conclusion:** FALSIFIED (Low-Volatility Defensive Risk-Adjusted Outperformance) [Rule=FAIL_COSTS_OR_NO_EDGE | ML=FAILS_BASELINE]: Disproved under out-of-sample scrutiny — ML classifier failed OOS baseline Log Loss (0.7126 vs expanding baseline 0.6982; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=0.9877, spread p=0.9630 >= 0.05). | Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- ML classifier failed OOS baseline Log Loss (0.7126 vs expanding baseline 0.6982; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=0.9877, spread p=0.9630 >= 0.05).
- Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-13..2026-12-10; multi-year equity tests retain surviving-constituent selection bias.
- `[HIGH] in_sample_overfitting_collapse`: Overfitting gap detected: train ROC-AUC=0.5475 collapses to OOS=0.4574 (gap=+0.0901).

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2021-12-27..2024-01-10` | `2024-05-10..2024-08-19` | 6b | 0.3387 | 0.6849 | 0.6778 | +1.5085% | 12 |
| 2 | `2021-12-27..2024-08-08` | `2024-12-03..2025-03-07` | 6b | 0.5054 | 0.6898 | 0.7112 | -1.7292% | 16 |
| 3 | `2021-12-27..2025-02-27` | `2025-06-26..2025-10-01` | 6b | 0.4331 | 0.7521 | 0.7053 | -0.9319% | 51 |
| 4 | `2021-12-27..2025-09-23` | `2026-01-16..2026-04-29` | 6b | 0.4917 | 0.7415 | 0.7039 | -1.6766% | 4 |
| 5 | `2021-12-27..2026-04-21` | `2026-08-13..2026-11-20` | 6b | 0.5121 | 0.6948 | 0.6927 | -0.5585% | 7 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 89 | -0.3261% | 0.0000% | -0.3261% | -27.62% | +0.09% |
| 1.0x Statutory NSE + 5 bps Slippage | 89 | -0.3261% | 0.4654% | -0.7915% | -52.28% | +0.09% |
| 1.5x Statutory NSE + 10 bps Slippage | 89 | -0.3261% | 0.7476% | -1.0737% | -62.97% | +0.09% |
| 2.0x Stress Impact + 20 bps Slippage | 89 | -0.3261% | 1.1285% | -1.4545% | -73.73% | +0.09% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_04_AMIHUD_ILLIQUIDITY: Amihud Rupee Illiquidity Rebound Hypothesis — `FALSIFIED`
- **Research Question:** Does elevated causal Amihud illiquidity forecast positive 5-bar compensation in Indian large-cap equities after impact costs?
- **Null Hypothesis ($H_0$):** Amihud illiquidity offers no genuine compensation net of realistic slippage and statutory fees.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-13_2026-12-10` (`d53c57c7af67|f251623cb7a6|d27b84bfee56|26b72ee227c5|f67128c5aa7c`, `n = 6100` aligned rows)
- **Conclusion:** FALSIFIED (Amihud Rupee Illiquidity Rebound Hypothesis) [Rule=FAIL_COSTS_OR_NO_EDGE | ML=FAILS_BASELINE]: Disproved under out-of-sample scrutiny — ML classifier failed OOS baseline Log Loss (0.7111 vs expanding baseline 0.6982; beat baseline in 2/5 folds). | Failed block-permutation placebo null test (AUC p=0.9877, spread p=0.2346 >= 0.05). | Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- ML classifier failed OOS baseline Log Loss (0.7111 vs expanding baseline 0.6982; beat baseline in 2/5 folds).
- Failed block-permutation placebo null test (AUC p=0.9877, spread p=0.2346 >= 0.05).
- Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] feature_distribution_shift_psi`: Major non-stationarity (PSI > 0.25) in 1/4 feature(s): {'amihud_illiq_20': 0.4314}
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-13..2026-12-10; multi-year equity tests retain surviving-constituent selection bias.

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2021-12-27..2024-01-10` | `2024-05-10..2024-08-19` | 6b | 0.4596 | 0.6849 | 0.6778 | -4.1322% | 1 |
| 2 | `2021-12-27..2024-08-08` | `2024-12-03..2025-03-07` | 6b | 0.5588 | 0.6891 | 0.7112 | -1.7213% | 6 |
| 3 | `2021-12-27..2025-02-27` | `2025-06-26..2025-10-01` | 6b | 0.5233 | 0.7346 | 0.7053 | -0.2324% | 1 |
| 4 | `2021-12-27..2025-09-23` | `2026-01-16..2026-04-29` | 6b | 0.4686 | 0.7551 | 0.7039 | -0.4256% | 7 |
| 5 | `2021-12-27..2026-04-21` | `2026-08-13..2026-11-20` | 6b | 0.5764 | 0.6916 | 0.6927 | -0.5777% | 29 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 44 | -0.1840% | 0.0000% | -0.1840% | -10.60% | +0.09% |
| 1.0x Statutory NSE + 5 bps Slippage | 44 | -0.1840% | 0.4660% | -0.6500% | -27.25% | +0.09% |
| 1.5x Statutory NSE + 10 bps Slippage | 44 | -0.1840% | 0.7485% | -0.9326% | -35.82% | +0.09% |
| 2.0x Stress Impact + 20 bps Slippage | 44 | -0.1840% | 1.1299% | -1.3139% | -45.84% | +0.09% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_05_NIFTY_REL_STRENGTH: Nifty-50 (^NSEI) Relative Strength Persistence — `FALSIFIED`
- **Research Question:** Do equities exhibiting positive 20-day relative strength vs ^NSEI persist over 5-bar horizons after transaction charges?
- **Null Hypothesis ($H_0$):** Outperformance vs ^NSEI reverses or disappears out of sample once adjusted for base rate and fees.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-13_2026-12-10` (`d53c57c7af67|f251623cb7a6|d27b84bfee56|26b72ee227c5|f67128c5aa7c`, `n = 6050` aligned rows)
- **Conclusion:** FALSIFIED (Nifty-50 (^NSEI) Relative Strength Persistence) [Rule=FAIL_COSTS_OR_NO_EDGE | ML=FAILS_BASELINE]: Disproved under out-of-sample scrutiny — ML classifier failed OOS baseline Log Loss (0.7119 vs expanding baseline 0.6975; beat baseline in 1/5 folds). | Failed block-permutation placebo null test (AUC p=0.9877, spread p=0.9012 >= 0.05). | Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Falsification / Disproof Grounds:**
- ML classifier failed OOS baseline Log Loss (0.7119 vs expanding baseline 0.6975; beat baseline in 1/5 folds).
- Failed block-permutation placebo null test (AUC p=0.9877, spread p=0.9012 >= 0.05).
- Rule signal eroded by realistic NSE costs: Signal does not overcome realistic NSE statutory charges + 5 bps slippage.

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-13..2026-12-10; multi-year equity tests retain surviving-constituent selection bias.
- `[HIGH] in_sample_overfitting_collapse`: Overfitting gap detected: train ROC-AUC=0.5392 collapses to OOS=0.4502 (gap=+0.0890).

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2022-01-10..2024-01-18` | `2024-05-21..2024-08-26` | 6b | 0.4703 | 0.6938 | 0.6803 | +0.1006% | 32 |
| 2 | `2022-01-10..2024-08-16` | `2024-12-10..2025-03-13` | 6b | 0.6949 | 0.6858 | 0.7107 | -1.1469% | 38 |
| 3 | `2022-01-10..2025-03-05` | `2025-07-02..2025-10-07` | 6b | 0.4908 | 0.7601 | 0.7020 | -1.4085% | 22 |
| 4 | `2022-01-10..2025-09-26` | `2026-01-21..2026-05-04` | 6b | 0.5417 | 0.7191 | 0.7019 | -2.4009% | 25 |
| 5 | `2022-01-10..2026-04-23` | `2026-08-17..2026-11-23` | 6b | 0.3653 | 0.7006 | 0.6922 | +0.2654% | 40 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 157 | -0.2974% | 0.0000% | -0.2974% | -43.45% | -2.21% |
| 1.0x Statutory NSE + 5 bps Slippage | 157 | -0.2974% | 0.4660% | -0.7634% | -72.92% | -2.21% |
| 1.5x Statutory NSE + 10 bps Slippage | 157 | -0.2974% | 0.7485% | -1.0459% | -82.69% | -2.21% |
| 2.0x Stress Impact + 20 bps Slippage | 157 | -0.2974% | 1.1297% | -1.4271% | -90.56% | -2.21% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`

### HYP_FALSIFY_06_VOLUME_SURGE_BREAKOUT: Institutional Volume Surge (+1.5 SD) Continuation — `INCONCLUSIVE`
- **Research Question:** Do abnormal positive volume surges (volume_z_20 > 1.5 with ret_1 > 0) sustain positive 5-bar returns after costs?
- **Null Hypothesis ($H_0$):** Volume breakout signals fail out of sample or suffer instant mean reversion net of brokerage/STT.
- **Dataset & Checksum:** `FALSIFY_5SYM_2021-12-13_2026-12-10` (`d53c57c7af67|f251623cb7a6|d27b84bfee56|26b72ee227c5|f67128c5aa7c`, `n = 6085` aligned rows)
- **Conclusion:** INCONCLUSIVE (Institutional Volume Surge (+1.5 SD) Continuation) [Rule=PASS_NET_EXPECTANCY | ML=FAILS_BASELINE]: Cannot confirm genuine edge — ML classifier failed OOS baseline Log Loss (0.7099 vs expanding baseline 0.6978; beat baseline in 1/5 folds).

**Falsification / Disproof Grounds:**
- ML classifier failed OOS baseline Log Loss (0.7099 vs expanding baseline 0.6978; beat baseline in 1/5 folds).

**Bias, Drift & Survivorship Audits Triggered:**
- `[MEDIUM] survivorship_universe_bias`: Tested universe (5 active ticker(s)) omits delisted/merged NSE constituents (['HDFC.NS', 'MINDTREE.NS']) in 2021-12-13..2026-12-10; multi-year equity tests retain surviving-constituent selection bias.

**Purged Expanding Walk-Forward OOS Folds:**

| Fold | Train Period | Test Period | Purge | OOS AUC | Model LL | Base LL | Net Return (1x+5bps) | Trades |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2021-12-30..2024-01-12` | `2024-05-14..2024-08-21` | 6b | 0.5049 | 0.6859 | 0.6791 | -0.5793% | 10 |
| 2 | `2021-12-30..2024-08-12` | `2024-12-05..2025-03-11` | 6b | 0.5798 | 0.6866 | 0.7124 | -2.5237% | 8 |
| 3 | `2021-12-30..2025-03-03` | `2025-06-30..2025-10-06` | 6b | 0.5823 | 0.7627 | 0.7030 | -0.0212% | 6 |
| 4 | `2021-12-30..2025-09-25` | `2026-01-20..2026-05-04` | 6b | 0.4837 | 0.7138 | 0.7021 | +0.6658% | 9 |
| 5 | `2021-12-30..2026-04-23` | `2026-08-17..2026-11-25` | 6b | 0.4731 | 0.7003 | 0.6922 | +1.4359% | 16 |

**NSE Transaction Cost & Slippage Erosion:**

| Cost Tier | Trades | Gross Mean/Trade | Roundtrip Drag | Net Mean/Trade | Net Cum Return | B&H Bench |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0x Gross (Frictionless) | 49 | +0.5260% | 0.0000% | +0.5260% | +23.71% | +0.56% |
| 1.0x Statutory NSE + 5 bps Slippage | 49 | +0.5260% | 0.4677% | +0.0583% | -1.58% | +0.56% |
| 1.5x Statutory NSE + 10 bps Slippage | 49 | +0.5260% | 0.7514% | -0.2254% | -14.38% | +0.56% |
| 2.0x Stress Impact + 20 bps Slippage | 49 | +0.5260% | 1.1347% | -0.6087% | -29.10% | +0.56% |

*Reproducibility:* `git=unavailable`, `seed=42`, `features=quant-features-v2.0`, `catalog_hash=b93f7aa1d7e65f2d`, `python=3.12.10`


---

## Leakage Canary Probe Verification

- **Canary Suite Passed**: `True`
- **Production Causal Features Clean**: `True`
- **Injected Future Shift Caught (Prefix Causality)**: `True`
- **Injected Future Return Caught (Target Correlation)**: `True`
