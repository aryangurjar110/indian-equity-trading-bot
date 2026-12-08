# BENCHMARK & EMPIRICAL EVALUATION REPORT

**Date:** 2026-12-08  
**Epistemic Classification:** `SAMPLE_SYNTHETIC_DATA` / `HISTORICAL_SIMULATION`  
**Seed:** `42`  
**Execution Context:** Offline deterministic simulation benchmark (`MockMarketDataSource`, 350 synthetic daily bars, `RELIANCE`, 2025-01-01 to 2026-06-01).

---

## 1. Execution Latency Benchmark (Measured Single-Core Python 3.12)

| Pipeline Stage | Volume | Elapsed Time |
| :--- | :--- | :--- |
| Synthetic OHLCV generation (`MockMarketDataSource`) | 350 daily bars | `0.003s` |
| Walk-Forward Causal Backtest (`BacktestEngine`, `execution_timing="next_open"`) | 350 daily bars (300 active) | `0.116s` |

---

## 2. Historical Simulation Benchmark (`TrendFollowingStrategy` vs Benchmark)

- **Strategy Return (Net of NSE/Groww Statutory Costs):** `-0.20%` (`-₹1,006.20` on `₹500,000.00`)
- **Synthetic Buy-and-Hold Benchmark Return:** `-4.21%`
- **Benchmark-Relative Excess Return:** `+4.01%` (strictly in this synthetic driftless downturn; raw absolute return remained negative)
- **Max Drawdown:** `0.46%`
- **Sharpe Ratio (excess over 6.5% INR risk-free rate):** `-13.53` (penalized by INR 6.5% risk-free hurdle over mild negative strategy mean return and tiny variance while flat)
- **Total Trades:** `8` | **Win Rate:** `37.5%` | **Statutory Charges Paid:** `₹1,239.36`

### Cost & Slippage Sensitivity Sweep

| Slippage (bps) | Statutory Cost Multiplier | Return (%) | Net Profit (₹) | Max Drawdown (%) | Total Costs (₹) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `5.0` | `1.0x` | `-0.20%` | `-1,006.20` | `0.46%` | `1,239.36` |
| `5.0` | `2.0x` | `-0.45%` | `-2,245.56` | `0.56%` | `2,478.72` |
| `20.0` | `1.0x` | `-0.62%` | `-3,098.05` | `0.70%` | `1,079.44` |
| `20.0` | `2.0x` | `-0.84%` | `-4,177.49` | `0.91%` | `2,158.88` |

---

## 3. Out-of-Sample Model Comparison vs Simple Baseline (Negative Result Reported)

Evaluating next-5-bar positive direction prediction (`n_val = 65`, `positive_rate = 0.2769`) using a chronological 60/20/20 split with `purge_gap = 5`:

| Model | ROC-AUC | Baseline ROC-AUC | AUC Lift vs Baseline | Brier Score | Log Loss | ECE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `LogisticRegressionModel` | `0.4492` | `0.5000` | `-0.0508` | `0.2040` | `0.5989` | `0.1161` |
| `GradientBoostedClassifier` | `0.3806` | `0.5000` | `-0.1194` | `0.1978` | `0.5837` | `0.0310` |

**Interpretation:**  
On a synthetic geometric random walk, neither linear nor boosted models exhibit genuine out-of-sample predictive lift over the majority class baseline (`ROC-AUC < 0.50`). Higher model complexity (`GradientBoostedClassifier`) degraded discrimination further (`0.3806`) on noise—confirming the core design principle that complexity without empirical edge must be rejected.
