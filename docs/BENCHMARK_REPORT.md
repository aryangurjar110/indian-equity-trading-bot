# BENCHMARK & EMPIRICAL EVALUATION REPORT (ApexQuant V2 / v3.1)

**Date:** 2026-12-09  
**Epistemic Classification:** `SAMPLE_SYNTHETIC_DATA` / `HISTORICAL_SIMULATION`  
**Seed:** `42`  
**Reproducible Script:** [`benchmarks/benchmark_suite.py`](../benchmarks/benchmark_suite.py) and [`scripts/run_reproducible_study.py`](../scripts/run_reproducible_study.py)

---

## 1. Host Environment (Measured Directly)

- **Platform:** `Windows-11-10.0.26200-SP0`
- **Python:** `3.12.10`
- **Processor:** `AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD` (`12` logical CPUs)
- **Memory Profiling Method:** Python stdlib `tracemalloc` (tracks Python-heap peak allocations; C++/Rust native buffers such as Polars off-heap pools are excluded from Python heap metrics)

---

## 2. Computational Throughput & Storage Benchmarks

Dataset: `50,000` deterministic synthetic bar rows (`10` symbols x `5,000` daily bars, `seed=42`).

### A. Feature & Return Vector Computation (50,000 rows)

| Engine / Implementation | Elapsed Time (s) | Python Heap Peak (`tracemalloc`) | Notes |
| :--- | ---: | ---: | :--- |
| **NumPy 2D Matrix (`(T x N)`)** | `0.0005s` | `0.77 MB` | Vectorized contiguous log-returns & tail volatility |
| **Pandas GroupBy Pipeline** | `0.0481s` | `6.20 MB` | Indexed DataFrame grouped calculations |
| **Polars Lazy/Window Expressions** | `0.0891s` | `0.01 MB` | Native Rust memory pool; conversion overhead minimal at 50k scale |

### B. Analytical SQL Querying (50,000 rows Aggregation)

| SQL Backend | Elapsed Time (s) | Python Heap Peak | Relative Speedup |
| :--- | ---: | ---: | :--- |
| **DuckDB (`:memory:`)** | `0.0791s` | `0.16 MB` | **`12.48x` faster** vs in-memory SQLite |
| **SQLite (`:memory:`)** | `0.9869s` | `16.09 MB` | Fallback when DuckDB is omitted |

### C. Parquet Columnar Persistence & Pushdown Scan (50,000 rows)

| Operation | Elapsed Time (s) | Python Heap Peak |
| :--- | ---: | ---: |
| **PyArrow Parquet Write** | `3.8743s` | `18.02 MB` |
| **DuckDB Filtered `read_parquet` Scan (`volume > 250000`)** | `0.0829s` | `4.33 MB` |

### D. Parameter Sweep: Vectorized Matrix vs Single-Asset Event Loop (600 bars x 6 grids)

| Simulation Engine | Elapsed Time (s) | Python Heap Peak | Measured Speedup |
| :--- | ---: | ---: | :--- |
| **`VectorizedPortfolioEngine` (`(T x N)` NumPy sweep)** | `0.0529s` | `0.16 MB` | **`64.48x` speedup** |
| **`BacktestEngine` (6x chronological Python bar loops)** | `3.4110s` | `1.85 MB` | Event-level fill & `ExitManager` tracking |

---

## 3. Historical Simulation & Model Comparison (Synthetic Seeded Study)

### A. Single-Asset Walk-Forward Backtest (`TrendFollowingStrategy`, `RELIANCE`, 350 synthetic bars, `next_open`)
- **Net Return (After NSE/Groww Statutory Fees):** `-0.20%` (`-₹1,006.20` on `₹500,000.00`)
- **Synthetic Buy-and-Hold Benchmark Return:** `-4.21%`
- **Max Drawdown:** `0.46%` | **Total Trades:** `8` | **Win Rate:** `37.5%` | **Statutory Charges:** `₹1,239.36`

### B. Reproducible Out-of-Sample Hypothesis Run (`scripts/run_reproducible_study.py`, `seed=42`)
- **Dataset Version:** `RELIANCE_NS_1d_63d8231c7c` (`195` valid rows, SHA-256 verified)
- **Model:** `MDL_logistic_regression_3a24aad2` (`n=72` evaluation rows, `horizon=5`)
- **Out-of-Sample ROC-AUC:** `0.5460` vs Majority Baseline `0.5000` (`+0.0460` lift on random walk noise — below statistical significance and **not** actionable alpha)
- **Calibration:** `Brier Score = 0.2445`, `Log Loss = 0.6822`, `ECE = 0.0052`

**Scientific Caveat:** Negative or marginal OOS results on synthetic geometric random walks are expected and logged identically alongside any positive synthetic benchmarks; complexity never overrides empirical evidence.

---

## 4. Autonomous Intelligence Engine Before/After Comparison ([`benchmarks/benchmark_agent_suite.py`](../benchmarks/benchmark_agent_suite.py))

Measured directly on local SQLite WAL + offline heuristic fallback (`TSK_20261208_160209_215d15` & batch run):

| Dimension | Legacy 1-Shot (`GeminiMarketAnalyst`) | Upgraded `apexquant.agent` Orchestrator | Measured Metric |
| :--- | :--- | :--- | :--- |
| **Autonomy & Planning** | Single static prompt -> `HOLD` fallback (`0.00004s`) | Dynamic multi-step plan decomposition + 6 tool steps + verification | `6 steps planned / 6 executed`, `7.0384s` end-to-end |
| **Tool Execution & Verification** | Unbound raw class calls; no post-check | 16 typed Pydantic tools + `SelfEvaluatorVerifier` epistemic check | `verification_passed = True`, separate observed vs simulated claims |
| **Durable Crash Recovery** | In-memory asyncio loop only | Persistent `agent_tasks` + `agent_task_events` SQLite WAL recovery | `5` interrupted `RUNNING` tasks recovered in `0.13919s` |
| **Worker Queue Throughput** | Serial synchronous handlers | Bounded `ThreadPoolExecutor` queue consumer + SSE streaming | `8` multi-step tasks processed in `4.5178s` (`1.77 tasks/s`) |
| **Memory & Security** | Unversioned JSON stats only | 5-tier SHA-256 memory + `AgentPolicyGuard` injection defense | Tamper detection + OOS baseline promotion gate |
