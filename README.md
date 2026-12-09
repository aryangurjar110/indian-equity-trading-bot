# APEXQUANT — Disproof-First Quantitative Research & Indian Market Intelligence Infrastructure

<p align="left">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg" alt="Python 3.11 | 3.12"></a>
  <a href="rust/apexquant_rs/Cargo.toml"><img src="https://img.shields.io/badge/Rust-PyO3%200.24-CE412B.svg" alt="Rust PyO3 0.24"></a>
  <a href="https://indian-equity-trading-bot.onrender.com/"><img src="https://img.shields.io/badge/Live%20Workstation-Render-00B4D8.svg" alt="Live Workstation on Render"></a>
  <a href="FALSIFY_REPORT.md"><img src="https://img.shields.io/badge/Research%20Standard-APEXQUANT%20FALSIFY-f59e0b.svg" alt="APEXQUANT FALSIFY"></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/Default%20Posture-Paper%20%2F%20Non--Execution-10b981.svg" alt="Paper Non-Execution Default"></a>
</p>

**APEXQUANT** (`indian-equity-trading-bot`) is an open-source quantitative research laboratory, look-ahead leakage detector, econometric testing suite, and risk-gated workstation engineered specifically for **Indian Equities (NSE / BSE)**.

> **Core Thesis:** Most algorithmic trading repositories fail silently due to `.bfill()` leakage, random cross-validation splits, survivorship bias, and unmodeled brokerage/tax drag. **ApexQuant** reverses the incentive structure: its flagship **APEXQUANT FALSIFY** engine actively tries to *disprove* every trading hypothesis before a single model enters evaluation, keeping simulated results strictly isolated from real-money brokerage execution (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper`).

---

## Navigation

- [Why Quantitative Researchers & Developers Use ApexQuant](#why-quantitative-researchers--developers-use-apexquant)
- [Flagship Differentiator: APEXQUANT FALSIFY](#flagship-differentiator-apexquant-falsify)
- [Workstation & Visual Tour](#workstation--visual-tour)
- [System Architecture](#system-architecture)
- [60-Second Quickstart & Reproducible Examples](#60-second-quickstart--reproducible-examples)
- [Honest Empirical & Computational Benchmarks](#honest-empirical--computational-benchmarks)
- [Implementation Maturity & Security Boundaries](#implementation-maturity--security-boundaries)
- [Roadmap, Good First Issues & Contributing](#roadmap-good-first-issues--contributing)
- [Documentation Index](#documentation-index)

Live Deployment Blueprint (Render): **https://indian-equity-trading-bot.onrender.com/** (`/research`, `/agent`, `/aee`, `/docs`)

---

## Why Quantitative Researchers & Developers Use ApexQuant

1. **Adversarial Falsification First (`src/apexquant/falsify/`)**: Built-in canary probes deliberately inject look-ahead `.shift(-1)` / global-scaling leaks to verify detectors catch them—while rejecting noisy rules that beat in-sample training AUC yet lose out of sample.
2. **Exact Indian Equity Statutory Cost Accounting (`indian_equity_agent/execution/cost_calculator.py`)**: Models delivery (`CNC`) and intraday (`MIS`) brokerage, STT (`0.1%` both legs delivery vs `0.025%` sell intraday), NSE turnover fee, stamp duty, SEBI fees, and 18% GST—demonstrating quantitatively how thin daily signals fail real Indian transaction friction.
3. **Chronological & Leakage-Checked Data Pipelines (`src/apexquant/`)**: Separates **`OBSERVED_MARKET_DATA`**, **`STATISTICAL_ASSOCIATION`**, **`MODEL_ESTIMATE`**, **`HISTORICAL_SIMULATION`**, and **`SAMPLE_SYNTHETIC_DATA`**. Includes binary-search point-in-time event alignment (`publication_timestamp <= bar_timestamp`), split/bonus corporate-action adjustments, Parquet/DuckDB analytics, and PostgreSQL with honest `sqlite_fallback`.
4. **Baselines Beat Hype (`indian_equity_agent/models/`)**: Every complex model (L2 Logistic, Random Forest, Gradient Boosted Trees, HistGBM) is forced through purged walk-forward splits with disjoint Platt calibration and scored directly against `MajorityClassBaseline`—and negative findings are published transparently.
5. **12 Deterministic Risk Rules (`indian_equity_agent/risk/`)**: Execution safeguards live cleanly outside AI/strategy modules (`EmergencyKillSwitchRule`, `ResearchExecutionGuardRule`, IST market session gates, staleness checks, exposure & drawdown limits).
6. **Production-Ready Official Groww SDK Integration (`indian_equity_agent/execution/groww/`)**: Wraps `growwapi` with Fernet-encrypted credentials, JWT expiration inspection, sliding-window throttling (`<= 8.0 OPS < 10 OPS` SEBI retail ceiling), deterministic `order_reference_id` idempotency with timeout recovery, `SL`/`SL_M`/NSE `0.05` tick validation, paginated reconciliation, live quote/circuit enrichment into `RiskEngine`, and a `/api/broker/groww/readiness` audit gate keeping live trading locked off until explicitly authorized.
7. **Hybrid Python + Rust PyO3 Hot-Path Kernels (`rust/apexquant_rs/`)**: Rewrites ONLY profiled compute bottlenecks (chronological backtesting & cost/exit loops, `VectorizedPortfolioEngine` EMA parameter grids, 22+16 causal technical/range-vol features, OHLCV structural validation, and portfolio risk/Sharpe/Sortino accounting) in safe pure Rust exposed via **PyO3**, delivering **`1.81x–26.04x`** measured speedups with verified numerical parity (`<= ₹0.02` on ₹500k equity / `0.0` metric delta) while preserving full pure-Python fallback cleanly.

---

## Flagship Differentiator: APEXQUANT FALSIFY

Instead of tuning parameters until a backtest turns green, **APEXQUANT FALSIFY** runs a multi-stage refutation gauntlet over every hypothesis:

```text
  [1] HypothesisGenerator (6 causal factor hypotheses + custom rules)
               |
               v
  [2] LeakageAndBiasDetector: prefix-truncation invariance, future-target
      correlation probe, overfitting collapse, PSI drift, survivorship & power
               |
               v
  [3] Circular-Block Permutation Placebo Null Test & Benjamini-Hochberg FDR
               |
               v
  [4] Purged Expanding Walk-Forward vs MajorityClassBaseline (disjoint Platt)
               |
               v
  [5] 4-Tier NSE Transaction Cost Stress (0x, 1.0x+5bps, 1.5x+10bps, 2.0x+20bps)
               |
               v
  Verdict: FALSIFIED | INCONCLUSIVE | REJECTED_INVALID_DATA | SURVIVED_PROVISIONAL
```

### Real 5-Year NSE Empirical Audit ([`FALSIFY_REPORT.md`](FALSIFY_REPORT.md))

Run unsandboxed on **real observed NSE daily prices (`2021-12-10` to `2026-12-09`, `OBSERVED_MARKET_DATA`)** across `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, and `ICICIBANK.NS` (`seed=42`, `5` purged folds, `80` block permutations):

| Hypothesis ID | Verdict | OOS ROC-AUC | Model Log Loss | Base Log Loss | Placebo $p$ | BH FDR Adj $p$ | Net Mean Trade (`1.0x + 5bps`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HYP_FALSIFY_01_MOMENTUM_20D` | **FALSIFIED** | `0.4271` | `0.7115` | `0.6972` | `0.3210` | `0.2873` | `-0.5949%` |
| `HYP_FALSIFY_02_RSI_MEAN_REVERSION` | **FALSIFIED** | `0.4516` | `0.7159` | `0.6998` | `0.4444` | `0.0123` | `-0.4358%` |
| `HYP_FALSIFY_03_LOW_VOL_ANOMALY` | **FALSIFIED** | `0.4523` | `0.7119` | `0.6987` | `0.9136` | `0.2850` | `-0.6818%` |
| `HYP_FALSIFY_04_AMIHUD_ILLIQUIDITY` | **FALSIFIED** | `0.4489` | `0.7100` | `0.6987` | `0.3333` | `0.2873` | `-0.7810%` |
| `HYP_FALSIFY_05_NIFTY_REL_STRENGTH` | **FALSIFIED** | `0.4590` | `0.7065` | `0.6972` | `0.8642` | `0.2850` | `-0.7756%` |
| `HYP_FALSIFY_06_VOLUME_SURGE_BREAKOUT` | **INCONCLUSIVE** | `0.4848` | `0.7091` | `0.6981` | `0.0247` | `0.0007` | `+0.0153%` |

- **Batch Result**: **`5 FALSIFIED`**, **`1 INCONCLUSIVE`**, **`0 SURVIVED_PROVISIONAL`**, Leakage Canary `canary_passed = True`, `production_pipeline_clean = True`.
- **Key Lesson Exposed by NSE Costs**: `HYP_FALSIFY_06_VOLUME_SURGE_BREAKOUT` earned **`+0.4346%`/trade** frictionless (`+19.28%` cumulative vs `+3.93%` buy-and-hold; placebo `p=0.0247`), yet `0.4194%` roundtrip NSE delivery fees + 5 bps slippage reduced it to `+0.0153%`/trade (`-3.66%` cumulative) while L2 Logistic Log Loss trailed `MajorityClassBaseline` (`0.7091` vs `0.6981`, beating only `2/5` folds).

Reproduce on live NSE data or offline synthetic checks:
```bash
python scripts/run_falsify_study.py --days 1825 --folds 5 --permutations 80
# Deterministic synthetic verification (strictly non-evidence SAMPLE_SYNTHETIC_DATA):
python scripts/run_falsify_study.py --offline-synthetic --days 365 --folds 3 --permutations 25
```

---

## Workstation & Visual Tour

All four screenshots below were captured directly from the local running FastAPI server via headless Chrome CDP (`1440x960`):

| Trading Desk (`/`) | Research Overview (`/research`) |
| :---: | :---: |
| ![ApexQuant Trading Desk](docs/screenshots/trading_desk.png) | ![ApexQuant Research Overview](docs/screenshots/research_overview.png) |
| Real-time `^NSEI` OHLC/EMA(20/50)/volume telemetry, watchlist breadth, Groww sync boundaries, and autonomous strategy matrix | 12-section research workstation tracking versioned datasets, experiments, models, and observed `^NSEI` volatility regimes |

| APEXQUANT FALSIFY Lab (`/research?tab=research`) | Autonomous AI Agent Console (`/agent`) |
| :---: | :---: |
| ![APEXQUANT FALSIFY UI](docs/screenshots/research_falsify.png) | ![ApexQuant Agent Command Centre](docs/screenshots/agent_console.png) |
| Adversarial falsification matrix displaying bias flags (`feature_distribution_shift_psi`, `in_sample_overfitting_collapse`, `synthetic_data_non_evidence_guard`) | Persistent worker console dispatching 16 Pydantic-typed tools with live SSE execution trace and verification checks |

Empirical study charts (`2020–2026` NSE study in [`RESEARCH_STUDY.md`](RESEARCH_STUDY.md)):
[`regime_timeline.svg`](docs/figures/regime_timeline.svg) · [`feature_stability_psi.svg`](docs/figures/feature_stability_psi.svg) · [`model_comparison_regimes.svg`](docs/figures/model_comparison_regimes.svg)

---

## System Architecture

```text
+-------------------------------------------------------------------------------------+
|                   FastAPI Control Plane & Dark Workstation UI                       |
|  Trading Desk (/)  |  Research Lab (/research)  |  Agent (/agent)  |  AEE (/aee)    |
|  Auth: Constant-Time Bearer Auth (non-loopback writes) + RateLimitMiddleware        |
+------------------------------------------+------------------------------------------+
                                           |
      +------------------------------------+------------------------------------+
      v                                    v                                    v
+---------------------------+   +---------------------------+   +---------------------------+
| Data & Causal Features    |   | Quantitative & FALSIFY    |   | Simulation & Risk Gate    |
|---------------------------|   |---------------------------|   |---------------------------|
| src/apexquant/data/       |   | src/apexquant/falsify/    |   | indian_equity_agent/      |
|  OHLC/jump auditor,       |   |  HypothesisGenerator,     |   |  execution/ (Paper, Cost, |
|  Parquet/DuckDB + SQLite/ |   |  LeakageAndBiasDetector,  |   |  Groww SDK + groww/)      |
|  PostgreSQL metadata      |   |  Placebo & Cost Erosion   |   |  risk/ (12 veto rules)    |
| src/apexquant/features/   |   | indian_equity_agent/      |   | rust/apexquant_rs/ (PyO3) |
|  causal tech & binary PIT |   |  research/ (HAC, ADF, FDR)|   |  Backtest loop, EMA grid, |
|  via `apexquant_rs` Rust  |   |  models/ (Platt, SHA-256) |   |  22-col OHLCV & NSE costs |
+---------------------------+   +---------------------------+   +---------------------------+
```

---

## 60-Second Quickstart & Reproducible Examples

### Installation
```bash
git clone https://github.com/aryangurjar110/indian-equity-trading-bot.git
cd indian-equity-trading-bot

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -e ".[research,dev]"

# Optional (enabled automatically in Docker/Render): compile PyO3 Rust acceleration wheel
pip install maturin
maturin build --release --locked --interpreter python --manifest-path rust/apexquant_rs/Cargo.toml -o rust/wheels
pip install --force-reinstall --no-deps rust/wheels/apexquant_rs-*.whl
```

### Run Reproducible Offline Examples (`examples/` & `datasets/`)
All examples run 100% offline using our seeded synthetic dataset [`datasets/sample_nse_synthetic_ohlcv.csv`](datasets/sample_nse_synthetic_ohlcv.csv) (`SAMPLE_SYNTHETIC_DATA`, `1,825` rows, verified SHA-256 in [`datasets/manifest.json`](datasets/manifest.json)):

```bash
# 1. APEXQUANT FALSIFY leakage canary + noise disproof quickstart
python examples/01_quickstart_falsify.py

# 2. OHLCV data audit + prefix causality test + purged walk-forward comparison
python examples/02_causal_features_and_walkforward.py

# 3. Statutory NSE CNC Delivery vs MIS Intraday cost erosion breakdown
python examples/03_nse_cost_impact_stress.py
```

### Launch Local Workstation & Render Deployment
```bash
# Start local workstation (safe non-execution defaults: RESEARCH_MODE=true, BROKER_TYPE=paper)
PYTHONPATH=src uvicorn indian_equity_agent.web.app:app --host 127.0.0.1 --port 8000
```
- **Render Multi-Stage Docker Deployment ([`render.yaml`](render.yaml) & [`Dockerfile`](Dockerfile))**: Builds the `apexquant_rs` PyO3 wheel cleanly inside a `python:3.12-slim` + `rustup` Stage-1 builder image and ships a lightweight Stage-2 runtime image with `RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper`, and health check `/api/research/overview`. When deployed remotely, configure `APEXQUANT_API_TOKEN` in Render env vars to unlock authenticated write calls (`HTTP 401` if unset). Never commit `.env` secrets.

---

## Honest Empirical & Computational Benchmarks

Every benchmark number below was directly measured on Windows 11 (`Python 3.12.10`, 12 logical CPUs) rather than extrapolated:

### 1. Rust PyO3 (`apexquant_rs`) vs Pure Python Hot-Path Speedups ([`benchmarks/benchmark_rust_vs_python.py`](benchmarks/benchmark_rust_vs_python.py))
| Workload | Pure Python | Compiled Rust (PyO3) | Measured Speedup | Numerical Parity |
| :--- | ---: | ---: | ---: | :--- |
| Vectorized EMA crossover grid (`32` pairs x `50` x `5k` bars) | `0.9493s` (`19.37 MB`) | `0.0365s` (`3.83 MB`) | **`26.04x` faster** | Return delta `0.00%` |
| Chronological sensitivity sweep (`1k` bars x `6` configs) | `2.4744s` (`2.34 MB`) | `0.1034s` (`1.52 MB`) | **`23.92x` faster** | Final capital delta `₹0.02` |
| `extract_features` (`22` indicators x `100k` rows) | `0.6590s` | `0.0903s` | **`7.29x` faster** | Supertrend diff `0.0` |
| Portfolio Sharpe/Sortino/DD metrics (`100k` pts, `10k` trades) | `0.0512s` (`11.70 MB`) | `0.0158s` (`1.76 MB`) | **`3.25x` faster** | Sharpe delta `0.0` |
| `audit_ohlcv_dataframe` + `FeatureRegistry` (`100k` rows) | `0.0671s` / `0.2054s` | `0.0312s` / `0.1065s` | **`2.15x` / `1.93x`** | Exact row & float parity |
| `simulate_weights` matrix (`5k` bars x `50` assets) | `0.0202s` | `0.0111s` | **`1.81x` faster** | Equity diff `₹0.00` |

### 2. Data Engineering & Analytical Store Throughput ([`benchmarks/benchmark_suite.py`](benchmarks/benchmark_suite.py) on 50,000 rows, `seed=42`)
| Workload | Benchmark Winner | Measured Baseline | Measured Result |
| :--- | :--- | :--- | :--- |
| Rolling feature computation (`50k` rows) | **NumPy 2D Matrix (`0.0005s`, `0.77 MB`)** | Pandas GroupBy (`0.0481s`), Polars (`0.0891s`) | **`96x` faster** than Pandas |
| Analytical SQL aggregation (`50k` rows) | **DuckDB `:memory:` (`0.0791s`, `0.16 MB`)** | SQLite `:memory:` (`0.9869s`, `16.09 MB`) | **`12.48x` faster** SQL scans |
| Parquet write + filtered scan (`50k` rows) | **DuckDB `read_parquet` (`0.0829s`, `4.33 MB`)** | PyArrow write (`3.8743s`, `18.02 MB`) | Fast filtered columnar queries |
| Parameter sweep (`600 bars x 6 grids`) | **`VectorizedPortfolioEngine` (`0.0529s`, `0.16 MB`)** | `BacktestEngine` (`3.4110s`, `1.85 MB`) | **`64.48x` speedup** |

### 3. Flagship NSE Regime & Feature Stability Study ([`RESEARCH_STUDY.md`](RESEARCH_STUDY.md), `2020–2026`, `8,435` real rows)
- **Regime Volatility Separation**: Causal 2-state HMM filtering separated future 5-day annualized realized volatility out of sample (**21.80% High-Vol vs 10.95% Low-Vol**, Welch $t = 4.2002$, $p = 0.000471$, Hedges' $g = 1.6303$).
- **Distribution Non-Stationarity**: **11 of 12** engineered features exhibited statistically significant distribution drift across 2020–2023 vs 2023–2026 (`BH FDR < 0.05`), led by 60d rolling volatility (`PSI = 1.1127`) and Amihud illiquidity (`PSI = 1.0792`).
- **Baselines vs Complex ML**: Across `n = 2,930` OOS rows, **`MajorityClassBaseline` (`Log Loss = 0.6999`, `ROC-AUC = 0.5000`) outperformed** `LogisticL2` (`0.7047`, AUC `0.4976`), `RandomForest` (`0.7040`, AUC `0.4774`), and `GradientBoost` (`0.7043`, AUC `0.4798`), winning or tying `6/8` purged folds.

---

## Implementation Maturity & Security Boundaries

| Component | Status | Verified Capabilities & Honest Limitations |
| :--- | :---: | :--- |
| **FALSIFY Engine, Leakage Probes & Data Storage** | **Implemented & Tested** | Prefix causality, target correlation, BH FDR, NSE statutory drag, SQLite/Postgres + DuckDB/Parquet |
| **Econometrics, Causal Regimes & Simulation** | **Implemented & Tested** | Newey-West HAC, ADF, cointegration, forward HMM, `EventClock` + NumPy sweeps |
| **Trading Desk (`/`), Groww API Suite & Risk Engine** | **Implemented & Tested** | Encrypted vault, idempotency ledger, `<= 8 OPS` SEBI throttle, `dry_run` order validator, readiness audit (`/api/broker/groww/readiness`), live trading locked off by default |
| **AI Agent (`/agent`) & AEE Engine (`/aee`)** | **Experimental / Local** | Worker recovery & worktree tests verified locally; LLM completions require `GEMINI_API_KEY` |
| **GitHub Actions Workflow** | **Template Ready** | Production workflow at [`docs/ci.workflow.template.yml`](docs/ci.workflow.template.yml); requires `workflow` OAuth scope to activate under `.github/workflows/` |
| **Survivorship-Free NSE Constituents & L1 Order Book** | **Planned** | Free Yahoo feeds omit delisted/merged tickers (e.g., `HDFC.NS`, `MINDTREE.NS`) & bid/ask order-book depth |

### Verification Commands
```bash
ruff check src indian_equity_agent tests benchmarks scripts examples
mypy --check-untyped-defs src indian_equity_agent
bandit -c pyproject.toml -ll -r src indian_equity_agent
# Verify compiled PyO3 Rust parity & benchmark script
pytest tests/test_rust_equivalence_and_parity.py -v
python benchmarks/benchmark_rust_vs_python.py
# Core FALSIFY, Groww & Regression Suites
pytest tests/test_apexquant_falsify.py tests/test_groww_production_integration.py tests/test_audit_regression_fixes.py -v
# Full suite (180 passed; 4 legacy Windows ProactorEventLoop socketpair tests excluded on Windows)
pytest tests indian_equity_agent/tests -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints" -q
```

---

## Roadmap, Good First Issues & Contributing

Contributions from researchers, Python engineers, and Indian market practitioners are welcome! Start by reading:
- **[`ROADMAP.md`](ROADMAP.md)** — Near/mid/long-term architecture goals plus **scoped `Good First Issue` tasks** (2027 NSE holidays, extreme-Sharpe canary detector, Dossier download buttons, HMM walkthrough example).
- **[`CONTRIBUTING.md`](CONTRIBUTING.md)** — Setup, causal/non-execution rules, test isolation conventions, and PR checklist.
- **[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)** — Scientific candor and community standards (`MIT` Licensed under [`LICENSE`](LICENSE)).

---

## Documentation Index

| Document | Topic |
| :--- | :--- |
| [`FALSIFY_REPORT.md`](FALSIFY_REPORT.md) | Autonomous 5-year NSE falsification & cost-erosion report |
| [`RESEARCH_STUDY.md`](RESEARCH_STUDY.md) | Empirical NSE market regime & feature PSI stability study |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) & [`docs/ARCHITECTURE_AUDIT.md`](docs/ARCHITECTURE_AUDIT.md) | Component design, protocols, data lineage & dependency map |
| [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md) | Purged walk-forward validation, HAC errors & falsification standards |
| [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) & [`DATA_INTEGRITY_REPORT.md`](DATA_INTEGRITY_REPORT.md) | Feature definitions, OHLC/jump auditing & survivorship gaps |
| [`MODEL_CARD.md`](MODEL_CARD.md) & [`MODEL_EVALUATION_REPORT.md`](MODEL_EVALUATION_REPORT.md) | Baseline parity, calibration diagnostics & failure modes |
| [`SECURITY.md`](SECURITY.md) & [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) | API auth guards, encrypted vaults, Bandit scan & execution locks |
| [`docs/GROWW_INTEGRATION_READINESS.md`](docs/GROWW_INTEGRATION_READINESS.md) | Official Groww Trade API architecture, SEBI retail algo compliance & readiness gates |
| [`TESTING_STRATEGY.md`](TESTING_STRATEGY.md) & [`TEST_RESULTS.md`](TEST_RESULTS.md) | Test architecture, property fuzzing & executed counts |
| [`AUDIT_REPORT.md`](AUDIT_REPORT.md), [`FIX_LOG.md`](FIX_LOG.md), [`CHANGELOG.md`](CHANGELOG.md) | Historical deep audit findings, bug fixes & release log |
