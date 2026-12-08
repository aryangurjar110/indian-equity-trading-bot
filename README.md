# APEXQUANT — Quantitative Research and Indian Market Intelligence Infrastructure

ApexQuant is an open-source modular quantitative research, market data validation, econometric hypothesis testing, model evaluation, and historical simulation platform focused on **Indian Equities (NSE/BSE)**.

> **Epistemic Standard & Non-Execution Guarantee:**  
> ApexQuant explicitly distinguishes **observed market data**, **statistical associations**, **model estimates**, **research hypotheses**, and **historical simulations**. Correlation never implies causation, model confidence scores are not guaranteed outcomes, backtests do not guarantee future returns, and real-money brokerage execution is disabled by default (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper`).

---

## Architecture Overview

ApexQuant V2 pairs a clean `src/apexquant/` research package with backward-compatible `indian_equity_agent/` adapters, a **Trading Desk & Groww Execution Console** (`/` — `frontend/trading_dashboard.html`), and a **12-view Research Workstation** (`/research` — `frontend/workstation.html`):

| Subsystem | Location | Implemented Capabilities |
| :--- | :--- | :--- |
| **Core & Contracts** | [`src/apexquant/core/`](src/apexquant/core/) | Runtime-checkable `Protocol` interfaces, Pydantic v2 domain/research contracts, canonical NSE/BSE symbol normalizer, SHA-256 config/dataframe versioning, secret-redacting JSON logs |
| **Indian Market Data & Storage** | [`src/apexquant/market/`](src/apexquant/market/), [`src/apexquant/data/`](src/apexquant/data/) | Split/bonus/dividend historical price adjusters, `PointInTimeUniverse` survivorship audits, jump-outlier & OHLC auditing, Parquet (`pyarrow`), DuckDB `read_parquet()`, SQLite & PostgreSQL dialect persistence |
| **Event Intelligence & Features** | [`src/apexquant/intelligence/`](src/apexquant/intelligence/), [`src/apexquant/features/`](src/apexquant/features/) | 14-class financial taxonomy, subsidiary/sector entity resolution, TF-cosine novelty & causal historical analogs, primary-vs-secondary disagreement, `FeatureRegistry`, `O(N log E)` binary-search PIT event joins |
| **Statistical Research & Regimes** | [`src/apexquant/research/`](src/apexquant/research/), [`indian_equity_agent/research/`](indian_equity_agent/research/) | Parametric/non-parametric tests cross-checked against `scipy`, Newey-West HAC & White HC3 OLS regressions, MacKinnon ADF & Engle-Granger cointegration, BH/Holm/Bonferroni multiple testing, Bayesian updating, Market-Model Event Studies, chronological HMM/GMM regimes |
| **Model Laboratory** | [`src/apexquant/models/`](src/apexquant/models/), [`indian_equity_agent/models/`](indian_equity_agent/models/) | Baselines (`MajorityClass`, `HistoricalMean`), Ridge, L2 Logistic, pure-NumPy & `scikit-learn` HistGBM models, Platt calibration, PSI/KS drift, 1D partial dependence, tamper-evident SHA-256 JSON weight persistence |
| **Event & Vectorized Simulation** | [`src/apexquant/backtesting/`](src/apexquant/backtesting/), [`indian_equity_agent/backtest/`](indian_equity_agent/backtest/) | Multi-asset `EventClock` + `MultiAssetPortfolioLedger` (cash dividends & split accounting), NSE/Groww statutory fees, `VectorizedPortfolioEngine` matrix sweeps, purged walk-forward splits |
| **Deterministic Risk & Safeguards** | [`indian_equity_agent/risk/`](indian_equity_agent/risk/) | 12 non-bypassable rules including `ResearchExecutionGuardRule`, `DataFreshnessRule`, and fail-safe persistent `KillSwitch` |
| **API Security, Trading Desk, Agent & Workstation UIs** | [`src/apexquant/agent/`](src/apexquant/agent/), [`src/apexquant/api/`](src/apexquant/api/), [`frontend/`](frontend/) | **Autonomous AI Orchestrator** (`DynamicPlanner`, 16-tool `ToolRegistry`, `SelfEvaluatorVerifier`, 5-tier SHA-256 memory, durable SQLite/Postgres worker & crash recovery, `/api/v1/agent/*` REST + SSE, `/agent` Command Centre), plus Fernet Groww credential vault, Trading Desk (`/`), Bearer auth, and `/research` workstation |

---

## System Quick Start

### 1. Environment Configuration
```bash
cp indian_equity_agent/.env.example .env
```
By default, `RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, and `BROKER_TYPE=paper`.

### 2. Install Dependencies
Core runtime & PaaS deployment dependencies:
```bash
pip install -r requirements.txt
```
Full quantitative research & QA toolchain (`scipy`, `statsmodels`, `scikit-learn`, `duckdb`, `pyarrow`, `mlflow`, `polars`, `hypothesis`, `pytest-cov`, `ruff`, `mypy`, `bandit`):
```bash
pip install scipy statsmodels scikit-learn duckdb pyarrow mlflow polars pytest pytest-cov hypothesis ruff mypy bandit httpx
```

### 3. Start the Research Workstation & API
```bash
PYTHONPATH=src uvicorn indian_equity_agent.web.app:app --host 127.0.0.1 --port 8000
```
Or via Docker Compose:
```bash
docker compose up --build
```
Endpoints & Services:
- **Trading Desk & Groww Console**: `http://127.0.0.1:8000/` (and `/terminal`)
- **Autonomous Agent Command Centre**: `http://127.0.0.1:8000/agent`
- **12-Section Research Workstation**: `http://127.0.0.1:8000/research`
- **OpenAPI Schema & Agent V1 API**: `http://127.0.0.1:8000/docs` and `/api/v1/agent/*`
- **Standalone Agent Worker Process**: `PYTHONPATH=src python -m apexquant.agent.worker`

### 4. Run Reproducible Research, Benchmarks & Verification Suite
```bash
python benchmarks/benchmark_suite.py
python benchmarks/benchmark_agent_suite.py
python scripts/run_reproducible_study.py
pytest tests indian_equity_agent/tests -v --cov=src/apexquant --cov=indian_equity_agent
```

### Measured Benchmark Highlights (Windows 11, Python 3.12, 12 CPUs — see [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md))
- **Vectorized Matrix vs Event Loop (6 EMA grids x 600 bars)**: `0.0468s` vs `3.8225s` (`81.68x` speedup).
- **DuckDB vs SQLite (`:memory:` SQL aggregation over 50k rows)**: `0.0763s` vs `1.0699s` (`14.0x` speedup).
- **NumPy `(T x N)` matrix return/vol pipeline (50k rows)**: `0.0007s` vs `0.0636s` Pandas.

---

## Cloud Deployment (Render)

Configured via [`render.yaml`](render.yaml) in safe research non-execution mode:
- **Live Web Application**: https://indian-equity-trading-bot.onrender.com
- **Research Workstation**: https://indian-equity-trading-bot.onrender.com/research
- **System Status**: https://indian-equity-trading-bot.onrender.com/api/status
- **Research Health & Storage**: https://indian-equity-trading-bot.onrender.com/api/research/health

---

## Documentation Suite

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Target dual-layer layout, interfaces, and control invariants
- [`docs/ARCHITECTURE_AUDIT.md`](docs/ARCHITECTURE_AUDIT.md) — Phase 0 baseline repository defect inventory
- [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) — Hardware specs, throughput/SQL/backtest timings, and OOS baseline benchmarks
- [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md) — Statistical tests, HAC covariance, multiple-testing, and event studies
- [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) — Schemas, feature catalog, event taxonomy, and database tables
- [`MODEL_CARD.md`](MODEL_CARD.md) — Baseline/ML models, calibration, explainability, and failure modes
- [`RISK_AND_LIMITATIONS.md`](RISK_AND_LIMITATIONS.md) — Deterministic risk rules and free-feed/survivorship limitations
- [`TESTING_STRATEGY.md`](TESTING_STRATEGY.md) — Multi-phase testing strategy, Hypothesis properties, and CI checks
- [`SECURITY.md`](SECURITY.md) — Auth, rate-limiting, redaction, and safe default guarantees
- [`CONTRIBUTING.md`](CONTRIBUTING.md) & [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) — Contribution workflow and standards
- [`CHANGELOG.md`](CHANGELOG.md) — Version transformation log
