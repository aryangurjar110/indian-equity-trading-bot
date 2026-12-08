# APEXQUANT — Quantitative Research and Market Intelligence Infrastructure for Indian Equities

ApexQuant is a modular quantitative research, market data validation, econometric analysis, model evaluation, and historical simulation platform for **Indian Equities (NSE/BSE)**.

> **Research Disclaimer & Epistemic Standard:**  
> ApexQuant strictly separates **observed market data**, **statistical associations**, **model estimates**, **research hypotheses**, **historical simulations**, and **verified outcomes**. Nothing in this codebase guarantees future profitability, zero-loss outcomes, or causal validity. Real-money order execution is disabled by default (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`).

---

## Key Capabilities & Current Maturity

| Capability Area | Module | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Core Schemas & Logging** | `core/models.py`, `core/research_models.py`, `core/logging_utils.py` | **Implemented** | Pydantic v2 contracts, secret redaction filter, JSON log formatting |
| **Data Platform & Quality** | `data_platform/`, `market_data/validator.py`, `calendar.py` | **Implemented** | Multi-provider fallback, IST normalization, OHLC/duplicate/staleness audits, SHA-256 dataset versioning |
| **Storage Layer** | `storage/__init__.py` | **Implemented (Hybrid)** | SQLite metadata + schema migrations with optional PostgreSQL; CSV.gz/Parquet + SQLite/DuckDB analytical store |
| **Event Intelligence** | `intelligence/__init__.py` | **Implemented (Rule-based)** | 14-class financial taxonomy, entity resolution, deduplication, event vs publication timestamps |
| **Causal Feature Engine** | `features/__init__.py`, `indicators/technical.py` | **Implemented** | Strict causal OHLCV, Parkinson vol, Amihud illiquidity, index beta, point-in-time event features |
| **Statistical Research** | `research/statistics.py`, `research/event_study.py` | **Implemented** | Hypothesis testing, HC3 OLS, ADF, Engle-Granger cointegration, BH/Holm/Bonferroni, Bayesian conjugate updates, Market-Model Event Studies |
| **Regime Research** | `regimes/__init__.py` | **Implemented** | Chronological quantile/Bayesian smoothing, Diagonal GMM EM, Forward-filtered Gaussian HMM, K-Means |
| **Models & Calibration** | `models/__init__.py`, `models/evaluation.py` | **Implemented** | Baselines (Mean/Majority), Ridge, L2 Logistic, Gradient Boosted Stumps, Random Forest Stumps, Platt Calibration, PSI/KS drift |
| **Experiment Registry** | `research/experiments.py` | **Implemented** | SQLite experiment metadata store + optional MLflow dual-logging |
| **Walk-Forward Backtesting** | `backtest/engine.py`, `backtest/research_backtest.py` | **Implemented** | Next-bar-open or close fills, NSE/Groww cost modeling, benchmark comparison, purged CV splits, cost/slippage sweeps |
| **Deterministic Risk Layer** | `risk/engine.py`, `risk/rules.py`, `risk/position_sizer.py` | **Implemented** | 12 deterministic pre-trade checks incl. `ResearchExecutionGuardRule` |
| **Research Workstation UI** | `web/research_api.py`, `web/research_ui.py` | **Implemented** | FastAPI research endpoints and 7-section web UI |
| **Exchange/RBI Live Feeds** | `data_platform/catalog.py` | **Partial / Extensible** | Free Yahoo Finance lacks NSE L1 depth and historical fundamentals with filing timestamps; RBI macro API not connected |

---

## System Quick Start

### 1. Environment Configuration
```bash
cp indian_equity_agent/.env.example .env
```
By default, `RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, and `BROKER_TYPE=paper`.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
# Optional full research & QA toolchain:
pip install -e ".[research,dev]"
```

### 3. Run the Research Workstation
```bash
uvicorn indian_equity_agent.web.app:app --host 127.0.0.1 --port 8000
```
Open **[http://localhost:8000](http://localhost:8000)** to access the ApexQuant Research Workstation (Legacy simulation view remains accessible at `/terminal`).

### 4. Run Backtests & Diagnostics via CLI
```bash
python -m indian_equity_agent.cli.main status
python -m indian_equity_agent.cli.main backtest --symbols RELIANCE.NS,TCS.NS --strategy trend_following --days 180
python -m indian_equity_agent.cli.main paper-trade --symbol RELIANCE --use-mock
```

### 5. Run Verification Tests
```bash
pytest indian_equity_agent/tests -v
```
*(See `TESTING_STRATEGY.md` for details on offline unit tests vs asyncio/network-restricted environments.)*

### 6. Start the Research Workstation & API Locally or via Docker
```bash
uvicorn indian_equity_agent.web.app:app --host 0.0.0.0 --port 8000
```
Or launch the multi-service stack (API + PostgreSQL + MLflow-compatible artifact configuration):
```bash
docker compose up --build
```
Once started:
- **Quantitative Research Workstation**: `http://localhost:8000/` and `http://localhost:8000/research`
- **Legacy Simulation / Execution Terminal**: `http://localhost:8000/terminal`
- **Research Overview API**: `http://localhost:8000/api/research/overview`
- **System Status API**: `http://localhost:8000/api/status`
- **OpenAPI Docs**: `http://localhost:8000/docs`

---

## Cloud Deployment (Render)

ApexQuant is configured for blueprint deployment on Render via `render.yaml`:
- **Live Web Application**: https://indian-equity-trading-bot.onrender.com
- **Research Workstation UI**: https://indian-equity-trading-bot.onrender.com/research
- **System Status Endpoint**: https://indian-equity-trading-bot.onrender.com/api/status
- **Research Overview Endpoint**: https://indian-equity-trading-bot.onrender.com/api/research/overview

> **Safety Default in Production Blueprint (`render.yaml`)**: Deployed with `RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, and `BROKER_TYPE=paper`. Real-money brokerage execution remains disabled unless explicitly unlocked via operator environment configuration.

---

## Core System Components

| Subsystem | Package | Key Capabilities |
|---|---|---|
| **Core & Logging** | `indian_equity_agent/core/` | Strict Pydantic v2 research contracts (`ResearchConfig`, `StorageConfig`, `SecurityConfig`), secret-redacting log filter, JSON structured logging |
| **Data Platform & Storage** | `indian_equity_agent/data_platform/`, `storage/` | Multi-provider market data pipeline, rate-limit backoff, duplicate/missing/OHLC/staleness auditing, SQLite/PostgreSQL metadata store & Parquet/DuckDB analytical store |
| **Event Intelligence & Features** | `indian_equity_agent/intelligence/`, `features/` | Structured financial event taxonomy, timestamp-aware feature extraction, look-ahead leakage prevention |
| **Statistical Research & Regimes** | `indian_equity_agent/research/`, `regimes/` | Hypothesis tests, bootstrap CIs, multiple-testing corrections, event study workflows, chronological experiment tracking, HMM/GMM/volatility regime classification |
| **Quantitative Models** | `indian_equity_agent/models/` | Baseline and tree/linear models, calibration diagnostics, ROC-AUC/PR-AUC/Brier/Log-loss evaluation |
| **Backtesting & Risk Controls** | `indian_equity_agent/backtest/`, `risk/` | Strictly causal simulation (no `.bfill()` indicator leakage), Indian statutory transaction-cost & slippage modeling, chronological splits, cost sensitivity suite, `DataFreshnessRule`, `ResearchExecutionGuardRule`, fail-closed offline `ConfidenceFilter` |
| **Research Web & API** | `indian_equity_agent/web/` | FastAPI lifespan-managed app (23 routes), interactive Research Workstation UI, Bearer-token protection on mutating routes |

### Scientific Integrity & Disclaimers
- Historical backtests and paper simulations are **research artifacts only** and are **not** guarantees of future performance.
- Statistical associations detected in market or news features do **not** constitute proof of causation.
- All automated execution defaults to isolated paper simulation (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`).

---

## Documentation Suite

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Modular system architecture, storage layers, and execution safeguards
- [`docs/ARCHITECTURE_AUDIT.md`](docs/ARCHITECTURE_AUDIT.md) — Phase 0 baseline audit of pre-transformation codebase defects
- [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md) — Statistical tests, causality rules, multiple-testing, and event-study design
- [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) — Domain schemas, feature formulas, event taxonomy, and storage tables
- [`MODEL_CARD.md`](MODEL_CARD.md) — Baselines, linear/tree models, calibration, and failure modes
- [`RISK_AND_LIMITATIONS.md`](RISK_AND_LIMITATIONS.md) — Deterministic risk controls and empirical data limitations
- [`TESTING_STRATEGY.md`](TESTING_STRATEGY.md) — Verification matrix, causality regression tests, and CI workflow
- [`SECURITY.md`](SECURITY.md) — Credential management, log redaction, authentication, and non-live safety defaults
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Code standards, linters, type checks, and contribution guidelines
- [`CHANGELOG.md`](CHANGELOG.md) — Incremental transformation changelog
