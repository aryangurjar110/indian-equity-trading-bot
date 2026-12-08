# CHANGELOG — ApexQuant Transformation Log

All notable engineering, statistical, data infrastructure, security, and UI updates are documented below.

---

## [3.0.0] — 2026-12-08 (ApexQuant Research & Intelligence Infrastructure Transformation)

### Phase 0 — Repository Audit
- Created [`docs/ARCHITECTURE_AUDIT.md`](docs/ARCHITECTURE_AUDIT.md) inspecting the complete `indian_equity_agent` package, identifying `.bfill()` look-ahead leakage in indicators, fabricated spreads/circuit limits in `YFinanceSource`, hardcoded fallback IPs in `GrowwBroker`, forced live Groww auto-start in `web/app.py`, omitted `is_short` flag in `BacktestEngine`, fail-open AI consensus fallback, and production `data/` test leakage.

### Phase 1 — Engineering Foundation & Security Hardening
- **Added `core/research_models.py`**: Strict Pydantic v2 schemas (`EpistemicStatus`, `EventCategory`, `DataProvenance`, `DataQualityReport`, `CorporateActionRecord`, `MarketEventRecord`, `HypothesisSpec`, `StatisticalTestResult`, `RegimeObservation`, `ModelArtifactMetadata`, `ExperimentRecord`).
- **Added `core/logging_utils.py`**: Structured JSON log formatter + `SecretRedactingFilter` masking bearer tokens, API keys, and passwords.
- **Updated `config.py`**: Added `ResearchConfig` (`research_mode=True`, `allow_live_execution=False` default), `StorageConfig`, and `SecurityConfig`.
- **Fixed Look-Ahead Leakage (`indicators/technical.py`)**: Replaced `.bfill()` in `compute_supertrend` and `compute_vwap` with strictly causal logic; vectorized Supertrend state loop with NumPy.
- **Fixed Fabrication & Hardcoded Literals**: Removed synthetic bid/ask spread and flat ±20% circuit fabrication in `market_data/yfinance_source.py`; removed hardcoded fallback IPs and `avg_p = cur_p` fallback in `execution/groww_broker.py` (refactored duplicate SDK/REST parsing into `_parse_position_item`).
- **Hardened `web/app.py` & `web/trader_service.py`**: Replaced deprecated `@app.on_event` with `lifespan`, removed auto-start of live execution in research mode, restricted CORS, added optional Bearer auth (`_verify_api_access`) on mutating routes, stripped stack tracebacks from HTTP error responses, isolated `StrategyEvolutionEngine` files inside `state_file.parent`, and fixed `.env.example` / `render.yaml`.
- **Added Tooling**: `pyproject.toml`, `.pre-commit-config.yaml`, `docker-compose.yml`, `docs/ci.workflow.template.yml` (CI template ready to enable at `.github/workflows/ci.yml`).

### Phase 2 — Market Data & Multi-Tier Storage Infrastructure
- **Added `storage/__init__.py`**: `MetadataStore` (PostgreSQL support + local SQLite with `schema_migrations`) and `AnalyticalDatasetStore` (SHA-256 content-hashed dataset versioning via Parquet/`pyarrow` or `csv.gz` fallback, plus SQL queries via DuckDB or SQLite fallback).
- **Added `data_platform/__init__.py` & `data_platform/catalog.py`**: `MarketDataPipeline` supporting multi-provider fallback, rate-limit throttling, IST timestamp normalization, duplicate/missingness/OHLC integrity/staleness `DataQualityReport`s, and explicit `unavailable` flags without fabricating data.

### Phase 3 — Statistical Research & Experiment Management
- **Added `research/statistics.py`**: Pure numerical/statistical implementations of descriptive statistics & Jarque-Bera normality, Pearson/Spearman correlations with Fisher-z CI, one-sample & Welch two-sample $t$-tests, tie-corrected Mann-Whitney $U$, seeded IID/block bootstrap, OLS with HC3 robust errors, realized/EWMA/variance-ratio volatility, ACF & Ljung-Box, ADF stationarity, Engle-Granger cointegration, Bonferroni/Holm/Benjamini-Hochberg adjustments, and Beta-Binomial & Normal-Normal Bayesian updating.
- **Added `research/event_study.py`**: Market-model event study computing pre-event OLS alpha/beta, CAR, CAAR, cross-sectional $t$, and BMP standardized tests.
- **Added `research/experiments.py`**: Reproducible `ExperimentTracker` persisting configurations, git hashes, dataset/feature/model versions, limitations, and optional MLflow mirroring.

### Phase 4 — Event Intelligence, Features, Regimes & ML Models
- **Added `intelligence/__init__.py`**: 14-class financial taxonomy with word-boundary company resolution (`TCS` vs `TATASTEEL`), deduplication hashes, and separated event/publication/extraction timestamps.
- **Added `features/__init__.py`**: Causal `QuantFeatureEngine` computing return, volatility (realized & Parkinson), drawdown, rupee turnover, Amihud illiquidity, index beta/relative strength, fundamental, and point-in-time (`publication_timestamp <= t`) event features.
- **Added `regimes/__init__.py`**: Chronological quantile/Bayesian regime tracker, Diagonal GMM via EM, Baum-Welch Gaussian HMM with strict causal Forward-filter inference, and K-Means clustering.
- **Added `models/__init__.py` & `models/evaluation.py`**: Baselines (`HistoricalMeanBaseline`, `MajorityClassBaseline`), `RidgeLinearModel`, `LogisticRegressionModel`, `GradientBoostedClassifier`, `RandomForestStumpsClassifier`, validation-only `PlattProbabilityCalibrator`, ROC-AUC, PR-AUC, Brier, Log Loss, ECE reliability bins, permutation feature importance, and PSI/KS drift checks.

### Phase 5 — Backtesting & Independent Risk Controls
- **Updated `backtest/engine.py`, `backtest/metrics.py`, `backtest/research_backtest.py`**: Added `next_open` fill timing, partial-fill volume participation caps, fixed `is_short` statutory charge sign, dynamic timeframe annualization, benchmark comparisons, purged/embargoed walk-forward splits (`ChronologicalSplitter`), slippage/cost sensitivity sweeps, and regime performance breakdowns.
- **Updated `risk/rules.py`, `risk/engine.py`, `confidence_filter/filter.py`**: Added `DataFreshnessRule`, `ResearchExecutionGuardRule`, and fail-closed default when AI fallback occurs (`allow_ai_offline_fallback=False`).

### Phase 6 — Minimal Research Workstation UI & API
- **Added `web/research_api.py` & `web/research_ui.py`**: Mounted `/api/research/*` routes and clean 7-section Research Workstation UI at `/` and `/research` (preserving legacy terminal at `/terminal`).

### Phase 7 — Verification & Complete Documentation Suite
- Added `test_phase1_foundation.py` through `test_phase7_property_fault.py` validating causal slicing equivalence, statistical math, fault injection, cost invariants, and security access gates; authored complete 10-document engineering/research suite.
