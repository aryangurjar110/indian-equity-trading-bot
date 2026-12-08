# ARCHITECTURE — ApexQuant System Design

## 1. Architectural Overview

ApexQuant separates **Research, Validation, Storage, and Execution Simulation** into loosely coupled Python sub-packages under `indian_equity_agent/`:

```
+-----------------------------------------------------------------------------+
|                         Web Research Workstation & CLI                      |
|   web/app.py  |  web/research_api.py  |  web/research_ui.py  |  cli/main.py |
+------------------------------------+----------------------------------------+
                                     |
         +---------------------------+---------------------------+
         v                           v                           v
+------------------+      +---------------------+      +----------------------+
| Data & Storage   |      | Quantitative Engine |      | Simulation & Risk    |
|------------------|      |---------------------|      |----------------------|
| data_platform/   | ---> | intelligence/       | ---> | backtest/            |
| storage/         |      | features/           |      | risk/ (Veto Layer)   |
| market_data/     |      | regimes/            |      | execution/           |
|                  |      | research/           |      | monitoring/          |
|                  |      | models/             |      |                      |
+------------------+      +---------------------+      +----------------------+
```

## 2. Core Component Responsibilities

### A. Core Infrastructure (`core/`, `config.py`)
- `config.py`: Pydantic settings covering `MarketConfig`, `RiskConfig`, `AIConfig`, `BrokerConfig`, `StatutoryCostConfig`, `ResearchConfig`, `StorageConfig`, and `SecurityConfig`.
- `core/models.py`: Execution and market models (`Bar`, `Tick`, `Instrument`, `Order`, `Position`, `PortfolioState`, `StrategySignal`, `AIAnalysisOutput`, `RiskDecision`).
- `core/research_models.py`: Research contracts (`EpistemicStatus`, `DataProvenance`, `DataQualityReport`, `CorporateActionRecord`, `MarketEventRecord`, `HypothesisSpec`, `StatisticalTestResult`, `RegimeObservation`, `ModelArtifactMetadata`, `ExperimentRecord`).
- `core/logging_utils.py`: Structured JSON formatter and `SecretRedactingFilter`.

### B. Market Data & Storage (`data_platform/`, `storage/`, `market_data/`)
- `MarketDataPipeline` (`data_platform/__init__.py`) orchestrates multi-provider acquisition, request throttling, rate-limit backoff tracking, IST timestamp normalization, duplicate/missing/structural OHLC/staleness auditing, and versioned persistence.
- `AnalyticalDatasetStore` persists immutable snapshot files (`parquet` if `pyarrow` is installed, else `csv.gz`) keyed by SHA-256 content hashes and supports analytical SQL queries via `duckdb` (if installed) or in-memory SQLite.
- `MetadataStore` maintains SQLite (`data/research_metadata.db`, or PostgreSQL when `POSTGRES_DSN` + `psycopg` are configured) with tracked `schema_migrations`, `companies`, `dataset_versions`, `corporate_actions`, `market_events`, `experiments`, and `model_registry`.

### C. Event Intelligence, Features, Regimes, Models
- `intelligence/`: 14-class financial event taxonomy, word-boundary entity resolution (avoiding conflating sister companies such as Tata Steel vs TCS), SHA-256 deduplication, and explicit separation of `event_timestamp` vs `publication_timestamp` vs `extraction_timestamp`.
- `features/` & `indicators/`: Strictly causal technical, volatility, liquidity, benchmark contextual, fundamental, and point-in-time event features. No backward-fill (`.bfill()`) operations.
- `regimes/`: Chronological rule/Bayesian quantile classifier, diagonal GMM via EM, Forward-filtered 1D Gaussian HMM (Baum-Welch training; causal Forward filtering at inference), and K-Means clustering.
- `models/`: Baseline benchmarks (`HistoricalMeanBaseline`, `MajorityClassBaseline`), `RidgeLinearModel`, `LogisticRegressionModel`, `GradientBoostedClassifier`, `RandomForestStumpsClassifier`, `PlattProbabilityCalibrator`, and `ModelEvaluator` (classification, probability calibration, PSI/KS drift, permutation feature importance).

### D. Statistical Research, Backtesting & Independent Risk Controls
- `research/`: Descriptive statistics, correlations, t-tests, Welch/Mann-Whitney, seeded block bootstrap, HC3 OLS, EWMA/Parkinson volatility, ACF/Ljung-Box, ADF stationarity, Engle-Granger cointegration, multiple-testing adjustment (Bonferroni, Holm, Benjamini-Hochberg), Bayesian conjugate models, Market-Model Event Studies, and `ExperimentTracker`.
- `backtest/`: Next-bar-open or close fills, benchmark comparison curves, timeframe-aware annualization, NSE/Groww roundtrip charges (`IndianCostCalculator`), purged walk-forward splits (`ChronologicalSplitter`), and cost/slippage sensitivity sweeps (`BacktestResearchSuite`).
- `risk/`: Deterministic pre-trade `RiskEngine` enforcing 12 rules including `ResearchExecutionGuardRule` (which blocks live broker execution while `research_mode=True` and `allow_live_execution=False`).

## 3. Data & Control Flow Guarantees

1. **No AI Direct Order Path**: AI models produce structured telemetry or confidence scores; all simulated/order actions pass through deterministic risk checks.
2. **Causal Integrity**: All indicator transformations are causal; all model evaluations split strictly on chronological timestamps with optional purge gaps.
3. **Fail-Closed Research Posture**: Live brokerage routing is locked off in web startup and risk rules during research mode.
