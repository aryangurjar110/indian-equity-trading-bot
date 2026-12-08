# CHANGELOG — ApexQuant Transformation Log

All notable engineering, data, statistical, modeling, backtesting, security, and UI updates are documented below.

---

## [2.0.0] — ApexQuant V2 Quantitative Engineering Transformation (`2026-12-08`)

### Phase 1 — Core Architecture, Package Consolidation & Security Hardening
- Introduced modular `src/apexquant/` source tree with runtime-checkable `Protocol`s (`src/apexquant/core/interfaces.py`), canonical symbol utilities (`src/apexquant/core/symbols.py`), SHA-256 content/environment versioning (`src/apexquant/core/versioning.py`), and compatibility shims across `indian_equity_agent/`.
- Deduplicated `_normalize_symbol` across `risk/rules.py`, `web/trader_service.py`, `data_platform/catalog.py`, and `intelligence/`.
- Enforced constant-time `hmac.compare_digest` Bearer authentication across ALL `POST` routes in `web/research_api.py` and `/api/logs/clear` in `web/app.py`, and added sliding-window `RateLimitMiddleware` (`src/apexquant/api/security.py`).
- Fixed runtime `AttributeError` bug (`risk_decision.rejection_reason` -> `risk_decision.reason`) in `web/trader_service.py` caught by `mypy`; eliminated Bandit Medium `urllib.request.urlopen` & XML DTD/ENTITY exposure in `groww_broker.py` and `market_news.py`.
- Cleaned obsolete root Windows batch/binary clutter and added open-source community templates (`CODE_OF_CONDUCT.md`, `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md`).

### Phase 2 — Market Data Integrity, Corporate Actions & Real Multi-Tier Storage
- Built `src/apexquant/market/` (`corporate_actions.py` split/bonus/dividend historical price adjustment, `universes.py` survivorship-aware `PointInTimeUniverse`, `benchmarks.py`).
- Upgraded `src/apexquant/data/validation/auditor.py` with unexplained price-jump outlier detection (`outlier_jump_count`) and calendar-aware trading-day completeness estimation.
- Rebuilt `src/apexquant/data/storage/metadata_store.py` with genuine PostgreSQL dialect SQL via `psycopg`, honest `sqlite_fallback` reporting when PostgreSQL is unreachable, and DuckDB `read_parquet()` pushdown scans (`analytical_store.py`).

### Phase 3 — Statistical Rigor (`SciPy`/`Statsmodels`/HAC) & Declarative Feature Registry
- Added **Newey-West (Bartlett kernel) HAC** covariance matrix estimation (`ols_regression(..., hac_lags=...)`) for overlapping return regressions, MacKinnon finite-sample critical surface in `engle_granger_cointegration`, and exact `statsmodels.tsa.stattools.adfuller` integration.
- Built modular `src/apexquant/features/` (`price.py`, `volume.py`, `volatility.py`, `events.py`, `feature_registry.py`) replacing the `O(N*E)` event scan loop with `O(N log E)` binary-search `attach_point_in_time_events` and adding `garman_klass_vol_20`.
- Added decoupled `QuantitativeHypothesisRunner` (`src/apexquant/research/hypotheses.py`) and causal invariance verifier (`verify_causal_feature_invariance`).

### Phase 4 — Model Persistence, Sklearn Interop & Explainability
- Implemented zero-pickle tamper-evident JSON artifact serialization (`src/apexquant/models/persistence.py`) with SHA-256 integrity checks integrated into `QuantModelRegistry.train_and_evaluate_chronological` and `load_model()`.
- Added `SklearnHistogramGBMClassifier` adapter and 1D Partial Dependence (`partial_dependence_1d`).

### Phase 5 — Multi-Asset Event Engine & Vectorized Research Sweeps
- Built LEAN-inspired `EventClock` (`event_clock.py`), `MultiAssetPortfolioLedger` (`accounting.py` handling cash dividends and split/bonus adjustments cleanly), and `MultiAssetEventBacktester` (`engine.py`).
- Built VectorBT-inspired `VectorizedPortfolioEngine` (`vectorized.py`) enabling causal `(T x N)` matrix backtesting and fast EMA crossover parameter sweeps.

### Phase 6 — Event Intelligence Graph, Novelty & Source Disagreement
- Added subsidiary-aware `resolve_entities_with_sectors` (`src/apexquant/intelligence/entity_resolution.py`), TF-cosine novelty & causal historical analog lookup (`event_graph.py`), and primary-vs-secondary sentiment disagreement diagnostics.

### Phase 7 — Modular 12-Section Research Workstation & Observability
- Extracted frontend HTML out of Python strings into [`frontend/workstation.html`](frontend/workstation.html) with `esc()` XSS protection, inline SVG Strategy vs Benchmark plotting, and all 12 V2 sections backed by `/api/research/{overview,market-observatory,intelligence,hypothesis/evaluate,statistics/series,cointegration,models,experiments,backtest/run,observatory,reports,health,audit}`.

### Phase 8 — Benchmarking, Property-Based Fuzzing & Documentation Calibration
- Added [`benchmarks/benchmark_suite.py`](benchmarks/benchmark_suite.py), [`scripts/run_reproducible_study.py`](scripts/run_reproducible_study.py), Hypothesis property tests (`tests/test_apexquant_phase8_hypothesis.py`), and updated docs strictly with observed tool and benchmark metrics.
