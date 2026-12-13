# CHANGELOG — ApexQuant Transformation Log

All notable engineering, data, statistical, modeling, backtesting, security, and UI updates are documented below.

---

## [3.4.0] — Repository Simplification, Quant Engine Integration & Clean Deployment (`2026-12-13`)

### Core Integration
- **Full quantitative engine wired into autonomous trading loop**: Rust PyO3 kernels (`apexquant_rs`), ML models (`SklearnHistogramGBMClassifier`), multi-asset backtester (`MultiAssetEventBacktester`), and causal feature extraction now directly power live/paper trade decisions in `AutonomousTraderService`.
- **Clean separation preserved**: Research modules (`src/apexquant/falsify/`, `src/apexquant/research/`, `src/apexquant/models/`, `src/apexquant/backtesting/`) remain available for offline study while the execution layer (`indian_equity_agent/`) uses only what it needs for real-time decisions.

### Repository Cleanup
- Removed experimental bloat: `src/apexquant/agent/`, `src/apexquant/aee/`, `src/apexquant/intelligence/`, unused frontend consoles (`agent_console.html`, `aee_console.html`, `workstation.html`), and 13 broken test files referencing deleted modules.
- Consolidated to single clean dashboard: `frontend/trading_dashboard.html` — institutional trading desk with Start/Stop, Groww sync, risk controls, live P&L, blotter, and charts.

### Verification & Deployment
- **All 90 tests pass** (unit + integration across strategies, risk, broker, trader service, backtesting, features, market data).
- Code quality clean: `ruff` (0 errors), `mypy` (0 errors), `bandit` (0 issues).
- Docker/Render health check updated to `/api/status` — live deployment verified at `https://indian-equity-trading-bot.onrender.com/` (HTTP 200).
- Documentation rewritten: `README.md` now explains the system in plain language with honest benchmarks and clear structure.

---

## [3.3.0-rust] — Selective Rust + PyO3 Performance Migration (`2026-12-09`)

### Compiled Rust Acceleration Crate (`rust/apexquant_rs/` + `src/apexquant/_rust_backend.py`)
- **Profiled Bottleneck Targets Only**: Preserved all high-level FastAPI routes, FALSIFY scientific logic, AI/Agent/AEE workflows, and 12 deterministic risk rules in Python while rewriting only compute-dense numeric kernels into safe pure Rust (`pyo3 0.24.2`, zero `unsafe` blocks, GIL-released `py.allow_threads` execution, `PyBuffer` + `PyBytes` array exchange):
  - **`backtest.rs`**: `run_chronological_trade_sim_rs` (stateful bar-by-bar simulation with slippage, `PositionSizer` fractional sizing, `ExitManager` stop/target/1.5R trailing SL/15:15 MIS squareoff precedence, liquidity caps, and exact NSE charges), `run_ema_crossover_grid_rs` (`8M+` bar EMA grid sweep with cached unique windows), and `simulate_weights_rs` (`T x N` portfolio simulation).
  - **`features.rs`**: `compute_extract_features_packed_rs` (22 indicators + Supertrend bar-by-bar state machine), `compute_market_features_packed_rs` (16 `FeatureRegistry` causal indicators), and `audit_ohlcv_arrays_rs` (1-pass structural OHLCV invariant & outlier jump scanner). Also fixed a subtle Python NaN-row masking omission in `src/apexquant/data/validation/auditor.py` and missing `product=final_prod` on forced final exits in `indian_equity_agent/backtest/engine.py`.
  - **`portfolio.rs`**: `calculate_performance_metrics_rs` (drawdown duration, `ddof=1` Sharpe/Sortino/Calmar, benchmark excess & Information Ratio) and `calculate_single_leg_costs_rs` / `calculate_roundtrip_costs_rs`.
- **Transparent Fallback & Telemetry**: All accelerated modules retain `use_rust: bool = True` and cleanly fall back to original pure-Python implementations if `apexquant_rs` is absent; `/api/research/health` and `/api/research/reports` report active Rust extension status via `get_environment_manifest()`.
- **Multi-Stage Render Deployment & Parity Verification**: Updated [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml) to multi-stage Rust+Python Docker builds (`rust-builder` -> slim runtime image) with [`benchmarks/benchmark_rust_vs_python.py`](benchmarks/benchmark_rust_vs_python.py) (`1.81x–26.04x` verified speedups) and [`tests/test_rust_equivalence_and_parity.py`](tests/test_rust_equivalence_and_parity.py) (`17 passed`).

---

## [3.2.0-groww] — Official Groww Trade API Production Readiness (`2026-12-09`)

### New Modular Groww Capabilities (`indian_equity_agent/execution/groww/`)
- **`resilience.py`**: Added `TokenBucketRateLimiter` (`<= 8 OPS < 10 OPS` SEBI retail ceiling), persistent `OrderIdempotencyLedger` (18-char `order_reference_id`, duplicate-intent blocking), error classifiers (`is_auth_error`, `is_ip_whitelist_error`, `is_transient_error`), and `execute_with_backoff`.
- **`orders.py`**: Added `GrowwOrderValidator` supporting `MARKET`, `LIMIT`, `SL`, and `SL_M` mapping, `0.05` NSE tick rounding, lot & circuit validation, paginated order normalization, and `reconcile_orders_against_broker()`.
- **`market_data.py`**: Added `GrowwMarketDataAdapter` (`get_quote`, `get_ltp_batch`, `get_ohlc_batch`, `get_historical_candles`, `get_instrument`) and managed `GrowwFeedSessionManager`.
- **`compliance.py`**: Added `inspect_jwt_claims` expiry decoding and `GrowwComplianceAuditor` verifying session tokens, segment permissions, static IP whitelist, OPS limits, KillSwitch, and live authorization locks.
- **`GrowwBroker`, `TraderService` & `app.py`**: Added thread-safe `_ensure_client`, `refresh_session`, crash/timeout recovery via `get_order_status_by_reference`, `modify_order`, paginated `get_orders`, `reconcile_orders`, `check_order_margin`, `enforce_live_authorization=True` broker-layer lock, RiskEngine enrichment with live Groww quote/circuit bands, and `/api/broker/groww/{readiness,refresh,market/{symbol},orders/validate,reconcile}` routes documented in [`docs/GROWW_INTEGRATION_READINESS.md`](docs/GROWW_INTEGRATION_READINESS.md) and tested cleanly in [`tests/test_groww_production_integration.py`](tests/test_groww_production_integration.py).

---

## [3.1.1-oss] — Open-Source Transformation, Discoverability & Reproducibility (`2026-12-09`)

### Open-Source Governance, Metadata & Discoverability
- Added root MIT [`LICENSE`](LICENSE) (`Copyright (c) 2026 Aryan Gurjar`), full Contributor Covenant v2.1 [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and structured [`ROADMAP.md`](ROADMAP.md) featuring scoped `Good First Issue` starter tasks.
- Upgraded [`CONTRIBUTING.md`](CONTRIBUTING.md), [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/config.yml) (`config.yml`, `feature_request.md`, `bug_report.md`, `research_proposal.md`), [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md), and [`.pre-commit-config.yaml`](.pre-commit-config.yaml).
- Upgraded [`pyproject.toml`](pyproject.toml) to `version = "3.1.0"` with PyPI keywords, classifiers, MIT license metadata, and repository/issue/docs URLs.
- Enhanced [`docs/ci.workflow.template.yml`](docs/ci.workflow.template.yml) with Python 3.11/3.12 matrix checks, Ruff lint across `examples/`, Bandit security audit, Mypy type checks, example verification scripts, and Linux full pytest execution.

### Reproducible Examples, Sample Dataset, Visual Tour & README
- Added [`scripts/generate_sample_dataset.py`](scripts/generate_sample_dataset.py), [`datasets/sample_nse_synthetic_ohlcv.csv`](datasets/sample_nse_synthetic_ohlcv.csv) (`1,825` seeded synthetic OHLCV rows), [`datasets/manifest.json`](datasets/manifest.json), and [`datasets/README.md`](datasets/README.md).
- Added standalone runnable examples under [`examples/`](examples/README.md): [`01_quickstart_falsify.py`](examples/01_quickstart_falsify.py), [`02_causal_features_and_walkforward.py`](examples/02_causal_features_and_walkforward.py), and [`03_nse_cost_impact_stress.py`](examples/03_nse_cost_impact_stress.py).
- Captured verified UI screenshots into [`docs/screenshots/`](docs/screenshots/research_falsify.png) (`trading_desk.png`, `research_overview.png`, `research_falsify.png`, `agent_console.png`) and fixed `check_name` vs `code` rendering for FALSIFY bias flags inside [`frontend/workstation.html`](frontend/workstation.html) plus `?tab=` deep-linking.
- Refreshed [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) with live `benchmarks/benchmark_suite.py` results and rebuilt [`README.md`](README.md) with architecture diagram, screenshots, FALSIFY showcase, honest empirical benchmarks, and verified zero-broken links.

---

## [3.1.0-falsify] — APEXQUANT FALSIFY Autonomous Scientific Falsification Engine (`2026-12-09`)

### New Capabilities & Architecture
- **Autonomous Falsification Package (`src/apexquant/falsify/`)**: Built [`contracts.py`](src/apexquant/falsify/contracts.py), [`generator.py`](src/apexquant/falsify/generator.py) (`HypothesisGenerator` generating 6 diverse causal factor hypotheses + custom hypotheses), [`bias_detector.py`](src/apexquant/falsify/bias_detector.py) (`LeakageAndBiasDetector` verifying prefix-truncation causality, future-target correlation probes, overfitting gaps, PSI drift, survivorship warnings, and statistical sample power), [`engine.py`](src/apexquant/falsify/engine.py) (`ApexQuantFalsifyEngine` running next-bar-open evaluation, block-permutation placebo null tests, purged walk-forward splits with disjoint Platt calibration, cross-hypothesis Benjamini-Hochberg FDR control, 4-tier Indian statutory cost erosion, and `probe_synthetic_leakage_detection()` canaries), and [`reporter.py`](src/apexquant/falsify/reporter.py).
- **Storage, API, Agent & Workstation Integration**:
  - Upgraded [`src/apexquant/data/storage/metadata_store.py`](src/apexquant/data/storage/metadata_store.py) to `SCHEMA_VERSION = 3` with persistent `falsify_reports` SQLite/PostgreSQL storage (`save_falsify_report`, `list_falsify_reports`, `get_falsify_report`).
  - Added `/api/research/falsify/run`, `/api/research/falsify/leakage-probe`, `/api/research/falsify/reports`, and `/api/research/falsify/reports/{batch_id}` to [`indian_equity_agent/web/research_api.py`](indian_equity_agent/web/research_api.py) with `verify_api_access` guards on both POST routes and duplicate-feature column deduplication on custom requests.
  - Added `falsify: bool = False` routing inside `test_statistical_hypothesis` in [`src/apexquant/agent/tools.py`](src/apexquant/agent/tools.py) while keeping all 16 registered tools intact.
  - Added **APEXQUANT FALSIFY** controls and persisted dossier browser into Section 4 (`#tab-research`) of [`frontend/workstation.html`](frontend/workstation.html).
- **Verified Empirical NSE Study ([`FALSIFY_REPORT.md`](FALSIFY_REPORT.md))**: Across `2021-12-10..2026-12-09` real NSE daily panels (`RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`), FALSIFY reported `5 FALSIFIED, 1 INCONCLUSIVE, 0 SURVIVED_PROVISIONAL` (`canary_passed=True`), transparently documenting transaction-cost erosion and OOS Log Loss shortfalls against `MajorityClassBaseline`.

---

## [3.0.0-audit] — Deep Engineering Audit, Leakage Elimination & Empirical NSE Study (`2026-12-09`)

### Data & Research Integrity Fixes
- **Holdout Calibration Isolation (`3ce218a`)**: Evaluated `PlattProbabilityCalibrator` metrics and validation permutation importances strictly on disjoint holdout fold `[half:]` inside `QuantModelRegistry`.
- **Backtest State & Curve Fixes (`3ce218a`, `82ae04d`)**: Isolated `BacktestEngine` from production `data/kill_switch_state.json` via `KillSwitch(persist=False)`, fixed duplicate final benchmark curve append on forced liquidation, and added paper short margin enforcement in `PaperBroker`.
- **Data Provenance & Feature Fixes (`4ed4412`, `82ae04d`)**: Included `(start_date, end_date, limit)` in `YFinanceSource` cache keys, preserved `^` benchmark index tickers (`^NSEI`), isolated `MockMarketDataSource` PRNG (`self._rng`) + NSE `09:15..15:30 IST` intraday bounds, normalized `bar_ts` tz alignment in `attach_point_in_time_events`, and added causal `fit_kmeans_regimes` / `predict_kmeans_causal`.

### Engineering, Security, Performance & Flagship Study
- **Static Quality & CI Template (`ef5042f`)**: Resolved all `48` Ruff errors (`0` remaining) and all `4` Mypy errors (`0` remaining across 141 files), lazy-initialized `GeminiMarketAnalyst`, updated `docs/ci.workflow.template.yml`, and hardened non-loopback `POST` auth + `APEXQUANT_HARD_RESEARCH_LOCK`.
- **Measured Optimization (`ef5042f`)**: Reused precomputed causal features in `VWAPReversionStrategy` (**`24.69x`** measured speedup over 400-bar backtest: `5.4270s` -> `0.2198s`).
- **Empirical NSE Flagship Study (`82ae04d`)**: Completed [`RESEARCH_STUDY.md`](RESEARCH_STUDY.md) on real 2020–2026 NSE `^NSEI` + 5 heavyweights (`8,435` rows) transparently reporting regime volatility separation and negative OOS ML lift vs `MajorityClassBaseline`.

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
