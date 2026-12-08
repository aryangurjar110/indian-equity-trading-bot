# PHASE 0 — REPOSITORY ARCHITECTURE AUDIT

**Repository:** `indian-equity-trading-bot` -> Target Transformation: **APEXQUANT**  
**Audit Date:** 2026-12-08  
**Scope:** Complete inspection of `d:\Trading` (`indian_equity_agent/`, root operational scripts, `requirements.txt`, `Dockerfile`, `render.yaml`, `data/`, `tests/`, and `assets/`).

---

## 1. Executive Assessment

The existing codebase is a working FastAPI + Typer + Pydantic prototype for automated Indian equity trading (`indian_equity_agent`), integrated with `yfinance` market feeds, Google `genai` (Gemini 2.5 Flash) advisory JSON classification, a deterministic `RiskEngine`, an Indian statutory `IndianCostCalculator`, a `PaperBroker`, and `GrowwBroker` / `KiteConnectBroker` adapters.

However, from a **quantitative research and statistical validity standpoint**, the system is **not yet a research platform**:

1. **No statistical research engine, hypothesis framework, or multiple-testing controls** exist anywhere in the codebase.
2. **Look-ahead bias exists in indicator preprocessing**: `compute_supertrend` (`technical.py:87`) and `compute_vwap` (`technical.py:173`) call `.bfill()`, propagating future price/ATR/VWAP values backward into earlier rows. Additionally, `BacktestEngine.run()` computes `extract_features(full_df)` upfront before stepping bar-by-bar.
3. **Simulated / fabricated market microstructures**:
   - `YFinanceSource.get_quote()` (`yfinance_source.py:172-183`) synthesizes fake `bid = last_price * 0.9998`, `ask = last_price * 1.0002`, and `bid_qty = ask_qty = 100`, making downstream spread validation tautological.
   - `YFinanceSource.get_instrument()` (`yfinance_source.py:194-203`) assumes a flat ±20% circuit band and `"NSE Equities"` sector for all stocks.
   - `GrowwBroker.get_positions()` (`groww_broker.py:795, 868`) substitutes `avg_p = cur_p` if entry price is absent rather than flagging incomplete provenance.
4. **Unsafe default execution posture for research**: `web/app.py` enforces `settings.broker.broker_type = "groww"` at import time and auto-starts `trader_service.start()` on FastAPI `startup` whenever NSE is open. It also exposes unauthenticated write endpoints (`/api/settings/save`, `/api/trader/start`) with wildcard CORS.
5. **Backtesting methodological gaps**:
   - Missing benchmark comparison, purged/walk-forward CV, transaction cost sensitivity analysis, and liquidity constraints on exit orders.
   - `metrics.py` hardcodes daily annualization (`252`) even when evaluating 5m or 15m intraday equity bars.
   - `BacktestEngine.run()` (`backtest/engine.py:101-106`) omits `is_short=not is_long` when invoking `calculate_roundtrip_costs`.
6. **Ad-hoc AI / evolution heuristics**:
   - `ConfidenceFilter.evaluate()` (`confidence_filter/filter.py:40-41`) auto-approves strategies when Gemini falls back offline (`"AI Safe Fallback"`), inverting fail-closed design.
   - `StrategyEvolutionEngine` adjusts arbitrary weights (`0.20` to `2.50`) from raw PnL without sample-size floors, out-of-sample separation, or statistical confidence intervals.
7. **Test isolation defect**: `test_trader_service.py::test_intelligent_strategy_selection` mutates production `data/strategy_evolution.json` and `data/trade_journal.json` because `AutonomousTraderService` initializes `StrategyEvolutionEngine()` without propagating `state_file`'s parent directory.
8. **Environment / packaging fragility**: No `pyproject.toml`, no linter (`ruff`), no static type checker (`mypy`/`pyright`), no security scanner (`bandit`), no CI/CD workflow (`.github/workflows/`), and `README.md` contains unsubstantiated commercial claims ("Fee-Guaranteed Profit Booking", overstated institutional claims).

---

## 2. File & Module Inventory

### A. Active Package (`indian_equity_agent/`)

| Module | File(s) | Current Role | Audit Status & Defects |
| :--- | :--- | :--- | :--- |
| **Config** | `config.py` | Pydantic `MarketConfig`, `RiskConfig`, `AIConfig`, `BrokerConfig`, `StatutoryCostConfig` | Good central structure; lacks `ResearchConfig`, `StorageConfig`, `SecurityConfig`; relies only on `.env` load at import time. |
| **Core Models** | `core/models.py`, `core/exceptions.py` | Domain models (`Bar`, `Tick`, `Instrument`, `Order`, `Position`, `PortfolioState`, `StrategySignal`, `AIAnalysisOutput`, `RiskDecision`) | Missing `is_tradable` enforcement, provenance models, `MarketEvent`, `ExperimentRecord`, `HypothesisSpec`, `RegimeLabel`, `BacktestReport`. |
| **Market Data** | `calendar.py`, `base_source.py`, `yfinance_source.py`, `mock_live_source.py`, `validator.py`, `market_scanner.py`, `market_news.py` | NSE IST calendar, OHLCV fetching (`yfinance`), synthetic feed, bar/tick validation, 46-stock scanner, Google RSS keyword scorer | `YFinanceSource` fabricates bid/ask & circuit limits; no dataset versioning or Parquet/DuckDB/SQLite persistence; `MarketNewsEngine` is crude keyword matching with ambiguous `"TATA"->"TATASTEEL.NS"`; no fundamental/macro/corporate-action feeds; `NSE_HOLIDAYS` static for 2025-2026 only. |
| **Indicators** | `technical.py`, `price_action.py` | SMA, EMA, ATR, RSI, MACD, Bollinger, Supertrend, ADX, VWAP, Pivots, Donchian, Volume Surge | **Look-ahead `.bfill()`** in `compute_vwap` & `compute_supertrend`; missing log returns, realized/Parkinson/Garman-Klass vol, drawdown features, Amihud illiquidity, cross-sectional/beta/sector context, event features. |
| **Strategies** | `base.py`, `trend_following.py`, `momentum_breakout.py`, `mean_reversion.py`, `volatility_breakout.py`, `vwap_reversion.py`, `evolution.py` | 5 rule-based technical strategies + heuristic weight tracker | Uncalibrated hardcoded thresholds; `evolution.py` conflates PnL with statistical significance and sets `overall_win_rate = 0.50` at 0 trades. |
| **AI Engine & Filter** | `ai_engine/gemini_analyst.py`, `prompts.py`, `schema.py`, `confidence_filter/filter.py` | Gemini 2.5 structured JSON thesis + `ConfidenceFilter` | Uncalibrated LLM confidence score; `ConfidenceFilter` bypasses AI refusal on `"AI Safe Fallback"`. |
| **Risk** | `engine.py`, `rules.py`, `position_sizer.py`, `kill_switch.py` | 10 deterministic `RiskRule`s + fixed-fractional/small-account sizer + persistent JSON `KillSwitch` | Solid foundation; small-account override in `rules.py:168-172` and `rules.py:202-206` weakens exposure cap below ₹10,000; lacks explicit research-mode real-money execution guard & drift/data-freshness risk rule. |
| **Execution** | `base_broker.py`, `paper_broker.py`, `kite_broker.py`, `groww_broker.py`, `cost_calculator.py` | Paper broker, Groww SDK/REST adapter, Zerodha Kite adapter, NSE statutory cost calculator | `IndianCostCalculator` is well-tested; `GrowwBroker` contains hardcoded fallback IPs (`152.59.27.230`, `152.56.177.0`, `74.220.48.71`) and `avg_p = cur_p` fallback; duplicate HTTP/parsing code inside `GrowwBroker.get_positions()` SDK vs REST branches. |
| **Monitoring** | `audit_logger.py`, `exit_manager.py`, `portfolio_tracker.py` | SQLite + JSONL audit log, fee-aware trailing exit manager, portfolio summary | `AuditLogger` logs events/decisions; `ExitManager` has a hardcoded `"min_net_profit_buffer_inr"` concept that markets call "fee-guaranteed". |
| **Backtest** | `engine.py`, `metrics.py` | Bar-by-bar loop with `PaperBroker` & `IndianCostCalculator` | Precomputes features on full dataframe (leaks `.bfill()`), wrong `is_short` flag on roundtrip cost logging, no benchmark comparison, wrong annualization on intraday timeframes, no walk-forward / purged CV / sensitivity sweeps. |
| **Web & CLI** | `web/app.py` (1795 lines), `web/trader_service.py` (1194 lines), `cli/main.py`, `cli/dashboard.py` | Monolithic inline HTML/JS/FastAPI backend + async trader loop + Typer CLI | `web/app.py` mixes API routes, `.env` writer, and a 1,190-line embedded HTML string; enforces live `groww` mode on boot; auto-starts trading on startup; lacks Research/Experiment/Model/Data Observability views. |

### B. Root & Auxiliary Assets
- `TradingAgents/`: Separate external/vendored multi-agent LLM project (already ignored in `.gitignore`). Kept completely isolated.
- Root scripts (`launcher.py`, `run_server.py`, `*.bat`, `*.vbs`): Legacy Windows mission-control launchers.
- `assets/promo_video.html` & overstated sales `README.md`: Violate scientific objectivity principles (promised guaranteed profit, inflated capabilities).
- `data/server.log` (8.6 MB): Large runtime log present in workspace.

---

## 3. Dependency & Test Infrastructure Mapping

### Current Runtime Dependencies (`requirements.txt`)
Only 12 loosely bounded packages (`fastapi`, `uvicorn`, `pydantic`, `python-dotenv`, `requests`, `pandas`, `numpy`, `yfinance`, `growwapi`, `google-genai`, `pyotp`, `pytz`). Optional scientific stack (`scipy`, `scikit-learn`, `statsmodels`, `duckdb`, `pyarrow`, `mlflow`, `psycopg`) and QA stack (`ruff`, `mypy`, `hypothesis`, `bandit`, `pytest-cov`) are absent from packaging configuration.

### Test Suite Baseline (`indian_equity_agent/tests/`)
- **Total test functions collected**: 69 across 17 test files.
- **Synchronous offline tests**: 65/65 pass cleanly in ~9.7s (`pytest -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints"`).
- **Environment sensitivity discovered**:
  - 3 `async` tests in `test_trader_service.py` and `test_web_api_endpoints` (FastAPI `TestClient`) instantiate Python Windows `ProactorEventLoop` / `anyio` `socketpair()` self-pipes, which hang under network-isolated OS sandboxes that block loopback TCP `accept()`.
  - `test_market_news.py` attempts an unmocked network request to Google News RSS (`https://news.google.com/...`), silently falling back on failure without validating offline parsing behavior.
  - `test_trader_service.py::test_intelligent_strategy_selection` leaks side effects into production `data/strategy_evolution.json`.
  - No property-based tests (`Hypothesis`), no look-ahead leakage regression tests, no statistical math verification tests.

---

## 4. Prioritised Remediation & Transformation Plan

1. **Phase 1 — Engineering Foundation**: Fix `.bfill()` look-ahead bugs, fix test isolation side effects, remove hardcoded fallback IPs and unsafe auto-start in `web/app.py`, add research-mode safety lock (`RESEARCH_LIVE_EXECUTION_ENABLED=False` default), introduce structured JSON logging, strict research/platform schemas (`core/research_models.py`), `pyproject.toml`, `.pre-commit-config.yaml`, CI workflow template (`docs/ci.workflow.template.yml`), and fix existing test hygiene.
2. **Phase 2 — Market Data & Storage Infrastructure**: Build provider abstraction with provenance, corporate action records, incomplete-data flags (no fabricated spreads/circuits), dataset versioning (manifest + SHA256), and Parquet/DuckDB (with seamless native DataFrame/SQLite fallback when optional packages aren't installed) analytical storage (`indian_equity_agent/data_platform/`).
3. **Phase 3 — Statistical Research & Experiment Management**: Build `indian_equity_agent/research/` with full hypothesis-driven statistical suite (descriptive stats, correlations, t/Wilcoxon/Mann-Whitney tests, BCa/percentile bootstrap CIs, OLS/robust regression, realized/GARCH-like/EWMA volatility, ACF/Ljung-Box, ADF stationarity, Engle-Granger cointegration, Bonferroni/Holm/Benjamini-Hochberg multiple-testing corrections, Conjugate & Monte Carlo Bayesian updates, market-adjusted Event Study methodology) + deterministic MLflow-compatible SQLite/JSON experiment registry (`ExperimentTracker`).
4. **Phase 4 — Event Intelligence, Feature Engineering, Regime & Modelling Engines**: Build point-in-time `EventIntelligenceEngine` (13 corporate/macro event classes, entity resolution, deduplication, event-vs-publication-vs-extraction timestamps), leak-free `QuantFeatureEngine` (market, volatility, liquidity, fundamental, event, sector/index contextual features), chronological `MarketRegimeEngine` (HMM EM / GMM / K-Means clustering / volatility quantile classifier), and `QuantModelRegistry` (historical baseline, majority baseline, logistic regression, ridge/OLS linear, decision stump/gradient boosting/random forest implemented cleanly in NumPy with optional `sklearn` backend, calibration curve, Brier/ECE/log-loss, feature attribution, PSI/KS drift checks).
5. **Phase 5 — Research Backtesting & Validation Controls**: Upgrade `BacktestEngine` & `metrics.py` (fix `is_short`, chronological bar-by-bar feature evaluation, configurable fill timing, benchmark comparison, timeframe-aware annualization, walk-forward evaluation, purged/embargoed splits, transaction-cost sensitivity analysis, regime-conditioned breakdowns). Enforce deterministic Research Safety Gate in `RiskEngine`.
6. **Phase 6 — Minimal Research Web Interface & API**: Add dedicated FastAPI routers (`api/research/*`) and transform the UI into a clean, restrained **ApexQuant Research Workstation** (Dashboard, Market Intelligence, Quantitative Research, Model Laboratory, Backtesting Laboratory, Data Observatory, Audit & System Health) while keeping legacy API routes backward-compatible (with live execution locked off by default).
7. **Phase 7 — Independent Audit & Complete Documentation**: Author all 10 required markdown documents (`README.md`, `ARCHITECTURE.md`, `RESEARCH_METHODOLOGY.md`, `DATA_DICTIONARY.md`, `MODEL_CARD.md`, `RISK_AND_LIMITATIONS.md`, `TESTING_STRATEGY.md`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`) accurately distinguishing implemented vs partial vs planned capabilities, run comprehensive unit + integration + property + fault-injection + security checks, and verify reproducible clean outputs.
