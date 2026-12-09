# APEXQUANT NSE — Complete Engineering & Quantitative Research Audit Report

**Repository Audited:** `indian-equity-trading-bot` (ApexQuant V2 / AEE baseline)  
**Audit Branch:** `audit/deep-research-upgrade` (branched cleanly from `main` @ `417d9d4`)  
**Audit Date:** 2026-12-09  
**Audit Method:** Direct full-code inspection + executed `ruff`, `mypy`, `bandit`, `pytest`, and `faulthandler` diagnostics (zero unverified claims)

---

## 1. Executive Summary & Baseline Evidence

ApexQuant contains a dual-layer codebase combining:
- **`src/apexquant/`**: Clean typed v2 modules covering `core/`, `data/`, `market/`, `features/`, `research/`, `models/`, `backtesting/`, `intelligence/`, `api/`, `agent/` (autonomous orchestrator), and `aee/` (autonomous engineering worktree runner). `src/apexquant/` currently reports **0 Ruff lint issues** and **0 Mypy errors**.
- **`indian_equity_agent/`**: Legacy fast-moving FastAPI application, broker adapters (`GrowwBroker`, `KiteConnectBroker`, `PaperBroker`), `AutonomousTraderService`, `RiskEngine` (12 deterministic rules), statistical/model registry modules, strategies, and indicators.

### Baseline Verification Telemetry (Before Fixes)
- **`pytest --collect-only -q`**: **140 tests collected** across `tests/` and `indian_equity_agent/tests/`.
- **`pytest tests indian_equity_agent/tests -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints" -q`**: **136 passed, 4 deselected** in `82.98s`.
- **Root-Cause Diagnosis of 4 Excluded Tests** (via `faulthandler.dump_traceback_later`):
  - `anyio` and Starlette `TestClient` tests in `indian_equity_agent/tests/test_trader_service.py` hang at `C:\...\asyncio\proactor_events.py:787 _make_self_pipe` -> `socket._fallback_socketpair -> accept()` inside restricted Windows sandbox / socket-isolated environments.
  - Importing `indian_equity_agent/web/app.py:98` eagerly instantiates `GeminiMarketAnalyst()`, calling `genai.Client()` (`gemini_analyst.py:40`), which blocks >6s in `ssl.create_default_context()` loading Windows root certificates even when AI inference is never invoked.
- **`ruff check src indian_equity_agent tests benchmarks scripts`**: **48 errors** (all in `indian_equity_agent/`: silent `except` blocks `S110`/`S112`, unused vars/imports `F841`/`F401`, ambiguous variable `E741`, `B007`, `B905`, `E402`, Bandit-equivalent `S106`/`S107`/`S311`/`S314`/`S607`).
- **`mypy --check-untyped-defs src indian_equity_agent`**: **4 type errors in 2 files** (`indian_equity_agent/execution/cost_calculator.py:85`, `indian_equity_agent/web/app.py:541,547,549`).
- **`bandit -c pyproject.toml -ll -r src indian_equity_agent`**: **0 Medium/High** issues (**42 Low**, **2 `#nosec`**).
- **CI/CD Status**: **No active `.github/workflows/*.yml`** exists (only an inactive template `docs/ci.workflow.template.yml`).

---

## 2. Confirmed Defects (Reproduced With Direct Code Evidence)

### [CONFIRMED-01] High — Platt Calibration In-Sample Leakage in Model Evaluation
- **File & Function**: [`indian_equity_agent/models/__init__.py`](indian_equity_agent/models/__init__.py#L379-L409) (`QuantModelRegistry.train_and_evaluate_chronological`)
- **Severity**: **High** (Statistical & Methodological Validity Error)
- **Reproduction**:
  1. Inspect lines 379–387: when `calibrate_probs=True` and `len(X_val) >= 20`, `calibrator = PlattProbabilityCalibrator().fit(raw_val_pred[:half], np.asarray(y_val)[:half])` fits logistic Platt parameters on the first half of `X_val`.
  2. Line 383 transforms the entire validation vector `eval_pred = calibrator.transform(raw_val_pred)`, and line 386 computes `ModelEvaluator.classification_metrics(y_val, eval_pred)` and `calibration_diagnostics(y_val, eval_pred)` across **ALL** rows `0..N-1` (including `[:half]` used to fit Platt).
  3. Line 408 also calls `compute_permutation_importance(model, X_val, y_val)` across all validation rows even when Platt scaling split `X_val` into calibration-fit (`[:half]`) vs holdout (`[half:]`).
- **Actual Impact**: Directly violates [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md#L52), leaking in-sample calibrator parameters into reported validation Brier score, Log Loss, ECE, precision/recall/F1, and reliability diagrams.
- **Recommended Correction**: When `calibrator` is fit on `[:half]`, compute final classification and calibration diagnostics strictly on the disjoint holdout slice `[half:]` (and expose raw pre-calibration metrics on `X_val` separately for full transparency).
- **Verification Test Plan**: Add test checking that altering labels/predictions inside `[:half]` changes the calibrator fit only, while evaluation sample count equals `len(X_val) - half` and `ECE`/`Brier` reflects strictly held-out `[half:]`.

---

### [CONFIRMED-02] High — OHLCV Cache Key Ignores `start_date`, `end_date`, and `limit`
- **File & Function**: [`indian_equity_agent/market_data/yfinance_source.py`](indian_equity_agent/market_data/yfinance_source.py#L44-L52) (`YFinanceSource.get_historical_bars`)
- **Severity**: **High** (Data Integrity / Temporal Mismatch)
- **Reproduction**:
  1. Line 44 sets `cache_key = (formatted_symbol, interval)`.
  2. Call `get_historical_bars("RELIANCE.NS", start_date=2024-01-01, end_date=2024-06-01, interval="1d")`, then within 30s call `get_historical_bars("RELIANCE.NS", start_date=2025-01-01, end_date=2025-06-01, interval="1d")`.
  3. Line 47–49 hits `_bars_cache` and returns 2024 bars for the 2025 window.
- **Actual Impact**: Corrupts chronological backtesting, multi-period research studies, or window comparisons if queries for different date ranges execute within the 30-second TTL.
- **Recommended Correction**: Key `_bars_cache` by `(formatted_symbol, interval, start_key, end_key, limit)`.
- **Verification Test Plan**: Mock `yf.Ticker().history`, invoke two distinct date windows sequentially within TTL, assert distinct date ranges returned and backend queried twice.

---

### [CONFIRMED-03] Medium — `MockMarketDataSource` Mutates Global PRNG, Mismatches `.NS` Prices, Ignores `limit`, and Emits Midnight Intraday Bars
- **File & Function**: [`indian_equity_agent/market_data/mock_live_source.py`](indian_equity_agent/market_data/mock_live_source.py#L21-L89) (`MockMarketDataSource.__init__`, `get_historical_bars`)
- **Severity**: **Medium** (Reproducibility & Data Realism Defect)
- **Reproduction**:
  1. Line 22 calls global `random.seed(seed)`, mutating Python's global `random` module state.
  2. Line 47 calls `self.current_prices.get(symbol, 1000.0)` without stripping `.NS`/`.BO`, so `"RELIANCE.NS"` starts at `1000.0` instead of `2950.0` (`RELIANCE`).
  3. Lines 53–55 hardcode `days_back = 7 if limit and limit <= 5 else 30` when `start_date is None`, failing to satisfy requests such as `limit=260`.
  4. Lines 62–79 step `15m` timestamps across midnight (`00:00..23:45 IST`) rather than NSE regular session hours (`09:15..15:30 IST`).
- **Actual Impact**: Tests depending on Python's `random` suffer cross-test contamination; `.NS` queries silently get wrong anchor prices; intraday VWAP/backtests receive physically impossible off-hours bars; callers omitting `start_date` with large `limit` get truncated series.
- **Recommended Correction**: Replace global `random.*` calls with isolated `self._rng = random.Random(seed)`, strip `.NS`/`.BO` on lookup, expand `days_back` from `limit` when `start_date is None`, and restrict intraday `5m`/`15m` synthetic bars to NSE session bounds (`09:15..15:30 IST`).
- **Verification Test Plan**: Regression tests verifying global `random` state isolation, `.NS` anchor price match, `limit=200` row satisfaction, and `09:15 <= bar.timestamp.time() <= 15:30` for `"15m"` bars.

---

### [CONFIRMED-04] Medium — Timezone-Inconsistent Timestamp Normalization in `attach_point_in_time_events`
- **File & Function**: [`src/apexquant/features/events.py`](src/apexquant/features/events.py#L47-L68) (`attach_point_in_time_events`)
- **Severity**: **Medium** (Point-in-Time Event Alignment Risk)
- **Reproduction**: Line 48 converts event `publication_timestamp` using `_to_ns_epoch(pd.Timestamp(ev.publication_timestamp), idx_tz)`, whereas line 66 calls raw `int(pd.Timestamp(bar_ts).value)` instead of `_to_ns_epoch(...)`. If `df.index` contains tz-naive timestamps or non-nanosecond `datetime64[s]`/`[us]` resolution (common in Pandas 2.x+), raw `.value` differs by `5h30m` (IST offset) or by `10^6`/`10^3` magnitude!
- **Actual Impact**: Silent miss or premature leakage of event counts/sentiments onto price bars across mixed Pandas datetime resolutions or naive indexes.
- **Recommended Correction**: Route `bar_ts` through `_to_ns_epoch` with explicit nanosecond unit conversion (`ts.as_unit("ns").value` when supported).
- **Verification Test Plan**: Property/unit test mixing tz-naive `datetime64[us]` `DatetimeIndex` with `IST`-aware `MarketEventRecord` timestamps.

---

### [CONFIRMED-05] Medium — `kmeans_regimes` Uses Full-Sample Standardization Without Out-of-Sample Fit/Predict Split
- **File & Function**: [`indian_equity_agent/regimes/__init__.py`](indian_equity_agent/regimes/__init__.py#L274-L297) (`kmeans_regimes`)
- **Severity**: **Medium** (Look-Ahead Leakage Risk)
- **Reproduction**: Lines 279–280 compute `mu = np.mean(X, axis=0)` and `sd = np.std(X, axis=0)` across the full matrix `X` without offering a separate train-only scaler + causal prediction interface (unlike `fit_gaussian_hmm_forward` + `filter_hmm_causal` and `fit_gmm_diagonal` + `predict_gmm_causal`).
- **Actual Impact**: Calling `kmeans_regimes` on full price history leaks future volatility and return distribution moments into historical regime labels.
- **Recommended Correction**: Split into `fit_kmeans_regimes` (returning centroids, `mu`, `sd`, volatility rank order) and `predict_kmeans_causal` (transforming new/OOS bars strictly with training `mu`, `sd`, centroids), keeping `kmeans_regimes` as an explicitly documented wrapper for single-window in-sample fit or chronological split usage.
- **Verification Test Plan**: Test ensuring causal prediction on slice `t` is invariant when future rows `t+1..T` are appended.

---

### [CONFIRMED-06] Medium — `BacktestEngine` Appends Duplicate Bar on Final Forced Exit; `VWAPReversionStrategy` Recomputes Full Indicators per Bar (`O(N^2)`)
- **File & Function**:
  - [`indian_equity_agent/backtest/engine.py`](indian_equity_agent/backtest/engine.py#L254-L258) (`BacktestEngine.run`)
  - [`indian_equity_agent/strategies/vwap_reversion.py`](indian_equity_agent/strategies/vwap_reversion.py#L48) (`VWAPReversionStrategy.generate_signal`)
- **Severity**: **Medium**
- **Reproduction**:
  1. In `engine.py:254-258`, if a position remains open at the end of the dataset, `equity_curve.append(round(port.total_portfolio_value, 2))` and `benchmark_curve.append(benchmark_curve[-1])` append an extra entry rather than updating the final bar's mark-to-market equity (`len(equity_curve) == len(bars) + 1`), inserting an artificial `0.0%` benchmark bar return.
  2. In `vwap_reversion.py:48`, `extract_features(df)` runs on the entire causal slice `0..i` on every bar even when `BacktestEngine` already precomputed `causal_feat_df`. (By contrast, `TrendFollowingStrategy` reuses `causal_feat_df` — let's extend the same causal cache optimization cleanly to all 5 strategies!).
- **Actual Impact**: Distorts `annualized_volatility_pct`, `sharpe_ratio`, and `benchmark_curve` length parity in single-asset backtests, and degrades simulation throughput from `O(N)` to `O(N^2)` for `VWAPReversionStrategy`.
- **Recommended Correction**: Update `equity_curve[-1]` on final bar exit (or only record once per bar after EOD square-off); pass/reuse `causal_feat_df` cleanly across all strategies.

---

### [CONFIRMED-07] Medium — `PaperBroker` Lacks Margin Check on Short-Sell Orders (`OrderSide.SELL`)
- **File & Function**: [`indian_equity_agent/execution/paper_broker.py`](indian_equity_agent/execution/paper_broker.py#L81-L108) (`PaperBroker.place_order`)
- **Severity**: **Medium** (Simulation Financial Accounting Integrity)
- **Reproduction**: Lines 82–87 deduct cash only when `order.side == OrderSide.BUY` (`if order.side == OrderSide.BUY and required > self.cash`). When `order.side == OrderSide.SELL` with zero existing long position (opening a naked MIS short), no margin sufficiency check or margin block is performed, permitting arbitrarily large paper short positions even when `self.cash == 0.0`.
- **Actual Impact**: Paper simulation cash/leverage accounting becomes unrealistic for short-selling strategies compared to `CashSufficiencyRule` (`margin = notional / 5.0` for MIS, or blocked for CNC naked short without holdings).
- **Recommended Correction**: Enforce margin check on opening short `SELL` orders (blocking unheld CNC naked shorts or checking `required_margin` for MIS shorts) and accurately track blocked margin / closing P&L. (Verify existing `test_paper_broker.py`, `test_trader_service.py`, `test_trading_dashboard_phase9.py` compatibility carefully!)

---

### [CONFIRMED-08] Medium — Unauthenticated Write Endpoints When `APEXQUANT_API_TOKEN` Is Unset & Runtime Live Toggle
- **File & Function**:
  - [`src/apexquant/api/security.py`](src/apexquant/api/security.py#L18-L27) (`verify_api_access`)
  - [`indian_equity_agent/web/app.py`](indian_equity_agent/web/app.py#L785-L792, #L875-L895) (`connect_groww_account`, `set_trading_mode`)
- **Severity**: **Medium** (Security Boundary / Execution Safety)
- **Reproduction**:
  1. `verify_api_access()` returns `None` unconditionally if `APEXQUANT_API_TOKEN` is blank (`if not expected: return`), allowing remote unauthenticated `POST` requests to mutate settings, launch AEE cycles, or modify risk limits on any deployment where the env var was omitted.
  2. `/api/trading/mode` and `/api/broker/groww/connect` mutate `settings.research.research_mode = False` and `settings.research.allow_live_execution = True` dynamically at runtime. While guarded by `confirm_live_execution=True` + Groww verification (implemented for Request #8 / Phase 9), unattended remote deployments intended strictly for research/education (`RESEARCH_MODE=true`) should support a hard immutable env lock and require auth for non-local write access!
- **Recommended Correction**: Keep paper/research-only as hard default; enforce host-origin / explicit env lock (`RESEARCH_LOCK_IMMUTABLE` / non-loopback `verify_api_access` enforcement when unset unless `APEXQUANT_ALLOW_LOCAL_NOAUTH=true` strictly on `127.0.0.1`?) — carefully preserving all existing Phase 7, 9, 10, 11 tests!

---

### [CONFIRMED-09] Medium — Strict Type & Lint Errors Across Legacy Modules + Missing Active CI Workflow
- **Locations**:
  - `mypy --check-untyped-defs`: 4 errors in `indian_equity_agent/execution/cost_calculator.py:85` and `indian_equity_agent/web/app.py:541,547,549`.
  - `ruff check`: 48 errors across `indian_equity_agent/` (`cli/`, `execution/`, `indicators/`, `intelligence/`, `market_data/`, `models/`, `regimes/`, `research/`, `risk/`, `strategies/`, `tests/`, `web/`).
  - `indian_equity_agent/web/trader_service.py:636`: Calls live HTTP `self.market_news.fetch_market_news()` even when `self.use_mock_data=True`. Line 542 hardcodes `"10 NSE Stocks"` in log regardless of watchlist length.
  - Missing `.github/workflows/ci.yml`: Automated tests/lint/typecheck do not execute on GitHub commits/PRs.

---

### [CONFIRMED-10] High — `BacktestEngine` Shares Production Disk `data/kill_switch_state.json` Across Simulations
- **File & Function**: [`indian_equity_agent/backtest/engine.py`](indian_equity_agent/backtest/engine.py#L104) (`BacktestEngine.run`) & [`indian_equity_agent/risk/kill_switch.py`](indian_equity_agent/risk/kill_switch.py#L24-L33) (`KillSwitch`)
- **Severity**: **High** (Cross-Process State Corruption / Silent Simulation Failure)
- **Reproduction**:
  1. `BacktestEngine.run()` creates `risk_engine = RiskEngine()`, which constructs `KillSwitch()` with `state_file=None`, binding directly to production `data/kill_switch_state.json`.
  2. During a historical backtest on volatile data, any simulated daily loss `>= 2.0%` calls `kill_switch.trigger(...)` and writes `"active": true` into `data/kill_switch_state.json`.
  3. All subsequent backtests (even on real NSE equities) load `data/kill_switch_state.json` on bar 0, reject every entry with `EmergencyKillSwitchRule`, and silently return `total_trades = 0`, while simultaneously poisoning the live desk safety flag on disk.
- **Actual Impact**: Corrupts reproducibility of historical backtests (`total_trades=0` silently) and cross-contaminates simulated losses into production risk state.
- **Recommended Correction**: Add `persist: bool = True` to `KillSwitch` and pass `KillSwitch(persist=False)` inside `BacktestEngine.run()`.

---

### [CONFIRMED-11] High — `YFinanceSource._format_symbol` Corrupts Caret Index Tickers (`^NSEI` -> `^NSEI.NS`)
- **File & Function**: [`indian_equity_agent/market_data/yfinance_source.py`](indian_equity_agent/market_data/yfinance_source.py#L26-L31) (`YFinanceSource._format_symbol`)
- **Severity**: **High** (Data Fetch Failure for Index Benchmarks)
- **Reproduction**: Call `YFinanceSource().get_historical_bars("^NSEI")`. Line 29 checks `if not clean_sym.endswith(".NS") and not clean_sym.endswith(".BO")`, appending `.NS` to `"^NSEI"` and requesting invalid Yahoo ticker `"^NSEI.NS"`.
- **Actual Impact**: Fails every benchmark download for Nifty 50 (`^NSEI`), Bank Nifty (`^NSEBANK`), and India VIX (`^INDIAVIX`) when queried through `YFinanceSource`.
- **Recommended Correction**: Return immediately when `clean_sym.startswith("^")`.

---

## 3. Code Architecture, Potential Defects & Statistical Review

| Domain | Strengths | Remaining Gaps & Potential Risks |
| :--- | :--- | :--- |
| **Statistics (`indian_equity_agent/research/statistics.py`)** | Solid `scipy`/`statsmodels` alignment (`adfuller`, HC3, Newey-West HAC), BH/Holm/Bonferroni corrections, seeded circular-block bootstrap, Bayesian conjugates. | `one_sample_t_test` / `correlation_analysis` warn on serial dependence but remain parametric IID tests; `conditional_return_analysis` on multi-bar overlapping returns needs block-bootstrap / HAC caveats surfaced directly in output metadata. |
| **Event Study (`indian_equity_agent/research/event_study.py`)** | Uses strictly pre-event window `[-90, -11]` for OLS market model; reports Cross-sectional t, BMP standardized t, and median signed-rank context. | Does not adjust significance for calendar-date cross-correlation clustering (Kolari-Pynnönen) beyond adding a warning note. |
| **Regimes (`indian_equity_agent/regimes/__init__.py`)** | `fit_gaussian_hmm_forward` + `filter_hmm_causal` avoids bidirectional smoothing (`gamma`) leakage at eval time; quantile classifier is rolling backward. | `kmeans_regimes` leaks full-sample mean/std (Confirmed #5); regime stability over sub-periods has no empirical Indian-equity flagship study yet. |
| **Data Storage (`src/apexquant/data/storage/`)** | Honest `sqlite_fallback` reporting when PostgreSQL is unavailable; DuckDB `read_parquet()` support; SHA-256 dataframe checksums. | Free `yfinance` universe (`BROAD_NSE_UNIVERSE`) only contains current survivors; historical corporate action coverage depends on live `yfinance` reachability. |
| **Frontend (`frontend/*.html`)** | `workstation.html` escapes dynamic fields via `esc()` and cleanly separates 12 views; `trading_dashboard.html` integrates Groww sync + Kill Switch. | Ensure UI panels explicitly distinguish `(1) Observed Historical Data`, `(2) Estimated Model Outputs`, `(3) Hypothetical Simulation`, and `(4) Synthetic Demo Data` everywhere. |

---

## 4. Unsupported or Stale Claims Identified in Repository Documentation

1. **`RESEARCH_METHODOLOGY.md:52`** states Platt calibrators *"are fit strictly on holdout validation scores (`first half of val`) and evaluated out-of-sample"*, which was contradicted by `indian_equity_agent/models/__init__.py:386` (evaluating on ALL `y_val` including the fit half).
2. **Legacy root clutter / unexecuted benchmarks**: `docs/BENCHMARK_REPORT.md` & `README.md` benchmarks (`0.0468s vs 3.8225s`) reflect pre-audit snapshots rather than current verified O(N) vs O(N^2) improvements and real NSE vs synthetic study evidence.
3. **No Empirical Flagship Study (`RESEARCH_STUDY.md`)**: Repository contains synthetic test benchmarks (`seed=42` single-asset `RELIANCE.NS` random walk) rather than a rigorous multi-regime empirical Indian-equity research study addressing regime separability, PSI/KS feature stability, cross-regime degradation, walk-forward sensitivity, and baseline parity.

---

## 5. Remediation Roadmap (Executed Incrementally on `audit/deep-research-upgrade`)

1. **Phase 2 (Data Integrity)**: Fix `YFinanceSource` cache key (`[CONFIRMED-02]`), `MockMarketDataSource` global PRNG / symbol / limit / session hours (`[CONFIRMED-03]`), `events.py` PIT timestamp normalization (`[CONFIRMED-04]`), and lazy-load `GeminiMarketAnalyst` client to stop blocking app imports.
2. **Phase 3 (Research & Accounting Validity)**: Fix Platt calibration leakage (`[CONFIRMED-01]`), add causal `fit_kmeans_regimes` / `predict_kmeans_causal` (`[CONFIRMED-05]`), fix `BacktestEngine` final-bar benchmark duplication (`[CONFIRMED-06a]`), and fix `PaperBroker` short margin check (`[CONFIRMED-07]`).
3. **Phase 4 (Flagship Study)**: Build reproducible multi-stock study `scripts/run_regime_feature_stability_study.py` + SVG figures + `RESEARCH_STUDY.md` answering all 5 research questions honestly (distinguishing real `yfinance` NSE data from clearly labelled `SAMPLE_SYNTHETIC_DATA` if offline).
4. **Phase 5 & 6 (Engineering, Security & Performance)**: Fix all 4 `mypy` errors and 48 `ruff` issues across `indian_equity_agent/`, harden `verify_api_access` / immutable research execution boundaries (`[CONFIRMED-08]`), add active `.github/workflows/ci.yml`, fix `VWAPReversion` / strategy `O(N^2)` recomputation (`[CONFIRMED-06b]`) with verified before/after profiling benchmark.
5. **Phase 7–10 (UI Epistemic Clarity, Full Verification & Documentation)**: Audit `frontend/` epistemic banners, re-run complete pytest/coverage/ruff/mypy/bandit/startup checks, and finalize all 10 markdown deliverables (`AUDIT_REPORT.md`, `FIX_LOG.md`, `DATA_INTEGRITY_REPORT.md`, `MODEL_EVALUATION_REPORT.md`, `SECURITY_AUDIT.md`, `TEST_RESULTS.md`, `RESEARCH_STUDY.md`, updated `RESEARCH_METHODOLOGY.md`, `README.md`).
