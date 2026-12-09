# TEST & VERIFICATION RESULTS — ApexQuant NSE

**Branch Verified:** `audit/deep-research-upgrade` (post UI/real-balance/autonomous-strategy upgrades)  
**Environment:** Windows 11 (`Windows-11-10.0.26200-SP0`), Python `3.12.10`, `pytest 9.1.1`, `pytest-cov 7.1.0`, `hypothesis 6.170.33`, `anyio 4.15.1`, AMD64 (`12` logical CPUs)

---

## 1. Executed Test Suite Summary

| Metric / Execution Stage | Observed Result | Notes |
| :--- | :--- | :--- |
| **Tests Discovered** (`pytest tests indian_equity_agent/tests --collect-only -q`) | **155 tests collected** (`13.08s`) | `140` baseline tests + `15` audit & UI/balance/strategy regression tests |
| **Regression + Web Suite Executed** (`pytest tests/test_audit_regression_fixes.py tests/test_trading_dashboard_phase9.py tests/test_apexquant_phase7.py -v`) | **22 passed, 0 failed, 0 skipped** (`18.07s`) | Includes all 15 audit/balance/autonomous-strategy proofs + Phase 7 & 9 web checks |
| **Full Non-Loopback Suite** (`pytest tests indian_equity_agent/tests -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints" -q`) | **151 passed, 0 failed, 0 skipped, 4 deselected** (`71.85s`) | Executed cleanly across all final code, UI, and test edits |
| **Line Statement Coverage** (`TOTAL`) | **75%** (`11,614` statements, `2,952` missed) | Measured by `coverage.py` on the 149-test run cleanly prior to the 2 new app regression tests |

### Transparent Reporting of the 4 Deselected Tests
All 4 deselected cases reside inside `indian_equity_agent/tests/test_trader_service.py`:
1. `indian_equity_agent/tests/test_trader_service.py::test_trader_service_start_stop[asyncio]`
2. `indian_equity_agent/tests/test_trader_service.py::test_trader_state_persistence_and_market_timing_gate[asyncio]`
3. `indian_equity_agent/tests/test_trader_service.py::test_fast_position_monitor_and_fee_guaranteed_exit[asyncio]`
4. `indian_equity_agent/tests/test_trader_service.py::test_web_api_endpoints`

**Root Cause Verified via `faulthandler.dump_traceback_later`:** Windows `asyncio` `ProactorEventLoop._make_self_pipe` calls `socket._fallback_socketpair -> accept()` over OS loopback sockets, which hangs inside the sandboxed execution environment where local TCP loopback `accept()` is blocked. Synchronous FastAPI route behavior, `RateLimitMiddleware`, origin-authorization checks (`verify_api_access` / `check_write_origin_authorized`), and `APEXQUANT_HARD_RESEARCH_LOCK` are tested directly via ASGI scope invocations in `tests/test_apexquant_phase7.py` and `tests/test_audit_regression_fixes.py`.

---

## 2. Selected Module Statement Coverage (`coverage.py`, `11,614` Total Stmts = `75%`)

| Domain Module | Statements | Missed | Coverage | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `src/apexquant/backtesting/event_clock.py`, `vectorized.py` | `71` | `0` | **100%** | Chronological multi-asset clock & vectorized matrix engine |
| `src/apexquant/core/interfaces.py`, `exceptions.py` | `31` | `0` | **100%** | Runtime-checkable protocols & typed exceptions |
| `src/apexquant/features/{price,volatility,volume}.py` | `56` | `0` | **100%** | Causal price, range-volatility, and volume indicators |
| `indian_equity_agent/indicators/technical.py` | `91` | `0` | **100%** | Core technical indicators (zero `.bfill()`) |
| `indian_equity_agent/risk/engine.py` | `66` | `0` | **100%** | Independent deterministic 12-rule `RiskEngine` |
| `indian_equity_agent/strategies/trend_following.py` | `35` | `0` | **100%** | Causal trend-following strategy |
| `src/apexquant/agent/contracts.py`, `src/apexquant/aee/contracts.py` | `359` | `0` | **100%** | Pydantic v2 Agent & AEE worker contracts |
| `src/apexquant/features/events.py` | `74` | `1` | **99%** | PIT binary-search event alignment (`FIX-04`) |
| `indian_equity_agent/backtest/metrics.py` | `67` | `1` | **99%** | Sharpe, Sortino, Calmar, Max DD, benchmark metrics |
| `indian_equity_agent/execution/cost_calculator.py` | `70` | `1` | **99%** | Statutory STT, stamp duty, GST, exchange & SEBI levies |
| `src/apexquant/market/universes.py` | `45` | `1` | **98%** | Point-in-time listing/delisting universe filtering |
| `src/apexquant/core/schemas.py` | `333` | `10` | **97%** | Canonical Pydantic v2 market & research records |
| `indian_equity_agent/backtest/research_backtest.py` | `80` | `3` | **96%** | Chronological research simulator wrapper |
| `src/apexquant/research/hypotheses.py` | `43` | `2` | **95%** | `QuantitativeHypothesisRunner` |
| `indian_equity_agent/web/research_api.py` | `247` | `16` | **94%** | V2 12-section workstation backend routes |
| `src/apexquant/data/validation/auditor.py` | `64` | `4` | **94%** | OHLC invariants, >20% jump anomalies & duplicates |
| `src/apexquant/api/security.py` | `58` | `4` | **93%** | Constant-time Bearer auth, origin checks & rate limiter (`FIX-08`) |
| `indian_equity_agent/research/statistics.py` | `477` | `38` | **92%** | Welch, MWU, ADF, Engle-Granger, White HC3, Newey-West HAC, BH FDR |
| `indian_equity_agent/backtest/engine.py` | `138` | `12` | **91%** | Isolated `KillSwitch(persist=False)` & final bar accounting (`FIX-06a`, `FIX-10`) |
| `indian_equity_agent/execution/paper_broker.py` | `104` | `9` | **91%** | Simulated portfolio & MIS/CNC short-margin check (`FIX-07`) |
| `indian_equity_agent/models/__init__.py` | `320` | `41` | **87%** | Baselines, Ridge, L2 Logistic, RF/GBM stumps, holdout Platt (`FIX-01`) |
| `src/apexquant/data/storage/analytical_store.py`, `metadata_store.py` | `203` | `38` | **81%** | DuckDB Parquet pushdown & PostgreSQL/SQLite metadata store |
| `indian_equity_agent/regimes/__init__.py` | `218` | `55` | **75%** | Forward HMM, GMM, causal K-Means (`FIX-05`) |
| `indian_equity_agent/market_data/{yfinance_source,validator,market_scanner,market_news}.py` | `340` | `176` | **48%** | Live network / RSS branches bypassed in offline sandbox |
| `indian_equity_agent/web/trader_service.py` | `763` | `500` | **34%** | Async live polling loops excluded due to Windows `socketpair()` hang |
| `indian_equity_agent/execution/{groww_broker,kite_broker}.py` | `819` | `410` | **50%** | External live broker HTTP paths intentionally mocked / disabled |
| `indian_equity_agent/cli/{main,dashboard}.py` | `280` | `280` | **0%** | Legacy Rich terminal CLI; unexercised by automated pytest suites |

---

## 3. Regression Proof Suite (`tests/test_audit_regression_fixes.py` — 15/15 Passed)

- `test_yfinance_cache_key_isolates_date_windows_and_limits` (`FIX-02`)
- `test_mock_source_rng_isolation_symbol_anchor_limit_and_nse_hours` (`FIX-03`)
- `test_pit_events_tz_naive_and_aware_alignment` (`FIX-04`)
- `test_gemini_analyst_lazy_client_init_avoids_import_stall` (`FIX-09`)
- `test_platt_calibration_evaluates_strictly_out_of_sample_holdout` (`FIX-01`)
- `test_kmeans_causal_out_of_sample_invariance` (`FIX-05`)
- `test_backtest_no_duplicate_final_benchmark_bar` (`FIX-06a`)
- `test_paper_broker_rejects_underfunded_short_orders` (`FIX-07`)
- `test_yfinance_preserves_index_caret_symbols` (`FIX-11`)
- `test_backtest_engine_isolates_kill_switch_from_disk` (`FIX-10`)
- `test_vwap_causal_precomputed_feature_parity` (`FIX-06b`)
- `test_non_loopback_write_requires_api_token_and_hard_research_lock` (`FIX-08`)
- `test_ui_displays_four_epistemic_categories_and_simulation_boundary` (`FIX-12`)
- `test_real_groww_balance_and_demat_holdings_sync_in_paper_mode`
- `test_non_manual_strategy_market_history_and_real_charts_ui`

---

## 4. Static Analysis, Type Checking, Security, Startup & Benchmark Checks

| Check Command | Observed Result | Details |
| :--- | :--- | :--- |
| `ruff check src indian_equity_agent tests benchmarks scripts` | **Passed (`0` errors)** | `All checks passed!` (down from 48 baseline errors) |
| `mypy --check-untyped-defs src indian_equity_agent` | **Passed (`0` errors)** | `Success: no issues found in 141 source files` (down from 4 errors) |
| `bandit -c pyproject.toml -ll -r src indian_equity_agent` | **Passed (`0` Medium/High)** | `No issues identified.` across `21,892` LOC (`24` Low, `2` `#nosec`) |
| Clean FastAPI App Import (`python -c "...from indian_equity_agent.web.app import app..."`) | **Passed (`4.193s`, exit `0`)** | Title: `'ApexQuant Autonomous Intelligence, Research & Trading Platform'`, `40` mounted routes |
| `python benchmarks/benchmark_suite.py` (`50,000` synthetic rows) | **Passed (exit `0`)** | `vectorized_matrix` `0.0705s` (`0.16 MB`) vs `event_loop_6x` `4.5883s` (`1.86 MB`) = **`65.08x`** speedup; DuckDB SQL `0.1007s` vs SQLite `1.2145s`; NumPy `0.0007s` vs Pandas `0.0568s` / Polars `0.103s` |
| `python scripts/run_reproducible_study.py` (`seed=42`, synthetic sample) | **Passed (exit `0`)** | Experiment `EXP_20261209_042949_012cc0`, SHA-256 checksums + holdout metrics (`eval_sample_count=36`, `raw_full_val_roc_auc=0.583`) |
| `python scripts/run_regime_feature_stability_study.py` (`2020–2026` NSE real data) | **Passed (exit `0`)** | Aligned `8,435` rows across `^NSEI` + 5 heavyweights (`RESEARCH_STUDY.md`); `--offline-synthetic` also verified |

---

## 5. Known Testing Limitations

1. Live broker HTTP workflows (`GrowwBroker`, `KiteConnectBroker`) and `GeminiMarketAnalyst` generative completions execute against mocked adapters during automated CI because live account credentials are never checked into source control.
2. Live `yfinance` Yahoo Finance queries require external internet DNS/HTTPS access (unavailable inside strict offline sandboxes; verified via unsandboxed study execution and covered in offline tests via `MockMarketDataSource` / injected mocks).
3. Legacy CLI entrypoints (`indian_equity_agent/cli/main.py`, `dashboard.py`) carry `0%` automated coverage and were preserved unchanged for backward compatibility outside core FastAPI/quant pipelines.
