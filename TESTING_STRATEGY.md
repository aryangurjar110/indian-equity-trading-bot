# TESTING STRATEGY

ApexQuant combines unit, integration, causality-regression, invariant/property, and fault-injection tests under `indian_equity_agent/tests/`.

---

## 1. Test Categories

| Suite File(s) | Scope & Verification Target |
| :--- | :--- |
| `test_cost_calculator.py`, `test_phase7_property_fault.py` | Exact NSE/Groww MIS & CNC statutory fees (Brokerage, STT, Stamp Duty, Exchange, SEBI, IPFT, GST) + mathematical monotonicity/positivity invariants across randomized inputs |
| `test_indicators.py`, `test_audit_fixes.py`, `test_phase1_foundation.py` | Technical indicator correctness, NaN/Inf resilience, and strict zero-bfill causal invariance (`extract_features(df)[:k] == extract_features(df[:k])`) |
| `test_market_data.py`, `test_phase2_data_storage.py` | IST market hours, holiday filtering, OHLC corruption exclusion, duplicate timestamp cleanup, provider rate-limit fallback, SHA-256 dataset versioning, DuckDB/SQLite querying |
| `test_phase3_research.py` | Exact $t$-distribution p-values, HC3 OLS parameter recovery, ADF unit-root vs AR(1), Engle-Granger cointegration, Benjamini-Hochberg/Holm/Bonferroni corrections, Bayesian conjugacy, and Market-Model Event Study CAR recovery |
| `test_phase4_intelligence.py` | Event taxonomy classification, company disambiguation (TCS vs Tata Steel), SHA-256 deduplication, chronological regime detection without future-bar leakage, ML baseline/linear/boosting calibration, PSI/KS drift checks |
| `test_backtest.py`, `test_risk_engine.py`, `test_position_sizer.py`, `test_phase5_backtest_risk.py` | Next-bar-open backtests, purged walk-forward split gap verification, cost sensitivity sweeps, fail-closed AI filter, deterministic risk rules, `ResearchExecutionGuardRule` |
| `test_groww_broker.py`, `test_paper_broker.py`, `test_exit_manager.py`, `test_market_scanner.py` | Mocked broker HTTP/SDK adapter behavior, IP whitelist/funds error classification, paper execution lifecycle |
| `test_trader_service.py`, `test_phase6_web_research.py` | End-to-end research API handlers (`/api/research/*`), workstation HTML rendering, state isolation, manual liquidation flows |

---

## 2. Execution & Environment Notes

### Running Offline Verification
```bash
pytest indian_equity_agent/tests -v
```

### Windows Sandbox / Asyncio Self-Pipe Note
On Python 3.12 on Windows, `asyncio` event loops (`test_trader_service_start_stop`, `test_fast_position_monitor_and_fee_guaranteed_exit`, `test_trader_state_persistence_and_market_timing_gate`) and Starlette `TestClient` (`test_web_api_endpoints`) open an internal loopback `AF_INET` `socketpair()` self-pipe (`proactor_events._make_self_pipe`). Under strict OS sandboxes that block loopback `accept()`, run the synchronous unit & integration suite:
```bash
pytest indian_equity_agent/tests -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints" -v
```
In standard Windows user shells and GitHub Actions (`ubuntu-latest`), the complete test suite executes without restriction.

---

## 3. Continuous Integration Checks (`docs/ci.workflow.template.yml`)
- `ruff check indian_equity_agent` (Lint & import hygiene)
- `bandit -c pyproject.toml -r indian_equity_agent` (Static security checks)
- `mypy indian_equity_agent` (Static type checks)
- `pytest indian_equity_agent/tests --cov=indian_equity_agent` (Full test verification)
