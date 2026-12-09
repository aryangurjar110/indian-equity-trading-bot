# TESTING STRATEGY

ApexQuant combines unit, integration, statistical differential (`scipy` / `statsmodels`), Hypothesis property-based tests, causality regression, fault-injection, and static analysis checks across `tests/` and `indian_equity_agent/tests/`.

---

## 1. Test Suites

| Suite Location | Verification Target |
| :--- | :--- |
| `tests/test_apexquant_phase1.py` | Package structure, `apexquant` <-> `indian_equity_agent` shim parity, symbol normalization, Protocol compliance, `RateLimitMiddleware`, constant-time Bearer auth |
| `tests/test_apexquant_phase2.py` | 2:1 Split + cash dividend continuity adjustments, `PointInTimeUniverse` survivorship audit, unexplained price-jump detection, PyArrow Parquet + DuckDB `read_parquet` SQL, honest PostgreSQL fallback |
| `tests/test_apexquant_phase3.py` | Exact numerical differential checks vs `scipy.stats` and `statsmodels.adfuller`, Newey-West HAC covariance matrix parity vs `statsmodels.OLS(..., cov_type="HAC")`, `FeatureRegistry` causality invariance, `O(N log E)` binary-search PIT event alignment, `QuantitativeHypothesisRunner` |
| `tests/test_apexquant_phase4.py` | Tamper-evident SHA-256 model JSON reload (`max_abs_diff == 0.0`), checksum tamper `ResearchIntegrityError`, `SklearnHistogramGBMClassifier`, 1D Partial Dependence |
| `tests/test_apexquant_phase5.py` | `MultiAssetPortfolioLedger` split/dividend ex-date cash/share accounting, `MultiAssetEventBacktester` vs `VectorizedPortfolioEngine` differential parity, zero future-bar leakage |
| `tests/test_apexquant_phase6.py` | Subsidiary/sector entity resolution, TF-cosine event novelty detection, causal analog filtering, primary vs secondary sentiment disagreement |
| `tests/test_apexquant_phase7.py` | 12-section sanitized HTML workstation verification, XSS `esc()` presence, V2 research endpoints (`/market-observatory`, `/statistics/series`, `/health`, `/reports`), `verify_api_access` enforcement across all `POST` routes |
| `tests/test_apexquant_phase8_hypothesis.py` | Hypothesis property tests (`40+` shrunken examples per invariant) for statutory tax arithmetic, symbol idempotency, zero-weight flat equity invariance, and split OHLC preservation |
| `tests/test_audit_regression_fixes.py` | Regression proof suite (`13` cases) for every confirmed audit fix: cache isolation, PRNG/NSE-hour isolation, PIT event tz alignment, lazy GenAI client, OOS Platt calibration, causal K-Means, final BT bar parity, paper short margin, `KillSwitch` isolation, `^NSEI` formatting, `VWAP` feature parity, non-loopback auth & UI epistemic boundaries |
| `indian_equity_agent/tests/test_*.py` | Core broker adapters, statutory fee calculator invariants, risk engine rules, technical indicators, exit manager, audit logger, and legacy trader service |

---

## 2. Static & Security Verification Gates

```bash
ruff check src indian_equity_agent tests benchmarks scripts
mypy --check-untyped-defs src indian_equity_agent
bandit -c pyproject.toml -ll -r src indian_equity_agent
pytest tests indian_equity_agent/tests --cov=src/apexquant --cov=indian_equity_agent --cov-report=term-missing -v
```

### Windows Sandbox Note
Under OS sandboxes that restrict local TCP loopback `socketpair()` calls used by Windows `asyncio` `ProactorEventLoop` and Starlette `TestClient`, run the synchronous suite cleanly:
```bash
pytest tests indian_equity_agent/tests -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints" -v
```
