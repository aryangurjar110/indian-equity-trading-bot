# CONTRIBUTING to ApexQuant

Thank you for helping improve **ApexQuant**! Contributions are welcome across quantitative research, leakage diagnostics, Indian market adapters, econometrics, backtesting, frontend UX, documentation, and test coverage.

All contributions must uphold **scientific honesty, zero look-ahead leakage, reproducible validation, and deterministic execution safety**.

---

## 1. Local Development Setup

Python **3.11 or 3.12** is recommended (`pyproject.toml` targets `py312`).

```bash
git clone https://github.com/aryangurjar110/indian-equity-trading-bot.git
cd indian-equity-trading-bot

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -e ".[research,dev]"
# Or install directly via pip requirements:
# pip install -r requirements.txt
# pip install scipy statsmodels scikit-learn duckdb pyarrow mlflow polars pytest pytest-cov hypothesis ruff mypy bandit httpx

pre-commit install
```

Quick sanity check (runs 100% offline with synthetic sample data):
```bash
python examples/01_quickstart_falsify.py
python examples/02_causal_features_and_walkforward.py
```

---

## 2. Non-Negotiable Engineering & Quantitative Rules

1. **Zero Look-Ahead Leakage**: Features, normalizers, and regime estimators evaluated at bar $t$ may depend only on timestamps $\le t$. Never use `.bfill()`, future-centered rolling windows, or full-sample mean/std scaling. Validate new features with [`verify_causal_feature_invariance`](src/apexquant/research/validation.py) and `LeakageAndBiasDetector`.
2. **Epistemic Honesty**: Keep `OBSERVED_MARKET_DATA`, `MODEL_ESTIMATE`, `HISTORICAL_SIMULATION`, and `SAMPLE_SYNTHETIC_DATA` strictly separated. Never report synthetic random-walk runs as market evidence, never hide negative or inconclusive findings, and never promise returns.
3. **Preserve Deterministic Risk & Non-Execution Defaults**: Keep `RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, and `BROKER_TYPE=paper` as defaults. Never allow LLMs or strategies to bypass [`RiskEngine`](indian_equity_agent/risk/engine.py) veto rules or [`KillSwitch`](indian_equity_agent/risk/kill_switch.py).
4. **Isolate Persistence in Tests & Examples**: Always write databases, parquet datasets, and artifacts to `tmp_path` or `tempfile.TemporaryDirectory()`. Never mutate tracked `data/` files during automated tests.
5. **Zero Committed Secrets**: Never commit `.env` values, `GEMINI_API_KEY`, `GROWW_*`, or `APEXQUANT_API_TOKEN`.

---

## 3. Quality Gate Commands

Run these checks locally before opening a pull request:

```bash
# 1. Static lint & security patterns
ruff check src indian_equity_agent tests benchmarks scripts examples

# 2. Type checking
mypy --check-untyped-defs src indian_equity_agent

# 3. Security audit (high & medium findings must remain 0)
bandit -c pyproject.toml -ll -r src indian_equity_agent

# 4. Run APEXQUANT FALSIFY & example scripts
pytest tests/test_apexquant_falsify.py -v
python examples/01_quickstart_falsify.py
python examples/02_causal_features_and_walkforward.py
python examples/03_nse_cost_impact_stress.py

# 5. Full test suite (on Windows native shell, exclude 4 TestClient/asyncio socketpair tests if loopback event loop issues occur; run full suite on Linux CI)
pytest tests indian_equity_agent/tests -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints" -q
```

> **Note on Windows Test Exclusion**: On some Windows Python setups, Starlette `TestClient` + `asyncio` `ProactorEventLoop._make_self_pipe()` throws a Windows `socketpair` permission error on 4 legacy endpoint lifecycle tests (`test_start_stop_position`, `test_fast_position_cleanup`, `test_market_timing_gate`, `test_web_api_endpoints`). On Linux / GitHub Actions Ubuntu runners all tests execute without deselection.

---

## 4. Good First Issues & How to Pick Work

New to ApexQuant? Check [`ROADMAP.md`](ROADMAP.md#good-first-issues-beginner-friendly-contributions) for self-contained beginner-friendly tasks across Indian holiday calendars, bias detectors, documentation examples, UI exports, and PostgreSQL integration tests.

## 5. GitHub Actions CI Activation Note

A production-ready CI definition is maintained in [`docs/ci.workflow.template.yml`](docs/ci.workflow.template.yml). If pushing from a token without the `workflow` OAuth scope, copy `docs/ci.workflow.template.yml` to `.github/workflows/ci.yml` in the GitHub web UI (**Actions -> Set up a workflow yourself**) or refresh CLI scopes via `gh auth refresh -h github.com -s workflow`.

## 6. Pull Request Process

1. Fork or branch cleanly from `main`.
2. Ensure tests cover both happy paths and failure/edge cases.
3. Update `README.md`, `DATA_DICTIONARY.md`, or `CHANGELOG.md` if public interfaces or experimental behavior change.
4. Fill out [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) accurately without skipping negative findings.
