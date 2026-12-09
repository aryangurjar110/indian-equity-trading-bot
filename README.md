# APEXQUANT — Autonomous Quantitative Research, NSE Market Intelligence & Execution Workstation

**ApexQuant** (`indian-equity-trading-bot`) is an open-source quantitative research platform, market data validation engine, econometric laboratory, and risk-gated execution workstation engineered for **Indian Equities (NSE / BSE)**.

- **Live Deployed Workstation (Render):** https://indian-equity-trading-bot.onrender.com/
- **Research Laboratory (12 Sections):** https://indian-equity-trading-bot.onrender.com/research
- **Autonomous AI Agent Console:** https://indian-equity-trading-bot.onrender.com/agent
- **Autonomous Engineering (AEE) Console:** https://indian-equity-trading-bot.onrender.com/aee
- **Interactive OpenAPI Reference:** https://indian-equity-trading-bot.onrender.com/docs

> **Epistemic & Non-Execution Standard:**  
> ApexQuant explicitly distinguishes **(1) Observed Historical Data** (`OBSERVED_MARKET_DATA`), **(2) Statistical Associations** (`STATISTICAL_ASSOCIATION`), **(3) Model Estimates** (`MODEL_ESTIMATE`), **(4) Hypothetical Simulations** (`HISTORICAL_SIMULATION`), and **(5) Synthetic Demo Data** (`SAMPLE_SYNTHETIC_DATA`).  
> Correlation never implies causation, model probabilities are never presented as guaranteed outcomes, and real-money brokerage execution remains **disabled by default** (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper`).

---

## Key Capabilities

### 1. Autonomous Execution Desk (`/`) & Real Groww Sync
- **Real Groww Balance & Demat Synchronization**: Connects through official `growwapi` SDK / TOTP / Daily Access Token credentials stored in a local Fernet-encrypted vault (`EncryptedCredentialVault`). Displays live **Available Cash, Used Margin, Collateral, Demat Holdings Value, and Total Account Value** distinctly from simulated Paper cash — even while execution remains safely locked in Paper Mode.
- **Non-Manual Regime-Adaptive Strategy Selection**: Strategies are never picked blindly from a manual UI dropdown. `AutonomousTraderService` evaluates causal market features (`ADX`, `RSI-14`, `BB Width`, `VWAP` extension, volume surge), chronological volatility regimes (`^NSEI`), and `StrategyEvolutionEngine` closed-trade weights (`0.20x–2.50x`) to select automatically across **Trend Following**, **VWAP Institutional Reversion**, **Momentum Breakout**, **Mean Reversion**, and **Volatility Breakout**.
- **Real Backend Telemetry Graphs**: Interactive SVG price/EMA(20/50)/volume charts (`/api/market/history`), watchlist daily return breadth bars (`/api/market/quotes`), observed account balance & closed-trade cumulative P&L curves (`/api/analytics`), and autonomous strategy allocation weights (`/api/strategy/autonomous`).
- **12 Independent Deterministic Risk Rules**: `RiskEngine` sits outside strategy and LLM paths and enforces `EmergencyKillSwitchRule`, `ResearchExecutionGuardRule`, `MarketSessionRule` (`09:15–15:15 IST`), `DataFreshnessRule`, daily loss & drawdown ceilings, exposure caps, circuit-band checks, and Indian statutory friction (`STT`, stamp duty, NSE fees, GST, SEBI & IPFT levies).

### 2. Quantitative Research Laboratory (`/research`)
- **Point-in-Time Data Pipeline & Storage**: Historical OHLCV validation (OHLC order invariants, `>20%` jump detection, duplicate cleanup), split/bonus/dividend corporate-action accounting, `O(N log E)` binary-search PIT event alignment (`publication_timestamp <= bar_timestamp`), Parquet/DuckDB analytics, and PostgreSQL with explicit `sqlite_fallback` reporting.
- **Econometrics & Market Regimes**: Pure-NumPy/`scipy`/`statsmodels`-verified Welch t-tests, Mann-Whitney U, Ljung-Box autocorrelation, White HC3 & Newey-West HAC OLS errors, MacKinnon ADF stationarity, Engle-Granger cointegration, Benjamini-Hochberg FDR multiple-testing correction, circular-block bootstrap, causal forward HMM filtering, Diagonal GMM, and causal K-Means.
- **Model Laboratory & Chronological Simulation**: Baselines (`MajorityClassBaseline`, `HistoricalMeanBaseline`), Ridge, L2 Logistic Regression, Random Forest / Gradient Boosted / HistGBM trees with purged walk-forward splits, disjoint holdout Platt calibration, tamper-evident SHA-256 JSON artifacts (zero `pickle`), LEAN-inspired multi-asset `EventClock` + `VectorizedPortfolioEngine` parameter sweeps.
- **APEXQUANT FALSIFY (`src/apexquant/falsify/`)**: Autonomous disproof-first hypothesis falsification engine integrating causal hypothesis generation (`HypothesisGenerator`), prefix-truncation causality invariance & future-target correlation probes (`LeakageAndBiasDetector`), circular-block permutation placebo tests, Benjamini-Hochberg FDR multiple-testing correction, purged walk-forward calibration vs `MajorityClassBaseline`, and 4-tier NSE statutory + slippage erosion (`0x`, `1.0x+5bps`, `1.5x+10bps`, `2.0x+20bps`), exposed via `/api/research/falsify/*`, `/research` UI, and `test_statistical_hypothesis(falsify=True)`.

### 3. Autonomous AI Orchestrator (`/agent`) & Engineering Engine (`/aee`)
- **Agent Orchestrator (`src/apexquant/agent/`)**: Persistent SQLite WAL / PostgreSQL background worker, crash recovery, 16 Pydantic-typed tools, `SelfEvaluatorVerifier` epistemic checking, and 5-tier SHA-256 memory guarded by `AgentPolicyGuard`.
- **AEE System (`src/apexquant/aee/`)**: Isolated Git worktree runner, static + quantitative anti-leakage auditor, automated pytest scorecard, and human-gated approval queue (`auto_activation_allowed=False`).

---

## System Architecture

```text
+------------------------------------------------------------------------------------+
|                   ApexQuant Workstation, Desk & Control APIs                       |
|   frontend/trading_dashboard.html (/)  |  workstation.html (/research)             |
|   agent_console.html (/agent)          |  aee_console.html (/aee)                  |
|   FastAPI Security: Constant-Time Bearer Auth + RateLimitMiddleware + Origin Guard |
+------------------------------------------+-----------------------------------------+
                                           |
      +------------------------------------+------------------------------------+
      v                                    v                                    v
+--------------------------+   +---------------------------+   +---------------------------+
| Data & Event Layer       |   | Research & Model Engine   |   | Execution & Risk Layer    |
|--------------------------|   |---------------------------|   |---------------------------|
| src/apexquant/data/      |   | indian_equity_agent/      |   | indian_equity_agent/      |
|  OHLC & jump auditor,    |   |  research/ (HAC, HC3,     |   |  execution/ (PaperBroker, |
|  Parquet/DuckDB + SQL    |   |  ADF, BH FDR, EventStudy) |   |  GrowwBroker, CostCalc)   |
| src/apexquant/market/    |   |  regimes/ (Forward HMM,   |   |  risk/ (12 veto rules,    |
|  corporate actions,      |   |  GMM, causal K-Means)     |   |  persistent KillSwitch)   |
|  PointInTimeUniverse     |   |  models/ (Baselines,      |   | src/apexquant/backtesting/|
| src/apexquant/features/  |   |  Platt holdout, SHA-256)  |   |  EventClock, Ledger,      |
|  causal tech & PIT events|   |  strategies/ (5 engines)  |   |  Vectorized sweeps        |
+--------------------------+   +---------------------------+   +---------------------------+
```

---

## Flagship Empirical Research Study ([RESEARCH_STUDY.md](RESEARCH_STUDY.md))

Evaluated on **real daily NSE observations (`2020-01-29` to `2026-11-23`, 8,435 panel rows)** across `^NSEI`, `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, and `ICICIBANK.NS` without look-ahead bias:

| Question | Key Empirical Result (`OBSERVED_MARKET_DATA`) |
| :--- | :--- |
| **Q1. Regime Separability** | Causal 2-state HMM filtering separates future 5d annualized volatility out of sample: **21.80% High-Vol vs 10.95% Low-Vol** (Welch $t = 4.2002$, $p = 0.000471$, Hedges' $g = 1.6303$). |
| **Q2. Feature Stability** | **11 of 12** technical & volatility features undergo statistically significant distribution shift across 2020–2023 vs 2023–2026 (`BH FDR < 0.05`), led by rolling 60d volatility (`PSI = 1.1127`) and Amihud illiquidity (`PSI = 1.0792`). |
| **Q3–Q5. Baselines vs ML** | Out of sample (`n = 2,930`), **`MajorityClassBaseline` (`Log Loss = 0.6999`, `Brier = 0.2534`, `ROC-AUC = 0.5000`) outperformed** `LogisticL2` (`0.7047`, AUC `0.4976`), `RandomForest` (`0.7040`, AUC `0.4774`), and `GradientBoost` (`0.7043`, AUC `0.4798`), winning or tying **6 of 8** purged walk-forward folds. Net-of-cost `TrendFollowingStrategy` on `RELIANCE.NS` returned `-2.78%` vs `+181.73%` buy-and-hold after `₹3,609.08` statutory charges. |

Reproduce anytime:
```bash
python scripts/run_regime_feature_stability_study.py
# Or force deterministic offline verification:
python scripts/run_regime_feature_stability_study.py --offline-synthetic
```

### APEXQUANT FALSIFY Empirical Audit ([FALSIFY_REPORT.md](FALSIFY_REPORT.md))
Evaluated autonomously across **5 years of real daily NSE data (`2021-12-10..2026-12-09`, `OBSERVED_MARKET_DATA`)** for `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, and `ICICIBANK.NS`:
- **Verdict Summary**: `5 FALSIFIED`, `1 INCONCLUSIVE`, `0 SURVIVED_PROVISIONAL` (`critical leakage flags: 0`, leakage canary probes `canary_passed=True`, `production_pipeline_clean=True`).
- **Transaction Cost Erosion Reality**: Even where `HYP_FALSIFY_06_VOLUME_SURGE_BREAKOUT` showed positive gross frictionless edge (`+0.4346%/trade`, `placebo p = 0.0247`, `BH FDR q = 0.0007`), `1.0x` Indian statutory delivery charges + `5 bps` slippage (`0.4194%` drag) reduced expectancy to `+0.0153%/trade` (`-3.66%` cumulative) while L2 Logistic Regression failed `MajorityClassBaseline` Log Loss (`0.7091` vs `0.6981`, beating only `2/5` purged folds).

Reproduce anytime:
```bash
python scripts/run_falsify_study.py --days 1825 --folds 5 --permutations 80
# Deterministic offline synthetic canary run (labeled SAMPLE_SYNTHETIC_DATA, non-evidence):
python scripts/run_falsify_study.py --offline-synthetic --days 365 --folds 3 --permutations 25
```

---

## Implementation Maturity Status

| Component | Status | Notes / Limitations |
| :--- | :---: | :--- |
| **Core Schemas, Data Validation & Storage** | **Completed** | Strict Pydantic v2 contracts, OHLC/jump auditor, Parquet/DuckDB + PostgreSQL/`sqlite_fallback` |
| **Econometrics, Regimes & Model Calibration** | **Completed** | Forward HMM, causal K-Means, holdout Platt scaling, SHA-256 model JSON (`zero pickle`) |
| **Event & Vectorized Backtesting + 12-Rule Risk** | **Completed** | Isolated `KillSwitch(persist=False)` simulations, MIS/CNC short margin, statutory Indian tax engine |
| **Trading Desk (`/`), Real Balance & Auto Strategy** | **Completed** | Institutional UI with real OHLCV/EMA/volume charts, non-manual autonomous selector & Groww sync |
| **Autonomous AI Orchestrator (`/agent`) & AEE (`/aee`)** | **Experimental / Local** | Worker queue & worktree pipeline verified locally; LLM completions require `GEMINI_API_KEY` |
| **Survivorship-Free NSE Panel & L1 Order Book** | **Planned / Future** | Free `yfinance` feeds omit delisted NSE tickers, historical PIT fundamental dates & L1 bid/ask quotes (`0.0`) |

---

## Quickstart: Local, Docker & Render

### 1. Local Setup
```bash
git clone https://github.com/aryangurjar110/indian-equity-trading-bot.git
cd indian-equity-trading-bot
pip install -r requirements.txt

# Optional full quantitative research, statistics & QA stack:
pip install scipy statsmodels scikit-learn duckdb pyarrow mlflow polars pytest pytest-cov hypothesis ruff mypy bandit httpx

# Start server (fail-closed defaults: RESEARCH_MODE=true, BROKER_TYPE=paper)
PYTHONPATH=src uvicorn indian_equity_agent.web.app:app --host 127.0.0.1 --port 8000
```

### 2. Render Deployment (`render.yaml`)
The repository includes a ready [render.yaml](render.yaml) blueprint (`runtime: python`, `plan: free`, `healthCheckPath: /api/research/overview`, `RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper`):
1. Connect GitHub repository `aryangurjar110/indian-equity-trading-bot` (`main` branch) to Render.
2. **Remote Write Authentication (`APEXQUANT_API_TOKEN`)**: By security design (`src/apexquant/api/security.py`), non-loopback `POST`/`PUT`/`PATCH`/`DELETE` routes reject unauthenticated calls with `HTTP 401` unless `APEXQUANT_API_TOKEN` is configured in Render Environment Variables and pasted once into the **API Token** box on the Trading Desk header.
3. Never commit `GEMINI_API_KEY`, `GROWW_API_KEY`, `GROWW_API_SECRET`, or `APEXQUANT_API_TOKEN` into Git.

---

## Verification, Testing & Benchmarks

Latest verified execution results are tracked in [TEST_RESULTS.md](TEST_RESULTS.md):

```bash
# Static analysis, strict type checking & security scan
ruff check src indian_equity_agent tests benchmarks scripts
mypy --check-untyped-defs src indian_equity_agent
bandit -c pyproject.toml -ll -r src indian_equity_agent

# Regression proof suite for audit, real Groww balance & autonomous UI invariants (15/15)
pytest tests/test_audit_regression_fixes.py -v

# APEXQUANT FALSIFY suite (5/5: hypothesis catalog, leakage canary, synthetic noise disproof, API auth & agent tool)
pytest tests/test_apexquant_falsify.py -v

# Full pytest suite (156 passed, 4 Windows loopback socketpair cases deselected)
pytest tests indian_equity_agent/tests -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints" --cov=src/apexquant --cov=indian_equity_agent --cov-report=term-missing -q

# Reproducible computational benchmarks (50,000 rows: 65.08x vectorized sweep speedup)
python benchmarks/benchmark_suite.py
```

---

## Technical & Audit Documentation

- [AUDIT_REPORT.md](AUDIT_REPORT.md) — Deep repository audit & 11 reproduced defect findings
- [FIX_LOG.md](FIX_LOG.md) — Commit-linked history (`FIX-01`–`FIX-12`) & remaining gaps
- [RESEARCH_STUDY.md](RESEARCH_STUDY.md) — Empirical NSE Regime & Feature Stability study (`2020–2026`)
- [FALSIFY_REPORT.md](FALSIFY_REPORT.md) — Autonomous hypothesis falsification, leakage canary, & NSE cost stress study (`2021–2026`)
- [RESEARCH_METHODOLOGY.md](RESEARCH_METHODOLOGY.md) — Econometric standards, HAC errors & anti-leakage splits
- [DATA_INTEGRITY_REPORT.md](DATA_INTEGRITY_REPORT.md) — PIT alignment, OHLC/jump auditing & survivorship gaps
- [MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md) — OOS model vs baseline evaluation & drift diagnostics
- [SECURITY_AUDIT.md](SECURITY_AUDIT.md) — API auth boundaries, secret isolation, execution locks & Bandit report
- [TEST_RESULTS.md](TEST_RESULTS.md) — Executed suite counts, module coverage & static/benchmark checks
- [ARCHITECTURE.md](ARCHITECTURE.md), [DATA_DICTIONARY.md](DATA_DICTIONARY.md), [MODEL_CARD.md](MODEL_CARD.md), [RISK_AND_LIMITATIONS.md](RISK_AND_LIMITATIONS.md), [TESTING_STRATEGY.md](TESTING_STRATEGY.md), [SECURITY.md](SECURITY.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md)
