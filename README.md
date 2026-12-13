# ApexQuant — Indian Equity Trading & Research Platform

A practical, research-first system for trading Indian equities (NSE/BSE). Built to separate signal from noise using rigorous statistical validation, exact transaction cost modeling, and a clean execution layer that connects directly to Groww.

---

## What This Actually Does

**Three things, done well:**

1. **Research Engine** — Tests trading ideas against 5+ years of real NSE data using purged walk-forward validation, leakage detection, and honest cost accounting (STT, stamp duty, exchange fees, SEBI, GST). Most strategies fail this filter. The ones that survive get deployed.

2. **Autonomous Trading Desk** — A FastAPI web app with a clean dashboard. Start/stop trading, connect Groww, watch live P&L, manage positions, and set risk limits. Paper mode by default. Live execution only when you explicitly authorize it.

3. **High-Performance Core** — Bottlenecks (backtesting, feature extraction, portfolio math) rewritten in Rust via PyO3. Same Python API, 2–25x faster, numerically identical results.

---

## Quick Start

```bash
# Clone and set up
git clone https://github.com/aryangurjar110/indian-equity-trading-bot.git
cd indian-equity-trading-bot

python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/Mac: source .venv/bin/activate

pip install -e ".[research,dev]"

# Optional: compile Rust acceleration (auto in Docker/Render)
pip install maturin
maturin build --release --interpreter python --manifest-path rust/apexquant_rs/Cargo.toml
pip install rust/wheels/apexquant_rs-*.whl
```

**Run locally (paper mode, safe defaults):**
```bash
PYTHONPATH=src uvicorn indian_equity_agent.web.app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 — you'll see the trading dashboard.

**Deploy to Render:** Push to main. `render.yaml` and `Dockerfile` handle the multi-stage build automatically.

---

## Project Structure

```
src/
  apexquant/              # Research & quantitative core
    backtesting/          # Event-driven backtester (chronological, no look-ahead)
    models/               # ML models with purged CV & Platt calibration
    research/             # Hypothesis testing, leakage detection, econometrics
    features/             # Causal technical indicators (Rust-accelerated)
    data/                 # OHLCV validation, corporate actions, storage

indian_equity_agent/      # Trading execution & web layer
  web/
    app.py                # FastAPI endpoints (/api/status, /api/trader/start, etc.)
    trader_service.py     # Autonomous loop: scan → signal → risk → execute
  execution/
    groww_broker.py       # Official Groww SDK wrapper (encrypted, idempotent)
    paper_broker.py       # Realistic paper simulation with exact costs
    cost_calculator.py    # Every NSE statutory charge modeled
  risk/
    engine.py             # 12 deterministic veto rules
    kill_switch.py        # Emergency circuit breaker
  strategies/             # 5 regime-adaptive strategies
  regimes/                # Market regime detection (HMM + rule-based)
  indicators/             # Technical features (price action, volume, volatility)

rust/
  apexquant_rs/           # PyO3 Rust kernels for hot paths
    causal_features.rs    # 22+16 indicators, zero-allocation
    backtest.rs           # Vectorized portfolio engine
    portfolio_math.rs     # Sharpe, Sortino, drawdown, risk metrics

tests/                    # 90 passing tests (unit + integration)
benchmarks/               # Measured speedups & numerical parity checks
```

---

## Key Design Decisions

| Area | Approach | Why |
|------|----------|-----|
| **Validation** | Purged walk-forward, disjoint calibration, placebo tests | Prevents look-ahead bias & overfitting |
| **Costs** | Every NSE fee modeled (STT, stamp, exchange, SEBI, GST) | Paper results match reality |
| **Risk** | 12 hard veto rules outside strategy code | Fail-closed, auditable |
| **Live trading** | Explicit opt-in: `ALLOW_LIVE_EXECUTION=true` + verified Groww + confirm flag | No accidental real orders |
| **Performance** | Only profiled bottlenecks in Rust; pure-Python fallback always works | No fragile dependencies |
| **Data** | `OBSERVED_MARKET_DATA` tagged; synthetic data clearly separated | Honest provenance |

---

## The Dashboard

Clean, single-page trading desk at `/` and `/terminal`:
- **Top bar**: Market clock, Groww connection status, kill switch
- **Command deck**: Start/Stop, strategy readout, max loss, profit target, session limit
- **KPIs**: Real wallet balance, equity, day P&L (gross & net after charges), drawdown, risk slots
- **Charts**: NSE OHLCV with EMA 20/50, regime matrix, balance curve, watchlist breadth
- **Blotter tabs**: Positions, Holdings, Orders, Risk Limits, Analytics
- **Modals**: Kill switch (token confirmation), Trading mode (paper/live), Disconnect Groww
- **Zero CDN**: Local Lucide icons, no external calls

---

## Verified Benchmarks (Windows 11, Python 3.12, 12 cores)

| Workload | Python | Rust (PyO3) | Speedup |
|----------|--------|-------------|---------|
| EMA crossover grid (32×50×5k bars) | 0.95s | 0.04s | **26x** |
| Chronological backtest (1k×6) | 2.47s | 0.10s | **24x** |
| Feature extraction (22 ind × 100k rows) | 0.66s | 0.09s | **7x** |
| Portfolio metrics (100k pts, 10k trades) | 0.05s | 0.016s | **3x** |

**Numerical parity**: Final equity delta ≤ ₹0.02 on ₹500k; Sharpe delta 0.00.

---

## Running Tests

```bash
# Code quality
ruff check src indian_equity_agent tests
mypy --check-untyped-defs src indian_equity_agent
bandit -c pyproject.toml -ll -r src indian_equity_agent

# Unit & integration (90 tests)
pytest indian_equity_agent/tests -v

# Rust parity verification
pytest tests/test_rust_equivalence_and_parity.py -v
```

---

## Live Deployment

**Render URL**: https://indian-equity-trading-bot.onrender.com/

Health endpoint: `GET /api/status` → HTTP 200

Environment variables (set in Render dashboard, never in repo):
- `APEXQUANT_API_TOKEN` — Bearer token for authenticated endpoints
- `GEMINI_API_KEY` — Optional, for AI analyst
- `GROWW_API_KEY`, `GROWW_API_SECRET`, `GROWW_ACCESS_TOKEN` — For live trading
- `RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper` — Safe defaults

---

## Documentation

| File | Purpose |
|------|---------|
| `FALSIFY_REPORT.md` | 5-year NSE falsification study (5/6 hypotheses rejected) |
| `RESEARCH_STUDY.md` | Regime detection & feature stability analysis |
| `ARCHITECTURE.md` | Component design & data flow |
| `RESEARCH_METHODOLOGY.md` | Validation standards & statistical approach |
| `SECURITY.md` | Auth model, encrypted vault, execution guards |
| `CHANGELOG.md` | Release history |

---

## License

MIT — see `LICENSE`.

---

## A Note on Honesty

This project started as a research experiment to see if any simple strategy survives rigorous falsification on Indian markets. **Most don't.** The dashboard and execution layer exist so that when something *does* pass the filter, you can actually trade it — safely, with real costs accounted for, and full auditability.

No synthetic backtests. No hidden look-ahead. No "AI magic." Just disciplined engineering applied to a hard problem.