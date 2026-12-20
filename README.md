<div align="center">

<h1>APEXQUANT</h1>

<p><strong>Indian Equity Quantitative Research, Risk-Gated Execution, &amp; Paper / Groww Terminal</strong></p>

<p>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-0d1117?style=flat-square&logo=python&logoColor=3b82f6&labelColor=05070a" alt="Python 3.11 | 3.12"></a>
  <a href="rust/apexquant_rs/Cargo.toml"><img src="https://img.shields.io/badge/Rust%20PyO3-apexquant__rs%200.1.0-0d1117?style=flat-square&logo=rust&logoColor=f59e0b&labelColor=05070a" alt="Rust PyO3"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/API-FastAPI-0d1117?style=flat-square&logo=fastapi&logoColor=10b981&labelColor=05070a" alt="FastAPI"></a>
  <a href="docs/GROWW_INTEGRATION_READINESS.md"><img src="https://img.shields.io/badge/Broker-GrowwAPI%20%7C%20Paper%20Default-0d1117?style=flat-square&labelColor=05070a&color=10b981" alt="GrowwAPI and Paper Default"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0d1117?style=flat-square&labelColor=05070a&color=737373" alt="MIT License"></a>
</p>

<p>
  <a href="https://indian-equity-trading-bot.onrender.com/">Live Render Deployment</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#strategy-and-execution-pipeline">Pipeline &amp; Strategies</a> ·
  <a href="#risk-management-and-indian-statutory-costs">Risk &amp; Costs</a> ·
  <a href="#empirical-research-and-benchmark-results">Empirical Results</a> ·
  <a href="#installation-and-quick-start">Quick Start</a> ·
  <a href="#limitations-and-known-issues">Limitations</a>
</p>

</div>

---

**ApexQuant** (`apexquant-indian-equities`) is a full-stack quantitative research, historical simulation, and autonomous execution platform built for Indian equities (NSE/BSE). It pairs a compiled **Rust + PyO3** numeric backend (`apexquant_rs`) with **FastAPI**, a **12-rule deterministic risk engine**, **official Groww Trade API** orchestration, optional **Gemini schema-validated** trade confirmation, and a **pure-black browser trading desk**.

> **Default Safety Posture:** Live money execution is **disabled by default** (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper`). Even when a verified Groww account is connected to sync real margins, holdings, and positions, order execution stays isolated in `PaperBroker` (`₹500,000` default simulated capital with slippage and statutory tax deductions) unless explicitly unlocked by the operator.

---

## Table of Contents

1. [Core Capabilities](#core-capabilities)
2. [Architecture](#architecture)
3. [Strategy and Execution Pipeline](#strategy-and-execution-pipeline)
4. [Risk Management and Indian Statutory Costs](#risk-management-and-indian-statutory-costs)
5. [Groww API and Security Architecture](#groww-api-and-security-architecture)
6. [Terminal Interface and Empirical Visuals](#terminal-interface-and-empirical-visuals)
7. [Empirical Research and Benchmark Results](#empirical-research-and-benchmark-results)
8. [Installation and Quick Start](#installation-and-quick-start)
9. [Configuration and Environment Variables](#configuration-and-environment-variables)
10. [API Reference](#api-reference)
11. [Repository Structure](#repository-structure)
12. [Limitations and Known Issues](#limitations-and-known-issues)
13. [Contributing, License, and Disclaimer](#contributing-license-and-disclaimer)

---

## Core Capabilities

| Domain | Implementation Highlights | Primary Modules |
| :--- | :--- | :--- |
| **Chronological Research & Validation** | Strict prefix-causal feature extraction (`verify_causal_feature_invariance`), purged/embargoed walk-forward cross-validation, holdout Platt probability calibration, Welch/Mann-Whitney/ADF/Engle-Granger/Newey-West HAC & BH FDR statistics, SHA-256 JSON model persistence (zero `pickle`). | [`src/apexquant/research/`](src/apexquant/research/), [`indian_equity_agent/research/`](indian_equity_agent/research/), [`indian_equity_agent/models/`](indian_equity_agent/models/) |
| **Rust-Accelerated Numerics** | Safe PyO3 extension (`apexquant_rs`) releasing the GIL (`py.allow_threads`) for 22-column technical feature extraction, 16-column causal market features, OHLCV auditing, `(T x N)` vectorized portfolio sweeps, chronological backtesting, and NSE cost accounting, with transparent `use_rust=False` Python fallback. | [`rust/apexquant_rs/`](rust/apexquant_rs/), [`src/apexquant/_rust_backend.py`](src/apexquant/_rust_backend.py) |
| **Multi-Regime Strategies & Evolution** | Five rule-based intraday/swing strategies selected dynamically from real-time market regime features, weighted by Bayesian sample-size shrinkage (`0.20x–2.50x`) in a persistent trade journal. | [`indian_equity_agent/strategies/`](indian_equity_agent/strategies/), [`indian_equity_agent/regimes/`](indian_equity_agent/regimes/) |
| **Deterministic Risk & Exit Engine** | Non-bypassable 12-rule `RiskEngine` veto layer, fixed-fractional volatility sizing, persistent `KillSwitch`, `1.5s` decoupled position monitor loop, fee-covered breakeven ratcheting, and mandatory `15:15 IST` MIS auto-squareoff. | [`indian_equity_agent/risk/`](indian_equity_agent/risk/), [`indian_equity_agent/monitoring/exit_manager.py`](indian_equity_agent/monitoring/exit_manager.py) |
| **Broker & Statutory Friction** | `PaperBroker` simulator, `GrowwBroker` (`growwapi` SDK, `<= 8.0 OPS` token bucket, idempotency ledger, tick/circuit validator, order reconciliation), `KiteConnectBroker` adapter, and exact NSE/Groww MIS & CNC statutory fee modeling. | [`indian_equity_agent/execution/`](indian_equity_agent/execution/), [`indian_equity_agent/execution/groww/`](indian_equity_agent/execution/groww/) |
| **Market Data & Storage** | Multi-tier persistence via PostgreSQL (`psycopg`) or SQLite WAL, DuckDB SQL pushdown over Parquet datasets, split/bonus/dividend adjustments, and point-in-time universe filtering (`PointInTimeUniverse`). | [`src/apexquant/data/`](src/apexquant/data/), [`src/apexquant/market/`](src/apexquant/market/), [`indian_equity_agent/market_data/`](indian_equity_agent/market_data/) |
| **Web Terminal & Typer CLI** | Single-file dark dashboard (`#000000`) with responsive mobile breakpoints (`<= 640px`, `<= 400px`), native SVG telemetry charts, and a Rich-formatted CLI (`status`, `backtest`, `paper-trade`, `trade`, `kill-switch`, `web`). | [`frontend/trading_dashboard.html`](frontend/trading_dashboard.html), [`indian_equity_agent/web/`](indian_equity_agent/web/), [`indian_equity_agent/cli/`](indian_equity_agent/cli/) |

---

## Architecture

ApexQuant separates reusable quantitative primitives ([`src/apexquant/`](src/apexquant/)) and compiled Rust kernels ([`rust/apexquant_rs/`](rust/apexquant_rs/)) from the Indian equity trading runtime ([`indian_equity_agent/`](indian_equity_agent/)).

```mermaid
flowchart TB
    subgraph Client["Presentation Layer"]
        UI["frontend/trading_dashboard.html<br/>Dark Terminal SPA + Native SVG Charts"]
        CLI["indian_equity_agent/cli/main.py<br/>Typer + Rich CLI"]
    end

    subgraph API["Web & Security Layer"]
        FastAPI["indian_equity_agent/web/app.py<br/>FastAPI REST Server"]
        RL["src/apexquant/api/security.py<br/>RateLimitMiddleware + Optional Bearer"]
        Vault["src/apexquant/api/credentials.py<br/>Fernet Encrypted Credential Vault"]
    end

    subgraph Runtime["Autonomous Trading & Research Core"]
        Trader["AutonomousTraderService<br/>Scan Loop + 1.5s Position Monitor"]
        Data["Market Data & Validation<br/>YFinanceSource / MarketScanner / Auditor"]
        Quant["Features, Regimes & Evolution<br/>FeatureRegistry / MarketRegimeEngine / StrategyEvolutionEngine"]
        AI["GeminiMarketAnalyst & ConfidenceFilter<br/>Pydantic Schema Consensus"]
        Risk["RiskEngine + PositionSizer + KillSwitch<br/>12 Deterministic Rules"]
        Exits["ExitManager & IndianCostCalculator<br/>SL / Target / 15:15 IST / NSE Levies"]
    end

    subgraph Compute["Acceleration & Simulation"]
        Rust["rust/apexquant_rs (PyO3 0.24.2)<br/>GIL-Released Kernels + Python Fallback"]
        BT["BacktestEngine / MultiAssetEventBacktester / VectorizedPortfolioEngine"]
    end

    subgraph Adapters["Execution & Persistence"]
        Paper["PaperBroker (Default)<br/>INR 500k + Slippage + Costs"]
        Groww["GrowwBroker + groww/ Package<br/>8 OPS Limiter + Idempotency"]
        Kite["KiteConnectBroker<br/>Zerodha v3 REST"]
        Store["Storage & JSON State<br/>DuckDB / Parquet / SQLite / PostgreSQL"]
    end

    UI -->|HTTP Polling| RL --> FastAPI
    CLI --> Trader
    FastAPI --> Vault
    FastAPI --> Trader
    FastAPI --> Groww
    Trader --> Data --> Quant --> AI --> Risk --> Exits
    Quant --> Rust
    Exits --> Rust
    BT --> Rust
    Risk --> Paper
    Risk --> Groww
    Risk --> Kite
    Data --> Store
    Trader --> Store
```

### Data Separation & Execution Boundaries

1. **Read vs. Write Broker Separation (`data_broker` vs `execution_broker`):** When Groww credentials authenticate successfully, [`indian_equity_agent/web/app.py`](indian_equity_agent/web/app.py) switches `data_broker` to `GrowwBroker` so the terminal displays genuine Groww cash, collateral, used margin, holdings, and UCC. Meanwhile, `execution_broker` stays on `PaperBroker` unless `RESEARCH_MODE=false`, `ALLOW_LIVE_EXECUTION=true`, `BROKER_TYPE=groww`, and `APEXQUANT_HARD_RESEARCH_LOCK` is unset.
2. **Zero Phantom State:** If Groww is disconnected or authentication fails, `GrowwBroker.get_portfolio_state()` returns `0.0` cash, `0.0` equity, and `{}` positions rather than falling back to simulated balances.
3. **Fail-Closed AI Consensus:** `GeminiMarketAnalyst` enforces strict `GeminiAnalysisResponse` JSON schema parsing via the Google GenAI SDK (`gemini-2.5-flash` default). When offline or on mismatch with the strategy signal (`BUY`/`SELL` vs `HOLD`), `ConfidenceFilter` defaults to `NO TRADE` (`allow_ai_offline_fallback=False`).

---

## Strategy and Execution Pipeline

Each scan cycle of `AutonomousTraderService` evaluates a 46-stock liquid NSE universe (`MarketScanner.BROAD_NSE_UNIVERSE` across sub-`₹300`, `₹300–₹1,000`, and `> ₹1,000` heavyweights) using top-2 momentum candidates plus a 4-symbol rotating slice:

```mermaid
flowchart LR
    Mkt["1. Market Data<br/>5m Intraday (Market Open)<br/>1d Fallback / Mock"] --> Regime["2. Regime Detection<br/>BB Width, VWAP Dev,<br/>Vol Surge, ADX, RSI"]
    Regime --> Select["3. Strategy Selection<br/>Primary Regime Match<br/>or Ranked Fallback"]
    Select --> AI["4. AI Consensus Gate<br/>Gemini 2.5 Flash +<br/>ConfidenceFilter (>= 0.60)"]
    AI -->|Approved| Size["5. Position Sizer<br/>1.5% Equity Risk,<br/>Evolution Mult (0.50x-1.40x)"]
    Size --> Risk["6. RiskEngine Veto<br/>12 Deterministic Rules<br/>+ Groww Tick/Margin Check"]
    Risk -->|Approved| Exec["7. Mutex Execution<br/>PaperBroker (Default)<br/>or GrowwBroker"]
    Exec --> Mon["8. 1.5s Position Monitor<br/>SL -> Target -> 15:15 MIS<br/>-> 1.5R Fee-Safe Trail"]
```

### Strategy Routing & Implemented Parameters

| Strategy Class | Regime Activation Condition | Signal Entry Rules | Stop-Loss & Target Rules |
| :--- | :--- | :--- | :--- |
| **`VolatilityBreakoutStrategy`** | `bb_width <= 0.045` in selector (`prev_width <= 0.04` in strategy) | Previous bar tight Bollinger squeeze expanding (`curr_width > prev_width`), close outside BB (`20, 2.0`), `vol_surge >= 1.2x` | Stop `1.5 * ATR(14)`, Target `2.0 * ATR(14)` |
| **`VWAPReversionStrategy`** | `abs(close - vwap) / vwap >= 1.2%` & extreme RSI & `vol_surge >= 1.15x` | Deviation `>= 1.5%` from VWAP or outside BB, `RSI(14) <= 34` (Buy) / `>= 66` (Sell), `vol_surge >= 1.15x`, minimum `1.3:1` R:R | Stop `1.5 * ATR(14)`, Target `vwap` |
| **`MomentumBreakoutStrategy`** | `vol_surge >= 1.5x` 20-SMA volume | Break of prior 20-period Donchian high/low, `vol_surge >= 1.5x`, `RSI(14)` in `[55, 75]` (Buy) or `[25, 45]` (Sell) | Stop `1.5 * ATR(14)`, Target `1.8 * stop_distance` |
| **`MeanReversionStrategy`** | `ADX < 22` and `RSI <= 32` or `>= 68` | Intraday `low <= bb_lower` & `RSI <= 30` (Buy) or `high >= bb_upper` & `RSI >= 70` (Sell), minimum `1.0:1` R:R to VWAP | Stop `1.5 * ATR(14)`, Target `vwap` |
| **`TrendFollowingStrategy`** | Default directional regime fallback | `EMA(20) > EMA(50)` (`<` for short), `ADX(14) >= 20`, Supertrend `(10, 3.0)` aligned, close beyond EMA20 & Supertrend | Stop `max(supertrend, close - 2.0 * ATR)`, Target `2.0 * ATR` (Python) |

> **Parity Note:** `_rust_backend.py` still passes `strategy.atr_multiplier_target` (`3.5` default) in vectorized Rust extraction; see [Limitations and Known Issues](#limitations-and-known-issues).

If the primary regime-matched strategy returns `HOLD`, `AutonomousTraderService` tests the remaining strategies sorted by their evolutionary weight in `StrategyEvolutionEngine` (`0.20` to `2.50`, applying Bayesian sample-size shrinkage from `min_trades = 3` to full confidence at `10` trades).

### Position Exit Precedence (`ExitManager`)

Every 1.5 seconds while positions are open (`_fast_position_monitor_loop`) — and bar-by-bar in `BacktestEngine` — [`ExitManager`](indian_equity_agent/monitoring/exit_manager.py) enforces strict worst-case priority:
1. **Hard Stop-Loss First:** Evaluates gap opens and intrabar `bar_low` / `bar_high` against `stop_loss` *before* checking targets.
2. **Fee-Aware Profit Target:** When target is reached, verifies net P&L after exact roundtrip statutory charges meets `min_net_profit_buffer_inr` (`₹0.50` default); holds if charges would turn a target hit into a net loss.
3. **Mandatory Intraday Square-off:** Liquidates all `ProductType.MIS` positions at or after `15:15 IST`.
4. **Fee-Covered Trailing Stop Ratchet:** Once unrealized gain reaches `1.5R`, ratchets stop-loss to `entry ± max(breakeven_pts + max(0.05, 0.05 * initial_risk), 0.60 * gain)`.

---

## Risk Management and Indian Statutory Costs

### 12 Non-Bypassable Pre-Trade Rules (`RiskEngine`)

No strategy or AI output can override [`RiskEngine`](indian_equity_agent/risk/engine.py):

1. `KillSwitchRule` — Blocks all orders if the persistent `data/kill_switch_state.json` circuit breaker is engaged (reset requires explicit token `AUTHORIZE_RESET_CONFIRMED`).
2. `ResearchExecutionGuardRule` — Hard-blocks non-paper brokers while `RESEARCH_MODE=true` or `ALLOW_LIVE_EXECUTION=false`.
3. `MarketSessionRule` — Enforces NSE session windows (`09:15–15:05 IST` new entries; weekday and 2025–2026 holiday calendar check via `IndianMarketCalendar`).
4. `DataFreshnessRule` — Rejects orders backed by stale market ticks (`> 45s` during open hours).
5. `MaxDailyLossRule` — Halts trading and triggers kill switch if daily loss reaches `2.0%` (`MAX_DAILY_LOSS_PCT`).
6. `MaxDrawdownRule` — Halts trading and triggers kill switch if peak-to-trough drawdown reaches `6.0%` (`MAX_DRAWDOWN_PCT`).
7. `MaxOpenPositionsRule` — Caps concurrent open positions (`5` default, `MAX_OPEN_POSITIONS`).
8. `DuplicateOrderRule` — Prevents concurrent pending duplicate orders or averaging down on open symbols.
9. `MaxPositionSizeRule` — Caps single-symbol exposure at `10.0%` of portfolio equity (`MAX_POSITION_SIZE_PCT`).
10. `MaxPortfolioExposureRule` — Caps aggregate gross exposure at `80.0%` of equity, preserving a `20%` reserve (`MAX_PORTFOLIO_EXPOSURE_PCT`).
11. `CircuitLimitRule` — Rejects trades within `1.5%` of known exchange upper/lower circuit bands.
12. `CashSufficiencyRule` — Validates available cash/margin plus estimated statutory brokerage/taxes (`₹25` safety buffer in `PositionSizer`).

### Indian NSE / Groww Fee Schedule (`IndianCostCalculator`)

Both backtesting (`BacktestEngine`) and live paper telemetry deduct exact statutory levies defined in [`StatutoryCostConfig`](src/apexquant/core/config.py):

| Cost Component | Intraday (`MIS`) | Delivery (`CNC`) | Applicability |
| :--- | :--- | :--- | :--- |
| **Brokerage** | `min(₹20, 0.05%)` | `min(₹20, 0.10%)` | Both buy & sell legs |
| **STT** | `0.025%` | `0.100%` | MIS: sell only; CNC: buy & sell |
| **NSE Exchange Turnover** | `0.00297%` | `0.00297%` | Both buy & sell legs |
| **SEBI + IPFT Turnover** | `0.0001% + 0.0001%` | `0.0001% + 0.0001%` | Both buy & sell legs |
| **State Stamp Duty** | `0.003%` | `0.015%` | Buy leg only |
| **DP Charge (CDSL + Groww)** | `₹0.00` | `₹20.00` (`₹3.50` if sell `< ₹100`) | CNC sell leg only |
| **GST** | `18%` | `18%` | Applied to Brokerage + Exchange + SEBI + IPFT + DP |

> **Verified Fee Hurdle (`examples/03_nse_cost_impact_stress.py`):** On a `₹50,000` trade (`40` shares @ `₹1,250`) capturing a `+0.35%` gross move (`₹175.20` gross P&L): **MIS Intraday** pays `₹64.98` (`0.1300%` drag, `+₹110.22` net), whereas **CNC Delivery** pays `₹182.22` (`0.3644%` drag, **`-₹7.02` net loss**).

---

## Groww API and Security Architecture

### Groww Production Readiness Layer (`indian_equity_agent/execution/groww/`)

* **`resilience.py`**: Enforces a sliding-window `TokenBucketRateLimiter` capped at `<= 8.0 OPS` (below SEBI's `10 OPS` personal-script threshold) and persists an `OrderIdempotencyLedger` mapping `18`-character `order_reference_id`s (`aq...`) with a `60s` duplicate-intent suppression window.
* **`orders.py`**: `GrowwOrderValidator` validates `NSE`/`BSE` equity symbols, `DAY`/`IOC` validity, `MARKET`/`LIMIT`/`SL`/`SL_M` mapping, `₹0.05` tick snapping, lot sizes, and circuit boundaries, alongside `reconcile_orders_against_broker()`.
* **`market_data.py`**: `GrowwMarketDataAdapter` and `GrowwFeedSessionManager` wrap `growwapi` quotes, LTP/OHLC batches, historical candles, instrument lookup, and feed sessions.
* **`compliance.py`**: `inspect_jwt_claims()` decodes JWT `exp`/`iat` timestamps locally without exposing tokens, and `GrowwComplianceAuditor` checks session auth, `CASH`/`NSE` segment permissions, `GROWW_WHITELISTED_IP` / `GA005` status, rate ceilings, `KillSwitch`, and execution locks.

### Credential & API Controls (`src/apexquant/api/`)

* **Encrypted Local Vault (`credentials.py`):** UI-submitted Groww keys, secrets, TOTP secrets, daily access tokens, and Gemini API keys are stored encrypted via `cryptography.fernet` (`data/.groww_credentials.enc`, symmetric key in `~/.apexquant/.vault.key` or `APEXQUANT_VAULT_KEY`). `/api/settings` returns only masked previews (`****1234`).
* **Log Scrubbing (`logging.py`):** `SecretRedactingFilter` strips bearer tokens, API keys, and passwords from persisted logs.
* **Rate Limiting & Bearer Auth (`security.py`):** `RateLimitMiddleware` enforces sliding-window per-IP throttling (`RATE_LIMIT_PER_MIN=120` default). See [Limitations and Known Issues](#limitations-and-known-issues) regarding current POST endpoint auth posture.

---

## Terminal Interface and Empirical Visuals

### Trading Desk (`frontend/trading_dashboard.html`)

Served directly from FastAPI (`/` and `/terminal`) as a standalone dark terminal (`#000000` background, `#0d0d0d` surfaces, `Inter` + `JetBrains Mono` typography, mobile breakpoints at `<= 640px` and `<= 400px`) with zero external JS CDN dependencies (`lucide.min.js` bundled locally):

* **Status & Command Deck:** Live IST market session clock, Groww connection status pill, emergency kill-switch trigger/reset modal, Start/Stop autonomous controls, scan interval (`10s–60s`), max loss, target profit, and session duration limits.
* **Interactive SVG Charts (Lazy Loaded via `IntersectionObserver`):**
  * **NSE Observed Market History:** Interactive crosshair OHLC + Volume + EMA 20/50 SVG chart (`^NSEI`, `^NSEBANK`, `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS` across `1M`/`3M`/`6M`/`1Y`).
  * **Autonomous Regime & Strategy Matrix:** Live Nifty regime classification, 20-day annualized volatility, `StrategyEvolutionEngine` weights bar chart (`0.20x–2.50x`), and per-symbol `BUY`/`SELL`/`HOLD` signals.
  * **Observed Balance Telemetry & Market Breadth:** Real equity/P&L time-series via `/api/balance/telemetry` and watchlist advance/decline return bars across all 46 monitored symbols via `/api/market/breadth`.
* **Groww Integration Panel & 5-Tab Blotter:** Shows verified cash/margin/collateral/Demat holdings, server egress IP (for Groww IP whitelisting), and tabs for **Open Positions** (1-click exit), **Holdings**, **Order History**, **Risk Limits**, and **Performance Analytics**, plus a live event log stream.

<div align="center">
  <img src="docs/screenshots/trading_desk.png" alt="ApexQuant Trading Desk Dark Terminal" width="90%">
  <p><em>Trading Desk dark terminal view (v3.1 snapshot in <code>docs/screenshots/trading_desk.png</code>; v3.4 builds preserve the layout while simplifying header navigation and KPI cards).</em></p>
</div>

### Empirical Research Figures (`docs/figures/`)

Generated by the flagship 2020–2026 study ([`RESEARCH_STUDY.md`](RESEARCH_STUDY.md)):

| Regime Timeline & Causal HMM Probability | Feature Shift (`PSI` Early vs. Late) | Out-of-Sample Model ROC-AUC by Regime |
| :---: | :---: | :---: |
| ![Regime Timeline](docs/figures/regime_timeline.svg) | ![Feature Stability PSI](docs/figures/feature_stability_psi.svg) | ![Model Comparison](docs/figures/model_comparison_regimes.svg) |

---

## Empirical Research and Benchmark Results

ApexQuant treats quantitative claims disproof-first: **negative out-of-sample findings are published transparently** and synthetic checks are strictly separated from observed market data (`EpistemicStatus`).

### 1. Regime Separability & Feature Non-Stationarity (`OBSERVED_MARKET_DATA`, 2020–2026)

From [`RESEARCH_STUDY.md`](RESEARCH_STUDY.md) and [`reports/regime_feature_stability_results.json`](reports/regime_feature_stability_results.json) (`^NSEI` + `HDFCBANK.NS`, `ICICIBANK.NS`, `INFY.NS`, `RELIANCE.NS`, `TCS.NS`, **8,435 aligned panel rows**, `seed=42`, `purge_gap=5`):

* **Causal Forward HMM Volatility Separation (Q1):** Fitting a 2-state Gaussian HMM strictly on the first half of `^NSEI` (`854` bars) and evaluating out-of-sample forward filtering on the second half (`855` bars) yields statistically distinct forward 5-day annualized volatility: **21.80%** in High-Vol (`n=20`) vs **10.95%** in Low-Vol (`n=830`) — Welch $t = 4.2002$, $p = 0.000471$, **Hedges' $g = 1.6303$** (Mann-Whitney $p < 10^{-6}$).
* **Feature Distribution Shift (Q2):** **11 of 12** un-normalized technical/volatility features shifted significantly between 2020–2023 and 2023–2026 under BH FDR ($\alpha = 0.05$), led by `rolling_vol_60` ($\text{PSI} = 1.1127$) and `amihud_illiq_20` ($\text{PSI} = 1.0792$). Only `volume_z_20` remained stable ($\text{PSI} = 0.0038$, $p_{\text{BH}} = 0.134$).
* **Out-of-Sample Directional Classifiers vs. Baseline (`n_oos = 2,930`, Q3/Q5):**

| Model (Platt Calibrated on Disjoint Holdout) | OOS ROC-AUC | OOS Log Loss | OOS Brier | OOS ECE | Low-Vol AUC (`n=2,855`) | High-Vol AUC (`n=75`) | Beats `MajorityClass`? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`MajorityClassBaseline`** | **0.5000** | **0.6999** | **0.2534** | **0.0593** | **0.5000** | 0.5000 | Baseline Floor |
| `LogisticL2` | 0.4976 | 0.7047 | 0.2557 | 0.0756 | 0.4970 | 0.5270 | **No** |
| `RandomForest` (Stumps) | 0.4774 | 0.7040 | 0.2554 | 0.0696 | 0.4805 | **0.5363** | **No** |
| `GradientBoost` (Stumps) | 0.4798 | 0.7043 | 0.2555 | 0.0737 | 0.4829 | 0.5336 | **No** |

* **Rule-Based Strategy Backtest (`RELIANCE.NS`, `2020–2026`, `next_open`):** `TrendFollowingStrategy` (`1.0x` NSE statutory fees + `5 bps` slippage) returned **`-2.78%`** (`-₹13,887.83`, `23` trades, `6.26%` max drawdown, Sharpe `-4.38`, `₹3,609.08` charges) against **`+181.73%`** buy-and-hold over the same window.
* **6-Hypothesis Empirical Audit ([`FALSIFY_REPORT.md`](FALSIFY_REPORT.md), `2021-12-13..2026-12-10`):** Evaluating 20d momentum, RSI(14) mean reversion, low-volatility anomaly, Amihud illiquidity, Nifty relative strength, and volume-surge breakout across 5 large caps produced **5 FALSIFIED**, **1 INCONCLUSIVE** (`volume_surge_breakout`: `+0.0583%` net mean/trade at 1x fees, failing OOS ML log loss and flipping to `-1.58%` cumulative net return), and **0 SURVIVED PROVISIONAL** (`0/6` significant after BH FDR).

> **Research Takeaway:** Volatility regimes carry strong statistical persistence suitable for **risk scaling and volatility budgeting**, whereas un-adapted daily 5-bar directional ML models and naive indicator triggers do not show repeatable net-of-cost edge against passive benchmarks in this universe.

### 2. Measured Computational & Rust (`apexquant_rs`) Benchmarks

Executed directly on `Windows 11` (`Python 3.12.10`, `AMD64 Family 23 Model 104 Stepping 1`, `12` logical CPUs, `apexquant_rs v0.1.0`):

| Workload (`benchmarks/benchmark_suite.py` & `benchmark_rust_vs_python.py`) | Baseline / Python | Accelerated / Rust | Measured Speedup | Numerical Parity |
| :--- | ---: | ---: | ---: | :--- |
| **`VectorizedPortfolioEngine` 6-grid sweep (`600` bars)** | `0.2004s` (event loop) | `0.0006s` (matrix) | **`334.00x`** | Causally lagged returns |
| **`BacktestEngine` 6x sensitivity (`1k` bars, `RELIANCE`)** | `2.3827s` (`2.56 MB`) | `0.0853s` (`1.62 MB`) | **`27.93x`** | Delta `₹4,728.90` (target config drift) |
| **`VectorizedPortfolioEngine` EMA grid (`32x50x5000` = 8M bars)** | `0.6568s` (`19.37 MB`) | `0.0431s` (`3.83 MB`) | **`15.25x`** | `0.00%` return diff |
| **`extract_features` (`22` cols x `100k` bars)** | `0.5478s` (`40.31 MB`) | `0.0651s` (`54.97 MB`) | **`8.42x`** | Exact Supertrend match (`0.0`) |
| **`DuckDB` SQL vs `SQLite` in-memory (`50k` rows)** | `1.0206s` (`16.09 MB`) | `0.0947s` (`0.16 MB`) | **`10.78x`** | Identical aggregations |
| **`audit_ohlcv_dataframe` (`100k` rows)** | `0.067s–0.07s` range | Faster C/Rust scan | `> 2.0x` | Exact clean row-count match |
| **`FeatureRegistry.compute_market_features` (`16` cols x `100k`)** | `—` | `—` | `~1.9x–2.0x` | `0.0000000000` realized vol diff |

*For historical baseline runs see [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md). The `BacktestEngine` delta reflects the post-`v3.4` Python target adjustment in `TrendFollowingStrategy` not yet mirrored in `_rust_backend.py`.*

### 3. Current QA & Test Verification Status

| Check | Command | Current Observed Result |
| :--- | :--- | :--- |
| **Pytest Unit & Integration Suite** | `pytest tests indian_equity_agent/tests -k "not start_stop and not fast_position and not market_timing_gate and not web_api_endpoints" -q` | **94 passed, 0 failed** (`4` Windows `asyncio` `socketpair()` loopback tests deselected out of `98` total collected) |
| **Security Scan** | `bandit -c pyproject.toml -ll -r src indian_equity_agent` | **0 Medium/High issues** (`16,306` LOC scanned) |
| **Linting & Type Checking** | `ruff check src indian_equity_agent tests benchmarks scripts examples` / `mypy --check-untyped-defs src indian_equity_agent` | `4` minor Ruff findings (`app.py`, `security.py`) & `2` Mypy sort-key type errors (`app.py:1332`) in existing code |

---

## Installation and Quick Start

### Prerequisites
* **Python 3.11 or 3.12** (`pyproject.toml` targets Python 3.12)
* Optional: **Rust toolchain + `maturin>=1.7`** if building `apexquant_rs` locally (falls back automatically to NumPy/Python when omitted)
* Optional: **Docker & Docker Compose** for containerized deployment

### 1. Local Setup

```bash
git clone https://github.com/aryangurjar110/indian-equity-trading-bot.git
cd indian-equity-trading-bot

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
# Optional research (DuckDB, SciPy, Statsmodels, MLflow, Polars) & dev QA tools:
pip install -e ".[research,dev]"
```

Configure local environment variables safely:

```bash
# Linux / macOS:
cp indian_equity_agent/.env.example .env
# Windows PowerShell:
# Copy-Item indian_equity_agent\.env.example .env
```

### 2. Optional: Build Native Rust Extension (`apexquant_rs`)

```bash
pip install "maturin>=1.7,<2.0"
maturin build --release --locked --interpreter python3 --manifest-path rust/apexquant_rs/Cargo.toml -o rust/wheels
pip install --force-reinstall --no-deps rust/wheels/apexquant_rs-*.whl
```

### 3. Launch Web Terminal

```bash
# Ensure both src/ and repo root are on PYTHONPATH
# Linux / macOS:
PYTHONPATH=src:. uvicorn indian_equity_agent.web.app:app --host 127.0.0.1 --port 8000
# Windows PowerShell:
# $env:PYTHONPATH="src;."; uvicorn indian_equity_agent.web.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser (or launch via CLI: `python -m indian_equity_agent.cli.main web`).

### 4. Run CLI, Reproducible Studies & Offline Examples

```bash
# Check environment, NSE market hours & risk posture
PYTHONPATH=src:. python -m indian_equity_agent.cli.main status

# Walk-forward backtest on historical NSE daily bars
PYTHONPATH=src:. python -m indian_equity_agent.cli.main backtest --symbols RELIANCE.NS,TCS.NS --strategy trend_following --days 180

# Offline pipeline verification (causality checks, OHLCV audit, walk-forward baseline comparison)
PYTHONPATH=src:. python examples/02_causal_features_and_walkforward.py

# Indian MIS vs CNC statutory fee breakdown
PYTHONPATH=src:. python examples/03_nse_cost_impact_stress.py

# Benchmarks & reproducible synthetic study
PYTHONPATH=src:. python benchmarks/benchmark_suite.py
PYTHONPATH=src:. python scripts/run_reproducible_study.py
```

### 5. Docker & Render Deployment

[`Dockerfile`](Dockerfile) executes a two-stage build compiling `apexquant_rs` via `maturin` in Stage 1 and copying the slim Python 3.12 runtime wheel into Stage 2 with `HEALTHCHECK` on `/api/status`.

```bash
docker compose up --build
```

Render configuration in [`render.yaml`](render.yaml) enforces `RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, and `BROKER_TYPE=paper` on deployment (`plan: free`, which spins down when idle and takes ~30–60s on cold wake-up).

---

## Configuration and Environment Variables

All settings are typed and validated in [`src/apexquant/core/config.py`](src/apexquant/core/config.py):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `RESEARCH_MODE` | `true` | Locks system in research/paper posture (`ResearchExecutionGuardRule`). |
| `ALLOW_LIVE_EXECUTION` | `false` | Secondary explicit gate required before non-paper broker routing. |
| `APEXQUANT_HARD_RESEARCH_LOCK` | unset | Set to `true`/`1` to return HTTP `403` on `/api/trading/mode` live toggles. |
| `BROKER_TYPE` | `paper` | Execution adapter (`paper`, `groww`, or `kite`). |
| `INITIAL_CAPITAL` | `500000.0` | Starting simulated INR equity for `PaperBroker`. |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | unset | Enables `GeminiMarketAnalyst`; defaults safely to `HOLD` when absent. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID used for structured JSON consensus. |
| `GROWW_API_KEY`, `GROWW_API_SECRET`, `GROWW_ACCESS_TOKEN` | unset | Official Groww credentials (also configurable via encrypted UI vault). |
| `GROWW_WHITELISTED_IP` / `STATIC_IP` | unset | Static IPv4 registered on Groww portal to satisfy exchange IP rules (`GA005`). |
| `APEXQUANT_VAULT_KEY` / `APEXQUANT_VAULT_KEY_PATH` | `~/.apexquant/.vault.key` | Custom Fernet key or key file path for `EncryptedCredentialVault`. |
| `APEXQUANT_API_TOKEN` | unset | Optional Bearer token matched in constant time by `verify_api_access`. |
| `RATE_LIMIT_PER_MIN` | `120` | Sliding-window HTTP requests/min limit per client IP. |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:8000,...` | Allowed browser origins for FastAPI CORS middleware. |
| `POSTGRES_DSN` | unset | Optional PostgreSQL DSN for `MetadataStore` (transparent SQLite fallback). |
| `MAX_POSITION_SIZE_PCT` / `MAX_RISK_PER_TRADE_PCT` | `0.10` / `0.015` | `10%` single-stock capital cap and `1.5%` per-trade risk budget. |
| `MAX_PORTFOLIO_EXPOSURE_PCT` / `MAX_OPEN_POSITIONS` | `0.80` / `5` | `80%` gross exposure ceiling and max concurrent open slots. |
| `MAX_DAILY_LOSS_PCT` / `MAX_DRAWDOWN_PCT` | `0.02` / `0.06` | `2%` daily loss and `6%` peak drawdown circuit breakers. |

---

## API Reference

All endpoints are served by [`indian_equity_agent/web/app.py`](indian_equity_agent/web/app.py):

| Group | Method & Path | Description |
| :--- | :--- | :--- |
| **System & UI** | `GET /`, `GET /terminal` | Serves the single-page `frontend/trading_dashboard.html` terminal. |
| | `GET /api/status` | Full real-time system status, market timing, Groww state, risk limits, positions, statutory charges, and `server_ip`. |
| | `GET /api/wallet`, `GET /api/portfolio/holdings` | Active broker wallet margins and CNC/Demat holdings (`data_broker`). |
| | `GET /api/orders`, `GET /api/analytics` | Merged order audit log, closed-trade P&L curve, and persisted balance snapshots. |
| **Autonomous Runner** | `POST /api/trader/start`, `POST /api/trader/stop` | Starts or stops the background scan + 1.5s position monitor loop. |
| | `GET /api/trader/status` | Uptime, remaining runtime, scan cycle counters, accumulated charges, and strategy weights. |
| | `POST /api/positions/close`, `POST /api/positions/close-all` | Squares off an individual symbol or all open positions immediately. |
| | `GET /api/logs/stream`, `POST /api/logs/clear` | Live ring-buffer terminal logs (`SCAN`, `AI`, `RISK`, `EXIT`, `GROWW`). |
| **Broker & Mode** | `GET /api/broker/groww/status` | Real Groww verification status, UCC, cash, Demat value, egress IP (zero fake values). |
| | `POST /api/broker/groww/connect`, `/sync`, `/disconnect` | Verifies Groww credentials into Fernet vault, refreshes data, or purges tokens & reverts to Paper. |
| | `POST /api/trading/mode` | Switches between `paper` and `live` (`confirm_live_execution=true` + verified Groww + unlocked flags required). |
| **Market & Strategy** | `GET /api/market/quotes`, `GET /api/market/history` | Real NSE quotes and OHLCV + EMA20/EMA50 + realized vol + regime assignment. |
| | `GET /api/market/breadth` | Daily return advance/decline breadth across the 46-stock NSE universe. |
| | `GET /api/balance/telemetry` | Equity, cash, holdings, and net P&L series recorded from persisted balance snapshots. |
| | `GET /api/strategy/autonomous` | Non-manual regime detection, per-symbol signals, and `StrategyEvolutionEngine` weights. |
| **Risk, Settings & Safety** | `GET /api/settings`, `POST /api/settings/save` | Returns masked credential status or updates encrypted vault keys and runner limits. |
| | `GET /api/risk/config`, `POST /api/risk/config` | Reads or updates bounded risk engine percentages, max slots, watchlist, and scan interval. |
| | `POST /api/kill-switch` | Triggers emergency halt or resets with explicit confirmation token (`AUTHORIZE_RESET_CONFIRMED`). |

---

## Repository Structure

```text
indian-equity-trading-bot/
├── frontend/
│   └── trading_dashboard.html        # Pure-black responsive terminal UI + native SVG charts
├── indian_equity_agent/
│   ├── ai_engine/                    # GeminiMarketAnalyst + Pydantic schema + safe HOLD fallback
│   ├── backtest/                     # Chronological BacktestEngine + Rust/Python metrics
│   ├── cli/                          # Typer + Rich terminal commands & status view
│   ├── confidence_filter/            # Rule + AI consensus gatekeeper
│   ├── core/                         # Domain models, exceptions, NSE symbol normalization
│   ├── data_platform/                # FundamentalSnapshot & ingestion wrappers
│   ├── execution/                    # PaperBroker, GrowwBroker, KiteConnectBroker, CostCalculator
│   │   └── groww/                    # Rate limiter, idempotency ledger, validator, compliance
│   ├── indicators/                   # 22 causal price/action indicators + Supertrend + VWAP
│   ├── market_data/                  # NSE calendar, YFinanceSource, MarketScanner (46 tickers), News
│   ├── models/                       # MajorityClassBaseline, Linear/Logistic/RF/GBM, Platt calibration
│   ├── monitoring/                   # ExitManager (SL/Target/15:15/1.5R trail), audit logger
│   ├── regimes/                      # Chronological quantile, Forward HMM, GMM, causal K-Means
│   ├── research/                     # Hypothesis tests, HAC/HC3 OLS, ADF, cointegration, BH FDR
│   ├── risk/                         # 12-rule RiskEngine, PositionSizer, persistent KillSwitch
│   ├── strategies/                   # 5 technical strategies + StrategyEvolutionEngine
│   ├── tests/                        # Core domain, strategy, broker, risk, and service test suites
│   └── web/                          # FastAPI app.py + AutonomousTraderService
├── rust/apexquant_rs/                # PyO3 Rust acceleration crate (backtest, features, portfolio)
├── src/apexquant/
│   ├── _rust_backend.py              # Typed bridge to apexquant_rs with Python fallback
│   ├── api/                          # Fernet EncryptedCredentialVault, Bearer auth, RateLimitMiddleware
│   ├── backtesting/                  # EventClock, MultiAssetEventBacktester, VectorizedPortfolioEngine
│   ├── core/                         # Centralized Pydantic config, interfaces, schemas, redaction logging
│   ├── data/                         # OHLCV quality auditor, DuckDB/Parquet & Postgres/SQLite stores
│   ├── features/                     # Declarative FeatureRegistry + O(N log E) PIT event alignment
│   ├── market/                       # Split/bonus/dividend corporate actions & PointInTimeUniverse
│   ├── models/                       # Sklearn HistGBM adapter & SHA-256 JSON artifact persistence
│   ├── observability/                # System health diagnostics
│   └── research/                     # Purged walk-forward splitters & prefix-causality verifiers
├── benchmarks/                       # Reproducible compute & Rust-vs-Python benchmark scripts
├── configs/                          # JSON study configurations
├── datasets/                         # Seeded synthetic NSE OHLCV CSV + manifest (for offline CI)
├── docs/                             # Figures, Groww readiness & benchmark reports, CI template
├── examples/                         # Standalone educational & verification scripts
├── reports/                          # Committed empirical JSON study artifacts
├── scripts/                          # Reproducible empirical study runners
├── tests/                            # Phase 1 & Phase 2 modular apexquant integration tests
├── Dockerfile                        # Two-stage Rust builder + Python 3.12 runtime image
├── docker-compose.yml                # Postgres 16 + ApexQuant web stack
├── pyproject.toml                    # Dependencies, Ruff, Mypy, Pytest, Bandit configuration
└── render.yaml                       # Render Docker deployment spec (safe non-execution defaults)
```

---

## Limitations and Known Issues

1. **No Verified Live Alpha:** As documented in [`RESEARCH_STUDY.md`](RESEARCH_STUDY.md) and [`FALSIFY_REPORT.md`](FALSIFY_REPORT.md), daily directional models underperform `MajorityClassBaseline` out of sample due to regime non-stationarity (`11/12` features shifted under BH FDR), and tested rule-based strategies fail to beat passive buy-and-hold net of NSE statutory costs.
2. **Rust vs. Python Target Config Parity Drift:** `TrendFollowingStrategy.generate_signal()` currently uses a `2.0 * ATR` target in Python while `extract_builtin_strategy_signals()` in [`src/apexquant/_rust_backend.py`](src/apexquant/_rust_backend.py) reads `self.atr_multiplier_target` (`3.5`), producing a `₹4,728.90` final capital difference on the 6x backtest benchmark until aligned.
3. **Open Write Endpoints on Public Deployments:** To allow frictionless dashboard testing in research mode, route-level `Depends(_verify_api_access)` was removed from `POST` routes in `app.py` and `check_write_origin_authorized()` in `src/apexquant/api/security.py` currently permits all write origins. **Do not expose an unlocked instance to untrusted public traffic with live broker funds connected** without restoring route authentication or putting an authenticated reverse proxy in front.
4. **Market Data & Microstructure Constraints:** Free `yfinance` feeds lack L1 order-book bid/ask depth, tick-by-tick microstructure, historical NSE circuit limit bands, and deep intraday history; multi-year scans over `BROAD_NSE_UNIVERSE` retain surviving-constituent selection bias unless historical constituents are populated in `PointInTimeUniverse`.
5. **Stale Helper Scripts from v3.4 Cleanup:** [`examples/01_quickstart_falsify.py`](examples/01_quickstart_falsify.py), [`scripts/run_falsify_study.py`](scripts/run_falsify_study.py), [`scripts/run_aee_acceptance_demo.py`](scripts/run_aee_acceptance_demo.py), and [`benchmarks/benchmark_agent_suite.py`](benchmarks/benchmark_agent_suite.py) still import modules (`apexquant.falsify`, `apexquant.agent`, `apexquant.aee`) removed during the `v3.4.0` simplification.
6. **Tooling & Environment Notes:** Existing code currently emits `4` minor Ruff lint warnings and `2` Mypy sort-type errors (`indian_equity_agent/web/app.py:1332`). On Windows native shells, `4` legacy async lifecycle tests in `test_trader_service.py` hang on `ProactorEventLoop._make_self_pipe()` socketpair creation and require deselecting locally (see [`CONTRIBUTING.md`](CONTRIBUTING.md)). On Render's free tier, cold starts take ~30–60s after inactivity.

For upcoming engineering priorities (Bhavcopy adapters, historical constituent tables, Rust/Python parity cleanup, CI workflow activation), see [`ROADMAP.md`](ROADMAP.md).

---

## Contributing, License, and Disclaimer

### Contributing

Contributions focused on empirical rigor, leakage detection, Indian market data adapters, test coverage, and risk safeguards are welcome. Please review [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before opening a pull request.

### License

Released under the **MIT License** — see [`LICENSE`](LICENSE) for full text (`Copyright (c) 2026 Aryan Gurjar`).

### Acknowledgements

Built using [FastAPI](https://fastapi.tiangolo.com/), [Pydantic](https://docs.pydantic.dev/), [PyO3](https://pyo3.rs/) & [maturin](https://www.maturin.rs/), the official [Groww Trade API SDK (`growwapi`)](https://pypi.org/project/growwapi/), [yfinance](https://pypi.org/project/yfinance/), [Google GenAI SDK](https://pypi.org/project/google-genai/), and [Typer](https://typer.tiangolo.com/) / [Rich](https://rich.readthedocs.io/).

### Disclaimer

> **Experimental Research & Simulation Software — Not Financial Advice.**  
> Trading equities carries substantial risk of capital loss. ApexQuant is an experimental quantitative engineering and simulation project. Backtest metrics, paper trading P&L, and AI outputs never represent guaranteed returns or future live execution performance. No strategy in this repository is claimed to generate consistent profits. Users assume sole responsibility for API credentials, exchange/SEBI regulatory compliance (including static IP whitelisting and daily 2FA requirements), and any real-money orders if live execution is explicitly enabled.
