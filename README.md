# ApexQuant Trading Desk

Professional-grade institutional trading terminal for Indian Equities (NSE/BSE), optimized for autonomous execution with official Groww API integration.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Core Features](#core-features)
3. [System Components](#system-components)
4. [Data Integrity & Epistemic Boundaries](#data-integrity--epistemic-boundaries)
5. [Groww API Integration](#groww-api-integration)
6. [Security & Credential Management](#security--credential-management)
7. [Risk Management](#risk-management)
8. [Autonomous Trading Engine](#autonomous-trading-engine)
9. [Dashboard UI/UX](#dashboard-uiux)
10. [API Endpoints](#api-endpoints)
11. [Deployment](#deployment)
12. [Configuration](#configuration)
13. [Development & Testing](#development--testing)
14. [Project Structure](#project-structure)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    ApexQuant Trading Desk                       │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │   Frontend   │  │   Backend    │  │   Execution Layer    │  │
│  │  (Pure-Black │◄─┤  (FastAPI)   │◄─┤  Paper / Groww Live  │  │
│  │   Dashboard) │  │   /api/*     │  │   Broker Adapters    │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
│         ▲                ▲                    ▲                │
│         │                │                    │                │
│         ▼                ▼                    ▼                │
│  ┌──────────────────────────────────────────────────────┐    │
│  │              Core Services Layer                      │    │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐   │    │
│  │  │  Risk    │ │ Strategy │ │  Market  │ │  AI    │   │    │
│  │  │  Engine  │ │  Engine  │ │  Data    │ │Consensus│   │    │
│  │  └──────────┘ └──────────┘ └──────────┘ └────────┘   │    │
│  └──────────────────────────────────────────────────────┘    │
│                              │                                │
│                              ▼                                │
│  ┌──────────────────────────────────────────────────────┐    │
│  │            Encrypted Credential Vault (Fernet)        │    │
│  └──────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

**Key Architectural Principles:**

- **Separation of Concerns:** Frontend, API, Execution, and Core Services are independent modules
- **Fail-Safe Defaults:** Paper trading is the only active mode unless explicitly overridden
- **Data Provenance:** Every number displayed has a traceable source (Groww API, Paper Sim, yfinance)
- **No Phantom State:** Zero fake balances, positions, or P&L anywhere in the system

---

## Core Features

### 1. Professional Pure-Black Dashboard
- **Theme:** True black (#000000) with high-contrast semantic colors
- **Typography:** Inter (UI) + JetBrains Mono (tabular data)
- **Responsive:** Mobile-first (320px) to desktop (1400px+)
- **Density:** High information density without visual clutter

### 2. Strict Epistemic Boundaries
Every panel, card, and chart explicitly labels its data source:
- **LIVE GROWW** — Verified brokerage data via official API
- **PAPER SIMULATION** — Local execution engine with realistic slippage & costs
- **NSE OBSERVED** — yfinance market data (delayed, non-executable)

### 3. Autonomous Execution Engine
- Continuous background scanning (configurable 10-60s intervals)
- Multi-strategy regime detection (Trend, Momentum, Mean Reversion, VWAP)
- Evolutionary weight adaptation based on closed-trade performance
- AI consensus layer (Gemini 2.5 Flash) for regime confirmation

### 4. Deterministic Risk Guardrails
| Limit | Default | Action |
|-------|---------|--------|
| Max Position Size | 10% equity | Order rejection |
| Max Risk/Trade | 1% equity | Position sizing cap |
| Max Portfolio Exposure | 80% | New order block |
| Max Daily Loss | 2% | Hard halt (kill switch) |
| Max Drawdown | 6% | Hard halt (kill switch) |
| Max Open Positions | 5 | Order rejection |
| Consecutive API Failures | 3 | Kill switch trigger |

### 5. Official Groww API Integration
- OAuth2 session token exchange (API Key + Secret + TOTP)
- Daily access token support (manual or auto-generated)
- Real-time wallet margins, holdings, positions, orders
- IP whitelist detection & public IP verification
- Compliance readiness audit endpoint

---

## System Components

### Frontend (`frontend/trading_dashboard.html`)
Single-page application with zero external CDN dependencies:
- **Charts:** Native SVG rendering (price, volume, EMAs, strategy weights, balance curve, breadth)
- **Real-time:** 4s status polling, 3s log streaming
- **Interactive:** Hover/touch tooltips, symbol/period selectors, tabbed blotter
- **Modals:** Kill switch, trading mode, live confirmation, disconnect

### Backend API (`indian_equity_agent/web/app.py`)
FastAPI application with structured endpoints:

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/api/status` | GET | Optional | Complete system state |
| `/api/wallet` | GET | Optional | Groww wallet margins |
| `/api/trader/start` | POST | Required | Start autonomous loop |
| `/api/trader/stop` | POST | Required | Stop autonomous loop |
| `/api/trader/status` | GET | Optional | Runner status |
| `/api/positions/close` | POST | Required | Exit single position |
| `/api/positions/close-all` | POST | Required | Emergency close all |
| `/api/logs/stream` | GET | Optional | Live event log |
| `/api/settings` | GET | Optional | Redacted config status |
| `/api/settings/save` | POST | Required | Update vault + settings |
| `/api/broker/groww/connect` | POST | Required | Verify & connect Groww |
| `/api/broker/groww/sync` | POST | Required | Force Groww refresh |
| `/api/broker/groww/disconnect` | POST | Required | Purge + revert to Paper |
| `/api/trading/mode` | POST | Required | Paper ↔ Live toggle |
| `/api/risk/config` | GET | Optional | Risk limits |
| `/api/risk/config` | POST | Required | Update risk limits |
| `/api/analytics` | GET | Optional | Performance metrics |
| `/api/market/history` | GET | Optional | OHLCV + EMAs + regime |
| `/api/strategy/autonomous` | GET | Optional | Regime matrix + weights |
| `/api/kill-switch` | POST | Required | Trigger/reset kill switch |
| `/static/lucide.min.js` | GET | None | Local icon bundle |

### Execution Layer

#### Paper Broker (`indian_equity_agent/execution/paper_broker.py`)
- Realistic slippage (0.05% default)
- Full Indian statutory cost modeling (STT, stamp duty, exchange, SEBI, GST, DP charges)
- MIS/CNC product support with correct leverage
- Session-aware daily P&L reset (IST midnight)
- Position lifecycle: open → update MTM → close with round-trip costs

#### Groww Broker (`indian_equity_agent/execution/groww_broker.py`)
- Official `growwapi` SDK integration
- Token management: JWT access token + auto-refresh via TOTP
- Rate limiting (token bucket, 8 ops/sec default)
- Idempotency ledger (prevents duplicate orders)
- Circuit breaker (kill switch on 3 consecutive auth failures)
- Portfolio cache persistence (survives restarts)
- **Zero fake state:** Returns empty/zero when unauthenticated

### Core Services

#### Risk Engine (`indian_equity_agent/risk/engine.py`)
- Pre-trade validation on every order
- Portfolio-level exposure tracking
- Daily loss/drawdown monitoring with session reset
- Kill switch integration (persistent + non-persistent modes)

#### Strategy Engine (`indian_equity_agent/strategies/`)
- **Trend Following:** EMA crossover + ADX filter
- **Momentum Breakout:** Donchian channel + volume confirmation
- **Mean Reversion:** Bollinger Band + RSI extremes
- **VWAP Reversion:** Intraday VWAP distance + volume profile
- **Autonomous Selector:** Regime classifier → strategy mapper → evolution weights

#### Market Data (`indian_equity_agent/market_data/`)
- **YFinanceSource:** NSE/BSE OHLCV, quotes, indices
- **IndianMarketCalendar:** IST session times, holidays, square-off
- **MockLiveSource:** Paper trading feed with configurable latency

#### AI Consensus (`indian_equity_agent/ai_engine/gemini_analyst.py`)
- Gemini 2.5 Flash structured output
- Schema-validated trade decisions (action, confidence, reasoning)
- Fallback to rule-based engine when offline

---

## Data Integrity & Epistemic Boundaries

### The Simulation Boundary Problem
Most trading platforms mix real and simulated data without clear demarcation, leading to:
- False confidence from paper profits
- Invisible risk from untracked fees
- Deployment errors from assuming paper behavior matches live

### ApexQuant Solution: Explicit Boundary Markers

**1. Visual Boundary Banner (Always Visible)**
```
═══════════════════════════════════════════════════════════════
SIMULATION BOUNDARY: All balances, P&L, positions, and charts 
below reflect Paper Trading Simulation data. 
Real Groww funds sync only after verified API connection.
──────────────────────────────────────────────────────────────
                          NON-EXECUTION MODE
═══════════════════════════════════════════════════════════════
```

**2. Per-Card Source Labels**
| Card | Paper Mode | Live Mode |
|------|------------|-----------|
| Real Groww Balance | `NOT LINKED` — "Connect Groww API" | `VERIFIED` — Actual wallet cash + Demat |
| Active Desk Equity | Paper cash + MTM | Groww total equity |
| Day P&L | Simulated gross/net + charges | Real realized + unrealized |
| Positions Table | Paper positions | Groww live positions |
| Holdings Table | Paper CNC holdings | Groww Demat holdings |

**3. Backend Enforcement**
```python
# GrowwBroker.get_portfolio_state() — NEVER fakes data
if not authenticated:
    return PortfolioState(
        cash=0.0, total_equity=0.0, peak_equity=0.0,
        daily_starting_equity=0.0, daily_realized_pnl=0.0,
        positions={}  # Empty, not fake ₹5L
    )

# PaperBroker — explicitly labeled simulation
initial_capital = settings.broker.paper_initial_capital  # Default ₹5L, configurable
```

**4. API Response Structure**
```json
{
  "trading_mode": "PAPER",           // or "LIVE_GROWW"
  "groww_connected": false,          // Explicit boolean
  "portfolio": {
    "cash": 500000.0,                // Source depends on mode
    "total_portfolio_value": 500000.0,
    "daily_realized_pnl": 0.0,
    "daily_net_pnl": 0.0
  },
  "positions": [],                   // Empty when no real positions
  "groww": {                         // Only populated when connected
    "available_cash": 123456.78,
    "used_margin": 0.0,
    "holdings_value": 234567.89,
    "total_account_value": 358024.67
  }
}
```

---

## Groww API Integration

### Connection Methods

#### Method 1: API Key + Secret + TOTP (Recommended)
```bash
# In dashboard form:
Groww API Key:       [your_api_key]
Groww API Secret:    [your_api_secret]
TOTP Code/Secret:    [6-digit code OR base32 secret]
```

System auto-exchanges for daily session token.

#### Method 2: Daily Access Token (Direct)
```bash
# In dashboard form:
Daily Access Token:  [JWT from Groww Web → Settings → Trading APIs]
```

### Connection Flow
```
User submits credentials
        │
        ▼
POST /api/broker/groww/connect
        │
        ├──► GrowwBroker.connect()
        │       │
        │       ├──► GrowwAPI(access_token) or GrowwAPI(api_key, api_secret)
        │       │
        │       ├──► get_user_profile() → UCC verification
        │       │
        │       ├──► get_available_margin_details() → wallet sync
        │       │
        │       ├──► get_positions() → live positions
        │       │
        │       └──► get_holdings() → Demat holdings
        │
        ├──► On success: Save to Fernet vault + update settings
        │
        └──► Return { connected: true, ucc: "ABC123", message: "..." }
```

### Live Execution Safeguards
1. **Research Mode Lock:** `RESEARCH_MODE=true` blocks live orders by default
2. **Explicit Confirmation:** `confirm_live_execution=true` required in API call
3. **Hard Lock Env Var:** `APEXQUANT_HARD_RESEARCH_LOCK=1` permanently disables live
4. **Verified Connection Required:** Live mode fails if Groww not authenticated
5. **Auto-Revert:** Disconnect purges credentials + forces Paper mode

### Sync & Monitoring
- **Auto-sync:** Every status poll (4s) refreshes wallet if connected
- **Force Sync:** `POST /api/broker/groww/sync` — immediate refresh
- **IP Monitoring:** Detects public IP changes, warns on whitelist mismatch
- **Compliance Audit:** `GET /api/broker/groww/status` returns readiness report

---

## Security & Credential Management

### Fernet Encrypted Vault (`apexquant/api/credentials.py`)
- **Algorithm:** AES-256-GCM via `cryptography.fernet`
- **Key Derivation:** PBKDF2-HMAC-SHA256 (100,000 iterations)
- **Storage:** `data/credentials.enc` (gitignored)
- **Scope:** Per-user, per-machine encryption

### Stored Credentials
| Credential | Encrypted | Used For |
|------------|-----------|----------|
| Groww API Key | ✅ | Session token exchange |
| Groww API Secret | ✅ | Session token exchange |
| Groww Access Token | ✅ | Direct API auth |
| Groww TOTP Secret | ✅ | Auto token refresh |
| Gemini API Key | ✅ | AI consensus |

### Security Properties
- **Never in logs:** Redacted in all API responses (`****1234`)
- **Never in repo:** `.gitignore` excludes `data/*.enc`
- **Auto-purge:** Disconnect Groww → vault cleared + env vars removed
- **Rotation safe:** New credentials overwrite old atomically

### API Authentication
- **Bearer Token:** Optional `Authorization: Bearer <token>` header
- **Rate Limiting:** 120 req/min default (configurable)
- **CORS:** Restricted to configured origins
- **Idempotency:** `Idempotency-Key` header for order endpoints

---

## Risk Management

### Multi-Layer Risk Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    RISK LAYERS                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Layer 1: Pre-Trade Validation (RiskEngine)                │
│  ├── Max position size %                                    │
│  ├── Max risk per trade %                                   │
│  ├── Max portfolio exposure %                               │
│  ├── Max open positions                                     │
│  ├── Spread/volume limits                                   │
│  └── Duplicate order detection                              │
│                                                             │
│  Layer 2: Session Limits (TraderService)                   │
│  ├── Max daily loss (INR) → halt                            │
│  ├── Target profit (INR) → halt on achieve                  │
│  ├── Max session runtime → halt                             │
│  └── Kill switch integration                                │
│                                                             │
│  Layer 3: Broker-Level (PaperBroker/GrowwBroker)           │
│  ├── Cash/margin adequacy                                   │
│  ├── Short margin requirements                              │
│  ├── Circuit limit proximity                                │
│  └── API failure circuit breaker                            │
│                                                             │
│  Layer 4: Emergency Controls                                │
│  ├── Kill Switch (persistent token)                         │
│  ├── Emergency Close All                                    │
│  ├── Manual position exit                                   │
│  └── Trading mode revert (Live → Paper)                     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Kill Switch Mechanics
```python
# Trigger (no token required)
kill_switch.trigger("Reason: manual emergency")

# Reset (requires exact confirmation token)
kill_switch.reset("user-provided-token")  # Token shown on trigger
```

- **Persistent:** Survives restarts (saved to `data/kill_switch.json`)
- **Non-persistent mode:** Available for testing (auto-resets)
- **Blocks:** All order placement, auto-trading, live mode enable

### Daily Loss/Drawdown Reset
- **PaperBroker:** `sync_session(bar_dt)` resets at IST midnight
- **GrowwBroker:** Uses broker-reported daily realized P&L
- **RiskEngine:** Tracks from `daily_starting_equity` snapshot

---

## Autonomous Trading Engine

### Execution Loop (`trader_service.py`)
```python
async def _trader_loop():
    while is_running and not kill_switch.active:
        # 1. Market timing gate
        if not is_entry_allowed(): await sleep(); continue
        
        # 2. Risk gate: daily loss / drawdown / session limit
        if risk_hit(): stop(); break
        
        # 3. Scan watchlist
        for symbol in watchlist:
            # 3a. Fetch features (OHLCV, indicators, regime)
            features = get_latest_feature_snapshot(symbol)
            
            # 3b. Strategy selection (regime → strategy → weight)
            strategy = select_intelligent_strategy(symbol, features)
            
            # 3c. Signal generation
            signal = strategy.generate_signal(features)
            
            # 3d. Confidence filter (rule + AI consensus)
            if confidence_filter.passes(signal, features):
                
                # 3e. Risk engine validation
                order = build_order(signal, risk_limits)
                if risk_engine.validate(order):
                    
                    # 3f. Execute via active broker
                    await broker.place_order(order)
        
        # 4. Position management (stops, targets, square-off)
        monitor_positions()
        
        # 5. Sleep until next scan
        await asyncio.sleep(scan_interval)
```

### Strategy Selection Pipeline
```
Market Data (OHLCV)
        │
        ▼
┌───────────────────┐
│  Regime Detector  │  →  TRENDING / RANGING / VOLATILE / QUIET
│  (ADX, ATR,       │
│   Volatility)     │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Strategy Mapper  │  →  Regime → Preferred Strategy
│                   │     TRENDING     → Trend Following
│                   │     RANGING      → Mean Reversion
│                   │     VOLATILE     → Momentum Breakout
│                   │     QUIET        → VWAP Reversion
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Evolution Engine │  →  Weight adjustment from closed trades
│  (Bayesian update)│     Win → weight × 1.1 (max 2.5×)
└─────────┬─────────┘           Loss → weight × 0.9 (min 0.2×)
          │
          ▼
   Selected Strategy + Weight
```

### AI Consensus Layer
- **Trigger:** High-conviction signals (confidence > 0.7)
- **Model:** Gemini 2.5 Flash with structured output schema
- **Output:** `{ action: "BUY|SELL|HOLD", confidence: 0.0-1.0, reasoning: "..." }`
- **Fallback:** Rule-based engine if AI unavailable
- **Veto:** AI HOLD overrides rule-based BUY/SELL

---

## Dashboard UI/UX

### Layout Grid (Desktop)
```
┌─────────────────────────────────────────────────────────────┐
│ HEADER: Brand | Market Clock | Mode | Groww | API Token | KS │
├─────────────────────────────────────────────────────────────┤
│ SIMULATION BOUNDARY BANNER                                   │
├─────────────────────────────────────────────────────────────┤
│ KPI ROW (5 cards): Groww | Desk Equity | P&L | Goal | Risk  │
├─────────────────────────────────────────────────────────────┤
│ COMMAND DECK: START/STOP | Status | Controls                 │
├─────────────────────────────────────────────────────────────┤
│ CHARTS ROW:  Price Chart (65%) | Strategy Matrix (35%)       │
├─────────────────────────────────────────────────────────────┤
│ SUB CHARTS:  Balance Curve (50%) | Breadth (50%)             │
├─────────────────────────────────────────────────────────────┤
│ GROWW PANEL: Verified Wallet | Connection Form               │
├─────────────────────────────────────────────────────────────┤
│ BLOTTER TABS: Positions | Holdings | Orders | Risk | Analytics│
├─────────────────────────────────────────────────────────────┤
│ LOG STREAM (Live Events)                                      │
├─────────────────────────────────────────────────────────────┤
│ FOOTER: Version | Mode | Source Link                         │
└─────────────────────────────────────────────────────────────┘
```

### Mobile Adaptations (< 640px)
- Single-column stack (all grids → 1fr)
- Collapsible Groww form (Toggle Form button)
- Touch-optimized tooltips (tap to show)
- Reduced padding/margins
- Sticky header with compact pills

### Color Semantics
| Color | Hex | Usage |
|-------|-----|-------|
| Accent (Green) | `#10b981` | Profit, long, live, success |
| Crimson (Red) | `#ef4444` | Loss, short, kill, danger |
| Amber | `#f59e0b` | Warning, pending, regimes |
| Blue | `#3b82f6` | Neutral, paper, info, charts |
| Text | `#fafafa` | Primary content |
| Text Dim | `#a3a3a3` | Secondary values |
| Text Muted | `#737373` | Labels, timestamps |

---

## API Endpoints

### System Status
```http
GET /api/status
```
**Response:**
```json
{
  "timestamp_ist": "2026-12-13 14:30:00 IST",
  "is_market_open": true,
  "is_entry_allowed": true,
  "is_squareoff_time": false,
  "kill_switch_active": false,
  "trading_mode": "PAPER",
  "allow_live_execution": false,
  "research_mode": true,
  "ai_enabled": true,
  "groww_connected": false,
  "groww": { "available_cash": 0, "total_account_value": 0, ... },
  "trader": { "is_running": false, "strategy": "AUTONOMOUS REGIME ENGINE", ... },
  "wallet": { "available_cash": 500000, "used_margin": 0, ... },
  "risk_limits": { "max_daily_loss_pct": 0.02, "max_drawdown_pct": 0.06, ... },
  "portfolio": { "cash": 500000, "total_portfolio_value": 500000, "daily_net_pnl": 0, ... },
  "positions": []
}
```

### Trader Control
```http
POST /api/trader/start
Content-Type: application/json
Authorization: Bearer <token>

{
  "watchlist": ["RELIANCE.NS", "TCS.NS"],
  "strategy": "auto",
  "scan_interval": 15,
  "max_loss_inr": 5000,
  "target_profit_inr": 10000,
  "runtime_minutes": 0,
  "use_mock": false
}
```

```http
POST /api/trader/stop
Authorization: Bearer <token>
```

### Position Management
```http
POST /api/positions/close
Authorization: Bearer <token>
Content-Type: application/json

{ "symbol": "RELIANCE.NS" }
```

```http
POST /api/positions/close-all
Authorization: Bearer <token>
```

### Groww Integration
```http
POST /api/broker/groww/connect
Authorization: Bearer <token>
Content-Type: application/json

{
  "api_key": "xxx",
  "api_secret": "yyy",
  "access_token": "",
  "totp_code": "123456",
  "enable_live_trading": false,
  "confirm_live_execution": false
}
```

```http
POST /api/broker/groww/sync
Authorization: Bearer <token>
```

```http
POST /api/broker/groww/disconnect
Authorization: Bearer <token>
```

### Trading Mode
```http
POST /api/trading/mode
Authorization: Bearer <token>
Content-Type: application/json

{ "mode": "live", "confirm_live_execution": true }
```

### Risk Configuration
```http
GET /api/risk/config
```

```http
POST /api/risk/config
Authorization: Bearer <token>
Content-Type: application/json

{
  "max_daily_loss_pct": 0.02,
  "max_drawdown_pct": 0.06,
  "max_open_positions": 5,
  "max_position_size_pct": 0.10,
  "max_risk_per_trade_pct": 0.01,
  "max_portfolio_exposure_pct": 0.80
}
```

### Market Data
```http
GET /api/market/history?symbol=^NSEI&period=6mo&interval=1d
```

```http
GET /api/strategy/autonomous?refresh=true
```

### Kill Switch
```http
POST /api/kill-switch
Authorization: Bearer <token>
Content-Type: application/json

{ "action": "trigger", "reason": "Emergency" }

{ "action": "reset", "token": "confirmation-token" }
```

---

## Deployment

### Render (Production)
- **URL:** https://indian-equity-trading-bot.onrender.com/
- **Service Type:** Docker (multi-stage build)
- **Health Check:** `GET /api/status` (200 OK = healthy)
- **Auto-deploy:** On push to `main` branch

### Dockerfile Stages
```dockerfile
# Stage 1: Rust builder (PyO3 native extensions)
FROM python:3.12-slim AS rust-builder
# ... maturin build apexquant_rs wheel

# Stage 2: Production runtime
FROM python:3.12-slim
COPY --from=rust-builder /wheels/*.whl /wheels/
RUN pip install --no-deps /wheels/*.whl
COPY . .
CMD uvicorn indian_equity_agent.web.app:app --host 0.0.0.0 --port ${PORT:-8000}
```

### Environment Variables (Render Dashboard)
| Variable | Value | Description |
|----------|-------|-------------|
| `PYTHONPATH` | `/app/src:/app` | Module resolution |
| `RESEARCH_MODE` | `true` | Lock live execution |
| `ALLOW_LIVE_EXECUTION` | `false` | Default paper |
| `BROKER_TYPE` | `paper` | Execution mode |
| `INITIAL_CAPITAL` | `500000` | Paper starting equity |
| `GEMINI_API_KEY` | `***` | AI consensus (optional) |
| `APEXQUANT_API_TOKEN` | `***` | API auth (optional) |

### Local Development
```bash
# 1. Clone & setup
git clone https://github.com/aryangurjar110/indian-equity-trading-bot
cd indian-equity-trading-bot

# 2. Install deps
pip install -r requirements.txt
pip install -e ".[dev]"

# 3. Configure env
cp indian_equity_agent/.env.example .env
# Edit .env with your keys

# 4. Run
uvicorn indian_equity_agent.web.app:app --reload --port 8000

# 5. Open http://localhost:8000
```

---

## Configuration

### Core Settings (`src/apexquant/core/config.py`)

#### BrokerConfig
```python
broker_type: "paper" | "kite" | "groww" = "paper"
paper_initial_capital: float = 500000.0
paper_slippage_pct: float = 0.0005  # 0.05%
groww_api_key: str = ""  # From env
groww_api_secret: str = ""
groww_access_token: str = ""
groww_whitelisted_ip: str = ""
```

#### RiskConfig
```python
max_position_size_pct: float = 0.10
max_risk_per_trade_pct: float = 0.01
max_portfolio_exposure_pct: float = 0.80
max_daily_loss_pct: float = 0.02
max_drawdown_pct: float = 0.06
max_open_positions: int = 5
```

#### ResearchConfig
```python
research_mode: bool = True
allow_live_execution: bool = False
```

#### StatutoryCostConfig (Indian NSE)
```python
brokerage_intraday_pct: 0.0005
brokerage_delivery_pct: 0.0010
stt_intraday_sell_pct: 0.00025
stt_delivery_pct: 0.001
stamp_duty_intraday_pct: 0.00003
stamp_duty_delivery_pct: 0.00015
gst_pct: 0.18
dp_charge_base_inr: 20.0
```

---

## Development & Testing

### Test Suite
```bash
# Run all tests
pytest indian_equity_agent/tests -v

# Run with coverage
pytest indian_equity_agent/tests --cov=indian_equity_agent --cov-report=html

# Run specific module
pytest indian_equity_agent/tests/test_groww_broker.py -v
pytest indian_equity_agent/tests/test_risk_engine.py -v
pytest indian_equity_agent/tests/test_trader_service.py -v
```

### Code Quality
```bash
# Linting (auto-fix)
ruff check --fix indian_equity_agent

# Type checking
mypy indian_equity_agent --ignore-missing-imports

# Security scan
bandit -r indian_equity_agent -ll -q
```

### Current Test Status
```
✅ 90 tests passing
✅ 0 lint errors
✅ 0 type errors
✅ 0 security issues
```

### Key Test Categories
| Module | Tests | Coverage |
|--------|-------|----------|
| Paper Broker | Order lifecycle, costs, position mgmt | Core execution |
| Groww Broker | Factory, auth, orders, margin calc | Live integration |
| Risk Engine | Kill switch, daily loss, drawdown, limits | Guardrails |
| Trader Service | Start/stop, state persistence, position monitor | Orchestration |
| Strategies | Trend, momentum, mean reversion, VWAP | Signal generation |
| Indicators | EMA, RSI, ATR, BB, SuperTrend, ADX | Feature extraction |
| Cost Calculator | MIS/CNC, statutory charges | Fee accuracy |

---

## Project Structure

```
indian-equity-trading-bot/
├── .github/
│   └── workflows/              # CI/CD (if configured)
├── data/                       # Runtime data (gitignored)
│   ├── credentials.enc         # Fernet vault
│   ├── kill_switch.json        # Persistent kill switch
│   ├── groww_portfolio_cache.json
│   └── groww_idempotency.json
├── frontend/
│   └── trading_dashboard.html  # Main UI (single-file SPA)
├── indian_equity_agent/
│   ├── __init__.py
│   ├── config.py               # Backward-compat re-exports
│   ├── .env.example            # Template env file
│   ├── ai_engine/
│   │   └── gemini_analyst.py   # AI consensus
│   ├── backtest/               # Backtesting engine
│   ├── cli/                    # CLI commands
│   ├── confidence_filter/      # Signal validation
│   ├── core/
│   │   ├── models.py           # Pydantic models
│   │   ├── symbols.py          # Symbol normalization
│   │   └── logging_utils.py
│   ├── data_platform/          # Multi-tier storage
│   ├── execution/
│   │   ├── base_broker.py      # Abstract interface
│   │   ├── paper_broker.py     # Simulation engine
│   │   ├── groww_broker.py     # Groww API adapter
│   │   ├── cost_calculator.py  # Indian statutory costs
│   │   └── groww/              # Groww SDK wrappers
│   ├── features/               # Feature engineering
│   ├── indicators/             # Technical indicators
│   ├── intelligence/           # Regime detection
│   ├── market_data/
│   │   ├── yfinance_source.py  # Market data
│   │   ├── calendar.py         # NSE calendar
│   │   └── mock_live_source.py # Paper feed
│   ├── models/                 # ML models
│   ├── monitoring/             # Exit management
│   ├── regimes/                # Market regime classification
│   ├── research/               # Quantitative research
│   ├── risk/
│   │   ├── engine.py           # Risk validation
│   │   └── kill_switch.py      # Circuit breaker
│   ├── strategies/
│   │   ├── base.py
│   │   ├── trend_following.py
│   │   ├── momentum_breakout.py
│   │   ├── mean_reversion.py
│   │   ├── vwap_reversion.py
│   │   └── evolution.py        # Weight adaptation
│   ├── storage/                # Persistence layer
│   ├── tests/                  # Unit/integration tests
│   └── web/
│       ├── app.py              # FastAPI application
│       ├── trader_service.py   # Autonomous engine
│       └── lucide.min.js       # Local icon bundle
├── logs/                       # Runtime logs (gitignored)
├── rust/
│   └── apexquant_rs/           # PyO3 native extensions
├── src/
│   └── apexquant/
│       └── core/config.py      # Canonical configuration
├── Dockerfile                  # Multi-stage build
├── render.yaml                 # Render service config
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Project metadata
├── README.md                   # This file
└── CHANGELOG.md                # Version history
```

---

## License

MIT License — See [LICENSE](LICENSE) for details.

---

## Links

- **Live Deployment:** https://indian-equity-trading-bot.onrender.com/
- **Repository:** https://github.com/aryangurjar110/indian-equity-trading-bot
- **Issues:** https://github.com/aryangurjar110/indian-equity-trading-bot/issues

---

*Built with execution integrity as the first principle. Paper trading is honest about being simulation. Live trading requires explicit, verified consent.*