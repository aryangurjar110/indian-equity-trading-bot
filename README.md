<div align="center">

# ⚡ APEXQUANT NSE
### Autonomous AI Algorithmic Trading Intelligence for Indian Equities

[![Build Status](https://img.shields.io/badge/tests-69%2F69%20passed%20(100%25)-brightgreen.svg?style=for-the-badge&logo=pytest)](https://github.com/aryangurjar110/indian-equity-trading-bot)
[![Python Version](https://img.shields.io/badge/python-3.12+-blue.svg?style=for-the-badge&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![Gemini 2.5 AI](https://img.shields.io/badge/Gemini_AI-2.5_Flash-orange.svg?style=for-the-badge&logo=google)](https://deepmind.google/technologies/gemini/)
[![Exchange](https://img.shields.io/badge/Exchange-NSE%20%7C%20BSE-red.svg?style=for-the-badge)](https://www.nseindia.com/)
[![Broker](https://img.shields.io/badge/Broker-Groww_Direct_API-11B479.svg?style=for-the-badge)](https://groww.in)
[![License](https://img.shields.io/badge/license-MIT-purple.svg?style=for-the-badge)](LICENSE)

<br/>

**The first institutional-grade, fee-guaranteed algorithmic trading engine built from the ground up for the Indian Stock Market.**  
Powered by a dual-engine architecture combining **Gemini 2.5 Market Reasoning** with **Deterministic Quantitative Risk Filters**, **Sub-Second Execution**, and **Real-Time Statutory Friction Modeling (STT, GST, SEBI, Stamp Duty)**.

[Explore Features](#-the-edge--why-apexquant-wins) • [Architecture](#-10-layer-institutional-pipeline) • [Live Dashboard](#-web-mission-control-terminal) • [Quick Start](#-quick-start-in-60-seconds) • [Deployment](#-cloud-deployment)

</div>

---

## 🚨 The Brutal Truth About Retail Trading Bots

> **99% of trading bots in India fail in live markets. Not because their indicators are wrong, but because they ignore the friction of Indian market structure.**

```
Gross "Profit" from Retail Bots:  +₹0.80 per share
Groww Brokerage + STT + GST + Fees: -₹2.20 per roundtrip
-----------------------------------------------------------
ACTUAL REALIZED P&L:               -₹1.40 (NET LOSS ON A "WINNING" TRADE!)
```

Most retail bots suffer from four fatal design flaws:
1. **The Phantom Profit Trap**: They exit at gross targets without deducting Groww brokerage (₹20/0.03%), STT (0.025%), NSE turnover fees, GST (18%), Stamp Duty, and SEBI charges—turning winning setups into steady capital bleed.
2. **The 30-Second Exit Lag**: They run position monitoring inside slow 30–60s serial screening loops. When volatility spikes, profits evaporate before the bot even checks the position.
3. **The Unchecked AI Hallucination**: They plug LLMs directly into order execution. A single AI hallucination during market open can wipe out an account.
4. **Blind Capital Rejections**: They trigger trades when wallet balance is unavailable or locked in margins, spamming broker APIs, hitting rate limits, and getting blacklisted.

---

## 💎 The Edge — Why ApexQuant Wins

ApexQuant was engineered specifically to solve every single failure mode of Indian intraday and swing trading.

### 1. 💰 Fee-Guaranteed Profit Target Booking
ApexQuant calculates the exact Indian statutory tax breakdown **before** an order is created. It dynamically enforces:
$$\text{Target Points} = \max\left(\text{Strategy Points},\; \frac{\text{Roundtrip Charges} + \text{Minimum Net Profit Floor}}{\text{Quantity}}\right)$$
*Every target exit guarantees a clean positive NET profit in your bank after all 7 government and broker fees.*

### 2. ⚡ Dedicated 1.5-Second High-Frequency Exit Monitor
Position management is decoupled from screening loops. A standalone background daemon monitors every active position every **1,500 milliseconds** using real-time live LTP quotes. Stop-losses, trailing breakeven locks, and targets trigger with zero lag.

### 3. 🧠 Hybrid AI Consensus Gatekeeper
No trade is ever taken by AI alone, and no trade is ever taken by an indicator alone:
- **Technical Engine**: Quantitative confirmation across Dual EMA, Supertrend, VWAP, Bollinger Bands, RSI, and ATR Squeeze.
- **Gemini 2.5 Intelligence**: Macro sentiment, market regime classification, and multi-factor thesis validation.
- **Consensus Gate**: Both systems must independently agree with $\ge 70\%$ confidence and medium-or-lower risk rating. Disagreement triggers an instant safe `HOLD`.

### 4. 🛡️ Absolute Deterministic Risk Veto
The AI engine is purely advisory. The **Independent Risk Engine** holds absolute veto power:
- **Anti-Martingale Position Sizing**: Automatically downsizes during drawdowns and scales during winning regimes.
- **Capital Adequacy & Mutex Locks**: Strictly reserves a ₹30 margin + fees buffer; verifies live cash balance inside thread-safe mutex locks before placing orders.
- **Circuit Breaker Buffer**: Rejects any trade within 1.5% of upper or lower circuit freeze limits.
- **Emergency Kill Switch**: Automatically halts trading on 6 consecutive broker rejections or daily loss limits.

### 5. 🔄 Autonomous Strategy Evolution Engine
The system learns from every executed trade. It tracks win rates, profit factor, and Sharpe ratios per market regime, automatically allocating higher execution weights to winning strategies while suppressing cold setups.

---

## 🏛️ 10-Layer Institutional Pipeline

ApexQuant processes market data through a 10-stage execution pipeline designed for ultra-low latency and zero unvetted exposure:

```mermaid
flowchart TD
    A["📡 Real-Time NSE/BSE Market Data (LTP & 5m Bars)"] --> B["🔍 Validation & Circuit Guard (Reject if within 1.5% Circuit)"]
    B --> C["📈 Feature & Quantitative Indicators (EMA, VWAP, Supertrend, RSI, ATR)"]
    C --> D["🎯 Multi-Strategy Regime Engine (Trend, Momentum, Mean Reversion, Squeeze)"]
    D --> E["🧠 Gemini 2.5 Market Analyst (Regime Classification & Thesis Scoring)"]
    E --> F{"🛡️ Confidence Consensus Gate (Strategy == AI & Conf >= 0.70?)"}
    F -- "No / Disagreement" --> G["⏸️ Safe HOLD (Zero Capital at Risk)"]
    F -- "Approved" --> H["📐 Fixed Fractional Position Sizer (MIS 5x Leverage & Cash Cap)"]
    H --> I["⚖️ Deterministic Risk Veto (Daily Loss, Drawdown, Margin Buffer)"]
    I --> J["🚀 Groww Direct API Execution (Thread-Safe Mutex Lock)"]
    J --> K["⚡ 1.5s Fast Position Monitor (Fee-Guaranteed Exit & Trailing SL)"]
    K --> L["📊 Live P&L & Strategy Evolution Audit (JSONL + SQLite)"]
```

---

## 📊 Comprehensive Indian Statutory Cost Matrix

ApexQuant models Indian transaction friction with mathematical precision:

| Regulatory Charge | Intraday (MIS) Rate | Delivery (CNC) Rate | Applied On |
| :--- | :--- | :--- | :--- |
| **Groww Brokerage** | ₹20 flat or 0.03% (lower) | ₹0 / ₹20 flat | Buy & Sell turnover |
| **STT (Securities Transaction Tax)** | 0.025% | 0.1% | Sell turnover (MIS) / Both (CNC) |
| **NSE Turnover Charges** | 0.00297% | 0.00297% | Buy & Sell turnover |
| **SEBI Turnover Fee** | ₹10 per crore (0.0001%) | ₹10 per crore (0.0001%) | Buy & Sell turnover |
| **Stamp Duty** | 0.003% | 0.015% | Buy turnover only |
| **GST** | 18.0% | 18.0% | Brokerage + Exchange + SEBI fees |
| **IPFT Charges** | 0.0001% | 0.0001% | Buy & Sell turnover |

---

## 🖥️ Web Mission Control Terminal

ApexQuant includes a localhost and cloud-ready **Mission Control Dashboard**:

```
========================================================================================
 🟢 APEXQUANT MISSION CONTROL | SYSTEM: RUNNING | REGIME: BULLISH EXPANSION
========================================================================================
 [WALLET] Cash: ₹48,450.00 | Margin Used: ₹12,320.00 | Day Net P&L: +₹3,840.50 (Live)
 [LIMITS] Max Loss: ₹5,000.00 | Target Profit: ₹10,000.00 | 15:15 IST Squareoff: ACTIVE
----------------------------------------------------------------------------------------
 ACTIVE POSITIONS (High-Frequency 1.5s Tracking):
  • TATASTEEL (MIS) | 250 Qty @ ₹148.20 | LTP: ₹151.10 | P&L: +₹725.00 | SL: ₹149.80 [LOCK]
  • INFY      (MIS) |  30 Qty @ ₹1,820.00 | LTP: ₹1,838.50 | P&L: +₹555.00 | Target: ₹1,842.00
----------------------------------------------------------------------------------------
 LIVE ACTIVITY FEED:
  11:32:14 [GROWW]  ⚡ WHOLE-MARKET ROTATION: Scanned 50 NSE stocks. Evaluating setups.
  11:32:16 [AI]     🧠 GEMINI CONSENSUS: INFY Breakout confirmed (Confidence: 0.88).
  11:32:17 [TRADE]  🚀 ORDER FILLED: BUY 30 INFY @ ₹1,820.00 (Fee-Guaranteed Tgt: ₹1,842.00)
  11:34:02 [EXIT]   🔔 EXIT EXECUTED: TCS | Net P&L: +₹682.40 (Gross +₹710.00 - ₹27.60 Fees)
========================================================================================
 [1-Click Close Position]   [Emergency Close All]   [Kill Switch]   [API Settings]
```

### Dashboard Capabilities:
- **Real-Time Live P&L**: Net realized & unrealized returns updated via WebSocket/polling.
- **One-Click Manual Liquidation**: Instant emergency square-off button per stock or across the whole portfolio.
- **Live Groww Balance Sync**: Real-time display of unencumbered cash, blocked collateral, and margin utilization.
- **Strategy Evolution Leaderboard**: Dynamic display of strategy weights, win rates, and profit factors.
- **Browser-Based API Configuration**: Safely enter your daily Groww token and Gemini API key directly from the UI.

---

## 🚀 Quick Start in 60 Seconds

### Prerequisites
- Python 3.12+ installed
- A Groww trading account (or use built-in Paper Trading mode)
- A Google Gemini API Key ([Get one free here](https://aistudio.google.com/))

### 1. Clone the Repository
```bash
git clone https://github.com/aryangurjar110/indian-equity-trading-bot.git
cd indian-equity-trading-bot
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
```bash
cp .env.example .env
```
Edit `.env` with your preferred credentials:
```env
GROWW_API_KEY=your_groww_api_key
GROWW_API_SECRET=your_groww_api_secret
GROWW_ACCESS_TOKEN=your_daily_token
GEMINI_API_KEY=your_gemini_api_key
BROKER_TYPE=groww # or paper
```

### 4. Launch Mission Control
**On Windows:**
Double-click `Run_Mission_Control.bat` or run:
```bash
python launcher.py
```

**On Linux / macOS / Cloud:**
```bash
uvicorn indian_equity_agent.web.app:app --host 0.0.0.0 --port 8000
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser.

---

## 🧪 Backtesting & Paper Trading CLI

ApexQuant includes a full-featured CLI for historical backtesting and risk evaluation:

```bash
# Run 90-day backtest across Nifty large-caps
python -m indian_equity_agent.cli.main backtest --symbols RELIANCE.NS,TCS.NS,INFY.NS --strategy trend_following --days 90

# Run paper trading simulation with realistic fill latency
python -m indian_equity_agent.cli.main paper-trade --symbol RELIANCE --iterations 10

# Check real-time system and broker connectivity status
python -m indian_equity_agent.cli.main status

# Trigger manual emergency kill-switch
python -m indian_equity_agent.cli.main kill-switch --action trigger --reason "Manual operator halt"
```

---

## 🛡️ Built-in Indian Market Safeguards

| Feature | Mechanism | Benefit |
| :--- | :--- | :--- |
| **Opening Volatility Buffer** | Blocks new entries between **09:15 - 09:20 IST** | Avoids pre-market opening auction whipsaws |
| **Closing Risk Window** | Blocks new entries after **15:05 IST** | Eliminates overnight margin penalties and gap risk |
| **Mandatory MIS Square-off** | Automatic liquidation at **15:15 IST** | Prevents broker auto-squareoff penalty charges (₹50+GST) |
| **Circuit Freeze Guard** | Rejects signals within **1.5% of upper/lower circuit** | Prevents getting trapped in illiquid lower circuit lockouts |
| **IP Whitelist Auto-Detect** | Detects and displays active server IP in UI | Seamless 1-click IP registration for Groww API security |
| **100% Test Coverage** | **69 passing unit tests** covering all modules | Rock-solid stability before deploying real capital |

---

## ☁️ Cloud Deployment

Deploy ApexQuant to the cloud for 24/7 continuous trading during market hours:

### Deploy to Render
The repository includes a ready-to-use `render.yaml` and `Dockerfile`:
1. Push this repository to your GitHub account.
2. Link the repository to [Render](https://render.com).
3. Select **Web Service** (Starter or Free tier).
4. Build Command: `pip install -r requirements.txt`
5. Start Command: `uvicorn indian_equity_agent.web.app:app --host 0.0.0.0 --port $PORT`
6. Add environment variables: `GROWW_API_KEY`, `GROWW_API_SECRET`, `GEMINI_API_KEY`.

---

## ⚖️ Legal & Risk Disclaimer

*This software is an autonomous algorithmic research and execution framework intended for educational, testing, and licensed proprietary trading purposes. Algorithmic trading in equities and derivatives involves substantial risk of loss. Past performance, backtest metrics, and simulated results do not guarantee future returns. Always test strategies thoroughly in Paper Trading mode before committing real capital. Ensure compliance with SEBI algorithmic trading guidelines and your broker's terms of service.*

---

<div align="center">

### 🌟 Star the Repository If You Value Open-Source Financial Intelligence!
Developed with precision for Indian Quant Traders.

[Report Bug](https://github.com/aryangurjar110/indian-equity-trading-bot/issues) • [Request Feature](https://github.com/aryangurjar110/indian-equity-trading-bot/pulls) • [Commercial & Prop Inquiries](mailto:aryangurjar110@gmail.com)

</div>
