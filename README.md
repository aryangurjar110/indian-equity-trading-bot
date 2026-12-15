# ApexQuant — Professional Trading Mission Control

A high-performance, institutional-grade trading terminal for Indian Equities (NSE), designed to be technically sophisticated yet simple enough for anyone to use. Features official **Groww API** integration, autonomous strategy execution, and a pure-black professional interface.

---

## ⚡ Dashboard Overview: The 5-Second Check
The main dashboard is designed to answer your most important questions instantly:

1.  **Is my account connected?** — Check the **Account Balance** card. It shows `VERIFIED` when your real Groww data is live.
2.  **Is the system running?** — The **System Status** pill shows `RUNNING` (Active) or `STOPPED`.
3.  **What is the research status?** — The **Strategy Research** panel shows the current NSE market regime (e.g., Trending, Volatile).
4.  **What strategies are being evaluated?** — The **Strategy Matrix** shows live weights and signals for your watchlist.
5.  **Are there any errors?** — Real-time alerts and the **System Logs** stream show every action and warning.

---

## 🛠️ Simplified Features

### 1. Connect Your Account (Broker Integration)
Modern, guided connection experience for Groww. No complex developer settings needed.
- **Step-by-step guidance**: Enter your API Key, Secret, and TOTP.
- **Verified Data**: Once connected, it shows your **real** Groww cash, holdings, and positions.
- **Safe by Default**: Initial connection is read-only. Live trading requires explicit user confirmation.
- **IP Whitelisting**: The server's public IP is shown in the footer for easy whitelisting in your Groww portal.

### 2. Strategy Research (Quantitative Analysis)
Understand the market without needing a math degree.
- **Market Regime**: Automatically detects if the market is Trending, Ranging, or Volatile.
- **Evolutionary Weights**: Watch the system learn. It gives more "weight" to strategies that are performing well in the current market.
- **AI Consensus**: Uses Gemini AI to double-check every strategy signal before recommending a move.

### 3. System & Autonomous Execution Control
- **One-Click Start/Stop**: Fully automate your trading with professional guardrails.
- **Test on Historical Data**: Use "Historical Validation" to see how strategies would have performed in the past.
- **Safe Paper Trading**: Practice with simulated funds (₹5,00,000 default) using real NSE prices before going live.

### 4. Professional Risk Guardrails
Your capital is protected by institutional-level limits:
- **Max Daily Loss**: Automatically stops all trading if your loss limit (e.g., 2%) is hit.
- **Max Open Positions**: Limits exposure to a manageable number of stocks (default: 5).
- **Kill Switch**: An emergency button that immediately halts the system and closes all active trades.

---

## 📱 Mobile-First Design
ApexQuant is optimized for every screen size:
- **Zero Horizontal Scrolling**: Tables and cards reorganize vertically on phones.
- **Touch-Friendly**: Large buttons and interactive charts designed for mobile use.
- **Responsive Navigation**: Access your settings, logs, and blotter easily on any device (320px to Desktop).

---

## 🔒 Security & Data Integrity
- **No Fake Data**: We never show "fake" profits or balances. If you see ₹5,00,000, it is explicitly labeled as **PAPER SIMULATION**. Real funds only appear after a **VERIFIED** Groww connection.
- **Encrypted Vault**: Your API keys are encrypted locally using AES-256 (Fernet) and are never stored in plain text.
- **Authorized Access**: All sensitive actions require an `APEXQUANT_API_TOKEN` which you can save in your browser's secure `localStorage`.

---

## 🚀 Quick Start (Local Setup)

1.  **Clone the Repo**: `git clone https://github.com/aryangurjar110/indian-equity-trading-bot`
2.  **Install Dependencies**: `pip install -r requirements.txt`
3.  **Setup Keys**: Create a `.env` file with your `GEMINI_API_KEY` and `APEXQUANT_API_TOKEN`.
4.  **Run the Server**: `uvicorn indian_equity_agent.web.app:app --reload --port 8000`
5.  **Open Dashboard**: Go to `http://localhost:8000` and enter your API Token in the **System Settings** panel.

---

## 📈 Technical Architecture
- **Backend**: FastAPI (Python 3.12)
- **Frontend**: Pure HTML5/CSS3/JS (No heavy frameworks, ultra-fast)
- **Database**: Encrypted local vault + SQLite (for trade history)
- **Deployment**: Optimized for Render with Docker support.

---

## ⚖️ Disclaimer
Trading Indian Equities involves significant risk. ApexQuant is a quantitative research tool. Paper trading is highly recommended before enabling live execution. We are not responsible for any financial losses incurred through the use of this software.
