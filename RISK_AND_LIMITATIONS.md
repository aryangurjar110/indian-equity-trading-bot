# RISK AND LIMITATIONS

## 1. Independent Deterministic Risk Controls (`risk/`)

The `RiskEngine` sits outside strategy, AI, and model pipelines and enforces 12 non-bypassable rules before any order executes:

1. `EmergencyKillSwitchRule`: Persistent circuit breaker on disk (`data/kill_switch_state.json`) halting all orders on manual trigger, drawdown breach, API failures, or repeated order rejections.
2. `ResearchExecutionGuardRule`: Hard blocks live brokerage routing when `RESEARCH_MODE=true` and `ALLOW_LIVE_EXECUTION=false`.
3. `MarketSessionRule`: Enforces NSE session hours (09:15–15:05 IST new entries, weekday/holiday exclusions).
4. `DataFreshnessRule`: Rejects signals backed by stale quote ticks (`> 45s` during open hours).
5. `MaxDailyLossRule`: Triggers halt if daily total PnL drops beyond 2.0% ceiling.
6. `MaxDrawdownRule`: Triggers halt if peak-to-trough drawdown reaches 6.0%.
7. `MaxOpenPositionsRule`: Caps simultaneous open positions (default 5).
8. `DuplicateOrderRule`: Blocks averaging down and concurrent pending duplicates.
9. `MaxPositionSizeRule`: Caps single-symbol exposure at 10% of equity.
10. `MaxPortfolioExposureRule`: Caps total exposure at 80% of equity (reserving 20% liquidity buffer).
11. `CircuitLimitRule`: Rejects trades within 1.5% of circuit freeze boundaries when known.
12. `CashSufficiencyRule`: Enforces required margin + statutory cost safety buffer.

---

## 2. Explicit Data & Modeling Limitations

### A. Market Data Coverage
- **Free Data Feeds (`yfinance`)**: Lacks NSE L1 order-book bid/ask quotes (`bid`/`ask` left as `0.0`), lacks tick-by-tick microstructure, carries limited intraday historical depth (5m/15m history restricted by Yahoo Finance), and omits true historical NSE circuit band tables (`upper_circuit`/`lower_circuit` left `0.0`).
- **Survivorship Bias**: Default `BROAD_NSE_UNIVERSE` lists currently liquid symbols and omits delisted or reorganized constituents over multi-year studies.
- **Point-in-Time Fundamentals & Macro**: `yfinance.Ticker.info` returns latest consolidated ratios without original exchange filing timestamps; RBI macro endpoints require external institutional subscription/ingestion.

### B. Simulation & Statistical Limitations
- **Backtest Fills**: Even with `next_open` fill timing, `slippage_pct`, and `max_bar_participation_pct`, OHLC bars cannot capture intrabar queue priority, iceberg liquidity, or circuit lockouts between bar timestamps.
- **Overlapping Horizon Correlation**: Standard t-tests assume independent samples; overlapping multi-day forward returns inflate effective sample counts unless purged or block-bootstrapped (`block_size > 1`).
- **Regime Non-Stationarity**: Market volatility clustering, policy changes (budget/RBI), and SEBI margin rule revisions break historical parameter stability.

### C. Operational Legacy Artifacts
- Root directory contains legacy Windows batch launchers (`Run_Mission_Control.bat`, `start_*.bat`) and a legacy marketing demo (`assets/promo_video.html`) predating the ApexQuant v3.0.0 transformation. Legacy UI endpoints remain at `/terminal` strictly for paper-simulation continuity, while research workflows default to safe `RESEARCH_MODE`.
