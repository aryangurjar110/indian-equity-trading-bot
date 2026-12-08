# ARCHITECTURE — ApexQuant V2 Modular Design

## 1. Dual-Layer Migration Topology (`src/apexquant/` + `indian_equity_agent/` Shims)

ApexQuant V2 introduces a decoupled domain architecture under [`src/apexquant/`](src/apexquant/) while maintaining thin backward-compatible shims under [`indian_equity_agent/`](indian_equity_agent/) so existing web (`uvicorn indian_equity_agent.web.app:app`) and CLI entrypoints operate seamlessly:

```text
+-------------------------------------------------------------------------------+
|                     ApexQuant Research Workstation & API                      |
|   frontend/workstation.html  |  web/research_api.py  |  observability/        |
|   apexquant/api/security.py (Constant-time Bearer + IP RateLimitMiddleware)   |
+---------------------------------------+---------------------------------------+
                                        |
      +---------------------------------+---------------------------------+
      v                                 v                                 v
+-----------------------+     +-----------------------+     +-----------------------+
| Data & Market Layer   |     | Research & Models     |     | Simulation & Risk     |
|-----------------------|     |-----------------------|     |-----------------------|
| apexquant/data/       | --> | apexquant/features/   | --> | apexquant/backtesting/|
|  storage (Postgres &  |     |  price, vol, events   |     |  event_clock, ledger, |
|  SQLite + Parquet/    |     |  FeatureRegistry      |     |  vectorized sweeps    |
|  DuckDB)              |     | apexquant/research/   |     | indian_equity_agent/  |
|  validation (jump &   |     |  stats (HC3 + NW HAC, |     |  risk/ (12 veto rules |
|  OHLC auditor)        |     |  ADF via statsmodels) |     |  incl. ResearchGuard) |
| apexquant/market/     |     |  hypotheses, validation|     |  execution/ (isolated |
|  corporate_actions,   |     | apexquant/models/     |     |  live broker adapters)|
|  PIT universes        |     |  SHA-256 artifacts,   |     |                       |
|                       |     |  sklearn & PDP        |     |                       |
+-----------------------+     +-----------------------+     +-----------------------+
```

## 2. Key Architectural Guarantees

1. **Protocol-First Interfaces (`src/apexquant/core/interfaces.py`)**: Defines explicit runtime-checkable contracts (`MarketDataProvider`, `FeatureTransformer`, `QuantModelProtocol`, `BrokerAdapterProtocol`, `AnalyticalStoreProtocol`).
2. **Survivorship & Corporate Action Integrity (`src/apexquant/market/`)**: Supports split/bonus/dividend historical backward price adjustments, portfolio cash dividend & split execution on ex-dates, and point-in-time listing/delisting universe queries (`PointInTimeUniverse`).
3. **Honest Storage Dialect (`src/apexquant/data/storage/`)**: `MetadataStore` supports true PostgreSQL dialect SQL via `psycopg` alongside local SQLite, and transparently transitions to `sqlite_fallback` (recording `backend_fallback_reason`) if PostgreSQL is unreachable instead of misreporting its backend.
4. **Tamper-Evident Model Artifacts (`src/apexquant/models/persistence.py`)**: Serializes fitted weights, scaler parameters, decision stumps, and Platt calibrators to deterministic JSON protected by SHA-256 checksums (`zero pickle deserialization`).
5. **Security & Rate Limiting (`src/apexquant/api/security.py`)**: Constant-time `hmac.compare_digest` Bearer auth protects all state-mutating/compute `POST` routes across both `/api/trader/*` and `/api/research/*`; sliding-window `RateLimitMiddleware` enforces per-client request budgets; `frontend/workstation.html` escapes all dynamic values via `esc()`.
6. **Fail-Closed Non-Live Posture**: `RESEARCH_MODE=true` and `ALLOW_LIVE_EXECUTION=false` lock out real-money brokerage execution at app lifespan, `AutonomousTraderService`, and `RiskEngine` (`ResearchExecutionGuardRule`).
