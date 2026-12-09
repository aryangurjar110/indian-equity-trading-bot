# Groww Trade API Integration & Regulatory Readiness Report

**Last Verified:** 2026-12-09  
**Default Execution Posture:** Non-execution (`RESEARCH_MODE=true`, `ALLOW_LIVE_EXECUTION=false`, `BROKER_TYPE=paper`, `enforce_live_authorization=True`)

---

## 1. Architecture Summary (Modular Additions Only)

Working alongside [`GrowwBroker`](../indian_equity_agent/execution/groww_broker.py), [`EncryptedCredentialVault`](../src/apexquant/api/credentials.py), [`RiskEngine`](../indian_equity_agent/risk/engine.py), and [`AutonomousTraderService`](../indian_equity_agent/web/trader_service.py):

| Module | Responsibilities |
| :--- | :--- |
| [`indian_equity_agent/execution/groww/resilience.py`](../indian_equity_agent/execution/groww/resilience.py) | Sliding-window `TokenBucketRateLimiter` (`<= 8 OPS < 10 OPS`), persistent `OrderIdempotencyLedger` (18-char `order_reference_id`, duplicate-intent blocking), transient/auth/GA005 error classifiers, exponential backoff |
| [`indian_equity_agent/execution/groww/orders.py`](../indian_equity_agent/execution/groww/orders.py) | `GrowwOrderValidator` (`MARKET`, `LIMIT`, `SL`, `SL_M` constant mapping, `0.05` NSE tick snapping, lot & circuit checks), SEBI Market Price Protection advisory, paginated order normalizer, `reconcile_orders_against_broker()` |
| [`indian_equity_agent/execution/groww/market_data.py`](../indian_equity_agent/execution/groww/market_data.py) | `GrowwMarketDataAdapter` (`get_quote`, `get_ltp_batch`, `get_ohlc_batch`, `get_historical_candles`, `get_instrument`) and managed `GrowwFeedSessionManager` websocket lifecycle |
| [`indian_equity_agent/execution/groww/compliance.py`](../indian_equity_agent/execution/groww/compliance.py) | `inspect_jwt_claims` local expiry check + `GrowwComplianceAuditor` inspecting session auth, equity permissions, static IP, OPS rate limit, kill switch & live lock |

---

## 2. Official Groww API Coverage & Endpoints

### SDK Methods Integrated (`growwapi` verified in local environment)
- Authentication & Profile: `GrowwAPI(token)`, `GrowwAPI.get_access_token(...)`, `get_user_profile`
- Market Data & Instruments: `get_quote`, `get_ltp`, `get_ohlc`, `get_historical_candle_data`, `get_instrument_by_exchange_and_trading_symbol`, `GrowwFeed`
- Portfolio, Margin & Orders: `get_available_margin_details`, `get_positions_for_user`, `get_holdings_for_user`, `get_order_margin_details`, `get_order_list` (paginated), `get_order_status`, `get_order_status_by_reference`, `get_order_detail`, `get_trade_list_for_order`, `place_order`, `modify_order`, `cancel_order`

### FastAPI Endpoints Exposed ([`app.py`](../indian_equity_agent/web/app.py))
- `POST /api/broker/groww/connect` (`verify_api_access`) — Connects & saves credentials into Fernet vault cleanly.
- `POST /api/broker/groww/disconnect` (`verify_api_access`) — Purges Groww session & tokens and reverts safely to Paper.
- `POST /api/broker/groww/sync` (`verify_api_access`) — Synchronizes wallet cash, Demat holdings, positions & paginated orders.
- `POST /api/broker/groww/refresh` (`verify_api_access`) — Refreshes session thread-safely without erasing API keys.
- `GET /api/broker/groww/readiness` — Returns non-secret `GrowwReadinessReport` (auth, static IP, OPS rate limit, live lock).
- `GET /api/broker/groww/market/{symbol}` — Returns permitted real Groww `Tick`, OHLC, depth & circuit limits when connected.
- `POST /api/broker/groww/orders/validate` (`verify_api_access`) — Dry-run pre-trade check (order validator + tick snap + `RiskEngine` + `get_order_margin_details`) with zero live order submission.
- `POST /api/broker/groww/reconcile` (`verify_api_access`) — Reconciles paginated broker orders against local logs.

---

## 3. SEBI & Groww Regulatory Compliance Requirements

In line with Groww Trade API documentation and SEBI retail algorithmic trading circulars (circular dated Feb 4, 2025; full enforcement effective Apr 1, 2026):

1. **Client-Specific Keys & Daily 2FA Session Approval**: Account holders must use their personal Groww Trading API subscription and authenticate daily via TOTP / API approval before sending orders.
2. **Mandatory Static IP Whitelisting (`GROWW_WHITELISTED_IP` / `GA005`)**: Exchange gateways reject API orders originating from unmapped/dynamic IPs. Set `GROWW_WHITELISTED_IP` and register your fixed IPv4 on Groww Web -> Settings -> Trading APIs.
3. **Rate Throttling Below 10 Orders Per Second**: ApexQuant enforces a `<= 8.0 OPS` sliding-window client ceiling (`TokenBucketRateLimiter`), remaining below SEBI's `10 OPS` personal-script registration threshold.
4. **White-Box Self-Directed Logic**: Strategies execute transparently inside the user's own local deployment rather than an opaque remote black-box feed.
5. **Market Price Protection Advisory**: `GrowwOrderValidator` emits explicit advisories on raw `MARKET` orders and enforces tick-rounded `LIMIT`/`SL` bounds against circuit freezes (`CircuitLimitRule`).

---

## 4. Non-Live Testing Proof vs External Steps Required Before Enabling Live Orders

- **Verified Offline / Non-Live (`tests/test_groww_production_integration.py` + `test_groww_broker.py`)**: All authentication edge cases, JWT expiration handling, market data parsing, SL/SL-M payload construction, tick snapping, duplicate/idempotency blocking, timeout recovery via `order_reference_id`, paginated reconciliation, `RiskEngine` circuit integration, and fail-closed research locks were exercised against mocked `GrowwAPI` responses without ever submitting a live exchange order.
- **External Prerequisites Before Account Holder Authorization**:
  1. Active Groww Trading API subscription & NSE Equity (`CASH`) permissions enabled in Groww dashboard.
  2. Static IPv4 procured and registered as primary/secondary IP in Groww API settings + `GROWW_WHITELISTED_IP` configured.
  3. Live daily 2FA/TOTP session verified on `GET /api/broker/groww/readiness`.
  4. Independent operator verification with explicit setting transitions (`RESEARCH_MODE=false`, `ALLOW_LIVE_EXECUTION=true`, `APEXQUANT_HARD_RESEARCH_LOCK` unset) and `POST /api/trading/mode` (`mode="live"`, `confirm_live_execution=true`).
