# SECURITY POLICY — ApexQuant

## 1. Secrets & Credential Isolation
- **Environment Only**: API keys (`GEMINI_API_KEY`, `GROWW_API_KEY`, `GROWW_API_SECRET`, `GROWW_ACCESS_TOKEN`, `KITE_*`, `POSTGRES_DSN`, `APEXQUANT_API_TOKEN`) are loaded strictly from environment variables or `.env` (excluded via `.gitignore`). Never commit credentials to Git.
- **No Key Fragment Leakage**: `/api/settings` returns only `"Configured"` / boolean availability flags.
- **Log Redaction**: `src/apexquant/core/logging.py` installs `SecretRedactingFilter` on `apexquant` and `indian_equity_agent` logger hierarchies to scrub bearer tokens, API keys, and passwords before persistence.

## 2. Authentication, Rate Limiting & Deserialization Safety
- **Research Default Non-Execution**: `ResearchConfig` defaults to `RESEARCH_MODE=true` and `ALLOW_LIVE_EXECUTION=false`. FastAPI startup does NOT auto-launch live brokerage bots. `RiskEngine` (`ResearchExecutionGuardRule`) and `AutonomousTraderService` block live brokerage execution unless explicitly unlocked. Set `APEXQUANT_HARD_RESEARCH_LOCK=true` to permanently disable live mode toggles over HTTP (`403`).
- **Constant-Time Bearer Auth, Origin Guard & Rate Limits (`src/apexquant/api/security.py`)**:
  - Uses `hmac.compare_digest` on `Authorization: Bearer <token>` when `APEXQUANT_API_TOKEN` is configured.
  - Enforces fail-closed `check_write_origin_authorized()` inside `RateLimitMiddleware`, rejecting any non-loopback `POST`/`PUT`/`PATCH`/`DELETE` write request with HTTP `401` when `APEXQUANT_API_TOKEN` is unset (and supports `APEXQUANT_REQUIRE_API_TOKEN=true` for loopback lockdown too).
  - Protects state-mutating & compute-intensive `POST` routes across `/api/trader/*`, `/api/broker/groww/*`, `/api/trading/mode`, `/api/risk/config`, `/api/settings/save`, `/api/kill-switch`, `/api/logs/clear`, `/api/positions/*`, `/api/research/*`, `/api/v1/agent/*`, and `/api/v1/aee/*`.
  - `RateLimitMiddleware` enforces configurable sliding-window IP throttling (`RATE_LIMIT_PER_MIN`, default `120` requests/min).
- **XSS & Serialization Safety**:
  - `frontend/workstation.html` sanitizes dynamic API fields through `esc()` before DOM rendering.
  - Model artifacts (`src/apexquant/models/persistence.py`) serialize strictly to JSON with SHA-256 checksum verification (`ResearchIntegrityError` on tamper) — **zero `pickle` deserialization**.
  - RSS XML parsing validates against `<!DOCTYPE` and `<!ENTITY` declarations to block XXE injection.

## 3. Static Scanning & Reporting
- Verified via `bandit -c pyproject.toml -ll -r src indian_equity_agent` (`0` Medium/High issues).
- Never open public issues with live tokens or account details; rotate compromised provider keys immediately.
