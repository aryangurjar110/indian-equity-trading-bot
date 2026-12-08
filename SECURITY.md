# SECURITY POLICY — ApexQuant

## 1. Secrets & Credential Isolation
- **Environment Only**: API keys (`GEMINI_API_KEY`, `GROWW_API_KEY`, `GROWW_API_SECRET`, `GROWW_ACCESS_TOKEN`, `KITE_*`, `POSTGRES_DSN`, `APEXQUANT_API_TOKEN`) are strictly read from environment variables or `.env` (excluded via `.gitignore`). Never commit credentials to Git.
- **No Key Fragment Leakage**: `/api/settings` returns only `"Configured"` / boolean availability flags—never partial key prefixes or suffixes.
- **Log Redaction**: `core/logging_utils.py` installs `SecretRedactingFilter` on the `indian_equity_agent` logger hierarchy to scrub `Bearer ...`, `token ...`, `api_key=...`, `access_token=...`, and passwords before disk/JSON persistence.

## 2. Execution & Operational Safeguards
- **Research Default Non-Execution**: `ResearchConfig` defaults to `RESEARCH_MODE=true` and `ALLOW_LIVE_EXECUTION=false`. FastAPI startup (`web/app.py`) does NOT auto-launch live broker bots or force `BROKER_TYPE=groww`. Both `AutonomousTraderService.start()` and deterministic `RiskEngine` (`ResearchExecutionGuardRule`) reject live brokerage execution unless explicitly enabled.
- **CORS & Authentication**:
  - `CORSMiddleware` restricts origins via `CORS_ALLOWED_ORIGINS` instead of unrestricted wildcards (`allow_origins=["*"]` with credentials).
  - State-mutating HTTP routes (`/api/trader/start`, `/api/trader/stop`, `/api/settings/save`, `/api/kill-switch`, `/api/positions/close*`) verify Bearer tokens via `_verify_api_access` whenever `APEXQUANT_API_TOKEN` is configured.
- **Safe Error Handling**: `/api/status` and `/api/debug-status` log internal stack traces locally and return generic safe error messages to HTTP clients without exposing raw tracebacks.

## 3. Vulnerability Scanning & Maintenance
- Static security scanning configured via `bandit` (`pyproject.toml` + `docs/ci.workflow.template.yml` + `.pre-commit-config.yaml`).
- Backup & Recovery: Back up `data/research_metadata.db` and `data/datasets/` periodically before running schema migrations. Restore SQLite databases while services are stopped.

## 4. Reporting Security Issues
Never open public GitHub issues containing real API tokens, session identifiers, or private account details. Rotate compromised Groww/Kite/Gemini keys immediately in the respective provider portals.
