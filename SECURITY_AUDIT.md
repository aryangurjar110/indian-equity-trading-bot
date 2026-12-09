# SECURITY AUDIT REPORT — ApexQuant NSE

**Audit Scope:** API security, credential storage, research execution guards, AEE sandbox isolation, LLM/agent prompt-injection controls, and static scanning (`bandit`, `ruff S-rules`)  
**Audit Date:** 2026-12-09

---

## 1. Execution Safety & Research Non-Execution Guarantees

1. **Default Fail-Closed Research Posture**:
   - `RESEARCH_MODE=true` and `ALLOW_LIVE_EXECUTION=false` in `Settings.research`.
   - `BrokerConfig.broker_type` defaults to `"paper"`.
   - `RiskEngine` always includes `ResearchExecutionGuardRule`, blocking any order routed with `context={"is_live_broker": True}` while `research_mode=True` and `allow_live_execution=False` (`test_fail_closed_ai_and_research_execution_guard`).
2. **Hard Immutable Research Lock (`APEXQUANT_HARD_RESEARCH_LOCK`)**:
   - Added `APEXQUANT_HARD_RESEARCH_LOCK=true` enforcement in `indian_equity_agent/web/app.py` (`set_trading_mode` and `connect_groww_account`), permanently returning HTTP `403` on attempts to toggle live execution over HTTP when deployed strictly as a research server.
3. **Simulation-to-Production State Isolation (`FIX-10`)**:
   - Fixed `BacktestEngine` sharing `data/kill_switch_state.json` on disk via `KillSwitch(persist=False)`. Backtest drawdowns can never silently engage or reset live risk flags (`test_backtest_engine_isolates_kill_switch_from_disk`).
4. **No Automatic AI Code Approval or Shell Execution**:
   - `AgentPolicyGuard` rejects `shell_*`, `exec_*`, `eval_*`, `os_*`, `subprocess_*`, and `live_order_*` tools fail-closed, and strips/flags prompt injection strings.
   - `AEESecurityGuard` blocks modifications outside `.py` and permanently protects `.env`, `.git/`, `.github/`, `src/apexquant/aee/`, `src/apexquant/api/`, `src/apexquant/agent/security.py`, `src/apexquant/core/config.py`, `indian_equity_agent/config.py`, `indian_equity_agent/risk/`, and `indian_equity_agent/execution/`, while stripping all broker/API/DB environment keys in subprocess test runs and forbidding `verify=False`, `os.system`, `eval`, `exec`, `ALLOW_LIVE_EXECUTION`.
   - `AEEQuantAuditor` enforces `auto_activation_allowed = False`.

---

## 2. API Authentication, Rate Limiting & Secrets Protection

1. **Write Endpoint Protection (`src/apexquant/api/security.py`)**:
   - All `POST` write routes across `/api/trader/*`, `/api/broker/groww/*`, `/api/trading/mode`, `/api/risk/config`, `/api/settings/save`, `/api/kill-switch`, `/api/positions/*`, `/api/logs/clear`, `/api/research/*`, `/api/v1/agent/*`, and `/api/v1/aee/*` enforce `verify_api_access` (`hmac.compare_digest` constant-time Bearer token check when `APEXQUANT_API_TOKEN` is set).
   - **Hardened Non-Loopback Auth (`FIX-08`)**: `RateLimitMiddleware` + `check_write_origin_authorized()` now block any non-loopback `POST`/`PUT`/`PATCH`/`DELETE` HTTP write request with HTTP `401` if `APEXQUANT_API_TOKEN` is unset (and `APEXQUANT_REQUIRE_API_TOKEN=true` enforces strict Bearer auth on loopback too).
   - `RateLimitMiddleware` enforces per-IP sliding-window throttling (`120 req/min` default).
2. **Credential Storage & Redaction**:
   - API keys & Groww secrets load exclusively from `.env` / environment variables or Fernet-encrypted `EncryptedCredentialVault` (`0600` permissions, masked previews only on `/api/settings`). Zero hardcoded secrets checked into source control.
   - `SecretRedactingFilter` scrubs Bearer headers, API keys, and tokens across `apexquant` and `indian_equity_agent` logging hierarchies and SSE event payloads (`sanitize_payload`).
3. **Serialization & Web Safety**:
   - Model artifacts use tamper-evident SHA-256 JSON (`zero pickle`).
   - RSS XML ingestion validates against `<!DOCTYPE` and `<!ENTITY` to prevent XXE attacks.
   - `frontend/` templates sanitize dynamic strings via `esc()` before DOM insertion.

---

## 3. Automated Security Scan Results

- **`bandit -c pyproject.toml -ll -r src indian_equity_agent`**: **0 High, 0 Medium** issues identified across `21,892` lines of code (`2` explicit scoped `#nosec` annotations for DTD-guarded RSS parsing and AEE git invocation).
- **`ruff check` (`S` Bandit rules enabled)**: **0 warnings** (`All checks passed!`) — remaining test fixture fake token strings and intentional seeded PRNG checks explicitly annotated `# noqa: S106` / `# noqa: S311`.
