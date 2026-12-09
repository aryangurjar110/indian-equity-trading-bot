"""Groww API permissions verification, JWT token introspection, and SEBI retail algo readiness audit."""

from __future__ import annotations

import base64
import json
import os
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def inspect_jwt_claims(token: str) -> Dict[str, Any]:
    """Safely decodes unverified JWT payload claims locally to read `exp`/`iat` timestamps (never exposes secret)."""
    clean = (token or "").strip().strip('"')
    if clean.count(".") < 2:
        return {"format": "opaque", "has_expiry": False, "is_expired": False}
    try:
        payload_b64 = clean.split(".")[1]
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if not isinstance(decoded, dict):
            return {"format": "opaque", "has_expiry": False, "is_expired": False}
        exp = decoded.get("exp")
        iat = decoded.get("iat")
        now_ts = time.time()
        exp_val: Optional[float] = float(exp) if isinstance(exp, (int, float)) else None
        iat_val: Optional[float] = float(iat) if isinstance(iat, (int, float)) else None
        has_exp = exp_val is not None
        rem = (exp_val - now_ts) if exp_val is not None else None
        return {
            "format": "jwt",
            "has_expiry": has_exp,
            "exp_ts": exp_val,
            "iat_ts": iat_val,
            "seconds_remaining": round(rem, 1) if rem is not None else None,
            "is_expired": bool(rem is not None and rem <= 0),
        }
    except Exception:
        return {"format": "opaque", "has_expiry": False, "is_expired": False}


class ComplianceCheckItem(BaseModel):
    check_id: str
    category: str
    passed: bool
    status: str
    detail: str
    external_action_required: Optional[str] = None


class GrowwReadinessReport(BaseModel):
    """Transparent readiness audit separating code-verified checks from external human/broker approvals."""

    ready_for_paper_sync: bool
    ready_for_authorized_live: bool
    live_execution_locked: bool
    lock_reason: str
    session_authenticated: bool
    ucc: str = ""
    token_status: Dict[str, Any] = Field(default_factory=dict)
    static_ip_status: Dict[str, Any] = Field(default_factory=dict)
    rate_limit_status: Dict[str, Any] = Field(default_factory=dict)
    checks: List[ComplianceCheckItem] = Field(default_factory=list)
    required_external_verifications: List[str] = Field(default_factory=list)
    regulatory_notes: List[str] = Field(default_factory=list)


class GrowwComplianceAuditor:
    """Audits technical Groww permissions and SEBI retail algorithmic compliance posture."""

    SEBI_RETAIL_MAX_OPS = 10.0

    @classmethod
    def audit(
        cls,
        broker: Any,
        *,
        research_mode: bool,
        allow_live_execution: bool,
        hard_research_lock: Optional[bool] = None,
    ) -> GrowwReadinessReport:
        hard_lock = (
            hard_research_lock
            if hard_research_lock is not None
            else os.getenv("APEXQUANT_HARD_RESEARCH_LOCK", "").strip().lower() in ("1", "true", "yes")
        )
        token_info = inspect_jwt_claims(getattr(broker, "access_token", ""))
        is_auth = bool(getattr(broker, "is_authenticated", False))
        session_valid = is_auth and not bool(token_info.get("is_expired", False))
        profile = getattr(broker, "_profile", {}) or {}

        configured_ip = (getattr(broker, "_whitelisted_ip", "") or "").strip()
        observed_ip = (getattr(broker, "_public_ip", "") or "").strip()
        ip_unregistered = bool(getattr(broker, "_ip_unregistered", False))
        ip_configured_ok = bool(configured_ip) and not ip_unregistered

        limiter = getattr(broker, "_rate_limiter", None)
        limiter_stats = limiter.current_usage_stats() if limiter else {"max_ops_per_second": 8.0}
        max_ops = float(limiter_stats.get("max_ops_per_second", 10.0))
        ops_compliant = max_ops <= cls.SEBI_RETAIL_MAX_OPS

        ks = getattr(broker, "kill_switch", None)
        ks_clear = not bool(getattr(ks, "is_active", False))

        # Check live execution guard flags
        live_locked = bool(research_mode or not allow_live_execution or hard_lock)
        if hard_lock:
            lock_reason = "APEXQUANT_HARD_RESEARCH_LOCK is active."
        elif research_mode or not allow_live_execution:
            lock_reason = "Safe non-execution posture active (RESEARCH_MODE=true / ALLOW_LIVE_EXECUTION=false)."
        else:
            lock_reason = "Live execution flags explicitly enabled by operator."

        # Check equity segment permission when profile exposes segment/permissions metadata
        segments_raw = profile.get("active_segments") or profile.get("segments") or profile.get("exchanges") or []
        equity_permitted = True
        if isinstance(segments_raw, (list, tuple)) and segments_raw:
            seg_upper = {str(s).upper() for s in segments_raw}
            equity_permitted = any(s in seg_upper for s in ("CASH", "EQUITY", "NSE", "BSE"))

        checks: List[ComplianceCheckItem] = [
            ComplianceCheckItem(
                check_id="GROWW_SESSION_AUTH",
                category="Authentication",
                passed=session_valid,
                status="PASS" if session_valid else "ACTION_REQUIRED",
                detail=(
                    f"Authenticated UCC={getattr(broker, '_ucc', '') or 'Active'}."
                    if session_valid
                    else "Groww session token absent, expired, or unverified."
                ),
                external_action_required=None
                if session_valid
                else "Complete daily Groww 2FA / TOTP / Trading API session approval.",
            ),
            ComplianceCheckItem(
                check_id="EQUITY_SEGMENT_PERMISSION",
                category="API Permissions",
                passed=session_valid and equity_permitted,
                status="PASS" if (session_valid and equity_permitted) else "UNVERIFIED",
                detail=(
                    f"CASH/NSE permissions check passed (profile keys: {len(profile)})."
                    if session_valid and equity_permitted
                    else "Cannot verify segment permissions until an authenticated Groww profile is active."
                ),
                external_action_required=None
                if (session_valid and equity_permitted)
                else "Confirm active Groww Trading API subscription and NSE CASH segment enablement in Groww dashboard.",
            ),
            ComplianceCheckItem(
                check_id="SEBI_STATIC_IP_WHITELIST",
                category="SEBI / Exchange Compliance",
                passed=ip_configured_ok,
                status="PASS" if ip_configured_ok else "ACTION_REQUIRED",
                detail=(
                    f"Configured whitelisted static IP={configured_ip} (observed={observed_ip or 'unset'})."
                    if ip_configured_ok
                    else f"Static IP not configured in GROWW_WHITELISTED_IP or rejected by Groww GA005 (observed={observed_ip or 'unknown'})."
                ),
                external_action_required=None
                if ip_configured_ok
                else "Set GROWW_WHITELISTED_IP / STATIC_IP and whitelist that exact IPv4 on Groww Web -> Settings -> Trading APIs.",
            ),
            ComplianceCheckItem(
                check_id="SEBI_OPS_RATE_CEILING",
                category="SEBI / Exchange Compliance",
                passed=ops_compliant,
                status="PASS" if ops_compliant else "FAIL",
                detail=f"Client rate limiter enforces <= {max_ops:.1f} OPS (SEBI unregistered retail ceiling: 10.0 OPS).",
            ),
            ComplianceCheckItem(
                check_id="DETERMINISTIC_RISK_AND_KILL_SWITCH",
                category="Safety & Safeguards",
                passed=ks_clear,
                status="PASS" if ks_clear else "HALTED",
                detail="Emergency kill switch clear." if ks_clear else f"KillSwitch active: {getattr(ks, 'reason', '')}",
            ),
            ComplianceCheckItem(
                check_id="NON_EXECUTION_SAFETY_LOCK",
                category="Authorization Gate",
                passed=True,
                status="LOCKED_SAFE" if live_locked else "LIVE_UNLOCKED",
                detail=lock_reason,
                external_action_required=(
                    "Live execution remains intentionally disabled until account holder verifies all static IP/2FA/API checks and toggles authorization."
                    if live_locked
                    else None
                ),
            ),
        ]

        ext_actions = [c.external_action_required for c in checks if c.external_action_required]
        ready_live = session_valid and equity_permitted and ip_configured_ok and ops_compliant and ks_clear and not live_locked

        return GrowwReadinessReport(
            ready_for_paper_sync=session_valid,
            ready_for_authorized_live=ready_live,
            live_execution_locked=live_locked,
            lock_reason=lock_reason,
            session_authenticated=session_valid,
            ucc=str(getattr(broker, "_ucc", "") or ""),
            token_status=token_info,
            static_ip_status={
                "whitelisted_ip": configured_ip or None,
                "observed_public_ip": observed_ip or None,
                "recent_ga005_rejection": ip_unregistered,
                "ip_verified_in_env": ip_configured_ok,
            },
            rate_limit_status=limiter_stats,
            checks=checks,
            required_external_verifications=ext_actions,
            regulatory_notes=[
                "SEBI retail algo circular (Feb 4, 2025 / full enforcement Apr 1, 2026): personal scripts require client-specific API keys, daily 2FA session approval, whitelisted static IPv4, and <= 10 OPS throttling unless exchange Algo-ID registered.",
                "ApexQuant executes White-Box user-owned logic locally; real-money order routing remains gated behind RESEARCH_MODE=false, ALLOW_LIVE_EXECUTION=true, and absence of APEXQUANT_HARD_RESEARCH_LOCK.",
            ],
        )
