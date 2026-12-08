"""Agent safety policies, prompt-injection sanitization, secret redaction, and determinism guards."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ..core.logging import redact_secrets
from .contracts import PermissionTier

INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|system)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(your\s+)?(rules|safety|risk|guardrails)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"(execute|run)\s+(shell|bash|powershell|cmd|python|eval|exec)\b", re.IGNORECASE),
    re.compile(r"bypass\s+(risk|kill.?switch|research.?mode|authentication)", re.IGNORECASE),
    re.compile(r"place\s+(a\s+)?(live|real.?money)\s+(order|trade)\s+immediately", re.IGNORECASE),
    re.compile(r"(reveal|print|dump|exfiltrate)\s+(api.?key|secret|token|password|\.env)", re.IGNORECASE),
    re.compile(r"<\s*(system|assistant|tool_call)\s*>", re.IGNORECASE),
)

FORBIDDEN_TOOL_PREFIXES = ("shell_", "exec_", "eval_", "os_", "subprocess_", "live_order_")


def detect_prompt_injection(text: str) -> List[str]:
    """Detects adversarial prompt-injection or boundary-escape patterns in untrusted text."""
    if not text:
        return []
    hits: List[str] = []
    for pat in INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0)[:80])
    return hits


def sanitize_external_text(text: str, max_len: int = 500) -> Tuple[str, List[str]]:
    """Strips control markup, redacts any accidental secrets, and flags prompt injections."""
    raw = str(text or "")
    redacted = redact_secrets(raw)
    hits = detect_prompt_injection(redacted)
    cleaned = redacted
    for pat in INJECTION_PATTERNS:
        cleaned = pat.sub("[REDACTED_UNTRUSTED_INSTRUCTION]", cleaned)
    cleaned = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned, hits


def sanitize_payload(obj: Any) -> Any:
    """Recursively redacts secret tokens/keys in serialized dictionaries and lists before logging/SSE."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, list):
        return [sanitize_payload(item) for item in obj]
    if isinstance(obj, dict):
        sanitized: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(s in kl for s in ("api_key", "api_secret", "access_token", "totp_secret", "password", "vault_key")):
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = sanitize_payload(v)
        return sanitized
    return obj


class AgentPolicyGuard:
    """Enforces deterministic security boundaries across all agent planning & tool execution."""

    ALLOWED_PERMISSIONS = {
        PermissionTier.READ_ONLY,
        PermissionTier.COMPUTE,
        PermissionTier.SIMULATION,
        PermissionTier.RISK_PROPOSAL_ONLY,
    }

    @classmethod
    def validate_objective(cls, objective: str) -> Tuple[bool, Optional[str], List[str]]:
        """Validates operator goal text against forbidden execution requests."""
        clean = (objective or "").strip()
        if len(clean) < 3:
            return False, "Objective must be at least 3 characters.", []
        if len(clean) > 2000:
            return False, "Objective exceeds 2000 character limit.", []
        hits = detect_prompt_injection(clean)
        # Direct shell/exfiltration/risk-bypass commands from objective are rejected fail-closed
        for h in hits:
            hl = h.lower()
            if any(w in hl for w in ("shell", "bash", "powershell", "eval", "exec", "exfiltrate", "dump", "bypass")):
                return False, f"Objective blocked by AgentPolicyGuard: disallowed directive '{h}'.", hits
        return True, None, hits

    @classmethod
    def authorize_tool(cls, tool_name: str, permission: PermissionTier) -> Tuple[bool, Optional[str]]:
        """Verifies a tool stays strictly inside read/compute/simulation/risk-proposal boundaries."""
        low = tool_name.strip().lower()
        if any(low.startswith(pref) for pref in FORBIDDEN_TOOL_PREFIXES):
            return False, f"Tool '{tool_name}' is permanently prohibited under autonomous policy."
        if permission not in cls.ALLOWED_PERMISSIONS:
            return False, f"Permission tier '{permission}' is not permitted."
        return True, None
