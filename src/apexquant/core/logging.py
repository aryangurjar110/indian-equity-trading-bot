"""Structured logging and credential-redaction utilities for ApexQuant."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(token\s+)[A-Za-z0-9._\-:]+", re.IGNORECASE),
    re.compile(
        r"((?:api_key|api_secret|access_token|secret|password|passwd|gemini_key|groww_token)\s*[=:]\s*)['\"]?[^'\"\s,}]+['\"]?",
        re.IGNORECASE,
    ),
]


def redact_secrets(message: str) -> str:
    """Masks bearer tokens, passwords, and API keys from log messages."""
    cleaned = message
    for pat in SECRET_PATTERNS:
        cleaned = pat.sub(r"\1***REDACTED***", cleaned)
    return cleaned


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs credential substrings before output emission."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            try:
                if isinstance(record.args, tuple):
                    record.args = tuple(
                        redact_secrets(str(a)) if isinstance(a, str) else a
                        for a in record.args
                    )
                elif isinstance(record.args, dict):
                    record.args = {
                        k: redact_secrets(str(v)) if isinstance(v, str) else v
                        for k, v in record.args.items()
                    }
            except (TypeError, ValueError):  # noqa: S110 - avoid logging recursion inside filter
                return True
        return True


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter for machine-parseable operational and research logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_structured_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    json_format: bool = True,
) -> logging.Logger:
    """Configures both apexquant and legacy indian_equity_agent root loggers with redaction."""
    redactor = SecretRedactingFilter()
    formatter: logging.Formatter = (
        JsonLogFormatter()
        if json_format
        else logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )

    configured: Optional[logging.Logger] = None
    for logger_name in ("indian_equity_agent", "apexquant"):
        target = logging.getLogger(logger_name)
        target.setLevel(level)
        if not any(isinstance(f, SecretRedactingFilter) for f in target.filters):
            target.addFilter(redactor)
        if log_file is not None and not any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
            for h in target.handlers
        ):
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(formatter)
            fh.addFilter(redactor)
            target.addHandler(fh)
        if configured is None:
            configured = target

    assert configured is not None
    return configured
