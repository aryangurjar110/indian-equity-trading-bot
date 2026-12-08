"""Structured logging and secret-redaction utilities for ApexQuant."""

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
    re.compile(r"((?:api_key|api_secret|access_token|secret|password|passwd|gemini_key|groww_token)\s*[=:]\s*)['\"]?[^'\"\s,}]+['\"]?", re.IGNORECASE),
]


def redact_secrets(message: str) -> str:
    """Masks tokens, passwords, and API keys from log strings."""
    cleaned = message
    for pat in SECRET_PATTERNS:
        cleaned = pat.sub(r"\1***REDACTED***", cleaned)
    return cleaned


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs credentials before emission."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            try:
                if isinstance(record.args, tuple):
                    record.args = tuple(redact_secrets(str(a)) if isinstance(a, str) else a for a in record.args)
                elif isinstance(record.args, dict):
                    record.args = {
                        k: redact_secrets(str(v)) if isinstance(v, str) else v
                        for k, v in record.args.items()
                    }
            except Exception:
                pass
        return True


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter for machine-parseable audit logs."""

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
    """Configures root apexquant/indian_equity_agent logger with redaction."""
    root_logger = logging.getLogger("indian_equity_agent")
    root_logger.setLevel(level)

    redactor = SecretRedactingFilter()
    formatter: logging.Formatter = (
        JsonLogFormatter()
        if json_format
        else logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )

    if not any(isinstance(f, SecretRedactingFilter) for f in root_logger.filters):
        root_logger.addFilter(redactor)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        fh.addFilter(redactor)
        root_logger.addHandler(fh)

    return root_logger
