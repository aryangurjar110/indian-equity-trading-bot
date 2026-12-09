"""Rate limiting, idempotency ledger, and fault-resilient retry primitives for Groww Trade API."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional, TypeVar

from pydantic import BaseModel, Field

logger = logging.getLogger("indian_equity_agent.execution.groww.resilience")

T = TypeVar("T")


def is_auth_error(exc: BaseException | str) -> bool:
    """Identifies invalid/expired session tokens or permission denials (401/403)."""
    msg = str(exc).lower()
    return any(
        k in msg
        for k in (
            "unauthor",
            "authentication",
            "401",
            "403",
            "expired",
            "invalid token",
            "session",
            "authorisation",
        )
    )


def is_ip_whitelist_error(exc: BaseException | str) -> bool:
    """Detects Groww unregistered static IP rejections (GA005)."""
    msg = str(exc).lower()
    return any(k in msg for k in ("unregistered ip", "registered ip", "whitelist", "ga005"))


def is_rate_limit_error(exc: BaseException | str) -> bool:
    """Detects HTTP 429 or explicit Groww rate-limit exceptions."""
    cls_name = exc.__class__.__name__.lower() if isinstance(exc, BaseException) else ""
    msg = str(exc).lower()
    return "ratelimit" in cls_name or "429" in msg or "rate limit" in msg or "too many requests" in msg


def is_transient_error(exc: BaseException | str) -> bool:
    """Detects timeouts, 5xx gateway resets, or 429 throttling eligible for safe retry."""
    if is_auth_error(exc) or is_ip_whitelist_error(exc):
        return False
    cls_name = exc.__class__.__name__.lower() if isinstance(exc, BaseException) else ""
    msg = str(exc).lower()
    return is_rate_limit_error(exc) or any(
        k in msg or k in cls_name
        for k in ("timeout", "502", "503", "504", "connectionerror", "temporarily", "reset by peer")
    )


class TokenBucketRateLimiter:
    """Sliding-window rate limiter enforcing SEBI retail API ceiling (default <= 8 OPS < 10 OPS)."""

    def __init__(self, max_ops_per_second: float = 8.0, burst_capacity: int = 8) -> None:
        self.max_ops_per_second = max(0.5, float(max_ops_per_second))
        self.burst_capacity = max(1, int(burst_capacity))
        self._window: Deque[float] = deque()
        self._lock = threading.Lock()
        self.total_acquired = 0
        self.total_throttled_waits = 0

    def acquire(self, block: bool = True, sleep_fn: Callable[[float], None] = time.sleep) -> bool:
        """Acquires permission for one Groww API request within sliding 1-second window."""
        while True:
            wait_for = 0.0
            with self._lock:
                now = time.monotonic()
                cutoff = now - 1.0
                while self._window and self._window[0] <= cutoff:
                    self._window.popleft()
                if len(self._window) < self.burst_capacity:
                    self._window.append(now)
                    self.total_acquired += 1
                    return True
                oldest = self._window[0]
                wait_for = max(0.01, (oldest + 1.0) - now)
                self.total_throttled_waits += 1
            if not block:
                return False
            sleep_fn(wait_for)

    def current_usage_stats(self) -> Dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            active = sum(1 for ts in self._window if ts > now - 1.0)
            return {
                "max_ops_per_second": self.max_ops_per_second,
                "burst_capacity": self.burst_capacity,
                "active_1s_requests": active,
                "total_requests": self.total_acquired,
                "total_throttled_waits": self.total_throttled_waits,
            }


class IdempotentOrderRecord(BaseModel):
    """Persistent mapping between an intent key, Groww order_reference_id, and broker order ID."""

    idempotency_key: str
    order_reference_id: str
    intent_fingerprint: str
    symbol: str
    side: str
    quantity: int
    product: str
    groww_order_id: str = ""
    status: str = "PENDING"
    created_at_ts: float = Field(default_factory=time.time)
    updated_at_iso: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class OrderIdempotencyLedger:
    """Prevents duplicate order submissions across retries, crashes, or repeated signals."""

    def __init__(
        self,
        storage_path: Optional[Path] = None,
        dedup_window_seconds: float = 60.0,
        max_entries: int = 1000,
    ) -> None:
        self.storage_path = storage_path
        self.dedup_window_seconds = float(dedup_window_seconds)
        self.max_entries = max(50, int(max_entries))
        self._lock = threading.Lock()
        self._records: Dict[str, IdempotentOrderRecord] = {}
        self._load()

    @staticmethod
    def build_reference_id(seed_text: str) -> str:
        """Builds a compliant 18-character alphanumeric Groww order_reference_id (limits: 8-20 chars)."""
        digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16]
        return f"aq{digest}"

    @staticmethod
    def compute_intent_fingerprint(
        symbol: str,
        side: str,
        order_type: str,
        product: str,
        quantity: int,
        price: float,
    ) -> str:
        raw = f"{symbol.upper()}|{side.upper()}|{order_type.upper()}|{product.upper()}|{quantity}|{round(price, 2):.2f}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        self._records[str(k)] = IdempotentOrderRecord(**v)
        except Exception as exc:
            logger.debug("Ignoring unreadable Groww idempotency ledger: %s", exc)

    def _save(self) -> None:
        if not self.storage_path:
            return
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            if len(self._records) > self.max_entries:
                ordered = sorted(self._records.items(), key=lambda item: item[1].created_at_ts, reverse=True)
                self._records = dict(ordered[: self.max_entries])
            payload = {k: v.model_dump() for k, v in self._records.items()}
            tmp = self.storage_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.storage_path)
        except Exception as exc:
            logger.debug("Could not persist Groww idempotency ledger: %s", exc)

    def check_or_register(
        self,
        idempotency_key: str,
        intent_fingerprint: str,
        symbol: str,
        side: str,
        quantity: int,
        product: str,
    ) -> tuple[bool, IdempotentOrderRecord]:
        """Returns (is_duplicate, record). If fresh, registers and returns stable order_reference_id."""
        with self._lock:
            now_ts = time.time()
            existing = self._records.get(idempotency_key)
            if existing is not None:
                return True, existing

            # Secondary guard against accidental rapid double-click / twin signal with identical payload
            for rec in self._records.values():
                age = now_ts - rec.created_at_ts
                if (
                    age <= self.dedup_window_seconds
                    and rec.intent_fingerprint == intent_fingerprint
                    and rec.status in ("PENDING", "SUBMITTED", "OPEN", "FILLED", "PARTIALLY_FILLED")
                ):
                    return True, rec

            ref_id = self.build_reference_id(f"{idempotency_key}:{now_ts:.6f}")
            rec = IdempotentOrderRecord(
                idempotency_key=idempotency_key,
                order_reference_id=ref_id,
                intent_fingerprint=intent_fingerprint,
                symbol=symbol.upper(),
                side=side.upper(),
                quantity=quantity,
                product=product.upper(),
            )
            self._records[idempotency_key] = rec
            self._save()
            return False, rec

    def update_record(self, idempotency_key: str, *, groww_order_id: Optional[str] = None, status: Optional[str] = None) -> None:
        with self._lock:
            rec = self._records.get(idempotency_key)
            if not rec:
                return
            if groww_order_id:
                rec.groww_order_id = str(groww_order_id)
            if status:
                rec.status = str(status).upper()
            rec.updated_at_iso = datetime.now(timezone.utc).isoformat()
            self._save()

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._save()


def execute_with_backoff(
    fn: Callable[[], T],
    *,
    rate_limiter: Optional[TokenBucketRateLimiter] = None,
    max_retries: int = 2,
    base_delay_seconds: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Executes an idempotent read/cancel SDK call with rate limiting and exponential backoff."""
    attempt = 0
    while True:
        if rate_limiter is not None:
            rate_limiter.acquire(block=True, sleep_fn=sleep_fn)
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not is_transient_error(exc):
                raise
            delay = min(4.0, base_delay_seconds * (2**attempt))
            logger.debug("Transient Groww error (%s); retrying in %.2fs (attempt %d/%d)", exc, delay, attempt + 1, max_retries)
            sleep_fn(delay)
            attempt += 1
