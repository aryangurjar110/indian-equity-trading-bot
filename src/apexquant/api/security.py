"""FastAPI security dependencies: constant-time Bearer token auth and IP rate limiting."""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from fastapi import Header, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from ..core.config import settings

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def verify_api_access(authorization: Optional[str] = Header(default=None)) -> None:
    """Enforces constant-time Bearer token authentication when `APEXQUANT_API_TOKEN` is set."""
    expected = settings.security.api_auth_token.strip()
    if not expected:
        if os.getenv("APEXQUANT_REQUIRE_API_TOKEN", "").strip().lower() in ("1", "true", "yes"):
            raise HTTPException(
                status_code=401,
                detail="APEXQUANT_API_TOKEN must be configured when APEXQUANT_REQUIRE_API_TOKEN is enabled.",
            )
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer authentication token.")
    provided = authorization.split(" ", 1)[1].strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid API authentication token.")


def check_write_origin_authorized(
    method: str,
    client_host: str,
    forwarded_header: Optional[str] = None,
) -> Optional[str]:
    """Blocks unauthenticated non-loopback or reverse-proxied HTTP write requests when APEXQUANT_API_TOKEN is unset."""
    if method.upper() not in ("POST", "PUT", "PATCH", "DELETE"):
        return None
    if settings.security.api_auth_token.strip():
        return None
    require_always = os.getenv("APEXQUANT_REQUIRE_API_TOKEN", "").strip().lower() in ("1", "true", "yes")
    if require_always:
        return "APEXQUANT_API_TOKEN is required for all HTTP write operations."
    # Allow reverse proxy (e.g. Render) when in research mode (paper trading) since no real funds at risk
    if settings.research.research_mode:
        return None
    if forwarded_header and forwarded_header.strip():
        hops = [h.strip() for h in forwarded_header.split(",") if h.strip()]
        if any(h not in _LOOPBACK_HOSTS for h in hops):
            return "APEXQUANT_API_TOKEN must be configured when write requests traverse a reverse proxy."
    if client_host and client_host not in _LOOPBACK_HOSTS:
        return "APEXQUANT_API_TOKEN must be configured for non-loopback write operations."
    return None


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-client sliding-window HTTP rate limiter enforcing `SecurityConfig.max_requests_per_minute`."""

    def __init__(self, app, max_requests_per_minute: Optional[int] = None):
        super().__init__(app)
        self.limit = max_requests_per_minute or settings.security.max_requests_per_minute
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    async def dispatch(self, request: Request, call_next):
        client_ip = request.client.host if request.client else "local"
        headers = getattr(request, "headers", {}) or {}
        proxy_hdr = (
            headers.get("x-forwarded-for")
            or headers.get("x-real-ip")
            or headers.get("forwarded")
            or ""
        )
        auth_err = check_write_origin_authorized(
            getattr(request, "method", "GET"),
            client_ip,
            forwarded_header=proxy_hdr or None,
        )
        if auth_err:
            return JSONResponse(status_code=401, content={"detail": auth_err})

        effective_rate_key = (
            proxy_hdr.split(",")[0].strip() if proxy_hdr and client_ip in _LOOPBACK_HOSTS else client_ip
        )
        limit = max(1, int(settings.security.max_requests_per_minute or self.limit))
        now = time.monotonic()
        cutoff = now - 60.0

        with self._lock:
            q = self._hits[effective_rate_key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                return JSONResponse(
                    status_code=429,
                    content={"detail": f"Rate limit exceeded ({limit} requests/minute)."},
                    headers={"Retry-After": "60", "X-RateLimit-Limit": str(limit)},
                )
            q.append(now)
            remaining = max(0, limit - len(q))

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
