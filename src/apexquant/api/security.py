"""FastAPI security dependencies: constant-time Bearer token auth and IP rate limiting."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from fastapi import Header, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from ..core.config import settings


def verify_api_access(authorization: Optional[str] = Header(default=None)) -> None:
    """Enforces constant-time Bearer token authentication when `APEXQUANT_API_TOKEN` is set."""
    expected = settings.security.api_auth_token.strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer authentication token.")
    provided = authorization.split(" ", 1)[1].strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid API authentication token.")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-client sliding-window HTTP rate limiter enforcing `SecurityConfig.max_requests_per_minute`."""

    def __init__(self, app, max_requests_per_minute: Optional[int] = None):
        super().__init__(app)
        self.limit = max_requests_per_minute or settings.security.max_requests_per_minute
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    async def dispatch(self, request: Request, call_next):
        limit = max(1, int(settings.security.max_requests_per_minute or self.limit))
        client_ip = request.client.host if request.client else "local"
        now = time.monotonic()
        cutoff = now - 60.0

        with self._lock:
            q = self._hits[client_ip]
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
