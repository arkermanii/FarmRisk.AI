"""
FarmRisk.AI — API: Middleware (request-id + structured access logging).

A Starlette ``BaseHTTPMiddleware`` that stamps every request with a correlation
id (honouring an inbound ``X-Request-ID`` if present), exposes it on
``request.state.request_id`` and the ``X-Request-ID`` response header, and emits
one structured access-log line per request with latency and status.

Imports Starlette lazily so the rest of ``src.api`` remains importable without
the web stack installed.
"""

from __future__ import annotations

import logging
import time

from src.api.errors import new_request_id

LOGGER = logging.getLogger("farmrisk.api.access")


def build_request_context_middleware():
    """Return a Starlette middleware class (constructed lazily)."""
    from starlette.middleware.base import BaseHTTPMiddleware  # lazy

    class RequestContextMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            request_id = request.headers.get("X-Request-ID") or new_request_id()
            request.state.request_id = request_id
            start = time.perf_counter()
            try:
                response = await call_next(request)
            except Exception:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                LOGGER.exception(
                    "request_error method=%s path=%s request_id=%s elapsed_ms=%.1f",
                    request.method, request.url.path, request_id, elapsed_ms)
                raise
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            response.headers["X-Request-ID"] = request_id
            LOGGER.info(
                "access method=%s path=%s status=%s request_id=%s elapsed_ms=%.1f",
                request.method, request.url.path, response.status_code,
                request_id, elapsed_ms)
            return response

    return RequestContextMiddleware
