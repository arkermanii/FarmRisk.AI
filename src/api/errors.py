"""
FarmRisk.AI — API: Error envelope & request context (framework-free).

A single, consistent error shape for every failure so carrier clients can parse
responses deterministically:

    {
      "error": {
        "code": "bad_request",
        "message": "geometry must be a GeoJSON Polygon or MultiPolygon.",
        "request_id": "b1f2...",
        "status": 400
      }
    }

The builders here are pure functions (no FastAPI import), so both the API layer
and the test-suite can use them, and they are unit-testable offline.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

# Canonical error codes mapped to HTTP status.
ERROR_STATUS: Dict[str, int] = {
    "bad_request": 400,
    "unauthorized": 401,
    "not_found": 404,
    "unprocessable_entity": 422,
    "internal_error": 500,
}


def new_request_id() -> str:
    """A short, URL-safe request id used for correlation across logs/audit."""
    return uuid.uuid4().hex


def error_envelope(
    code: str,
    message: str,
    request_id: Optional[str] = None,
    status: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the canonical error body. ``status`` defaults from ``code``."""
    body: Dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": request_id or new_request_id(),
        "status": status if status is not None else ERROR_STATUS.get(code, 500),
    }
    if extra:
        body.update(extra)
    return {"error": body}


def status_to_code(http_status: int) -> str:
    """Reverse map an HTTP status to a canonical error code (best effort)."""
    for code, st in ERROR_STATUS.items():
        if st == http_status:
            return code
    return "internal_error" if http_status >= 500 else "bad_request"
