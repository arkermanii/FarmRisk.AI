"""
FarmRisk.AI — API: Authentication (API-key).

Carrier integrations authenticate with an API key sent in the ``X-API-Key``
header. The validation logic is written as pure, framework-free functions so it
is unit-testable without a running server; only ``require_api_key`` touches
FastAPI, and it imports FastAPI lazily.

Key configuration (in priority order):
  * ``FARMRISK_API_KEYS`` — comma-separated list of accepted keys.
  * If unset and ``FARMRISK_ALLOW_INSECURE=1`` — a single dev key ``dev-local-key``
    is accepted and a warning is logged (never do this in production).
  * If unset and insecure mode is off — every request is rejected (fail closed).

Keys are compared in constant time and are never logged.
"""

from __future__ import annotations

import hmac
import logging
import os
from typing import List, Optional

LOGGER = logging.getLogger("farmrisk.api.auth")

API_KEY_HEADER = "X-API-Key"
INSECURE_DEV_KEY = "dev-local-key"


# --------------------------------------------------------------------------- #
# Pure logic (framework-free, unit-testable)
# --------------------------------------------------------------------------- #

def load_api_keys(env: Optional[dict] = None) -> List[str]:
    """Resolve the set of accepted API keys from the environment.

    Returns an empty list when no keys are configured and insecure mode is off,
    which causes :func:`is_authorized` to fail closed.
    """
    env = env if env is not None else os.environ
    raw = (env.get("FARMRISK_API_KEYS") or "").strip()
    if raw:
        return [k.strip() for k in raw.split(",") if k.strip()]
    if env.get("FARMRISK_ALLOW_INSECURE") == "1":
        LOGGER.warning(
            "FARMRISK_ALLOW_INSECURE=1: accepting the built-in dev key. "
            "Do NOT use this in production.")
        return [INSECURE_DEV_KEY]
    return []


def is_authorized(presented_key: Optional[str], accepted_keys: List[str]) -> bool:
    """Constant-time membership test of a presented key against accepted keys."""
    if not presented_key or not accepted_keys:
        return False
    # hmac.compare_digest for every key avoids early-exit timing leaks.
    return any(hmac.compare_digest(presented_key, k) for k in accepted_keys)


# --------------------------------------------------------------------------- #
# FastAPI dependency (lazy import)
# --------------------------------------------------------------------------- #

def require_api_key(x_api_key: Optional[str] = None):
    """FastAPI dependency enforcing a valid ``X-API-Key`` header.

    Declared with a lazy FastAPI import so this module is importable (and its
    pure functions testable) in environments without FastAPI installed.
    """
    from fastapi import Header, HTTPException, status  # lazy

    # Re-declare with the FastAPI Header default so the parameter is bound from
    # the request header when used as a dependency.
    def _dep(x_api_key: Optional[str] = Header(default=None, alias=API_KEY_HEADER)) -> str:
        accepted = load_api_keys()
        if not is_authorized(x_api_key, accepted):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid API key.",
                headers={"WWW-Authenticate": API_KEY_HEADER},
            )
        return x_api_key

    return _dep
