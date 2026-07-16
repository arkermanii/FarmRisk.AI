"""
FarmRisk.AI — API: FastAPI Microservice Entry Point.

A thin, framework-only adapter over ``src.api.service``. It exposes the three
endpoints from the engine spec as an API-first microservice that plugs into a
carrier's stack:

    POST /v1/risk-score      GeoJSON polygon + crop + planting date
                             -> Resilience Score + Probabilistic Loss
    POST /v1/quote           Risk-score id + insurer margin + portfolio context
                             -> Gross Premium + Transparency/Audit log
    GET  /v1/audit-log/{id}  Immutable, hash-chained decision record

Production concerns wired here:
  * API-key authentication (``X-API-Key``) on every /v1 route.
  * Request-id correlation + structured access logging (middleware).
  * A single canonical error envelope for every failure (exception handlers).
  * Enriched OpenAPI metadata so /docs and /openapi.json are client-ready.

Run locally:
    pip install fastapi "uvicorn[standard]" pydantic
    export FARMRISK_API_KEYS="your-key"        # or FARMRISK_ALLOW_INSECURE=1 for dev
    uvicorn src.api.main:app --reload

The database path is taken from the ``FARMRISK_DB`` environment variable, falling
back to ``data/farmrisk.db``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api import service
from src.api.auth import require_api_key
from src.api.errors import error_envelope, status_to_code
from src.api.middleware import build_request_context_middleware
from src.api.schemas import (
    AuditLogResponse,
    QuoteRequest,
    QuoteResponse,
    RiskScoreRequest,
    RiskScoreResponse,
)

LOGGER = logging.getLogger("farmrisk.api.main")

DB_PATH = Path(os.environ.get("FARMRISK_DB", "data/farmrisk.db")).resolve()

TAGS_METADATA = [
    {"name": "risk", "description": "Asset-level resilience scoring and probabilistic loss."},
    {"name": "pricing", "description": "Actuarial premium quoting with a transparency log."},
    {"name": "audit", "description": "Immutable, hash-chained decision records (XAI)."},
    {"name": "ops", "description": "Health and readiness."},
]

app = FastAPI(
    title="FarmRisk.AI Risk Engine",
    version="1.0.0",
    description=(
        "Actuarial-grade parametric agricultural risk microservice. "
        "Every /v1 route requires an `X-API-Key` header and returns a "
        "correlation `X-Request-ID`. Errors share one envelope: "
        "`{\"error\": {code, message, request_id, status}}`."
    ),
    openapi_tags=TAGS_METADATA,
    contact={"name": "FarmRisk.AI", "url": "https://farmrisk.ai"},
    license_info={"name": "Proprietary"},
)

app.add_middleware(build_request_context_middleware())

# Reusable auth dependency instance.
_api_key_dep = require_api_key()


# --------------------------------------------------------------------------- #
# Exception handlers -> canonical error envelope
# --------------------------------------------------------------------------- #

def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or "unknown"


@app.exception_handler(HTTPException)
async def _http_exc_handler(request: Request, exc: HTTPException) -> JSONResponse:
    body = error_envelope(
        code=status_to_code(exc.status_code),
        message=str(exc.detail),
        request_id=_request_id(request),
        status=exc.status_code,
    )
    return JSONResponse(status_code=exc.status_code, content=body, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    body = error_envelope(
        code="unprocessable_entity",
        message="Request validation failed.",
        request_id=_request_id(request),
        status=422,
        extra={"details": exc.errors()},
    )
    return JSONResponse(status_code=422, content=body)


@app.exception_handler(Exception)
async def _unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
    LOGGER.exception("unhandled error request_id=%s", _request_id(request))
    body = error_envelope(
        code="internal_error",
        message="An internal error occurred.",
        request_id=_request_id(request),
        status=500,
    )
    return JSONResponse(status_code=500, content=body)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "ok", "db": str(DB_PATH), "db_exists": DB_PATH.exists()}


@app.post("/v1/risk-score", response_model=RiskScoreResponse, tags=["risk"])
def post_risk_score(req: RiskScoreRequest, _key: str = Depends(_api_key_dep)) -> RiskScoreResponse:
    try:
        result = service.score_risk(
            geometry=req.geometry.as_dict(),
            crop_id=req.crop_id,
            planting_date=req.planting_date.isoformat() if req.planting_date else None,
            coverage_year=req.coverage_year,
            asset_code=req.asset_code,
            sum_insured_cad=req.sum_insured_cad,
            db_path=DB_PATH,
        )
    except service.ServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return RiskScoreResponse(**result.__dict__)


@app.post("/v1/quote", response_model=QuoteResponse, tags=["pricing"])
def post_quote(req: QuoteRequest, _key: str = Depends(_api_key_dep)) -> QuoteResponse:
    try:
        result = service.quote(
            risk_score_id=req.risk_score_id,
            insurer_margin_ratio=req.insurer_margin_ratio,
            portfolio_context=(
                req.portfolio_context.model_dump()
                if req.portfolio_context is not None
                and hasattr(req.portfolio_context, "model_dump")
                else (req.portfolio_context.dict() if req.portfolio_context else None)
            ),
            basis_risk_score=req.basis_risk_score,
            db_path=DB_PATH,
        )
    except service.ServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return QuoteResponse(**result.__dict__)


@app.get("/v1/audit-log/{audit_id}", response_model=AuditLogResponse, tags=["audit"])
def get_audit_log(audit_id: str, _key: str = Depends(_api_key_dep)) -> AuditLogResponse:
    try:
        record = service.get_audit(audit_id, db_path=DB_PATH)
    except service.ServiceError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return AuditLogResponse(**record)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
