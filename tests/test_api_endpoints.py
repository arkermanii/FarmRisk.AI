"""
Live FastAPI endpoint tests via TestClient.

These exercise the running ASGI app end-to-end: auth enforcement, the canonical
error envelope, request-id headers, and the full risk-score -> quote -> audit
flow over HTTP. They require FastAPI + httpx; the whole module is skipped
gracefully where those are not installed (e.g. an offline CI sandbox), so the
rest of the suite still runs.

Run on a machine with the web stack:
    pip install fastapi "uvicorn[standard]" pydantic httpx
    pytest tests/test_api_endpoints.py
"""

from __future__ import annotations

import importlib
import os
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from src.ingestion.database_initializer import build_database  # noqa: E402
from src.ingestion.schema_migration import apply_migration  # noqa: E402

API_KEY = "test-key-123"

POLY = {
    "type": "Polygon",
    "coordinates": [[
        [-81.60, 43.68], [-81.58, 43.68],
        [-81.58, 43.70], [-81.60, 43.70], [-81.60, 43.68],
    ]],
}


@pytest.fixture(scope="module")
def client():
    tmp = Path(tempfile.mkdtemp(prefix="farmrisk_api_ep_"))
    db = tmp / "farmrisk.db"
    build_database(db_path=db, overwrite=True)
    apply_migration(db_path=db, seed=True)

    os.environ["FARMRISK_DB"] = str(db)
    os.environ["FARMRISK_API_KEYS"] = API_KEY
    # Import (or reload) the app AFTER the env is set so DB_PATH binds correctly.
    import src.api.main as main
    importlib.reload(main)
    return TestClient(main.app)


def _auth():
    return {"X-API-Key": API_KEY}


# --------------------------------------------------------------------------- #
# Health & auth
# --------------------------------------------------------------------------- #

def test_health_open(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_risk_score_requires_key(client):
    r = client.post("/v1/risk-score", json={
        "geometry": POLY, "crop_id": "winter_wheat", "coverage_year": 2026})
    assert r.status_code == 401
    body = r.json()
    assert body["error"]["code"] == "unauthorized"
    assert "request_id" in body["error"]


def test_request_id_header_present(client):
    r = client.get("/health")
    assert r.headers.get("X-Request-ID")


# --------------------------------------------------------------------------- #
# Full flow
# --------------------------------------------------------------------------- #

def test_full_http_flow(client):
    rs = client.post("/v1/risk-score", headers=_auth(), json={
        "geometry": POLY, "crop_id": "winter_wheat",
        "planting_date": "2025-10-05", "coverage_year": 2026})
    assert rs.status_code == 200, rs.text
    rs_body = rs.json()
    assert 0 <= rs_body["resilience_score"] <= 100
    assert "probabilistic_loss" in rs_body
    rsid = rs_body["risk_score_id"]

    q = client.post("/v1/quote", headers=_auth(), json={
        "risk_score_id": rsid, "insurer_margin_ratio": 0.12,
        "portfolio_context": {"correlation_with_book": 0.5,
                              "concentration_fraction": 0.4, "effective_risks": 20}})
    assert q.status_code == 200, q.text
    q_body = q.json()
    assert q_body["gross_premium_cad"] > 0
    assert q_body["risk_factor"] >= 1.0
    aid = q_body["audit_log_id"]

    a = client.get(f"/v1/audit-log/{aid}", headers=_auth())
    assert a.status_code == 200
    assert a.json()["endpoint"] == "POST /v1/quote"


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #

def test_validation_error_envelope(client):
    r = client.post("/v1/risk-score", headers=_auth(), json={
        "geometry": POLY, "crop_id": "winter_wheat", "coverage_year": 1800})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "unprocessable_entity"


def test_unknown_audit_id_404(client):
    r = client.get("/v1/audit-log/deadbeef", headers=_auth())
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"
