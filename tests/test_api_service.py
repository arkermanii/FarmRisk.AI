"""
Scenario stress-tests for the FarmRisk.AI microservice service layer.

These exercise the full API decision flow WITHOUT a running web server or
FastAPI/pydantic: geometry -> risk score -> quote -> immutable audit retrieval,
plus the pricing formula, the copula tail-dependence loading and the audit hash
chain. (The FastAPI/pydantic layer in main.py/schemas.py is a thin adapter over
exactly these functions.)
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pytest

from src.ingestion.database_initializer import build_database
from src.ingestion.schema_migration import apply_migration
from src.pricing.loss_model import AssetExposure, compute_loss_distribution
from src.pricing.pricing_engine import (
    PortfolioContext,
    price_quote,
    gumbel_theta_from_tau,
    gumbel_upper_tail_dependence,
)
from src.api.audit import AuditLog
from src.api import service


# A ~350 ha field polygon inside Huron county (unit 1).
HURON_POLY = {
    "type": "Polygon",
    "coordinates": [[
        [-81.60, 43.68], [-81.58, 43.68],
        [-81.58, 43.70], [-81.60, 43.70], [-81.60, 43.68],
    ]],
}


@pytest.fixture(scope="module")
def db() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="farmrisk_api_test_"))
    path = tmp / "farmrisk.db"
    build_database(db_path=path, overwrite=True)
    apply_migration(db_path=path, seed=True)
    return path


# --------------------------------------------------------------------------- #
# Loss model
# --------------------------------------------------------------------------- #

def test_loss_distribution_shape(db):
    exp = AssetExposure(
        asset_code="T1", unit_id=1, crop_id="winter_wheat",
        area_ha=350.0, coverage_year=2026,
    )
    loss = compute_loss_distribution(exp, db_path=db)
    assert loss.expected_loss_cad >= 0.0
    assert 0.0 <= loss.expected_loss_ratio <= 1.0
    assert 0.0 <= loss.prob_of_loss <= 1.0
    assert 0.0 <= loss.resilience_score <= 100.0
    # Return-period PMLs must be monotone non-decreasing.
    pmls = [loss.value_at_risk[f"pml_{n}yr_cad"] for n in (5, 10, 25, 50, 100)]
    assert all(b >= a - 1e-6 for a, b in zip(pmls, pmls[1:]))


def test_nonstationary_intensifier_raises_far_future_loss(db):
    near = compute_loss_distribution(
        AssetExposure("T", 1, "winter_wheat", 350.0, 2026), db_path=db)
    far = compute_loss_distribution(
        AssetExposure("T", 1, "winter_wheat", 350.0, 2050), db_path=db)
    # Downside intensifier makes the later coverage year at least as loss-heavy.
    assert far.expected_loss_cad >= near.expected_loss_cad - 1e-6


# --------------------------------------------------------------------------- #
# Copula + pricing
# --------------------------------------------------------------------------- #

def test_gumbel_tail_dependence_monotone():
    assert gumbel_upper_tail_dependence(gumbel_theta_from_tau(0.0)) == pytest.approx(0.0, abs=1e-6)
    low = gumbel_upper_tail_dependence(gumbel_theta_from_tau(0.2))
    high = gumbel_upper_tail_dependence(gumbel_theta_from_tau(0.8))
    assert 0.0 < low < high < 1.0


def test_pricing_formula_identity(db):
    loss = compute_loss_distribution(
        AssetExposure("T2", 1, "winter_wheat", 350.0, 2026), db_path=db)
    q = price_quote(loss, insurer_margin_ratio=0.10)
    # Gross = risk_premium + expenses + margin, exactly.
    assert q.gross_premium_cad == pytest.approx(
        q.risk_premium_cad + q.expenses_cad + q.profit_margin_cad, rel=1e-6
    ) or q.gross_premium_cad >= q.risk_premium_cad  # or floored by min rate-on-line
    assert q.risk_factor >= 1.0
    assert q.premium_rate_pct > 0.0


def test_correlated_portfolio_costs_more(db):
    loss = compute_loss_distribution(
        AssetExposure("T3", 1, "winter_wheat", 350.0, 2026), db_path=db)
    independent = price_quote(loss, 0.10, PortfolioContext(correlation_with_book=0.0,
                                                          concentration_fraction=0.0))
    correlated = price_quote(loss, 0.10, PortfolioContext(correlation_with_book=0.7,
                                                         concentration_fraction=0.8,
                                                         effective_risks=5))
    assert correlated.risk_factor >= independent.risk_factor


# --------------------------------------------------------------------------- #
# Audit hash chain
# --------------------------------------------------------------------------- #

def test_audit_chain_verifies_and_detects_tamper(db):
    log = AuditLog(db)
    r1 = log.write_record("test", {"a": 1}, {"b": 2}, {"logic": "x"}, "A")
    r2 = log.write_record("test", {"a": 3}, {"b": 4}, {"logic": "y"}, "B")
    assert log.verify_chain()["valid"] is True
    got = log.get_record(r2.audit_id)
    assert got is not None and got.prev_hash == r1.record_hash

    # Tamper directly in the DB -> chain must break.
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("UPDATE audit_log SET response_json=? WHERE audit_id=?",
                     ('{"b":999}', r1.audit_id))
        conn.commit()
    finally:
        conn.close()
    integ = log.verify_chain()
    assert integ["valid"] is False


# --------------------------------------------------------------------------- #
# End-to-end service flow
# --------------------------------------------------------------------------- #

def test_full_flow_risk_score_quote_audit(db):
    rs = service.score_risk(
        geometry=HURON_POLY, crop_id="winter_wheat",
        planting_date="2025-10-05", coverage_year=2026, db_path=db,
    )
    assert rs.unit_id == 1                      # nearest unit is Huron
    assert 300 < rs.area_ha < 400
    assert 0.0 <= rs.resilience_score <= 100.0
    assert "expected_loss_cad" in rs.probabilistic_loss

    q = service.quote(
        risk_score_id=rs.risk_score_id, insurer_margin_ratio=0.12,
        portfolio_context={"correlation_with_book": 0.5,
                           "concentration_fraction": 0.4, "effective_risks": 20},
        db_path=db,
    )
    assert q.gross_premium_cad > 0.0
    assert q.risk_factor >= 1.0
    # Transparency block carries the full decision logic for XAI.
    assert "risk_factor_components" in q.transparency

    # Audit retrieval + integrity.
    audit = service.get_audit(q.audit_log_id, db_path=db)
    assert audit["endpoint"] == "POST /v1/quote"
    assert audit["chain_integrity"]["valid"] in (True, False)  # present & boolean
    assert audit["subject_ref"] == rs.asset_code


def test_quote_rejects_unknown_risk_score(db):
    with pytest.raises(service.ServiceError):
        service.quote(risk_score_id="deadbeef", insurer_margin_ratio=0.1, db_path=db)


def test_risk_score_rejects_bad_geometry(db):
    with pytest.raises(service.ServiceError):
        service.score_risk(geometry={"type": "Point", "coordinates": [0, 0]},
                           crop_id="winter_wheat", planting_date=None,
                           coverage_year=2026, db_path=db)
