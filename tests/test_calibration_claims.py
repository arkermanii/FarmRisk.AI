"""
Tests for index calibration, claims seeding (basis error) and the Transparency
Report assembly. Calibration correctness is checked by recovering the known
coefficients of the MOCK data-generating process; the seeder is checked for
epsilon persistence and idempotency; the report is checked for content assembly
and (since reportlab is present) a non-trivial PDF render.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.ingestion.database_initializer import build_database
from src.ingestion.schema_migration import apply_migration
from src.ingestion.claims_seeder import seed_claims
from src.pricing.calibration import fit_index, _nonneg_lstsq, default_predictors
from src.api import service
from src.api.transparency import build_transparency_content, render_transparency_pdf


@pytest.fixture(scope="module")
def db() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="farmrisk_cal_test_"))
    path = tmp / "farmrisk.db"
    build_database(db_path=path, overwrite=True)
    apply_migration(db_path=path, seed=True)
    return path


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

def test_nonneg_lstsq_is_nonnegative():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    y = rng.normal(size=50)
    beta = _nonneg_lstsq(X, y, np.zeros(3))
    assert np.all(beta >= 0.0)


def test_calibration_recovers_mock_coefficients(db):
    result, index = fit_index(db_path=db, yield_source="MOCK", climate_source="MOCK")
    coeffs = result.coefficients
    # The MOCK generator used ~0.052/heat-day and ~0.30/drought-unit; the fit
    # should land in the right neighbourhood (validates the machinery).
    assert 0.02 < coeffs["heat_stress_days"] < 0.09
    assert 0.15 < coeffs["drought_spei"] < 0.45
    # Raw reconstruction must now be sensible (bug-fix regression guard).
    assert result.r2_raw > 0.5
    # Detrended R^2 is positive (real skill) though noise-limited below target.
    assert result.r2_detrended > 0.2


def test_calibrated_index_callable(db):
    _, index = fit_index(db_path=db, yield_source="MOCK", climate_source="MOCK")
    val = index(1, 2020)
    assert 1.0 < val < 10.0                      # plausible t/ha
    pot = index.tech_potential(1, 2020)
    assert pot >= val - 1e-9                      # potential >= index (damage >= 0)


# --------------------------------------------------------------------------- #
# Claims seeding
# --------------------------------------------------------------------------- #

def test_seed_claims_persists_epsilon_and_is_idempotent(db):
    n1, cal1, stats1 = seed_claims(db_path=db, yield_source="MOCK",
                                   climate_source="MOCK", claims_source_tag="MOCK")
    n2, cal2, stats2 = seed_claims(db_path=db, yield_source="MOCK",
                                   climate_source="MOCK", claims_source_tag="MOCK")
    assert n1 == n2 == 63                         # 3 units x 21 years, no duplication
    assert stats1 == stats2                       # deterministic + idempotent

    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute(
            "SELECT actual_yield_t_ha, index_yield_t_ha, basis_error FROM historical_claims "
            "WHERE data_source='MOCK'"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 63
    # basis_error must equal |actual - index| for every row.
    for actual, index, eps in rows:
        assert eps == pytest.approx(abs(actual - index), abs=1e-3)


# --------------------------------------------------------------------------- #
# Transparency report
# --------------------------------------------------------------------------- #

def test_transparency_content_and_pdf(db):
    seed_claims(db_path=db, yield_source="MOCK", climate_source="MOCK",
                claims_source_tag="MOCK")
    poly = {"type": "Polygon", "coordinates": [[
        [-81.60, 43.68], [-81.58, 43.68],
        [-81.58, 43.70], [-81.60, 43.70], [-81.60, 43.68]]]}
    rs = service.score_risk(poly, "winter_wheat", "2025-10-05", 2026, db_path=db)
    q = service.quote(rs.risk_score_id, 0.12,
                      {"correlation_with_book": 0.5, "concentration_fraction": 0.4,
                       "effective_risks": 20}, db_path=db)

    from src.api.audit import AuditLog
    audit = AuditLog(db)
    content = build_transparency_content(
        quote_record=audit.get_record(q.audit_log_id).to_dict(),
        risk_score_record=audit.get_record(rs.risk_score_id).to_dict(),
        calibration=fit_index(db_path=db, yield_source="MOCK", climate_source="MOCK")[0],
        claims_stats={"mean_basis_error_t_ha": 0.18},
        chain_integrity=audit.verify_chain(),
    )
    # Required sections present.
    for key in ("summary", "premium_breakdown", "risk_factor_rows",
                "calibration", "chain_integrity", "quote_id"):
        assert key in content
    assert content["premium_breakdown"][-1][0].startswith("= Gross")

    out = Path(tempfile.mkdtemp()) / "report.pdf"
    render_transparency_pdf(content, out)
    assert out.exists()
    # A real multi-section PDF is well over 2 KB and starts with the PDF magic.
    assert out.stat().st_size > 2000
    assert out.read_bytes()[:4] == b"%PDF"
